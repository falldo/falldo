"""Reconstruct a room surface with OpenMVS using measured depth visibility."""

import argparse
import json
from pathlib import Path
import struct
import subprocess
import time

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.reconstruction.reconstruct_room_surfaces import evaluate_room, reconstruction_inputs, voxelize_surface
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def observed_views(points, frames, tolerance):
    """Find cameras with a depth measurement that agrees with each 3D sample."""
    supported = np.zeros((len(points), len(frames)), bool)
    for index, view in enumerate(frames):
        pose = view['pose']
        local = points@pose[:3,:3].T + pose[:3,3]
        in_front = np.flatnonzero(local[:,2] > .1)
        k = view['intrinsic'].intrinsic_matrix
        xy = local[in_front,:2]/local[in_front,2,None]
        u,v = np.rint(xy*[k[0,0],k[1,1]]+k[:2,2]).astype(int).T
        h,w = view['depth'].shape
        inside = (u>=0)&(u<w)&(v>=0)&(v<h)
        u,v,indices = u[inside],v[inside],in_front[inside]
        measured = view['depth'][v,u]
        supported[indices,index] = (measured > .1) & (abs(measured-local[indices,2]) <= tolerance)
    return supported


def write_colmap_input(path, cloud, frames, supported):
    sparse, images = path/'sparse', path/'images'
    sparse.mkdir(parents=True,exist_ok=False)
    images.mkdir()
    cameras, poses = [], []
    for index,view in enumerate(frames):
        name = f'view-{index:04d}.png'
        Image.fromarray(view['rgb']).save(images/name)
        k = view['intrinsic'].intrinsic_matrix
        h,w = view['depth'].shape
        cameras.append(f'{index} PINHOLE {w} {h} {k[0,0]:.9g} {k[1,1]:.9g} {k[0,2]:.9g} {k[1,2]:.9g}')
        pose = view['pose']
        x,y,z,w = Rotation.from_matrix(pose[:3,:3]).as_quat()
        parameters = ' '.join(f'{value:.12g}' for value in (w,x,y,z,*pose[:3,3]))
        poses.append(f'{index} {parameters} {index} {name}\n')
    (sparse/'cameras.txt').write_text('\n'.join(cameras)+'\n',encoding='ascii')
    (sparse/'images.txt').write_text('\n'.join(poses)+'\n',encoding='ascii')
    (sparse/'points3D.txt').write_text('# Dense points have depth visibility in fused.ply.vis.\n',encoding='ascii')
    if not o3d.io.write_point_cloud(str(path/'fused.ply'),cloud):
        raise RuntimeError('Unable to write measured surface samples')
    with (path/'fused.ply.vis').open('wb') as file:
        file.write(struct.pack('<Q',len(supported)))
        for cameras in supported:
            index = np.flatnonzero(cameras).astype('<u4')
            file.write(struct.pack('<I',len(index)))
            file.write(index.tobytes())


def measured_cloud(frames, spacing):
    """Sample the calibrated depth maps directly, preserving thin observations."""
    positions, colors = [], []
    for view in frames:
        depth = view['depth'][::2,::2]
        valid = depth > .1
        directions = view['directions'][::2,::2][valid]
        positions.append(view['eye'] + directions*depth[valid,None])
        colors.append(view['rgb'][::2,::2][valid])
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.concatenate(positions)))
    cloud.colors = o3d.utility.Vector3dVector(np.concatenate(colors)/255.)
    return cloud.voxel_down_sample(spacing)


def run_stage(binaries, output, stage, options):
    start = time.perf_counter()
    path = output/f'{stage}.txt'
    command = [str(binaries/f'{stage}.exe'),*options,'--max-threads','4']
    with path.open('wb') as log:
        result = subprocess.run(command,cwd=output,stdout=log,stderr=subprocess.STDOUT,timeout=900)
    if result.returncode:
        raise RuntimeError(f'{stage} failed with exit code {result.returncode}. See {path}')
    elapsed = round(time.perf_counter()-start,2)
    print(stage,elapsed,'seconds',flush=True)
    return elapsed


def export_viewer(base, output, cells, colors, *, method='OpenMVS visibility-based surface reconstruction, converted to voxels',
                  inferred=()):
    source_meta = json.loads((base/'viewer.json').read_bytes())
    grid_keys = ('voxel_size_in_source_units','voxel_grid_origin','voxel_grid_to_world_rotation')
    camera_keys = ('capture_view','display_up','start_at_capture')
    meta = {key:source_meta[key] for key in (*grid_keys,*camera_keys) if key in source_meta}
    size,origin,basis = (meta[grid_keys[0]],np.asarray(meta[grid_keys[1]]),np.asarray(meta[grid_keys[2]]))
    mesh = exposed_voxel_surface(cells,colors,np.zeros(3),size)
    mesh.vertices = o3d.utility.Vector3dVector(origin+np.asarray(mesh.vertices)@basis.T)
    folder = output/'viewer'
    write_surface_assets(mesh,base,folder)
    meta.update(points=len(mesh.vertices),triangles=len(mesh.triangles),voxel_count=len(cells),method=method)
    if len(inferred):
        meta['inferred_surface_centers'] = (origin + ((np.asarray(inferred) + .5)*size)@basis.T).tolist()
    (folder/'viewer.json').write_text(json.dumps(meta),encoding='utf-8')


def rebuild(base, source, reader, manifest, original, binaries, output, *, raw_depth=False, viewer=False):
    meta,training,held,_ = reconstruction_inputs(base,source,reader,manifest)
    size = meta['voxel_size_in_source_units']
    if raw_depth:
        measured = measured_cloud(training,.70*size)
    else:
        reference = o3d.io.read_triangle_mesh(str(original/'observed-surfaces.ply'))
        surface = o3d.geometry.PointCloud(reference.vertices)
        surface.colors = reference.vertex_colors
        measured = surface.voxel_down_sample(.70*size)
    points = np.asarray(measured.points)
    supports = observed_views(points,training,.55*size)
    reliable = np.flatnonzero(supports.sum(axis=1)>=2)
    print(len(reliable),'measured points supported by at least two views, from',len(points),flush=True)
    if not len(reliable):
        raise ValueError('No surface samples agreed with two depth measurements')
    output.mkdir(parents=True,exist_ok=False)
    write_colmap_input(output/'input',measured.select_by_index(reliable),training,supports[reliable])
    binaries = binaries.resolve(strict=True)
    elapsed = {}
    elapsed['import'] = run_stage(binaries,output,'InterfaceCOLMAP',['-i','input','-o','scene.mvs'])
    elapsed['global_reconstruction'] = run_stage(
        binaries,output,'ReconstructMesh',['-i','scene.mvs','-o','stable.mvs','--close-holes','0'])
    candidate = o3d.io.read_triangle_mesh(str(output/'stable.ply'))
    if not candidate.has_triangles():
        raise RuntimeError('OpenMVS did not produce a triangle surface')
    distance, index = cKDTree(points).query(np.asarray(candidate.vertices),k=4)
    weights = 1/np.maximum(distance,.1*size)**2
    weights /= weights.sum(axis=1,keepdims=True)
    colors = (np.asarray(measured.colors)[index]*weights[:,:,None]).sum(axis=1)
    candidate.vertex_colors = o3d.utility.Vector3dVector(colors)
    candidate.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(output/'observed-surfaces.ply'),candidate):
        raise RuntimeError('Unable to export the stabilized surface')
    cells,colors,closest = voxelize_surface(candidate,size)
    np.savez_compressed(output/'voxels.npz',cells=cells,colors=colors,closest=closest)
    with np.load(original/'voxels.npz') as archived:
        before = exposed_voxel_surface(archived['cells'],archived['colors'],np.zeros(3),size)
    after = exposed_voxel_surface(cells,colors,np.zeros(3),size)
    views = evaluate_room(before,after,held,size)
    totals = {mode:{key:sum(x[mode][key] for x in views.values()) for key in ('matched','in_front','absent','samples')}
              for mode in ('previous','rebuilt')}
    report = dict(method='OpenMVS visibility-based surface reconstruction',sample_count=len(reliable),
                  sample_source='calibrated depth' if raw_depth else 'fused surface',
                  training=[v['key'] for v in training],elapsed_seconds=elapsed, totals=totals,views=views)
    (output/'geometry.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(totals,flush=True)
    if viewer:
        export_viewer(base,output,cells,colors)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','source','reader','manifest','original','binaries','output'):
        parser.add_argument(arg,type=Path)
    parser.add_argument('--raw-depth',action='store_true',help='Build the visible sample cloud directly from RGB-D')
    parser.add_argument('--export-viewer',action='store_true',help='Export the voxel comparison viewer assets')
    args = parser.parse_args()
    rebuild(args.base,args.source,args.reader,args.manifest,args.original,args.binaries,args.output,
            raw_depth=args.raw_depth,viewer=args.export_viewer)
