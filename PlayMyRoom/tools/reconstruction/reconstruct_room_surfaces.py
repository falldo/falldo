"""Fuse a calibrated RGB-D capture before converting its surfaces to room voxels."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageOps

from tools.experiments.compare_object_mesh import cast, ray_scene
from tools.objects.refine_registered_furniture import make_mesh, register
from tools.objects.scan_furniture_voxels import read_frames
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def calibrated_frame(frame, room_from_scan, scale):
    key, photo, camera, shot, pose, depth, _ = frame
    fx, fy, cx, cy, k1, k2, p1, p2 = camera.params
    h, w = depth.shape
    stride = camera.width/w
    fx, fy, cx, cy = fx/stride, fy/stride, (cx-.5)/stride, (cy-.5)/stride
    y, x = np.indices((h,w),dtype=np.float32)
    nx, ny = (x-cx)/fx, (y-cy)/fy
    radius = nx*nx+ny*ny
    distortion = 1+k1*radius+k2*radius**2
    with Image.open(photo) as image:
        rgb = np.asarray(ImageOps.contain(image.convert('RGB'),(960,960)))
    u = np.rint((fx*(nx*distortion+2*p1*nx*ny+p2*(radius+2*nx*nx))+cx)*rgb.shape[1]/w).astype(int)
    v = np.rint((fy*(ny*distortion+p1*(radius+2*ny*ny)+2*p2*nx*ny)+cy)*rgb.shape[0]/h).astype(int)
    in_photo = (u>=0)&(v>=0)&(u<rgb.shape[1])&(v<rgb.shape[0])
    valid = in_photo&(depth>.10)&(depth<5.)
    color = np.zeros((h,w,3),dtype=np.uint8)
    color[in_photo] = rgb[v[in_photo],u[in_photo]]
    eye = room_from_scan(-shot.tvec@pose)
    rotation = (room_from_scan(pose)-room_from_scan(np.zeros(3)))/scale
    world_to_camera = np.eye(4)
    world_to_camera[:3,:3] = rotation
    world_to_camera[:3,3] = -rotation@eye
    return dict(key=key, depth=np.where(valid,depth*scale,0.).astype('f4'), rgb=color, uv=(u,v),
                intrinsic=o3d.camera.PinholeCameraIntrinsic(w,h,fx,fy,cx,cy), pose=world_to_camera,
                directions=np.stack((nx,ny,np.ones_like(nx)),axis=-1)@rotation, eye=eye)


def fuse_room(frames,resolution):
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=resolution,sdf_trunc=resolution*3,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,depth_sampling_stride=1)
    for view in frames:
        data = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(view['rgb']),o3d.geometry.Image(view['depth']),
            depth_scale=1.,depth_trunc=5.,convert_rgb_to_intensity=False)
        volume.integrate(data,view['intrinsic'],view['pose'])
    return volume.extract_triangle_mesh()


def voxelize_surface(mesh, size):
    vertices = np.asarray(mesh.vertices)
    lower = np.floor(vertices.min(axis=0)/size).astype(int)-1
    upper = np.ceil(vertices.max(axis=0)/size).astype(int)+1
    grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(mesh,size,lower*size,upper*size)
    cells = np.asarray([voxel.grid_index for voxel in grid.get_voxels()])+lower
    cells = np.asarray(sorted(map(tuple,cells)))
    centers = (cells+.5)*size
    scene = ray_scene(mesh)
    match = scene.compute_closest_points(o3d.core.Tensor(centers.astype('f4')))
    triangle = np.asarray(mesh.triangles)[match['primitive_ids'].numpy()]
    uv = match['primitive_uvs'].numpy()
    colors = np.asarray(mesh.vertex_colors)[triangle]
    palette = (colors*np.column_stack((1-uv.sum(axis=1),uv))[:,:,None]).sum(axis=1).clip(0,1)
    return cells,palette,match['points'].numpy()


def evaluate_room(before, after, frames, size):
    scenes = [ray_scene(mesh) for mesh in (before,after)]
    records = {}
    for view in frames:
        depth = view['depth'][::3,::3].ravel()
        hit = depth > 0
        directions = view['directions'][::3,::3].reshape(-1,3)[hit]
        rays = np.column_stack((np.broadcast_to(view['eye'],directions.shape),directions))
        measured = depth[hit]
        report = []
        for scene in scenes:
            value,_ = cast(scene,rays)
            delta = value-measured
            report.append(dict(matched=int((abs(delta)<=1.5*size).sum()),
                               in_front=int((delta<-1.5*size).sum()), absent=int(np.isinf(value).sum()),
                               samples=len(measured)))
        records[view['key']] = dict(previous=report[0],rebuilt=report[1])
    return records


def reconstruction_inputs(base,source,reader,manifest):
    meta = json.loads((base/'viewer.json').read_bytes())
    size,origin,basis = (meta['voxel_size_in_source_units'],np.array(meta['voxel_grid_origin']),
                         np.array(meta['voxel_grid_to_world_rotation']))
    frames,shots = read_frames(source,reader,include_poses=True,manifest_path=manifest)
    scale,rotation,shift,registration = register(base,shots,size)

    def room_from_scan(points):
        return (scale*np.asarray(points)@rotation.T+shift-origin)@basis

    training = [calibrated_frame(frame,room_from_scan,scale) for frame in frames if not frame[-1]]
    held = [calibrated_frame(frame,room_from_scan,scale) for frame in frames if frame[-1]]
    return meta,training,held,registration


def reconstruct_prepared(base, output, prepared):
    meta,training,held,registration = prepared
    size = meta['voxel_size_in_source_units']
    origin = np.asarray(meta['voxel_grid_origin'])
    basis = np.asarray(meta['voxel_grid_to_world_rotation'])
    print('Fusing',len(training),'calibrated views',flush=True)
    surface = fuse_room(training,size/2)
    if not surface.has_triangles():
        raise ValueError('The capture did not produce a surface')
    output.mkdir(parents=True,exist_ok=False)
    if not o3d.io.write_triangle_mesh(str(output/'observed-surfaces.ply'),surface):
        raise RuntimeError('Could not save the fused surface')
    cells,colors,closest = voxelize_surface(surface,size)
    np.savez_compressed(output/'voxels.npz',cells=cells,colors=colors,closest=closest)
    before = make_mesh((np.fromfile(base/'points.bin','<f4').reshape(-1,4,3)-origin)@basis,
                       np.fromfile(base/'colors.bin','u1').reshape(-1,4,3))
    after = exposed_voxel_surface(cells,colors,np.zeros(3),size)
    views = evaluate_room(before,after,held,size)
    report = dict(registration=registration,training=[x['key'] for x in training],voxel_count=len(cells), views=views)
    (output/'geometry.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('Held matches',sum(x['previous']['matched'] for x in views.values()),
          sum(x['rebuilt']['matched'] for x in views.values()),flush=True)


def reconstruct(base,source,reader,manifest,output):
    reconstruct_prepared(base,output,reconstruction_inputs(base,source,reader,manifest))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','source','reader','manifest','output'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    reconstruct(args.base,args.source,args.reader,args.manifest,args.output)
