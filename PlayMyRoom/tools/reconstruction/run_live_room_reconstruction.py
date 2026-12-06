"""Adapt a saved wireless scan to the existing room and object reconstruction."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import open3d as o3d

from tools.geometry.depth_fusion import camera_matrix, prepare_depth
from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.reconstruction.rebuild_fine_room import export as export_voxel_room
from tools.reconstruction.reconstruct_room_surfaces import fuse_room, voxelize_surface
from tools.objects.recover_instance_surfaces import recover_prepared
from tools.geometry.room_grid import estimate_room_grid
from tools.geometry.room_observations import audit_floor, stabilize_room
from tools.objects.segment_room_instances import export_prepared
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet, input_quality, pose_reference


@dataclass
class ReceivedView:
    key: str
    timestamp: int
    jpeg: bytes
    raw_is_new: bool
    view: dict


def calibrated(meta, full, raw, confidence, colors, quality):
    intrinsic, pose = camera_matrix(meta)
    current = str(meta['depth_timestamp_ns']) in (str(meta['frame_timestamp_ns']),str(meta.get('rgb_timestamp_ns','')))
    if not current:
        full = np.zeros_like(full)
    fresh = quality['status'] in ('RAW_AND_FULL','RAW_ONLY')
    depth,_,strong_raw = prepare_depth(meta,full,raw,confidence,fresh_raw=fresh,depth_max=5.)
    height,width = depth.shape
    fx,fy,cx,cy = *intrinsic.diagonal()[:2],*intrinsic[:2,2]
    y,x = np.indices((height,width),dtype=float)
    axes = np.stack(((x-cx)/fx,(y-cy)/fy,np.ones_like(x)),axis=-1)
    rotation = pose[:3,:3]
    view = dict(key=f"frame_{meta['sequence']:06d}", depth=depth, raw=strong_raw, rgb=np.ascontiguousarray(colors),
                pose=pose, eye=-pose[:3,3]@rotation, directions=axes@rotation,
                intrinsic=o3d.camera.PinholeCameraIntrinsic(width,height,fx,fy,cx,cy),
                photo_size=(meta['reference_rgb_width'],meta['reference_rgb_height']))
    return view


def receive(scan, *, include_rgb_only=False):
    previous_raw = last_time = 0
    poses = set()
    frames = []
    total = 0
    for path in sorted(scan.glob('*.rsc'),key=lambda p:int(p.stem)):
        meta,full,raw,confidence,colors,jpeg = decode_packet(path.read_bytes())
        time = int(meta['frame_timestamp_ns'])
        if meta['session_id']!=scan.name or time<=last_time:
            raise ValueError('Stored frames do not have an ordered common session')
        last_time = time
        poses.add(tuple(pose_reference(meta)))
        total += 1
        quality = input_quality(meta,full,raw,confidence,previous_raw)
        previous_raw = max(previous_raw,int(meta['raw_timestamp_ns']))
        if quality['usable'] or include_rgb_only:
            view = calibrated(meta,full,raw,confidence,colors,quality)
            if include_rgb_only or np.count_nonzero(view['depth']):
                frames.append(ReceivedView(view['key'],time,jpeg,quality['status'] in ('RAW_AND_FULL','RAW_ONLY'),view))
    if len(poses)!=1 or len(frames)<5:
        raise ValueError('The run requires one trackable coordinate system and enough usable frames')
    return frames,total


def rgb_coordinates(view, photo_size):
    height,width = view['depth'].shape
    y,x = np.indices((height,width),dtype=float)
    u = np.minimum(((x+.5)*photo_size[0]/width).astype(int),photo_size[0]-1)
    v = np.minimum(((y+.5)*photo_size[1]/height).astype(int),photo_size[1]-1)
    return u,v


def camera_metadata(base, views, axes, planes, size):
    base.mkdir()
    lines = []
    pattern = np.array([[0,1],[0,2],[0,3],[0,4],[1,2],[2,3],[3,4],[4,1]]).ravel()
    for view in views:
        directions = view['directions']
        xyz = np.array([directions[0,0],directions[0,-1],directions[-1,-1],directions[-1,0]])
        lines.extend((view['eye']+np.vstack((np.zeros(3),xyz*.16)))[pattern])
    np.asarray(lines,dtype='<f4').tofile(base/'cameras.bin')
    np.tile(np.array([[40,158,194]],dtype=np.uint8),(len(lines),1)).tofile(base/'camera-colors.bin')
    first = views[0]
    y,x = np.asarray(first['depth'].shape)//2
    meta = dict(voxel_size_in_source_units=size,voxel_grid_origin=[0.,0.,0.],
                voxel_grid_to_world_rotation=axes.tolist(),room_grid_planes=planes,
                display_up=[0.,1.,0.],start_at_capture=True,
                capture_view=dict(position=first['eye'].tolist(),
                                  target=(first['eye']+first['directions'][y,x]*1.5).tolist(),up=[0,1,0]))
    (base/'viewer.json').write_text(json.dumps(meta),encoding='utf-8')
    return meta


def transform(view, axes):
    pose = view['pose'].copy()
    pose[:3,:3] = pose[:3,:3]@axes
    return {**view,'pose':pose,'eye':view['eye']@axes,'directions':view['directions']@axes}


def geometry(folder, surface, cells, colors, closest):
    folder.mkdir()
    if not o3d.io.write_triangle_mesh(str(folder/'observed-surfaces.ply'),surface):
        raise OSError('Could not save the observed room surface')
    np.savez_compressed(folder/'voxels.npz',cells=cells,colors=colors,closest=closest)


def export_floor_variant(output, meta, fitting, validation):
    baseline = output/'correction/foreground/voxels.npz'
    with np.load(baseline) as data:
        cells, colors, size, inferred = data['cells'], data['colors'], float(data['size']), data['inferred']
    levels, palette, report = stabilize_room(cells, colors, size, fitting)
    if report['floor_adjusted']:
        previous = exposed_voxel_surface(cells, colors, np.zeros(3), size)
        candidate = exposed_voxel_surface(levels, palette, np.zeros(3), size)
        report['floor_audit'] = audit_floor(previous, candidate, validation, report['floor_height'], size)
        if report['floor_audit']['passed']:
            folder = output/'floor-stabilized'
            with TemporaryDirectory(dir=output) as staging:
                # The native GLB writer needs a relative path on Windows with a non-ASCII workspace.
                staged = Path(os.path.relpath(staging))/'floor-stabilized'
                staged.mkdir()
                export_voxel_room(output/'camera-source', output/'instances', staged, meta, candidate,
                                  meta['voxel_size_in_source_units'], size, len(levels), inferred)
                staged.rename(folder)
    (output/'floor-report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('Floor', report, flush=True)


def run(scan, output, mask_python, input_check_only=False, stabilize_floor=False):
    frames,total = receive(scan)
    eyes = np.array([f.view['eye'] for f in frames])
    rotation = np.array([f.view['pose'][2,:3] for f in frames])
    headings = np.unwrap(np.arctan2(rotation[:,0],rotation[:,2]))
    status = json.loads((scan/'session.json').read_bytes())
    quality = dict(session=scan.name,frames=total,usable=len(frames),
                   fresh_raw=sum(f.raw_is_new for f in frames),
                   duration_s=(frames[-1].timestamp-frames[0].timestamp)/1e9,
                   translation_span_m=np.ptp(eyes,axis=0).tolist(),
                   heading_sweep_deg=float(np.rad2deg(np.ptp(headings))),
                   stop_reason=status.get('reason'),closed=not status.get('active',False))
    print(json.dumps(quality,ensure_ascii=True),flush=True)
    if input_check_only:
        return
    if not quality['closed']:
        raise ValueError('Wait for the receiver to close this scan before reconstruction')
    output.mkdir(parents=True,exist_ok=False)
    (output/'input-check.json').write_text(json.dumps(quality,indent=2),encoding='utf-8')
    train = [f for i,f in enumerate(frames) if i%5!=2]
    held = [f for i,f in enumerate(frames) if i%5==2]
    samples = np.unique(np.rint(np.linspace(0,len(train)-1,min(24,len(train)))).astype(int))
    images = output/'photos'
    images.mkdir()
    sources = {}
    for i in samples:
        frame = train[i]
        path = images/(frame.key+'.jpg')
        path.write_bytes(frame.jpeg)
        sources[frame.key] = str(path.relative_to(output))
    photos = output/'photos.json'
    photos.write_text(json.dumps(dict(frames=list(sources),held=[],rgb=sources)),encoding='utf-8')
    masks = output/'masks'
    command = [str(mask_python.resolve()), '-m', 'tools.objects.discover_room_masks',
               str(output.resolve()), str(photos.resolve()), str(masks.resolve())]
    mask_process = subprocess.Popen(command, cwd=ROOT)
    try:
        views = [frame.view for frame in train]
        points = []
        for view in views:
            depth = view['depth'][::3,::3]
            valid = depth>0
            points.append(view['eye']+view['directions'][::3,::3][valid]*depth[valid,None])
        cloud = np.concatenate(points)
        low,high = np.percentile(cloud,[1,99],axis=0)
        size = float(np.linalg.norm(high-low)/240)
        if size<=0:
            raise ValueError('The observed depth has no spatial extent')
        try:
            axes,planes = estimate_room_grid(cloud,size,[0,1,0])
        except ValueError as error:
            axes,planes = np.eye(3),[]
            (output/'alignment-warning.txt').write_text(str(error),encoding='utf-8')
        base = output/'camera-source'
        meta = camera_metadata(base,views,axes,planes,size)
        def ready(frame):
            view = transform(frame.view,axes)
            photo = view['photo_size']
            resized = tuple(round(d*min(1.,960/max(photo))) for d in photo)
            view['uv'] = rgb_coordinates(view,resized)
            return view
        fitting = [ready(frame) for frame in train]
        validation = [ready(frame) for frame in held]
        surface = fuse_room(fitting,size/2)
        if not surface.has_triangles():
            raise ValueError('No observed surface was produced')
        coarse,colors,closest = voxelize_surface(surface,size)
        fusion = output/'geometry'
        geometry(fusion,surface,coarse,colors,closest)
        cells,colors,_ = voxelize_surface(surface,size/2)
        baseline = output/'observed'
        baseline.mkdir()
        np.savez_compressed(baseline/'voxels.npz',cells=cells,colors=colors,size=size/2,
                            inferred=np.empty((0,3),dtype=int))
        observed = exposed_voxel_surface(cells,colors,np.zeros(3),size/2)
        observed.vertices = o3d.utility.Vector3dVector(np.asarray(observed.vertices)@axes.T)
        write_surface_assets(observed,base,baseline/'viewer')
        details = {**meta,'points':len(observed.vertices),'triangles':len(observed.triangles),
                   'voxel_count':len(cells),'voxel_size_in_source_units':size/2}
        (baseline/'viewer/viewer.json').write_text(json.dumps(details),encoding='utf-8')
        if mask_process.wait():
            raise RuntimeError('The existing object mask model could not process the saved frames')
        instances = output/'instances'
        export_prepared(base,masks,fusion,instances,meta,[view for view in fitting if view['key'] in sources])
        recover_prepared(base,baseline,instances,masks,output/'correction',1,
                         meta,fitting,validation,lambda view:view)
        if stabilize_floor:
            export_floor_variant(output,meta,fitting,validation)
    finally:
        if mask_process.poll() is None:
            mask_process.terminate()
            mask_process.wait()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--mask-python',type=Path,default=ROOT/'.local-output/shape-env/Scripts/python.exe')
    parser.add_argument('--input-check-only',action='store_true')
    parser.add_argument('--stabilize-floor',action='store_true',help='Export a separate floor variant when held depth agrees')
    run(**vars(parser.parse_args()))
