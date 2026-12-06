"""Saved wide-scan keyframes -> DA3 -> upstream colored point-cloud GLB.

No local mesh generation, depth averaging, object fitting or image-resolution reduction.
The browser copy of points is taken from the exported GLB, not a different reconstruction.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]


def run(args):
    os.environ['MPLCONFIGDIR']=str(ROOT/'.local-output/da3-mpl-cache')
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_HUB_DISABLE_TELEMETRY']='1'
    os.environ['OMP_NUM_THREADS']='4'
    sys.path.insert(0,str(ROOT/'pc-viewer'));sys.path.insert(0,str(ROOT/'.local-output/da3-source/src'))
    import numpy as np
    import psutil
    import torch
    import trimesh
    from PIL import Image,ImageDraw,ImageFont
    from live_scan import decode_packet
    from tools.geometry.depth_fusion import camera_matrix
    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.export.glb import export_to_glb
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    paths=sorted(args.scan.glob('*.rsc'))
    if not paths:raise ValueError('No saved packets')
    selection=json.loads(args.selection.read_bytes()) if args.selection else None
    if selection:
        if selection['session']!=args.scan.name:raise ValueError('Selection session mismatch')
        wanted=selection['training_sequences']
        if len(wanted)!=len(set(wanted)) or not 2<=len(wanted)<=24:raise ValueError('Invalid declared input set')
        if set(wanted)&set(selection.get('held_out_sequences',[])):raise ValueError('Held-out image entered inference')
        selected=np.array([next(i for i,p in enumerate(paths) if int(p.stem)==s) for s in wanted])
    else:
        selected=np.unique(np.round(np.linspace(0,len(paths)-1,min(args.max_views,len(paths)))).astype(int))
    calibrated = {}
    input_hashes = {}
    if args.colmap:
        import pycolmap

        model = pycolmap.Reconstruction(args.colmap / 'sparse')
        calibrated = {model.images[i].name: model.images[i] for i in model.reg_image_ids()}
        manifest = args.colmap.parent / 'sfm.json'
        if manifest.is_file():
            input_hashes = json.loads(manifest.read_bytes())['input_sha256']
        missing = {f'{int(paths[i].stem):04d}.jpg' for i in selected} - calibrated.keys()
        if missing:
            raise ValueError(f'COLMAP has no calibrated image for {sorted(missing)}')
    args.output.mkdir(parents=True,exist_ok=True);inputs=args.output/'inputs';inputs.mkdir(exist_ok=True)
    images=[];intrinsics=[];extrinsics=[];sources=[];thumbs=[]
    recorded_first_pose = None
    for i in selected:
        path=paths[i];m,*_,jpeg=decode_packet(path.read_bytes())
        photo=inputs/f'{m["sequence"]:04d}.jpg'
        k,e=camera_matrix(m);k[0]*=m['reference_rgb_width']/m['depth_width'];k[1]*=m['reference_rgb_height']/m['depth_height']
        if recorded_first_pose is None:
            recorded_first_pose = e.copy()
        if calibrated:
            registered = calibrated[photo.name]
            if input_hashes and input_hashes.get(photo.name) != hashlib.sha256(jpeg).hexdigest():
                raise ValueError(f'{photo.name} does not originate in the selected scan')
            camera = registered.camera
            if camera.model.name not in {'PINHOLE', 'SIMPLE_PINHOLE'}:
                raise ValueError(f'{photo.name} needs an undistorted pinhole camera')
            jpeg_undistorted = (args.colmap / 'images' / photo.name).read_bytes()
            if Image.open(io.BytesIO(jpeg_undistorted)).size != (camera.width, camera.height):
                raise ValueError(f'{photo.name} does not match its COLMAP calibration')
            photo.write_bytes(jpeg_undistorted)
            k = camera.calibration_matrix()
            e = np.eye(4)
            e[:3] = registered.cam_from_world().matrix()
        else:
            photo.write_bytes(jpeg)
        images.append(str(photo.resolve()));intrinsics.append(k);extrinsics.append(e)
        sources.append(dict(sequence=m['sequence'],packet_sha256=sha(path),image_sha256=sha(photo),
                            frame_timestamp_ns=m['frame_timestamp_ns'],coordinate_system=m.get('coordinate_system'),
                            camera_translation_m=m['camera_translation_m']))
        im=Image.open(io.BytesIO(jpeg)).convert('RGB');a=m['texture_to_view_affine']
        turns=round(np.arctan2(a[3],a[0])/(np.pi/2))%4
        im=im.rotate(-90*turns,expand=True);im.thumbnail((160,190));thumbs.append(im)
    sheet=Image.new('RGB',(8*170,int(np.ceil(len(selected)/8))*220),'#152031');d=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',15)
    for i,(im,source) in enumerate(zip(thumbs,sources)):
        x,y=(i%8)*170,(i//8)*220;sheet.paste(im,(x+(160-im.width)//2,y));d.text((x+5,y+195),str(source['sequence']),font=font,fill='white')
    sheet.save(args.output/'selected-frames.jpg')
    model_dir=args.model_dir;source=ROOT/'.local-output/da3-source'
    model_name = json.loads((model_dir/'config.json').read_bytes())['model_name']
    provenance = model_dir/'provenance.json'
    report=dict(session=args.scan.name,total_saved_frames=len(paths),selected_frames=len(selected),inputs=sources,
                model='DA3-Small' if model_name == 'da3-small' else model_name,device='cpu',threads=4,process_res=504,
                selection=selection or 'uniform temporal keyframes over the entire saved session, no object-specific ROI',
                selection_sha256=sha(args.selection) if args.selection else None,
                coverage='desk/bookcase/floor/wall area; not independently verified whole-room or 360-degree coverage',
                model_provenance=json.loads(provenance.read_bytes()) if provenance.exists() else {
                    'weights_sha256': sha(model_dir/'model.safetensors'), 'config_sha256': sha(model_dir/'config.json')},
                colmap_workspace=str(args.colmap.resolve()) if args.colmap else None,
                source_revision=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip(),
                source_modified=bool(subprocess.check_output(['git','-C',str(source),'status','--porcelain'],text=True).strip()),
                official_export=dict(conf_thresh_percentile=40,num_max_points=3000000,show_cameras=True),runs=[])
    if report['source_modified']:raise ValueError('Upstream source unexpectedly modified')
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f'Loading model for {len(selected)} of {len(paths)} frames',flush=True)
    start=time.perf_counter();model=DepthAnything3.from_pretrained(str(model_dir),local_files_only=True).to('cpu').eval()
    report['model_load_seconds']=time.perf_counter()-start
    for method in args.methods:
        folder=args.output/method;folder.mkdir(exist_ok=True)
        kwargs={} if method.startswith('da3') else dict(intrinsics=np.asarray(intrinsics,dtype=np.float32),
                    extrinsics=np.asarray(extrinsics,dtype=np.float32),align_to_input_ext_scale=True)
        if method=='da3_ray':kwargs['use_ray_pose']=True
        start=time.perf_counter();print('START '+method,flush=True)
        prediction=model.inference(images,process_res=504,infer_gs=False,**kwargs)
        elapsed=time.perf_counter()-start
        arrays={n:np.asarray(getattr(prediction,n)) for n in ['depth','conf','intrinsics','extrinsics','processed_images']}
        assert all(np.isfinite(a).all() for a in arrays.values()) and (arrays['depth']>0).all()
        np.savez_compressed(folder/'prediction.npz',**arrays)
        start=time.perf_counter()
        export_to_glb(prediction,str(folder),num_max_points=3000000,show_cameras=True)
        export_seconds=time.perf_counter()-start
        scene=trimesh.load(folder/'scene.glb',force='scene')
        clouds=[];colors=[];camera_lines=[];camera_colors=[]
        for node in scene.graph.nodes_geometry:
            transform,geometry=scene.graph[node];g=scene.geometry[geometry]
            points=trimesh.transform_points(g.vertices,transform)
            if isinstance(g,trimesh.points.PointCloud):
                clouds.append(points);colors.append(np.asarray(g.colors)[:,:3])
            elif isinstance(g,trimesh.path.Path3D):
                for j,entity in enumerate(g.entities):
                    ids=entity.points
                    for left,right in zip(ids[:-1],ids[1:]):
                        camera_lines.extend([points[left],points[right]])
                        color=np.asarray(g.colors[j])[:3] if g.colors is not None else np.array([220,100,220])
                        camera_colors.extend([color,color])
        if not clouds:raise ValueError('Official GLB contains no point cloud')
        points=np.concatenate(clouds).astype('<f4');color=np.concatenate(colors).astype('u1')
        assert np.isfinite(points).all() and len(points)==len(color)
        points.tofile(folder/'points.bin');color.tofile(folder/'colors.bin')
        np.asarray(camera_lines,dtype='<f4').tofile(folder/'cameras.bin')
        np.asarray(camera_colors,dtype='u1').tofile(folder/'camera-colors.bin')
        trimesh.points.PointCloud(points,colors=color).export(folder/'points.ply')
        display_up=np.diag([1.,-1.,-1.])@recorded_first_pose[:3,:3]@np.array([0.,1.,0.])
        row=dict(method=method,inference_seconds=elapsed,export_seconds=export_seconds,
                 display_up=display_up.tolist(),display_up_scope='viewer camera roll only, from first ARCore camera; GLB coordinates unchanged',
                 process_peak_working_set_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None),
                 depth_shape=list(arrays['depth'].shape),points=len(points),camera_line_vertices=len(camera_lines),
                 bound_min=points.min(0).tolist(),bound_max=points.max(0).tolist(),
                 metric_scale_independently_recovered=False,physical_accuracy_verified=False,
                 pointcloud_only=True,source_glb_sha256=sha(folder/'scene.glb'))
        (folder/'viewer.json').write_text(json.dumps(row,indent=2),encoding='utf-8')
        report['runs'].append(row)
        (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(row),flush=True)
    print('DONE: official exports and browser copies saved; shape quality is not automatically accepted',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scan',type=Path,default=ROOT/'.local-output/live-scans/6397d29d4a2c4fe6ac7ea3e3fafdaa79')
    p.add_argument('--output',type=Path,default=ROOT/'.local-output/da3-room/room59')
    p.add_argument('--max-views',type=int,default=16);p.add_argument('--selection',type=Path)
    p.add_argument('--methods',nargs='+',choices=['da3','da3_ray','hybrid','colmap'],default=['da3','hybrid'])
    p.add_argument('--colmap',type=Path,help='Undistorted COLMAP workspace containing images/ and sparse/')
    p.add_argument('--model-dir',type=Path,default=ROOT/'.local-output/da3-model',help='Local DA3 weights and config')
    a=p.parse_args()
    if ('colmap' in a.methods or a.colmap) and (a.methods != ['colmap'] or not a.colmap):
        p.error('Use --methods colmap with --colmap and no other methods')
    if not 2<=a.max_views<=24:raise ValueError('Use 2..24 keyframes to bound this CPU run')
    run(a)
