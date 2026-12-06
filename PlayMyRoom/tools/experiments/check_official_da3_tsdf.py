"""P0 control: execute exactly the two inspected upstream TSDF functions on known geometry.

Source: ByteDance-Seed/Depth-Anything-3, Apache-2.0, pinned local dependency.
No full benchmark/GT masking/evaluation fallback is imported or executed.
"""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
import open3d as o3d

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'.local-output/da3-source'
REVISION='3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'


def official_functions():
    revision=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
    changed=subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain'],text=True).strip()
    if revision!=REVISION or changed:raise ValueError('Pinned unmodified source required')
    path=SOURCE/'src/depth_anything_3/bench/utils.py';raw=path.read_bytes();tree=ast.parse(raw)
    names={'create_tsdf_volume','fuse_depth_to_tsdf'}
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes}!=names:raise ValueError('Expected upstream functions missing')
    namespace={'np':np,'o3d':o3d}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace,dict(source_revision=revision,source_modified=False,path=str(path.relative_to(ROOT)),
                          file_sha256=hashlib.sha256(raw).hexdigest(),
                          function_ast_sha256=hashlib.sha256(ast.dump(ast.Module(body=nodes,type_ignores=[])).encode()).hexdigest(),
                          selected_functions=sorted(names),algorithm_changed=False)


def scene_with_known_plane(hole=False):
    h,w=192,256;yy,xx=np.indices((h,w));k=np.array([[220.,0,(w-1)/2],[0,220.,(h-1)/2],[0,0,1.]])
    rays=np.stack(((xx-k[0,2])/k[0,0],(yy-k[1,2])/k[1,1],np.ones((h,w))),axis=-1)
    depths=[];poses=[];colors=[]
    for x,angle in [(-.12,-10),(0.,0),(.12,10)]:
        a=np.deg2rad(angle);r=np.array([[np.cos(a),0,np.sin(a)],[0,1.,0],[-np.sin(a),0,np.cos(a)]])
        center=np.array([x,0.,0.]);world_rays=rays@r.T
        depth=(1-center[2])/world_rays[:,:,2];world=center+world_rays*depth[:,:,None]
        if hole:depth[(abs(world[:,:,0])<.12)&(abs(world[:,:,1])<.12)]=0
        e=np.eye(4);e[:3,:3]=r.T;e[:3,3]=-r.T@center
        rgb=np.stack((np.clip((world[:,:,0]+1)*100,0,255),np.full((h,w),150),np.full((h,w),180)),axis=-1).astype('uint8')
        depths.append(depth.astype('float32'));poses.append(e);colors.append(rgb)
    return np.array(depths),np.array(colors),np.repeat(k[None],3,axis=0),np.array(poses)


def center_hit(mesh):
    scene=o3d.t.geometry.RaycastingScene();scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return float(scene.cast_rays(o3d.core.Tensor([[0.,0.,0.,0.,0.,1.]],dtype=o3d.core.float32))['t_hit'].numpy()[0])


def depth_scale_probe():
    k=o3d.camera.PinholeCameraIntrinsic(64,48,50.,50.,31.5,23.5)
    depth=o3d.geometry.Image(np.full((48,64),2.,dtype=np.float32))
    result={}
    for scale in [1.,1000.]:
        cloud=o3d.geometry.PointCloud.create_from_depth_image(depth,k,np.eye(4),depth_scale=scale,depth_trunc=1000.,stride=4)
        result[str(scale)]=float(np.median(np.asarray(cloud.points)[:,2]))
    return dict(input_float_depth_m=2.,projected_median_z_by_depth_scale=result,
                scope='float-depth API behavior probe for the upstream TSDF activation issue; not a geometry workaround')


def run():
    ns,provenance=official_functions();out=ROOT/'.local-output/mesh-reference-control';out.mkdir(exist_ok=True)
    rows=[];start=time.perf_counter()
    # Source-backed indoor 7Scenes preset, on a synthetic scene with known metre units.
    voxel=4/512;trunc=.04
    for hole in [False,True]:
        data=scene_with_known_plane(hole);volume=ns['create_tsdf_volume'](voxel_length=voxel,sdf_trunc=trunc)
        mesh=ns['fuse_depth_to_tsdf'](volume,*data,max_depth=1000000.)
        p=np.asarray(mesh.vertices);f=np.asarray(mesh.triangles)
        if not len(f) or not np.isfinite(p).all():raise ValueError('Invalid control mesh')
        error=abs(p[:,2]-1.)
        if np.percentile(error,95)>=voxel:raise ValueError('Known plane depth/pose/units not recovered within one voxel')
        hit=center_hit(mesh)
        if hole and np.isfinite(hit):raise ValueError('Unobserved hole was filled')
        if not hole and (not np.isfinite(hit) or abs(hit-1.)>=voxel):raise ValueError('Plane ray depth mismatch')
        name='unknown-hole' if hole else 'known-plane';mesh.compute_vertex_normals()
        o3d.io.write_triangle_mesh(str(out/f'{name}.ply'),mesh)
        rows.append(dict(case=name,vertices=len(p),triangles=len(f),plane_z_error_p95_m=float(np.percentile(error,95)),
                         center_ray_hit_m=hit if np.isfinite(hit) else None,unknown_center_preserved=hole and not np.isfinite(hit)))
    report=dict(status='passed_known_geometry_controls',purpose='upstream TSDF geometry/units/pose and unknown-hole control, not real-room reconstruction',
                open3d=o3d.__version__,numpy=np.__version__,float_depth_probe=depth_scale_probe(),
                provenance=provenance,voxel_m=voxel,sdf_trunc_m=trunc,parameter_source='official constants.py 7Scenes preset',
                cases=rows,seconds=time.perf_counter()-start,real_room_quality_accepted=False)
    (out/'tsdf-control.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (out/f'tsdf-control-open3d-{o3d.__version__}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    try:run()
    except Exception as exc:
        out=ROOT/'.local-output/mesh-reference-control';out.mkdir(exist_ok=True)
        report=dict(status='failed_known_geometry_controls',open3d=o3d.__version__,numpy=np.__version__,
                    error=str(exc),error_type=type(exc).__name__,float_depth_probe=depth_scale_probe(),real_room_quality_accepted=False)
        (out/f'tsdf-control-open3d-{o3d.__version__}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        raise
