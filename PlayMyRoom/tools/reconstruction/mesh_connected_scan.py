"""P3 review only: same upstream TSDF for recorded Full and pose-conditioned DA3.

No smoothing, primitive fitting, confidence threshold or unknown-surface completion.
The held-out image and RGB references are used only after both meshes are fixed.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw,ImageFont
from tools.experiments.check_official_da3_tsdf import official_functions
from tools.geometry.shape_geometry import rays_world
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet
from tools.geometry.depth_fusion import camera_matrix


def stats(values):
    a=np.asarray(values,dtype=float)
    return dict(count=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(a.max())) if len(a) else None


def cast(mesh, uv, meta):
    rays=np.c_[np.broadcast_to(meta['camera_translation_m'],(len(uv),3)),rays_world(uv,meta)].astype('float32')
    scene=o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return {k:v.numpy() for k,v in scene.cast_rays(o3d.core.Tensor(rays)).items()}


def render(mesh, meta):
    w,h=meta['reference_rgb_width'],meta['reference_rgb_height'];y,x=np.indices((h,w))
    hit=cast(mesh,np.c_[x.ravel(),y.ravel()],meta);valid=np.isfinite(hit['t_hit']);ids=hit['primitive_ids'][valid].astype(int)
    p=np.asarray(mesh.vertices);f=np.asarray(mesh.triangles);c=np.asarray(mesh.vertex_colors)
    normals=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
    normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-12)
    light=np.array([-.3,.8,.4]);light/=np.linalg.norm(light)
    flat=np.tile(np.array([18,28,40],dtype='uint8'),(h*w,1));colored=flat.copy()
    flat[valid]=((.25+.7*abs(normals[ids]@light))[:,None]*[214,225,231]).astype('uint8')
    b=hit['primitive_uvs'][valid];weights=np.c_[1-b.sum(1),b]
    colored[valid]=np.clip(np.einsum('ij,ijk->ik',weights,c[f[ids]])*255,0,255).astype('uint8')
    return Image.fromarray(flat.reshape(h,w,3)),Image.fromarray(colored.reshape(h,w,3))


def run(folder,graphdir):
    if o3d.__version__!='0.19.0':raise ValueError('Use the separately validated Open3D0.19 environment')
    selection=json.loads((graphdir/'selection.json').read_bytes());evaluation=json.loads((folder/'evaluation.json').read_bytes())
    if evaluation['selection']!=selection or not evaluation['references']:raise ValueError('Need fixed selection and held-view-validated RGB references')
    train=selection['training_sequences'];held=selection['held_out_sequences'][0]
    scan=ROOT/'.local-output/live-scans'/selection['session'];out=folder/'mesh-review';out.mkdir(exist_ok=True)
    packets=[decode_packet((scan/f'{s:04d}.rsc').read_bytes()) for s in train]
    full=np.array([r[1].astype('float32')*.001 for r in packets]);colors=np.array([
        np.asarray(Image.open(io.BytesIO(r[-1])).convert('RGB').resize((full.shape[2],full.shape[1]),Image.Resampling.BILINEAR)) for r in packets])
    ks,es=zip(*(camera_matrix(r[0]) for r in packets));models={'arcore_full':dict(depth=full,processed_images=colors,intrinsics=np.array(ks),extrinsics=np.array(es))}
    with np.load(folder/'hybrid/prediction.npz') as a:models['hybrid']={k:a[k].copy() for k in a.files}
    ns,provenance=official_functions();meshes={};rows={}
    # Both meshes are fixed before accessing the held image/point coordinates.
    for name,data in models.items():
        ext=data['extrinsics'];e=np.repeat(np.eye(4)[None],len(train),axis=0);e[:,:3,:]=ext[:,:3,:]
        start=time.perf_counter();volume=ns['create_tsdf_volume'](voxel_length=4/512,sdf_trunc=.04)
        mesh=ns['fuse_depth_to_tsdf'](volume,data['depth'],data['processed_images'],data['intrinsics'],e,max_depth=1000000.)
        seconds=time.perf_counter()-start;p=np.asarray(mesh.vertices);f=np.asarray(mesh.triangles)
        if not len(f) or not np.isfinite(p).all():raise ValueError('No valid mesh; no fallback')
        mesh.compute_vertex_normals();path=out/f'{name}.ply'
        if not o3d.io.write_triangle_mesh(str(path),mesh):raise ValueError('Mesh write failed')
        saved=o3d.io.read_triangle_mesh(str(path))
        if not np.allclose(np.asarray(saved.vertices),p,atol=1e-8) or not np.array_equal(np.asarray(saved.triangles),f):raise ValueError('Mesh roundtrip changed geometry')
        meshes[name]=saved;rows[name]=dict(vertices=len(p),triangles=len(f),fusion_seconds=seconds,
            input_depth_shape=list(data['depth'].shape),mesh_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    held_packet=decode_packet((scan/f'{held:04d}.rsc').read_bytes());meta=held_packet[0]
    with np.load(graphdir/'features.npz') as a:uv=a[f'points_{held}'][[r['held_index'] for r in evaluation['references']]]
    points=np.array([r['point'] for r in evaluation['references']]);center=np.array(meta['camera_translation_m'])
    for name,mesh in meshes.items():
        hit=cast(mesh,uv,meta);valid=np.isfinite(hit['t_hit']);recovered=center+rays_world(uv[valid],meta)*hit['t_hit'][valid,None]
        rows[name]['held_rgb_reference_ray']=dict(total=len(uv),hits=int(valid.sum()),coverage=float(valid.mean()),
            distance_cm=stats(np.linalg.norm(recovered-points[valid],axis=1)*100))
    photo=Image.open(io.BytesIO(held_packet[-1])).convert('RGB');base,_=render(meshes['arcore_full'],meta);flat,color=render(meshes['hybrid'],meta)
    a=meta['texture_to_view_affine'];turns=round(np.arctan2(a[3],a[0])/(np.pi/2))%4
    images=[im.rotate(-90*turns,expand=True) for im in [photo,base,flat,color]]
    canvas=Image.new('RGB',(1440,770),'#101b2a');draw=ImageDraw.Draw(canvas);font='C:/Windows/Fonts/malgun.ttf'
    title=ImageFont.truetype(font,24);label=ImageFont.truetype(font,20);small=ImageFont.truetype(font,17)
    draw.text((20,15),'새 스캔16장 · 같은 공식 TSDF · 생성에 쓰지 않은 사진11 시점',font=title,fill='white')
    for i,(im,text) in enumerate(zip(images,['실제 사진','ARCore Full · 단색','ARCore+DA3 · 단색','ARCore+DA3 · 표면 색'])):
        x=20+i*355;draw.text((x,62),text,font=label,fill='white');im.thumbnail((335,610));canvas.paste(im,(x+(335-im.width)//2,105))
    draw.text((20,724),'실제 삼각형 표면. 평활화/도형 강제/미관측 면 채우기 없음. 물리 정확도·전체 방·게임 검증 아님.',font=small,fill='#c5d5e1')
    canvas.save(out/'comparison.png');images[0].save(out/'held-photo.png')
    result=dict(training_sequences=train,held_out_sequences=[held],held_used_for_geometry=False,upstream=provenance,
        open3d=o3d.__version__,voxel_m=4/512,sdf_trunc_m=.04,parameter_source='unchanged DA3 official 7Scenes preset',
        methods=rows,postfilter=False,smoothing=False,user_dimensions_used=False,physical_accuracy_verified=False,
        user_quality_accepted=False,whole_room_validated=False,
        evaluation_sha256=hashlib.sha256((folder/'evaluation.json').read_bytes()).hexdigest(),
        source_prediction_sha256=hashlib.sha256((folder/'hybrid/prediction.npz').read_bytes()).hexdigest(),
        note='Review candidate only; native 160x90 versus504x280, not resolution-controlled algorithm benchmark')
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(rows,indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'.local-output/da3-connected-new')
    parser.add_argument('--graph',type=Path,default=ROOT/'.local-output/scan-connectivity/9e43e62bcc6349f29ae606de8d80076a')
    args=parser.parse_args();run(args.output,args.graph)
