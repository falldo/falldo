"""Declared local four-view control using unchanged upstream TSDF; not whole-room repair."""
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import open3d as o3d
from PIL import Image,ImageDraw,ImageFont
from tools.experiments.check_official_da3_tsdf import official_functions
from tools.experiments.refine_local_structure import evaluate,save_mesh
from tools.geometry.comparison_geometry import backproject,grid_faces
from tools.experiments.render_structure_review import shaded

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet


def run():
    scan=ROOT/'.local-output/live-scans/dc2139749b474e0cba266031deb06879'
    source=ROOT/'.local-output/da3-comparison/hybrid.npz';out=ROOT/'.local-output/mesh-reference-control/box4';out.mkdir(exist_ok=True)
    with np.load(source) as a:data={k:a[k].copy() for k in a.files}
    assert data['depth'].shape==(4,280,504)
    e=np.repeat(np.eye(4)[None],4,axis=0);e[:,:3]=data['extrinsics']
    ns,provenance=official_functions();start=time.perf_counter()
    volume=ns['create_tsdf_volume'](voxel_length=4/512,sdf_trunc=.04)
    mesh=ns['fuse_depth_to_tsdf'](volume,data['depth'],data['processed_images'],data['intrinsics'],e,max_depth=1000000.)
    elapsed=time.perf_counter()-start;p=np.asarray(mesh.vertices);f=np.asarray(mesh.triangles)
    if not len(f) or not np.isfinite(p).all():raise ValueError('No valid local mesh')
    mesh.compute_vertex_normals();path=out/'official-tsdf.ply';o3d.io.write_triangle_mesh(str(path),mesh)
    held=decode_packet((scan/'0037.rsc').read_bytes());meta=held[0]
    selected=json.loads((scan/'objects/region_review.json').read_bytes())['object_indices']['37']
    objects=json.loads((scan/'objects/0037/detections.json').read_bytes())['objects']
    mask_file=scan/'objects/0037'/next(o['mask'] for o in objects if o['index']==selected)
    mask=np.asarray(Image.open(mask_file))>0
    plane=np.array(json.loads((scan/'structure/rgb_geometry/box_depth_diagnosis.json').read_bytes())['desk_plane'])
    view=dict(mask=mask,depth=held[1:4])
    before_path=ROOT/'.local-output/da3-comparison/hybrid.ply'
    before=o3d.io.read_triangle_mesh(str(before_path))
    before_metrics=evaluate(np.asarray(before.vertices),np.asarray(before.triangles),view,plane,meta)
    native_points=[];native_faces=[]
    for depth,k,ext in zip(data['depth'],data['intrinsics'],data['extrinsics']):
        native_faces.append(grid_faces(depth)+sum(len(v) for v in native_points))
        native_points.append(backproject(depth,k,ext))
    native_points=np.vstack(native_points);native_faces=np.vstack(native_faces)
    native_path=out/'native-grid.ply';save_mesh(native_path,native_points,native_faces)
    native_metrics=evaluate(native_points,native_faces,view,plane,meta)
    after_metrics=evaluate(p,f,view,plane,meta)
    # Preserve both images and all metrics; no parameter/mesh changes follow this comparison.
    a=meta['texture_to_view_affine'];turns=round(np.arctan2(a[3],a[0])/(np.pi/2))%4
    rotated_mask=Image.fromarray(mask).rotate(-90*turns,expand=True);l,t,r,b=rotated_mask.getbbox();cx,cy=(l+r)/2,(t+b)/2;side=max(r-l,b-t)+80
    crop=tuple(map(int,(cx-side/2,cy-side/2,cx+side/2,cy+side/2)))
    images=[Image.open(scan/'objects/0037/reference.png').convert('RGB'),shaded(before_path,meta),shaded(native_path,meta),shaded(path,meta)]
    canvas=Image.new('RGB',(1480,565),'#101b2a');draw=ImageDraw.Draw(canvas);font='C:/Windows/Fonts/malgun.ttf'
    title=ImageFont.truetype(font,24);text=ImageFont.truetype(font,18)
    draw.text((20,14),'같은 DA3 깊이4장 · 공식 TSDF 최소 대조 · 보류37번 시점',font=title,fill='white')
    for i,(im,label) in enumerate(zip(images,['실제 사진','기존 격자160×90','같은 해상도 격자504×280','공식 TSDF · 입력504×280'])):
        x=20+i*367;draw.text((x,62),label,font=text,fill='white');canvas.paste(im.rotate(-90*turns,expand=True).crop(crop).resize((345,345),Image.Resampling.NEAREST),(x,98))
    draw.text((20,465),f"같은 원해상도 격자 → TSDF: 보류 영역 IoU {native_metrics['iou']:.1%} → {after_metrics['iou']:.1%} · 경계95백분위 {native_metrics['boundary_p95_px']:.1f} → {after_metrics['boundary_p95_px']:.1f}px",font=text,fill='#edc690')
    draw.text((20,504),'실측 정답/전체 방 검증 아님. 같은 입력·고정 공식 기준값. 평활화/도형 피팅 없음.',font=text,fill='#c4d5e1')
    canvas.save(out/'comparison.png')
    result=dict(status='declared_local_reference_control_completed',source_npz_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                training_sequences=[6,13,20,30],held_out_sequence=37,held_out_used_for_meshing=False,
                upstream=provenance,open3d=o3d.__version__,voxel_m=4/512,sdf_trunc_m=.04,seconds=elapsed,
                vertices=len(p),triangles=len(f),before=before_metrics,native_grid=native_metrics,after=after_metrics,
                user_dimensions_used=False,physical_accuracy_verified=False,user_quality_accepted=False,whole_room_validated=False,
                mesh_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                note='Earlier validated small-region DA3 input only. Current wide room59 remains rejected. No parameter tuning or postfilter.')
    (out/'report.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':run()
