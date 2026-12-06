"""Render the actual rejected geometry and photo as a diagnostic figure, not a success demo."""
import argparse
import io
import json
import math
import os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from tools.geometry.region_structure import mesh_cast
from tools.experiments.refine_local_structure import load_views,TRAIN,HELD_OUT


def shaded(path,meta):
    import open3d as o3d
    mesh=o3d.io.read_triangle_mesh(str(path));p=np.asarray(mesh.vertices);f=np.asarray(mesh.triangles)
    z,ids=mesh_cast(p,f,meta);normals=np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]])
    normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-12)
    light=np.array([-.3,.8,.4]);light/=np.linalg.norm(light)
    brightness=.25+.7*abs(normals@light)
    pixels=np.full((*z.shape,3),[18,28,40],dtype='uint8');valid=np.isfinite(z)
    pixels[valid]=(brightness[ids[valid].astype(int),None]*np.array([214,225,231])).astype('uint8')
    return Image.fromarray(pixels)


def render(root,output):
    root=Path(root);folder=root/'structure';r=json.loads((folder/'planes_report.json').read_bytes())
    if r['quality']['status']!='rejected':raise ValueError('This figure is specifically a rejection review')
    train=r['training_sequences'];held_out=r['held_out_sequences'][0]
    overrides={held_out:r['held_out_index_override']} if r.get('held_out_index_override') is not None else None
    views,_=load_views(root,train+[held_out],train,r.get('track_id','box-1'),overrides);view=views[-1];meta=view['metadata']
    a=meta['texture_to_view_affine'];turns=round(math.atan2(a[3],a[0])/(math.pi/2))%4
    mask=Image.fromarray(view['mask']).rotate(-90*turns,expand=True);bbox=mask.getbbox()
    cx,cy=(bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2;side=max(bbox[2]-bbox[0],bbox[3]-bbox[1])+90
    crop=tuple(int(v) for v in (cx-side/2,cy-side/2,cx+side/2,cy+side/2))
    images=[Image.open(io.BytesIO(view['decoded'][-1])).convert('RGB'),shaded(folder/r['baseline_file'],meta),shaded(folder/'planes.ply',meta)]
    canvas=Image.new('RGB',(1120,650),'#101b2a');draw=ImageDraw.Draw(canvas)
    font='C:/Windows/Fonts/malgun.ttf';title=ImageFont.truetype(font,26);text=ImageFont.truetype(font,19);small=ImageFont.truetype(font,16)
    draw.text((25,18),'실패한 보정 후보 — 채택하지 않음',font=title,fill='#f2c28b')
    draw.text((25,61),f'보정에 쓰지 않은 장면 {held_out+1} · 같은 촬영 위치 · 3D는 단색으로 비교',font=text,fill='#c5d5e6')
    for i,(image,label) in enumerate(zip(images,['실제 사진',f'보정 전 · 동일 {len(train)}장 통합','기각한 보정 후 · 면 소실'])):
        x=20+i*368;draw.text((x,108),label,font=text,fill='white')
        image=image.rotate(-90*turns,expand=True).crop(crop).resize((344,344),Image.Resampling.NEAREST)
        canvas.paste(image,(x,142))
    before,after=r['before'],r['after']
    draw.text((25,509),f"사진상 영역 일치: {before['iou']:.0%} → {after['iou']:.0%}     Raw 비교 면적: {before['raw_depth_coverage']:.0%} → {after['raw_depth_coverage']:.0%}",font=text,fill='#f1c38e')
    draw.text((25,547),'외곽·면적·깊이를 함께 검사했다. 이 후보는 개선 기준을 통과하지 못했다.',font=text,fill='white')
    draw.text((25,588),'지표는 자동 분할 후보와의 대조이며 실측 정답이나 사용자 품질 수용을 대신하지 않는다.',font=small,fill='#abbdd0')
    canvas.save(output)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('output',type=Path);a=p.parse_args();render(a.directory,a.output)
