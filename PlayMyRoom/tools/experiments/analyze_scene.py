"""Object candidates/instances from selected frames of one saved private live scan."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet
from tools.objects.scene_detection import SceneDetector,DETECTOR,DETECTOR_REVISION,SAM,SAM_REVISION,TEXT,turns_for,rotate_uv
from tools.geometry.shape_geometry import rotation_matrix


def frame_points(decoded,mask):
    m,full,raw,conf,_,_=decoded;h,w=full.shape
    small=mask[(np.arange(h)*mask.shape[0]/h).astype(int)[:,None],(np.arange(w)*mask.shape[1]/w).astype(int)[None,:]]
    strong=(conf>=128)&(raw>=200)&(raw<=5000)
    depth=np.where(strong,raw,full)*.001
    valid=small&(depth>=.2)&(depth<=5)
    y,x=np.where(valid);z=depth[y,x];fx,fy,cx,cy=m['depth_intrinsics_fx_fy_cx_cy']
    local=np.column_stack(((x-cx)*z/fx,(cy-y)*z/fy,-z))
    points=local@rotation_matrix(m['camera_rotation_xyzw']).T+m['camera_translation_m']
    return points,strong[y,x]


def run(directory,sequences):
    directory=Path(directory).resolve();output=directory/'objects';output.mkdir(exist_ok=True)
    detector=None;frames=[]
    for sequence in sequences:
        source=directory/f'{sequence:04d}.rsc';body=source.read_bytes();decoded=decode_packet(body);m=decoded[0]
        folder=output/f'{sequence:04d}';folder.mkdir(exist_ok=True)
        cache=folder/'detections.json';source_hash=hashlib.sha256(body).hexdigest()
        if cache.exists():
            frame=json.loads(cache.read_bytes())
            if frame.get('source_sha256')==source_hash and frame.get('detector_revision')==DETECTOR_REVISION and frame.get('text_prompt')==TEXT:
                frames.append(frame);print(f'reused {sequence}',flush=True);continue
        if detector is None: detector=SceneDetector()
        image=Image.open(io.BytesIO(decoded[-1])).convert('RGB')
        image.save(folder/'reference.png')
        detections,seconds=detector.detect(image,m)
        canvas=np.array(image).copy();items=[];palette=[(255,167,68),(80,220,190),(130,170,255),(238,116,195),(220,220,70)]
        for index,item in enumerate(detections):
            mask=item.pop('mask');Image.fromarray(mask.astype('uint8')*255).save(folder/f'mask-{index}.png')
            color=palette[index%len(palette)];canvas[mask]=(canvas[mask]*.6+np.array(color)*.4).astype('uint8')
            points,strong=frame_points(decoded,mask)
            if len(points):
                # Visible-surface summaries, not final object dimensions or complete volume.
                item.update(visible_center_m=np.median(points,axis=0).tolist(),point_count=len(points),
                    raw_point_count=int(strong.sum()),visible_low_m=np.percentile(points,5,axis=0).tolist(),
                    visible_high_m=np.percentile(points,95,axis=0).tolist())
            item.update(index=index,mask=f'mask-{index}.png',pixel_count=int(mask.sum()),color=list(color))
            items.append(item)
        turns=turns_for(m);overlay=Image.fromarray(canvas).rotate(-90*turns,expand=True);draw=ImageDraw.Draw(overlay)
        for item in items:
            x1,y1,x2,y2=item['box_xyxy'];corners=rotate_uv(np.array([[x1,y1],[x2,y2]])/image.size,turns)*overlay.size
            box=np.r_[corners.min(axis=0),corners.max(axis=0)].tolist();draw.rectangle(box,outline=tuple(item['color']),width=2)
            draw.text((box[0],box[1]),f"{item['category']} {item['index']} {item['score']:.2f}",fill='white',stroke_width=2,stroke_fill='black')
        overlay.save(folder/'overlay.png')
        frame=dict(sequence=sequence,session_id=m['session_id'],metadata=m,source_sha256=source_hash,
            detector=DETECTOR,detector_revision=DETECTOR_REVISION,sam=SAM,sam_revision=SAM_REVISION,text_prompt=TEXT,
            inference_seconds=seconds,objects=items,classification='model_candidates_not_verified_truth')
        cache.write_text(json.dumps(frame,indent=2)+'\n',encoding='utf-8');frames.append(frame)
        print(f"frame {sequence}: {[(p['category'],round(p['score'],2),p.get('point_count',0)) for p in items]}, {seconds:.1f}s",flush=True)
    report=dict(session_id=frames[0]['session_id'],frames=frames,created_at=time.time(),automatic_detection=True,
        labels_are_candidates=True,metric_accuracy_verified=False)
    (output/'scene.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--frames',type=int,nargs='+',default=[0,8,16,24,30,38]);a=p.parse_args()
    run(a.directory,a.frames)
