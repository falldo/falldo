"""Inventory stored RGB/poses without confusing stale depth with unusable photographs."""
import io
import json
from pathlib import Path
import struct
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet,rotation


def run():
    out=ROOT/'.local-output/da3-room';out.mkdir(exist_ok=True)
    sessions=[];sheets=[]
    for folder in sorted((ROOT/'.local-output/live-scans').iterdir()):
        if not folder.is_dir():continue
        paths=sorted(folder.glob('*.rsc'));frames=[];photos=[]
        for path in paths:
            body=path.read_bytes();length=struct.unpack('>I',body[4:8])[0]
            meta=json.loads(body[8:8+length]);jpeg=body[-meta['jpeg_bytes']:]
            with Image.open(io.BytesIO(jpeg)) as im:
                im.verify()
            try:decode_packet(body);error=None
            except ValueError as exc:error=str(exc)
            frames.append(dict(sequence=meta['sequence'],timestamp_ns=int(meta['frame_timestamp_ns']),
                               camera_translation_m=meta['camera_translation_m'],camera_rotation_xyzw=meta['camera_rotation_xyzw'],
                               coordinate_system=meta.get('coordinate_system'),packet_validation_error=error,
                               image_size=[meta['reference_rgb_width'],meta['reference_rgb_height']]))
            photos.append((jpeg,meta))
        if not frames:continue
        positions=np.array([f['camera_translation_m'] for f in frames])
        directions=np.array([-rotation(f['camera_rotation_xyzw'])[:,2] for f in frames])
        maxangle=np.degrees(np.arccos(np.clip(directions@directions.T,-1,1))).max()
        samples=np.unique(np.round(np.linspace(0,len(paths)-1,6)).astype(int))
        row=dict(session=folder.name,frames=len(frames),duration_seconds=(frames[-1]['timestamp_ns']-frames[0]['timestamp_ns'])/1e9,
                 position_axis_span_m=np.ptp(positions,axis=0).tolist(),maximum_view_direction_angle_degrees=float(maxangle),
                 packet_valid_frames=sum(f['packet_validation_error'] is None for f in frames),
                 samples=[frames[i]['sequence'] for i in samples],frame_metadata=frames)
        quality=folder/'input_quality_report.json'
        row['previous_depth_liveness_usable_frames']=json.loads(quality.read_bytes()).get('usable_frames') if quality.is_file() else None
        row['packet_validation_scope']='schema/pose/image integrity only; not fresh depth or physical accuracy'
        sessions.append(row)
        strip=Image.new('RGB',(1500,240),'#152031');draw=ImageDraw.Draw(strip)
        font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',16)
        draw.text((8,5),f"{folder.name} | {len(paths)} frames | {row['duration_seconds']:.1f}s | view span {maxangle:.0f} deg",font=font,fill='white')
        for col,i in enumerate(samples):
            jpeg,meta=photos[i];im=Image.open(io.BytesIO(jpeg)).convert('RGB')
            a=meta['texture_to_view_affine'];turns=round(np.arctan2(a[3],a[0])/(np.pi/2))%4
            im=im.rotate(-90*turns,expand=True);im.thumbnail((240,185))
            strip.paste(im,(col*250+(240-im.width)//2,30))
            draw.text((col*250+8,216),str(meta['sequence']),font=font,fill='white')
        sheets.append(strip)
    canvas=Image.new('RGB',(1500,240*len(sheets)),'#152031')
    for i,strip in enumerate(sheets):canvas.paste(strip,(0,i*240))
    canvas.save(out/'saved-scans.png')
    (out/'inventory.json').write_text(json.dumps(sessions,indent=2),encoding='utf-8')
    for row in sessions:print(json.dumps({k:v for k,v in row.items() if k!='frame_metadata'}),flush=True)


if __name__=='__main__':run()
