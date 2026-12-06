"""Reject missing/frozen depth before reconstruction; passing says nothing about shape accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet,input_quality


def audit(directory):
    directory=Path(directory);rows=[];last_raw=0
    for path in sorted(directory.glob('[0-9][0-9][0-9][0-9].rsc')):
        body=path.read_bytes();meta,full,raw,confidence,_,_=decode_packet(body)
        quality=input_quality(meta,full,raw,confidence,last_raw);last_raw=max(last_raw,int(meta['raw_timestamp_ns']))
        rows.append(dict(sequence=meta['sequence'],sha256=hashlib.sha256(body).hexdigest(),**quality))
    usable=sum(r['usable'] for r in rows)
    report=dict(frame_count=len(rows),usable_frames=usable,rejected_frames=len(rows)-usable,
        current_full_frames=sum(r['current_full_pixels']>=32 for r in rows),
        independent_raw_frames=sum(r['status'] in ('RAW_ONLY','RAW_AND_FULL') for r in rows),
        input_liveness_ok=usable>=3,shape_quality_accepted=False,
        reason='input_liveness_only_not_shape_validation' if usable>=3 else 'not_enough_fresh_usable_depth_frames',frames=rows)
    (directory/'input_quality_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='frames'},ensure_ascii=False))
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);r=audit(p.parse_args().directory);sys.exit(0 if r['input_liveness_ok'] else 2)
