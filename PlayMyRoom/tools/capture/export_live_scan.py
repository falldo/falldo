"""Recheck/replay a saved private RSC session and export observed voxel points to PLY."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'pc-viewer'))
from live_scan import VoxelMap, decode_packet


def export(directory):
    directory=Path(directory).resolve();session=json.loads((directory/'session.json').read_bytes())
    packets=sorted(directory.glob('[0-9][0-9][0-9][0-9].rsc'))
    if not packets:raise ValueError('No saved frames')
    fused=VoxelMap();previous_sequence=-1;previous_time=0;poses=[];full_current=0;timings=[];sources=[]
    for path in packets:
        body=path.read_bytes();decoded=decode_packet(body);m=decoded[0]
        if m['session_id']!=session['session_id'] or m['sequence']<=previous_sequence or int(m['frame_timestamp_ns'])<=previous_time:
            raise ValueError('Mixed sessions or non-increasing input')
        started=time.perf_counter();fused.integrate(*decoded[:5]);timings.append(time.perf_counter()-started)
        full_current+=bool(np.any(decoded[1]));poses.append(m['camera_translation_m'])
        previous_sequence=m['sequence'];previous_time=int(m['frame_timestamp_ns'])
        sources.append(dict(file=path.name,sha256=hashlib.sha256(body).hexdigest()))
    data=fused.export();ply=directory/'observed_voxels.ply'
    with ply.open('w',encoding='ascii',newline='\n') as out:
        out.write(f'ply\nformat ascii 1.0\ncomment observed_voxel_centroids units=m Y_up no_inferred_faces\nelement vertex {len(data["raw_evidence"])}\n')
        out.write('property float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for i in range(0,len(data['positions']),3):out.write(' '.join(map(str,data['positions'][i:i+3]+data['colors'][i:i+3]))+'\n')
    positions=np.array(poses)
    report=dict(session_id=session['session_id'],frame_count=len(packets),full_usable_frames=full_current,
                voxels=len(fused.cells),raw_evidence_voxels=sum(data['raw_evidence']),removed_voxels=fused.removed,
                camera_position_extent_m=np.ptp(positions,axis=0).tolist(),limited=fused.limited,
                fusion_seconds_median=float(np.median(timings)),fusion_seconds_max=max(timings),
                output_ply_sha256=hashlib.sha256(ply.read_bytes()).hexdigest(),sources=sources,
                metric_accuracy_verified=False,kind='file_geometry_replay_check_not_physical_accuracy')
    (directory/'fusion_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    return {k:v for k,v in report.items() if k!='sources'}


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path)
    print(json.dumps(export(parser.parse_args().directory),indent=2))
