"""Reconstruct observed scene surfaces without object labels or primitive shape fitting."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet,pose_reference
from tools.geometry.depth_fusion import WeightedTSDF,prepare_depth,trim_mesh
from tools.geometry.build_surface import atomic_bytes
from tools.capture.check_scan_input import audit


def fuse(directory,voxel=.0075,raw_only=False):
    directory=Path(directory).resolve();session=json.loads((directory/'session.json').read_bytes())['session_id']
    if not audit(directory)['input_liveness_ok']:raise ValueError('Fresh depth unavailable; reconstruction rejected. See input_quality_report.json')
    import open3d as o3d
    output=directory/('fusion-raw' if raw_only else 'fusion');output.mkdir(exist_ok=True)
    (output/'report.json').unlink(missing_ok=True)
    frames=[];sources=[];last_time=0;last_raw=0
    for path in sorted(directory.glob('[0-9][0-9][0-9][0-9].rsc')):
        body=path.read_bytes();frame=decode_packet(body);m=frame[0]
        if m['session_id']!=session or int(m['frame_timestamp_ns'])<=last_time:raise ValueError('Mixed session/order')
        if frames and pose_reference(m)!=pose_reference(frames[0][0]):raise ValueError('Mixed pose references')
        last_time=int(m['frame_timestamp_ns']);frames.append(frame)
        sources.append(dict(file=path.name,sha256=hashlib.sha256(body).hexdigest()))
    if len(frames)<3:raise ValueError('At least three recorded frames required')
    origin=np.array(frames[0][0]['camera_translation_m']);bounds=(origin-np.array([2.2,2.0,2.2]),origin+np.array([2.2,2.0,2.2]))
    volume=WeightedTSDF(voxel=voxel,trunc=4*voxel);timings=[];frame_stats=[];started=time.perf_counter()
    for m,full,raw,conf,rgb,jpeg in frames:
        tick=time.perf_counter();fresh=int(m['raw_timestamp_ns'])>last_raw
        depth,weight,high=prepare_depth(m,full,raw,conf,fresh_raw=fresh,raw_only=raw_only)
        last_raw=max(last_raw,int(m['raw_timestamp_ns']))
        updated=volume.integrate(m,depth,weight,high,rgb,bounds=bounds);timings.append(time.perf_counter()-tick)
        frame_stats.append(dict(sequence=m['sequence'],valid_pixels=int((depth>0).sum()),raw_pixels=int(high.sum()),new_raw=fresh,updated_voxels=updated))
        print(f"frame {m['sequence']}: {updated} voxel updates, {timings[-1]:.2f}s",flush=True)
    mesh=volume.extract();mesh,provenance,statistics=trim_mesh(mesh,frames,voxel,raw_only=raw_only)
    if not len(mesh.triangles):raise ValueError('No surface passed evidence checks')
    # JSON + binary arrays are renderer-independent; no precision loss through PLY colour parsing.
    positions=np.asarray(mesh.vertices,dtype='<f4');colors=np.asarray(mesh.vertex_colors,dtype='<f4');indices=np.asarray(mesh.triangles,dtype='<u4')
    atomic_bytes(output/'positions.bin',positions.tobytes());atomic_bytes(output/'colors.bin',colors.tobytes());atomic_bytes(output/'triangles.bin',indices.tobytes())
    atomic_bytes(output/'provenance.json',json.dumps(provenance,separators=(',',':')).encode())
    field_points,field_states,field_counts=volume.state_samples()
    atomic_bytes(output/'field_positions.bin',field_points.tobytes());atomic_bytes(output/'field_states.bin',field_states.tobytes())
    o3d.io.write_triangle_mesh(str(output/'surface.ply'),mesh,write_ascii=False)
    report=dict(schema_version=1,session_id=session,method='open3d_sparse_weighted_projective_tsdf',open3d_version=o3d.__version__,
        units='meters',coordinate_system=frames[0][0].get('coordinate_system','arcore_world_opengl_y_up'),semantic_labels_used=False,primitive_shapes_used=False,
        voxel_m=voxel,truncation_m=4*voxel,raw_only=raw_only,sources=sources,frame_count=len(frames),frames=frame_stats,
        statistics=statistics,field=volume.field_summary(),
        field_sample_counts=field_counts,field_samples=len(field_states),
        duration_seconds=time.perf_counter()-started,median_integrate_seconds=float(np.median(timings)),
        bounds_world_m=np.array(bounds).tolist(),hole_filling_applied=False,surface_smoothing_applied=False,
        view_frames=[{k:frame[0][k] for k in ['sequence','depth_width','depth_height','depth_intrinsics_fx_fy_cx_cy',
            'camera_translation_m','camera_rotation_xyzw','texture_to_view_affine']} for frame in frames],
        physical_accuracy_verified=False,notes='Fused estimated depths, not a complete/watertight map; missing is unknown. Full-only support is tentative.')
    report['output_hashes']={name:hashlib.sha256((output/name).read_bytes()).hexdigest() for name in ['positions.bin','colors.bin','triangles.bin','provenance.json','surface.ply','field_positions.bin','field_states.bin']}
    atomic_bytes(output/'report.json',(json.dumps(report,indent=2)+'\n').encode())
    print(json.dumps({**statistics,'seconds':report['duration_seconds']},indent=2),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--voxel',type=float,default=.0075);p.add_argument('--raw-only',action='store_true');a=p.parse_args();fuse(a.directory,a.voxel,a.raw_only)
