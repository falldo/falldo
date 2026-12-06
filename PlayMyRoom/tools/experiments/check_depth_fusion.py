"""Validate saved fusion geometry/evidence against the source RSCs, not physical accuracy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet
from tools.geometry.depth_fusion import audit_vertices


def check(folder):
    import open3d as o3d
    folder=Path(folder);report=json.loads((folder/'report.json').read_bytes())
    for name,digest in report['output_hashes'].items():
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest,name
    frames=[]
    for source in report['sources']:
        body=(folder.parent/source['file']).read_bytes()
        assert hashlib.sha256(body).hexdigest()==source['sha256']
        data=decode_packet(body);assert data[0]['session_id']==report['session_id']
        frames.append(data)
    assert len(frames)==report['frame_count']
    points=np.fromfile(folder/'positions.bin',dtype='<f4').reshape(-1,3)
    colors=np.fromfile(folder/'colors.bin',dtype='<f4').reshape(-1,3)
    faces=np.fromfile(folder/'triangles.bin',dtype='<u4').reshape(-1,3)
    assert points.shape==colors.shape and np.isfinite(points).all() and np.isfinite(colors).all()
    assert colors.min()>=0 and colors.max()<=1
    assert len(faces)>0 and faces.max()<len(points)
    stats=report['statistics']
    assert (len(points),len(faces))==(stats['kept_vertices'],stats['kept_triangles'])
    mesh=o3d.io.read_triangle_mesh(str(folder/'surface.ply'))
    np.testing.assert_allclose(mesh.vertices,points,atol=1e-6)
    np.testing.assert_array_equal(mesh.triangles,faces)
    original_points=np.asarray(mesh.vertices)
    for a,b in [(0,1),(1,2),(2,0)]:
        assert np.linalg.norm(points[faces[:,a]]-points[faces[:,b]],axis=1).max()<=3*report['voxel_m']+1e-6
    provenance=json.loads((folder/'provenance.json').read_bytes())
    raw,full,free=audit_vertices(original_points,frames)
    for name,array in [('raw_views',raw),('full_views',full),('free_contradictions',free)]:
        np.testing.assert_array_equal(provenance[name],array,err_msg=name)
    cr,cf,cc=audit_vertices(original_points[faces].mean(axis=1),frames)
    np.testing.assert_array_equal(provenance['triangle_raw_views'],cr)
    assert np.all(free<2) and np.all(cc<2)
    assert np.all(raw+full>=2) and np.all(cr+cf>=2)
    strong=np.all(raw[faces]>=2,axis=1)&(cr>=2)
    assert int(strong.sum())==stats['raw_supported_triangles']
    if report['raw_only']:assert strong.all()
    field=np.fromfile(folder/'field_positions.bin',dtype='<f4').reshape(-1,3)
    states=np.fromfile(folder/'field_states.bin',dtype='uint8')
    assert len(field)==len(states)==report['field_samples']
    assert np.isfinite(field).all() and set(states.tolist())<={0,1,2}
    assert not report['physical_accuracy_verified'] and not report['semantic_labels_used']
    assert not report['primitive_shapes_used'] and not report['hole_filling_applied']
    print(f'PASS {folder.name}: {len(frames)} source hashes, {len(points)} vertices, {len(faces)} triangles; all vertex/face evidence reprojected; no claim of physical accuracy.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);check(p.parse_args().folder)
