"""Audit saved broad-scan provenance and exact GLB-to-browser point/color copy."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import trimesh
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet
from tools.geometry.depth_fusion import camera_matrix


def main():
    folder=ROOT/'.local-output/da3-room/room59';r=json.loads((folder/'report.json').read_bytes())
    scan=ROOT/'.local-output/live-scans'/r['session'];sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert r['total_saved_frames']==59 and r['selected_frames']==16
    assert not r['source_modified'] and r['source_revision']=='3d835ec1a5802d64a8b8b15f817a1ab54809bfe4'
    calibrations=[]
    for item in r['inputs']:
        path=scan/f'{item["sequence"]:04d}.rsc';image=folder/'inputs'/f'{item["sequence"]:04d}.jpg'
        assert sha(path)==item['packet_sha256'] and sha(image)==item['image_sha256']
        data=decode_packet(path.read_bytes());assert data[-1]==image.read_bytes()
        calibrations.append(camera_matrix(data[0]))
    rows=[]
    for run in r['runs']:
        path=folder/run['method'];scene=trimesh.load(path/'scene.glb',force='scene');points=[];colors=[]
        for node in scene.graph.nodes_geometry:
            transform,geometry=scene.graph[node];g=scene.geometry[geometry]
            if isinstance(g,trimesh.points.PointCloud):
                points.append(trimesh.transform_points(g.vertices,transform));colors.append(np.asarray(g.colors)[:,:3])
        p=np.concatenate(points).astype('<f4');c=np.concatenate(colors)
        np.testing.assert_array_equal(p,np.fromfile(path/'points.bin',dtype='<f4').reshape(-1,3))
        np.testing.assert_array_equal(c,np.fromfile(path/'colors.bin',dtype='u1').reshape(-1,3))
        assert len(p)==run['points'] and np.isfinite(p).all() and sha(path/'scene.glb')==run['source_glb_sha256']
        with np.load(path/'prediction.npz') as a:
            assert a['depth'].shape==(16,280,504) and (a['depth']>0).all()
            for name in a.files:assert np.isfinite(a[name]).all()
            if run['method']=='hybrid':
                np.testing.assert_allclose(a['extrinsics'],np.array([e[:3] for k,e in calibrations]),atol=1e-6)
                ks=np.array([k for k,e in calibrations]);ks[:,0]*=504/160;ks[:,1]*=280/90
                np.testing.assert_allclose(a['intrinsics'],ks,atol=1e-4)
        ply=trimesh.load(path/'points.ply')
        np.testing.assert_array_equal(p,np.asarray(ply.vertices).astype('<f4'))
        rows.append(dict(method=run['method'],points=len(p),browser_vertices_colors_exactly_match_official_glb=True))
    result=dict(status='input_provenance_native_arrays_calibration_glb_browser_copy_and_ply_audit_passed',
                physical_accuracy_verified=False,whole_room_coverage_verified=False,shape_quality_accepted=False,
                report_sha256=sha(folder/'report.json'),runs=rows)
    (folder/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result),flush=True)


if __name__=='__main__':main()
