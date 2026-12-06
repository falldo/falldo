"""Output/provenance audit, separate from physical accuracy or user acceptance."""
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np
import open3d as o3d

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'.local-output/da3-comparison'
SCAN=ROOT/'.local-output/live-scans/dc2139749b474e0cba266031deb06879'


def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    r=json.loads((OUT/'analysis.json').read_bytes())
    inf=json.loads((OUT/'inference.json').read_bytes())
    assert inf['training_sequences']==r['training_sequences']==[6,13,20,30]
    assert inf['held_out_sequence']==r['held_out_sequence']==37
    for row in inf['inputs']:
        s=row['sequence']
        assert row['packet_sha256']==sha(SCAN/f'{s:04d}.rsc')
        assert row['image_sha256']==sha(SCAN/f'objects/{s:04d}/reference.png')
    source=ROOT/'.local-output/da3-source'
    revision=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    modified=subprocess.check_output(['git','-C',str(source),'status','--porcelain'],text=True).strip()
    assert revision=='3d835ec1a5802d64a8b8b15f817a1ab54809bfe4' and not modified
    provenance=json.loads((ROOT/'.local-output/da3-model/provenance.json').read_bytes())
    for f in provenance['files']:assert sha(ROOT/'.local-output/da3-model'/f['name'])==f['sha256']
    for name in ['da3','hybrid']:
        with np.load(OUT/f'{name}.npz') as a:
            assert a['depth'].shape==(4,280,504)
            assert (a['depth']>0).all()
            for k in a.files:assert np.isfinite(a[k]).all()
    meshes=[]
    for name in r['methods']:
        mesh=o3d.io.read_triangle_mesh(str(OUT/f'{name}.ply'))
        p,f=np.asarray(mesh.vertices),np.asarray(mesh.triangles)
        assert len(p)==4*160*90 and len(f)>0 and np.isfinite(p).all()
        assert f.min()>=0 and f.max()<len(p)
        checks=r['methods'][name]
        assert checks['box_point_distance_to_rgb_reference_cm']['count']==25
        assert checks['desk_absolute_residual_to_own_plane_cm']['count']==243
        meshes.append(dict(method=name,vertices=len(p),faces=len(f),sha256=sha(OUT/f'{name}.ply')))
    audit=dict(status='provenance_arrays_camera_calibration_and_mesh_audit_passed',
               physical_accuracy_verified=False,room_generalization_verified=False,user_quality_accepted=False,
               source_revision=revision,source_modified=False,model_provenance=provenance,meshes=meshes,
               reference_hashes={n:sha(SCAN/'structure/rgb_geometry'/n) for n in ['report.json','box_depth_diagnosis.json']},
               analysis_sha256=sha(OUT/'analysis.json'),inference_sha256=sha(OUT/'inference.json'),
               evaluation_scripts={p.name:sha(p) for p in [ROOT/'tools/experiments/run_da3_comparison.py',ROOT/'tools/experiments/analyze_da3_comparison.py',ROOT/'tools/geometry/comparison_geometry.py']})
    (OUT/'validation.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('PASS: fixed input split, unchanged pinned source/weights, calibration, finite outputs and mesh indices; physical accuracy remains unverified')


if __name__=='__main__':main()
