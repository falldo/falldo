"""Review-only completion of visible planar face candidates, never confirmed measurements."""
import argparse
import hashlib
import json
import os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
from tools.geometry.region_structure import observed_faces,tabletop_patch,face_planes
from tools.experiments.refine_local_structure import load_views,evaluate,save_mesh


def run(root,tolerance=.025):
    root=Path(root);folder=root/'structure';source=folder/'planes_report.json';r=json.loads(source.read_bytes())
    selection=r.get('region_selection');overrides={int(k):v for k,v in selection['object_indices'].items()} if selection else None
    train=r['training_sequences'];held=r['held_out_sequences'][0]
    views,center=load_views(root,train+[held],train,r.get('track_id','box-1'),overrides)
    vertices=np.array(r['fit']['vertices_world_m']);faces=np.array(r['fit']['faces']);plane=np.array(r['plane'])
    keep,votes,details=observed_faces(vertices,faces,views[:-1],np.zeros(len(faces),bool),tolerance=tolerance)
    if not keep.any():raise ValueError('No face passed the requested compatibility tolerance; no inferred surface exported')
    desk_p,desk_f,desk_info=tabletop_patch(plane,center,views[:-1]);p=np.vstack((vertices,desk_p));f=np.vstack((faces[keep],desk_f+len(vertices)))
    save_mesh(folder/'inferred_visible.ply',p,f)
    metrics=evaluate(p,f,views[-1],plane,views[-1]['metadata'])
    groups,labels=face_planes(vertices,faces)
    result=dict(status='estimated_candidate_with_depth_conflict_needs_review',scope='one manually reviewed regular box and local tabletop',
        observed_surface_correction_accepted=False,user_shape_quality_accepted=False,physical_accuracy_verified=False,
        coordinate_system=views[0]['metadata'].get('coordinate_system','arcore_world_opengl_y_up'),
        source_report_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),raw_depth_compatibility_tolerance_m=tolerance,
        warning='All completed faces are inferred. Raw agreement is worse than the input; do not treat as confirmed geometry.',
        hidden_model_faces_exported=False,all_exported_surfaces_are_estimates=True,
        face_triangles=int(keep.sum()),face_groups=len(set(labels[keep].tolist())),face_support_views=votes[keep].tolist(),
        depth_compatibility=details,table=desk_info,dimensions_m=r['fit']['dimensions_m'],metrics=metrics,baseline_metrics=r['before'],
        training_sequences=train,held_out_sequences=[held],region_selection=selection,
        box_vertices=vertices.tolist(),box_faces=faces[keep].tolist(),view_metadata=views[-1]['metadata'],
        model_generation='conditional cuboid fit jointly using silhouettes, support and depth; shown only on faces compatible in two views',
        input_model_is_same_as_projection_candidate=True,estimated_completion_is_separate_from_rejected_vertex_relocation=True)
    (folder/'inferred_report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','face_groups','dimensions_m','metrics']},indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--tolerance',type=float,default=.025);a=p.parse_args();run(a.directory,a.tolerance)
