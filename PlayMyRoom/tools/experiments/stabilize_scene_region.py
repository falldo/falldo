"""Conditionally stabilize observed box/desk triangles; the cuboid is only a proposal."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet
from tools.experiments.refine_local_structure import load_views,TRAIN,HELD_OUT,evaluate,save_mesh,baseline_mesh
from tools.geometry.region_structure import points_from_depth,stabilize_observed_mesh
from tools.geometry.shape_geometry import project_world,rotation_matrix
from tools.geometry.scene_geometry import common_support,fit_multiview
from tools.geometry.structure_quality import assess


def run(directory,training_sequences=None,held_out=HELD_OUT,track_id='box-1',held_out_index=None,selection=None):
    training_sequences=TRAIN if training_sequences is None else training_sequences
    if len(training_sequences)<3 or held_out in training_sequences:raise ValueError('Need three training views and a separate held-out view')
    import open3d as o3d
    root=Path(directory);folder=root/'structure';folder.mkdir(exist_ok=True)
    selection_data=json.loads(Path(selection).read_bytes()) if selection else None
    overrides={int(k):v for k,v in selection_data['object_indices'].items()} if selection_data else {held_out:held_out_index} if held_out_index is not None else None
    source=root/'objects/reconstruction.json';report=json.loads(source.read_bytes());views,center=load_views(root,training_sequences+[held_out],training_sequences,track_id,overrides);desk=[];support_sources=[]
    for frame in report['frames']:
        seq=frame['sequence']
        if seq==held_out:continue
        body=(root/f'{seq:04d}.rsc').read_bytes();m,full,raw,conf,_,_=decode_packet(body);mask=np.zeros((360,640),bool)
        for obj in frame['objects']:
            if obj['category']=='desk':mask|=np.array(Image.open(root/'objects'/f'{seq:04d}'/obj['mask']))>0
        for obj in frame['objects']:
            if obj['category']!='desk':mask&=~(np.array(Image.open(root/'objects'/f'{seq:04d}'/obj['mask']))>0)
        depth=np.where(mask[::4,::4],np.where((raw>=200)&(conf>=128),raw,full),0);p=points_from_depth(m,depth)
        if len(p):desk.extend(p[np.linspace(0,len(p)-1,min(1200,len(p)),dtype=int)])
        support_sources.append(dict(sequence=seq,sha256=hashlib.sha256(body).hexdigest()))
    plane,support=common_support(np.array(desk),center);fitviews=[]
    for view in views[:-1]:
        m=view['metadata'];full,raw,conf=view['depth'];strong=(raw>=200)&(conf>=128)
        depth=np.where(view['mask'][::4,::4],np.where(strong,raw,full),0);p=points_from_depth(m,depth)
        p=p[np.linspace(0,len(p)-1,min(32,len(p)),dtype=int)];local=(p-m['camera_translation_m'])@rotation_matrix(m['camera_rotation_xyzw'])
        uv=project_world(p,m);xy=np.clip((uv/4).astype(int),[0,0],[159,89])
        fitviews.append(dict(sequence=view['sequence'],metadata=m,polygon=view['polygon'],points=p,depth_pixels=uv,
                             depth_z=-local[:,2],depth_weights=np.where(strong[xy[:,1],xy[:,0]],.8,.3)))
    fit=fit_multiview('box',fitviews,plane,center)
    if not fit['accepted']:raise ValueError('Regular box proposal failed training-view silhouette check')
    p,f=baseline_mesh(views[:-1],center,plane);save_mesh(folder/'before_planes.ply',p,f)
    model_p=np.array(fit['vertices_world_m']);model_f=np.array(fit['faces'])
    out_p,out_f,kinds,changes=stabilize_observed_mesh(p,f,model_p,model_f,plane,views[:-1])
    if not len(out_f):raise ValueError('No observed surface passed local movement limits')
    save_mesh(folder/'planes.ply',out_p,out_f);np.save(folder/'planes_kinds.npy',kinds)
    save_mesh(folder/'model_assumed.ply',model_p,model_f)
    before=evaluate(p,f,views[-1],plane,views[-1]['metadata']);after=evaluate(out_p,out_f,views[-1],plane,views[-1]['metadata'])
    result=dict(method='photo_region_gated_projection_of_observed_triangles_to_conditional_box_planes_and_support',
        physical_accuracy_verified=False,shape_quality_accepted=False,scope='one regular box candidate plus local tabletop; not general room correction',
        conditional_cuboid_assumption=True,hidden_faces_added=False,camera_pose_changed=False,user_dimensions_used_for_fitting=False,
        held_out_index_override=held_out_index,association_verified=False,
        track_id=track_id,
        region_selection=selection_data,automatic_region_association=selection_data is None,
        training_sequences=training_sequences,held_out_sequences=[held_out],held_out_used_for_support=False,fit=fit,plane=plane.tolist(),support=support,
        before=before,after=after,quality=assess(before,after),changes=changes,support_sources=support_sources,
        baseline_file='before_planes.ply',baseline_sha256=hashlib.sha256((folder/'before_planes.ply').read_bytes()).hexdigest(),
        reconstruction_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        sources=[dict(sequence=v['sequence'],source_sha256=v['source_sha256'],mask_sha256=v['mask_sha256']) for v in views],
        view_frames=[dict(sequence=v['sequence'],metadata=v['metadata']) for v in views])
    (folder/'planes_report.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['before','after']},indent=2));print('changes',{k:v for k,v in changes.items() if k!='source_face_indices'})
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--train',type=int,nargs='+',default=TRAIN);p.add_argument('--held-out',type=int,default=HELD_OUT);p.add_argument('--track',default='box-1');p.add_argument('--held-out-index',type=int);p.add_argument('--selection',type=Path);a=p.parse_args();run(a.directory,a.train,a.held_out,a.track,a.held_out_index,a.selection)
