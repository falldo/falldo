"""Fixed P2 evaluation on training-only RGB triangulation with held-out view11.

All comparisons remain dependent on recorded ARCore calibration; no physical GT.
Sparse RGB points are not used to fit/rescale any predicted depth or camera.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet
from tools.geometry.depth_fusion import camera_matrix
from tools.experiments.diagnose_rgb_geometry import triangulate
from tools.geometry.shape_geometry import project_world
from tools.geometry.comparison_geometry import similarity_from_camera_frames
from tools.experiments.diagnose_da3_room import world_samples,stats


def run(folder, graphdir):
    selection=json.loads((graphdir/'selection.json').read_bytes());train=selection['training_sequences'];held=selection['held_out_sequences'][0]
    graph=json.loads((graphdir/'graph.json').read_bytes());metadata={r['sequence']:r['metadata'] for r in graph['frames']}
    features=np.load(graphdir/'features.npz');matches=np.load(graphdir/'matches.npz')
    parent={};members={}
    def find(k):
        if k not in parent:parent[k]=k;members[k]={k[0]:k[1]}
        while parent[k]!=k:parent[k]=parent[parent[k]];k=parent[k]
        return k
    edges=[r for r in graph['pairs'] if r['a'] in train and r['b'] in train and r['verified']>=16]
    for row in sorted(edges,key=lambda r:-r['verified']):
        a,b=row['a'],row['b']
        for ia,ib in matches[f'{a}_{b}_indices']:
            ka,kb=find((a,int(ia))),find((b,int(ib)))
            if ka==kb:continue
            if any(s in members[kb] and members[ka][s]!=members[kb][s] for s in members[ka]):continue
            parent[kb]=ka;members[ka].update(members.pop(kb))
    hold_map={}
    for row in graph['pairs']:
        a,b=row['a'],row['b']
        if row['verified']<16 or held not in [a,b] or not ({a,b}-{held})<=set(train):continue
        for ia,ib in matches[f'{a}_{b}_indices']:
            key=(b,int(ib)) if a==held else (a,int(ia));value=int(ia if a==held else ib)
            hold_map.setdefault(key,set()).add(value)
    refs=[];diagnostics=[]
    counts=dict(tracks_3plus=0,triangulation_failure=0,train_reprojection_failure=0,
                train_positive_depth_failure=0,train_parallax_failure=0,train_geometric_pass=0,
                held_no_match=0,held_ambiguous_match=0,held_reprojection_failure=0,held_geometric_pass=0)
    for track in members.values():
        if len(track)<3:continue
        counts['tracks_3plus']+=1
        observations=[(metadata[s],features[f'points_{s}'][idx]) for s,idx in sorted(track.items())]
        try:point,error,z,angle=triangulate(observations)
        except ValueError:
            counts['triangulation_failure']+=1;continue
        # Each rejection is counted at its first failed gate, without relaxing gates.
        if max(error)>1.:
            counts['train_reprojection_failure']+=1;continue
        if min(z)<=.1:
            counts['train_positive_depth_failure']+=1;continue
        if angle<3.:
            counts['train_parallax_failure']+=1;continue
        counts['train_geometric_pass']+=1
        candidates=set.union(*(hold_map.get((s,idx),set()) for s,idx in track.items()))
        diagnostic=dict(train_sequences=sorted(track),point=point.tolist(),held_match_count=len(candidates),
                        train_max_error_px=float(max(error)),parallax_degrees=float(angle))
        diagnostics.append(diagnostic)
        if not candidates:
            counts['held_no_match']+=1;continue
        if len(candidates)!=1:
            counts['held_ambiguous_match']+=1;continue
        ih=next(iter(candidates));uv=features[f'points_{held}'][ih];herror=float(np.linalg.norm(project_world(point[None],metadata[held])[0]-uv))
        diagnostic['held_error_px']=herror
        if herror>1.5:
            counts['held_reprojection_failure']+=1;continue
        counts['held_geometric_pass']+=1
        refs.append(dict(point=point.tolist(),track={str(s):int(idx) for s,idx in track.items()},held_index=ih,
                         held_error_px=herror,train_max_error_px=float(max(error)),parallax_degrees=float(angle)))
    np.savez_compressed(folder/'rgb-references.npz',points=np.array([r['point'] for r in refs]).reshape(-1,3))
    scan=ROOT/'.local-output/live-scans'/selection['session'];models={};target_e=np.array([camera_matrix(metadata[s])[1] for s in train])
    full=[];ks=[]
    for s in train:
        m,d,*_=decode_packet((scan/f'{s:04d}.rsc').read_bytes());full.append(d.astype(float)*.001);ks.append(camera_matrix(m)[0])
    models['arcore_full']=dict(depth=np.array(full),intrinsics=np.array(ks),extrinsics=target_e)
    for name in ['da3','da3_ray','hybrid']:
        with np.load(folder/name/'prediction.npz') as a:models[name]={n:a[n].copy() for n in a.files}
    result=dict(selection=selection,reference_protocol=dict(train_views_min=3,max_train_error_px=1.,min_parallax_degrees=3.,max_held_error_px=1.5),
                counts=counts,references=refs,training_reference_diagnostics=diagnostics,methods={},
                physical_ground_truth=False,depth_fitted_to_references=False,
                adoption=dict(accepted=False,reason='No independently held-view-validated RGB references' if not refs else
                              'Sparse diagnostics alone do not approve surface quality'))
    for name,model in models.items():
        ext=model['extrinsics'];scale,rot,shift,residual=(1.,np.eye(3),np.zeros(3),np.zeros(len(train)))
        if name.startswith('da3'):scale,rot,shift,residual=similarity_from_camera_frames(ext,target_e)
        errors=[];scatters=[];held_errors=[];track_rows=[]
        for ref in refs:
            pts=[];per=[]
            for s,idx in ref['track'].items():
                s=int(s);i=train.index(s);uv=features[f'points_{s}'][idx]
                p=world_samples(model['depth'][i],model['intrinsics'][i],ext[i],uv[None])[0]
                p=scale*p@rot.T+shift;pts.append(p)
                per.append(float(np.linalg.norm(p-ref['point'])*100))
            pts=np.array(pts);avg=pts.mean(0);errors.extend(per);scatters.extend(np.linalg.norm(pts-avg,axis=1)*100)
            uv=features[f'points_{held}'][ref['held_index']]
            he=np.linalg.norm(project_world(pts,metadata[held])-uv,axis=1);held_errors.extend(he)
            track_rows.append(dict(point=ref['point'],median_distance_cm=float(np.median(per)),median_held_error_px=float(np.median(he))))
        pair_errors=[];pair_rows=[]
        for edge in edges:
            a,b=edge['a'],edge['b'];i,j=train.index(a),train.index(b);uv=matches[f'{a}_{b}_uv'];aa,bb=uv[:,:2],uv[:,2:]
            points=world_samples(model['depth'][i],model['intrinsics'][i],ext[i],aa)
            e=ext[j];cam=points@e[:3,:3].T+e[:3,3];valid=cam[:,2]>.01
            k=model['intrinsics'][j].copy();h,w=model['depth'][j].shape;k[0]*=640/w;k[1]*=360/h
            projected=cam[valid,:2]/cam[valid,2,None]*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]
            err=np.linalg.norm(projected-bb[valid],axis=1);pair_errors.extend(err)
            pair_rows.append(dict(a=a,b=b,error_px=stats(err)))
        confidence=None
        if 'conf' in model:
            c=model['conf'];threshold=float(np.clip(1.05,np.percentile(c,40),np.percentile(c,90)))
            confidence=dict(threshold=threshold,view_retention=[dict(sequence=s,retained_fraction=float((x>=threshold).mean())) for s,x in zip(train,c)])
        result['methods'][name]=dict(rgb_reference_distance_cm=stats(errors),cross_view_radius_cm=stats(scatters),
            held_reprojection_px=stats(held_errors),training_pair_reprojection_px=stats(pair_errors),
            evaluation_scale=scale,evaluation_alignment_camera_residual_m=residual.tolist(),external_alignment=name.startswith('da3'),
            confidence=confidence,tracks=track_rows,pairs=pair_rows)
    result['files']={n:hashlib.sha256((folder/n/'prediction.npz').read_bytes()).hexdigest() for n in ['da3','da3_ray','hybrid']}
    (folder/'evaluation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('references',counts,flush=True)
    for n,r in result['methods'].items():print(n,json.dumps({k:v for k,v in r.items() if k not in ['confidence','tracks','pairs','evaluation_alignment_camera_residual_m']}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=ROOT/'.local-output/da3-connected-bookcase')
    parser.add_argument('--graph',type=Path,default=ROOT/'.local-output/scan-connectivity/6397d29d4a2c4fe6ac7ea3e3fafdaa79')
    args=parser.parse_args();run(args.output,args.graph)
