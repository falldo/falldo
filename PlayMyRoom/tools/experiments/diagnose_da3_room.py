"""Read-only wide-scan diagnosis: keyframe gaps, confidence loss, matched-view agreement.

Image matches are RANSAC-filtered diagnostics, not ground truth. No model rerun or
geometry correction is performed. Occlusion/repeated patterns can still affect matches.
"""
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.ndimage import map_coordinates
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet,rotation
from tools.geometry.depth_fusion import camera_matrix


def stats(a):
    a=np.asarray(a,float)
    return dict(count=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)),maximum=float(a.max())) if len(a) else None


def sampson(k1,e1,k2,e2,a,b):
    rel=e2@np.linalg.inv(e1);x,y,z=rel[:3,3]
    skew=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    f=np.linalg.inv(k2).T@skew@rel[:3,:3]@np.linalg.inv(k1)
    ah=np.c_[a,np.ones(len(a))];bh=np.c_[b,np.ones(len(b))]
    fa=ah@f.T;fb=bh@f
    return abs(np.sum(bh*fa,axis=1))/np.sqrt(np.maximum(np.sum(fa[:,:2]**2+fb[:,:2]**2,axis=1),1e-12))


def world_samples(depth,k,e,uv):
    xy=uv*np.array([depth.shape[1]/640,depth.shape[0]/360])
    d=map_coordinates(depth,[xy[:,1],xy[:,0]],order=1,mode='nearest')
    ks=k.copy();ks[0]*=640/depth.shape[1];ks[1]*=360/depth.shape[0]
    cam=np.c_[(uv[:,0]-ks[0,2])*d/ks[0,0],(uv[:,1]-ks[1,2])*d/ks[1,1],d]
    return (cam-e[:3,3])@e[:3,:3]


def run():
    folder=ROOT/'.local-output/da3-room/room59';r=json.loads((folder/'report.json').read_bytes())
    scan=ROOT/'.local-output/live-scans'/r['session'];metas=[];features=[];blur=[]
    cv2.setNumThreads(4)
    sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.012)
    for row in r['inputs']:
        seq=row['sequence'];m=decode_packet((scan/f'{seq:04d}.rsc').read_bytes())[0];metas.append(m)
        rgb=cv2.imdecode(np.fromfile(folder/'inputs'/f'{seq:04d}.jpg',dtype=np.uint8),cv2.IMREAD_COLOR)
        gray=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY);kp,des=sift.detectAndCompute(gray,None)
        features.append((np.array([k.pt for k in kp]),des))
        blur.append(dict(sequence=seq,laplacian_variance=float(cv2.Laplacian(gray,cv2.CV_64F).var()),sift_keypoints=len(kp)))
    poses=np.array([camera_matrix(m)[1] for m in metas]);ks=np.array([camera_matrix(m)[0] for m in metas]);ks[:,0]*=4;ks[:,1]*=4
    directions=np.array([-rotation(m['camera_rotation_xyzw'])[:,2] for m in metas])
    gap=np.diff([int(m['frame_timestamp_ns']) for m in metas])/1e9
    angle=np.rad2deg(np.arccos(np.clip(np.sum(directions[:-1]*directions[1:],axis=1),-1,1)))
    models={};summary={}
    for name in ['da3','hybrid']:
        with np.load(folder/name/'prediction.npz') as a:models[name]={k:a[k].copy() for k in a.files}
        a=models[name];threshold=np.percentile(a['conf'],40)
        summary[name]=dict(global_confidence_threshold=float(threshold),retained_pixels_per_view=[float((c>=threshold).mean()) for c in a['conf']],
                           relative_focal_range_fx=[float(a['intrinsics'][:,0,0].min()),float(a['intrinsics'][:,0,0].max())])
    pairs=[];errors={n:[] for n in ['da3','hybrid']};epipolar=[]
    matcher=cv2.BFMatcher()
    for i in range(len(metas)-1):
        p,d=features[i];q,e=features[i+1]
        ab=matcher.knnMatch(d,e,k=2);ba=matcher.knnMatch(e,d,k=2)
        good_b={(x.queryIdx,x.trainIdx) for x,y in ba if x.distance<.7*y.distance}
        matches=[x for x,y in ab if x.distance<.7*y.distance and (x.trainIdx,x.queryIdx) in good_b]
        aa=np.array([p[x.queryIdx] for x in matches]);bb=np.array([q[x.trainIdx] for x in matches])
        row=dict(sequences=[metas[i]['sequence'],metas[i+1]['sequence']],gap_seconds=float(gap[i]),view_angle_degrees=float(angle[i]),mutual_matches=len(matches))
        if len(matches)<16:row['status']='insufficient_matches';pairs.append(row);continue
        f,inliers=cv2.findFundamentalMat(aa,bb,cv2.USAC_MAGSAC,1.,.999,10000)
        if f is None or inliers is None:row['status']='no_fundamental_model';pairs.append(row);continue
        inside=inliers.ravel()>0;aa,bb=aa[inside],bb[inside];row['image_fundamental_inliers']=len(aa)
        ep=sampson(ks[i],poses[i],ks[i+1],poses[i+1],aa,bb);epipolar.extend(ep)
        row['arcore_epipolar_px']=stats(ep);row['methods']={}
        for name,a in models.items():
            source=world_samples(a['depth'][i],a['intrinsics'][i],a['extrinsics'][i],aa)
            target_e=a['extrinsics'][i+1];cam=source@target_e[:3,:3].T+target_e[:3,3]
            k=a['intrinsics'][i+1].copy();k[0]*=640/a['depth'].shape[2];k[1]*=360/a['depth'].shape[1]
            valid=cam[:,2]>0
            uv=cam[valid,:2]/cam[valid,2,None]*np.array([k[0,0],k[1,1]])+np.array([k[0,2],k[1,2]])
            err=np.linalg.norm(uv-bb[valid],axis=1);errors[name].extend(err)
            row['methods'][name]=dict(depth_point_to_matched_target_pixel_error=stats(err))
        pairs.append(row)
    # Compare the temporal subsampling decision against the original adjacent photographs.
    cache={row['sequence']:f for row,f in zip(r['inputs'],features)}
    original=[];all_metas=[]
    for path in sorted(scan.glob('*.rsc')):
        decoded=decode_packet(path.read_bytes());seq=decoded[0]['sequence'];all_metas.append(decoded[0])
        if seq not in cache:
            rgb=cv2.imdecode(np.frombuffer(decoded[-1],dtype=np.uint8),cv2.IMREAD_COLOR)
            kp,des=sift.detectAndCompute(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),None)
            cache[seq]=(np.array([k.pt for k in kp]),des)
    for left,right in zip(all_metas[:-1],all_metas[1:]):
        _,a=cache[left['sequence']];_,b=cache[right['sequence']]
        ab=matcher.knnMatch(a,b,k=2);ba=matcher.knnMatch(b,a,k=2)
        reverse={(x.queryIdx,x.trainIdx) for x,y in ba if x.distance<.7*y.distance}
        count=sum(x.distance<.7*y.distance and (x.trainIdx,x.queryIdx) in reverse for x,y in ab)
        original.append(dict(sequences=[left['sequence'],right['sequence']],mutual_matches=int(count)))
    all_directions=np.array([-rotation(m['camera_rotation_xyzw'])[:,2] for m in all_metas])
    original_angles=np.rad2deg(np.arccos(np.clip(np.sum(all_directions[:-1]*all_directions[1:],axis=1),-1,1)))
    output=dict(scope='diagnostic correspondences, no ground truth or correction; repeated texture/occlusions may remain',
                selection_control=dict(selected_adjacent_mutual_matches=stats([p['mutual_matches'] for p in pairs]),
                    original_adjacent_mutual_matches=stats([p['mutual_matches'] for p in original]),
                    original_consecutive_view_angle_degrees=stats(original_angles),original_pairs=original,
                    caveat='SIFT count is evidence about overlap/appearance, not the DA3 attention correspondences or a proof all 59 views will work'),
                keyframe_time_gap_seconds=stats(gap),consecutive_view_angle_degrees=stats(angle),
                selected_image_quality=blur,confidence=summary,pairs=pairs,
                arcore_epipolar_px=stats(epipolar),reprojection_px={n:stats(a) for n,a in errors.items()},
                physical_accuracy_verified=False,shape_quality_accepted=False)
    (folder/'diagnosis.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k not in ['pairs','selected_image_quality']},indent=2))


if __name__=='__main__':run()
