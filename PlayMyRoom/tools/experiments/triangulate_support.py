"""Check a local support plane with multi-view RGB features; no object dimensions used."""
import argparse
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
import sys
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet
from tools.geometry.depth_fusion import camera_matrix
from tools.geometry.shape_geometry import fit_support_plane


def run(directory,held_out=38):
    import cv2
    root=Path(directory);source=root/'objects/reconstruction.json';report=json.loads(source.read_bytes())
    data={};sources=[];sift=cv2.SIFT_create(nfeatures=3000,contrastThreshold=.01)
    for frame in report['frames']:
        seq=frame['sequence']
        if seq==held_out:continue
        path=root/f'{seq:04d}.rsc';body=path.read_bytes();m,*_,jpeg=decode_packet(body)
        image=np.array(Image.open(io.BytesIO(jpeg)).convert('L'));mask=np.zeros_like(image,bool)
        for obj in frame['objects']:
            if obj['category']=='desk':mask|=np.array(Image.open(root/'objects'/f'{seq:04d}'/obj['mask']))>0
        for obj in frame['objects']:
            if obj['category']!='desk':mask&=~(np.array(Image.open(root/'objects'/f'{seq:04d}'/obj['mask']))>0)
        kp,desc=sift.detectAndCompute(image,mask.astype('uint8')*255);k,e=camera_matrix(m);k[:2]*=4
        data[seq]=(m,np.array([p.pt for p in kp]),desc,k,e)
        sources.append(dict(sequence=seq,sha256=hashlib.sha256(body).hexdigest()))
    points=[];errors=[];rows=[]
    for first,second in combinations(data,2):
        a,b=data[first],data[second]
        if a[2] is None or b[2] is None or len(b[2])<2:continue
        matches=cv2.BFMatcher().knnMatch(a[2],b[2],k=2)
        good=[pair[0] for pair in matches if len(pair)==2 and pair[0].distance<.65*pair[1].distance]
        if len(good)<5:continue
        uv1=np.array([a[1][p.queryIdx] for p in good]);uv2=np.array([b[1][p.trainIdx] for p in good])
        x=cv2.triangulatePoints(a[3]@a[4][:3],b[3]@b[4][:3],uv1.T,uv2.T);x=(x[:3]/x[3]).T
        c1=x@a[4][:3,:3].T+a[4][:3,3];c2=x@b[4][:3,:3].T+b[4][:3,3];p1=c1@a[3].T;p2=c2@b[3].T
        err=np.maximum(np.linalg.norm(p1[:,:2]/p1[:,2,None]-uv1,axis=1),np.linalg.norm(p2[:,:2]/p2[:,2,None]-uv2,axis=1))
        valid=(c1[:,2]>.2)&(c1[:,2]<3)&(c2[:,2]>.2)&(err<.7)
        r1=x-a[0]['camera_translation_m'];r2=x-b[0]['camera_translation_m']
        angle=np.degrees(np.arccos(np.clip(np.sum(r1*r2,axis=1)/np.linalg.norm(r1,axis=1)/np.linalg.norm(r2,axis=1),-1,1)))
        valid&=angle>3
        points.extend(x[valid]);errors.extend(err[valid]);rows.append(dict(pair=[first,second],matches=len(good),kept=int(valid.sum())))
    points=np.array(points);unique=np.unique(np.floor(points/.003).astype(int),axis=0,return_index=True)[1]
    plane,inside=fit_support_plane(points[unique],threshold=.006)
    folder=root/'structure';folder.mkdir(exist_ok=True)
    np.savez(folder/'support_features.npz',points=points,reprojection_errors=np.array(errors))
    result=dict(plane=plane.tolist(),raw_matches=len(points),deduplicated_points=len(unique),inliers=int(inside.sum()),
                inlier_rms_m=float(np.sqrt(np.mean((points[unique][inside]@plane[:3]+plane[3])**2))),
                pairs=rows,held_out_sequence=held_out,sources=sources,reconstruction_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                method='SIFT_ratio_0.65_triangulation_reprojection_0.7px_parallax_3deg_robust_plane',physical_accuracy_verified=False)
    (folder/'support_features.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['plane','raw_matches','deduplicated_points','inliers','inlier_rms_m']},indent=2))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);run(p.parse_args().directory)
