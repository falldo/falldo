"""P1: inspect local/return-view connections before choosing DA3 input, not a reconstruction.

Mutual ratio SIFT + robust image F, retaining spatial coverage and ARCore epipolar
disagreement as separate measurements. No camera or depth values are changed.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet
from tools.geometry.depth_fusion import camera_matrix
from tools.experiments.diagnose_da3_room import sampson,stats


def run(scan, out):
    cv2.setNumThreads(4);cv2.setRNGSeed(17)
    out.mkdir(parents=True,exist_ok=True)
    sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.012);matcher=cv2.BFMatcher()
    frames=[];features={};arrays={};pictures={}
    for path in sorted(scan.glob('*.rsc')):
        body=path.read_bytes();m,*_,jpeg=decode_packet(body);seq=m['sequence']
        image=cv2.imdecode(np.frombuffer(jpeg,dtype=np.uint8),cv2.IMREAD_COLOR);gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if image.shape[:2] != (360,640):raise ValueError('This diagnostic requires the recorded 640x360 RGB calibration')
        kp,desc=sift.detectAndCompute(gray,None);points=np.array([k.pt for k in kp],dtype=np.float32).reshape(-1,2)
        k,e=camera_matrix(m);k[0]*=4;k[1]*=4
        features[seq]=(points,desc,k,e);arrays[f'points_{seq}']=points;arrays[f'descriptors_{seq}']=desc
        hsv=cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
        hist=cv2.calcHist([hsv],[0,1],None,[16,8],[0,180,0,256]);hist=cv2.normalize(hist,hist).ravel()
        frames.append(dict(sequence=seq,sha256=hashlib.sha256(body).hexdigest(),metadata=m,
                           sharpness=float(cv2.Laplacian(gray,cv2.CV_64F).var()),feature_count=len(kp),hist=hist))
        pictures[seq]=Image.open(io.BytesIO(jpeg)).convert('RGB')
        (out/f'{seq:04d}.jpg').write_bytes(jpeg)
    # Temporal neighborhoods preserve bridging frames. Histogram return proposals only
    # propose pairs; they cannot create an edge without actual feature verification.
    pairs={(i,j) for i in range(len(frames)) for j in range(i+1,min(i+4,len(frames)))}
    for i,a in enumerate(frames):
        candidates=[(float(cv2.compareHist(a['hist'],b['hist'],cv2.HISTCMP_BHATTACHARYYA)),j)
                    for j,b in enumerate(frames) if abs(i-j)>3]
        for _,j in sorted(candidates)[:3]:pairs.add(tuple(sorted((i,j))))
    by_sequence={r['sequence']:r for r in frames};order={r['sequence']:n for n,r in enumerate(frames)}
    # Saved sequence IDs can have gaps after rejected/dropped uploads.
    pairs={tuple(sorted((frames[i]['sequence'],frames[j]['sequence']))) for i,j in pairs}
    edges=[];matches={}
    for num,(i,j) in enumerate(sorted(pairs)):
        pa,da,ka,ea=features[i];pb,db,kb,eb=features[j]
        def ratio(x,y):
            if x is None or y is None or len(x)<2 or len(y)<2:return set()
            return {(a.queryIdx,a.trainIdx) for a,b in matcher.knnMatch(x,y,k=2) if a.distance<.7*b.distance}
        forward=ratio(da,db);reverse=ratio(db,da)
        ij=np.array(sorted((a,b) for a,b in forward if (b,a) in reverse),dtype=int).reshape(-1,2)
        row=dict(a=i,b=j,mutual=len(ij),verified=0,source='temporal' if order[j]-order[i]<=3 else 'return_proposal')
        if len(ij)>=16:
            a,b=pa[ij[:,0]],pb[ij[:,1]]
            try:f,mask=cv2.findFundamentalMat(a,b,cv2.USAC_MAGSAC,1.,.999,10000)
            except cv2.error as exc:
                row['status']='degenerate_image_geometry';row['error']=str(exc).splitlines()[-1]
                edges.append(row);continue
            if f is not None and mask is not None:
                inside=mask.ravel()>0;kept=ij[inside];a,b=a[inside],b[inside]
                row['verified']=len(kept)
                if len(kept)>=16:
                    row['coverage_a']=float(cv2.contourArea(cv2.convexHull(a.astype('float32')))/(640*360))
                    row['coverage_b']=float(cv2.contourArea(cv2.convexHull(b.astype('float32')))/(640*360))
                    row['arcore_sampson_px']=stats(sampson(ka,ea,kb,eb,a,b))
                    h,hm=cv2.findHomography(a,b,cv2.RANSAC,1.,maxIters=10000,confidence=.999)
                    row['homography_support_fraction']=float(hm.sum()/len(hm)) if hm is not None else None
                    matches[f'{i}_{j}_uv']=np.c_[a,b];matches[f'{i}_{j}_indices']=kept
        edges.append(row)
        if num%40==0:print(f'pairs {num+1}/{len(pairs)}',flush=True)
    accepted=[e for e in edges if e['verified']>=16]
    adjacency={i:set() for i in features}
    for e in accepted:adjacency[e['a']].add(e['b']);adjacency[e['b']].add(e['a'])
    todo=set(adjacency);components=[]
    while todo:
        found=set();stack=[min(todo)]
        while stack:
            node=stack.pop()
            if node in found:continue
            found.add(node);stack.extend(adjacency[node]-found)
        todo-=found;components.append(sorted(found))
    components.sort(key=lambda c:(-len(c),c[0]))
    cleanframes=[{k:v for k,v in r.items() if k!='hist'} for r in frames]
    report=dict(session=scan.name,frames=cleanframes,pairs=edges,candidate_components=components,
                protocol=dict(features='SIFT2500 contrast.012, mutual ratio.7',robust_model='USAC_MAGSAC F,1px,.999',
                    support_gate=16,support_gate_scope='working diagnostic gate twice the 8-point minimum, not DA3 success/ground truth',
                    proposals='all temporal gaps<=3, plus three HSV return candidates per frame; not exhaustive all-pairs'),
                reconstruction_quality_accepted=False)
    np.savez_compressed(out/'features.npz',**arrays);np.savez_compressed(out/'matches.npz',**matches)
    (out/'graph.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    font=ImageFont.truetype('C:/Windows/Fonts/malgun.ttf',15)
    for ci,component in enumerate(components):
        if len(component)<3:continue
        sheet=Image.new('RGB',(8*160,int(np.ceil(len(component)/8))*220),'#152031');draw=ImageDraw.Draw(sheet)
        for n,seq in enumerate(component):
            im=pictures[seq];m=by_sequence[seq]['metadata'];a=m['texture_to_view_affine'];turns=round(np.arctan2(a[3],a[0])/(np.pi/2))%4
            im=im.rotate(-90*turns,expand=True);im.thumbnail((150,190));x,y=n%8*160,n//8*220
            sheet.paste(im,(x+(150-im.width)//2,y));draw.text((x+4,y+193),f'{seq} · {by_sequence[seq]["sharpness"]:.0f}',font=font,fill='white')
        sheet.save(out/f'component-{ci}.jpg')
    print(json.dumps(dict(components=components,verified_edges=len(accepted),proposals=len(pairs)),indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--scan',type=Path,default=ROOT/'.local-output/live-scans/6397d29d4a2c4fe6ac7ea3e3fafdaa79')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    run(args.scan,args.output or ROOT/'.local-output/scan-connectivity'/args.scan.name)
