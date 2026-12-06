"""Local, explicitly assumed planar/convex proposals with held-out image/depth checks."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
os.environ.setdefault('OMP_NUM_THREADS','4')
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion,distance_transform_edt
from scipy.spatial import ConvexHull

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet
from tools.geometry.shape_geometry import fit_support_plane,project_world
from tools.geometry.depth_fusion import WeightedTSDF,prepare_depth,trim_mesh
from tools.geometry.region_structure import (mask_polygon,points_from_depth,align_to_plane,convex_envelope,
                             observed_faces,tabletop_patch,mesh_cast)
from tools.geometry.structure_quality import assess


TRAIN=[4,20,28,34]
HELD_OUT=38


def load_views(directory,sequences,training_sequences=None,track_id='box-1',object_indices=None):
    training_sequences=TRAIN if training_sequences is None else training_sequences
    source=directory/'objects/reconstruction.json';report=json.loads(source.read_bytes());views=[];centers=[]
    for seq in sequences:
        frame=next(f for f in report['frames'] if f['sequence']==seq)
        path=directory/f'{seq:04d}.rsc';data=decode_packet(path.read_bytes());m,full,raw,conf,rgb,jpeg=data
        override=(object_indices or {}).get(seq)
        obj=next(o for o in frame['objects'] if o['index']==override) if override is not None else next(o for o in frame['objects'] if o.get('track_id')==track_id)
        if seq in training_sequences:centers.append(obj['visible_center_m'])
        mask_path=directory/'objects'/f'{seq:04d}'/obj['mask'];mask=np.array(Image.open(mask_path))>0
        if mask[:2].any() or mask[-2:].any() or mask[:,:2].any() or mask[:,-2:].any():raise ValueError('Clipped object silhouette')
        polygon,solidity=mask_polygon(mask)
        desk=np.zeros_like(mask)
        for o in frame['objects']:
            om=np.array(Image.open(directory/'objects'/f'{seq:04d}'/o['mask']))>0
            if o['category']=='desk':desk|=om
        for o in frame['objects']:
            if o['category']!='desk':desk&=~(np.array(Image.open(directory/'objects'/f'{seq:04d}'/o['mask']))>0)
        views.append(dict(sequence=seq,metadata=m,original_metadata=m,mask=mask,desk_mask=desk,polygon=polygon,
                          solidity=solidity,depth=(full,raw,conf),decoded=data,
                          source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                          mask_sha256=hashlib.sha256(mask_path.read_bytes()).hexdigest()))
    center=np.median(centers,axis=0)
    return views,center


def register(views,center):
    planes=[];diagnosis=[]
    for view in views:
        full,raw,conf=view['depth'];valid=view['desk_mask'][::4,::4]&(raw>=200)&(raw<=3000)&(conf>=128)
        points=points_from_depth(view['metadata'],np.where(valid,raw,0))
        points=points[np.linalg.norm(points[:,[0,2]]-center[[0,2]],axis=1)<.3]
        plane,inside=fit_support_plane(points,threshold=.007)
        planes.append(plane)
        diagnosis.append(dict(sequence=view['sequence'],raw_samples=len(points),plane=plane.tolist(),inliers=int(inside.sum()),
                              inlier_rms_m=float(np.sqrt(np.mean((points[inside]@plane[:3]+plane[3])**2)))))
    reference=np.median([p for p,v in zip(planes,views) if v['sequence'] in TRAIN],axis=0);reference/=np.linalg.norm(reference[:3])
    for view,plane,row in zip(views,planes,diagnosis):
        view['metadata'],alignment=align_to_plane(view['original_metadata'],plane,reference,center)
        row['alignment']=alignment
    return reference,diagnosis


def boundary_metrics(predicted,target):
    intersection=np.logical_and(predicted,target).sum();union=np.logical_or(predicted,target).sum()
    p=predicted&~binary_erosion(predicted);t=target&~binary_erosion(target)
    if not p.any() or not t.any():return dict(iou=0.,boundary_median_px=None,boundary_p95_px=None)
    errors=np.r_[distance_transform_edt(~p)[t],distance_transform_edt(~t)[p]]
    return dict(iou=float(intersection/union),boundary_median_px=float(np.median(errors)),boundary_p95_px=float(np.percentile(errors,95)))


def evaluate(vertices,faces,view,plane,metadata):
    z,ids=mesh_cast(vertices,faces,metadata,scale=1);y,x=np.indices(z.shape)
    from tools.geometry.shape_geometry import rays_world
    rays=rays_world(np.column_stack((x.ravel(),y.ravel())),metadata)
    points=np.asarray(metadata['camera_translation_m'])+rays*np.where(np.isfinite(z),z,0).ravel()[:,None]
    height=(points@plane[:3]+plane[3]).reshape(z.shape)
    # Same bounded image window for both methods; discard neighboring objects outside this window.
    yy,xx=np.where(view['mask']);window=(x>=xx.min()-12)&(x<=xx.max()+12)&(y>=yy.min()-12)&(y<=yy.max()+12)
    object_mask=np.isfinite(z)&(height>.009)&window
    result=boundary_metrics(object_mask,view['mask']);full,raw,conf=view['depth']
    d=z[::4,::4];good=view['mask'][::4,::4]&(raw>=200)&(conf>=128)&np.isfinite(d)
    result.update(raw_depth_median_error_m=float(np.median(abs(d[good]-raw[good]*.001))) if good.any() else None,
                  raw_depth_samples=int(good.sum()),raw_depth_coverage=float(good.sum()/max(1,(view['mask'][::4,::4]&(raw>=200)&(conf>=128)).sum())))
    return result


def save_mesh(path,vertices,faces):
    import open3d as o3d
    mesh=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(vertices),o3d.utility.Vector3iVector(faces))
    mesh.compute_vertex_normals();o3d.io.write_triangle_mesh(str(path),mesh)


def baseline_mesh(train,center,plane):
    volume=WeightedTSDF();frames=[];last=0
    for view in train:
        data=view['decoded'];m,full,raw,conf,rgb,_=data;frames.append(data)
        d,w,h=prepare_depth(m,full,raw,conf,fresh_raw=int(m['raw_timestamp_ns'])>last);last=int(m['raw_timestamp_ns'])
        volume.integrate(m,d,w,h,rgb)
    mesh,_,_=trim_mesh(volume.extract(),frames,.0075);points=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles)
    centers=points[faces].mean(axis=1);height=centers@plane[:3]+plane[3]
    domain=(np.linalg.norm(centers[:,[0,2]]-center[[0,2]],axis=1)<.3)&(height>-.06)&(height<.2)
    visible=np.zeros(len(centers),int)
    for view in train:
        uv=np.rint(project_world(centers,view['original_metadata'])).astype(int);mask=view['mask']|view['desk_mask'];h,w=mask.shape
        good=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);i=np.flatnonzero(good)
        visible[i]+=mask[uv[i,1],uv[i,0]]
    return points,faces[domain&(visible>=2)]


def run(directory):
    directory=Path(directory);output=directory/'structure';output.mkdir(exist_ok=True)
    views,center=load_views(directory,TRAIN+[HELD_OUT]);plane,registration=register(views,center)
    train=[v for v in views if v['sequence'] in TRAIN];test=views[-1]
    heights=[]
    for view in train:
        full,raw,conf=view['depth'];d=np.where(view['mask'][::4,::4]&(raw>=200)&(conf>=128),raw,0)
        pts=points_from_depth(view['metadata'],d);height=pts@plane[:3]+plane[3]
        heights.append(float(np.percentile(height,95)))
    cap=float(np.median(heights)+.005)
    vertices,faces,bounded,info=convex_envelope(train,plane,center,max_height=cap,top_candidate=True)
    keep,votes,observations=observed_faces(vertices,faces,train,bounded)
    print('candidate cap',cap,'all/observed faces',len(faces),int(keep.sum()),flush=True)
    save_mesh(output/'envelope_assumed.ply',vertices,faces)
    if keep.sum()<2:raise ValueError('No sufficiently observed envelope faces; candidate rejected')
    box_faces=faces[keep]
    desk_p,desk_f,desk_info=tabletop_patch(plane,center,train)
    after_p=np.vstack((vertices,desk_p));after_f=np.vstack((box_faces,desk_f+len(vertices)))
    save_mesh(output/'after.ply',after_p,after_f)
    # Same four training frames, same original TSDF method, no held-out frame in the baseline either.
    before_p,before_f=baseline_mesh(train,center,plane);save_mesh(output/'before.ply',before_p,before_f)
    before=evaluate(before_p,before_f,test,plane,test['original_metadata'])
    after=evaluate(after_p,after_f,test,plane,test['metadata'])
    report=dict(method='locally_registered_depth_bounded_convex_silhouette_envelope_and_observed_table_patch',
                scope='one selected box candidate and nearby desk only',training_sequences=TRAIN,held_out_sequences=[HELD_OUT],
                held_out_support_used_for_registration=True,held_out_object_used_for_geometry=False,
                user_dimensions_used_for_fitting=False,physical_accuracy_verified=False,plane=plane.tolist(),registration=registration,
                independent_raw_height_p95_m=heights,top_cap_m=cap,convexity_assumed=True,top_parallel_to_support_assumed=True,
                before=before,after=after,observations=observations,observed_box_faces=int(keep.sum()),all_envelope_faces=len(faces),
                box_vertices=vertices.tolist(),box_faces=box_faces.tolist(),box_face_votes=votes[keep].tolist(),
                table=desk_info,shape_quality_accepted=False,quality=assess(before,after),
                sources=[dict(sequence=v['sequence'],source_sha256=v['source_sha256'],mask_sha256=v['mask_sha256']) for v in views],
                view_frames=[dict(original=v['original_metadata'],aligned=v['metadata']) for v in views])
    (output/'report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['top_cap_m','before','after','observed_box_faces']},indent=2),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);run(p.parse_args().directory)
