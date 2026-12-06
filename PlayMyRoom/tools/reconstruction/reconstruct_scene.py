"""Associate detected candidates across saved views and fit shared box/cup shape parameters."""
import argparse
import io
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'pc-viewer'))
from live_scan import decode_packet
from tools.experiments.analyze_scene import frame_points
from tools.geometry.scene_geometry import associate,common_support,fit_multiview
from tools.geometry.shape_geometry import rotation_matrix,project_world,plane_basis
from tools.objects.scene_detection import turns_for,rotate_uv


def reconstruct(directory):
    directory=Path(directory).resolve();folder=directory/'objects';scene=json.loads((folder/'scene.json').read_bytes())
    frames=scene['frames'];tracks=associate(frames);by_sequence={f['sequence']:f for f in frames};decoded={};desk=[]
    for frame in frames:
        seq=frame['sequence'];data=decode_packet((directory/f'{seq:04d}.rsc').read_bytes());decoded[seq]=data
        mask=np.zeros((data[0]['reference_rgb_height'],data[0]['reference_rgb_width']),dtype=bool)
        for item in frame['objects']:
            if item['category']=='desk':mask|=np.array(Image.open(folder/f'{seq:04d}'/item['mask']))>0
        for item in frame['objects']:
            if item['category']!='desk':mask&=~(np.array(Image.open(folder/f'{seq:04d}'/item['mask']))>0)
        pts,strong=frame_points(data,mask)
        if len(pts):
            # Equal per-view sample limit avoids letting a close view dominate the support plane.
            desk.extend(pts[np.linspace(0,len(pts)-1,min(1200,len(pts)),dtype=int)])
    meshes=[];errors=[]
    for track in tracks:
        if track['view_count']<3:continue
        try:
            plane,support=common_support(np.asarray(desk),track['center']);views=[]
            for obs in track['observations']:
                seq=obs['sequence'];frame=by_sequence[seq];item=next(p for p in frame['objects'] if p['index']==obs['index'])
                mask=np.array(Image.open(folder/f'{seq:04d}'/item['mask']))>0;data=decoded[seq];m=data[0]
                # A clipped mask is not the complete object's silhouette; it biases dimensions.
                touches=bool(mask[:2].any() or mask[-2:].any() or mask[:,:2].any() or mask[:,-2:].any())
                if touches:
                    item['excluded_from_shape']='image_boundary_truncation';continue
                contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                contour=max(contours,key=cv2.contourArea);polygon=cv2.approxPolyDP(cv2.convexHull(contour),1.,True).reshape(-1,2)
                points,strong=frame_points(data,mask)
                # Keep finite surface samples; lower-quality Full depth has less influence.
                choose=np.linspace(0,len(points)-1,min(32,len(points)),dtype=int)
                p=points[choose];local=(p-m['camera_translation_m'])@rotation_matrix(m['camera_rotation_xyzw'])
                view=dict(sequence=seq,metadata=m,polygon=polygon,points=p,depth_pixels=project_world(p,m),
                          depth_z=-local[:,2],depth_weights=np.where(strong[choose],.8,.3))
                views.append(view)
            print(f"fitting {track['id']} from {len(views)} views",flush=True);started=time.perf_counter()
            fit=fit_multiview(track['category'],views,plane,track['center'])
            fit.update(id=track['id'],category=track['category'],support_fit=support,view_count=len(fit['views']),fit_seconds=time.perf_counter()-started,
                       color=[.84,.52,.25] if track['category']=='box' else [.72,.86,.9])
            meshes.append(fit);print(f"{track['id']}: {fit['dimensions_m']}, boundary {fit['median_boundary_px']:.2f}px, accepted={fit['accepted']}",flush=True)
        except (ValueError,IndexError) as exc:errors.append(dict(id=track['id'],reason=str(exc)))
    # One local tabletop patch, only when fitted objects supply a support plane.
    if meshes and len(desk):
        plane=np.array(meshes[0]['support_plane']);points=np.asarray(desk)
        points=points[abs(points@plane[:3]+plane[3])<.015]
        if len(points)>30:
            origin,e1,e2,n=plane_basis(plane);xy=np.column_stack(((points-origin)@e1,(points-origin)@e2))
            from scipy.spatial import ConvexHull
            hull=ConvexHull(xy);xy=xy[hull.vertices];vertices=origin+xy[:,0,None]*e1+xy[:,1,None]*e2
            faces=[[0,i,i+1] for i in range(1,len(vertices)-1)]
            meshes.insert(0,dict(id='desk-support',category='desk',kind='local_tabletop',vertices_world_m=vertices.tolist(),faces=faces,
                color=[.44,.3,.19],accepted=True,assumed_hidden_faces=True,physical_dimensions_verified=False,
                note='Local support patch; filled silhouette gaps and no legs/drawers'))
    for frame in frames:
        seq=frame['sequence'];image=Image.open(io.BytesIO(decoded[seq][-1])).convert('RGB');draw=ImageDraw.Draw(image)
        for item in frame['objects']:
            box=item['box_xyxy'];label=item.get('track_id','desk candidate')
            draw.rectangle(box,outline=tuple(item['color']),width=2)
        for mesh in meshes:
            if mesh['category']=='desk' or not mesh['accepted']:continue
            uv=project_world(mesh['vertices_world_m'],frame['metadata'])
            edges={tuple(sorted((f[i],f[(i+1)%3]))) for f in mesh['faces'] for i in range(3)}
            for a,b in edges:
                if np.isfinite(uv[[a,b]]).all():draw.line([tuple(uv[a]),tuple(uv[b])],fill=(255,165,65),width=1)
        turns=turns_for(frame['metadata']);upright=image.rotate(-90*turns,expand=True);draw=ImageDraw.Draw(upright)
        for item in frame['objects']:
            x1,y1,x2,y2=item['box_xyxy'];corners=rotate_uv(np.array([[x1,y1],[x2,y2]])/image.size,turns)*upright.size
            xy=corners.min(axis=0);draw.text(tuple(xy),item.get('track_id',item['category']),fill='white',stroke_width=2,stroke_fill='black')
        upright.save(folder/f'{seq:04d}'/'reconstruction.png')
    report=dict(session_id=scene['session_id'],coordinate_system=frames[0]['metadata'].get('coordinate_system','arcore_world_opengl_y_up'),
        pose_reference_id=frames[0]['metadata'].get('pose_reference_id'),tracks=tracks,frames=frames,meshes=meshes,errors=errors,
        automatic_labels_are_candidates=True,automatic_association_verified=False,physical_accuracy_verified=False,
        method='grounding_dino_sam_depth_association_multiview_silhouette_fit',created_at=time.time())
    (folder/'reconstruction.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    obj=[];offset=1
    for mesh in meshes:
        if not mesh['accepted']:continue
        obj.append('o '+mesh['id']);obj.extend(f'v {x:.7f} {y:.7f} {z:.7f}' for x,y,z in mesh['vertices_world_m'])
        obj.extend('f '+' '.join(str(i+offset) for i in face) for face in mesh['faces']);offset+=len(mesh['vertices_world_m'])
    (folder/'inferred_objects.obj').write_text('# Inferred primitives. Metres, Y up. Hidden faces are assumptions.\n'+'\n'.join(obj)+'\n',encoding='ascii')
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);reconstruct(p.parse_args().directory)
