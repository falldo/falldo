"""Cross-view association and explicitly assumed primitive shapes, not semantic ground truth."""
import numpy as np
from scipy.optimize import linear_sum_assignment,least_squares
from scipy.spatial import ConvexHull
from tools.geometry.shape_geometry import (project_world,rotation_matrix,plane_basis,cuboid_vertices,CUBOID_FACES,
    sample_polygon,polygon_distance,cuboid_ray_depth)


def associate(frames):
    tracks=[];counts={}
    for frame in sorted(frames,key=lambda f:f['sequence']):
        objects=[p for p in frame['objects'] if p.get('point_count',0)>=10 and p['category'] in ('box','cup')]
        candidates=[t for t in tracks if t['category']!='desk']
        objects=[p for p in objects if p['category']!='desk']
        cost=np.full((len(candidates),len(objects)),1e5)
        for i,track in enumerate(candidates):
            for j,item in enumerate(objects):
                if track['category']!=item['category']:continue
                distance=np.linalg.norm(np.array(track['center'])-item['visible_center_m'])
                limit=.22 if item['category']=='cup' else .3
                if distance>limit:continue
                # A track's previous visible 3D center must project near this image candidate.
                uv=project_world([track['center']],frame['metadata'])[0]
                x1,y1,x2,y2=item['box_xyxy'];margin=max(x2-x1,y2-y1)*.6
                if not (x1-margin<=uv[0]<=x2+margin and y1-margin<=uv[1]<=y2+margin):continue
                cost[i,j]=distance
        used=set()
        if cost.size:
            ii,jj=linear_sum_assignment(cost)
            for i,j in zip(ii,jj):
                if cost[i,j]>=1e4:continue
                t=candidates[i];item=objects[j];used.add(j)
                t['observations'].append(dict(sequence=frame['sequence'],index=item['index'],center=item['visible_center_m']))
                t['center']=np.median([o['center'] for o in t['observations']],axis=0).tolist()
                item['track_id']=t['id']
        for j,item in enumerate(objects):
            if j in used:continue
            category=item['category'];counts[category]=counts.get(category,0)+1
            track=dict(id=f'{category}-{counts[category]}',category=category,center=item['visible_center_m'],
                observations=[dict(sequence=frame['sequence'],index=item['index'],center=item['visible_center_m'])])
            item['track_id']=track['id'];tracks.append(track)
    for t in tracks:
        t['view_count']=len(t['observations'])
        t['association_verified']=False
    return tracks


def common_support(points,object_center):
    """Use the largest near-horizontal local desk component; do not infer support from box top."""
    points=np.asarray(points);c=np.asarray(object_center)
    valid=(np.linalg.norm(points[:,[0,2]]-c[[0,2]],axis=1)<.65)&(points[:,1]<c[1]+.01)&(points[:,1]>c[1]-.3)
    pts=points[valid]
    if len(pts)<60:raise ValueError('Not enough independent desk support samples')
    bins=np.floor(pts[:,1]/.008).astype(int);keys,count=np.unique(bins,return_counts=True)
    mode=keys[np.argmax(count)];height=np.median(pts[abs(bins-mode)<=1,1])
    inside=abs(pts[:,1]-height)<.012
    # Fit tilt only within a 12-degree cone around gravity; a steep local patch isn't a desk.
    for _ in range(4):
        p=pts[inside];mean=p.mean(axis=0);_,_,vt=np.linalg.svd(p-mean,full_matrices=False)
        n=vt[-1];n=n if n[1]>0 else -n
        if n[1]<np.cos(np.deg2rad(12)):n=np.array([0.,1.,0.])
        d=-np.median(pts[inside]@n);inside=abs(pts@n+d)<.012
        if inside.sum()<40:raise ValueError('Unstable desk support plane')
    return np.r_[n,d],dict(samples=len(pts),inliers=int(inside.sum()),
        rms_m=float(np.sqrt(np.mean((pts[inside]@n+d)**2))),tilt_degrees=float(np.rad2deg(np.arccos(n[1]))))


def cylinder_vertices(p,plane,sides=24):
    a,b,logr,logh=p;r,h=np.exp([logr,logh]);origin,e1,e2,n=plane_basis(plane)
    centre=origin+a*e1+b*e2;angle=np.linspace(0,2*np.pi,sides,endpoint=False)
    bottom=centre+r*np.cos(angle)[:,None]*e1+r*np.sin(angle)[:,None]*e2
    return np.vstack((bottom,bottom+h*n))


def cylinder_faces(sides=24):
    faces=[]
    for i in range(sides):
        j=(i+1)%sides;faces.extend([[i,j,j+sides],[i,j+sides,i+sides]])
    for i in range(1,sides-1):faces.extend([[0,i+1,i],[sides,sides+i,sides+i+1]])
    return np.array(faces)


def fit_multiview(category,views,plane,center,_allow_reject=True):
    if len(views)<3:raise ValueError('At least three associated views are required')
    origin,e1,e2,n=plane_basis(plane);a,b=(np.asarray(center)-origin)@np.array([e1,e2]).T
    heights=[]
    for view in views:heights.extend((view['points']@n+plane[3]).tolist())
    initial_height=float(np.clip(np.percentile(heights,80),.02,.25))
    is_box=category=='box'
    vertex_fn=cuboid_vertices if is_box else cylinder_vertices
    targets=[sample_polygon(v['polygon'],48) for v in views]
    def residual(p):
        vertices=vertex_fn(p,plane);all_errors=[]
        for v,observed in zip(views,targets):
            image=project_world(vertices,v['metadata'])
            hull=image[ConvexHull(image).vertices];predicted=sample_polygon(hull,48)
            errors=np.r_[polygon_distance(predicted,v['polygon']),polygon_distance(observed,hull)]/2
            if is_box:
                depth=cuboid_ray_depth(vertices,plane,v['metadata'],v['depth_pixels'])
                delta=np.where(np.isfinite(depth),(depth-v['depth_z'])/.025,2.)
                errors=np.r_[errors,np.clip(delta,-5,5)*v['depth_weights']]
            all_errors.extend(errors)
        return np.asarray(all_errors)
    best=None;fits=[]
    if is_box:
        lower=[a-.2,b-.2,np.log(.025),np.log(.025),np.log(.008),-2*np.pi]
        upper=[a+.2,b+.2,np.log(.6),np.log(.6),np.log(.4),2*np.pi]
        starts=[np.r_[a,b,np.log([.13,.13,h]),angle] for angle in [0,np.pi/4,np.pi/2] for h in [initial_height,.05]]
    else:
        lower=[a-.2,b-.2,np.log(.015),np.log(.02)]
        upper=[a+.2,b+.2,np.log(.15),np.log(.4)]
        starts=[np.r_[a,b,np.log([r,initial_height])] for r in [.025,.045]]
    for start in starts:
        result=least_squares(residual,start,bounds=(lower,upper),loss='soft_l1',f_scale=2,max_nfev=140,diff_step=1e-4)
        error=float(np.mean(np.minimum(residual(result.x)**2,25)))
        fits.append((error,result.x))
        if best is None or error<best[0]:best=(error,result.x)
    error,p=best;vertices=vertex_fn(p,plane)
    per_view=[]
    for v,observed in zip(views,targets):
        projected=project_world(vertices,v['metadata']);hull=projected[ConvexHull(projected).vertices]
        distance=np.r_[polygon_distance(sample_polygon(hull,48),v['polygon']),polygon_distance(observed,hull)]
        per_view.append(dict(sequence=v['sequence'],boundary_median_px=float(np.median(distance)),boundary_p95_px=float(np.percentile(distance,95))))
    dims=dict(width=float(np.exp(p[2])),length=float(np.exp(p[3])),height=float(np.exp(p[4]))) if is_box else dict(radius=float(np.exp(p[2])),height=float(np.exp(p[3])))
    good=[v for v,r in zip(views,per_view) if r['boundary_median_px']<8]
    if _allow_reject and 3<=len(good)<len(views) and len(good)/len(views)>=.8:
        fitted=fit_multiview(category,good,plane,center,_allow_reject=False)
        fitted['excluded_views']=[dict(**r,reason='silhouette_inconsistent_possible_occlusion_or_wrong_association') for r in per_view if r['boundary_median_px']>=8]
        fitted['candidate_view_count']=len(views)
        return fitted
    return dict(kind='cuboid' if is_box else 'cylinder',parameters=p.tolist(),dimensions_m=dims,
        vertices_world_m=vertices.tolist(),faces=(CUBOID_FACES if is_box else cylinder_faces()).tolist(),
        support_plane=plane.tolist(),views=per_view,fit_cost=error,
        median_boundary_px=float(np.median([r['boundary_median_px'] for r in per_view])),
        assumed_hidden_faces=True,physical_dimensions_verified=False,
        accepted=bool(max(r['boundary_median_px'] for r in per_view)<8))
