"""Region-bound geometry proposals; a convex silhouette envelope is an explicit assumption.

This is not a universal object reconstruction or a cuboid fitting routine.
"""
import numpy as np
from scipy.optimize import linprog
from scipy.spatial import ConvexHull,HalfspaceIntersection
from scipy.ndimage import binary_erosion
from scipy.spatial.transform import Rotation
from tools.geometry.shape_geometry import reference_intrinsic,plane_basis,rays_world,project_world
from tools.geometry.depth_fusion import camera_matrix


def align_to_plane(meta,source,target,anchor):
    """Small local rigid alignment under the hypothesis of the same static support patch.

    This does not distinguish tracking drift from a bias in depth. Yaw/tangential drift is unresolved.
    """
    from tools.geometry.shape_geometry import rotation_matrix
    a,b=np.asarray(source[:3]),np.asarray(target[:3]);cross=np.cross(a,b);c=float(a@b)
    if c<.9:raise ValueError('Support alignment exceeds local rotation budget')
    skew=np.array([[0,-cross[2],cross[1]],[cross[2],0,-cross[0]],[-cross[1],cross[0],0]])
    r=np.eye(3)+skew+skew@skew/(1+c)
    x=np.asarray(anchor);p=x-a*(x@a+source[3]);q=x-b*(x@b+target[3]);t=q-r@p
    shift=np.linalg.norm(r@x+t-x)
    if shift>.06:raise ValueError('Support alignment exceeds 6cm displacement budget')
    m=dict(meta);m['camera_translation_m']=(r@np.asarray(meta['camera_translation_m'])+t).tolist()
    m['camera_rotation_xyzw']=Rotation.from_matrix(r@rotation_matrix(meta['camera_rotation_xyzw'])).as_quat().tolist()
    return m,dict(rotation_degrees=float(np.degrees(np.arccos(np.clip(c,-1,1)))),anchor_shift_m=float(shift))


def mask_polygon(mask,min_solidity=.94):
    y,x=np.where(mask & ~binary_erosion(mask));xy=np.column_stack((x,y))
    if len(xy)<6:raise ValueError('Insufficient silhouette boundary')
    hull=ConvexHull(xy)
    solidity=float(mask.sum()/hull.volume)
    if solidity<min_solidity:raise ValueError(f'Concave/fragmented mask; convex envelope rejected ({solidity:.3f})')
    return xy[hull.vertices],solidity


def silhouette_halfspaces(polygon,meta,margin_px=1.):
    fx,fy,cx,cy=reference_intrinsic(meta);_,extrinsic=camera_matrix(meta)
    hull=ConvexHull(polygon);lines=hull.equations.copy();lines[:,2]-=margin_px
    local=np.column_stack((lines[:,0]*fx,lines[:,1]*fy,lines[:,0]*cx+lines[:,1]*cy+lines[:,2]))
    normal=local@extrinsic[:3,:3];offset=local@extrinsic[:3,3]
    h=np.column_stack((normal,offset));h/=np.linalg.norm(h[:,:3],axis=1)[:,None]
    return h


def convex_envelope(views,support,center,max_height=.25,margin_px=1.,top_candidate=False):
    if len(views)<3:raise ValueError('At least three independent complete silhouettes required')
    h=np.vstack([silhouette_halfspaces(v['polygon'],v['metadata'],margin_px) for v in views])
    photograph_count=len(h)
    # Depth-derived support/ROI bound size and scale. These bounds are NOT observed object faces.
    h=np.vstack((h,-np.asarray(support),np.r_[support[:3],support[3]-max_height]))
    for axis in range(3):
        normal=np.eye(3)[axis];h=np.vstack((h,np.r_[normal,-center[axis]-.3],np.r_[-normal,center[axis]-.3]))
    result=linprog([0,0,0,-1],A_ub=np.column_stack((h[:,:3],np.ones(len(h)))),b_ub=-h[:,3],
                   bounds=[(None,None)]*3+[(0,None)],method='highs')
    if not result.success or result.x[-1]<.001:raise ValueError('Silhouettes have no stable metric intersection')
    vertices=HalfspaceIntersection(h,result.x[:3]).intersections
    hull=ConvexHull(vertices);faces=hull.simplices.copy()
    # Orient outward. Qhull simplex winding is not guaranteed.
    p=vertices[faces];cross=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);wrong=np.einsum('ij,ij->i',cross,hull.equations[:,:3])<0
    faces[wrong]=faces[wrong][:,[0,2,1]]
    centers=vertices[faces].mean(axis=1)
    active=np.argmin(abs(centers@h[:,:3].T+h[:,3]),axis=1)
    bounded_face=active>=photograph_count
    if top_candidate:bounded_face[active==photograph_count+1]=False
    return vertices,faces,bounded_face,dict(interior_radius_m=float(result.x[-1]),silhouette_planes=photograph_count)


def mesh_cast(vertices,faces,meta,scale=1):
    import open3d as o3d
    w,h=meta['reference_rgb_width']//scale,meta['reference_rgb_height']//scale
    y,x=np.indices((h,w));uv=np.column_stack((x.ravel()*scale,y.ravel()*scale))
    directions=rays_world(uv,meta)
    rays=np.column_stack((np.broadcast_to(meta['camera_translation_m'],directions.shape),directions)).astype('float32')
    scene=o3d.t.geometry.RaycastingScene(nthreads=4)
    mesh=o3d.t.geometry.TriangleMesh(o3d.core.Tensor(np.asarray(vertices,dtype='float32')),
                                    o3d.core.Tensor(np.asarray(faces,dtype='uint32')))
    scene.add_triangles(mesh);hits=scene.cast_rays(o3d.core.Tensor(rays))
    return hits['t_hit'].numpy().reshape(h,w),hits['primitive_ids'].numpy().reshape(h,w)


def observed_faces(vertices,faces,views,bounded_face,tolerance=.025):
    p=vertices[faces];normals=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0]);normals/=np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-12)
    offsets=-np.einsum('ij,ij->i',normals,p[:,0]);groups=[];labels=np.empty(len(faces),int)
    for i,(n,d) in enumerate(zip(normals,offsets)):
        match=next((j for j,(a,b) in enumerate(groups) if n@a>1-1e-6 and abs(d-b)<1e-5),None)
        if match is None:match=len(groups);groups.append((n,d))
        labels[i]=match
    votes=np.zeros(len(groups),dtype=int);details=[]
    for view in views:
        z,ids=mesh_cast(vertices,faces,view['metadata'],scale=4)
        full,raw,confidence=view['depth'];good=(raw>=200)&(confidence>=128)
        measured=np.where(good,raw,full)*.001
        match=np.isfinite(z)&(measured>.2)&(abs(z-measured)<=tolerance)
        mask=view['mask'];small=mask[::4,::4];match &=small
        visible=np.bincount(labels[ids[np.isfinite(z)].astype(int)],minlength=len(groups))
        agree=np.bincount(labels[ids[match].astype(int)],minlength=len(groups))
        valid=(visible>=3)&(agree>=3)&(agree>=visible*.45)
        votes+=valid;details.append(dict(sequence=view['sequence'],agree_pixels=int(match.sum()),visible_faces=int(valid.sum())))
    keep=(votes[labels]>=2)&~bounded_face
    return keep,votes[labels],details


def points_from_depth(meta,depth):
    y,x=np.where(depth>0);uv=np.column_stack((x,y))*4
    return np.asarray(meta['camera_translation_m'])+rays_world(uv,meta)*(depth[y,x]*.001)[:,None]


def face_planes(vertices,faces):
    groups=[];labels=[];center=vertices.mean(axis=0)
    for face in faces:
        p=vertices[face];n=np.cross(p[1]-p[0],p[2]-p[0]);n/=np.linalg.norm(n)
        if n@(p.mean(axis=0)-center)<0:n=-n
        d=-n@p[0];j=next((j for j,g in enumerate(groups) if n@g[0]>1-1e-6 and abs(d-g[1])<1e-6),None)
        if j is None:j=len(groups);groups.append([n,d,set()])
        groups[j][2].update(face.tolist());labels.append(j)
    return [(n,d,vertices[sorted(used)]) for n,d,used in groups],np.array(labels)


def project_to_face(points,normal,offset,vertices):
    origin=vertices.mean(axis=0);u=vertices[0]-origin;u/=np.linalg.norm(u);v=np.cross(normal,u)
    xy=np.column_stack(((points-origin)@u,(points-origin)@v));polygon=np.column_stack(((vertices-origin)@u,(vertices-origin)@v))
    hull=ConvexHull(polygon);inside=np.all(xy@hull.equations[:,:2].T+hull.equations[:,2]<=1e-8,axis=1)
    if not inside.all():
        poly=polygon[hull.vertices];a=poly;b=np.roll(poly,-1,axis=0);edge=b-a;query=xy[~inside]
        t=np.clip(np.einsum('nki,ki->nk',query[:,None]-a,edge)/np.sum(edge**2,axis=1),0,1)
        candidates=a+t[:,:,None]*edge;distance=np.sum((candidates-query[:,None])**2,axis=2)
        xy[~inside]=candidates[np.arange(len(query)),np.argmin(distance,axis=1)]
    return origin+xy[:,0,None]*u+xy[:,1,None]*v


def stabilize_observed_mesh(points,triangles,model_points,model_faces,plane,views,max_box_move=.04,max_desk_move=.018):
    """Only relocate existing observed triangles; never add the model's hidden faces."""
    groups,labels=face_planes(model_points,model_faces);centers=points[triangles].mean(axis=1)
    votes=np.zeros((len(triangles),len(groups)),dtype='uint8');desk_votes=np.zeros(len(triangles),dtype='uint8')
    for view in views:
        m=view['metadata'];uv=np.rint(project_world(centers,m)).astype(int);h,w=view['mask'].shape
        valid=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h);i=np.flatnonzero(valid);x,y=uv[i,0],uv[i,1]
        z,ids=mesh_cast(model_points,model_faces,m)
        visible=np.isfinite(z[y,x])&view['mask'][y,x];j=i[visible];face=labels[ids[y[visible],x[visible]].astype(int)]
        votes[j,face]+=1
        desk_votes[i]+=binary_erosion(view['desk_mask'],iterations=3)[y,x]
    group=np.argmax(votes,axis=1);box=(votes.max(axis=1)>=2);desk=(desk_votes>=2)&~box
    output=[];kinds=[];moves=[];source_faces=[]
    for label in range(len(groups)):
        chosen=np.flatnonzero(box&(group==label));n,d,vertices=groups[label]
        if not len(chosen):continue
        original=points[triangles[chosen]].reshape(-1,3);corrected=project_to_face(original,n,d,vertices).reshape(-1,3,3)
        shift=np.linalg.norm(corrected-points[triangles[chosen]],axis=2)
        valid=np.all(shift<=max_box_move,axis=1)
        area=np.linalg.norm(np.cross(corrected[:,1]-corrected[:,0],corrected[:,2]-corrected[:,0]),axis=1);valid&=area>1e-8
        output.extend(corrected[valid]);kinds.extend([1]*int(valid.sum()));moves.extend(shift[valid].ravel());source_faces.extend(chosen[valid])
    chosen=np.flatnonzero(desk);original=points[triangles[chosen]];distance=original@plane[:3]+plane[3]
    valid=np.all(abs(distance)<=max_desk_move,axis=1);corrected=original-distance[:,:,None]*plane[:3]
    output.extend(corrected[valid]);kinds.extend([0]*int(valid.sum()));moves.extend(abs(distance[valid]).ravel());source_faces.extend(chosen[valid])
    vertices=np.asarray(output).reshape(-1,3);faces=np.arange(len(vertices)).reshape(-1,3)
    return vertices,faces,np.array(kinds),dict(box_triangles=int(np.sum(np.array(kinds)==1)),desk_triangles=int(np.sum(np.array(kinds)==0)),
        max_vertex_move_m=float(max(moves,default=0)),median_vertex_move_m=float(np.median(moves)) if moves else 0.,
        source_face_indices=np.asarray(source_faces).tolist(),new_faces_added=0)


def tabletop_patch(plane,center,views,step=.005,radius=.24):
    origin,e1,e2,n=plane_basis(plane);offset=(np.asarray(center)-origin)@np.array([e1,e2]).T
    values=np.arange(-radius,radius+step*.5,step);y,x=np.meshgrid(values,values,indexing='ij')
    coords=offset+np.column_stack((x.ravel(),y.ravel()))
    points=origin+coords[:,0,None]*e1+coords[:,1,None]*e2
    votes=np.zeros(len(points),dtype=int)
    for view in views:
        uv=np.rint(project_world(points,view['metadata'])).astype(int);mask=view['desk_mask']
        h,w=mask.shape;valid=(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        i=np.flatnonzero(valid);px,py=uv[i,0],uv[i,1]
        # Stay within the actually segmented tabletop and away from all object boundaries.
        inside=binary_erosion(mask,iterations=3)[py,px]
        full,raw,confidence=view['depth'];xx,yy=np.minimum(px//4,full.shape[1]-1),np.minimum(py//4,full.shape[0]-1)
        measured=np.where((raw[yy,xx]>=200)&(confidence[yy,xx]>=128),raw[yy,xx],full[yy,xx])*.001
        _,e=camera_matrix(view['metadata']);z=(points[i]@e[:3,:3].T+e[:3,3])[:,2]
        votes[i]+=inside&(measured>.2)&(abs(z-measured)<.018)
    nx=len(values);cells=np.arange(len(points)).reshape(nx,nx);a=cells[:-1,:-1].ravel();b=a+1;c=a+nx;d=c+1
    faces=np.vstack((np.column_stack((a,b,c)),np.column_stack((b,d,c))))
    faces=faces[np.all(votes[faces]>=2,axis=1)]
    used=np.unique(faces);mapping=np.full(len(points),-1,dtype=int);mapping[used]=np.arange(len(used))
    return points[used],mapping[faces],dict(step_m=step,radius_m=radius,supporting_views=2,observed_vertices=len(used))
