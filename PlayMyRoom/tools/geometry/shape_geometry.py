"""Metric support-plane/cuboid geometry; metres, ARCore world +Y up, camera -Z forward."""
import numpy as np
from scipy.spatial import ConvexHull
from scipy.optimize import least_squares
from scipy.ndimage import map_coordinates


def rotation_matrix(quaternion):
    x,y,z,w=np.asarray(quaternion)/np.linalg.norm(quaternion)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                     [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                     [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])


def reference_intrinsic(m):
    fx,fy,cx,cy=m['depth_intrinsics_fx_fy_cx_cy']
    sx,sy=m['reference_rgb_width']/m['depth_width'],m['reference_rgb_height']/m['depth_height']
    return np.array([fx*sx,fy*sy,cx*sx,cy*sy])


def project_world(points,m):
    camera=(np.asarray(points)-m['camera_translation_m'])@rotation_matrix(m['camera_rotation_xyzw'])
    z=-camera[:,2]
    fx,fy,cx,cy=reference_intrinsic(m)
    return np.column_stack((cx+fx*camera[:,0]/z,cy-fy*camera[:,1]/z))


def rays_world(pixels,m):
    fx,fy,cx,cy=reference_intrinsic(m)
    pixels=np.asarray(pixels)
    camera=np.column_stack(((pixels[:,0]-cx)/fx,(cy-pixels[:,1])/fy,-np.ones(len(pixels))))
    return camera@rotation_matrix(m['camera_rotation_xyzw']).T


def intersect_plane(pixels,plane,m):
    rays=rays_world(pixels,m)
    origin=np.array(m['camera_translation_m'])
    denominator=rays@plane[:3]
    if np.any(abs(denominator)<1e-6): raise ValueError('Support plane nearly parallel to image ray')
    distance=-(origin@plane[:3]+plane[3])/denominator
    if np.any(distance<=0): raise ValueError('Plane intersects behind camera')
    return origin+distance[:,None]*rays


def fit_support_plane(points,threshold=.007,seed=17,iterations=800):
    if len(points)<30: raise ValueError('Not enough support-plane samples')
    rng=np.random.default_rng(seed);best=None
    for _ in range(iterations):
        sample=points[rng.choice(len(points),3,replace=False)]
        n=np.cross(sample[1]-sample[0],sample[2]-sample[0]);length=np.linalg.norm(n)
        if length<1e-8: continue
        n/=length
        if n[1]<0: n=-n
        if n[1]<np.cos(np.deg2rad(35)): continue
        d=-n@sample[0];inside=abs(points@n+d)<threshold
        if best is None or inside.sum()>best[0].sum(): best=(inside,np.r_[n,d])
    if best is None or best[0].sum()<max(30,len(points)*.25):
        raise ValueError('No reliable near-horizontal support plane')
    inside,plane=best
    for _ in range(3):
        mean=points[inside].mean(axis=0)
        _,_,vt=np.linalg.svd(points[inside]-mean,full_matrices=False)
        n=vt[-1]
        if n[1]<0:n=-n
        plane=np.r_[n,-n@mean]
        inside=abs(points@n+plane[3])<threshold
    if plane[1]<np.cos(np.deg2rad(35)):raise ValueError('Refined support plane has implausible tilt')
    return plane,inside


def plane_basis(plane):
    n=plane[:3]
    e1=np.array([1.,0,0])-n*n[0];e1/=np.linalg.norm(e1)
    e2=np.cross(n,e1)
    origin=-plane[3]*n
    return origin,e1,e2,n


def cuboid_vertices(parameters,plane):
    a,b,logw,logl,logh,angle=parameters
    w,l,h=np.exp([logw,logl,logh])
    origin,e1,e2,n=plane_basis(plane)
    u=np.cos(angle)*e1+np.sin(angle)*e2
    v=-np.sin(angle)*e1+np.cos(angle)*e2
    centre=origin+a*e1+b*e2
    signs=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
    bottom=centre+signs[:,0,None]*w/2*u+signs[:,1,None]*l/2*v
    return np.vstack((bottom,bottom+h*n))


CUBOID_FACES=np.array([[0,2,1],[0,3,2],[4,5,6],[4,6,7],
    [0,1,5],[0,5,4],[1,2,6],[1,6,5],[2,3,7],[2,7,6],[3,0,4],[3,4,7]])
CUBOID_EDGES=np.array([[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]])


def sample_polygon(polygon,count=96):
    polygon=np.asarray(polygon,dtype=float)
    lengths=np.linalg.norm(np.roll(polygon,-1,axis=0)-polygon,axis=1)
    cumulative=np.r_[0,np.cumsum(lengths)]
    distance=np.linspace(0,cumulative[-1],count,endpoint=False)
    edges=np.minimum(np.searchsorted(cumulative,distance,side='right')-1,len(lengths)-1)
    fraction=(distance-cumulative[edges])/np.maximum(lengths[edges],1e-12)
    return polygon[edges]+fraction[:,None]*(polygon[(edges+1)%len(polygon)]-polygon[edges])


def polygon_distance(query,polygon):
    a=np.asarray(polygon);b=np.roll(a,-1,axis=0);ab=b-a
    t=np.sum((query[:,None,:]-a)*ab,axis=-1)/np.maximum(np.sum(ab*ab,axis=-1),1e-12)
    closest=a+np.clip(t,0,1)[:,:,None]*ab
    return np.linalg.norm(query[:,None,:]-closest,axis=-1).min(axis=1)


def internal_visible_edges(vertices,camera):
    counts={}
    for face in [[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]:
        p=vertices[face];normal=np.cross(p[1]-p[0],p[2]-p[0])
        if normal@(camera-p.mean(axis=0))>0:
            for k in range(4):
                key=tuple(sorted((face[k],face[(k+1)%4])))
                counts[key]=counts.get(key,0)+1
    return {key for key,count in counts.items() if count==2}


def cuboid_ray_depth(vertices,plane,m,pixels):
    u=vertices[1]-vertices[0];width=np.linalg.norm(u);u/=width
    v=vertices[3]-vertices[0];length=np.linalg.norm(v);v/=length
    height=np.linalg.norm(vertices[4]-vertices[0]);n=plane[:3]
    axes=np.column_stack((u,v,n));centre=vertices[:4].mean(axis=0)
    origin=(np.array(m['camera_translation_m'])-centre)@axes
    directions=rays_world(pixels,m)@axes
    low=np.array([-width/2,-length/2,0]);high=np.array([width/2,length/2,height])
    directions=np.where(abs(directions)<1e-12,np.where(directions>=0,1e-12,-1e-12),directions)
    a=(low-origin)/directions;b=(high-origin)/directions
    near=np.minimum(a,b).max(axis=1);far=np.maximum(a,b).min(axis=1)
    return np.where(far>=np.maximum(near,0),np.maximum(near,0),np.nan)


def fit_cuboid(target_polygon,plane,m,initial_centre,initial_size,initial_angle=0,edge_distance=None,depth_observations=None):
    """Use calibrated silhouette and an inferred support plane; no ground-truth dimensions."""
    observed=sample_polygon(target_polygon)
    def residual(p):
        vertices=cuboid_vertices(p,plane);image=project_world(vertices,m)
        size=192+(96 if edge_distance is not None else 0)+(len(depth_observations[0]) if depth_observations is not None else 0)
        if not np.isfinite(image).all():return np.full(size,1e4)
        hull=image[ConvexHull(image).vertices]
        predicted=sample_polygon(hull)
        errors=np.r_[polygon_distance(predicted,target_polygon),polygon_distance(observed,hull)]
        if edge_distance is not None:
            internal=internal_visible_edges(vertices,np.array(m['camera_translation_m']))
            edge_errors=[]
            for a1,b1 in CUBOID_EDGES:
                if tuple(sorted((int(a1),int(b1)))) in internal:
                    sample=image[a1]+np.linspace(.1,.9,8)[:,None]*(image[b1]-image[a1])
                    values=map_coordinates(edge_distance,[sample[:,1],sample[:,0]],order=1,mode='nearest')
                    edge_errors.extend(2.0*values)
                else:edge_errors.extend(np.zeros(8))
            errors=np.r_[errors,edge_errors]
        if depth_observations is not None:
            pixels,measured,weights=depth_observations
            predicted_depth=cuboid_ray_depth(vertices,plane,m,pixels)
            delta=np.where(np.isfinite(predicted_depth),(predicted_depth-measured)/.012,3.)
            errors=np.r_[errors,delta*np.sqrt(weights)]
        return errors
    a,b=initial_centre
    lower=[a-.25,b-.25,np.log(.015),np.log(.015),np.log(.005),-4*np.pi]
    upper=[a+.25,b+.25,np.log(.8),np.log(.8),np.log(.35),4*np.pi]
    results=[]
    for angle in [initial_angle,initial_angle+np.pi/4,initial_angle+np.pi/2]:
        for height in [.015,.035,.075]:
            p=np.r_[a,b,np.log(np.clip(initial_size,.016,.79)),np.log(height),angle]
            result=least_squares(residual,p,bounds=(lower,upper),loss='soft_l1',f_scale=1.5,
                                 max_nfev=220,diff_step=1e-5)
            errors=residual(result.x)
            results.append(dict(parameters=result.x,boundary_rms_px=float(np.sqrt(np.mean(errors[:192]**2))),
                                boundary_median_px=float(np.median(errors[:192])),fit_rms_px=float(np.sqrt(np.mean(errors**2))),
                                success=bool(result.success)))
    results.sort(key=lambda r:r['fit_rms_px'])
    return results
