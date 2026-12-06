"""Fit one prompted object's upright cuboid prior to its RGB silhouette and depth support plane.

This is an inferred geometric proxy, not automatic recognition or measured hidden geometry.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from scipy.spatial import ConvexHull
from scipy.ndimage import distance_transform_edt
from tools.geometry.build_surface import camera_points,world_points,ply_bytes,atomic_bytes
from tools.geometry.shape_geometry import (fit_support_plane,plane_basis,intersect_plane,fit_cuboid,
    cuboid_vertices,project_world,rays_world,cuboid_ray_depth,CUBOID_FACES,CUBOID_EDGES)


def write_image(path, image):
    success, encoded = cv2.imencode('.png', image)
    if not success: raise ValueError('PNG encoding failed')
    atomic_bytes(path, encoded.tobytes())


def ray_box_depth(pixels,vertices,plane,m):
    u=(vertices[1]-vertices[0]);width=np.linalg.norm(u);u/=width
    v=(vertices[3]-vertices[0]);length=np.linalg.norm(v);v/=length
    n=plane[:3];height=np.linalg.norm(vertices[4]-vertices[0])
    centre=vertices[:4].mean(axis=0)
    axes=np.column_stack((u,v,n))
    origin=(np.array(m['camera_translation_m'])-centre)@axes
    directions=rays_world(pixels,m)@axes
    low=np.array([-width/2,-length/2,0]);high=np.array([width/2,length/2,height])
    tiny=np.where(directions>=0,1e-12,-1e-12)
    directions=np.where(abs(directions)<1e-12,tiny,directions)
    a=(low-origin)/directions;b=(high-origin)/directions
    near=np.minimum(a,b).max(axis=1);far=np.maximum(a,b).min(axis=1)
    return np.where(far>=np.maximum(near,0),np.maximum(near,0),np.nan)


def fit(directory):
    started=time.perf_counter();directory=Path(directory)
    metadata_bytes=(directory/'metadata.json').read_bytes();m=json.loads(metadata_bytes)
    segmentation=json.loads((directory/'object_segmentation.json').read_text())
    # OpenCV's Windows filename API can fail on Hangul paths; Python reads the bytes safely.
    image=cv2.cvtColor(cv2.imdecode(np.frombuffer((directory/'reference_rgb.png').read_bytes(),dtype='uint8'),cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB)
    mask=cv2.imdecode(np.frombuffer((directory/'object_mask.png').read_bytes(),dtype='uint8'),cv2.IMREAD_GRAYSCALE)>0
    ih,iw=mask.shape;dh,dw=m['depth_height'],m['depth_width']
    if (iw,ih)!=(m['reference_rgb_width'],m['reference_rgb_height']):raise ValueError('Mask/reference size mismatch')
    if segmentation['source_rgb_sha256']!=hashlib.sha256((directory/'reference_rgb.png').read_bytes()).hexdigest():raise ValueError('Stale segmentation')
    contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    contour=max(contours,key=cv2.contourArea)
    polygon=cv2.approxPolyDP(contour,1.,True).reshape(-1,2).astype(float)
    hull=cv2.convexHull(contour)
    convex_mask=np.zeros_like(mask,dtype='uint8');cv2.fillConvexPoly(convex_mask,hull,1)
    convex_fraction=float(mask.sum()/convex_mask.sum())
    if convex_fraction<.85:raise ValueError('Selected object is too non-convex for a cuboid prototype')
    md=mask[(np.arange(dh)*ih/dh).astype(int)[:,None],(np.arange(dw)*iw/dw).astype(int)[None,:]]
    outer=cv2.dilate(md.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(29,29)))>0
    inner=cv2.dilate(md.astype('uint8'),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))>0
    depth=np.fromfile(directory/'depth_mm.bin',dtype='<u2').reshape(dh,dw)/1000
    valid=(depth>=m['min_depth_mm']/1000)&(depth<=m['max_depth_mm']/1000)
    points=world_points(camera_points(depth,m['depth_intrinsics_fx_fy_cx_cy']),m['camera_translation_m'],m['camera_rotation_xyzw'])
    ring=outer&~inner&valid
    plane,inliers=fit_support_plane(points[ring])
    origin,e1,e2,n=plane_basis(plane)
    footprint=intersect_plane(polygon,plane,m)
    xy=np.column_stack(((footprint-origin)@e1,(footprint-origin)@e2))
    rect=cv2.minAreaRect(xy.astype('float32'));corners=cv2.boxPoints(rect).astype(float)
    edge=corners[1]-corners[0];other=corners[3]-corners[0]
    initial_size=np.array([np.linalg.norm(edge),np.linalg.norm(other)])
    angle=np.arctan2(edge[1],edge[0]);centre=np.array(rect[0])
    edges=cv2.Canny(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),30,90)>0
    edges &= cv2.dilate(mask.astype('uint8'),np.ones((3,3),dtype='uint8'))>0
    edge_distance=distance_transform_edt(~edges)
    interior=cv2.erode(md.astype('uint8'),np.ones((3,3),dtype='uint8'))>0
    oy,ox=np.where(interior&valid)
    if len(ox)<12:raise ValueError('Object has too few interior depth pixels for metric fitting')
    chosen=np.linspace(0,len(ox)-1,min(96,len(ox)),dtype=int)
    oy,ox=oy[chosen],ox[chosen]
    confidence=np.fromfile(directory/'confidence.bin',dtype='uint8').reshape(dh,dw)
    raw_depth=np.fromfile(directory/'raw_depth_mm.bin',dtype='<u2').reshape(dh,dw)/1000
    use_raw=(confidence[oy,ox]>=128)&(raw_depth[oy,ox]>=.2)&(raw_depth[oy,ox]<=5)
    measured=np.where(use_raw,raw_depth[oy,ox],depth[oy,ox])
    weights=.3+.7*confidence[oy,ox]/255
    observations=(np.column_stack((ox*iw/dw,oy*ih/dh)),measured,weights)
    results=fit_cuboid(polygon,plane,m,centre,initial_size,angle,edge_distance,observations)
    best=results[0];parameters=best['parameters'];vertices=cuboid_vertices(parameters,plane)
    projected=project_world(vertices,m)
    predicted=np.zeros_like(mask,dtype='uint8')
    cv2.fillConvexPoly(predicted,cv2.convexHull(projected.astype('float32')).astype('int32'),1)
    intersection=np.logical_and(mask,predicted).sum();union=np.logical_or(mask,predicted).sum()
    iou=float(intersection/union)
    a,b,lw,ll,lh,yaw=parameters;width,length,height=np.exp([lw,ll,lh])
    margin=.05
    local=np.column_stack(((vertices[:4]-origin)@e1,(vertices[:4]-origin)@e2))
    low=local.min(axis=0)-margin;high=local.max(axis=0)+margin
    patch_xy=np.array([[low[0],low[1]],[high[0],low[1]],[high[0],high[1]],[low[0],high[1]]])
    patch=origin+patch_xy[:,0,None]*e1+patch_xy[:,1,None]*e2
    all_vertices=np.vstack((vertices,patch))
    all_faces=np.vstack((CUBOID_FACES,[[8,9,10],[8,10,11]]))
    colors=np.vstack((np.tile([215,163,92],(8,1)),np.tile([150,180,190],(4,1)))).astype('uint8')
    report_path=directory/'object_shape.json';report_path.unlink(missing_ok=True)
    atomic_bytes(directory/'object_shape.ply',ply_bytes(all_vertices,colors,all_faces))
    obj='# Inferred upright cuboid and local support plane, metres; not measured hidden surfaces.\n'
    obj+=''.join(f'v {x:.8f} {y:.8f} {z:.8f}\n' for x,y,z in all_vertices)
    obj+=''.join(f'f {x+1} {y+1} {z+1}\n' for x,y,z in all_faces)
    atomic_bytes(directory/'object_shape.obj',obj.encode('ascii'))
    overlay=image.copy();overlay[mask]=(overlay[mask]*.65+np.array([40,220,140])*.35).astype('uint8')
    visible=set()
    quads=[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]]
    camera=np.array(m['camera_translation_m'])
    for face in quads:
        p=vertices[face];normal=np.cross(p[1]-p[0],p[2]-p[0])
        if normal@(camera-p.mean(axis=0))>0:
            for k in range(4):visible.add(tuple(sorted((face[k],face[(k+1)%4]))))
    for a1,b1 in CUBOID_EDGES:
        if tuple(sorted((int(a1),int(b1)))) in visible:
            cv2.line(overlay,tuple(np.round(projected[a1]).astype(int)),tuple(np.round(projected[b1]).astype(int)),(40,145,255),1,cv2.LINE_AA)
    write_image(directory/'object_shape_overlay.png',cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
    write_image(directory/'object_plane_samples.png',(ring.astype('uint8')*255))
    yy,xx=np.where(md&valid)
    pixels=np.column_stack((xx*iw/dw,yy*ih/dh))
    proxy_depth=ray_box_depth(pixels,vertices,plane,m)
    okay=np.isfinite(proxy_depth)
    differences=abs(proxy_depth[okay]-depth[yy[okay],xx[okay]])*1000
    near=[r for r in results if r['boundary_rms_px']<=best['boundary_rms_px']+.25]
    near_dims=np.array([np.exp(r['parameters'][2:5]) for r in near])
    report=dict(schema_version=1,capture_id=m['capture_id'],method='sam2_prompt_mask_plus_upright_cuboid_fit',
        source_metadata_sha256=hashlib.sha256(metadata_bytes).hexdigest(),
        source_rgb_sha256=hashlib.sha256((directory/'reference_rgb.png').read_bytes()).hexdigest(),
        source_depth_sha256=hashlib.sha256((directory/'depth_mm.bin').read_bytes()).hexdigest(),
        source_mask_sha256=hashlib.sha256((directory/'object_mask.png').read_bytes()).hexdigest(),
        segmentation_model=segmentation['model_id'],segmentation_revision=segmentation['model_revision'],
        automatic_class_recognition=False,shape_prior='upright_cuboid_on_local_support_plane',
        units='meters',coordinate_system=m['coordinate_system'],vertices_world_m=all_vertices.tolist(),
        box_vertices_world_m=vertices.tolist(),faces=all_faces.tolist(),projected_box_vertices_xy=projected.tolist(),
        visible_edges=[list(e) for e in sorted(visible)],support_plane=plane.tolist(),
        support_samples=int(ring.sum()),support_inliers=int(inliers.sum()),
        support_plane_inlier_rms_mm=float(np.sqrt(np.mean((points[ring][inliers]@plane[:3]+plane[3])**2))*1000),
        dimensions_m=dict(width=float(width),length=float(length),height=float(height)),
        silhouette_iou=iou,boundary_rms_px=best['boundary_rms_px'],boundary_median_px=best['boundary_median_px'],
        image_internal_edge_term=True,fit_rms_px=best['fit_rms_px'],
        depth_fit_samples=len(ox),depth_fit_high_confidence_raw_samples=int(use_raw.sum()),
        mask_convex_fraction=convex_fraction,
        original_depth_difference_mm=dict(median=float(np.median(differences)),p95=float(np.percentile(differences,95))) if len(differences) else None,
        near_optimal_height_range_m=[float(near_dims[:,2].min()),float(near_dims[:,2].max())],
        optimizer_starts=len(results),fit_seconds=time.perf_counter()-started,
        photo_fit_criterion_passed=bool(iou>=.85 and best['boundary_median_px']<2),
        physically_measured_dimensions=False,hidden_faces_are_shape_assumptions=True,
        notes='One prompted object, inferred support plane and cuboid prior. Mask fit does not establish physical size accuracy.')
    atomic_bytes(report_path,(json.dumps(report,indent=2)+'\n').encode('utf-8'))
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path)
    print(json.dumps(fit(parser.parse_args().directory),indent=2))
