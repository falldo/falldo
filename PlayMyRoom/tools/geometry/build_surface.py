"""Build an open, camera-visible triangle surface from a saved depth frame (NumPy).

No inpainting, hidden-side reconstruction, object classification or collision solidification.
Original capture files are never overwritten. Units: metres, ARCore world Y up.
"""
import argparse
import hashlib
import json
from pathlib import Path
import os
import numpy as np


def smooth_depth(depth, valid, radius=1, sigma_range=.015, iterations=2):
    """Small bilateral filter: retain the validity mask and preserve depth discontinuities."""
    output = np.where(valid, depth, 0).astype(np.float64)
    h, w = depth.shape
    for _ in range(iterations):
        total = np.zeros_like(output)
        weights = np.zeros_like(output)
        for dy in range(-radius, radius+1):
            for dx in range(-radius, radius+1):
                ys, xs = slice(max(0, -dy), min(h, h-dy)), slice(max(0, -dx), min(w, w-dx))
                yn, xn = slice(max(0, dy), min(h, h+dy)), slice(max(0, dx), min(w, w+dx))
                neighbour, centre = output[yn, xn], output[ys, xs]
                delta = neighbour-centre
                support = valid[yn, xn] & valid[ys, xs]
                weight = np.exp(-.5*(dx*dx+dy*dy) - .5*(delta/sigma_range)**2) * support
                total[ys, xs] += neighbour*weight
                weights[ys, xs] += weight
        output = np.where(valid, total/np.maximum(weights, 1e-30), 0)
    return output


def camera_points(depth, intrinsic):
    fx, fy, cx, cy = intrinsic
    y, x = np.indices(depth.shape)
    return np.stack(((x-cx)*depth/fx, (cy-y)*depth/fy, -depth), axis=-1)


def world_points(points, translation, quaternion):
    q = np.asarray(quaternion, dtype=float)
    if not np.isclose(np.linalg.norm(q), 1, atol=.001):
        raise ValueError('Camera quaternion is not a unit rotation')
    xyz = q[:3]
    cross = np.cross(xyz, points)
    return points+2*(q[3]*cross+np.cross(xyz, cross))+np.asarray(translation)


def triangles(points, depth, valid, max_depth_jump=.04, max_edge=.06):
    """Local neighbours only; never bridge invalid pixels or a large depth/3D edge."""
    h, w = valid.shape
    index = np.arange(h*w).reshape(h, w)
    a,b,c,d = index[:-1,:-1],index[1:,:-1],index[:-1,1:],index[1:,1:]
    faces = np.concatenate((np.stack((a,b,c),axis=-1).reshape(-1,3),
                            np.stack((c,b,d),axis=-1).reshape(-1,3)))
    vv, z, pp = valid.ravel(), depth.ravel(), points.reshape(-1,3)
    keep = np.all(vv[faces], axis=1)
    faces = faces[keep]
    if not len(faces):
        return faces
    keep = np.ptp(z[faces], axis=1) <= max_depth_jump
    for i,j in ((0,1),(1,2),(2,0)):
        keep &= np.linalg.norm(pp[faces[:,i]]-pp[faces[:,j]], axis=1) <= max_edge
    area = np.linalg.norm(np.cross(pp[faces[:,1]]-pp[faces[:,0]],pp[faces[:,2]]-pp[faces[:,0]]),axis=1)
    return faces[keep & (area>1e-12)]


def atomic_bytes(path, data):
    temp = path.with_name(path.name+'.part')
    temp.write_bytes(data)
    os.replace(temp, path)


def ply_bytes(points, colors, faces):
    header = ('ply\nformat ascii 1.0\ncomment single_visible_surface units=m ARCore_world_Y_up\n'
              f'element vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\n'
              'property uchar red\nproperty uchar green\nproperty uchar blue\n'
              f'element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n')
    vertices = ''.join(f'{x:.8f} {y:.8f} {z:.8f} {r} {g} {b}\n'
                       for (x,y,z),(r,g,b) in zip(points,colors))
    indices = ''.join(f'3 {a} {b} {c}\n' for a,b,c in faces)
    return (header+vertices+indices).encode('ascii')


def build(directory, sigma_mm=10, iterations=2, max_jump_mm=40, max_edge_mm=60):
    directory = Path(directory)
    meta_bytes = (directory/'metadata.json').read_bytes()
    m = json.loads(meta_bytes)
    if m.get('projection_intrinsics') != 'camera_texture':
        raise ValueError('Unsupported intrinsics basis')
    if not (0<sigma_mm<=100 and 0<=iterations<=5 and 0<max_jump_mm<=500 and 0<max_edge_mm<=500):
        raise ValueError('Invalid filtering/edge settings')
    raw = (directory/'depth_mm.bin').read_bytes()
    if len(raw) != m['depth_width']*m['depth_height']*2:
        raise ValueError('Incomplete depth image')
    depth = np.frombuffer(raw,dtype='<u2').reshape(m['depth_height'],m['depth_width']).astype(float)/1000
    valid = (depth>=m['min_depth_mm']/1000) & (depth<=m['max_depth_mm']/1000)
    if not valid.any():
        raise ValueError('No valid depth')
    corrected = smooth_depth(depth,valid,sigma_range=sigma_mm/1000,iterations=iterations)
    p0 = camera_points(depth,m['depth_intrinsics_fx_fy_cx_cy'])
    p1 = camera_points(corrected,m['depth_intrinsics_fx_fy_cx_cy'])
    faces0 = triangles(p0,depth,valid,max_jump_mm/1000,max_edge_mm/1000)
    # Use the same topology for before/after, with the original discontinuities preserved.
    if not len(faces0):
        raise ValueError('No supported triangles at these edge limits')
    faces1 = triangles(p1,corrected,valid,max_jump_mm/1000,max_edge_mm/1000)
    keys1 = set(map(tuple,faces1.tolist()))
    shared = np.array([face for face in faces0 if tuple(face) in keys1],dtype=np.int64).reshape(-1,3)
    if not len(shared):
        raise ValueError('No triangles remain after filtering')
    # Retain the full original valid pixel order for photo/point correspondence in the viewer.
    remap = np.full(valid.size,-1,dtype=int)
    remap[valid.ravel()] = np.arange(int(valid.sum()))
    faces = remap[shared]
    p0w = world_points(p0[valid],m['camera_translation_m'],m['camera_rotation_xyzw'])
    p1w = world_points(p1[valid],m['camera_translation_m'],m['camera_rotation_xyzw'])
    if not np.isfinite(p0w).all() or not np.isfinite(p1w).all():
        raise ValueError('Non-finite geometry')
    source_ply = (directory/'cloud.ply').read_text(encoding='utf-8').splitlines()
    colours = np.array([list(map(int,line.split()[3:6])) for line in source_ply[source_ply.index('end_header')+1:]],dtype=np.uint8)
    if len(colours) != len(p0w):
        raise ValueError('Source PLY pixel order/count differs from depth')
    # Remove the previous derived completion marker while replacing the output set.
    (directory/'surface.json').unlink(missing_ok=True)
    atomic_bytes(directory/'surface_original.ply',ply_bytes(p0w,colours,faces))
    atomic_bytes(directory/'surface_smoothed.ply',ply_bytes(p1w,colours,faces))
    atomic_bytes(directory/'surface_depth_m.bin',corrected.astype('<f4').tobytes())
    obj = '# Open single-frame surface, metres, ARCore world Y up; hidden faces are absent.\n'
    obj += ''.join(f'v {x:.8f} {y:.8f} {z:.8f}\n' for x,y,z in p1w)
    obj += ''.join(f'f {a+1} {b+1} {c+1}\n' for a,b,c in faces)
    atomic_bytes(directory/'surface_smoothed.obj',obj.encode('ascii'))
    displacement = np.linalg.norm(p1w-p0w,axis=1)*1000
    report = dict(schema_version=1,capture_id=m['capture_id'],source='single_full_depth_frame',
        source_metadata_sha256=hashlib.sha256(meta_bytes).hexdigest(),source_depth_sha256=hashlib.sha256(raw).hexdigest(),
        units='meters',coordinate_system=m['coordinate_system'],vertex_count=len(p1w),triangle_count=len(faces),
        vertices_in_triangles=len(np.unique(faces)),candidate_triangle_count=2*(depth.shape[0]-1)*(depth.shape[1]-1),
        range_sigma_mm=sigma_mm,iterations=iterations,max_depth_jump_mm=max_jump_mm,max_edge_mm=max_edge_mm,
        displacement_mm=dict(median=float(np.median(displacement)),p95=float(np.percentile(displacement,95)),max=float(displacement.max())),
        hidden_faces_filled=False,invalid_pixels_filled=False,plane_snapping=False,
        notes='Open surface only. Smoothing changes geometry, not measurement accuracy. No solid collision body is generated.')
    # Completion marker last. The source capture metadata stays unchanged.
    atomic_bytes(directory/'surface.json',(json.dumps(report,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description='한 장면의 보이는 표면을 원본/미세 보정 메시로 만듭니다.')
    parser.add_argument('directory',type=Path)
    parser.add_argument('--sigma-mm',type=float,default=10)
    parser.add_argument('--iterations',type=int,default=2)
    parser.add_argument('--max-jump-mm',type=float,default=40)
    parser.add_argument('--max-edge-mm',type=float,default=60)
    args = parser.parse_args()
    print(json.dumps(build(args.directory,args.sigma_mm,args.iterations,args.max_jump_mm,args.max_edge_mm),ensure_ascii=False,indent=2))
