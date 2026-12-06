"""Independent exported-surface checks (NumPy). This is not a physical accuracy test."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def read_ply(path):
    lines=path.read_text(encoding='ascii').splitlines()
    end=lines.index('end_header')
    count=int(next(line.split()[-1] for line in lines[:end] if line.startswith('element vertex ')))
    nfaces=int(next(line.split()[-1] for line in lines[:end] if line.startswith('element face ')))
    vertices=np.array([[float(v) for v in line.split()[:3]] for line in lines[end+1:end+1+count]])
    faces=np.array([[int(v) for v in line.split()[1:]] for line in lines[end+1+count:]],dtype=int).reshape(-1,3)
    assert len(vertices)==count and len(faces)==nfaces
    assert all(line.split()[0]=='3' for line in lines[end+1+count:])
    assert np.isfinite(vertices).all() and len(faces)>0
    assert faces.min()>=0 and faces.max()<count
    return vertices,faces


def check(directory):
    directory=Path(directory)
    meta_bytes=(directory/'metadata.json').read_bytes()
    m=json.loads(meta_bytes)
    report=json.loads((directory/'surface.json').read_text())
    raw=(directory/'depth_mm.bin').read_bytes()
    assert report['source_metadata_sha256']==hashlib.sha256(meta_bytes).hexdigest()
    assert report['source_depth_sha256']==hashlib.sha256(raw).hexdigest()
    assert report['capture_id']==m['capture_id']
    h,w=m['depth_height'],m['depth_width']
    depth=np.frombuffer(raw,dtype='<u2').reshape(h,w)/1000
    corrected=np.fromfile(directory/'surface_depth_m.bin',dtype='<f4').reshape(h,w)
    valid=(depth>=m['min_depth_mm']/1000)&(depth<=m['max_depth_mm']/1000)
    assert np.isfinite(corrected).all() and (corrected[~valid]==0).all()
    assert np.all(corrected[valid]>=m['min_depth_mm']/1000-1e-6)
    assert np.all(corrected[valid]<=m['max_depth_mm']/1000+1e-6)
    p0,f0=read_ply(directory/'surface_original.ply')
    p1,f1=read_ply(directory/'surface_smoothed.ply')
    assert len(p0)==len(p1)==int(valid.sum())==report['vertex_count']
    assert len(f0)==report['triangle_count']
    np.testing.assert_array_equal(f0,f1)
    x,y,z,qw=m['camera_rotation_xyzw']
    rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*qw),2*(x*z+y*qw)],
                       [2*(x*y+z*qw),1-2*(x*x+z*z),2*(y*z-x*qw)],
                       [2*(x*z-y*qw),2*(y*z+x*qw),1-2*(x*x+y*y)]])
    v,u=np.indices((h,w))
    fx,fy,cx,cy=m['depth_intrinsics_fx_fy_cx_cy']
    for points,depth_image in ((p0,depth),(p1,corrected)):
        expected=np.stack(((u-cx)*depth_image/fx,(cy-v)*depth_image/fy,-depth_image),axis=-1)[valid]
        expected=expected@rotation.T+np.array(m['camera_translation_m'])
        assert np.max(np.abs(expected-points))<2e-6,'Exported vertices differ from calibrated depth/pose'
        for a,b in ((0,1),(1,2),(2,0)):
            lengths=np.linalg.norm(points[f0[:,a]]-points[f0[:,b]],axis=1)
            assert lengths.max()<=report['max_edge_mm']/1000+1e-6,'Long bridge'
        zvalues=depth_image[valid][f0]
        assert np.ptp(zvalues,axis=1).max()<=report['max_depth_jump_mm']/1000+1e-6,'Depth discontinuity bridge'
    pixels=np.flatnonzero(valid)[f0]
    assert (np.ptp(pixels%w,axis=1)<=1).all() and (np.ptp(pixels//w,axis=1)<=1).all(),'Nonlocal triangle or hidden face'
    assert not report['hidden_faces_filled'] and not report['invalid_pixels_filled']
    edges=np.sort(np.concatenate((f0[:,[0,1]],f0[:,[1,2]],f0[:,[2,0]])),axis=1)
    _,counts=np.unique(edges,axis=0,return_counts=True)
    assert counts.max()<=2,'Non-manifold triangle connection'
    assert (counts==1).any(),'Unexpectedly closed surface'
    obj=(directory/'surface_smoothed.obj').read_text().splitlines()
    obj_vertices=np.array([[float(v) for v in line.split()[1:]] for line in obj if line.startswith('v ')])
    obj_faces=np.array([[int(v)-1 for v in line.split()[1:]] for line in obj if line.startswith('f ')])
    np.testing.assert_allclose(obj_vertices,p1,atol=1e-9)
    np.testing.assert_array_equal(obj_faces,f1)
    print(f'PASS surface: {len(p1):,} vertices, {len(f0):,} triangles, {int((counts==1).sum()):,} open boundary edges; OBJ/PLY match')
    print('Validates correspondence, topology and file integrity. Physical shape and solid collision are not verified.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path)
    check(parser.parse_args().directory)
