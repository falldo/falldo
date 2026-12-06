"""Validate one inferred box's source, geometry and silhouette. No physical accuracy claim."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from tools.geometry.shape_geometry import project_world
from tools.experiments.check_surface import read_ply


def check(directory):
    directory=Path(directory);m=json.loads((directory/'metadata.json').read_text())
    report=json.loads((directory/'object_shape.json').read_text())
    for filename,key in [('metadata.json','source_metadata_sha256'),('reference_rgb.png','source_rgb_sha256'),
                         ('depth_mm.bin','source_depth_sha256'),('object_mask.png','source_mask_sha256')]:
        assert hashlib.sha256((directory/filename).read_bytes()).hexdigest()==report[key],f'Stale source {filename}'
    points,faces=read_ply(directory/'object_shape.ply')
    expected=np.array(report['vertices_world_m']);box=np.array(report['box_vertices_world_m'])
    np.testing.assert_allclose(points,expected,atol=1e-7)
    np.testing.assert_array_equal(faces,report['faces'])
    obj=(directory/'object_shape.obj').read_text().splitlines()
    obj_points=np.array([[float(x) for x in line.split()[1:]] for line in obj if line.startswith('v ')])
    obj_faces=np.array([[int(x)-1 for x in line.split()[1:]] for line in obj if line.startswith('f ')])
    np.testing.assert_allclose(obj_points,points,atol=1e-9)
    np.testing.assert_array_equal(obj_faces,faces)
    plane=np.array(report['support_plane'])
    np.testing.assert_allclose(np.linalg.norm(plane[:3]),1,atol=1e-7)
    np.testing.assert_allclose(box[:4]@plane[:3]+plane[3],0,atol=1e-7)
    u,v,h=box[1]-box[0],box[3]-box[0],box[4]-box[0]
    np.testing.assert_allclose([u@v,u@h,v@h],0,atol=1e-7)
    np.testing.assert_allclose([np.linalg.norm(u),np.linalg.norm(v),np.linalg.norm(h)],list(report['dimensions_m'].values()),atol=1e-7)
    projection=project_world(box,m)
    np.testing.assert_allclose(projection,report['projected_box_vertices_xy'],atol=1e-6)
    mask=cv2.imdecode(np.frombuffer((directory/'object_mask.png').read_bytes(),dtype='uint8'),cv2.IMREAD_GRAYSCALE)>0
    predicted=np.zeros_like(mask,dtype='uint8')
    cv2.fillConvexPoly(predicted,cv2.convexHull(projection.astype('float32')).astype('int32'),1)
    iou=np.logical_and(mask,predicted).sum()/np.logical_or(mask,predicted).sum()
    assert abs(iou-report['silhouette_iou'])<1e-8
    assert not report['automatic_class_recognition'] and not report['physically_measured_dimensions']
    assert report['hidden_faces_are_shape_assumptions']
    print(f'PASS object shape: support contact, orthogonal edges, calibration/projection, source hashes; silhouette IoU {iou:.4f}')
    print('Image fit is not measured 3D size accuracy. The object prompt and cuboid prior are explicit.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path)
    check(parser.parse_args().directory)
