import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial import ConvexHull
from tools.geometry.shape_geometry import (cuboid_vertices,project_world,intersect_plane,fit_support_plane,
    plane_basis,cuboid_ray_depth,fit_cuboid,CUBOID_FACES)


def metadata():
    angle=np.deg2rad(-30)/2
    return dict(depth_width=160,depth_height=90,reference_rgb_width=640,reference_rgb_height=360,
        depth_intrinsics_fx_fy_cx_cy=[111,111,80,45],camera_translation_m=[0,.35,.7],
        camera_rotation_xyzw=[np.sin(angle),0,0,np.cos(angle)])


class ShapeGeometryTests(unittest.TestCase):
    def test_projection_and_plane_intersection(self):
        m=metadata();plane=np.array([0.,1,0,0])
        points=np.array([[-.1,0,-.1],[.1,0,-.1],[.1,0,.1],[-.1,0,.1]])
        uv=project_world(points,m)
        np.testing.assert_allclose(intersect_plane(uv,plane,m),points,atol=1e-10)

    def test_orthogonal_box_support_and_normals(self):
        plane=np.array([.05,1,.02,0.1]);plane/=np.linalg.norm(plane[:3])
        p=np.r_[.02,-.03,np.log([.1,.12,.06]),.4]
        vertices=cuboid_vertices(p,plane)
        np.testing.assert_allclose(vertices[:4]@plane[:3]+plane[3],0,atol=1e-10)
        u,v,h=vertices[1]-vertices[0],vertices[3]-vertices[0],vertices[4]-vertices[0]
        np.testing.assert_allclose([u@v,u@h,v@h],0,atol=1e-10)
        np.testing.assert_allclose([np.linalg.norm(u),np.linalg.norm(v),np.linalg.norm(h)],[.1,.12,.06])
        centre=vertices.mean(axis=0)
        for face in CUBOID_FACES:
            a,b,c=vertices[face];n=np.cross(b-a,c-a)
            self.assertGreater(n@((a+b+c)/3-centre),0)

    def test_robust_plane_with_outliers(self):
        rng=np.random.default_rng(6)
        xz=rng.uniform(-.2,.2,(300,2));y=.2+rng.normal(0,.001,300)
        points=np.column_stack((xz[:,0],y,xz[:,1]))
        points=np.vstack((points,rng.uniform(-.3,.3,(100,3))))
        plane,inside=fit_support_plane(points,threshold=.004,iterations=350)
        self.assertGreater(inside[:300].sum(),290)
        self.assertLess(abs(plane[3]+.2),.001)
        self.assertGreater(plane[1],.999)

    def test_synthetic_cuboid_reprojection_fit(self):
        m=metadata();plane=np.array([0.,1,0,0])
        p=np.r_[.01,.02,np.log([.1,.12,.05]),.25]
        vertices=cuboid_vertices(p,plane);uv=project_world(vertices,m)
        target=uv[ConvexHull(uv).vertices]
        pixels=project_world(np.array([vertices[4:8].mean(axis=0),vertices[[0,1,4,5]].mean(axis=0)]),m)
        depths=cuboid_ray_depth(vertices,plane,m,pixels)
        result=fit_cuboid(target,plane,m,[.015,.025],[.11,.13],.2,
            depth_observations=(pixels,depths,np.ones(2)))[0]
        self.assertLess(result['boundary_rms_px'],.01)
        fitted=cuboid_vertices(result['parameters'],plane)
        np.testing.assert_allclose(cuboid_ray_depth(fitted,plane,m,pixels),depths,atol=1e-4)

    def test_insufficient_plane_is_rejected(self):
        with self.assertRaises(ValueError):fit_support_plane(np.zeros((3,3)))


if __name__=='__main__':unittest.main()
