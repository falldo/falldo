"""Geometry regressions: retain holes/steps, prevent long bridges, preserve units and axes."""
import sys
from pathlib import Path
import unittest
import numpy as np
from tools.geometry.build_surface import smooth_depth,camera_points,world_points,triangles


class SurfaceTests(unittest.TestCase):
    def test_flat_plane_units_winding(self):
        depth=np.ones((4,4))
        valid=np.ones_like(depth,dtype=bool)
        np.testing.assert_allclose(smooth_depth(depth,valid),depth)
        points=camera_points(depth,[100,100,1,1])
        np.testing.assert_allclose(points[1,1],[0,0,-1])
        faces=triangles(points,depth,valid)
        self.assertEqual(len(faces),18)
        pp=points.reshape(-1,3)
        normals=np.cross(pp[faces[:,1]]-pp[faces[:,0]],pp[faces[:,2]]-pp[faces[:,0]])
        self.assertTrue((normals[:,2]>0).all())

    def test_hole_is_not_filled_or_bridged(self):
        depth=np.ones((5,5));depth[:,2]=0
        valid=depth>0
        corrected=smooth_depth(depth,valid)
        self.assertTrue((corrected[:,2]==0).all())
        faces=triangles(camera_points(corrected,[100,100,2,2]),corrected,valid)
        self.assertFalse(np.isin(faces,np.arange(2,25,5)).any())
        self.assertTrue(all(np.ptp(face%5)<=1 for face in faces))

    def test_step_preserved_and_no_large_depth_bridge(self):
        depth=np.ones((8,8));depth[:,4:]=1.2
        valid=depth>0
        corrected=smooth_depth(depth,valid)
        np.testing.assert_allclose(corrected,depth,atol=1e-10)
        faces=triangles(camera_points(corrected,[100,100,4,4]),corrected,valid)
        self.assertTrue(all(not ((face%8<4).any() and (face%8>=4).any()) for face in faces))

    def test_noise_reduction_and_pose(self):
        rng=np.random.default_rng(5)
        depth=1+rng.normal(0,.003,(30,30))
        smoothed=smooth_depth(depth,np.ones_like(depth,dtype=bool))
        self.assertLess(np.std(smoothed),np.std(depth)*.6)
        point=world_points(np.array([[1.,0,0]]),[3,4,5],[0,0,np.sqrt(.5),np.sqrt(.5)])
        np.testing.assert_allclose(point,[[3,5,5]],atol=1e-10)

    def test_small_step_not_flattened(self):
        depth=np.ones((10,10));depth[:,5:]=1.03
        corrected=smooth_depth(depth,depth>0,sigma_range=.01)
        self.assertGreater(corrected[5,5]-corrected[5,4],.028)

    def test_no_long_edge_even_at_same_depth(self):
        depth=np.ones((2,2));valid=depth>0
        self.assertEqual(len(triangles(camera_points(depth,[1,1,0,0]),depth,valid)),0)


if __name__=='__main__': unittest.main()
