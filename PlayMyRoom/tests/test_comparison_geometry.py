import sys
import unittest
from pathlib import Path
import numpy as np
from tools.geometry.comparison_geometry import similarity_from_centers, similarity_from_camera_frames, camera_centers, backproject, grid_faces


class ComparisonGeometryTests(unittest.TestCase):
    def test_similarity_recovers_rotation_translation_scale_from_training_centers(self):
        x=np.array([[0,0,0],[1,0,0],[0,1,0],[.4,.3,.2]])
        r=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
        t=np.array([.2,-.3,.5]);y=2.3*x@r.T+t
        s,got,shift,error,_=similarity_from_centers(x,y)
        self.assertAlmostEqual(s,2.3)
        np.testing.assert_allclose(got,r,atol=1e-10)
        np.testing.assert_allclose(shift,t,atol=1e-10)
        self.assertLess(error.max(),1e-10)

    def test_collinear_trajectory_does_not_define_full_alignment(self):
        x=np.array([[0,0,0],[1,0,0],[2,0,0]])
        with self.assertRaises(ValueError):similarity_from_centers(x,x)

    def test_depth_plane_backprojection_and_discontinuity(self):
        d=np.ones((3,3));k=np.array([[2,0,1],[0,2,1],[0,0,1.]])
        e=np.eye(4);e[:3,3]=[0,0,-2]
        p=backproject(d,k,e)
        np.testing.assert_allclose(p[4],[0,0,3])
        self.assertEqual(len(grid_faces(d)),8)
        d[:,2]=2
        for f in grid_faces(d):self.assertLessEqual(np.ptp(d.ravel()[f]),.06)

    def test_camera_orientations_resolve_collinear_roll_ambiguity(self):
        source=np.repeat(np.eye(4)[None],4,axis=0)
        source[:,0,3]=-np.arange(4)
        r=np.array([[1.,0,0],[0,0,-1],[0,1,0]])
        t=np.array([.5,.2,.3]);scale=1.7
        target=source.copy();target[:,:3,:3]=r.T
        centers=scale*camera_centers(source)@r.T+t
        target[:,:3,3]=-centers@r
        s,rot,shift,error=similarity_from_camera_frames(source,target)
        self.assertAlmostEqual(s,scale)
        np.testing.assert_allclose(rot,r,atol=1e-10)
        np.testing.assert_allclose(shift,t,atol=1e-10)
        self.assertLess(error.max(),1e-10)
