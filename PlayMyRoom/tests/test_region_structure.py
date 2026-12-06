import sys
from pathlib import Path
import unittest
import numpy as np
from tools.geometry.region_structure import (mask_polygon,align_to_plane,project_to_face,silhouette_halfspaces)
from tools.geometry.shape_geometry import project_world,rotation_matrix
from tools.geometry.structure_quality import assess


class RegionStructureTests(unittest.TestCase):
    def test_concave_mask_is_not_forced_into_convex_model(self):
        mask=np.zeros((60,60),bool);mask[5:55,5:20]=True;mask[40:55,5:55]=True
        with self.assertRaisesRegex(ValueError,'Concave'):mask_polygon(mask)

    def test_planar_face_projection_is_bounded(self):
        vertices=np.array([[-1,0,-1],[1,0,-1],[1,0,1],[-1,0,1]],float)
        points=np.array([[0,.3,0],[2,.3,0],[2,.3,2]])
        corrected=project_to_face(points,np.array([0.,1,0]),0,vertices)
        np.testing.assert_allclose(corrected,[[0,0,0],[1,0,0],[1,0,1]],atol=1e-8)

    def test_support_alignment_preserves_camera_projection(self):
        meta=dict(depth_width=40,depth_height=30,reference_rgb_width=160,reference_rgb_height=120,
            depth_intrinsics_fx_fy_cx_cy=[40,40,20,15],camera_translation_m=[0,.1,.2],camera_rotation_xyzw=[0,0,0,1])
        source=np.array([0.,1,0,.02]);target=np.array([.02,np.sqrt(1-.02**2),0,0])
        changed,_=align_to_plane(meta,source,target,np.array([0.,0,-1]))
        r=rotation_matrix(changed['camera_rotation_xyzw']);t=np.array(changed['camera_translation_m'])-r@meta['camera_translation_m']
        p=np.array([[.1,.2,-1],[-.2,0,-1.2]])
        np.testing.assert_allclose(project_world(p,meta),project_world(p@r.T+t,changed),atol=1e-8)

    def test_silhouette_planes_use_metric_camera_coordinates(self):
        meta=dict(depth_width=40,depth_height=30,reference_rgb_width=160,reference_rgb_height=120,
            depth_intrinsics_fx_fy_cx_cy=[40,40,20,15],camera_translation_m=[0,0,0],camera_rotation_xyzw=[0,0,0,1])
        h=silhouette_halfspaces(np.array([[60,40],[100,40],[100,80],[60,80]]),meta,margin_px=0)
        self.assertTrue(np.all(h[:,:3]@np.array([0,0,-1])+h[:,3]<0))
        self.assertFalse(np.all(h[:,:3]@np.array([1,0,-1])+h[:,3]<0))

    def test_prettier_boundary_cannot_hide_lost_coverage(self):
        before=dict(iou=.58,boundary_p95_px=15,raw_depth_coverage=.86,raw_depth_median_error_m=.0145)
        after=dict(iou=.11,boundary_p95_px=20,raw_depth_coverage=.15,raw_depth_median_error_m=.019)
        quality=assess(before,after)
        self.assertEqual(quality['status'],'rejected')
        self.assertIn('observed_depth_coverage_lost',quality['reasons'])

    def test_numeric_pass_requires_visual_review(self):
        before=dict(iou=.5,boundary_p95_px=15,raw_depth_coverage=.8,raw_depth_median_error_m=.02)
        after=dict(iou=.8,boundary_p95_px=5,raw_depth_coverage=.9,raw_depth_median_error_m=.018)
        quality=assess(before,after)
        self.assertEqual(quality['status'],'needs_visual_review')
        self.assertFalse(quality['user_shape_quality_accepted'])


if __name__=='__main__':unittest.main()
