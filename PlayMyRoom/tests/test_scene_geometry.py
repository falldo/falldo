import sys
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial import ConvexHull
from tools.objects.scene_detection import native_box,rotate_uv
from tools.geometry.scene_geometry import associate,common_support,cylinder_vertices,cylinder_faces,fit_multiview
from tools.geometry.shape_geometry import cuboid_vertices,project_world,cuboid_ray_depth


def metadata(x=0):
    return dict(depth_intrinsics_fx_fy_cx_cy=[110,110,80,45],depth_width=160,depth_height=90,
                reference_rgb_width=640,reference_rgb_height=360,camera_translation_m=[x,.16,.6],camera_rotation_xyzw=[0,0,0,1])


class SceneTests(unittest.TestCase):
    def test_detection_rotation_all_quarter_turns(self):
        uv=np.array([[.2,.3],[.6,.3],[.6,.8],[.2,.8]])
        for turns in range(4):
            rotated=rotate_uv(uv,turns);size=np.array([360,640] if turns%2 else [640,360])
            box=np.r_[rotated.min(axis=0)*size,rotated.max(axis=0)*size]
            np.testing.assert_allclose(native_box(box,size,[640,360],turns),[128,108,384,288],atol=1e-10)

    def test_two_same_category_objects_keep_identity_when_order_changes(self):
        frames=[]
        for seq,locations in enumerate([[-.12,.12],[.125,-.115]]):
            items=[]
            for i,x in enumerate(locations):
                m=metadata();uv=project_world([[x,0,0]],m)[0]
                items.append(dict(index=i,category='cup',point_count=100,visible_center_m=[x,0,0],box_xyxy=[*(uv-15),*(uv+15)]))
            frames.append(dict(sequence=seq,metadata=m,objects=items))
        tracks=associate(frames);self.assertEqual(len(tracks),2)
        self.assertEqual(frames[0]['objects'][0]['track_id'],frames[1]['objects'][1]['track_id'])

    def test_local_table_support_not_object_top(self):
        rng=np.random.default_rng(3);points=rng.uniform([-.4,-.002,-.3],[.4,.002,.3],(1000,3))
        clutter=rng.uniform([-.4,.04,-.3],[.4,.2,.3],(300,3))
        plane,stats=common_support(np.vstack((points,clutter)),[0,.06,0])
        self.assertLess(abs(plane[3]),.003);self.assertGreater(stats['inliers'],900)
        with self.assertRaises(ValueError):common_support(points[:5],[0,.06,0])

    def test_cylinder_has_shared_support_and_valid_faces(self):
        plane=np.array([0.,1.,0.,0]);vertices=cylinder_vertices([0,0,np.log(.03),np.log(.08)],plane)
        np.testing.assert_allclose(vertices[:24,1],0);np.testing.assert_allclose(vertices[24:,1],.08)
        self.assertEqual(cylinder_faces().shape,(92,3))

    def test_multiview_cuboid_dimensions_from_silhouettes(self):
        plane=np.array([0.,1,0,0]);p=np.array([0,0,*np.log([.15,.1,.06]),.2]);vertices=cuboid_vertices(p,plane);views=[]
        for seq,x in enumerate([-.13,0,.13]):
            m=metadata(x);uv=project_world(vertices,m);polygon=uv[ConvexHull(uv).vertices];pixels=np.mean(polygon,axis=0)[None]
            depth=cuboid_ray_depth(vertices,plane,m,pixels)
            views.append(dict(sequence=seq,metadata=m,polygon=polygon,points=vertices,depth_pixels=pixels,depth_z=depth,depth_weights=np.ones(1)))
        result=fit_multiview('box',views,plane,[0,.03,0]);dims=result['dimensions_m']
        np.testing.assert_allclose(sorted([dims['width'],dims['length']]),[.1,.15],atol=.003)
        self.assertAlmostEqual(dims['height'],.06,delta=.003);self.assertTrue(result['accepted'])


if __name__=='__main__':unittest.main()
