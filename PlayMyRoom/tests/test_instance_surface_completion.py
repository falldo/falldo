import sys
import unittest
from pathlib import Path

import numpy as np
import open3d as o3d


from tools.geometry.complete_instance_surface import boundaries, complete, empty_space_guard, registered_view_guard


def tube():
    vertices = []
    triangles = []
    count = 24
    turn = np.arange(count)*2*np.pi/count
    for i,z in enumerate(np.linspace(0,.28,29)):
        vertices.extend(np.column_stack((.018*np.sin(6*z)+.024*np.cos(turn),
                                        .022*np.sin(turn),np.full(count,z))))
        if i:
            for j in range(count):
                a,b = (i-1)*count+j,(i-1)*count+(j+1)%count
                triangles.extend(((a,b,a+count),(b,b+count,a+count)))
    return np.asarray(vertices),np.asarray(triangles)


class InstanceSurfaceCompletionTests(unittest.TestCase):
    def test_reconnects_curved_part_and_preserves_two_open_ends(self):
        vertices,faces = tube()
        measured = faces[(vertices[faces,2].max(axis=1)<=.10)|
                         (vertices[faces,2].min(axis=1)>=.16)]
        xyz,triangles,_,report = complete(vertices,measured,np.zeros_like(vertices))
        self.assertEqual([patch[0] for patch in report['patches']],['bridge'])
        self.assertEqual(len(list(boundaries(xyz,triangles))),2)
        np.testing.assert_array_equal(triangles[:len(measured)],measured)

    def test_rejects_a_connection_crossing_confirmed_free_space(self):
        vertices,faces = tube()
        measured = faces[(vertices[faces,2].max(axis=1)<=.10)|
                         (vertices[faces,2].min(axis=1)>=.16)]
        gap = (vertices[:,2]>.105)&(vertices[:,2]<.155)
        guard = empty_space_guard(vertices[gap],.008)
        self.assertEqual(complete(vertices,measured,np.zeros_like(vertices),accept=guard)[-1]['patches'],[])

    def test_curved_surface_hole_keeps_its_original_rim(self):
        sphere = o3d.geometry.TriangleMesh.create_sphere(.1,44)
        vertices,faces = np.asarray(sphere.vertices),np.asarray(sphere.triangles)
        cut = np.linalg.norm(vertices[faces].mean(axis=1)-[.07,.03,.061],axis=1)<.028
        xyz,triangles,_,report = complete(vertices,faces[~cut],np.zeros_like(vertices))
        self.assertEqual([patch[0] for patch in report['patches']],['surface'])
        self.assertEqual(len(list(boundaries(xyz,triangles))),0)
        np.testing.assert_array_equal(xyz[:len(vertices)],vertices)

    def test_measured_empty_space_is_stronger_than_an_object_mask(self):
        yy,xx = np.indices((45,63))
        directions = np.stack(((xx-31)/46,(yy-22)/46,np.ones_like(xx)),axis=-1)
        views = [dict(eye=np.array([x,0.,0.]),region=np.ones(xx.shape,bool),
                      depth=np.full(xx.shape,1.30),directions=directions) for x in (-.2,.2)]
        patch = np.array([[[x,y,1.],[x+.004,y,1.],[x,y+.004,1.]]
                          for x in (-.015,0,.015) for y in (-.02,0,.02)])
        self.assertFalse(registered_view_guard(views)(patch))
        self.assertTrue(registered_view_guard(views,rendered_depth=True)(patch))
