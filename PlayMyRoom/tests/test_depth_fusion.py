import sys
from pathlib import Path
import unittest
import numpy as np
from tools.geometry.depth_fusion import camera_matrix,prepare_depth,WeightedTSDF,trim_mesh,audit_vertices


def frame(depth,sequence=1,raw=True):
    h,w=depth.shape
    m=dict(depth_width=w,depth_height=h,depth_intrinsics_fx_fy_cx_cy=[45,45,w/2,h/2],
           camera_translation_m=[0,0,0],camera_rotation_xyzw=[0,0,0,1],raw_timestamp_ns=str(sequence))
    mm=np.rint(depth*1000).astype('uint16');confidence=np.full((h,w),255 if raw else 0,dtype='uint8')
    return m,mm,mm if raw else np.zeros_like(mm),confidence,np.full((h,w,3),130,dtype='uint8'),b''


def fuse_frames(frames,voxel=.015):
    volume=WeightedTSDF(voxel=voxel,trunc=voxel*3)
    last=0
    for m,full,raw,conf,rgb,_ in frames:
        depth,weight,high=prepare_depth(m,full,raw,conf,fresh_raw=int(m['raw_timestamp_ns'])>last)
        volume.integrate(m,depth,weight,high,rgb);last=int(m['raw_timestamp_ns'])
    mesh,provenance,stats=trim_mesh(volume.extract(),frames,voxel)
    return mesh,provenance,stats,volume


class FusionTests(unittest.TestCase):
    def test_axes_pose_conversion(self):
        m=frame(np.ones((24,32)))[0];_,e=camera_matrix(m)
        np.testing.assert_allclose(e@np.array([.1,.2,-1,1]),[.1,-.2,1,1])

    def test_unknown_is_not_free_space(self):
        points=np.array([[0,0,-1.]])
        empty=[frame(np.zeros((24,32)),i) for i in range(1,4)]
        raw,full,free=audit_vertices(points,empty)
        self.assertEqual((int(raw[0]),int(full[0]),int(free[0])),(0,0,0))
        behind=[frame(np.full((24,32),2.),i) for i in range(1,4)]
        self.assertEqual(int(audit_vertices(points,behind)[2][0]),3)

    def test_reprojected_raw_is_not_another_measurement(self):
        m,full,raw,conf,_,_=frame(np.ones((24,32)))
        depth,weight,high=prepare_depth(m,full,raw,conf,fresh_raw=False,raw_only=True)
        self.assertFalse(np.any(depth));self.assertFalse(np.any(high));self.assertFalse(np.any(weight))

    def test_tilted_surface_stays_tilted(self):
        y,x=np.indices((24,32));depth=1/(1-.25*(x-16)/45)
        mesh,provenance,stats,volume=fuse_frames([frame(depth,i) for i in range(1,4)])
        p=np.asarray(mesh.vertices);self.assertGreater(len(p),100)
        self.assertLess(np.quantile(abs(-p[:,2]-.25*p[:,0]-1),.95),.008)
        self.assertGreater(np.ptp(p[:,2]),.1)
        self.assertTrue(all(n>=2 for n in provenance['raw_views']))

    def test_hole_and_depth_step_are_not_bridged(self):
        depth=np.ones((32,48));depth[:,24:]=1.4;depth[10:22,8:17]=0
        mesh,_,_,_=fuse_frames([frame(depth,i) for i in range(1,4)])
        p=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles);centers=p[faces].mean(axis=1)
        u=45*centers[:,0]/(-centers[:,2])+24;v=-45*centers[:,1]/(-centers[:,2])+16
        self.assertFalse(np.any((u>10)&(u<15)&(v>12)&(v<20)))
        self.assertFalse(np.any((centers[:,2]<-1.06)&(centers[:,2]>-1.34)))

    def test_curved_depth_does_not_require_a_shape_label(self):
        y,x=np.indices((32,40));xx=(x-20)/45;yy=(y-16)/45
        # A continuous curved surface with no semantic label or primitive-fitting call.
        depth=1+.6*xx**2+.3*yy**2
        mesh,_,_,_=fuse_frames([frame(depth,i) for i in range(1,4)],voxel=.01)
        p=np.asarray(mesh.vertices);z=-p[:,2];u=p[:,0]/z;v=-p[:,1]/z
        self.assertLess(np.quantile(abs(z-(1+.6*u**2+.3*v**2)),.95),.008)
        self.assertGreater(np.ptp(z),.08)

    def test_full_only_surface_is_explicitly_tentative(self):
        mesh,provenance,stats,volume=fuse_frames([frame(np.ones((24,32)),i,raw=False) for i in range(1,5)])
        self.assertGreater(len(mesh.triangles),0);self.assertFalse(any(provenance['raw_views']))
        self.assertEqual(stats['raw_supported_triangles'],0)

    def test_state_samples_keep_unknown_and_full_separate_from_free(self):
        _,_,_,volume=fuse_frames([frame(np.ones((24,32)),i) for i in range(1,4)])
        positions,states,counts=volume.state_samples(limit=200)
        self.assertEqual(positions.shape,(len(states),3))
        self.assertEqual(set(states.tolist()),{0,1,2})
        self.assertTrue(all(0<n<=200 for n in np.bincount(states)))
        self.assertTrue(all(n>0 for n in counts))
        _,_,_,weak=fuse_frames([frame(np.ones((24,32)),i,raw=False) for i in range(1,4)])
        self.assertNotIn(1,weak.state_samples()[1])


if __name__=='__main__':unittest.main()
