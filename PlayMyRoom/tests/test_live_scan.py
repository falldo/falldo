"""Protocol, session boundaries and conservative fusion checks, without phone/cloud."""
import http.client
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'pc-viewer'))
from live_scan import LiveState, VoxelMap, decode_packet, IngestHandler, json_bytes, input_quality


SESSION='a'*32


def packet(sequence=0, timestamp=10, raw_time=10, translation=(0,0,0), full_mm=1000, raw_mm=1000, confidence=255):
    w=h=16
    meta=dict(protocol_version=1,session_id=SESSION,sequence=sequence,tracking='TRACKING',
              projection_intrinsics='camera_texture',rgb_pairing='same_arcore_frame',
              depth_width=w,depth_height=h,depth_intrinsics_fx_fy_cx_cy=[20,20,8,8],
              camera_translation_m=translation,camera_rotation_xyzw=[0,0,0,1],
              texture_to_view_affine=[1,0,0,0,1,0],reference_rgb_width=64,reference_rgb_height=64,
              frame_timestamp_ns=str(timestamp),depth_timestamp_ns=str(timestamp),raw_timestamp_ns=str(raw_time))
    photo=io.BytesIO(); Image.new('RGB',(64,64),(120,80,50)).save(photo,format='JPEG')
    jpeg=photo.getvalue();meta['jpeg_bytes']=len(jpeg)
    body=json_bytes(meta)
    return (b'RSC1'+struct.pack('>I',len(body))+body+
            np.full((h,w),full_mm,'<u2').tobytes()+np.full((h,w),raw_mm,'<u2').tobytes()+
            np.full((h,w),confidence,'u1').tobytes()+np.full((h,w,3),120,'u1').tobytes()+jpeg)


class ProtocolTests(unittest.TestCase):
    def anchored_packet(self,sequence=0,world_translation=(0,0,0),world_rotation=(0,0,0,1)):
        body=packet(sequence=sequence,timestamp=10+sequence,raw_time=10+sequence)
        length,=struct.unpack('>I',body[4:8]);m=json.loads(body[8:8+length])
        m.update(coordinate_system='arcore_scan_anchor_opengl_y_up',pose_reference_id=SESSION,pose_reference_tracking='TRACKING',
                 camera_world_translation_m=world_translation,anchor_world_translation_m=world_translation,
                 camera_world_rotation_xyzw=world_rotation,anchor_world_rotation_xyzw=world_rotation)
        encoded=json_bytes(m);return b'RSC1'+struct.pack('>I',len(encoded))+encoded+body[8+length:]

    def test_anchor_relative_scan_survives_global_world_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            state=LiveState('192.168.0.4',8766,output=Path(tmp));state.start(SESSION)
            state.frame(self.anchored_packet());before=state.map.export()['positions']
            angle=np.deg2rad(30);q=[0,np.sin(angle/2),0,np.cos(angle/2)]
            state.frame(self.anchored_packet(sequence=1,world_translation=[2,0,1],world_rotation=q))
            np.testing.assert_allclose(state.map.export()['positions'],before)

    def test_malformed_or_mixed_anchor_reference_is_rejected(self):
        body=self.anchored_packet();length,=struct.unpack('>I',body[4:8]);original=json.loads(body[8:8+length])
        for change in [dict(pose_reference_tracking='PAUSED'),dict(pose_reference_id='b'*32),dict(camera_translation_m=[.02,0,0])]:
            m={**original,**change};encoded=json_bytes(m);bad=b'RSC1'+struct.pack('>I',len(encoded))+encoded+body[8+length:]
            with self.assertRaises(ValueError):decode_packet(bad)
        with tempfile.TemporaryDirectory() as tmp:
            state=LiveState('192.168.0.4',8766,output=Path(tmp));state.start(SESSION);state.frame(packet())
            with self.assertRaisesRegex(ValueError,'reference changed'):state.frame(self.anchored_packet(sequence=1))

    def test_nonzero_anchor_relative_pose_is_recomputed_from_world_poses(self):
        from live_scan import rotation
        body=self.anchored_packet();length,=struct.unpack('>I',body[4:8]);m=json.loads(body[8:8+length])
        def yaw(degrees):
            a=np.deg2rad(degrees)/2;return [0,float(np.sin(a)),0,float(np.cos(a))]
        anchor_q=yaw(90);relative_q=yaw(30);local=np.array([.5,.2,-1.])
        m.update(camera_translation_m=local.tolist(),camera_rotation_xyzw=relative_q,
                 anchor_world_translation_m=[2,0,3],anchor_world_rotation_xyzw=anchor_q,
                 camera_world_translation_m=(rotation(anchor_q)@local+[2,0,3]).tolist(),camera_world_rotation_xyzw=yaw(120))
        encoded=json_bytes(m);changed=b'RSC1'+struct.pack('>I',len(encoded))+encoded+body[8+length:]
        np.testing.assert_allclose(decode_packet(changed)[0]['camera_translation_m'],local)

    def test_frozen_depth_never_builds_or_updates_a_map(self):
        m=VoxelMap()
        for i in range(4):
            data=decode_packet(packet(sequence=i,timestamp=10_000_000_000+i*1_000_000_000,
                raw_time=1_000_000_000,full_mm=0,raw_mm=1000,confidence=255))
            self.assertFalse(input_quality(*data[:4],m.raw_time)['usable'])
            m.integrate(*data[:5])
        self.assertFalse(m.cells)

    def test_received_bad_frame_is_counted_separately_from_usable(self):
        with tempfile.TemporaryDirectory() as tmp:
            state=LiveState('192.168.0.4',8766,output=Path(tmp));state.start(SESSION)
            result=state.frame(packet(full_mm=0,confidence=0))
            self.assertFalse(result['quality']['usable'])
            self.assertEqual(result['usable_frames'],0)
            self.assertEqual(state.current['quality_rejected_frames'],1)
            self.assertEqual(len(state.map.cells),0)
            self.assertTrue((Path(tmp)/SESSION/'0000.rsc').is_file())

    def test_current_full_still_works_with_old_raw_without_upgrade(self):
        data=decode_packet(packet(timestamp=10_000_000_000,raw_time=1_000_000_000))
        self.assertEqual(input_quality(*data[:4])['status'],'FULL_ONLY')
        m=VoxelMap();m.integrate(*data[:5])
        self.assertGreater(len(m.cells),0);self.assertFalse(any(c['raw'] for c in m.cells.values()))

    def test_lengths_pose_and_tracking_are_validated(self):
        good=packet(); self.assertEqual(decode_packet(good)[1].shape,(16,16))
        for bad in (good[:-1],good+b'x',b'XXXX'+good[4:]):
            with self.assertRaises(ValueError): decode_packet(bad)
        for before,after in [(b'TRACKING',b'PAUSED  '),(b'camera_texture',b'camera_invalid')]:
            with self.assertRaises(ValueError): decode_packet(good.replace(before,after))

    def test_repeated_raw_does_not_upgrade_weak_evidence(self):
        m=VoxelMap(); m.integrate(*decode_packet(packet(raw_mm=0,confidence=0))[:5])
        self.assertFalse(any(c['raw'] for c in m.cells.values()))
        m.integrate(*decode_packet(packet(sequence=1,timestamp=11,raw_time=10))[:5])
        self.assertFalse(any(c['raw'] for c in m.cells.values()))
        m.integrate(*decode_packet(packet(sequence=2,timestamp=12,raw_time=12))[:5])
        self.assertTrue(all(c['raw'] for c in m.cells.values()))

    def test_stale_full_must_be_missing_but_current_pose_raw_is_allowed(self):
        stale=packet(timestamp=11).replace(b'"depth_timestamp_ns":"11"',b'"depth_timestamp_ns":"10"')
        with self.assertRaises(ValueError):decode_packet(stale)
        missing=packet(timestamp=11,full_mm=0).replace(b'"depth_timestamp_ns":"11"',b'"depth_timestamp_ns":"10"')
        decoded=decode_packet(missing);m=VoxelMap();m.integrate(*decoded[:5])
        self.assertGreater(len(m.cells),0)

    def test_full_can_match_current_cpu_photo_despite_frame_clock_offset(self):
        body=packet(timestamp=11)
        length,=struct.unpack('>I',body[4:8]);m=json.loads(body[8:8+length])
        m.update(depth_timestamp_ns='10',rgb_timestamp_ns='10')
        encoded=json_bytes(m);body=b'RSC1'+struct.pack('>I',len(encoded))+encoded+body[8+length:]
        self.assertTrue(np.all(decode_packet(body)[1]==1000))

    def test_new_view_extends_world_map(self):
        m=VoxelMap();m.integrate(*decode_packet(packet())[:5]);size=len(m.cells)
        m.integrate(*decode_packet(packet(sequence=1,timestamp=11,raw_time=11,translation=(.6,0,0)))[:5])
        self.assertGreater(len(m.cells),size)
        self.assertGreater(max(c['p'][0] for c in m.cells.values()),.8)

    def test_unknown_or_occluded_never_carves_and_three_new_free_observations_do(self):
        m=VoxelMap();m.integrate(*decode_packet(packet())[:5]);original=len(m.cells)
        for i in range(3): m.integrate(*decode_packet(packet(sequence=i+1,timestamp=11+i,raw_time=11+i,full_mm=0,raw_mm=0,confidence=0))[:5])
        self.assertEqual(len(m.cells),original);self.assertEqual(m.removed,0)
        # A nearer surface occludes an older one; it doesn't prove the older one is empty.
        for i in range(3): m.integrate(*decode_packet(packet(sequence=i+4,timestamp=14+i,raw_time=14+i,full_mm=500,raw_mm=500))[:5])
        self.assertEqual(m.removed,0)
        for i in range(2): m.integrate(*decode_packet(packet(sequence=i+7,timestamp=17+i,raw_time=17+i,full_mm=2000,raw_mm=2000))[:5])
        self.assertEqual(m.removed,0)
        m.integrate(*decode_packet(packet(sequence=9,timestamp=19,raw_time=19,full_mm=2000,raw_mm=2000))[:5])
        self.assertGreater(m.removed,0)

    def test_session_replay_order_stop_and_new_map(self):
        with tempfile.TemporaryDirectory() as tmp:
            state=LiveState('192.168.0.4',8766,output=Path(tmp));state.start(SESSION)
            state.frame(packet());self.assertEqual(state.current['frames'],1)
            with self.assertRaises(ValueError): state.frame(packet())
            state.end(SESSION,'tracking lost')
            with self.assertRaises(ValueError): state.frame(packet(sequence=1,timestamp=11))
            with self.assertRaises(ValueError): state.start(SESSION)
            state.start('b'*32);self.assertEqual(len(state.map.cells),0)
            with self.assertRaises(ValueError):state.photo(0,SESSION)

    def test_pinned_photo_and_shape_job_use_saved_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            state=LiveState('192.168.0.4',8766,output=Path(tmp));state.start(SESSION)
            state.frame(packet());expected=state.photo(0,SESSION)
            state.frame(packet(sequence=1,timestamp=11))
            self.assertEqual(state.photo(0,SESSION),expected)
            with self.assertRaises(ValueError):state.estimate(0,[float('nan'),5],SESSION)
            with self.assertRaises(ValueError):state.estimate(0,[1,1],'b'*32)

    def test_http_auth_and_bounds(self):
        with tempfile.TemporaryDirectory() as tmp:
            state=LiveState('192.168.0.4',8766,token='c'*16,output=Path(tmp))
            server=ThreadingHTTPServer(('127.0.0.1',0),IngestHandler);server.state=state
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            try:
                def post(body,token):
                    conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
                    conn.request('POST','/v1/start',body,{'Authorization':'Bearer '+token})
                    response=conn.getresponse();code=response.status;response.read();conn.close();return code
                self.assertEqual(post(json_bytes(dict(session_id=SESSION)),'wrong'),401)
                self.assertIsNone(state.current)
                self.assertEqual(post(json_bytes(dict(session_id=SESSION)),'c'*16),200)
                conn=http.client.HTTPConnection('127.0.0.1',server.server_port,timeout=3)
                conn.putrequest('POST','/v1/start')
                conn.putheader('Authorization','Bearer '+'c'*16)
                conn.putheader('Content-Length','2000001');conn.endheaders()
                response=conn.getresponse();self.assertEqual(response.status,413);response.read();conn.close()
            finally:server.shutdown();server.server_close();thread.join()


if __name__=='__main__': unittest.main()
