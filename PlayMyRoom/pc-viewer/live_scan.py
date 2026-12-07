"""Authenticated LAN ingestion; local-only viewing and bounded, conservative voxel fusion."""
from __future__ import annotations

import hmac
import io
import json
import math
from pathlib import Path
import re
import secrets
import struct
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MAX_BODY = 2_000_000
MAX_FRAMES = 600
MAX_VOXELS = 120_000
VOXEL = .02


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')


def vector(meta, key, size):
    value = np.asarray(meta[key], dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError('Invalid ' + key)
    return value


def rotation(q):
    x, y, z, w = q
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def pose_reference(meta):
    coordinates=meta.get('coordinate_system','arcore_world_opengl_y_up')
    if coordinates=='arcore_world_opengl_y_up':return coordinates,None
    if coordinates!='arcore_scan_anchor_opengl_y_up':raise ValueError('Unknown pose coordinate system')
    if meta.get('pose_reference_id')!=meta['session_id'] or meta.get('pose_reference_tracking')!='TRACKING':
        raise ValueError('Invalid/untracked scan reference')
    camera_t=vector(meta,'camera_world_translation_m',3);anchor_t=vector(meta,'anchor_world_translation_m',3)
    camera_q=vector(meta,'camera_world_rotation_xyzw',4);anchor_q=vector(meta,'anchor_world_rotation_xyzw',4)
    if abs(np.linalg.norm(camera_q)-1)>.01 or abs(np.linalg.norm(anchor_q)-1)>.01:raise ValueError('Invalid world reference rotation')
    relative_r=rotation(anchor_q).T@rotation(camera_q)
    relative_t=rotation(anchor_q).T@(camera_t-anchor_t)
    if not np.allclose(relative_t,vector(meta,'camera_translation_m',3),atol=1e-4,rtol=0) or not np.allclose(relative_r,rotation(vector(meta,'camera_rotation_xyzw',4)),atol=1e-4,rtol=0):
        raise ValueError('Anchor-relative pose does not match current world poses')
    return coordinates,meta['pose_reference_id']


def decode_packet(body):
    if len(body) < 8 or body[:4] != b'RSC1':
        raise ValueError('Invalid packet magic')
    length, = struct.unpack('>I', body[4:8])
    if not 2 <= length <= 16_384 or len(body) < 8+length:
        raise ValueError('Invalid metadata size')
    meta = json.loads(body[8:8+length])
    w, h = meta['depth_width'], meta['depth_height']
    if type(w) is not int or type(h) is not int or not (8 <= w <= 320 and 8 <= h <= 240):
        raise ValueError('Invalid depth dimensions')
    n = w*h
    jpeg_size = meta['jpeg_bytes']
    if type(jpeg_size) is not int or not 0 < jpeg_size < 500_000:
        raise ValueError('Invalid photo size')
    if len(body) != 8+length+n*8+jpeg_size:
        raise ValueError('Packet length mismatch')
    if meta.get('projection_intrinsics') != 'camera_texture' or meta.get('tracking') != 'TRACKING':
        raise ValueError('Untracked or uncalibrated frame')
    if meta.get('rgb_pairing') != 'same_arcore_frame' or meta.get('protocol_version') != 1:
        raise ValueError('Unsupported frame')
    fx, fy, cx, cy = vector(meta, 'depth_intrinsics_fx_fy_cx_cy', 4)
    if not (1 < fx < 10000 and 1 < fy < 10000 and 0 <= cx <= w and 0 <= cy <= h):
        raise ValueError('Invalid camera intrinsics')
    vector(meta, 'texture_to_view_affine', 6)
    t = vector(meta, 'camera_translation_m', 3)
    q = vector(meta, 'camera_rotation_xyzw', 4)
    if abs(np.linalg.norm(q)-1) > .01 or np.linalg.norm(t) > 1000:
        raise ValueError('Invalid camera pose')
    pose_reference(meta)
    for key in ('frame_timestamp_ns', 'raw_timestamp_ns', 'depth_timestamp_ns'):
        if not str(meta[key]).isdigit() or not 0 < int(meta[key]) < 2**63:
            raise ValueError('Invalid timestamp')
    if type(meta['sequence']) is not int or not 0 <= meta['sequence'] < MAX_FRAMES:
        raise ValueError('Invalid sequence')
    offset = 8+length
    full = np.frombuffer(body, '<u2', n, offset).reshape(h, w).copy(); offset += n*2
    if str(meta['depth_timestamp_ns']) not in (str(meta['frame_timestamp_ns']), str(meta.get('rgb_timestamp_ns',''))) and np.any(full):
        raise ValueError('Stale Full depth must be zeroed; only reprojected Raw is usable')
    raw = np.frombuffer(body, '<u2', n, offset).reshape(h, w).copy(); offset += n*2
    conf = np.frombuffer(body, 'u1', n, offset).reshape(h, w).copy(); offset += n
    rgb = np.frombuffer(body, 'u1', n*3, offset).reshape(h, w, 3).copy(); offset += n*3
    jpeg = body[offset:]
    with Image.open(io.BytesIO(jpeg)) as photo:
        if photo.format != 'JPEG' or photo.size != (meta['reference_rgb_width'], meta['reference_rgb_height']):
            raise ValueError('Invalid reference photo')
        if not (photo.width <= 960 and photo.height <= 960):
            raise ValueError('Photo too large')
        photo.verify()
    return meta, full, raw, conf, rgb, jpeg


def input_quality(meta,full,raw,conf,last_raw=0):
    """Acquisition liveness policy, not a certificate of shape/physical accuracy."""
    frame=int(meta['frame_timestamp_ns']);raw_time=int(meta['raw_timestamp_ns'])
    current=str(meta['depth_timestamp_ns']) in (str(meta['frame_timestamp_ns']),str(meta.get('rgb_timestamp_ns','')))
    full_pixels=int(((full>=200)&(full<=5000)).sum()) if current else 0
    strong=int(((raw>=200)&(raw<=5000)&(conf>=128)).sum())
    raw_age=frame-raw_time;new=raw_time>last_raw
    good_raw=new and abs(raw_age)<=2_000_000_000 and strong>=32
    good_full=full_pixels>=32
    status=('RAW_AND_FULL' if good_full else 'RAW_ONLY') if good_raw else 'FULL_ONLY' if good_full else 'WAIT_DEPTH'
    return dict(usable=bool(good_raw or good_full),status=status,current_full_pixels=full_pixels,strong_raw_pixels=strong,
                new_raw=bool(new),raw_age_ms=raw_age/1e6,full_age_ms=(frame-int(meta['depth_timestamp_ns']))/1e6)


class VoxelMap:
    """One aggregate per voxel/frame. Weak Full depth never becomes Raw evidence by repetition.

    Empty/low-confidence pixels never carve space. Three NEW high-confidence Raw measurements
    through an old surface are required before removing it. This is not loop-closure SLAM/TSDF.
    """
    def __init__(self):
        self.cells = {}
        self.raw_time = 0
        self.removed = 0
        self.limited = False
        self.origin = None

    def integrate(self, meta, full, raw, conf, rgb):
        quality=input_quality(meta,full,raw,conf,self.raw_time)
        if not quality['usable']:return False
        h, w = full.shape
        fx, fy, cx, cy = meta['depth_intrinsics_fx_fy_cx_cy']
        t = np.asarray(meta['camera_translation_m'])
        r = rotation(meta['camera_rotation_xyzw'])
        if self.origin is None: self.origin = t.copy()
        raw_time = int(meta['raw_timestamp_ns'])
        fresh_raw = raw_time > self.raw_time
        # A repeated Raw-only reprojection does not create new geometric evidence.
        strong = (raw >= 200) & (raw <= 5000) & (conf >= 128) & fresh_raw & (abs(quality['raw_age_ms'])<=2000)
        if fresh_raw and self.cells:
            keys = list(self.cells)
            points = np.array([self.cells[k]['p'] for k in keys])
            local = (points-t) @ r
            z = -local[:, 2]
            safe = np.maximum(z, 1e-6)
            u = np.rint(fx*local[:, 0]/safe+cx).astype(int)
            v = np.rint(cy-fy*local[:, 1]/safe).astype(int)
            inside = (z > .2) & (u >= 1) & (u < w-1) & (v >= 1) & (v < h-1)
            # A 3x3 confident neighborhood avoids carving silhouettes/invalid boundaries.
            # Compute each image neighborhood once, rather than allocating/reducing a
            # 3x3 patch for every projected map cell. Evidence thresholds are unchanged.
            raw_min = np.lib.stride_tricks.sliding_window_view(raw, (3, 3)).min(axis=(-2, -1))
            conf_min = np.lib.stride_tricks.sliding_window_view(conf, (3, 3)).min(axis=(-2, -1))
            indices = np.flatnonzero(inside)
            x, y = u[indices], v[indices]
            reliable = (conf_min[y-1, x-1] >= 180) & (raw_min[y-1, x-1] >= 200)
            indices, x, y = indices[reliable], x[reliable], y[reliable]
            free = z[indices] < raw_min[y-1, x-1]*.001-.08
            for i in indices[free]:
                cell = self.cells[keys[i]]
                cell['miss'] += 1
                if cell['miss'] >= 3:
                    del self.cells[keys[i]]; self.removed += 1
            reset = ~free & (abs(z[indices]-raw[y, x]*.001) < .06)
            for i in indices[reset]:
                self.cells[keys[i]]['miss'] = 0
        depth = np.where(strong, raw, full)*.001
        valid = (depth >= .2) & (depth <= 5)
        y, x = np.nonzero(valid)
        z = depth[y, x]
        local = np.column_stack(((x-cx)*z/fx, -(y-cy)*z/fy, -z))
        world = local @ r.T+t
        keep = np.linalg.norm(world-self.origin, axis=1) <= 6
        world, y, x = world[keep], y[keep], x[keep]
        keys = np.floor(world/VOXEL).astype(int)
        # Aggregate image density first so a close view does not receive thousands of votes.
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        counts = np.bincount(inverse)
        positions = np.column_stack([np.bincount(inverse, weights=world[:, j])/counts for j in range(3)])
        colors = np.column_stack([np.bincount(inverse, weights=rgb[y, x, j])/counts for j in range(3)])
        evidence = np.bincount(inverse, weights=strong[y, x].astype(float)) > 0
        for k, p, color, has_raw in zip(unique, positions, colors, evidence):
            key = tuple(k)
            if key not in self.cells:
                if len(self.cells) >= MAX_VOXELS:
                    self.limited = True; continue
                self.cells[key] = dict(p=p, c=color, weight=0., raw=False, miss=0)
            cell = self.cells[key]
            # Reprojected Raw can display a surface but is not another independent measurement.
            weight = 1. if has_raw and fresh_raw else .15
            alpha = weight/(min(cell['weight'], 8.)+weight)
            cell['p'] = cell['p']*(1-alpha)+p*alpha
            cell['c'] = cell['c']*(1-alpha)+color*alpha
            cell['weight'] = min(8., cell['weight']+weight)
            cell['raw'] |= bool(has_raw and fresh_raw)
        self.raw_time = max(self.raw_time, raw_time)
        return fresh_raw

    def export(self):
        cells = list(self.cells.values())
        return dict(positions=[round(float(v), 4) for c in cells for v in c['p']],
                    colors=[int(v) for c in cells for v in np.clip(c['c'], 0, 255)],
                    raw_evidence=[int(c['raw']) for c in cells], voxel_m=VOXEL)


class LiveState:
    def __init__(self, address, port, token=None, output=None):
        self.token = token or secrets.token_hex(8)
        self.url = f'http://{address}:{port}'
        self.output = output or ROOT/'.local-output/live-scans'
        self.lock = threading.RLock()
        self.current = None
        self.version = 0
        self.map = VoxelMap()
        self.latest = None
        self.cache = None
        self.shape = None
        self.shape_job = dict(state='idle')
        self.seen = set()

    def start(self, session):
        if not re.fullmatch(r'[a-f0-9]{32}', str(session)):
            raise ValueError('Invalid session ID')
        with self.lock:
            if session in self.seen: raise ValueError('Session ID already used; start a new scan')
            if self.current and self.current['active'] and time.time()-self.current['received_at'] < 20:
                raise ValueError('Another scan is active')
            if len(self.seen) >= 100: raise ValueError('Restart receiver before more sessions')
            self.seen.add(session)
            self.current = dict(session_id=session, active=True, frames=0, sequence=-1,
                                timestamp=0, received_at=time.time(), reason='스캔 수신 대기',usable_frames=0,quality_rejected_frames=0)
            self.directory = self.output/session
            self.directory.mkdir(parents=True, exist_ok=False)
            self.map = VoxelMap(); self.latest = None; self.shape = None
            self.shape_job = dict(state='idle'); self.version += 1; self.cache = None
            self._save_status()

    def _save_status(self):
        path = self.directory/'session.json'
        part = path.with_suffix('.tmp')
        part.write_bytes(json_bytes(self.current)); part.replace(path)

    def frame(self, packet):
        meta, full, raw, conf, rgb, jpeg = decode_packet(packet)
        with self.lock:
            cur = self.current
            if not cur or not cur['active'] or meta['session_id'] != cur['session_id']:
                raise ValueError('Scan is not active; start a new scan')
            if cur['frames'] >= MAX_FRAMES: raise ValueError('600 frame limit; stop and start a new scan')
            if meta['sequence'] <= cur['sequence'] or int(meta['frame_timestamp_ns']) <= cur['timestamp']:
                raise ValueError('Duplicate/out-of-order frame')
            reference=list(pose_reference(meta))
            if 'pose_reference' in cur and cur['pose_reference']!=reference:raise ValueError('Pose reference changed inside a scan')
            cur['pose_reference']=reference
            quality=input_quality(meta,full,raw,conf,self.map.raw_time)
            fresh = self.map.integrate(meta, full, raw, conf, rgb)
            # Raw input packets are private, local and replayable; never under public static routes.
            (self.directory/f"{meta['sequence']:04d}.rsc").write_bytes(packet)
            cur.update(frames=cur['frames']+1, sequence=meta['sequence'],
                       timestamp=int(meta['frame_timestamp_ns']), received_at=time.time(),
                       reason='수신 중' if quality['usable'] else '깊이 갱신 불량 · 이 장면은 지도에 추가하지 않아요',
                       latest_raw_is_new=fresh,latest_input_quality=quality,
                       usable_frames=cur.get('usable_frames',0)+int(quality['usable']),
                       quality_rejected_frames=cur.get('quality_rejected_frames',0)+int(not quality['usable']))
            self.latest = (meta, full, raw, conf, rgb, jpeg)
            self.version += 1; self.cache = None; self._save_status()
            return dict(ok=True, frames=cur['frames'], voxels=len(self.map.cells),quality=quality,usable_frames=cur['usable_frames'])

    def end(self, session, reason):
        with self.lock:
            if self.current and session == self.current['session_id']:
                self.current.update(active=False, reason=str(reason)[:160])
                self._save_status(); self.version += 1; self.cache = None

    def status(self):
        with self.lock:
            return dict(connection=dict(url=self.url, token=self.token), version=self.version,
                        session=dict(self.current) if self.current else None, voxels=len(self.map.cells),
                        raw_voxels=sum(c['raw'] for c in self.map.cells.values()),
                        removed_voxels=self.map.removed, limited=self.map.limited,
                        shape_job=self.shape_job, shape_available=self.shape is not None,
                        latest_metadata=self.latest[0] if self.latest else None)

    def model(self):
        with self.lock:
            if self.cache is None:
                self.cache = json_bytes(dict(version=self.version,
                    session_id=self.current['session_id'] if self.current else None,
                    **self.map.export(), shape=self.shape))
            return self.cache

    def _frame_at(self, sequence, session):
        if not self.current or session != self.current['session_id'] or type(sequence) is not int or not 0 <= sequence < MAX_FRAMES:
            raise ValueError('Invalid frame/session')
        if self.latest and self.latest[0]['sequence'] == sequence: return self.latest
        return decode_packet((self.directory/f'{sequence:04d}.rsc').read_bytes())

    def photo(self, sequence, session):
        with self.lock: return self._frame_at(sequence, session)[5]

    def estimate(self, sequence, point, session_id):
        with self.lock:
            if self.shape_job['state'] == 'running': raise ValueError('Shape estimation already running')
            if not isinstance(point, list) or len(point) != 2 or not all(isinstance(x,(int,float)) and math.isfinite(x) for x in point):
                raise ValueError('Invalid point')
            meta, full, raw, conf, rgb, jpeg = self._frame_at(sequence, session_id)
            if not (0 <= point[0] < meta['reference_rgb_width'] and 0 <= point[1] < meta['reference_rgb_height']):
                raise ValueError('Point outside photo')
            session = self.current['session_id']
            folder = self.directory/f'shape-{sequence:04d}-{secrets.token_hex(3)}'
            folder.mkdir()
            meta = {**meta, 'capture_id': folder.name, 'schema_version': 3}
            meta.update(units='meters', min_depth_mm=200, max_depth_mm=5000)
            meta.setdefault('coordinate_system','arcore_world_opengl_y_up')
            # Missing Full pixels can use current-pose confident Raw for the shape fitter.
            full = np.where(full > 0, full, np.where(conf >= 128, raw, 0)).astype('<u2')
            meta['shape_depth_source'] = 'current_full_else_confident_reprojected_raw'
            (folder/'metadata.json').write_bytes(json_bytes(meta))
            for name, array in [('depth_mm.bin', full), ('raw_depth_mm.bin', raw), ('confidence.bin', conf), ('depth_rgb.bin', rgb)]:
                (folder/name).write_bytes(array.tobytes())
            with Image.open(io.BytesIO(jpeg)) as image: image.save(folder/'reference_rgb.png')
            self.shape_job = dict(state='running', message='선택한 상자의 영역·직육면체 추정 중', sequence=sequence)
        threading.Thread(target=self._estimate_worker, args=(folder, point, session), daemon=True).start()

    def _estimate_worker(self, folder, point, session):
        python = ROOT/'.local-output/shape-env/Scripts/python.exe'
        try:
            if not python.is_file(): raise ValueError('CPU shape environment is not installed')
            for args in [['tools.objects.segment_object', str(folder.resolve()), '--point', *map(str, point)],
                         ['tools.objects.fit_object_shape', str(folder.resolve())]]:
                result = subprocess.run([str(python), '-m', *args], cwd=ROOT, capture_output=True, timeout=180,
                                        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                if result.returncode:
                    (folder/'error.log').write_bytes(result.stderr)
                    raise ValueError('상자 추정 실패: 영역 또는 지지면을 찾지 못했어요. 다른 사진·위치를 선택해 주세요.')
            shape = json.loads((folder/'object_shape.json').read_text('utf-8'))
            with self.lock:
                if self.current['session_id'] == session:
                    self.shape = shape
                    self.shape_job = dict(state='done', message='상자 추정 완료 · 숨은 면은 가정이며 실측이 아니에요')
                    self.version += 1; self.cache = None
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            with self.lock:
                if self.current and self.current['session_id'] == session:
                    self.shape_job = dict(state='error', message=str(exc))


class IngestHandler(BaseHTTPRequestHandler):
    server_version = 'RoomScan/1'
    def setup(self):
        super().setup(); self.connection.settimeout(8)

    def log_message(self, *_): pass  # Never log pairing credentials or private payloads.

    def reply(self, code, value):
        body = json_bytes(value)
        self.send_response(code); self.send_header('Content-Type','application/json')
        self.send_header('Content-Length',str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        if not hmac.compare_digest(self.headers.get('Authorization',''), 'Bearer '+self.server.state.token):
            self.reply(401, dict(error='Pairing code mismatch')); return
        try:
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= MAX_BODY or self.headers.get('Transfer-Encoding'):
                self.reply(413, dict(error='Payload too large or missing length')); return
            body = self.rfile.read(size)
            if len(body) != size: raise ValueError('Truncated body')
            if self.path == '/v1/frame':
                result = self.server.state.frame(body)
            elif self.path in ('/v1/start', '/v1/end'):
                item = json.loads(body)
                if self.path.endswith('start'): self.server.state.start(item['session_id'])
                else: self.server.state.end(item['session_id'], item.get('reason','스캔 종료'))
                result = dict(ok=True)
            else:
                self.reply(404, dict(error='Unknown route')); return
            self.reply(200, result)
        except (ValueError, KeyError, TypeError, OSError, OverflowError) as exc:
            self.reply(400, dict(error=str(exc)[:180]))


def start_ingest(address, port, token=None, *, output=None):
    import ipaddress
    ip = ipaddress.ip_address(address)
    # Bind an explicitly chosen RFC1918 interface, never public/all interfaces.
    if not any(ip in ipaddress.ip_network(cidr) for cidr in ('10.0.0.0/8','172.16.0.0/12','192.168.0.0/16')):
        raise ValueError('--lan must be an RFC1918 IPv4 address on this PC')
    server = ThreadingHTTPServer((address, port), IngestHandler)
    state = LiveState(address, server.server_port, token=token, output=output)
    server.daemon_threads = True; server.state = state
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, state
