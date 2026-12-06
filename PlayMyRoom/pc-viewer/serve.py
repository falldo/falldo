"""Loopback-only static viewer and read-only local capture index."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import argparse
import json
import hashlib
from pathlib import Path
import re
import socket
import io
from urllib.parse import unquote, urlsplit
from urllib.parse import parse_qs


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')

ROOT = Path(__file__).resolve().parents[1]
VIEWER = Path(__file__).resolve().parent


class LocalViewerServer(ThreadingHTTPServer):
    # Windows SO_REUSEADDR may silently allow two servers on the same port.
    allow_reuse_address = False

    def server_bind(self):
        if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
        super().server_bind()


class ViewerHandler(SimpleHTTPRequestHandler):
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def log_message(self, message, *args):
        if not self.path.startswith('/api/live/'):
            super().log_message(message, *args)

    def do_GET(self):
        route = urlsplit(self.path).path
        if route.startswith('/api/region/'):
            parts=route.split('/')[3:]
            if len(parts)!=2 or not re.fullmatch('[a-f0-9]{32}',parts[0]) or parts[1] not in ('inferred_report.json','before_planes.ply','inferred_visible.ply'):
                self.send_error(404);return
            folder=ROOT/'.local-output/live-scans'/parts[0]/'structure'
            if not (folder/'inferred_report.json').is_file():self.send_error(404);return
            try:self.live_reply(200,(folder/parts[1]).read_bytes(),'application/json' if parts[1].endswith('.json') else 'application/octet-stream')
            except OSError:self.send_error(404)
            return
        if route.startswith('/api/fusion/'):
            root=ROOT/'.local-output/live-scans'
            if route=='/api/fusion/sessions':
                sessions=[{'id':p.parent.parent.name,'raw_available':(p.parent.parent/'fusion-raw/report.json').is_file()}
                          for p in sorted(root.glob('*/fusion/report.json'),reverse=True) if re.fullmatch('[a-f0-9]{32}',p.parent.parent.name)]
                self.live_reply(200,json_bytes(sessions));return
            parts=route.split('/')[3:]
            if not parts or not re.fullmatch('[a-f0-9]{32}',parts[0]):self.send_error(404);return
            directory=root/parts[0]
            if len(parts)==3 and parts[1]=='photo' and re.fullmatch(r'[0-9]{4}\.jpg',parts[2]):
                try:
                    from PIL import Image
                    from live_scan import decode_packet
                    frame=decode_packet((directory/(parts[2][:-4]+'.rsc')).read_bytes());m=frame[0]
                    import math
                    a=m['texture_to_view_affine'];turns=round(math.atan2(a[3],a[0])/(math.pi/2))%4
                    with Image.open(io.BytesIO(frame[-1])) as photo:
                        output=io.BytesIO();photo.rotate(-90*turns,expand=True).save(output,format='JPEG',quality=90)
                    self.live_reply(200,output.getvalue(),'image/jpeg')
                except (OSError,ValueError):self.send_error(404)
                return
            if len(parts)!=3 or parts[1] not in ('fusion','fusion-raw') or parts[2] not in ('report.json','positions.bin','colors.bin','triangles.bin','provenance.json','surface.ply','field_positions.bin','field_states.bin'):
                self.send_error(404);return
            folder=directory/parts[1]
            if not (folder/'report.json').is_file():self.send_error(404);return
            try:self.live_reply(200,(folder/parts[2]).read_bytes(),'application/json' if parts[2].endswith('.json') else 'application/octet-stream')
            except OSError:self.send_error(404)
            return
        if route.startswith('/api/objects/'):
            root = ROOT/'.local-output/live-scans'
            if route == '/api/objects/sessions':
                sessions=[]
                for report in sorted(root.glob('*/objects/reconstruction.json'),reverse=True):
                    if re.fullmatch('[a-f0-9]{32}',report.parent.parent.name):
                        sessions.append({'id':report.parent.parent.name})
                self.live_reply(200,json_bytes(sessions));return
            parts=route.split('/')[3:]
            if not parts or not re.fullmatch('[a-f0-9]{32}',parts[0]):self.send_error(404);return
            directory=root/parts[0]
            if len(parts)==2 and parts[1]=='report':
                path=directory/'objects/reconstruction.json';kind='application/json'
            elif len(parts)==2 and parts[1]=='cloud.ply':
                path=directory/'observed_voxels.ply';kind='application/octet-stream'
            elif len(parts)==3 and re.fullmatch('[0-9]{4}',parts[1]) and parts[2] in ('overlay.png','reconstruction.png'):
                path=directory/'objects'/parts[1]/parts[2];kind='image/png'
            else:self.send_error(404);return
            try:self.live_reply(200,path.read_bytes(),kind)
            except OSError:self.send_error(404)
            return
        if route.startswith('/api/live/'):
            state = getattr(self.server, 'live', None)
            if state is None:
                self.live_reply(503, json_bytes({'error': 'LAN receiver is not enabled; start with --lan PC_IP'})); return
            if route == '/api/live/status': self.live_reply(200, json_bytes(state.status()))
            elif route == '/api/live/model': self.live_reply(200, state.model())
            elif route == '/api/live/photo':
                query = parse_qs(urlsplit(self.path).query)
                try:
                    photo = state.photo(int(query['sequence'][0]), query['session'][0])
                    self.live_reply(200, photo, 'image/jpeg')
                except (ValueError, KeyError, OSError): self.send_error(404)
            else: self.send_error(404)
            return
        if urlsplit(self.path).path == "/api/captures":
            captures = []
            for meta in sorted((ROOT / "captures").glob("*/metadata.json"), reverse=True):
                if not re.fullmatch(r"\d{8}T\d{6}_\d{3}Z_[a-f0-9]{8}", meta.parent.name):
                    continue
                try:
                    metadata = json.loads(meta.read_text(encoding="utf-8"))
                    if metadata.get("projection_intrinsics") != "camera_texture":
                        continue
                    if not (meta.parent / "cloud.ply").is_file():
                        continue
                    surface = None
                    object_shape = None
                    shape_path = meta.parent/'object_shape.json'
                    if shape_path.is_file():
                        try:
                            candidate = json.loads(shape_path.read_text(encoding='utf-8'))
                            sources = [('metadata.json','source_metadata_sha256'),('reference_rgb.png','source_rgb_sha256'),
                                       ('depth_mm.bin','source_depth_sha256'),('object_mask.png','source_mask_sha256')]
                            required_shape = ('object_shape.ply','object_shape.obj','object_shape_overlay.png')
                            if (candidate.get('capture_id') == meta.parent.name
                                and all(candidate.get(key) == hashlib.sha256((meta.parent/name).read_bytes()).hexdigest() for name,key in sources)
                                and all((meta.parent/name).is_file() for name in required_shape)):
                                object_shape = candidate
                        except (OSError,ValueError):
                            pass
                    report_path = meta.parent / 'surface.json'
                    if report_path.is_file():
                        try:
                            report = json.loads(report_path.read_text(encoding='utf-8'))
                            required = ('surface_original.ply','surface_smoothed.ply','surface_depth_m.bin','surface_smoothed.obj')
                            if (report.get('capture_id') == meta.parent.name
                                and report.get('source_metadata_sha256') == hashlib.sha256(meta.read_bytes()).hexdigest()
                                and report.get('source_depth_sha256') == hashlib.sha256((meta.parent/'depth_mm.bin').read_bytes()).hexdigest()
                                and all((meta.parent/name).is_file() for name in required)):
                                surface = report
                        except (OSError,ValueError):
                            pass
                    variants = [("full", "cloud.ply", "일반 깊이", metadata.get("point_count", 0))]
                    if metadata.get("schema_version", 1) >= 2:
                        variants += [("raw", "raw_cloud.ply", "Raw 깊이", metadata.get("raw_point_count", 0)),
                                     ("filtered", "filtered_cloud.ply", "Raw · 신뢰도 필터", metadata.get("filtered_point_count", 0))]
                    for variant, filename, label, count in variants:
                        if not (meta.parent / filename).is_file():
                            continue
                        captures.append({"id": meta.parent.name + "--" + variant,
                                         "capture_id": meta.parent.name, "variant": variant,
                                         "label": label, "point_count": count,
                                         "url": f"/captures/{meta.parent.name}/{filename}", "metadata": metadata,
                                         "surface": surface if variant == 'full' else None,
                                         "object_shape": object_shape if variant == 'full' else None})
                except (OSError, ValueError):
                    continue
            body = json.dumps(captures, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def live_reply(self, code, body, content_type='application/json; charset=utf-8'):
        self.send_response(code)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        # Prevent a remote web page from issuing local mutations through a browser.
        origin = self.headers.get('Origin', '')
        expected = f'http://127.0.0.1:{self.server.server_port}'
        if origin != expected or self.headers.get('X-Room-Viewer') != '1':
            self.send_error(403); return
        if self.path != '/api/live/shape' or not getattr(self.server, 'live', None):
            self.send_error(404); return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length < 2048: raise ValueError('Invalid payload')
            item = json.loads(self.rfile.read(length))
            self.server.live.estimate(item['sequence'], item['point'], item['session_id'])
            self.live_reply(202, json_bytes({'ok': True}))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            self.live_reply(400, json_bytes({'error': str(exc)}))

    def translate_path(self, path):
        route = unquote(urlsplit(path).path)
        if route.startswith("/captures/"):
            base = ROOT / "captures"
            relative = route[len("/captures/"):]
        else:
            base = VIEWER
            relative = route.lstrip("/") or "index.html"
        target = (base / relative).resolve()
        if not target.is_relative_to(base.resolve()):
            return str(VIEWER / "__not_found__")
        return str(target)

    def list_directory(self, path):
        self.send_error(403, "Directory listing is disabled")
        return None


def main(argv=None, *, open_browser=False):
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument('--lan', help='PC Wi-Fi RFC1918 IPv4; enables authenticated upload on a separate port')
    parser.add_argument('--ingest-port', type=int, default=8766)
    parser.add_argument('--pairing-file', type=Path, help='Private local pairing JSON, used to preserve phone pairing across a receiver restart')
    args = parser.parse_args(argv)
    pairing_token = None
    if args.pairing_file:
        if not args.lan:
            parser.error('--pairing-file requires --lan')
        pairing = json.loads(args.pairing_file.read_text(encoding='utf-8'))
        if pairing.get('url') != f'http://{args.lan}:{args.ingest_port}' or not re.fullmatch(r'[a-f0-9]{16}', pairing.get('token', '')):
            parser.error('Pairing file does not match this LAN receiver')
        pairing_token = pairing['token']
    server = LocalViewerServer(("127.0.0.1", args.port), partial(ViewerHandler, directory=str(VIEWER)))
    ingest = None
    if args.lan:
        from live_scan import start_ingest
        ingest, server.live = start_ingest(args.lan, args.ingest_port, token=pairing_token)
    page = 'live.html' if args.lan else '?demo=1'
    url = f'http://127.0.0.1:{server.server_port}/{page}'
    print(f'3D 화면: {url}  (종료: Ctrl+C)', flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if ingest: ingest.shutdown(); ingest.server_close()


if __name__ == "__main__":
    main()
