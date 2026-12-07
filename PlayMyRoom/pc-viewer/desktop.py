"""Windows Room Scan application with local capture and the existing DA3 viewer."""
import argparse
import ctypes
from http.server import SimpleHTTPRequestHandler
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from urllib.parse import urlsplit

import live_scan
from desktop_network import choose_address
from desktop_window import install_toolbar
from serve import LocalViewerServer, json_bytes

FROZEN = getattr(sys, 'frozen', False)
VIEWER = Path(sys._MEIPASS)/'pc-viewer' if FROZEN else Path(__file__).resolve().parent
if not FROZEN:
    sys.path.insert(0, str(VIEWER.parent/'tools'))
from serve_da3_room import ASSETS, SURFACE_ASSET

BUNDLE_FILES = {*ASSETS, SURFACE_ASSET}
STATIC_FILES = {
    'desktop.html', 'desktop.css', 'desktop.js', 'desktop-preview.js', 'da3-room.html',
    'da3-room.js', 'da3-version-history.json', 'vendor/three/three.module.js',
    'vendor/three/three.core.js', 'vendor/three/OrbitControls.js',
}
VERSION = re.compile(r'[a-z0-9-]+')
SESSION_ID = re.compile(r'[a-f0-9]{32}')


class DesktopHandler(SimpleHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def end_headers(self):
        if self.path.startswith('/data/'):
            self.send_header('Cache-Control', 'no-store')
        super().end_headers()

    def reply(self, data):
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.headers.get('Host') != f'127.0.0.1:{self.server.server_port}':
            return self.send_error(403)
        path = urlsplit(self.path).path
        controller = self.server.controller
        if path == '/api/preview':
            return self.reply(controller.live.model() if controller.live else b'{}')
        if path == '/data/viewer-config.json' and controller.result:
            return self.reply(json_bytes(controller.result[1]))
        return super().do_GET()

    def translate_path(self, path):
        name = urlsplit(path).path.removeprefix('/') or 'desktop.html'
        if name in STATIC_FILES:
            return str(VIEWER/name)
        result = self.server.controller.result
        if result:
            folder, config = result
            if name == 'data/held-view-comparison.jpg':
                return str(folder/'held-view-comparison.jpg')
            parts = name.split('/')
            if (len(parts) == 3 and parts[0] == 'data' and parts[2] in BUNDLE_FILES
                    and parts[1] in {method['id'] for method in config['methods']}):
                return str(folder/parts[1]/parts[2])
        return str(VIEWER/'__not_found__')

    def list_directory(self, path):
        self.send_error(404)
        return None


def read_json(path):
    return json.loads(path.read_bytes())


def valid_scan(path):
    return (SESSION_ID.fullmatch(path.name) and (path/'session.json').is_file()
            and (record := read_json(path/'session.json'))['session_id'] == path.name
            and not record.get('active'))


def result_config(folder):
    manifest = folder/'viewer-config.json'
    if not manifest.is_file():
        return dict(title='DA3 복셀', subtitle='저장한 방의 복원 결과', latest='viewer',
                    methods=[dict(id='viewer', label='촬영한 방 · DA3 복셀')])
    config = read_json(manifest)
    methods = [m for m in config['methods'] if VERSION.fullmatch(m['id'])
               and (folder/m['id']/'viewer.json').is_file()]
    if not methods:
        raise ValueError('열 수 있는 3D 버전이 없습니다.')
    config['methods'] = methods
    if config.get('latest') not in {method['id'] for method in methods}:
        config['latest'] = methods[0]['id']
    return config


class RoomScan:
    def __init__(self, args):
        self.options = args
        self.project = args.project.resolve()
        self.data = args.data_dir.resolve()
        self.scans = self.data/'.local-output/live-scans'
        self.scans.mkdir(parents=True, exist_ok=True)
        self.ingest = self.live = self.result = self.window = None
        self.network_state = '휴대폰을 연결하려면 상단의 휴대폰 연결을 누르세요.'
        self.receiver_requested = threading.Event()
        self.screen = 'capture'
        self.job = None
        self.message = ''
        self.revision = 0
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.server = LocalViewerServer(('127.0.0.1', args.port), DesktopHandler)
        self.server.controller = self

    def run(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.network_thread = threading.Thread(target=self.connect, daemon=True)
        self.network_thread.start()
        with self.lock:
            try:
                if self.options.scan:
                    self.open_path(self.options.scan.resolve())
                else:
                    self.latest_result()
            except (OSError, KeyError, TypeError, ValueError) as error:
                self.message = str(error)
        return f'http://127.0.0.1:{self.server.server_port}/'

    def latest_result(self):
        results = sorted(self.scans.glob('*/da3-result/viewer/viewer.json'),
                         key=lambda path: path.stat().st_mtime, reverse=True)
        if results:
            self.load_result(results[0].parents[1])
        else:
            comparisons = self.project/'.local-output/da3-demo-level/viewer'
            if (comparisons/'viewer-config.json').is_file():
                self.load_result(comparisons)

    def connect(self):
        while not self.stopping.is_set() and not self.receiver_requested.wait(.25):
            pass
        while not self.stopping.is_set():
            if not self.live and not self.options.demo:
                address = self.options.lan or choose_address()
                if address and not self.stopping.is_set():
                    try:
                        self.ingest, self.live = live_scan.start_ingest(address, self.options.ingest_port,
                                                                       output=self.scans)
                        self.network_state = ''
                    except (OSError, ValueError):
                        self.network_state = '수신기를 시작할 수 없습니다. Wi-Fi 연결을 확인해 주세요.'
                else:
                    self.network_state = 'PC를 전화와 같은 Wi-Fi에 연결해 주세요.'
            if self.stopping.wait(4 if not self.live else 8):
                break
            if self.live:
                current = self.live.status()['session']
                if current and current['active']:
                    continue
                address = self.options.lan or choose_address()
                if address != urlsplit(self.live.url).hostname:
                    self.stop_ingest()

    def stop_ingest(self):
        if self.ingest:
            self.ingest.shutdown()
            self.ingest.server_close()
            self.ingest = self.live = None

    def load_result(self, folder):
        self.result = folder, result_config(folder)
        self.revision += 1
        self.screen = 'result'

    def enable_receiver(self):
        self.message = ''
        self.network_state = 'PC 네트워크를 확인하는 중…'
        self.show('capture')
        self.receiver_requested.set()

    def show(self, screen):
        self.screen = screen

    def open_path(self, folder):
        if (folder/'viewer-config.json').is_file():
            self.load_result(folder)
        elif (folder/'viewer/viewer.json').is_file():
            self.load_result(folder)
        elif valid_scan(folder):
            if (folder/'da3-result/viewer/viewer.json').is_file():
                self.load_result(folder/'da3-result')
            else:
                self.restore(folder)
        else:
            raise ValueError('종료한 스캔 폴더나 DA3 결과 폴더를 선택해 주세요.')

    def restore(self, scan):
        if self.job is not None:
            raise ValueError('현재 복원이 끝난 뒤 새 복원을 시작해 주세요.')
        local = self.project/'.local-output'
        model = local/'da3-demo-level/large-1.1'
        infer = local/'da3-env/Scripts/python.exe'
        fusion = local/'mesh-reference-env/Scripts/python.exe'
        if not all(p.is_file() for p in (infer, fusion, model/'model.safetensors', model/'config.json',
                                        local/'da3-source/src/depth_anything_3/api.py')):
            raise ValueError('DA3 모델 설치가 필요합니다. README의 설치 안내대로 준비한 PlayMyRoom 폴더를 선택해 주세요.')
        result = scan/'da3-result'
        phases = [
            ('사진으로 깊이를 계산하는 중…', [str(infer), '-m', 'tools.reconstruction.run_da3_scan_sequence',
                                               str(scan), str(scan/'da3-inference'), str(model)]),
            ('방을 복셀로 만드는 중…', [str(fusion), '-m', 'tools.reconstruction.align_da3_depth',
                                        str(scan), str(scan/'da3-inference'), str(result), '--retain-edges']),
        ]
        self.message = phases[0][0]
        self.job = threading.Thread(target=self.run_restore, args=(phases, result), daemon=True)
        self.job.start()

    def run_restore(self, phases, result):
        try:
            with (result.parent/'da3-run.log').open('wb') as log:
                for message, command in phases:
                    self.message = message
                    with subprocess.Popen(command, cwd=self.project, stdout=log, stderr=subprocess.STDOUT,
                                          creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
                        while process.poll() is None:
                            if self.stopping.wait(.4):
                                process.terminate()
                                return
                        if process.returncode:
                            raise subprocess.CalledProcessError(process.returncode, command)
            self.load_result(result)
            self.message = 'DA3 복원이 완료되었습니다.'
        except (OSError, ValueError, subprocess.SubprocessError):
            self.message = 'DA3 복원에 실패했습니다. 스캔 폴더의 da3-run.log에서 원인을 확인할 수 있습니다.'
        finally:
            self.job = None

    def state(self):
        live = self.live
        status = live.status() if live else {}
        capture = status.get('session') or {}
        return dict(connection=status.get('connection'), frames=capture.get('frames', 0), screen=self.screen,
                    session=capture.get('session_id') or '', active=capture.get('active', False),
                    network=self.network_state, capture_version=status.get('version', -1),
                    can_restore=bool(not capture.get('active') and capture.get('frames', 0) >= 5 and not self.job),
                    busy=bool(self.job), revision=self.revision, message=self.message,
                    ready=bool(self.result))

    def pick(self, kind):
        import webview
        path = self.project if kind == 'project' else self.scans
        selected = self.window.create_file_dialog(webview.FileDialog.FOLDER, directory=str(path))
        if not selected:
            return None
        with self.lock:
            try:
                choice = Path(selected[0]).resolve(strict=True)
                if kind == 'project':
                    if not (choice/'tools/reconstruction/run_da3_scan_sequence.py').is_file():
                        raise ValueError('PlayMyRoom 소스 폴더를 선택해 주세요.')
                    self.project = choice
                    self.message = 'DA3 소스 폴더를 선택했습니다.'
                else:
                    self.open_path(choice)
                return None
            except (OSError, KeyError, TypeError, ValueError) as error:
                return str(error)

    def restore_current(self):
        with self.lock:
            current = self.state()
            if not current['can_restore']:
                return '무선 스캔을 종료한 뒤 실행해 주세요.'
            try:
                self.open_path(self.scans/current['session'])
            except (OSError, ValueError) as error:
                return str(error)

    def close(self):
        self.stopping.set()
        if self.job:
            self.job.join(2)
        self.network_thread.join(13)
        self.stop_ingest()
        self.server.shutdown()
        self.server.server_close()


def main():
    if FROZEN and sys.stdout is None:
        sys.stdout = sys.stderr = open(os.devnull, 'w', encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan', type=Path, nargs='?')
    parser.add_argument('--project', type=Path, default=Path(sys.executable).resolve().parents[1] if FROZEN else VIEWER.parent)
    parser.add_argument('--data-dir', type=Path, default=Path(os.environ.get('LOCALAPPDATA', Path.home()))/'RoomScan')
    parser.add_argument('--lan')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--ingest-port', type=int, default=0)
    parser.add_argument('--demo', action='store_true', help='Open saved results without the mobile receiver')
    args = parser.parse_args()
    import webview

    app = RoomScan(args)
    try:
        url = app.run()
        app.window = webview.create_window('PlayMyRoom', url, width=1380, height=900,
                                           min_size=(860, 600), background_color='#f5f4ef')
        app.window.expose(app.state)
        app.window.events.before_show += lambda: initialize_window(app)
        webview.settings['OPEN_EXTERNAL_LINKS_IN_BROWSER'] = False
        webview.settings['ALLOW_DOWNLOADS'] = True
        webview.start(gui='edgechromium' if sys.platform == 'win32' else None)
    finally:
        app.close()


def initialize_window(app):
    try:
        install_toolbar(app)
    except Exception:
        from traceback import format_exc
        (app.data/'toolbar-error.log').write_text(format_exc(), encoding='utf-8')
        raise


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        if sys.platform != 'win32':
            raise
        from traceback import format_exc
        log = Path(os.environ.get('LOCALAPPDATA', Path.home()))/'RoomScan-startup.log'
        log.write_text(format_exc(), encoding='utf-8')
        ctypes.windll.user32.MessageBoxW(None, f'프로그램을 시작하지 못했습니다.\n{error}\n\n{log}', 'PlayMyRoom', 0x10)
