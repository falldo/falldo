"""Start a local Room Scan viewer and pair the phone on a private network."""

import argparse
import ipaddress
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import live_scan
import serve


def restore_saved_scan(scan, project, open_browser):
    scan = scan.resolve()
    status = json.loads((scan/'session.json').read_bytes())
    if status.get('active') or status.get('session_id') != scan.name:
        raise ValueError('스캔이 종료된 세션 폴더를 선택하세요.')
    local = project/'.local-output'
    result = scan/'da3-result'
    if not (result/'viewer/viewer.json').is_file():
        infer = local/'da3-env/Scripts/python.exe'
        fusion = local/'mesh-reference-env/Scripts/python.exe'
        model = local/'da3-demo-level/large-1.1'
        if not all(p.is_file() for p in (infer, fusion, model/'model.safetensors')):
            raise ValueError('README의 DA3 환경 준비가 필요합니다. 준비한 저장소는 --project로 지정할 수 있습니다.')
        cache = scan/'da3-inference'
        subprocess.run([str(infer), '-m', 'tools.reconstruction.run_da3_scan_sequence',
                        str(scan), str(cache), str(model)], cwd=project, check=True)
        subprocess.run([str(fusion), '-m', 'tools.reconstruction.align_da3_depth',
                        str(scan), str(cache), str(result), '--retain-edges'], cwd=project, check=True)
    config = dict(title='Room Scan · DA3', subtitle=scan.name, latest='viewer',
                  methods=[dict(id='viewer', label='촬영한 방 · DA3 복셀')])
    (result/'viewer-config.json').write_text(json.dumps(config, ensure_ascii=False), encoding='utf-8')
    from serve_da3_room import serve_bundle
    serve_bundle(result, 0, open_browser)


def choose_address():
    networks = [ipaddress.ip_network(n) for n in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16')]
    addresses = sorted({entry[4][0] for entry in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
                        if any(ipaddress.ip_address(entry[4][0]) in n for n in networks)})
    if not addresses:
        raise ValueError('PC를 휴대폰과 같은 Wi-Fi에 연결한 뒤 다시 실행하세요.')
    if len(addresses) == 1:
        return addresses[0]
    print('휴대폰과 같은 네트워크의 PC 주소를 고르세요.')
    for i, value in enumerate(addresses, 1):
        print(f'{i}. {value}')
    while True:
        answer = input('번호 입력: ').strip()
        if answer.isdecimal() and 1 <= int(answer) <= len(addresses):
            return addresses[int(answer) - 1]


def start():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lan')
    parser.add_argument('--port', type=int, default=0)
    parser.add_argument('--ingest-port', type=int, default=0)
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('scan', type=Path, nargs='?', help='종료된 스캔 폴더를 DA3로 복원')
    default_project = Path(sys.executable).resolve().parents[1] if getattr(sys, 'frozen', False) else serve.ROOT
    parser.add_argument('--project', type=Path, default=default_project)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--data-dir', type=Path, default=Path(os.environ.get('LOCALAPPDATA', Path.home()))/'RoomScan')
    args = parser.parse_args()
    if args.scan:
        if not getattr(sys, 'frozen', False):
            sys.path.insert(0, str(serve.ROOT/'tools'))
        return restore_saved_scan(args.scan, args.project.resolve(), not args.no_browser)
    data = args.data_dir.resolve()
    data.mkdir(parents=True, exist_ok=True)
    live_scan.ROOT = serve.ROOT = data
    if getattr(sys, 'frozen', False):
        serve.VIEWER = Path(sys._MEIPASS)/'pc-viewer'
    print('Room Scan · 이 창을 열어 두세요.', flush=True)
    print('스캔 저장 폴더:', data/'.local-output/live-scans', flush=True)
    options = ['--port', str(args.port), '--ingest-port', str(args.ingest_port)]
    if not args.demo:
        options.extend(['--lan', args.lan or choose_address()])
    serve.main(options, open_browser=not args.no_browser)


if __name__ == '__main__':
    try:
        start()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'시작할 수 없습니다. {error}', file=sys.stderr, flush=True)
        if sys.stdin.isatty():
            input('Enter 키를 누르면 종료합니다.')
        raise SystemExit(1)
