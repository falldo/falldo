"""Loopback-only, read-only access to this result and the existing local Three.js files."""
import argparse
from datetime import date
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
VERSION_HISTORY=ROOT/'pc-viewer/da3-version-history.json'
RESULT=ROOT/'.local-output/da3-room/room59'
ASSETS=('viewer.json','points.bin','colors.bin','cameras.bin','camera-colors.bin','scene.glb','points.ply')
SURFACE_ASSET='triangles.bin'


def version_ids(bundle):
    config=bundle/'viewer-config.json'
    if not config.is_file():
        return {'da3','hybrid'}
    methods=json.loads(config.read_bytes())['methods']
    ids={method['id'] for method in methods}
    if not ids or len(ids)!=len(methods) or not all(re.fullmatch(r'[a-z0-9-]+', name) for name in ids):
        raise ValueError('Version ids must have unique lowercase names with digits or hyphens')
    return ids


def publish(bundle, name, label, source, keep_current=False, *, recorded_on=None, changes=None,
            series=None, revision=None):
    config=bundle/'viewer-config.json'
    if not config.is_file():
        raise ValueError('The bundle needs a viewer-config.json file')
    if not re.fullmatch(r'[a-z0-9-]+', name) or name in version_ids(bundle) or (bundle/name).exists():
        raise ValueError('Choose a new lowercase version id')
    manifest=json.loads(config.read_bytes())
    item={'id': name, 'label': label}
    if series is not None or revision is not None:
        if not series or not series.strip() or revision is None or revision < 1:
            raise ValueError('Use a non-empty series name and a positive revision together')
        series=series.strip()
        history=json.loads(VERSION_HISTORY.read_bytes())
        for method in manifest['methods']:
            entry={**history.get(method['id'],{}),**method}
            if (entry.get('series'),entry.get('revision'))==(series,revision):
                raise ValueError(f'{series} v{revision} is already registered')
        item.update(series=series,revision=revision)
    if recorded_on:
        item['date'] = recorded_on.isoformat()
    if changes:
        item['changes'] = changes
    if keep_current:
        manifest['methods'].append(item)
    else:
        manifest['methods'].insert(0, item)
        manifest['latest']=name
    metadata=json.loads((source/'viewer.json').read_bytes())
    assets=ASSETS+(SURFACE_ASSET,) if metadata.get('triangles') else ASSETS
    with TemporaryDirectory(dir=bundle) as staged:
        stage=Path(staged)
        variant=stage/name
        variant.mkdir()
        for asset in assets:
            shutil.copyfile(source/asset,variant/asset)
        manifest_stage=stage/config.name
        manifest_stage.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        variant.rename(bundle/name)
        try:
            manifest_stage.replace(config)
        except OSError:
            (bundle/name).rename(variant)
            raise


class Handler(SimpleHTTPRequestHandler):
    extensions_map={**SimpleHTTPRequestHandler.extensions_map,'.js':'text/javascript','.bin':'application/octet-stream','.glb':'model/gltf-binary'}
    def translate_path(self,path):
        route=urlsplit(path).path
        if route=='/':route='/da3-room.html'
        if route in ['/da3-room.html','/da3-room.js','/da3-version-history.json']:
            return str(ROOT/'pc-viewer'/route[1:])
        if route.startswith('/vendor/three/') and route.rsplit('/',1)[1] in ['three.module.js','three.core.js','OrbitControls.js']:
            return str(ROOT/'pc-viewer/vendor/three'/route.rsplit('/',1)[1])
        if route in ['/data/selected-frames.jpg','/data/viewer-config.json','/data/held-view-comparison.jpg']:
            return str(RESULT/route.rsplit('/',1)[1])
        parts=route.split('/')
        if len(parts)==4 and parts[1]=='data' and parts[3] in (*ASSETS,SURFACE_ASSET) and parts[2] in version_ids(RESULT):
            return str(RESULT/parts[2]/parts[3])
        return str(ROOT/'.local-output/da3-room/nonexistent')
    def list_directory(self,path):self.send_error(403);return None
    def end_headers(self):
        route = urlsplit(self.path).path
        if route in ('/', '/da3-room.html', '/da3-version-history.json',
                     '/data/viewer-config.json', '/data/held-view-comparison.jpg'):
            self.send_header('Cache-Control','no-store')
        super().end_headers()


def serve_bundle(bundle, port, open_browser=False):
    global RESULT, ROOT, VERSION_HISTORY
    import sys
    if getattr(sys, 'frozen', False):
        ROOT = Path(sys._MEIPASS)
        VERSION_HISTORY = ROOT/'pc-viewer/da3-version-history.json'
    RESULT = bundle.resolve(strict=True)
    with ThreadingHTTPServer(('127.0.0.1', port), Handler) as server:
        url = f'http://127.0.0.1:{server.server_port}/'
        print(f'DA3 result: {url}', flush=True)
        if open_browser:
            import webbrowser
            webbrowser.open(url)
        server.serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,default=RESULT)
    parser.add_argument('--port',type=int,default=8769)
    parser.add_argument('--publish',nargs=3,metavar=('ID','LABEL','RESULT_FOLDER'),
                        help='Add a result to an existing bundle and make it the default')
    parser.add_argument('--keep-current',action='store_true',help='Append a reference without changing the default')
    parser.add_argument('--date', type=date.fromisoformat, help='Work record date (YYYY-MM-DD)')
    parser.add_argument('--changes', help='Short description of the change shown in the viewer')
    parser.add_argument('--series', help='Version series shown in the viewer')
    parser.add_argument('--revision', type=int, help='Version number within the series')
    args=parser.parse_args()
    RESULT=args.bundle.resolve(strict=True)
    try:
        version_ids(RESULT)
        if args.publish:
            name,label,source=args.publish
            publish(RESULT,name,label,Path(source),args.keep_current,recorded_on=args.date,changes=args.changes,
                    series=args.series,revision=args.revision)
            raise SystemExit()
    except (OSError,ValueError) as error:
        parser.error(str(error))
    serve_bundle(RESULT, args.port)
