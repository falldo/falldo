"""Read-only loopback viewer for the two fixed connected-scan meshes.

Only the named assets are exposed; original scans and pairing data are not served.
"""
import argparse
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
import json
from pathlib import Path
from urllib.parse import urlsplit

ROOT=Path(__file__).resolve().parents[1]
RESULT=ROOT/'.local-output/da3-connected-new/mesh-review'
GRAPH=ROOT/'.local-output/scan-connectivity/9e43e62bcc6349f29ae606de8d80076a/graph.json'
ASSETS={f'/{n}':ROOT/'pc-viewer'/n for n in ['mesh-review.html','mesh-review.css','mesh-review.js','capture-math.js']}
ASSETS.update({f'/vendor/three/{n}':ROOT/'pc-viewer/vendor/three'/n for n in ['three.module.js','three.core.js','OrbitControls.js','PLYLoader.js']})
ASSETS.update({f'/data/{n}':RESULT/n for n in ['hybrid.ply','arcore_full.ply','report.json','held-photo.png','comparison.png']})


class Handler(SimpleHTTPRequestHandler):
    extensions_map={**SimpleHTTPRequestHandler.extensions_map,'.js':'text/javascript','.ply':'application/octet-stream'}
    def do_GET(self):
        if urlsplit(self.path).path=='/data/view.json':
            report=json.loads((RESULT/'report.json').read_bytes());held=report['held_out_sequences'][0]
            graph=json.loads(GRAPH.read_bytes());meta=next(f['metadata'] for f in graph['frames'] if f['sequence']==held)
            body=json.dumps(dict(metadata=meta)).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            return
        super().do_GET()
    def translate_path(self,path):
        route=urlsplit(path).path
        return str(ASSETS.get('/mesh-review.html' if route=='/' else route,RESULT/'nonexistent'))
    def end_headers(self):
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');super().end_headers()
    def list_directory(self,path):self.send_error(403);return None
    def log_message(self,*args):pass


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--port',type=int,default=8770);args=parser.parse_args()
    print(f'Mesh review: http://127.0.0.1:{args.port}/mesh-review.html',flush=True)
    ThreadingHTTPServer(('127.0.0.1',args.port),Handler).serve_forever()
