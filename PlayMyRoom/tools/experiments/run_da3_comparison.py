"""Pinned four-view DA3 comparison inference; held-out image is never loaded here."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / '.local-output/da3-comparison'
SCAN = ROOT / '.local-output/live-scans/dc2139749b474e0cba266031deb06879'
TRAIN = [6, 13, 20, 30]


def main():
    os.environ['MPLCONFIGDIR'] = str(ROOT / '.local-output/da3-mpl-cache')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ['OMP_NUM_THREADS'] = '4'
    sys.path.insert(0, str(ROOT / 'pc-viewer'))
    sys.path.insert(0, str(ROOT / '.local-output/da3-source/src'))
    import numpy as np
    import psutil
    import torch
    from depth_anything_3.api import DepthAnything3
    from live_scan import decode_packet
    from tools.geometry.depth_fusion import camera_matrix
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    images, intrinsics, extrinsics, sources = [], [], [], []
    for sequence in TRAIN:
        path = SCAN / f'{sequence:04d}.rsc'
        meta, *_ = decode_packet(path.read_bytes())
        image = SCAN / f'objects/{sequence:04d}/reference.png'
        k, e = camera_matrix(meta)
        k[0] *= 640 / meta['depth_width']
        k[1] *= 360 / meta['depth_height']
        images.append(str(image.resolve()))
        intrinsics.append(k); extrinsics.append(e)
        sources.append(dict(sequence=sequence, image_sha256=hashlib.sha256(image.read_bytes()).hexdigest(),
                            packet_sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    start = time.perf_counter()
    model = DepthAnything3.from_pretrained(str(ROOT / '.local-output/da3-model'), local_files_only=True).to('cpu').eval()
    load = time.perf_counter()-start
    report = dict(training_sequences=TRAIN, held_out_sequence=37, model='pinned DA3-Small',
                  device='cpu', threads=4, model_load_seconds=load, inputs=sources, runs=[])
    for method in ['da3', 'hybrid']:
        kwargs = {} if method == 'da3' else dict(intrinsics=np.array(intrinsics, dtype=np.float32),
            extrinsics=np.array(extrinsics, dtype=np.float32), align_to_input_ext_scale=True)
        start = time.perf_counter()
        prediction = model.inference(images, process_res=504, infer_gs=False, **kwargs)
        elapsed = time.perf_counter()-start
        arrays = {name: np.asarray(getattr(prediction, name)) for name in
                  ['depth', 'conf', 'extrinsics', 'intrinsics', 'processed_images']}
        for name, array in arrays.items():
            if not np.isfinite(array).all(): raise ValueError('Nonfinite '+name)
        if not (arrays['depth'] > 0).all(): raise ValueError('Nonpositive depth')
        np.savez_compressed(OUT / f'{method}.npz', **arrays)
        row = dict(method=method, inference_seconds=elapsed, depth_shape=list(arrays['depth'].shape),
                   depth_range=[float(arrays['depth'].min()), float(arrays['depth'].max())],
                   process_peak_working_set_bytes=getattr(psutil.Process().memory_info(), 'peak_wset', None))
        report['runs'].append(row)
        (OUT / 'inference.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print(json.dumps(row), flush=True)


if __name__ == '__main__': main()
