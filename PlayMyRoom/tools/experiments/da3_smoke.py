"""Local CPU startup/output check for pinned DA3-Small; not reconstruction accuracy."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]


def run(args):
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_HUB_DISABLE_TELEMETRY'] = '1'
    os.environ.setdefault('OMP_NUM_THREADS', str(args.threads))
    cache = ROOT / '.local-output/da3-mpl-cache'
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(cache))
    sys.path.insert(0, str(args.source.resolve() / 'src'))
    import numpy as np
    import psutil
    import torch
    import trimesh
    from PIL import Image
    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.utils.export.glb import export_to_glb
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    model = DepthAnything3.from_pretrained(str(args.model.resolve()), local_files_only=True).to('cpu').eval()
    load_seconds = time.perf_counter() - started
    inference_times = []
    forward_started = []
    model.model.register_forward_pre_hook(lambda *_: forward_started.append(time.perf_counter()))
    model.model.register_forward_hook(lambda *_: inference_times.append(time.perf_counter() - forward_started[-1]))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    rows = []
    for resolution in args.resolutions:
        folder = args.output / str(resolution)
        folder.mkdir(exist_ok=True)
        start = time.perf_counter()
        prediction = model.inference([str(args.image.resolve())], process_res=resolution, infer_gs=False)
        inference_seconds = time.perf_counter() - start
        arrays = {name: np.asarray(getattr(prediction, name)) for name in ['depth', 'conf', 'extrinsics', 'intrinsics', 'processed_images']}
        for name, array in arrays.items():
            if not array.size or not np.isfinite(array).all():
                raise ValueError('Empty or nonfinite prediction: ' + name)
        assert arrays['depth'].min() > 0 and float(np.ptp(arrays['depth'])) > 0
        np.savez_compressed(folder / 'prediction.npz', **arrays)
        start = time.perf_counter()
        export_to_glb(prediction, str(folder), num_max_points=100000, show_cameras=False)
        export_seconds = time.perf_counter() - start
        glbs = list(folder.rglob('*.glb'))
        assert len(glbs) == 1, glbs
        scene = trimesh.load(str(glbs[0]), force='scene')
        count = sum(len(g.vertices) for g in scene.geometry.values())
        assert count > 0 and np.isfinite(scene.bounds).all()
        depth = arrays['depth'][0]
        lo, hi = np.percentile(depth, [2, 98])
        gray = (np.clip((depth - lo) / max(hi - lo, 1e-8), 0, 1) * 255).astype('uint8')
        Image.fromarray(gray).save(folder / 'relative_depth.png')
        Image.fromarray(arrays['processed_images'][0]).save(folder / 'processed_rgb.png')
        mem = psutil.Process().memory_info()
        rows.append(dict(requested_resolution=resolution, depth_shape=list(depth.shape),
                         relative_depth_range=[float(depth.min()), float(depth.max())],
                         model_forward_seconds=inference_times[-1], inference_seconds=inference_seconds,
                         export_seconds=export_seconds, process_peak_working_set_bytes=getattr(mem, 'peak_wset', mem.rss),
                         glb_points=count, files=[dict(path=str(p.relative_to(args.output)), bytes=p.stat().st_size, sha256=sha(p))
                                                 for p in folder.rglob('*') if p.is_file()]))
        print(json.dumps({k: v for k, v in rows[-1].items() if k != 'files'}), flush=True)
    report = dict(status='cpu_inference_and_export_passed', model='DA3-Small', device='cpu', threads=args.threads,
                  python=platform.python_version(), torch=torch.__version__, cuda_available=torch.cuda.is_available(),
                  model_load_seconds=load_seconds, parameters=sum(p.numel() for p in model.parameters()),
                  source_revision=subprocess.check_output(['git', '-C', str(args.source), 'rev-parse', 'HEAD'], text=True).strip(),
                  source_modified=bool(subprocess.check_output(['git', '-C', str(args.source), 'status', '--porcelain'], text=True).strip()),
                  model_provenance=json.loads((args.model / 'provenance.json').read_bytes()),
                  input=dict(path=str(args.image.resolve()), sha256=sha(args.image)), runs=rows,
                  physical_accuracy_verified=False, shape_quality_accepted=False, metric_scale_verified=False,
                  camera_poses_provided=False, gaussian_rendering_tested=False,
                  scope='One saved RGB image, relative depth, native CPU API and point-cloud GLB. Not real-time, multiview or shape validation.')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print('PASS: local CPU inference, finite arrays, NPZ and reopened GLB; physical/shape accuracy unverified', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, default=ROOT / '.local-output/da3-source')
    p.add_argument('--model', type=Path, default=ROOT / '.local-output/da3-model')
    p.add_argument('--image', type=Path, required=True)
    p.add_argument('--output', type=Path, default=ROOT / '.local-output/da3-smoke')
    p.add_argument('--resolutions', type=int, nargs='+', default=[252])
    p.add_argument('--threads', type=int, default=4)
    run(p.parse_args())
