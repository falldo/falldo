"""Run locally cached DA3 on every RGB frame of a saved wireless scan."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]


def windows(count, length, overlap):
    if not 2 <= length or not 1 <= overlap < length or count < 2:
        raise ValueError('Use sliding windows with at least two frames and positive overlap')
    first = 0
    while True:
        last = min(first + length, count)
        yield first, last
        if last == count:
            break
        first = last - overlap


def run(scan, output, model_dir, length, overlap, resolution):
    threads = min(6, os.cpu_count() or 4)
    os.environ.update(OMP_NUM_THREADS=str(threads), HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
                      MPLCONFIGDIR=str(ROOT/'.local-output/da3-mpl-cache'))
    sys.path[:0] = [str(ROOT/'pc-viewer'), str(ROOT/'.local-output/da3-source/src')]
    import numpy as np
    import torch
    from PIL import Image
    from depth_anything_3.api import DepthAnything3
    from tools.geometry.depth_fusion import camera_matrix
    from live_scan import decode_packet, pose_reference

    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    frames, photos, intrinsics, poses = [], [], [], []
    coordinate_frames = set()
    for path in sorted(scan.glob('*.rsc'), key=lambda p: int(p.stem)):
        packet = path.read_bytes()
        meta, *_, jpeg = decode_packet(packet)
        if meta['session_id'] != scan.name:
            raise ValueError(f'{path.name} belongs to a different scan')
        coordinate_frames.add(tuple(pose_reference(meta)))
        k, pose = camera_matrix(meta)
        k[0] *= meta['reference_rgb_width'] / meta['depth_width']
        k[1] *= meta['reference_rgb_height'] / meta['depth_height']
        with Image.open(io.BytesIO(jpeg)) as decoded:
            photos.append(np.array(decoded.convert('RGB')))
        frames.append(dict(sequence=meta['sequence'], timestamp_ns=int(meta['frame_timestamp_ns']),
                           sha256=hashlib.sha256(packet).hexdigest()))
        intrinsics.append(k)
        poses.append(pose)
    if len(coordinate_frames) != 1:
        raise ValueError('All frames must share the same ARCore scan coordinate reference')
    batches = [list(bounds) for bounds in windows(len(frames), length, overlap)]
    config = json.loads((model_dir/'config.json').read_bytes())
    with (model_dir/'model.safetensors').open('rb') as weight_file:
        weights_hash = hashlib.file_digest(weight_file, 'sha256').hexdigest()
    manifest = dict(session=scan.name, frames=frames, windows=batches, resolution=resolution,
                    model=config['model_name'], weights_sha256=weights_hash, device='cpu', threads=threads)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output/'input.json'
    if manifest_path.exists():
        if manifest != json.loads(manifest_path.read_bytes()):
            raise ValueError('Existing window data use different inputs or settings')
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    files = [output/f'window-{i:03d}.npz' for i in range(len(batches))]
    if all(path.is_file() for path in files):
        print(f'All {len(frames)} DA3 frames are already available in {len(batches)} windows', flush=True)
        return
    model = DepthAnything3.from_pretrained(str(model_dir), local_files_only=True).to('cpu').eval()
    print(f'Processing all {len(frames)} frames in {len(batches)} windows at {resolution}px', flush=True)
    for i, ((start, stop), destination) in enumerate(zip(batches, files)):
        if destination.is_file():
            continue
        before = perf_counter()
        window_poses = np.asarray(poses[start:stop], dtype=np.float32)
        prediction = model.inference(photos[start:stop], extrinsics=window_poses,
                                     intrinsics=np.asarray(intrinsics[start:stop], dtype=np.float32),
                                     align_to_input_ext_scale=True, process_res=resolution, infer_gs=False)
        if not np.allclose(prediction.extrinsics, window_poses[:, :3], atol=1e-4):
            raise ValueError('The predicted depth is not expressed in the original camera poses')
        if not np.isfinite(prediction.depth).all() or not (prediction.depth > 0).all():
            raise ValueError(f'Window {i + 1} produced invalid depth')
        with destination.with_suffix('.tmp').open('wb') as staged:
            np.savez_compressed(staged, depth=prediction.depth, confidence=prediction.conf,
                                intrinsics=prediction.intrinsics, elapsed_s=perf_counter()-before)
        destination.with_suffix('.tmp').replace(destination)
        print(f'Window {i + 1}/{len(batches)}: frames {start} to {stop - 1}, {perf_counter()-before:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scan', 'output', 'model_dir'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--length', type=int, default=10)
    parser.add_argument('--overlap', type=int, default=3)
    parser.add_argument('--resolution', type=int, default=336)
    run(**vars(parser.parse_args()))
