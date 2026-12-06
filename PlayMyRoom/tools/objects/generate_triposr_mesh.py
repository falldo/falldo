"""Run the official TripoSR network on an already segmented object using a CPU."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import ModuleType
from unittest.mock import patch

import numpy as np
from PIL import Image


def load_foreground(photo_path, mask_path, turn):
    with Image.open(photo_path) as photo, Image.open(mask_path) as mask:
        rgb = photo.convert('RGBA')
        alpha = mask.convert('L').point(lambda value: 255 if value else 0)
    if rgb.size != alpha.size or alpha.getbbox() is None:
        raise ValueError('Use a nonempty object mask with the same dimensions as the photo')
    rgb.putalpha(alpha)
    return rgb.rotate(turn, expand=True)


def generate(args):
    import torch
    from skimage.measure import marching_cubes

    torch.set_num_threads(args.threads)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TORCH_FORCE_WEIGHTS_ONLY_LOAD'] = '1'
    if not (args.source / 'tsr/system.py').is_file():
        raise ValueError('Use the pinned official TripoSR source directory')
    sys.path.insert(0, str(args.source.resolve()))

    def extract_surface(field, level):
        vertices, faces, _, _ = marching_cubes(field.detach().cpu().numpy(), level=level)
        # The upstream helper expects the torchmcubes axis order before swapping it.
        return torch.from_numpy(vertices[:, ::-1].copy()), torch.from_numpy(faces.astype(np.int64))

    def require_object_mask(*_, **__):
        raise RuntimeError('Supply a precomputed foreground mask')

    rembg = ModuleType('rembg')
    rembg.remove = require_object_mask
    torchmcubes = ModuleType('torchmcubes')
    torchmcubes.marching_cubes = extract_surface
    with patch.dict(sys.modules, {'rembg': rembg, 'torchmcubes': torchmcubes}):
        from tsr.models.tokenizers import image as tokenizer
        from tsr.system import TSR
        from tsr.utils import resize_foreground

        args.output.mkdir(parents=True, exist_ok=False)
        fg = resize_foreground(load_foreground(args.photo, args.mask, args.turn), 0.85)
        pixels = np.asarray(fg).astype(np.float32) / 255
        rgb = pixels[..., :3] * pixels[..., 3:] + 0.5 * (1 - pixels[..., 3:])
        image = Image.fromarray(np.rint(rgb * 255).astype(np.uint8))
        image.save(args.output / 'model-input.png')

        start = time.perf_counter()
        with patch.object(tokenizer, 'hf_hub_download', return_value=str(args.dino_config.resolve())):
            model = TSR.from_pretrained(str(args.weights.resolve()), 'config.yaml', 'model.ckpt').eval()
        model.renderer.set_chunk_size(8192)
        load_time = time.perf_counter() - start
        print(f'Weights loaded in {load_time:.1f}s', flush=True)
        start = time.perf_counter()
        with torch.inference_mode():
            codes = model([image], device='cpu')
            inference_time = time.perf_counter() - start
            print(f'Image inference completed in {inference_time:.1f}s', flush=True)
            start = time.perf_counter()
            mesh, = model.extract_mesh(codes, has_vertex_color=True, resolution=args.resolution)
        extraction_time = time.perf_counter() - start
        if not len(mesh.faces) or not np.isfinite(mesh.vertices).all():
            raise RuntimeError('TripoSR did not generate a finite triangle surface')
        mesh.fix_normals(multibody=True)
        mesh.export(args.output / 'canonical.ply')
        mesh.export(args.output / 'canonical.glb')
    result = dict(device='cpu', resolution=args.resolution, threads=args.threads, weights_load_s=load_time,
                  inference_s=inference_time, extraction_s=extraction_time, triangles=len(mesh.faces),
                  bounds=mesh.bounds.tolist(), photo_sha256=hashlib.sha256(args.photo.read_bytes()).hexdigest(),
                  mask_sha256=hashlib.sha256(args.mask.read_bytes()).hexdigest())
    (args.output / 'generation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'weights', 'dino_config', 'photo', 'mask', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--turn', type=int, choices=(0, 90, -90, 180), default=0)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resolution', type=int, default=128)
    args = parser.parse_args()
    if args.threads < 1 or args.resolution < 32:
        parser.error('Use at least one thread and a mesh resolution of 32 or higher')
    generate(args)


if __name__ == '__main__':
    main()
