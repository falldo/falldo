"""Compare two exported voxel scenes from the same camera poses and reserved Raw depths."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import label, generate_binary_structure

from tools.geometry.room_observations import find_floor
from tools.reconstruction.run_live_room_reconstruction import receive, decode_packet


def load_scene(folder):
    points = np.fromfile(folder/'points.bin', '<f4').reshape(-1, 3)
    faces = np.fromfile(folder/'triangles.bin', '<u4').reshape(-1, 3)
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.core.Tensor(points), o3d.core.Tensor(faces))
    colors = np.fromfile(folder/'colors.bin', np.uint8).reshape(-1, 3)
    return scene, colors[faces[:, 0]]


def ray_image(scene, palette, eye, directions):
    rays = np.concatenate((np.broadcast_to(eye, directions.shape), directions), axis=-1).astype('f4')
    result = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)
    depth = result['t_hit'].numpy()
    hit = np.isfinite(depth)
    normals = result['primitive_normals'].numpy()[hit]
    lighting = .65 + .35 * abs(normals @ np.array([.36, .88, .31]))
    color = np.full((*hit.shape, 3), 240, dtype=np.uint8)
    color[hit] = (palette[result['primitive_ids'].numpy()[hit]] * lighting[:, None]).astype(np.uint8)
    return depth, Image.fromarray(color)


def small_components(folder):
    with np.load(folder/'voxels.npz') as stored:
        coords = stored['cells']
    shape = np.ptp(coords, axis=0) + 1
    if np.prod(shape, dtype=float) > 100_000_000:
        return None
    volume = np.zeros(shape, bool)
    volume[tuple((coords - coords.min(axis=0)).T)] = True
    labels, _ = label(volume, structure=generate_binary_structure(3, 3))
    counts = np.bincount(labels[tuple((coords - coords.min(axis=0)).T)])[1:]
    return int(np.count_nonzero(counts <= 8))


def evaluate(scan, original, candidate):
    record = json.loads((candidate/'report.json').read_bytes())
    frames, _ = receive(scan, include_rgb_only=True)
    keys = set(record['held_raw'])
    validation = [frame for frame in frames if frame.key in keys]
    if not validation:
        raise ValueError('The candidate needs reserved Raw frames')
    sizes = [json.loads((folder/'viewer/viewer.json').read_bytes())['voxel_size_in_source_units']
             for folder in (original, candidate)]
    if not np.isclose(*sizes):
        raise ValueError('Compare results at the same voxel resolution')
    size = sizes[0]
    floor = find_floor([f.view for f in frames if f.key not in keys], size)
    examples = np.unique(np.rint(np.linspace(0, len(validation) - 1, min(8, len(validation)))).astype(int))
    board = Image.new('RGB', (3 * 224 * 2, 4 * 296), '#19232c')
    ink = ImageDraw.Draw(board)
    with np.load(candidate/'voxels.npz') as voxels:
        center = np.median(voxels['cells'], axis=0) * size
        extent = np.ptp(np.percentile(voxels['cells'], [1, 99], axis=0), axis=0) * size
    eye = center + np.linalg.norm(extent) * np.array([.64, .72, .68])
    forward = (center - eye) / np.linalg.norm(center - eye)
    side = np.cross(forward, [0, 1, 0])
    side /= np.linalg.norm(side)
    vertical = np.cross(side, forward)
    u, v = np.meshgrid(np.linspace(-.66, .66, 640), np.linspace(.48, -.48, 464))
    directions = forward + u[..., None] * side + v[..., None] * vertical
    overview = Image.new('RGB', (1280, 490), '#19232c')
    def put(image, col, row, title, turns):
        x = (3 * (row % 2) + col) * 224
        y = (row // 2) * 296
        img = ImageOps.contain(image.rotate(-90 * turns, expand=True), (220, 260))
        ink.text((x + 4, y + 4), title, fill='white')
        board.paste(img, (x + (224 - img.width)//2, y + 24))

    results = []
    for col, folder in enumerate((original, candidate), 1):
        scene, palette = load_scene(folder/'viewer')
        _, exterior = ray_image(scene, palette, eye, directions)
        overview.paste(exterior, ((col - 1) * 640, 25))
        ImageDraw.Draw(overview).text(((col - 1) * 640 + 8, 6),
                                      'Previous' if col == 1 else 'Metric aligned', fill='white')
        errors, floor_offsets = [], []
        for i, frame in enumerate(validation):
            v = frame.view
            predicted, image = ray_image(scene, palette, v['eye'], v['directions'])
            checked = v['raw'][::3, ::3]
            error = (predicted[::3, ::3] - v['depth'][::3, ::3])[checked]
            errors.extend(error)
            if floor is not None:
                dy = v['directions'][..., 1]
                measured_y = v['eye'][1] + dy * v['depth']
                mask = v['raw'] & (dy < -.30) & (abs(measured_y - floor[0]) <= size * 2.1)
                floor_offsets.extend((predicted[mask] - v['depth'][mask]) * dy[mask])
            if i in examples:
                index = int(frame.key.rsplit('_', 1)[1])
                meta, *_ = decode_packet((scan/f'{index:04d}.rsc').read_bytes())
                a = meta['texture_to_view_affine']
                turns = round(np.arctan2(a[3], a[0]) / (np.pi/2)) % 4
                row = list(examples).index(i)
                if col == 1:
                    put(Image.open(io.BytesIO(frame.jpeg)), 0, row, f'Camera {index}', turns)
                put(image, col, row, ('Previous' if col == 1 else 'Metric aligned') + f' {index}', turns)
        err = np.abs(errors)
        floor_err = np.abs(floor_offsets)
        results.append(dict(samples=len(err), matches=int((err <= 1.5 * size).sum()), misses=int(np.isinf(err).sum()),
                            median_error_m=float(np.median(err)), floor_samples=len(floor_err),
                            floor_p90_vertical_error_m=float(np.quantile(floor_err, .90)) if len(floor_err) else None,
                            floor_misses=int(np.isinf(floor_err).sum()), small_components=small_components(folder)))
        del scene, palette
    board.save(candidate/'same-camera.jpg', quality=95)
    overview.save(candidate/'same-overview.jpg', quality=94)
    (candidate/'comparison.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(json.dumps(results))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scan', 'original', 'candidate'):
        parser.add_argument(name, type=Path)
    evaluate(**vars(parser.parse_args()))
