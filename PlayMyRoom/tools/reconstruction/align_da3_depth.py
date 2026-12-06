"""Anchor DA3 depths to sparse metric observations and check overlapping camera views."""

import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree

from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.geometry.room_observations import find_floor
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface
from tools.reconstruction.fuse_da3_scan_sequence import prediction_views
from tools.reconstruction.reconstruct_room_surfaces import fuse_room, voxelize_surface
from tools.reconstruction.run_live_room_reconstruction import camera_metadata, receive


def neighbours(views, index):
    target = views[index]
    forward = target['pose'][2, :3]
    candidates = []
    for j, other in enumerate(views):
        cosine = forward @ other['pose'][2, :3]
        distance = np.linalg.norm(target['eye'] - other['eye'])
        if j != index and cosine > .55 and .025 < distance < 1.5:
            candidates.append((distance + 2 * (1 - cosine), j))
    return [j for _, j in sorted(candidates)[:10]]


def project(points, view):
    camera = (points - view['eye']) @ view['pose'][:3, :3].T
    z = camera[:, 2]
    k = view['intrinsic'].intrinsic_matrix
    xy = np.rint(camera[:, :2] / np.maximum(z[:, None], .001) * k.diagonal()[:2] + k[:2, 2]).astype(int)
    h, w = view['depth'].shape
    keep = (z > .2) & (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    return keep, xy[keep, 1], xy[keep, 0], z[keep]


def metric_anchors(view, nearby, points, own):
    """Rasterize the nearest observed surface per source before combining observations."""
    h, w = view['depth'].shape
    samples = []
    for j in nearby:
        _, y, x, z = project(points[j], view)
        image = np.full((h, w), np.inf, dtype='f4')
        np.minimum.at(image, (y, x), z)
        samples.append(image)
    reference = np.full((h, w), np.nan, dtype='f4')
    if samples:
        stack = np.sort(np.stack(samples), axis=0)
        count = np.isfinite(stack).sum(axis=0)
        median = np.take_along_axis(stack, ((count - 1) // 2).clip(0)[None], axis=0)[0]
        agrees = (np.abs(stack - np.where(np.isfinite(median), median, 0)) < .025 + .02 * np.where(np.isfinite(median), median, 0)).sum(axis=0)
        use = agrees >= 2
        reference[use] = median[use]
    reference[own > 0] = own[own > 0]
    return reference


def correct_view(view, anchors, log_scale):
    depth = view['depth']
    valid = depth > 0
    calibrated = np.zeros_like(depth)
    if not valid.any():
        return calibrated
    y, x = np.nonzero(valid)
    log_depth = np.log(depth[valid])
    residual = np.log(anchors[valid]) - log_depth - log_scale
    seed = np.isfinite(residual) & (abs(residual) < .28)
    correction = np.zeros(len(x))
    if seed.any():
        features = np.column_stack((x / 9., y / 9., log_depth / .09, view['rgb'][valid] / 80.))
        distances, ids = cKDTree(features[seed]).query(features, k=np.arange(1, min(12, seed.sum()) + 1))
        weights = np.exp(-.5 * distances**2)
        correction = (weights * residual[seed][ids]).sum(axis=1) / (.08 + weights.sum(axis=1))
    calibrated[valid] = np.exp(log_depth + log_scale + correction)
    return calibrated


def check_other_views(views, near, index, anchors, size):
    """Average compatible depths along the ray and reject surfaces in measured free space."""
    view = views[index]
    depth = view['depth']
    rays = view['directions'].reshape(-1, 3)
    flat = depth.ravel()
    ids = np.flatnonzero(flat)
    points = view['eye'] + rays[ids] * flat[ids, None]
    total = flat[ids].copy()
    support = np.zeros(len(ids), dtype=int)
    free = np.zeros(len(ids), dtype=int)
    for j in near:
        other = views[j]
        keep, y, x, z = project(points, other)
        positions = np.flatnonzero(keep)
        other_depth = other['depth'][y, x]
        tolerance = size * 2 + z * .015
        delta = other_depth - z
        free[positions] += delta > tolerance
        matches = (other_depth > 0) & (abs(delta) <= tolerance)
        other_points = other['eye'] + other['directions'][y[matches], x[matches]] * other_depth[matches, None]
        target_z = (other_points - view['eye']) @ view['pose'][2, :3]
        total[positions[matches]] += target_z
        support[positions[matches]] += 1
    observed = np.abs(anchors.ravel()[ids] - flat[ids]) <= 2 * size
    keep = observed | ((support > 0) & (free <= support + 1)) | ((support == 0) & (free == 0))
    result = np.zeros_like(flat)
    result[ids[keep]] = total[keep] / (1 + support[keep])
    return result.reshape(depth.shape)


def level_measured_floor(views, frames, measured, size):
    evidence = [{**f.view, 'depth': d} for f, d in zip(frames, measured) if d.any()]
    floor = find_floor(evidence, size) if evidence else None
    if floor is None:
        return 0
    height, patches = floor
    tree = cKDTree(patches)
    count = 0
    for v in views:
        z = v['depth']
        dy = v['directions'][..., 1]
        mask = (z > 0) & (dy < -.3) & (abs(v['eye'][1] + dy * z - height) <= 2 * size)
        y, x = np.nonzero(mask)
        points = v['eye'] + v['directions'][mask] * z[mask, None]
        dist, _ = tree.query(np.floor(points[:, [0, 2]] / (2 * size)))
        # Only level pixels inside a patch substantiated by independent camera positions.
        y, x = y[dist == 0], x[dist == 0]
        z[y, x] = (height - v['eye'][1]) / dy[y, x]
        count += len(x)
    return count


def reconstruct(scan, inference, output, size, holdout, retain_edges):
    frames, count = receive(scan, include_rgb_only=True)
    da3, _, _ = prediction_views(scan, inference, frames, count, check_edges=not retain_edges)
    near = [neighbours(da3, i) for i in range(count)]
    measured = []
    points = []
    for i, frame in enumerate(frames):
        v = frame.view
        raw = np.where(v['raw'], v['depth'], 0.)
        if holdout and i % 5 == 2:
            raw.fill(0)
        measured.append(raw)
        points.append(v['eye'] + v['directions'][raw > 0] * raw[raw > 0, None])
    anchors = [metric_anchors(v, near[i], points, measured[i]) for i, v in enumerate(da3)]
    log_scales = np.full(count, np.nan)
    for i, (v, reference) in enumerate(zip(da3, anchors)):
        valid = np.isfinite(reference) & (v['depth'] > 0)
        if valid.sum() >= 32:
            log_scales[i] = np.median(np.log(reference[valid] / v['depth'][valid]))
    indices = np.flatnonzero(np.isfinite(log_scales))
    if not len(indices):
        raise ValueError('Insufficient metric observations to align this capture')
    scales = np.interp(np.arange(count), indices, log_scales[indices])
    calibrated = [{**v, 'depth': correct_view(v, ref, s)} for v, ref, s in zip(da3, anchors, scales)]
    views = [{**v, 'depth': check_other_views(calibrated, near[i], i, anchors[i], size)}
             for i, v in enumerate(calibrated)]
    floor_pixels = level_measured_floor(views, frames, measured, size) if retain_edges else 0
    surface = fuse_room(views, size)
    if not surface.has_triangles():
        raise ValueError('No surface supported by this capture')
    cells, colors, _ = voxelize_surface(surface, size)
    mesh = exposed_voxel_surface(cells, colors, np.zeros(3), size)
    output = output.resolve()
    output.parent.mkdir(exist_ok=True, parents=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp)/'result'
        if os.name == 'nt' and staged.drive.lower() == Path.cwd().drive.lower():
            staged = Path(os.path.relpath(staged))
        staged.mkdir()
        meta = camera_metadata(staged/'cameras', views, np.eye(3), [], size)
        write_surface_assets(mesh, staged/'cameras', staged/'viewer')
        used = sum(bool(v['depth'].any()) for v in views)
        meta.update(points=len(mesh.vertices), triangles=len(mesh.triangles), voxel_count=len(cells),
                    source_frames=count, fused_frames=used)
        (staged/'viewer/viewer.json').write_text(json.dumps(meta), encoding='utf-8')
        np.savez_compressed(staged/'voxels.npz', cells=cells, colors=colors, size=size)
        report = dict(source_frames=count, fused_frames=used, metric_scales=np.exp(scales).tolist(),
                      retain_edges=retain_edges, floor_observations_leveled=floor_pixels,
                      direct_scale_frames=indices.tolist(), held_raw=[f.key for f in frames[2::5]] if holdout else [])
        (staged/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        staged.rename(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scan', 'inference', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--voxel-size', type=float, default=.015)
    parser.add_argument('--holdout', action='store_true', help='Reserve every fifth Raw depth frame for evaluation')
    parser.add_argument('--retain-edges', action='store_true',
                        help='Use cross-view visibility for edges and level independently measured floor patches')
    args = parser.parse_args()
    if not np.isfinite(args.voxel_size) or args.voxel_size <= 0:
        parser.error('--voxel-size must be positive')
    reconstruct(args.scan, args.inference, args.output, args.voxel_size, args.holdout, args.retain_edges)
