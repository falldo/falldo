"""Build a direct occupancy comparison from one saved wireless scan."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.ndimage import minimum_filter

from tools.capture.audit_room_capture import exclude_upward_sheets
from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.reconstruction.reconstruct_room_surfaces import evaluate_room, fuse_room, voxelize_surface
from tools.reconstruction.run_live_room_reconstruction import receive, transform
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def endpoints(views, size):
    bins, palettes = [], []
    for view in views:
        depth = view['depth']
        valid = depth > 0
        points = view['eye'] + view['directions'][valid] * depth[valid, None]
        samples, first = np.unique(np.floor(points / size).astype(np.int32), axis=0, return_index=True)
        bins.append(samples)
        palettes.append(view['rgb'][valid][first])
    cells, ids, counts = np.unique(np.concatenate(bins), axis=0, return_inverse=True, return_counts=True)
    colors = np.column_stack([np.bincount(ids, weights=channel) for channel in np.concatenate(palettes).T])
    return cells, colors / (255 * counts[:, None])


def cell_evidence(cells, views, size):
    """Count surface and clear-ray evidence separately, once per camera neighborhood."""
    centers = (cells + .5) * size
    support = np.zeros(len(cells), dtype=np.uint16)
    clear = np.zeros_like(support)
    raw_support = np.zeros(len(cells), dtype=bool)
    raw_clear = np.zeros_like(support)
    regions = {}
    for view in views:
        region = tuple(np.floor(view['eye'] / .10).astype(int))
        regions.setdefault(region, []).append(view)
    for group in regions.values():
        group_support = np.zeros(len(cells), dtype=bool)
        group_clear = np.zeros_like(group_support)
        group_raw_clear = np.zeros_like(group_support)
        for view in group:
            depth = view['depth']
            camera = centers @ view['pose'][:3, :3].T + view['pose'][:3, 3]
            front = np.flatnonzero(camera[:, 2] > .15)
            x, y, z = camera[front].T
            fx, fy = view['intrinsic'].get_focal_length()
            cx, cy = view['intrinsic'].get_principal_point()
            u = np.rint(x * fx / z + cx).astype(int)
            v = np.rint(y * fy / z + cy).astype(int)
            h, w = depth.shape
            inside = (u >= 1) & (u < w - 1) & (v >= 1) & (v < h - 1)
            u, v, z, index = u[inside], v[inside], z[inside], front[inside]
            measured = depth[v, u]
            tolerance = np.maximum(1.35 * size, .012 * z)
            hit = (measured > 0) & (abs(measured - z) <= tolerance)
            group_support[index] |= hit
            raw_support[index] |= hit & view['raw'][v, u]
            # Invalid/depth-edge pixels and surfaces in front of the cell carry no free-space evidence.
            surface_behind = minimum_filter(depth, size=3, mode='constant')[v, u] > z + 3 * tolerance
            group_clear[index] |= surface_behind
            group_raw_clear[index] |= surface_behind & view['raw'][v, u]
        support += group_support
        clear += group_clear & ~group_support
        raw_clear += group_raw_clear & ~group_support
    return support, raw_support, clear, raw_clear


def direct_voxels(views, size):
    cells, colors = endpoints(views, size)
    if not len(cells):
        raise ValueError('No measured depth endpoints in the scan')
    support, raw_support, clear, raw_clear = cell_evidence(cells, views, size)
    keep = raw_support | (support >= 2)
    keep &= ~((clear >= 2) & (clear > 2 * support) & ((raw_clear >= 2) | ~raw_support))
    if not keep.any():
        raise ValueError('The scan produced no verified occupied cells')
    report = dict(endpoint_cells=len(cells), occupied_cells=int(keep.sum()),
                  occupied_with_raw=int((keep & raw_support).sum()))
    return cells[keep], colors[keep], report


def compare(scan, baseline, output, audit_upward_depth=False):
    frames, _ = receive(scan)
    meta = json.loads((baseline/'camera-source/viewer.json').read_bytes())
    basis = np.array(meta['voxel_grid_to_world_rotation'])
    origin = np.array(meta['voxel_grid_origin'])
    views = [transform(frame.view, basis) for frame in frames]
    train = [view for i, view in enumerate(views) if i % 5 != 2]
    held = views[2::5]
    with np.load(baseline/'observed/voxels.npz') as previous:
        size = float(previous['size'])
        mesh_path = exposed_voxel_surface(previous['cells'], previous['colors'], np.zeros(3), size)
    if audit_upward_depth:
        usable, withheld = exclude_upward_sheets(train, size)
        cells, colors, _ = voxelize_surface(fuse_room(usable, size), size)
        report = dict(method='same_mesh_fusion_without_unverified_upward_sheets', withheld_pixels=withheld)
    else:
        cells, colors, report = direct_voxels(train, size)
    candidate = exposed_voxel_surface(cells, colors, np.zeros(3), size)
    scores = evaluate_room(mesh_path, candidate, held, size)
    raw_held = [{**view, 'depth': np.where(view['raw'], view['depth'], 0)} for view in held if view['raw'].any()]
    raw_scores = evaluate_room(mesh_path, candidate, raw_held, size)
    raw_summary = {side: {metric: sum(frame[side][metric] for frame in raw_scores.values())
                          for metric in ('matched', 'in_front', 'absent', 'samples')}
                   for side in ('previous', 'rebuilt')}
    report.update(held=scores, held_raw=raw_summary, grid_m=size, training_views=len(train), held_views=len(held),
                  ceiling_completion='unknown_where_unobserved')
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(output/'voxels.npz', cells=cells, colors=colors, size=size)
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    # Triangles below only draw the faces of occupied voxels in the existing viewer.
    candidate.vertices = o3d.utility.Vector3dVector(origin + np.asarray(candidate.vertices) @ basis.T)
    write_surface_assets(candidate, baseline/'camera-source', output/'viewer')
    meta.update(points=len(candidate.vertices), triangles=len(candidate.triangles), voxel_count=len(cells),
                voxel_size_in_source_units=size)
    (output/'viewer/viewer.json').write_text(json.dumps(meta), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scan', 'baseline', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--audit-upward-depth', action='store_true',
                        help='Use the original mesh path and exclude unverified camera-facing sheets as a control')
    compare(**vars(parser.parse_args()))
