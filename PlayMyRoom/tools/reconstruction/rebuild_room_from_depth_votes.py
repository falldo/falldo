"""Restore an observed room shell directly from calibrated RGB-D ray evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from tools.reconstruction.reconstruct_room_surfaces import evaluate_room, reconstruction_inputs
from tools.reconstruction.reconstruct_visible_surface import export_viewer
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def depth_returns(frames, size):
    """Count separate camera views whose depth returns fall inside each cell."""
    cells_by_view, colors_by_view = [], []
    for view in frames:
        valid = view['depth'] > .1
        points = view['eye'] + view['directions'][valid] * view['depth'][valid, None]
        cells = np.floor(points / size).astype(np.int32)
        unique, first, counts = np.unique(cells, axis=0, return_index=True, return_counts=True)
        reliable = counts >= 3
        cells_by_view.append(unique[reliable])
        colors_by_view.append(view['rgb'][valid][first[reliable]])
    cells, bins, votes = np.unique(np.concatenate(cells_by_view), axis=0, return_inverse=True, return_counts=True)
    colors = np.concatenate(colors_by_view).T
    palette = np.column_stack([np.bincount(bins, weights=channel) for channel in colors])
    return cells, votes, palette / (255 * votes[:, None])


def free_views(cells, frames, size):
    """Vote free only when the whole sampled core precedes the observed depth."""
    votes = np.zeros(len(cells), dtype=np.uint8)
    centers = (cells + .5) * size
    offsets = np.vstack((np.zeros(3), np.eye(3), -np.eye(3))) * (.3 * size)
    for view in frames:
        pose = view['pose']
        rotation = pose[:3, :3]
        camera = centers @ rotation.T + pose[:3, 3]
        valid = np.flatnonzero(camera[:, 2] > .1 + size)
        centers_local = camera[valid]
        intrinsic = view['intrinsic'].intrinsic_matrix
        image = view['depth']
        height, width = image.shape
        back = centers_local[:, 2] + (np.abs(rotation[2]).sum() / 2 + .5) * size
        for offset in offsets @ rotation.T:
            positions = centers_local + offset
            xy = positions[:, :2] / positions[:, 2, None]
            uv = np.rint(xy * intrinsic.diagonal()[:2] + intrinsic[:2, 2]).astype(int)
            u, v = uv.T
            seen = (u >= 0) & (v >= 0) & (u < width) & (v < height)
            through = np.zeros(len(valid), dtype=bool)
            through[seen] = image[v[seen], u[seen]] > back[seen]
            valid, centers_local, back = valid[through], centers_local[through], back[through]
            if not len(valid):
                break
        votes[valid] += 1
    return votes


def recover(cells, present, empty, original, proposals):
    """Keep seen surfaces, and restore attached returns without filling unseen space."""
    low = cells.min(axis=0) - 1
    coords = (cells - low).T
    shape = tuple(coords.max(axis=1) + 2)
    # Strong free-space disagreement can reject a coarse, unsupported old cell.
    keep = original & ((present > 0) | (empty < 2))
    eligible = ~original & (empty == 0) & ((present >= 3) | (proposals & (present >= 2)))
    grid = np.zeros(shape, dtype=bool)
    grid[tuple(coords[:, eligible])] = True
    attached = np.zeros(shape, dtype=bool)
    attached[tuple(coords[:, keep & (present >= 2)])] = True
    neighborhood = ndimage.generate_binary_structure(3, 1)
    touches = ndimage.binary_dilation(attached, structure=neighborhood) & grid
    restored = ndimage.binary_propagation(touches, structure=neighborhood, mask=grid)[tuple(coords)]
    return keep | restored


def upright_connections(cells, colors, measured, frames, size):
    """Bridge at most four occluded cells along a measured post ending at a plate."""
    occupied = set(map(tuple, cells))
    known = set(map(tuple, cells[measured]))
    colors_by_cell = dict(zip(map(tuple, cells), colors))
    suggestions = []
    horizontal = [(dx, dz) for dx in (-1, 0, 1) for dz in (-1, 0, 1)]
    for x, y, z in sorted(known):
        if (x, y + 1, z) in occupied:
            continue
        lower = [(x, level, z) for level in range(y - 5, y + 1)]
        if not all(cell in known for cell in lower):
            continue
        # Reject walls and wide furniture panels, which extend outside a post's cross-section.
        sections = [sum((x + dx, level, z + dz) in known for dx in range(-3, 4) for dz in range(-3, 4))
                    for level in range(y - 4, y)]
        if max(sections) > 8:
            continue
        gap = []
        for height in range(y + 1, y + 6):
            cell = (x, height, z)
            if cell in occupied:
                top = [(x + dx, height, z + dz) for dx, dz in horizontal]
                if cell in known and sum(point in known for point in top) >= 7:
                    suggestions.append((gap, colors_by_cell[(x, y, z)]))
                break
            gap.append(cell)
    if not suggestions:
        return np.empty((0, 3), dtype=int), np.empty((0, 3))
    proposed = np.array([point for gap, _ in suggestions for point in gap])
    clear = free_views(proposed, frames, size) == 0
    verified = {}
    offset = 0
    for gap, color in suggestions:
        end = offset + len(gap)
        if clear[offset:end].all():
            verified.update((point, color) for point in gap)
        offset = end
    return np.array(list(verified), dtype=int).reshape(-1, 3), np.array(list(verified.values())).reshape(-1, 3)


def run(base, source, reader, manifest, baseline, graph_cut, output):
    meta, training, held, _ = reconstruction_inputs(base, source, reader, manifest)
    size = meta['voxel_size_in_source_units']
    returns, present, palette = depth_returns(training, size)
    with np.load(baseline / 'voxels.npz') as data:
        before, before_colors = data['cells'], data['colors']
    with np.load(graph_cut / 'voxels.npz') as data:
        proposals = data['cells']
    cells, indices = np.unique(np.concatenate((returns, before, proposals)), axis=0, return_inverse=True)
    hits, old, graph = np.split(indices, (len(returns), len(returns) + len(before)))
    votes = np.zeros(len(cells), dtype=np.uint8)
    votes[hits] = present
    is_old, is_graph = np.zeros((2, len(cells)), dtype=bool)
    is_old[old], is_graph[graph] = True, True
    free = free_views(cells, training, size)
    colors = np.zeros((len(cells), 3))
    colors[hits], colors[old] = palette, before_colors
    accepted = recover(cells, votes, free, is_old, is_graph)
    measured_cells, measured_colors = cells[accepted], colors[accepted]
    inferred, inferred_colors = upright_connections(measured_cells, measured_colors, votes[accepted] >= 2,
                                                     training, size)
    final_cells = np.concatenate((measured_cells, inferred))
    final_colors = np.concatenate((measured_colors, inferred_colors))
    mesh = exposed_voxel_surface(final_cells, final_colors, np.zeros(3), size)
    old_mesh = exposed_voxel_surface(before, before_colors, np.zeros(3), size)
    views = evaluate_room(old_mesh, mesh, held, size)
    totals = {mode: {k: sum(view[mode][k] for view in views.values()) for k in next(iter(views.values()))[mode]}
              for mode in ('previous', 'rebuilt')}
    report = dict(totals=totals, views=views, views_used=[v['key'] for v in training],
                  removed=int((is_old & ~accepted).sum()), restored=int((accepted & ~is_old).sum()), inferred=len(inferred),
                  graph_cut_proposals=int((is_graph & ~is_old).sum()),
                  graph_cut_proposals_accepted=int((is_graph & ~is_old & accepted).sum()))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'geometry.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    np.savez_compressed(output / 'voxels.npz', cells=final_cells, colors=final_colors, inferred=inferred)
    np.savez_compressed(output / 'evidence.npz', cells=cells, present=votes, empty=free, baseline=is_old,
                        graph_cut=is_graph, accepted=accepted)
    export_viewer(base, output, final_cells, final_colors,
                  method='Calibrated depth surface returns and empty-space evidence', inferred=inferred)
    print({k: v for k, v in report.items() if k not in ('views', 'views_used')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('base', 'source', 'reader', 'manifest', 'baseline', 'graph_cut', 'output'):
        parser.add_argument(argument, type=Path)
    run(**vars(parser.parse_args()))
