"""Restore measured object surfaces from aligned RGB-D and class-agnostic masks."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from tools.experiments.compare_object_mesh import ray_scene
from tools.reconstruction.rebuild_fine_room import export
from tools.reconstruction.rebuild_room_from_depth_votes import free_views
from tools.reconstruction.reconstruct_room_surfaces import calibrated_frame, evaluate_room
from tools.objects.refine_registered_furniture import register
from tools.objects.refine_voxel_objects import face_owners
from tools.objects.scan_furniture_voxels import read_frames
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def mask_owners(masks, nearby, assigned):
    """Accept an image mask only when its measured footprint identifies the object."""
    result = np.zeros(len(nearby), dtype=np.int32)
    for mask in masks:
        inside = mask & (assigned > 0)
        if inside.sum() < 40:
            continue
        ids, counts = np.unique(assigned[inside], return_counts=True)
        dominant = counts.argmax()
        if counts[dominant] < .64 * counts.sum():
            continue
        ident = ids[dominant]
        result[mask & (nearby == ident)] = ident
    return result


def connected_components(candidates, anchors):
    """Keep additions attached to a measured piece of their own object."""
    anchored = set()
    pending = set(candidates)
    offsets = ((1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1))
    while pending:
        key = pending.pop()
        ident = candidates[key][0]
        component = [key]
        touches = False
        for x,y,z in component:
            for dx,dy,dz in offsets:
                neighbor = (x+dx,y+dy,z+dz)
                touches |= anchors.get(neighbor) == ident
                if neighbor in pending and candidates[neighbor][0] == ident:
                    pending.remove(neighbor)
                    component.append(neighbor)
        if touches and len(component) >= 2:
            anchored.update(component)
    return {key: candidates[key] for key in anchored}


def load_inputs(base, source, reader, manifest, stride):
    meta = json.loads((base / 'viewer.json').read_bytes())
    coarse = meta['voxel_size_in_source_units']
    origin = np.asarray(meta['voxel_grid_origin'])
    basis = np.asarray(meta['voxel_grid_to_world_rotation'])
    frames, shots = read_frames(source, reader, depth_stride=stride, include_poses=True, manifest_path=manifest)
    scale, rotation, shift, _ = register(base, shots, coarse)

    def into_grid(points):
        return (scale * np.asarray(points) @ rotation.T + shift - origin) @ basis

    return meta, frames, lambda frame: calibrated_frame(frame, into_grid, scale)


def collect(frames, calibrate, masks, cells, identifiers, size):
    """Gather depth and identity independently, once per view and cell."""
    anchors = dict(zip(map(tuple, cells[identifiers > 0]), identifiers[identifiers > 0]))
    object_centers = (cells[identifiers > 0] + .5) * size
    object_ids = identifiers[identifiers > 0]
    tree = cKDTree(object_centers)
    lo, hi = cells.min(axis=0) - 6, cells.max(axis=0) + 7
    shape = hi - lo
    cell_lookup = np.full(shape, -1, dtype=np.int32)
    cell_lookup[tuple((cells - lo).T)] = np.arange(len(cells))
    observed = np.zeros(len(cells), dtype=np.uint16)
    proposals = defaultdict(dict)
    for frame in frames:
        view = calibrate(frame)
        key = view['key']
        depth = view['depth']
        valid = depth > .1
        points = view['eye'] + view['directions'][valid] * depth[valid, None]
        grid = np.floor(points / size).astype(np.int32)
        inside = ((grid >= lo) & (grid < hi)).all(axis=1)
        points, grid = points[inside], grid[inside]
        occupied_index = cell_lookup[tuple((grid - lo).T)]
        cells_seen, count = np.unique(occupied_index[occupied_index >= 0], return_counts=True)
        observed[cells_seen[count >= 2]] += 1
        mask_path = masks / (key + '.npz')
        if not mask_path.is_file():
            continue
        known = np.zeros(len(grid), dtype=np.int32)
        hit = occupied_index >= 0
        known[hit] = identifiers[occupied_index[hit]]
        distances, nearest = tree.query(points, distance_upper_bound=5 * size, workers=4)
        near = np.isfinite(distances)
        owner = np.zeros(len(grid), dtype=np.int32)
        owner[near] = object_ids[nearest[near]]
        # Use the photos to extend ownership only to neighboring depth returns.
        u, v = (axis[valid][inside] for axis in view['uv'])
        with np.load(mask_path) as data:
            owner = mask_owners(data['masks'][data['scores'] >= .65][:, v, u], owner, known)
        choose = ~hit & (owner > 0)
        if not choose.any():
            continue
        pixels, indexes, repeats = np.unique(
            np.column_stack((grid[choose], owner[choose])), axis=0, return_index=True, return_counts=True)
        rgb = view['rgb'][valid][inside][choose][indexes].astype(float) / 255.
        for row, palette in zip(pixels[repeats >= 2], rgb[repeats >= 2]):
            ident = row[3]
            cell = tuple(row[:3])
            count, color = proposals[cell].get(ident, (0, np.zeros(3)))
            proposals[cell][ident] = count + 1, color + palette
    proposed = {}
    for cell, votes in proposals.items():
        if len(votes) == 1:
            ident, (count, palette) = next(iter(votes.items()))
            if count >= 2:
                proposed[cell] = ident, palette / count
    return observed, proposed, anchors


def boundary_planes(meta):
    """Find the floor, ceiling and the large vertical planes of the room."""
    origin = np.asarray(meta['voxel_grid_origin'])
    basis = np.asarray(meta['voxel_grid_to_world_rotation'])
    planes = [(np.asarray(p['normal']) @ basis, (np.asarray(p['center']) - origin) @ basis)
              for p in meta['room_grid_planes']]
    horizontal = sorted(((n, c) for n, c in planes if abs(n[1]) > .9), key=lambda pair: pair[1][1])
    return horizontal[:1] + horizontal[-1:] + [(n,c) for n,c in planes if abs(n[1]) < .2]


def preserve_room_structure(cells, identifiers, size, planes):
    """Reserve room faces and broad object tags actually belonging to those faces."""
    centers = (cells + .5) * size
    protected = np.zeros(len(cells), dtype=bool)
    structure_ids = set()
    groups = {ident: centers[identifiers == ident] for ident in np.unique(identifiers[identifiers > 0])}
    for normal, center in planes:
        protected |= abs((centers - center) @ normal) <= 1.75 * size
        tangents = np.delete(np.arange(3), np.argmax(abs(normal)))
        for ident, points in groups.items():
            broad = min(np.ptp(points[:, tangents], axis=0)) >= 16 * size
            if broad and (abs((points - center) @ normal) <= 6.4 * size).mean() >= .75:
                structure_ids.add(ident)
    return protected | np.isin(identifiers, list(structure_ids))


def foreground_disagreements(mesh, cells, identifiers, observed, size, protected, training):
    """Locate the visible faces repeatedly hit in measured air near an object."""
    centers = (cells + .5) * size
    ownership = cKDTree(centers[identifiers > 0])
    distance, _ = ownership.query(centers, distance_upper_bound=2 * size, workers=4)
    eligible = (observed == 0) & ~protected & np.isfinite(distance)
    grid = np.rint(np.asarray(mesh.vertices).reshape(-1, 4, 3) / size).astype(int)
    owners, _ = face_owners(grid)
    ordering = dict(zip(map(tuple, cells), np.arange(len(cells))))
    face_index = np.array([ordering[tuple(cell)] for cell in owners])
    predicted = ray_scene(mesh)
    early = np.zeros(len(cells), dtype=np.int32)
    same = np.zeros(len(cells), dtype=np.int32)
    for view in training:
        valid = view['depth'] > .1
        direction = view['directions'][valid]
        rays = np.column_stack((np.broadcast_to(view['eye'], direction.shape), direction)).astype('f4')
        hit = predicted.cast_rays(o3d.core.Tensor(rays), nthreads=4)
        depth = hit['t_hit'].numpy()
        found = np.isfinite(depth)
        ids = face_index[hit['primitive_ids'].numpy()[found] // 2]
        error = depth[found] - view['depth'][valid][found]
        actual_match = np.unique(ids[(abs(error) <= .9 * size) & eligible[ids]])
        conflicts, counts = np.unique(ids[(error < -2 * size) & eligible[ids]], return_counts=True)
        same[actual_match] += 1
        early[conflicts[counts >= 3]] += 1
    return np.flatnonzero(eligible & (same == 0) & (early >= 3))


def run(base, source, reader, manifest, baseline, labels, masks, output, stride):
    meta, frames, calibrate = load_inputs(base, source, reader, manifest, stride)
    train = [frame for frame in frames if not frame[-1]]
    held = [calibrate(frame) for frame in frames if frame[-1]]
    recover_prepared(base, baseline, labels, masks, output, stride, meta, train, held, calibrate)


def recover_prepared(base, baseline, labels, masks, output, stride, meta, train, held, calibrate):
    """Apply the same fixed correction to already calibrated fitting and audit views."""
    coarse = meta['voxel_size_in_source_units']
    with np.load(baseline / 'voxels.npz') as data:
        cells, colors, size, inferred = data['cells'], data['colors'], float(data['size']), data['inferred']
    with np.load(labels / 'instances.npz') as data:
        lookup = {tuple(cell): ident for cell, ident in zip(data['cells'], data['voxel_ids']) if ident}
    identifiers = np.asarray([lookup.get(tuple(cell), 0) for cell in np.floor((cells + .5) * size / coarse).astype(int)])
    observed, proposed, anchors = collect(train, calibrate, masks, cells, identifiers, size)
    print('Repeated masked returns', len(proposed), flush=True)
    add_keys = np.asarray(list(proposed), dtype=int).reshape(-1, 3)
    suspect = np.flatnonzero((observed == 0) & (identifiers > 0))
    # Geometry is only removed where several cameras see through the cube core.
    checked = np.concatenate((add_keys, cells[suspect]))
    blocked = free_views(checked, (calibrate(frame) for frame in train), size)
    valid = {key: proposed[key] for key, votes in zip(proposed, blocked[:len(add_keys)]) if votes == 0}
    accepted = connected_components(valid, anchors)
    discard = suspect[blocked[len(add_keys):] >= 4]
    print('Attached restorations', len(accepted), 'Free-space removal candidates', len(discard), flush=True)
    output.mkdir(parents=True, exist_ok=False)
    added = np.asarray(list(accepted), dtype=int).reshape(-1, 3)
    added_colors = np.asarray([color for _, color in accepted.values()]).reshape(-1, 3)
    ownership = {key: int(value[0]) for key, value in accepted.items()}
    before = exposed_voxel_surface(cells, colors, np.zeros(3), size)
    marked = foreground_disagreements(before, cells, identifiers, observed, size,
                                      preserve_room_structure(cells, identifiers, size, boundary_planes(meta)),
                                      (calibrate(frame) for frame in train))
    print('Visible unsupported foreground', len(marked), flush=True)
    results = {}
    guard = preserve_room_structure(np.concatenate((cells, added)),
                                    np.concatenate((identifiers, list(ownership.values()))),
                                    size, boundary_planes(meta))
    current_guard, addition_guard = guard[:len(cells)], guard[len(cells):]
    accepted_additions = {key: ownership[key] for key, blocked in zip(ownership, addition_guard) if not blocked}
    for mode in ('restore', 'replace', 'foreground'):
        keep = np.ones(len(cells), dtype=bool)
        if mode != 'restore':
            keep[discard] = False
        if mode == 'foreground':
            keep[marked] = False
        keep |= current_guard
        new_cells = np.concatenate((cells[keep], added[~addition_guard]))
        new_colors = np.concatenate((colors[keep], added_colors[~addition_guard]))
        new_mesh = exposed_voxel_surface(new_cells, new_colors, np.zeros(3), size)
        evaluation = evaluate_room(before, new_mesh, held, size)
        results[mode] = {typ: {key: int(sum(frame[typ][key] for frame in evaluation.values()))
                               for key in ('matched','in_front','absent','samples')}
                         for typ in ('previous', 'rebuilt')}
        results[mode]['removed'] = int((~keep).sum())
        folder = output / mode
        folder.mkdir()
        inferred_kept = set(map(tuple, inferred)) - set(map(tuple, cells[~keep]))
        voxel_ids = np.concatenate((identifiers[keep], np.asarray(list(accepted_additions.values()), dtype=np.int32)))
        np.savez_compressed(folder / 'voxels.npz', cells=new_cells, colors=new_colors, size=size,
                            inferred=np.asarray(sorted(inferred_kept)).reshape(-1, 3), voxel_ids=voxel_ids)
        export(base, labels, folder, meta, new_mesh, coarse, size, len(new_cells), inferred_kept,
               added_labels=accepted_additions)
        print(mode, results[mode], flush=True)
    (output / 'report.json').write_text(json.dumps(
        dict(added=len(accepted_additions), blocked_structural_additions=int(addition_guard.sum()),
             removal_candidates=len(discard), foreground_candidates=len(marked),
             foreground_additional=len(np.setdiff1d(marked,discard)), stride=stride,
             added_by_instance={str(k):int(v) for k,v in zip(
                 *np.unique(list(accepted_additions.values()), return_counts=True))},
             results=results),
        indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'source', 'reader', 'manifest', 'baseline', 'labels', 'masks', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--stride', type=int, choices=(2,4), default=2)
    run(**vars(parser.parse_args()))
