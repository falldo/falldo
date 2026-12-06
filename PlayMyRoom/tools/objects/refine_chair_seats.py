"""Recover a seat footprint from repeated part masks and calibrated depth samples."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree, Delaunay, QhullError

from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.objects.refine_registered_furniture import (check_held_views, existing_room, make_mesh,
                                         merge_with_room, register, repair_face_support)
from tools.objects.scan_furniture_voxels import associate, read_frames, samples, visibility


def interpolate_footprint(points):
    """Bridge bounded gaps between the observed edges of a horizontal part."""
    points = np.unique(points, axis=0)
    if len(points) < 12 or np.ptp(points, axis=0).min() < 5:
        return points
    try:
        triangles = Delaunay(points)
    except QhullError:
        return points
    vertices = points[triangles.simplices]
    edges = vertices - np.roll(vertices, 1, axis=1)
    limit = np.clip(.45 * np.ptp(points, axis=0).min(), 3., 7.)
    local = np.linalg.norm(edges, axis=-1).max(axis=1) <= limit
    lo, hi = points.min(axis=0), points.max(axis=0)
    locations = np.indices(tuple(hi-lo+1)).reshape(2,-1).T + lo
    simplex = triangles.find_simplex(locations)
    return np.unique(np.concatenate((points, locations[(simplex >= 0) & local[simplex]])), axis=0)


def seat_candidate(cells, chair_pts, occupied):
    near_chair, _ = cKDTree(chair_pts).query(cells)
    cells = cells[near_chair <= 2.]
    if len(cells) < 20:
        return np.empty((0, 3), int)
    start, stop = cells[:,1].min(), cells[:,1].max()
    if stop - start > 16:
        return np.empty((0, 3), int)
    # Use the widest depth-supported band, then preserve the variation in
    # shape across individual layers. A narrow profile cannot define a seat.
    y = max(range(start, stop+1), key=lambda level: int((abs(cells[:,1]-level) <= 1).sum()))
    band = cells[abs(cells[:,1]-y) <= 1]
    domain = np.unique(band[:, [0,2]], axis=0)
    if len(domain) < 30 or np.ptp(domain, axis=0).min() < 7:
        return np.empty((0, 3), int)
    width, length = np.ptp(domain, axis=0) + 1
    if width*length > 1200 or len(band) < .55*len(cells):
        return np.empty((0, 3), int)
    if sum(tuple(point) in occupied for point in band) < 4:
        return np.empty((0, 3), int)
    out = []
    for level in np.unique(band[:,1]):
        layer = band[band[:,1] == level][:,[0,2]]
        if len(layer) < 8:
            continue
        xz = interpolate_footprint(layer)
        out.append(np.column_stack((xz[:,0], np.full(len(xz),level), xz[:,1])))
    return np.concatenate(out) if out else np.empty((0, 3), int)


def geometry_seats(cells, occupied, labels, tracks, sampled, indices):
    horizontal_views = np.zeros(len(cells), int)
    for (_, _, masks, horizontal), frame_indices in zip(sampled, indices):
        chair_pixels = np.zeros(len(horizontal), dtype=bool)
        for category, _, mask in masks:
            if category == 'chair':
                chair_pixels |= mask
        horizontal_views[np.unique(frame_indices[horizontal & chair_pixels])] += 1
    for chair, track in enumerate(tracks):
        if track['category'] != 'chair':
            continue
        chair_cells = cells[labels == chair]
        flat = cells[(labels == chair) & (horizontal_views >= 2)]
        if len(flat) < 12:
            continue
        # A seat lies within the chair's vertical extent and must have a
        # substantial upward-facing footprint, not just a narrow armrest.
        low, high = np.percentile(chair_cells[:, 1], [5, 95])
        min_y = int(np.ceil(low + .20 * (high-low)))
        max_y = int(np.floor(high - .20 * (high-low)))
        bands = []
        for y in range(min_y, max_y+1):
            band = flat[abs(flat[:, 1]-y) <= 1]
            footprint = np.unique(band[:, [0, 2]], axis=0)
            if len(footprint) < 20 or np.ptp(footprint, axis=0).min() < 6:
                continue
            bands.append((len(footprint), y, band))
        if not bands:
            continue
        _, y, band = max(bands, key=lambda entry: entry[0])
        patch = seat_candidate(band, chair_cells, occupied)
        yield chair, y, band, patch


def recover_visible_chair(cells, labels, tracks, occupied, interior, center, to_source, frames, size):
    """Use a mask to identify the object and depth from other views to verify it."""
    for chair, track in enumerate(tracks):
        if track['category'] != 'chair':
            continue
        anchors = cells[labels == chair]
        if len(anchors) < 30:
            continue
        indices = track['support']
        consistent_label = (labels[indices] == -1) | (labels[indices] == chair)
        indices = indices[consistent_label & interior[indices]]
        candidates = cells[indices]
        distance, _ = cKDTree(anchors).query(candidates)
        # Constrain individual masks to the established region around the
        # tracked chair. Avoid fixing shadow, floor or adjacent desk edges.
        local = indices[distance <= 4.]
        missing = np.array([idx for idx in local if tuple(cells[idx]) not in occupied], int)
        empty, support = visibility(to_source(center(cells[missing])), frames, size)
        yield chair, len(candidates), len(local), missing[(empty == 0) & (support >= 2)]


def broad_patches(cells):
    """Group coherent 3D patches and exclude isolated cells and thin sticks."""
    if not len(cells):
        return
    coords = cells-cells.min(axis=0)
    grid = np.zeros(tuple(coords.max(axis=0)+1), bool)
    grid[tuple(coords.T)] = True
    components, count = ndimage.label(grid, structure=np.ones((3, 3, 3), bool))
    membership = components[tuple(coords.T)]
    for component in range(1, count+1):
        patch = cells[membership == component]
        if len(patch) < 6:
            continue
        extent = np.ptp(patch, axis=0)
        if min(extent[0], extent[2]) >= 3 and extent[1] <= .5*min(extent[0], extent[2])+1:
            yield patch


def run(base, source, masks, seat_masks, reader, output, *, geometry=False, depth_confirmed=False,
        manifest=None):
    meta = json.loads((base/'viewer.json').read_bytes())
    original, colors, neighbors, occupied = existing_room(base, meta)
    origin = np.asarray(meta['voxel_grid_origin'])
    basis = np.asarray(meta['voxel_grid_to_world_rotation'])
    size = meta['voxel_size_in_source_units']
    frames, shots = read_frames(source, reader, include_poses=True, manifest_path=manifest,
                                depth_stride=2 if geometry or depth_confirmed else 4)
    audit_ids = set(json.loads(manifest.read_bytes()).get('audit', [])) if manifest else set()
    fitting = [frame for frame in frames if not frame[-1]]
    held = [frame for frame in frames if frame[-1] and frame[0] not in audit_ids]
    audit = [frame for frame in frames if frame[-1] and frame[0] in audit_ids]
    if len(audit) != len(audit_ids):
        raise ValueError('Audit frames must be excluded from fitting')
    scale, rotation, shift, alignment = register(base, shots, size)

    def to_base(point):
        return scale * np.asarray(point) @ rotation.T + shift

    def to_source(point):
        return (np.asarray(point)-shift) @ rotation / scale

    def center(cells):
        return origin + ((np.asarray(cells)+.5)*size) @ basis.T

    world_up = basis[:, 1] @ rotation if geometry else None
    sampled = [samples(frame, masks, world_up=world_up) for frame in fitting]
    xyz = np.concatenate([to_base(sample[0]) for sample in sampled])
    cells, inverse, counts = np.unique(np.floor((xyz-origin) @ basis / size).astype(int), axis=0,
                                       return_inverse=True, return_counts=True)
    indices = np.split(inverse, np.cumsum([len(sample[0]) for sample in sampled])[:-1])
    labels, tracks = associate(indices, [sample[2] for sample in sampled], len(cells))
    parts, part_tracks = (None, []) if geometry or depth_confirmed else associate(
        indices, [samples(frame, seat_masks)[2] for frame in fitting], len(cells))
    rgb = np.concatenate([sample[1] for sample in sampled])
    palette = np.column_stack([np.bincount(inverse, channel) / counts for channel in rgb.T]) / 255.
    chairs = [i for i, track in enumerate(tracks) if track['category']=='chair' and (labels == i).sum() >= 30]
    proposals = {}
    reports = []
    for tag in range(len(part_tracks)):
        samples_idx = np.flatnonzero(parts == tag)
        if len(samples_idx) < 20 or not chairs:
            continue
        rank = sorted(((int((labels[samples_idx] == chair).sum()), chair) for chair in chairs), reverse=True)
        votes, chair = rank[0]
        if votes < max(12, .4*len(samples_idx)) or (len(rank) > 1 and votes < 2*rank[1][0]):
            continue
        patch = seat_candidate(cells[samples_idx], cells[labels == chair], occupied)
        missing = np.asarray([cell for cell in patch if tuple(cell) not in occupied], int).reshape(-1,3)
        report = dict(part=tag, chair=chair, part_voxels=len(samples_idx), overlap=votes,
                      patch=len(patch), missing=len(missing), center=center(cells[samples_idx]).mean(axis=0).tolist())
        reports.append(report)
        points = cells[samples_idx]
        if len(missing):
            _, index = cKDTree(points).query(missing)
            for cell, value in zip(missing, palette[samples_idx[index]]):
                proposals.setdefault(tuple(cell), {})[chair] = value
    if geometry:
        for chair, level, band, patch in geometry_seats(cells, occupied, labels, tracks, sampled, indices):
            missing = np.asarray([cell for cell in patch if tuple(cell) not in occupied], int).reshape(-1, 3)
            reports.append(dict(chair=chair, level=level, horizontal=len(band), patch=len(patch),
                                missing=len(missing), center=center(band).mean(axis=0).tolist()))
            nearest = np.flatnonzero(labels == chair)
            _, index = cKDTree(cells[nearest]).query(missing)
            for cell, value in zip(missing, palette[nearest[index]]):
                proposals.setdefault(tuple(cell), {})[chair] = value
    if depth_confirmed:
        interior = np.ones(len(cells), bool)
        cell_centers = center(cells)
        planes = meta['room_grid_planes']
        horizontal_planes = sorted(
            [plane for plane in planes if abs(np.asarray(plane['normal']) @ basis[:, 1]) > .9],
            key=lambda plane: np.asarray(plane['center']) @ basis[:, 1])
        walls = [plane for plane in planes if abs(np.asarray(plane['normal']) @ basis[:,1]) < .2]
        for plane in walls + horizontal_planes[:1] + horizontal_planes[-1:]:
            interior &= abs((cell_centers-np.asarray(plane['center'])) @ np.asarray(plane['normal'])) > 1.5*size
        for chair, mask_cells, nearby, missing in recover_visible_chair(
                cells, labels, tracks, occupied, interior, center, to_source, fitting, size/scale):
            reports.append(dict(chair=chair, eligible_mask_voxels=mask_cells, near_object=nearby,
                                missing=len(missing)))
            for cell, value in zip(cells[missing], palette[missing]):
                proposals.setdefault(tuple(cell), {})[chair] = value

    output.mkdir(parents=True, exist_ok=False)
    candidates = {p: next(iter(votes.items())) for p,votes in proposals.items() if len(votes) == 1}
    added = np.array(list(candidates), int).reshape(-1,3)
    before = make_mesh(original, colors)
    raw = len(added)
    if len(added):
        original_frame = to_source(center(added))
        empty, support = visibility(original_frame, fitting, 1.25*size/scale)
        added = added[(empty == 0) & (support >= 1)]
    for _ in range(2):
        if not len(added):
            break
        gains, blocks = repair_face_support(before, center(added), fitting, scale, rotation, shift, basis, size,
                                             edge_aware=geometry or depth_confirmed)
        added = added[(gains > 0) & (blocks == 0)]
    if depth_confirmed:
        retained = []
        for record in reports:
            chair_cells = np.array([cell for cell in added if candidates[tuple(cell)][0] == record['chair']],
                                   int).reshape(-1,3)
            record['observed_after_face_check'] = len(chair_cells)
            patches = []
            for patch in broad_patches(chair_cells):
                colors_patch = np.array([candidates[tuple(cell)][1] for cell in patch])
                revised, _ = merge_with_room(original, colors, neighbors, occupied, patch, colors_patch,
                                             origin, basis, size)
                held_score = check_held_views(before, revised, held, to_base, scale, size, center(patch))
                patches.append(dict(cells=len(patch), held=held_score))
                if held_score['improved'] > 0 and not (held_score['regressed'] or held_score['empty_conflicts']):
                    retained.extend(patch)
            record['patches'] = patches
        added = np.array(retained, int).reshape(-1, 3)
    method = 'depth_confirmed_masks' if depth_confirmed else 'horizontal_depth' if geometry else 'part_masks'
    result = dict(method=method,
                  alignment=alignment, tracks=reports, part_tracks=len(part_tracks), raw_candidates=raw,
                  added=len(added), original_cells_preserved=len(occupied))
    if len(added):
        patch_colors = np.array([candidates[tuple(cell)][1] for cell in added])
        after, buried = merge_with_room(original, colors, neighbors, occupied, added, patch_colors, origin, basis, size)
        result.update(scores=check_held_views(before, after, held, to_base, scale, size, center(added)), buried_faces=buried)
        if audit:
            result['fresh_views'] = [frame[0] for frame in audit]
            result['fresh_scores'] = check_held_views(before, after, audit, to_base, scale, size, center(added))
        for record in reports:
            trial = [cell for cell in added if candidates[tuple(cell)][0] == record['chair']]
            if len(trial):
                trial = np.asarray(trial)
                trial_colors = np.array([candidates[tuple(cell)][1] for cell in trial])
                object_after, _ = merge_with_room(original, colors, neighbors, occupied, trial, trial_colors,
                                                  origin, basis, size)
                record['accepted'] = len(trial)
                record['held'] = check_held_views(before, object_after, held, to_base, scale, size, center(trial))
                record['cells'] = trial.tolist()
        folder = output/'candidate'
        write_surface_assets(after, base, folder)
        meta.update(points=len(after.vertices), triangles=len(after.triangles), voxel_count=len(occupied)+len(added),
                    detail_repair_centers=center(added).tolist(), seat_repair=result,
                    surface_note='여러 시점에서 관측한 깊이와 의자 영역을 이용해 좌판 일부를 보정했습니다.')
        (folder/'viewer.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
    (output/'report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'source', 'masks', 'seat_masks', 'reader', 'output'):
        parser.add_argument(name, type=Path)
    method = parser.add_mutually_exclusive_group()
    method.add_argument('--geometry', action='store_true', help='Locate seat candidates from upward-facing depth.')
    method.add_argument('--depth-confirmed', action='store_true', help='Recover chair samples when a second mask is missing.')
    parser.add_argument('--manifest', type=Path, help='Use an alternate frame selection with optional audit views')
    args = parser.parse_args()
    run(args.base, args.source, args.masks, args.seat_masks, args.reader, args.output,
        geometry=args.geometry, depth_confirmed=args.depth_confirmed, manifest=args.manifest)
