"""Consolidate supported wall layers and infer bounded gaps inside a wall."""

import numpy as np
from scipy import ndimage


def complete_wall(cells, colors, normal, center):
    axis = int(np.abs(normal).argmax())
    tangents = [i for i in range(3) if i != axis]
    distance = (cells + .5 - center) @ normal
    near = np.flatnonzero(np.abs(distance) <= 1.6)
    if len(near) < 256:
        return cells, colors, np.empty((0, 3), dtype=int), 0, 0

    uv = cells[near][:, tangents]
    lower = uv.min(axis=0)
    uv -= lower
    shape = tuple(uv.max(axis=0) + 1)
    keys = tuple(uv.T)
    hits = np.zeros(shape, dtype=np.int64)
    np.add.at(hits, keys, 1)
    labels, count = ndimage.label(hits > 0)
    areas = np.bincount(labels.ravel())[1:]
    if not count or areas.max() < 256:
        return cells, colors, np.empty((0, 3), dtype=int), 0, 0
    wall = labels == areas.argmax() + 1
    around = np.ones((3, 3), dtype=bool)
    wall_colors = np.zeros((*shape, 3), dtype=float)
    np.add.at(wall_colors, keys, colors[near])
    wall_colors /= np.maximum(hits, 1)[..., None]

    # Keep objects or extra layers several cells in front of/behind the fit.
    far = np.flatnonzero((np.abs(distance) > 1.6) & (np.abs(distance) <= 4.))
    far_uv = cells[far][:, tangents] - lower
    far_uv = far_uv[((far_uv >= 0) & (far_uv < shape)).all(axis=1)]
    conflicting = np.zeros(shape, dtype=bool)
    conflicting[tuple(far_uv.T)] = True
    interior = ndimage.binary_erosion(wall, structure=around) & ~conflicting

    grid = np.moveaxis(np.indices(shape), 0, -1) + lower + .5
    level = np.floor(center[axis] - (grid - center[tangents]) @ normal[tangents] / normal[axis]).astype(int)
    off_plane = np.zeros(shape, dtype=bool)
    np.logical_or.at(off_plane, keys, cells[near, axis] != level[keys])
    correct = interior & ((hits > 1) | off_plane)
    keep = np.ones(len(cells), dtype=bool)
    keep[near[correct[keys]]] = False

    # A gap is eligible only if it is enclosed by the same wall patch. Limit
    # both its width and height and keep edges with contradictory observations.
    holes = ndimage.binary_fill_holes(wall) & ~(hits > 0)
    hole_ids, _ = ndimage.label(holes, structure=around)
    filled = np.zeros(shape, dtype=bool)
    wall_span = np.ptp(np.column_stack(np.where(wall)), axis=0) + 1
    span_limit = np.minimum(18, np.maximum(4, (wall_span * .22).astype(int)))
    for i, box in enumerate(ndimage.find_objects(hole_ids), start=1):
        if any(bounds.stop - bounds.start > limit for bounds, limit in zip(box, span_limit)):
            continue
        hole = hole_ids == i
        if hole.sum() > 144 or conflicting[hole].any():
            continue
        rim = ndimage.binary_dilation(hole, structure=around) & ~hole
        if not wall[rim].all():
            continue
        rim_colors = wall_colors[rim]
        consistency = np.linalg.norm(rim_colors - np.median(rim_colors, axis=0), axis=1)
        if np.percentile(consistency, 90) <= .22:
            filled |= hole

    def cells_at(mask):
        result = np.empty((int(mask.sum()), 3), dtype=np.int64)
        result[:, tangents] = np.column_stack(np.where(mask)) + lower
        result[:, axis] = level[mask]
        return result

    inferred = cells_at(filled)
    replacement = cells_at(correct)
    source = ndimage.distance_transform_edt(~wall, return_distances=False, return_indices=True)
    inferred_colors = wall_colors[tuple(source[:, filled])]
    return (np.concatenate((cells[keep], replacement, inferred)),
            np.concatenate((colors[keep], wall_colors[correct], inferred_colors)),
            inferred, len(replacement), int(wall.sum()))


def regularize_room_walls(cells, colors, planes, rotation, origin, size):
    reports, inferred_colors = [], {}
    accepted = []
    for plane in planes:
        normal = np.asarray(plane['normal']) @ rotation
        axis = int(np.abs(normal).argmax())
        if axis == 1 or plane['deviation_after_deg'] > 4.5:
            continue
        center = (np.asarray(plane['center']) @ rotation - origin) / size
        if any(prior_axis == axis and abs(prior_center - center[axis]) < 5 for prior_axis, prior_center in accepted):
            continue
        cells, colors, inferred, stabilized, observed = complete_wall(cells, colors, normal, center)
        if not observed:
            continue
        accepted.append((axis, center[axis]))
        if len(inferred):
            # Keep inferred cells out of the evidence for subsequent walls.
            inferred_colors.update(zip(map(tuple, inferred), colors[-len(inferred):]))
            cells, colors = cells[:-len(inferred)], colors[:-len(inferred)]
        reports.append({'axis': 'xyz'[axis], 'center': center.tolist(), 'normal': normal.tolist(),
                        'observed_columns': observed, 'stabilized_columns': stabilized,
                        'inferred_columns': len(inferred)})
    occupied = set(map(tuple, cells))
    inferred = np.array([cell for cell in inferred_colors if cell not in occupied], dtype=np.int64).reshape(-1, 3)
    if len(inferred):
        colors = np.concatenate((colors, [inferred_colors[tuple(cell)] for cell in inferred]))
        cells = np.concatenate((cells, inferred))
    return cells, colors, reports, inferred


def fill_remaining_wall_holes(cells, source, source_colors, planes, rotation, origin, size, protected):
    """Fill enclosed observed wall pinholes when the room shell left a gap."""
    occupied = set(map(tuple, cells))
    guarded = set(map(tuple, protected))
    additions = {}
    for plane in planes:
        normal = np.asarray(plane['normal']) @ rotation
        axis = int(np.abs(normal).argmax())
        if axis == 1 or plane['deviation_after_deg'] > 4.5:
            continue
        center = (np.asarray(plane['center']) @ rotation - origin) / size
        _, palette, inferred, _, _ = complete_wall(source, source_colors, normal, center)
        if not len(inferred):
            continue
        offsets = np.arange(-4, 5)[:, None] * np.eye(3, dtype=int)[axis]
        for cell, color in zip(inferred, palette[-len(inferred):]):
            neighbors = map(tuple, cell + offsets)
            if not any(key in occupied or key in guarded for key in neighbors):
                additions[tuple(cell)] = color
    return (np.asarray(list(additions), dtype=int).reshape(-1, 3),
            np.asarray(list(additions.values())).reshape(-1, 3))
