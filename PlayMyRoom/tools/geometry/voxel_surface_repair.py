"""Make small, supported repairs inside an observed voxel surface."""

import numpy as np
from scipy import ndimage


def repair_surface(cells, colors, reference_layer, *, axis=1):
    """Bridge enclosed pinholes and cap shallow, detached bumps on a plane."""
    tangents = [i for i in range(3) if i != axis]
    projected = cells[:, tangents]
    lower = projected.min(axis=0)
    columns = projected - lower
    keys = tuple(columns.T)
    heights = cells[:, axis]
    shape = tuple(columns.max(axis=0) + 1)
    missing = heights.min() - 2
    top = np.full(shape, missing, dtype=np.int64)
    np.maximum.at(top, keys, heights)
    base = np.full(shape, -1, dtype=np.int64)
    on_plane = heights == reference_layer
    base[tuple(columns[on_plane].T)] = np.flatnonzero(on_plane)
    observed = base >= 0
    connected = ndimage.generate_binary_structure(2, 1)
    neighbors = np.ones((3, 3), dtype=bool)

    # Only enclosed, small holes with a consistent observed rim are inferred.
    holes = ndimage.binary_fill_holes(observed, structure=connected) & ~observed
    holes &= top <= reference_layer - 1
    hole_ids, _ = ndimage.label(holes, structure=neighbors)
    hole_sizes = np.bincount(hole_ids.ravel())
    filled_cells, filled_colors = [], []
    for label in np.flatnonzero((hole_sizes >= 1) & (hole_sizes <= 4)):
        if label == 0:
            continue
        hole = hole_ids == label
        rim = ndimage.binary_dilation(hole, structure=neighbors) & ~hole
        if not observed[rim].all() or np.any(top[rim] > reference_layer + 1):
            continue
        rim_colors = colors[base[rim]]
        color = np.median(rim_colors, axis=0)
        if np.max(np.linalg.norm(rim_colors - color, axis=1)) > .20:
            continue
        added = np.empty((hole_sizes[label], 3), dtype=np.int64)
        added[:, tangents] = np.column_stack(np.where(hole)) + lower
        added[:, axis] = reference_layer
        filled_cells.append(added)
        filled_colors.append(np.repeat(color[None], len(added), axis=0))

    # Label all raised regions before searching for bumps, so an object or a
    # cable connected to a taller surface cannot be mistaken for a small bump.
    raised_ids, _ = ndimage.label(top > reference_layer, structure=neighbors)
    sizes = np.bincount(raised_ids.ravel())
    keep = np.ones(len(cells), dtype=bool)
    cap = np.zeros(shape, dtype=np.int64)
    shallow = heights == reference_layer + 1
    cap[tuple(columns[shallow].T)] = np.flatnonzero(shallow)
    for label in np.flatnonzero((sizes >= 1) & (sizes <= 6)):
        if label == 0:
            continue
        bump = raised_ids == label
        if (bump[0].any() or bump[-1].any() or bump[:, 0].any() or bump[:, -1].any()
                or not observed[bump].all() or np.any(top[bump] != reference_layer + 1)):
            continue
        rim = ndimage.binary_dilation(bump, structure=neighbors) & ~bump
        if not np.all(top[rim] == reference_layer):
            continue
        color = np.median(colors[base[rim]], axis=0)
        surface_colors = np.concatenate((colors[base[rim]], colors[cap[bump]]))
        if np.max(np.linalg.norm(surface_colors - color, axis=1)) <= .20:
            keep[cap[bump]] = False

    report = {'filled_cells': sum(map(len, filled_cells)), 'trimmed_cells': int((~keep).sum())}
    if filled_cells:
        return (np.concatenate([cells[keep], *filled_cells]),
                np.concatenate([colors[keep], *filled_colors]), report)
    return cells[keep], colors[keep], report


def remove_isolated_samples(cells, colors, support_by_cell):
    """Remove weak cells with no touching neighbor in the original grid."""
    lookup = set(map(tuple, cells))
    offsets = np.column_stack(np.where(np.ones((3, 3, 3), dtype=bool))) - 1
    offsets = offsets[np.any(offsets != 0, axis=1)]
    keep = np.ones(len(cells), dtype=bool)
    for i, cell in enumerate(cells):
        if 0 < support_by_cell.get(tuple(cell), 0) <= 2:
            keep[i] = any(tuple(neighbor) in lookup for neighbor in cell + offsets)
    if not keep.any():
        return cells, colors, 0
    return cells[keep], colors[keep], int((~keep).sum())
