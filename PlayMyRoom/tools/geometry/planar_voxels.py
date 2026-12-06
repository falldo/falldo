"""Remove weak secondary layers from the interior of broad, grid-aligned surfaces."""

from itertools import product

import numpy as np
from scipy import ndimage


def planar_voxel_keep_mask(cells, support):
    """Keep boundaries and supported layers. Never create an occupied cell."""
    padding = 3
    shifted = cells - cells.min(axis=0) + padding
    shape = shifted.max(axis=0) + padding + 1
    keys = np.ravel_multi_index(shifted.T, shape)
    strides = (shape[1] * shape[2], shape[2], 1)
    order = np.argsort(keys)
    sorted_keys = keys[order]

    def support_at(query):
        indices = np.minimum(np.searchsorted(sorted_keys, query), len(keys) - 1)
        return np.where(sorted_keys[indices] == query, support[order[indices]], 0)

    protected = np.zeros(len(cells), dtype=bool)
    removable = np.zeros_like(protected)
    for axis, stride in enumerate(strides):
        u, v = (step for index, step in enumerate(strides) if index != axis)
        core = np.ones(len(cells), dtype=bool)
        core_neighbors = np.zeros(len(cells), dtype=np.int8)
        for i, j in product(range(-2, 3), repeat=2):
            if i == j == 0:
                continue
            observed = support_at(keys + i * u + j * v) > 0
            core_neighbors += observed
            if abs(i) <= 1 and abs(j) <= 1:
                core &= observed
        core &= core_neighbors >= 21
        protected |= core

        for direction in (-1, 1):
            reference_keys = keys - direction * stride
            references = np.minimum(np.searchsorted(sorted_keys, reference_keys), len(keys) - 1)
            reference_exists = sorted_keys[references] == reference_keys
            reference_index = order[references]
            weak = 3 * support <= support[reference_index]
            candidates = np.flatnonzero(reference_exists & core[reference_index] & weak)
            if not len(candidates):
                continue
            candidate_keys = keys[candidates]
            near = sum(
                support_at(candidate_keys + i * u + j * v) > 0
                for i, j in product((-1, 0, 1), repeat=2) if i or j
            )
            # Preserve thicker structures and connected secondary layers.
            alone = support_at(candidate_keys + direction * stride) == 0
            removable[candidates[(near <= 1) & alone]] = True

    return ~(removable & ~protected)


def supported_top_keep_mask(cells, support, colors):
    """Expose supported horizontal layers inside broad, observed surface patches."""
    # A column contains cells with the same horizontal position at different heights.
    columns = cells[:, [0, 2]] - cells[:, [0, 2]].min(axis=0)
    shape = tuple(columns.max(axis=0) + 1)
    layers = {}
    for height in np.unique(cells[:, 1]):
        indices = np.flatnonzero(cells[:, 1] == height)
        raster = np.full(shape, -1, dtype=np.int64)
        raster[tuple(columns[indices].T)] = indices
        layers[height] = raster

    empty = np.full(shape, -1, dtype=np.int64)
    top = np.full(shape, np.iinfo(np.int64).min, dtype=np.int64)
    np.maximum.at(top, tuple(columns.T), cells[:, 1])
    footprint = np.ones((3, 3), dtype=bool)
    keep = np.ones(len(cells), dtype=bool)
    for height, base in layers.items():
        above = [layers.get(height + step, empty) for step in (1, 2)]
        total_above = sum(np.where(layer >= 0, support[layer], 0) for layer in above)
        # Exclude columns near taller objects and prefer a supported base layer
        # over a second, less supported layer of the same surface.
        clear = ndimage.minimum_filter(top <= height + 2, footprint=footprint)
        observed = (base >= 0) & keep[base] & (support[base] >= 3)
        observed &= clear & (2 * support[base] >= 3 * total_above)
        labels, _ = ndimage.label(observed, structure=footprint)
        areas = np.bincount(labels.ravel())
        interior = ndimage.binary_erosion(observed & (areas[labels] >= 64), structure=footprint)
        for layer in above:
            candidates = interior & (layer >= 0)
            upper = layer[candidates]
            # A separate color surface can be a thin object on top of the plane.
            color_gap = np.linalg.norm(colors[upper] - colors[base[candidates]], axis=1)
            keep[upper[color_gap <= .14]] = False
    return keep


def regularize_dominant_top(cells, support, colors, *, connected_boundaries=False):
    """Align the exposed top of one supported plane while retaining its surroundings."""
    xz = cells[:, [0, 2]]
    start = xz.min(axis=0)
    columns = xz - start
    shape = tuple(columns.max(axis=0) + 1)
    keys = tuple(columns.T)
    height = cells[:, 1]
    top = np.full(shape, height.min() - 4, dtype=np.int64)
    np.maximum.at(top, keys, height)
    neighbors = np.ones((3, 3), dtype=bool)

    # Select the broadest exposed connected layer by area instead of fitting a
    # new plane to every flat object resting on it.
    peak_area = 0
    for level in np.unique(height):
        is_supported = (height == level) & (support >= 3)
        layer = np.zeros(shape, dtype=bool)
        layer[tuple(columns[is_supported].T)] = True
        layer &= top <= level + 3
        labels, count = ndimage.label(layer, structure=neighbors)
        if count:
            areas = np.bincount(labels.ravel())[1:]
            largest = int(areas.argmax())
            if areas[largest] > peak_area:
                ref = int(level)
                seeds = labels == largest + 1
                peak_area = int(areas[largest])
    if peak_area < 64:
        return cells, colors, {'columns_corrected': 0, 'reason': 'no broad exposed plane'}

    # Learn the local appearance from observed plane columns with a shallow top.
    # A thin object can sit close to the plane and still have a distinct color.
    top_cells = height == top[keys]
    visible_color = np.zeros((*shape, 3), dtype=float)
    visible_color[tuple(columns[top_cells].T)] = colors[top_cells]
    exemplars = seeds & (top <= ref + 1)
    weights = ndimage.gaussian_filter(exemplars.astype(float), 4.)
    weighted_color = ndimage.gaussian_filter(visible_color * exemplars[..., None], (4., 4., 0.))
    reference_color = weighted_color / np.maximum(weights[..., None], 1e-6)
    color_gap = np.linalg.norm(visible_color - reference_color, axis=-1)

    # Keep an observed-height footprint and leave room on both sides of a
    # boundary. No horizontal column is created, even inside the plane.
    nearby = ndimage.binary_dilation(seeds, structure=neighbors, iterations=3)
    observed = nearby & (weights >= .08) & (top >= ref - 1) & (top <= ref + 3)
    target = np.full(shape, ref)
    if connected_boundaries:
        # Use repeated color disagreement as evidence of a distinct region.
        # A single mismatched column should not cut a hole in an observed plane.
        contrast = observed & (color_gap > .20)
        labels, _ = ndimage.label(contrast, structure=neighbors)
        areas = np.bincount(labels.ravel())
        objects = contrast & (areas[labels] >= 9)
        objects |= top > ref + 3
        footprint = observed & ~ndimage.binary_dilation(objects, structure=neighbors)
        interior = ndimage.binary_erosion(footprint, structure=neighbors)
        # At the edge of a protected or unobserved region, reduce the height
        # displacement before reaching its untouched surface.
        safe_distance = ndimage.distance_transform_edt(footprint)
        blend = np.clip((safe_distance - 1.) / 2., 0., 1.)
        target[interior] = np.rint(top[interior] + blend[interior] * (ref - top[interior]))
    else:
        interior = ndimage.binary_erosion(observed & (color_gap <= .20), structure=neighbors)
    corrected = interior & (top != target)
    changed_count = int(corrected.sum())
    if not changed_count:
        return cells, colors, {'columns_corrected': 0, 'reason': 'no compatible interior columns'}

    selected_top = top_cells & corrected[keys]
    keep = ~corrected[keys] | (height < np.minimum(top[keys], target[keys]))
    new_tops = cells[selected_top].copy()
    new_tops[:, 1] = target[keys][selected_top]
    return (np.concatenate((cells[keep], new_tops)),
            np.concatenate((colors[keep], colors[selected_top])),
            {'columns_corrected': changed_count, 'reference_layer': ref, 'support_columns': peak_area})
