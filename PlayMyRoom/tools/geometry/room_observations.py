"""Stabilize a measured floor in a gravity-aligned scan."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from tools.experiments.compare_object_mesh import cast, ray_scene


def find_floor(views, size):
    samples = []
    below = min(view['eye'][1] for view in views) - .25
    for view in views:
        depth = view['depth']
        xyz = view['eye'] + view['directions'] * depth[..., None]
        normals = np.cross(xyz[1:-1, 2:] - xyz[1:-1, :-2], xyz[2:, 1:-1] - xyz[:-2, 1:-1])
        horizontal = abs(normals[..., 1]) > .94 * np.linalg.norm(normals, axis=-1)
        valid = (depth[1:-1, 1:-1] > 0) & (depth[1:-1, 2:] > 0) & (depth[1:-1, :-2] > 0)
        valid &= (depth[2:, 1:-1] > 0) & (depth[:-2, 1:-1] > 0)
        points = xyz[1:-1, 1:-1]
        samples.append(points[horizontal & valid & (points[..., 1] < below)])
    points = np.concatenate(samples)
    if not len(points):
        return None
    band = 2 * size
    levels, counts = np.unique(np.floor(points[:, 1] / band).astype(int), return_counts=True)
    peak = (levels[np.argmax(counts)] + .5) * band
    bins = []
    for view, points in zip(views, samples):
        inliers = points[abs(points[:, 1] - peak) <= band]
        if len(inliers) >= 25:
            camera_region = np.floor(view['eye'] / .10).astype(int)
            patch = np.unique(np.floor(inliers[:, [0, 2]] / band).astype(int), axis=0)
            bins.append(np.column_stack((patch, np.broadcast_to(camera_region, (len(patch), 3)))))
    if not bins:
        return None
    patches, support = np.unique(np.unique(np.concatenate(bins), axis=0)[:, :2], axis=0, return_counts=True)
    patches = patches[support >= 2]
    if len(patches) * band**2 < .3:
        return None
    points = np.concatenate(samples)
    height = float(np.median(points[abs(points[:, 1] - peak) <= band, 1]))
    return height, patches


def flatten_floor(cells, colors, size, floor):
    """Level the measured floor footprint and retain columns at furniture contacts."""
    height, measured = floor
    floor_top = round(height / size)
    xy = cells[:, [0, 2]]
    low = np.minimum(xy.min(axis=0), 2 * measured.min(axis=0))
    high = np.maximum(xy.max(axis=0), 2 * measured.max(axis=0) + 1)
    footprint = np.zeros(high - low + 1, dtype=bool)
    fine = (2 * measured[:, None, :] + np.array([[0, 0], [1, 0], [0, 1], [1, 1]])).reshape(-1, 2)
    footprint[tuple((fine - low).T)] = True
    indexes = tuple((xy - low).T)
    y = cells[:, 1]
    furniture = np.zeros_like(footprint)
    above = (y >= floor_top + 2) & (y <= floor_top + 7)
    furniture[tuple((xy[above] - low).T)] = True
    furniture = ndimage.binary_dilation(furniture, iterations=1)
    move = footprint[indexes] & ~furniture[indexes] & (y >= floor_top - 3) & (y <= floor_top + 1)
    if not move.any():
        return cells, colors, 0
    projected = cells[move].copy()
    projected[:, 1] = floor_top - 1
    distance = abs(y[move] - projected[:, 1])
    ordered = np.argsort(distance, kind='stable')
    leveled, first = np.unique(projected[ordered], axis=0, return_index=True)
    palette = colors[move][ordered[first]]
    original_in_plane = distance == 0
    changed = len(projected) - len(leveled) + int((~original_in_plane[ordered[first]]).sum())
    present = np.zeros_like(footprint)
    present[tuple((leveled[:, [0, 2]] - low).T)] = True
    # Preserve the previously occupied connections at the edge of the leveled patch.
    unedited_edge = np.zeros_like(footprint)
    unedited = ~move & (y >= floor_top - 4) & (y <= floor_top + 2)
    unedited_edge[tuple((xy[unedited] - low).T)] = True
    seam = ndimage.binary_dilation(unedited_edge)[indexes] & move & (y != floor_top - 1)
    seam_cells = []
    seam_colors = []
    for layer in range(floor_top - 3, floor_top + 2):
        if layer == floor_top - 1:
            continue
        edges = seam & ((y <= layer) if layer < floor_top - 1 else (y >= layer))
        positions = cells[edges].copy()
        positions[:, 1] = layer
        positions, first = np.unique(positions, axis=0, return_index=True)
        seam_cells.append(positions)
        seam_colors.append(colors[edges][first])
    floor_void = (footprint & ~furniture & ~present
                  & ndimage.binary_fill_holes(present, structure=ndimage.generate_binary_structure(2, 1)))
    partial = np.argwhere(floor_void) + low
    if len(partial):
        gap, nearest = cKDTree(leveled[:, [0, 2]]).query(partial, distance_upper_bound=2.1)
        confirmed = np.isfinite(gap)
        x, z = partial[confirmed].T
        leveled = np.vstack((leveled, np.column_stack((x, np.full(len(x), floor_top - 1), z))))
        palette = np.vstack((palette, palette[nearest[confirmed]]))
        changed += len(x)
    return np.vstack((cells[~move], leveled, *seam_cells)), np.vstack((colors[~move], palette, *seam_colors)), changed


def stabilize_room(cells, colors, size, views):
    floor = find_floor(views, size)
    if floor is None:
        return cells, colors, dict(floor_height=None, floor_adjusted=0)
    cells, colors, adjusted = flatten_floor(cells, colors, size, floor)
    return cells, colors, dict(floor_height=floor[0], floor_adjusted=adjusted)


def audit_floor(before, after, views, height, size):
    scenes = [ray_scene(mesh) for mesh in (before, after)]
    errors = [[], []]
    missing = [0, 0]
    samples = 0
    for view in views:
        depths = view['depth']
        vertical = view['directions'][..., 1]
        y = view['eye'][1] + vertical * depths
        check = view['raw'] & (vertical < -.30) & (abs(y - height) <= 2.1 * size)
        directions = view['directions'][check]
        if not len(directions):
            continue
        samples += len(directions)
        rays = np.column_stack((np.broadcast_to(view['eye'], directions.shape), directions))
        for scene, misses, distances in zip(scenes, range(2), errors):
            depth, _ = cast(scene, rays)
            hit = np.isfinite(depth)
            missing[misses] += int((~hit).sum())
            distances.extend(abs((depth[hit] - depths[check][hit]) * directions[hit, 1]))
    p90 = [float(np.quantile(sample, .9)) if sample else None for sample in errors]
    passed = samples >= 100 and missing[1] <= missing[0] and None not in p90 and p90[1] < p90[0]
    return dict(samples=samples, missing=missing, p90_m=p90, passed=passed)
