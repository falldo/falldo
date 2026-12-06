"""Estimate a room footprint only when floor, ceiling and wall evidence agree."""

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class RoomEnvelope:
    targets: dict
    report: dict
    footprint: np.ndarray
    origin: np.ndarray
    floor: float
    ceiling: float


def infer_envelope(cells, planes, camera):
    """Build opposite wall profiles and require substantial horizontal coverage."""
    axes = [int(np.abs(normal).argmax()) for normal, _ in planes]
    horizontal = [center[1] for axis, (_, center) in zip(axes, planes) if axis == 1]
    if len(horizontal) < 2:
        return None
    floor, ceiling = min(horizontal), max(horizontal)
    height = ceiling - floor
    if height < 26 or not floor + .12 * height < camera[1] < ceiling - .12 * height:
        return None

    limits = {}
    sides = {}
    for axis in (0, 2):
        for sign in (-1, 1):
            candidates = [i for i, (_, center) in enumerate(planes)
                          if axes[i] == axis and sign * (center[axis] - camera[axis]) > 8]
            if not candidates:
                return None
            sides[axis, sign] = candidates
            outer = max(sign * planes[i][1][axis] for i in candidates)
            limits[axis, sign] = int(round(sign * outer))
    origin = np.array([limits[0, -1], limits[2, -1]])
    span = np.array([limits[0, 1], limits[2, 1]]) - origin
    if np.any(span < 32) or span.prod() > 1_000_000:
        return None

    def profile(axis, sign):
        lateral = 2 - axis
        start, end = limits[lateral, -1], limits[lateral, 1]
        rows = np.arange(start, end)
        ranking = np.full(len(rows), -1)
        level = np.full(len(rows), -np.inf)
        for index in sides[axis, sign]:
            normal, center = planes[index]
            within = (cells[:, 1] > floor + 2) & (cells[:, 1] < ceiling - 2)
            within &= np.abs((cells + .5 - center) @ normal) <= 1.5
            samples = np.unique(cells[within][:, [lateral, 1]], axis=0)
            samples = samples[(samples[:, 0] >= start) & (samples[:, 0] < end)]
            counts = np.bincount(samples[:, 0] - start, minlength=len(rows))
            supported = counts >= max(8, .13 * height)
            supported |= ndimage.binary_closing(supported, structure=np.ones(5, dtype=bool))
            use = supported & (sign * center[axis] > level)
            ranking[use] = index
            level[use] = sign * center[axis]
        observed = ranking >= 0
        if observed.mean() < .55:
            return None
        distance, nearest = ndimage.distance_transform_edt(~observed, return_indices=True)
        extend = ~observed & (distance <= max(4, .14 * len(rows)))
        ranking[extend] = ranking[nearest[0, extend]]
        level[extend] = level[nearest[0, extend]]
        level[ranking < 0] = np.inf
        return ranking, level

    profiles = {side: profile(*side) for side in sides}
    if any(value is None for value in profiles.values()):
        return None
    x, z = np.indices(tuple(span))
    px, pz = x + origin[0] + .5, z + origin[1] + .5
    inside = ((-px <= profiles[0, -1][1][z]) & (px <= profiles[0, 1][1][z])
              & (-pz <= profiles[2, -1][1][x]) & (pz <= profiles[2, 1][1][x]))
    inside &= ((profiles[0, -1][0][z] >= 0) & (profiles[0, 1][0][z] >= 0)
               & (profiles[2, -1][0][x] >= 0) & (profiles[2, 1][0][x] >= 0))
    labels, count = ndimage.label(inside)
    if not count:
        return None
    inside = labels == np.bincount(labels.ravel())[1:].argmax() + 1

    coverage = []
    for level in (floor, ceiling):
        near = np.abs(cells[:, 1] + .5 - level) <= 2.5
        uv = np.unique(cells[near][:, [0, 2]], axis=0) - origin
        uv = uv[((uv >= 0) & (uv < span)).all(axis=1)]
        coverage.append(float(inside[tuple(uv.T)].sum() / inside.sum()))
    if min(coverage) < .45 or inside.sum() < 900:
        return None

    targets = {}
    horizontal_uv = np.column_stack(np.where(inside)) + origin + .5
    for index, (normal, center) in enumerate(planes):
        axis = axes[index]
        if axis == 1:
            if center[1] not in (floor, ceiling):
                continue
            tangents = [0, 2]
            uv = horizontal_uv
        else:
            lateral = 2 - axis
            tangents = [lateral, 1]
            columns = [np.flatnonzero(profiles[axis, sign][0] == index) for sign in (-1, 1)]
            lateral_cells = np.concatenate(columns) + limits[lateral, -1] + .5
            if not len(lateral_cells):
                continue
            lateral_grid, vertical_grid = np.meshgrid(lateral_cells, np.arange(np.ceil(floor), np.ceil(ceiling)) + .5)
            uv = np.column_stack((lateral_grid.ravel(), vertical_grid.ravel()))
        projected = np.empty((len(uv), 3))
        projected[:, tangents] = uv
        projected[:, axis] = center[axis] - (uv - center[tangents]) @ normal[tangents] / normal[axis]
        targets[index] = projected
    report = {'floor_coverage': coverage[0], 'ceiling_coverage': coverage[1],
              'footprint_cells': int(inside.sum())}
    return RoomEnvelope(targets, report, inside, origin, floor, ceiling)


def preserve_openings(observed, domain):
    """Keep window-like and floor-reaching gaps with visible side supports."""
    missing = domain & ~observed
    core = ndimage.binary_opening(missing, structure=np.ones((3, 3), dtype=bool))
    labels, _ = ndimage.label(core)
    protected = np.zeros_like(observed)
    lateral, vertical = np.where(domain)
    if not len(lateral):
        return protected
    width, height = np.ptp(lateral) + 1, np.ptp(vertical) + 1
    floor = vertical.min()
    for index, (u, v) in enumerate(ndimage.find_objects(labels), 1):
        w, h = u.stop - u.start, v.stop - v.start
        if not (5 <= w <= .56 * width and 5 <= h <= .88 * height):
            continue
        fill = (labels[u, v] == index).mean()
        left = observed[max(0, u.start - 3):u.start, v]
        right = observed[u.stop:u.stop + 3, v]
        if not left.size or not right.size or min(left.mean(), right.mean()) < .20:
            continue
        door = v.start <= floor + 5 and h >= .35 * height and fill >= .55
        sill = observed[u, max(0, v.start - 3):v.start]
        lintel = observed[u, v.stop:v.stop + 3]
        window = (sill.size and lintel.size and min(sill.mean(), lintel.mean()) >= .25
                  and fill >= .72 and v.start > floor + 5 and v.stop < vertical.max() - 2)
        if door or window:
            region = labels == index
            protected |= ndimage.binary_dilation(region, iterations=2) & missing
    return protected
