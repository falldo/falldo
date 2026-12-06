"""Regularize small defects along observed, straight support-surface rims."""

import numpy as np
from scipy import ndimage


def straight_rim(profile, present):
    """Choose a long observed run whose boundary agrees with one grid line."""
    best = None
    for line in np.unique(profile[present]):
        labels, count = ndimage.label(present & (np.abs(profile - line) <= 1))
        if not count:
            continue
        sizes = np.bincount(labels)[1:]
        # Require repeated direct observations along the proposed line.
        exact = np.bincount(labels, weights=present & (profile == line))[1:]
        scores = np.where((sizes >= 20) & (exact >= .4 * sizes), exact, 0)
        winner = scores.argmax()
        if scores[winner] and (best is None or scores[winner] > best[0]):
            run = np.flatnonzero(labels == winner + 1)
            best = (scores[winner], int(line), run[3:-3])
    return best


def regularize_rims(cells, colors, reference_layer):
    """Trim one-cell burrs and bridge small, observed rim recesses."""
    xz = cells[:, [0, 2]]
    origin = xz.min(axis=0)
    columns = xz - origin
    shape = tuple(columns.max(axis=0) + 1)
    layer = np.zeros(shape, dtype=bool)
    at_reference = cells[:, 1] == reference_layer
    layer[tuple(columns[at_reference].T)] = True
    labels, count = ndimage.label(layer, structure=np.ones((3, 3)))
    if not count:
        return cells, colors, []
    component = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    footprint = np.column_stack(np.where(component)) + origin
    occupied = {tuple(cell): index for index, cell in enumerate(cells)}
    top = {}
    for x, y, z in cells:
        top[x, z] = max(top.get((x, z), y), y)
    removed = set()
    added = {}
    reports = []

    for normal_axis, coordinates in enumerate((footprint[:, ::-1], footprint)):
        along, across = coordinates.T
        offset = int(along.min())
        for sign in (-1, 1):
            index = along - offset
            profile = np.full(index.max() + 1, np.iinfo(np.int32).min, dtype=np.int64)
            np.maximum.at(profile, index, sign * across)
            found = straight_rim(profile, profile != np.iinfo(np.int32).min)
            if found is None:
                continue
            _, line, rows = found
            rows = rows + offset
            trimmed_before, filled_before = len(removed), len(added)

            def cell(row, y, distance=0):
                normal = sign * (line + distance)
                return (normal, y, row) if normal_axis == 0 else (row, y, normal)

            def clear(key):
                return top.get((key[0], key[2]), reference_layer) <= reference_layer + 2

            # Apply only to the shallow slab around the observed reference face.
            for y in range(reference_layer - 2, reference_layer + 2):
                observed = np.array([cell(row, y) in occupied for row in rows])
                for offset_idx, row in enumerate(rows):
                    edge = cell(row, y)
                    inner = cell(row, y, -1)
                    bump = cell(row, y, 1)
                    if (inner not in occupied or cell(row, y, -2) not in occupied
                            or not clear(edge) or not clear(bump) or cell(row, y, 2) in occupied):
                        continue
                    if edge in occupied and bump in occupied:
                        removed.add(bump)
                    elif edge not in occupied and bump not in occupied:
                        start, end = max(0, offset_idx - 2), min(len(rows), offset_idx + 3)
                        if observed[start:offset_idx].any() and observed[offset_idx + 1:end].any():
                            added[edge] = colors[occupied[inner]]
            reports.append(dict(axis='xz'[normal_axis], direction=sign, line=line * sign,
                                rows=[int(rows[0]), int(rows[-1])],
                                removed=len(removed) - trimmed_before, added=len(added) - filled_before))

    if not removed and not added:
        return cells, colors, reports
    keep = np.ones(len(cells), dtype=bool)
    keep[[occupied[cell] for cell in removed]] = False
    if not added:
        return cells[keep], colors[keep], reports
    return (np.concatenate((cells[keep], list(added))),
            np.concatenate((colors[keep], list(added.values()))), reports)
