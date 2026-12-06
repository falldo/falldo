"""Bridge short breaks in observed voxel boards without filling their openings."""

import numpy as np


def bridge_panel_gaps(cells, colors, evidence, protected, widths=(1, 2)):
    source = cells[evidence]
    source_colors = colors[evidence]
    added = {}
    occupied = set(map(tuple, cells)) | set(map(tuple, protected))
    for normal in range(3):
        axes = [i for i in range(3) if i != normal]
        for level in np.unique(source[:, normal]):
            members = np.flatnonzero(source[:, normal] == level)
            if len(members) < 6:
                continue
            coords = source[members][:, axes]
            lower = coords.min(axis=0) - 2
            coords -= lower
            shape = tuple(coords.max(axis=0) + 3)
            raster = np.full(shape, -1, dtype=int)
            raster[tuple(coords.T)] = members
            for direction in range(2):
                rows = raster if direction == 0 else raster.T
                for width in widths:
                    start = rows[:-width - 1]
                    end = rows[width + 1:]
                    eligible = (start >= 0) & (end >= 0)
                    for delta in range(1, width + 1):
                        eligible &= rows[delta:delta + len(start)] < 0
                    # An adjacent row must support the continuation across the
                    # entire interruption. Two unrelated endpoints are not enough.
                    full = np.ones_like(eligible)
                    for delta in range(width + 2):
                        full &= rows[delta:delta + len(start)] >= 0
                    backed = np.zeros_like(full)
                    backed[:, :-1] |= full[:, 1:]
                    backed[:, 1:] |= full[:, :-1]
                    for u, v in zip(*np.where(eligible & backed)):
                        left, right = source_colors[[start[u, v], end[u, v]]]
                        if np.linalg.norm(left - right) > .16:
                            continue
                        continuations = rows[u:u + width + 2, max(0, v - 1):v + 2]
                        side_support = False
                        for strip in continuations.T:
                            if (strip >= 0).all() and np.max(np.linalg.norm(source_colors[strip] - (left + right) / 2, axis=1)) <= .22:
                                side_support = True
                        if not side_support:
                            continue
                        additions = []
                        for delta in range(1, width + 1):
                            position = np.empty(3, dtype=int)
                            position[normal] = level
                            uv = (u + delta, v) if direction == 0 else (v, u + delta)
                            position[axes] = np.asarray(uv) + lower
                            additions.append(tuple(position))
                        if any(cell in occupied for cell in additions):
                            continue
                        for delta, cell in enumerate(additions, 1):
                            fraction = delta / (width + 1)
                            added[cell] = left + fraction * (right - left)
    return np.asarray(list(added), dtype=np.int64).reshape(-1, 3), np.asarray(list(added.values())).reshape(-1, 3)
