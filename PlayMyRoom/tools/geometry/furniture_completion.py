"""Local shape completion from labelled, geometrically supported voxel samples."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree


def propagate_labels(cells, colors, labels, eligible):
    """Recover a missed mask boundary when nearby observed labels agree."""
    seeds = np.flatnonzero(labels >= 0)
    unknown = np.flatnonzero((labels < 0) & eligible)
    result = labels.copy()
    if not len(seeds) or not len(unknown):
        return result
    distance, neighbors = cKDTree(cells[seeds]).query(cells[unknown], k=min(12, len(seeds)))
    neighbors = seeds[np.reshape(neighbors, (len(unknown), -1))]
    distance = np.reshape(distance, (len(unknown), -1))
    comparable = (distance <= np.sqrt(3)) & (np.linalg.norm(colors[neighbors] - colors[unknown, None], axis=2) <= .24)
    for index, row, matching in zip(unknown, neighbors, comparable):
        votes = labels[row[matching]]
        if len(votes) >= 2 and np.all(votes == votes[0]):
            result[index] = votes[0]
    return result


def attached_observations(cells, measured, room, floor):
    lower = cells.min(axis=0) - 1
    relative = cells - lower
    shape = tuple(relative.max(axis=0) + 2)
    raster = np.zeros(shape, bool)
    raster[tuple(relative[measured].T)] = True
    neighbors = np.ones((3, 3, 3), dtype=bool)
    labels, _ = ndimage.label(raster, structure=neighbors)
    touches = np.zeros(shape, bool)
    for index in np.flatnonzero(measured):
        x, y, z = cells[index]
        touches[tuple(relative[index])] = any(
            (x+dx, y+dy, z+dz) in room
            for dx,dy,dz in ((0,0,1),(0,0,-1),(1,0,0),(-1,0,0),(0,1,0),(0,-1,0))
            if y+dy > floor
        )
    supported = np.bincount(labels[touches], minlength=labels.max() + 1) >= 2
    supported[0] = False
    return supported[labels[tuple(relative.T)]]


def bounded_shape_completion(support, existing, floor):
    """Propose short continuations from a track's own measured geometry."""
    parts = set(map(tuple, support))
    predicted = set()
    # A thin upright can drift laterally in voxel coordinates. Follow its local
    # axis only when an upper piece of the same object confirms the connection.
    for x, y, z in parts:
        if y <= floor + 2 or (x,y+1,z) in existing:
            continue
        local = np.array([p for dx in (-1,0,1) for dy in (-3,-2,-1,0) for dz in (-1,0,1)
                          if (p := (x+dx,y+dy,z+dz)) in parts])
        if len(local) < 3 or np.ptp(local[:,1]) < 2 or len(local) > 16:
            continue
        vertical = local[:,1] - local[:,1].mean()
        slope = (vertical @ (local[:,[0,2]]-local[:,[0,2]].mean(axis=0))) / (vertical @ vertical)
        if np.linalg.norm(slope) > .55:
            continue
        run = []
        for step in range(1, 5):
            xx, zz = (np.array([x,z]) + slope*step).round().astype(int)
            cell = (xx,y+step,zz)
            if cell in existing:
                confirms = sum((xx+dx,y+step,zz+dz) in parts
                               for dx in (-1,0,1) for dz in (-1,0,1))
                if confirms >= 2:
                    predicted.update(run)
                break
            run.append(cell)

    # Interpolate short, mutually bounded holes in broad horizontal slices.
    low = support.min(axis=0) - 2
    coordinates = support - low
    dimensions = tuple(coordinates.max(axis=0) + 3)
    raster = np.zeros(dimensions, bool)
    raster[tuple(coordinates.T)] = True
    for y in np.unique(coordinates[:, 1]):
        plane = raster[:,y,:]
        if plane.sum() < 12:
            continue
        across = ndimage.binary_closing(plane, structure=np.ones((5,1),bool))
        along = ndimage.binary_closing(plane, structure=np.ones((1,5),bool))
        rows, columns = np.where(across & along & ~plane)
        predicted.update(tuple(cell + low) for cell in np.column_stack((rows, np.full(len(rows), y), columns)))
    return predicted - existing


def supported_vertical_chains(measured, anchors, room, floor):
    """Propose supported centerlines between stable, partly occluded endpoints."""
    columns = {}
    for x, y, z in measured:
        columns.setdefault((x, z), []).append(y)
    chains = set()
    for (x, z), ys in columns.items():
        for y in ys:
            if y <= floor + 2 or (x, y-1, z) not in room:
                continue
            if not all((x, y-dy, z) in room for dy in (1, 2, 3)):
                continue
            lower = [(x+dx, y-dy, z+dz) for dy in (1, 2, 3) for dx in (-1, 0, 1) for dz in (-1, 0, 1)]
            if not any(point in anchors for point in lower) or sum(point in room for point in lower) > 14:
                continue
            for end in range(y+1, y+9):
                if (x, end, z) not in room:
                    continue
                upper = [(x+dx, end+dy, z+dz) for dx in (-1,0,1) for dz in (-1,0,1) for dy in (0,1,2)]
                if not any(point in anchors for point in upper):
                    break
                chain = tuple((x, k, z) for k in range(y, end))
                support = sum(point in measured for point in chain)
                if support >= 2 and len(chain)-support <= 3:
                    chains.add(chain)
                break
    return sorted(chains)


def supported_chain_caps(column, measured, anchors, room):
    """Extend an already observed upright through a short occlusion to its upper part."""
    x, z = column
    known = measured | anchors
    ends = sorted(y for u, y, v in known if (u,v) == column and (x,y+1,z) not in room)
    caps = []
    for y in ends:
        lower = [(x,k,z) for k in range(y-4,y+1)]
        if not all(key in room for key in lower) or sum(key in known for key in lower) < 4:
            continue
        for end in range(y+2,y+5):
            if (x,end,z) not in room:
                continue
            top = [(x+dx,end+dy,z+dz) for dx in (-1,0,1) for dz in (-1,0,1) for dy in (0,1,2)]
            if sum(key in anchors for key in top) >= 2:
                caps.append(tuple((x,k,z) for k in range(y+1,end)))
            break
    return caps


def supported_floor_contacts(measured, room, floor):
    """Recover observed contacts between an existing foot and the floor."""
    return {(x,y,z) for x,y,z in measured if y == floor+1
            and (x,floor,z) in room and (x,floor+2,z) in room}
