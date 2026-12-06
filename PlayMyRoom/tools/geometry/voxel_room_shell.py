"""Build a face-connected room envelope on the same lattice as scene voxels."""

import numpy as np
from scipy.spatial import cKDTree

from tools.geometry.room_envelope import infer_envelope, preserve_openings


def complete_room_voxels(cells, colors, planes, rotation, origin, size, camera):
    candidates = [(np.asarray(p['normal']) @ rotation,
                   (np.asarray(p['center']) @ rotation - origin) / size)
                  for p in planes if p['deviation_after_deg'] <= 5.]
    envelope = infer_envelope(cells, candidates, camera) if camera is not None else None
    if envelope is None:
        empty = np.empty((0, 3), dtype=np.int64)
        reason = 'no capture viewpoint' if camera is None else 'insufficient room boundary evidence'
        return cells, colors, empty, {'applied': False, 'reason': reason}, (empty, empty)

    footprint = envelope.footprint
    padded = np.pad(footprint, 1)
    edges = {(0, -1): footprint & ~padded[:-2, 1:-1], (0, 1): footprint & ~padded[2:, 1:-1],
             (2, -1): footprint & ~padded[1:-1, :-2], (2, 1): footprint & ~padded[1:-1, 2:]}
    boundary = np.logical_or.reduce(list(edges.values()))
    xz = np.column_stack(np.where(footprint)) + envelope.origin
    edge_xz = np.column_stack(np.where(boundary)) + envelope.origin
    floor, ceiling = int(np.floor(envelope.floor)), int(np.floor(envelope.ceiling))
    y = np.arange(floor + 1, ceiling)

    def horizontal(level):
        return np.column_stack((xz[:, 0], np.full(len(xz), level), xz[:, 1]))

    wall = np.column_stack((np.repeat(edge_xz[:, 0], len(y)), np.tile(y, len(edge_xz)),
                            np.repeat(edge_xz[:, 1], len(y))))
    shell = np.concatenate((horizontal(floor), horizontal(ceiling), wall))
    owner = np.full(len(shell), -1, dtype=int)
    best = np.full(len(edge_xz), np.inf)
    for i, target in envelope.targets.items():
        normal, center = candidates[i]
        axis = int(np.abs(normal).argmax())
        if axis == 1:
            start = 0 if center[1] == envelope.floor else len(xz)
            owner[start:start + len(xz)] = i
            continue
        sign = 1 if center[axis] > camera[axis] else -1
        columns = edge_xz - envelope.origin
        lateral = 2 - axis
        rows = np.unique(np.floor(target[:, lateral]).astype(int))
        distance = np.abs(edge_xz[:, axis // 2] + .5 - center[axis])
        accepted = edges[axis, sign][tuple(columns.T)] & np.isin(edge_xz[:, lateral // 2], rows)
        accepted &= (distance <= 5.) & (distance < best)
        best[accepted] = distance[accepted]
        owner[2 * len(xz):].reshape(-1, len(y))[accepted] = i

    keep = np.ones(len(cells), dtype=bool)
    protected = np.zeros(len(shell), dtype=bool)
    observed = np.zeros(len(shell), dtype=bool)
    painted = np.zeros(len(shell), dtype=bool)
    shell_colors = np.zeros((len(shell), 3), dtype=float)
    centers = cells + .5
    for i in np.unique(owner[owner >= 0]):
        normal, center = candidates[i]
        axis = int(np.abs(normal).argmax())
        tangents = [0, 2] if axis == 1 else [2 - axis, 1]
        signed_distances = (centers - center) @ normal
        source = np.flatnonzero(np.abs(signed_distances) <= 1.5)
        patch = np.flatnonzero(owner == i)
        uv = shell[patch][:, tangents]
        lower = uv.min(axis=0) - 3
        shape = tuple((uv - lower).max(axis=0) + 4)
        keys = tuple((uv - lower).T)
        domain = np.zeros(shape, dtype=bool)
        domain[keys] = True

        evidence = cells[source][:, tangents] - lower
        inside = ((evidence >= 0) & (evidence < shape)).all(axis=1)
        evidence, source = evidence[inside], source[inside]
        if not len(evidence):
            continue
        hits = np.zeros(shape, dtype=int)
        np.add.at(hits, tuple(evidence.T), 1)
        openings = preserve_openings(hits > 0, domain) if axis != 1 else np.zeros(shape, dtype=bool)
        protected[patch] = openings[keys]
        observed[patch] = hits[keys] > 0

        paint = np.zeros((*shape, 3), dtype=float)
        np.add.at(paint, tuple(evidence.T), colors[source])
        known = np.column_stack(np.where(hits > 0))
        known_colors = paint[tuple(known.T)] / hits[tuple(known.T)][:, None]
        distance, index = cKDTree(known).query(uv - lower, k=min(6, len(known)))
        if distance.ndim == 1:
            distance, index = distance[:, None], index[:, None]
        weight = 1. / np.maximum(distance, .3) ** 2
        shell_colors[patch] = (known_colors[index] * weight[..., None]).sum(axis=1) / weight.sum(axis=1)[:, None]
        painted[patch] = True

        # Consolidate only nearby layers in replaced parts of the same plane.
        eligible = (domain & ~openings)[tuple(evidence.T)]
        keep[source[eligible]] = False

    active = ~protected
    unpainted = active & ~painted
    known = active & painted
    if unpainted.any() and known.any():
        _, nearest = cKDTree(shell[known]).query(shell[unpainted])
        shell_colors[unpainted] = shell_colors[known][nearest]
    occupied = set(map(tuple, shell[active]))
    keep &= np.fromiter((tuple(cell) not in occupied for cell in cells), dtype=bool, count=len(cells))
    below_ceiling = np.column_stack((edge_xz[:, 0], np.full(len(edge_xz), ceiling - 1), edge_xz[:, 1]))
    ceiling_gaps = sum(tuple(cell) not in occupied for cell in below_ceiling)
    inferred = shell[active & ~observed]
    report = {**envelope.report, 'applied': True, 'inferred_cells': len(inferred),
              'protected_opening_cells': int(protected.sum()), 'ceiling_wall_joins': len(edge_xz) - ceiling_gaps,
              'ceiling_wall_gaps': ceiling_gaps}
    return (np.concatenate((cells[keep], shell[active])),
            np.concatenate((colors[keep], shell_colors[active].clip(0., 1.))), inferred, report,
            (shell[active], shell[protected]))
