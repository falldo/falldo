"""Build continuous room surfaces where observed planes support the layout."""

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from tools.geometry.room_envelope import infer_envelope, preserve_openings


def select_gaps(observed, role, occluders):
    """Select enclosed gaps without bridging broad wall openings."""
    closed = ndimage.binary_closing(observed, iterations=2) | observed
    labels, count = ndimage.label(closed)
    if not count:
        return np.zeros_like(observed), np.zeros_like(observed)
    component = labels == np.bincount(labels.ravel())[1:].argmax() + 1
    known = component & observed
    if known.sum() < 256 or known.sum() < .70 * component.sum():
        return np.zeros_like(observed), np.zeros_like(observed)
    enclosure = ndimage.binary_fill_holes(component)
    if role == 'wall':
        # Closing connects nearby observations for plane fitting, but its new
        # corner pixels must not be used to seal an originally open doorway.
        enclosure &= ndimage.binary_fill_holes(observed)
    gaps, _ = ndimage.label(enclosure & ~observed, structure=np.ones((3, 3)))
    accepted = np.zeros_like(observed)
    low_vertical = np.where(known)[1].min()
    for label, bounds in enumerate(ndimage.find_objects(gaps), 1):
        dims = np.array([region.stop - region.start for region in bounds])
        gap = gaps[bounds] == label
        area = gap.sum()
        if role == 'wall':
            small = area <= 144 and dims.max() <= 18
            # Larger omissions behind observed objects can support a wall
            # continuation. Preserve doorway-height and rectangular openings.
            supported = (dims.max() <= 32 and area <= 540
                         and bounds[1].start > low_vertical + 8
                         and area / dims.prod() < .85
                         and np.mean(occluders[bounds][gap]) >= .35)
            if not (small or supported):
                continue
        elif dims.max() > 36 or area > .07 * known.sum():
            continue
        accepted[bounds] |= gap
    return known, accepted


def structural_sheets(cells, colors, planes, rotation, origin, size, camera, *, enclose=False):
    """Return original voxels outside supported interiors and fitted surface tiles."""
    room_planes = [(np.asarray(p['normal']) @ rotation,
                    (np.asarray(p['center']) @ rotation - origin) / size)
                   for p in planes if p['deviation_after_deg'] <= 5.]
    heights = [c[1] for n, c in room_planes if np.abs(n).argmax() == 1]
    floor, ceiling = (min(heights), max(heights)) if heights else (0., 0.)
    keep = np.ones(len(cells), dtype=bool)
    centers = cells + .5
    sheets = []
    seen = []
    envelope = infer_envelope(cells, room_planes, camera) if enclose else None
    if enclose and envelope is None:
        return keep, sheets, {'applied': False, 'reason': 'insufficient room boundary evidence'}
    targets, layout_report = (envelope.targets, envelope.report) if envelope else ({}, {})
    for index, (normal, center) in enumerate(room_planes):
        axis = int(np.abs(normal).argmax())
        role = 'wall'
        if axis == 1:
            if not floor + 8 < camera[1] < ceiling - 8:
                continue
            if center[1] == floor:
                role = 'floor'
            elif center[1] == ceiling:
                role = 'ceiling'
            else:
                continue
        if any(a == axis and abs(level - center[axis]) < 5 for a, level in seen):
            continue
        if (camera - center) @ normal < 0:
            normal = -normal
        up = [0., 1., 0.] if role == 'wall' else [0., 0., 1.]
        tangent = np.cross(up, normal)
        tangent /= np.linalg.norm(tangent)
        basis = np.column_stack((tangent, np.cross(normal, tangent), normal))
        distances = (centers - center) @ normal
        evidence = np.flatnonzero(keep & (np.abs(distances) <= 1.5))
        if len(evidence) < 256:
            continue
        uv = np.floor((centers[evidence] - center) @ basis[:, :2]).astype(int)
        target = targets.get(index, np.empty((0, 3)))
        target_uv = np.floor((target - center) @ basis[:, :2]).astype(int)
        extent = np.concatenate((uv, target_uv))
        offset = extent.min(axis=0) - 3
        uv -= offset
        shape = tuple((extent - offset).max(axis=0) + 4)
        keys = tuple(uv.T)
        hits = np.zeros(shape, dtype=int)
        np.add.at(hits, keys, 1)
        occluders = np.zeros(shape, dtype=bool)
        between = (distances > 2.5) & (distances <= 16.)
        cover = np.floor((centers[between] - center) @ basis[:, :2]).astype(int) - offset
        cover = cover[((cover >= 0) & (cover < shape)).all(axis=1)]
        occluders[tuple(cover.T)] = True
        known, inferred = select_gaps(hits > 0, role, occluders)
        if not known.any():
            continue
        protected = np.zeros(shape, dtype=bool)
        if len(target_uv):
            domain = np.zeros(shape, dtype=bool)
            domain[tuple((target_uv - offset).T)] = True
            domain |= ndimage.binary_closing(domain)
            if role == 'wall':
                protected = preserve_openings(hits > 0, domain)
            inferred = (inferred | (domain & ~(hits > 0))) & ~protected

        interior = ndimage.binary_erosion(known | inferred, structure=np.ones((3, 3)))
        # Structural patches overlap the original observed rim by one cell, but
        # remove depth layers only in the continuous interior.
        tiled = (known & ndimage.binary_dilation(interior)) | inferred
        near = np.flatnonzero(keep & (np.abs(distances) <= 2.3))
        projected = np.floor((centers[near] - center) @ basis[:, :2]).astype(int) - offset
        in_bounds = ((projected >= 0) & (projected < shape)).all(axis=1)
        bounded = near[in_bounds]
        projected_keys = tuple(projected[in_bounds].T)
        furniture_edge = (distances[bounded] > 1.25) & occluders[projected_keys]
        keep[bounded[interior[projected_keys] & ~furniture_edge]] = False

        map_colors = np.zeros((*shape, 3), dtype=float)
        np.add.at(map_colors, keys, colors[evidence])
        map_colors /= np.maximum(hits, 1)[..., None]
        if inferred.any():
            source = np.column_stack(np.where(known))
            target = np.column_stack(np.where(inferred))
            distance, indices = cKDTree(source).query(target, k=8)
            weight = 1. / np.maximum(distance, .5) ** 2
            source_colors = map_colors[tuple(source.T)]
            map_colors[inferred] = (source_colors[indices] * weight[..., None]).sum(axis=1) / weight.sum(axis=1)[:, None]
        corners = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        tiles = np.column_stack((np.column_stack(np.where(tiled)) + offset, np.zeros(tiled.sum())))
        quads = (tiles[:, None, :] + corners) @ basis.T + center
        inferred_xyz = np.column_stack((np.column_stack(np.where(inferred)) + offset + .5,
                                       np.zeros(inferred.sum()))) @ basis.T + center
        report = {'role': role, 'observed_tiles': int((tiled & known).sum()),
                  'inferred_tiles': int(inferred.sum()), 'center': center.tolist(),
                  'normal': normal.tolist(), 'protected_opening_tiles': int(protected.sum())}
        sheets.append((quads, map_colors[tiled].clip(0., 1.), inferred_xyz, report))
        seen.append((axis, center[axis]))
    return keep, sheets, {**layout_report, 'applied': bool(envelope)}
