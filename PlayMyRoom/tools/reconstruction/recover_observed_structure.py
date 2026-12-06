"""Recover room-surface voxels supported by repeated calibrated depth."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage

from tools.experiments.compare_object_mesh import cast, ray_scene
from tools.reconstruction.rebuild_fine_room import export
from tools.reconstruction.reconstruct_room_surfaces import reconstruction_inputs
from tools.reconstruction.recover_room_structure import check_patch, remove_blocked_cells
from tools.objects.refine_registered_furniture import existing_room
from tools.objects.refine_voxel_objects import face_owners
from tools.geometry.room_envelope import infer_envelope
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def rays_for(view, selection):
    directions = view['directions'][selection]
    return np.column_stack((np.broadcast_to(view['eye'], directions.shape), directions))


def window_rays(view, masks):
    """Protect the interiors of window masks, including gaps between detected slats."""
    selected = np.zeros(view['depth'].shape, dtype=bool)
    path = masks / (view['key'] + '.npz')
    if not path.is_file():
        return selected
    with np.load(path) as data:
        windows = (data['categories'] == 'window') & (data['scores'] >= .20)
        if not windows.any():
            return selected
        window_masks = data['masks'][windows]
    u, v = view['uv']
    for window in window_masks:
        y, x = np.where(window)
        if len(x) >= 256:
            selected |= (u >= x.min()) & (u <= x.max()) & (v >= y.min()) & (v <= y.max())
    return selected


def planar_samples(view, planes, size, protected):
    """Select continuous depth neighborhoods on the selected room planes."""
    depth = view['depth']
    measured = (depth > .1) & ~protected
    points = view['eye'] + depth[:, :, None] * view['directions']
    selected = np.zeros_like(measured)
    for normal, level in planes:
        signed = points @ normal - level
        near_plane = measured & (abs(signed) <= 2.5 * size)
        # Thin edges, mixed foreground depth and isolated returns cannot vote.
        solid = ndimage.minimum_filter(near_plane, size=5, mode='constant')
        signed_span = ndimage.maximum_filter(signed, size=5) - ndimage.minimum_filter(signed, size=5)
        grazing = abs(view['directions'] @ normal) < .4
        selected |= solid & (signed_span <= 1.5 * size) & ~grazing
    return selected, points[selected]


def collect(views, planes, before, existing, size, masks):
    votes = {}
    for view in views:
        selected, points = planar_samples(view, planes, size, window_rays(view, masks))
        if not len(points):
            continue
        measured = view['depth'][selected]
        prior, _ = cast(before, rays_for(view, selected))
        missing = prior > measured + 1.35 * size
        cells, unique, inverse = np.unique(np.floor(points / size).astype(int), axis=0,
                                           return_index=True, return_inverse=True)
        misses = np.bincount(inverse, weights=missing, minlength=len(cells))
        rgb = view['rgb'][selected][unique].astype(float) / 255.
        for cell, color, miss in zip(map(tuple, cells), rgb, misses):
            if cell in existing:
                continue
            count, gaps, palette = votes.get(cell, (0, 0, np.zeros(3)))
            votes[cell] = count + 1, gaps + bool(miss), palette + color
    return {cell: palette / count for cell, (count, gaps, palette) in votes.items()
            if count >= 2 and gaps >= 1}


def reject_visible_windows(cells, colors, views, before, masks, size):
    """Find proposed faces that would change the first surface inside a detected window."""
    mesh = exposed_voxel_surface(cells, colors, np.zeros(3), size)
    owners, _ = face_owners(np.rint(np.asarray(mesh.vertices).reshape(-1, 4, 3) / size).astype(int))
    proposed = ray_scene(mesh)
    blocked = set()
    for view in views:
        protected = window_rays(view, masks)
        if not protected.any():
            continue
        rays = rays_for(view, protected)
        prior, _ = cast(before, rays)
        hit = proposed.cast_rays(o3d.core.Tensor(rays.astype('f4')), nthreads=4)
        earlier = hit['t_hit'].numpy() + .003 < prior
        blocked.update(map(tuple, owners[hit['primitive_ids'].numpy()[earlier] // 2]))
    return blocked


def retain_coherent_cells(candidates):
    offsets = np.indices((3, 3, 3)).reshape(3, -1).T - 1
    offsets = [tuple(offset) for offset in offsets if np.count_nonzero(offset)]
    return {key: color for key, color in candidates.items()
            if sum((key[0] + x, key[1] + y, key[2] + z) in candidates for x, y, z in offsets) >= 2}


def totals(records):
    return {key: sum(row[key] for row in records.values())
            for key in ('visible', 'gained', 'lost', 'early')}


def run(base, source, reader, manifest, baseline, labels, masks, output, *, surface='walls'):
    meta, training, held, _ = reconstruction_inputs(base, source, reader, manifest)
    coarse = meta['voxel_size_in_source_units']
    origin = np.asarray(meta['voxel_grid_origin'])
    basis = np.asarray(meta['voxel_grid_to_world_rotation'])
    camera = (np.asarray(meta['capture_view']['position']) - origin) @ basis / coarse
    planes = [(np.asarray(p['normal']) @ basis, (np.asarray(p['center']) - origin) @ basis / coarse)
              for p in meta['room_grid_planes']]
    _, _, _, previous = existing_room(base, meta)
    envelope = infer_envelope(np.array(sorted(previous)), planes, camera)
    if envelope is None:
        raise ValueError('Input needs an established room envelope')
    selected_planes = []
    for index in envelope.targets:
        normal, center = planes[index]
        horizontal = np.argmax(abs(normal)) == 1
        if (surface == 'walls' and not horizontal or
                surface == 'ceiling' and horizontal and np.isclose(center[1], envelope.ceiling)):
            selected_planes.append((normal, float(center @ normal) * coarse))
    with np.load(baseline / 'voxels.npz') as data:
        existing, colors, size, inferred = data['cells'], data['colors'], float(data['size']), data['inferred']
    before = ray_scene(exposed_voxel_surface(existing, colors, np.zeros(3), size))
    gathered = collect(training, selected_planes, before, set(map(tuple, existing)), size, masks)
    print('Repeated observed surface candidates', len(gathered), flush=True)
    output.mkdir(parents=True, exist_ok=False)
    report = dict(surface=surface, retained=len(existing), repeated_depth=len(gathered),
                  training=len(training), held=len(held))
    accepted = gathered
    if accepted:
        cells, paint = np.array(list(accepted)), np.array(list(accepted.values()))
        blocked = remove_blocked_cells(cells, paint, training, size, tolerance=1.35 * size)
        accepted = {cell: color for cell, color in accepted.items() if cell not in blocked}
        report['measured_free_space_rejected'] = len(blocked)
    if accepted:
        cells, paint = np.array(list(accepted)), np.array(list(accepted.values()))
        blocked = reject_visible_windows(cells, paint, training, before, masks, size)
        accepted = retain_coherent_cells({cell: color for cell, color in accepted.items() if cell not in blocked})
        report['window_rejected'] = len(blocked)
    report['added'] = len(accepted)
    if accepted:
        cells, paint = np.array(list(accepted)), np.array(list(accepted.values()))
        patch = ray_scene(exposed_voxel_surface(cells, paint, np.zeros(3), size))
        report['held_results'] = check_patch(before, patch, held, 1.35 * size)
        report['held_totals'] = totals(report['held_results'])
        print('Held results', report['held_totals'], flush=True)
        all_cells = np.concatenate((existing, cells))
        palette = np.concatenate((colors, paint))
        np.savez_compressed(output / 'voxels.npz', cells=all_cells, colors=palette, size=size, inferred=inferred)
        mesh = exposed_voxel_surface(all_cells, palette, np.zeros(3), size)
        export(base, labels, output, meta, mesh, coarse, size, len(all_cells), set(map(tuple, inferred)))
    (output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base', 'source', 'reader', 'manifest', 'baseline', 'labels', 'masks', 'output'):
        parser.add_argument(arg, type=Path)
    parser.add_argument('--surface', choices=('walls', 'ceiling'), default='walls')
    run(**vars(parser.parse_args()))
