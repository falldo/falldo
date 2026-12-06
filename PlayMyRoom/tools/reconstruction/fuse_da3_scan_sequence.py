"""Reconcile overlapping DA3 windows and reconstruct all RGB frames of one scan."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from tools.experiments.compare_room_depth_sources import on_capture_rays
from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.reconstruction.reconstruct_room_surfaces import evaluate_room, fuse_room, voxelize_surface
from tools.reconstruction.run_live_room_reconstruction import camera_metadata, receive, transform
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def reconcile(windows, data):
    """Estimate relative metric scales from the same image seen in two batches."""
    equations = []
    targets = []
    overlaps = []
    for i, (left, right) in enumerate(zip(windows, windows[1:])):
        interval = slice(right[0] - left[0], left[1] - left[0])
        count = left[1] - right[0]
        if count < 1 or not np.allclose(data[i]['intrinsics'][interval], data[i + 1]['intrinsics'][:count], atol=.01):
            raise ValueError('Consecutive windows must retain identical rays for their shared images')
        a = data[i]['depth'][interval]
        b = data[i + 1]['depth'][:count]
        confidence = np.minimum(data[i]['confidence'][interval], data[i + 1]['confidence'][:count])
        valid = (a > .25) & (b > .25) & (a < 6.) & (b < 6.) & np.isfinite(confidence)
        if not valid.any():
            overlaps.append(dict(windows=[i, i + 1], shared_frames=count, paired_pixels=0))
            continue
        valid &= confidence >= np.median(confidence[valid])
        mismatch = np.log(a[valid] / b[valid])
        shift = float(np.median(mismatch))
        residual = float(np.quantile(abs(mismatch - shift), .90))
        # Each window is also aligned to measured camera translations by DA3.
        # Weak overlap can adjust their relative scales without driving the whole room.
        weight = 1 / (1 + 10 * residual)
        row = np.zeros(len(windows))
        row[[i, i + 1]] = [-weight, weight]
        equations.append(row)
        targets.append(weight * shift)
        overlaps.append(dict(windows=[i, i + 1], shared_frames=count, paired_pixels=int(valid.sum()),
                             relative_log_scale=shift, p90_log_disagreement=residual))
    prior = np.eye(len(windows)) * .25
    matrix = np.vstack((prior, equations)) if equations else prior
    logs, *_ = np.linalg.lstsq(matrix, np.r_[np.zeros(len(windows)), targets], rcond=None)
    for pair in overlaps:
        if pair['paired_pixels']:
            a, b = pair['windows']
            pair['remaining_log_scale_difference'] = float(pair['relative_log_scale'] + logs[a] - logs[b])
    return np.exp(logs), overlaps


def prediction_views(scan, inference, frames, total, *, check_edges=True):
    manifest = json.loads((inference/'input.json').read_bytes())
    if manifest['session'] != scan.name:
        raise ValueError('DA3 window data belong to a different scan')
    sequence = [int(frame.key.rsplit('_', 1)[1]) for frame in frames]
    if total != len(frames) or sequence != [frame['sequence'] for frame in manifest['frames']]:
        raise ValueError('Every captured frame must be present in DA3 inference and the fusion adapter')
    for packet, record in zip(sorted(scan.glob('*.rsc'), key=lambda p: int(p.stem)), manifest['frames']):
        if hashlib.sha256(packet.read_bytes()).hexdigest() != record['sha256']:
            raise ValueError(f'DA3 cache does not match capture {packet.name}')
    windows = manifest['windows']
    predictions = []
    for i, (start, stop) in enumerate(windows):
        with np.load(inference/f'window-{i:03d}.npz') as batch:
            if len(batch['depth']) != stop - start:
                raise ValueError(f'Wrong number of predictions in window {i + 1}')
            predictions.append({name: batch[name] for name in ('depth', 'confidence', 'intrinsics')})
    scales, overlaps = reconcile(windows, predictions)
    assigned = {}
    for i, (start, stop) in enumerate(windows):
        for index in range(start, stop):
            context = min(index - start, stop - index - 1)
            if index not in assigned or assigned[index][0] < context:
                assigned[index] = context, i, index - start
    if set(assigned) != set(range(total)):
        raise ValueError('There are uncovered frames in the DA3 windows')

    views = []
    for index, frame in enumerate(frames):
        _, window, local = assigned[index]
        data = predictions[window]
        view = on_capture_rays(frame.view, data['depth'][local] * scales[window], data['intrinsics'][local],
                               check_edges=check_edges)
        views.append(view)
    return views, scales, overlaps


def restore(scan, original, few_frames, output):
    frames, total = receive(scan, include_rgb_only=True)
    views, scales, overlaps = prediction_views(scan, output/'inference', frames, total)
    sequence = [int(frame.key.rsplit('_', 1)[1]) for frame in frames]
    base = json.loads((original/'camera-source/viewer.json').read_bytes())
    basis = np.asarray(base['voxel_grid_to_world_rotation'])
    views = [transform(view, basis) for view in views]
    empty = [index for index, view in zip(sequence, views) if not view['depth'].any()]

    with np.load(original/'observed/voxels.npz') as observed:
        size = float(observed['size'])
    surface = fuse_room(views, size)
    if not surface.has_triangles():
        raise ValueError('Fusion did not produce an observed surface')
    cells, colors, _ = voxelize_surface(surface, size)
    mesh = exposed_voxel_surface(cells, colors, np.zeros(3), size)
    candidate = output/'da3-depth'
    candidate.mkdir()
    np.savez_compressed(candidate/'voxels.npz', cells=cells, colors=colors, size=size)
    reserved_raw = []
    for frame in frames[2::5]:
        view = transform(frame.view, basis)
        if view['raw'].any():
            reserved_raw.append({**view, 'depth': np.where(view['raw'], view['depth'], 0.)})
    audit = {}
    for label, file in (('da3_subset', few_frames/'voxels.npz'), ('arcore_79', original/'upward-evidence/voxels.npz')):
        with np.load(file) as prior:
            previous = exposed_voxel_surface(prior['cells'], prior['colors'], np.zeros(3), size)
        audit[label] = evaluate_room(previous, mesh, reserved_raw, size)

    metadata = camera_metadata(output/'camera-source', views, basis, base['room_grid_planes'], size)
    mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices) @ basis.T)
    write_surface_assets(mesh, output/'camera-source', candidate/'viewer')
    metadata.update(points=len(mesh.vertices), triangles=len(mesh.triangles), voxel_count=len(cells),
                    source_frames=total, fused_frames=total - len(empty))
    (candidate/'viewer/viewer.json').write_text(json.dumps(metadata), encoding='utf-8')
    report = dict(frames=sequence, fused_count=total - len(empty), empty_depth_frames=empty,
                  scale_factors=scales.tolist(), overlaps=overlaps, raw_audit=audit,
                  raw_audit_note='No ARCore depths used to generate DA3 geometry; RGB is not held out.')
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scan', 'original', 'few_frames', 'output'):
        parser.add_argument(name, type=Path)
    restore(**vars(parser.parse_args()))
