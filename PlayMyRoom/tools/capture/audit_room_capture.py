"""Inspect saved capture motion and upward depth before any fusion or voxelization."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from tools.reconstruction.run_live_room_reconstruction import decode_packet, receive


def overlap(source, target, source_region=None, target_region=None):
    """Fraction of valid measured points that stay in the other camera's field of view."""
    depth = source['depth'][::4, ::4]
    valid = depth > 0
    if source_region is not None:
        valid &= source_region[::4, ::4]
    if not valid.any():
        return 0.
    points = source['eye'] + source['directions'][::4, ::4][valid] * depth[valid, None]
    camera = points @ target['pose'][:3, :3].T + target['pose'][:3, 3]
    h, w = target['depth'].shape
    focals = np.array(target['intrinsic'].get_focal_length())
    center = np.array(target['intrinsic'].get_principal_point())
    pixels = camera[:, :2] * focals / np.maximum(camera[:, 2, None], .01) + center
    visible = (camera[:, 2] > .15) & (pixels >= 0).all(axis=1) & (pixels < [w, h]).all(axis=1)
    if target_region is not None:
        x, y = pixels[visible].astype(int).T
        visible[visible] = target_region[y, x]
    return float(visible.mean())


def pair_motion(frames):
    pairs = []
    for before, after in zip(frames, frames[1:]):
        a, b = before.view, after.view
        relative = b['pose'][:3, :3] @ a['pose'][:3, :3].T
        angle = np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
        distance = np.linalg.norm(b['eye'] - a['eye'])
        # Field of view overlap is an upper bound; occlusion/blur can reduce real correspondences.
        coverage = min(overlap(a, b), overlap(b, a))
        pairs.append(dict(start=before.key, end=after.key, seconds=(after.timestamp - before.timestamp) / 1e9,
                          meters=float(distance), degrees=float(angle), projected_overlap=coverage))
    return pairs


def upward_planes(views, size):
    """Audit steeply upward views independently, without presuming a shared ceiling plane."""
    planes = []
    for view in views:
        if view['pose'][2, 1] < .48:
            continue
        rays = view['directions']
        up = rays[..., 1] / np.linalg.norm(rays, axis=-1)
        mask = (up >= .55) & (view['depth'] > 0)
        if mask.sum() < 40:
            continue
        points = view['eye'] + rays[mask] * view['depth'][mask, None]
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        o3d.utility.random.seed(12)
        coefficients, inliers = cloud.segment_plane(2 * size, 3, 700, probability=.999)
        normal = np.asarray(coefficients[:3])
        raw = view['raw'][mask]
        details = dict(frame=view['key'], points=len(points), raw_points=int(raw.sum()), plane_points=len(inliers),
                       plane_raw_points=int(raw[inliers].sum()), y_p10_p90_m=np.quantile(points[:, 1], [.1, .9]).tolist(),
                       tilt_deg=angle_from_normal(normal[1]), normal=normal.tolist(),
                       image_plane_angle_deg=angle_from_normal(normal @ view['pose'][2, :3]))
        samples = np.zeros_like(mask)
        matched = np.flatnonzero(mask)[inliers]
        samples.flat[matched] = True
        planes.append((view, details, samples, coefficients))
    return planes


def angle_from_normal(dot):
    return float(np.degrees(np.arccos(np.clip(abs(dot), 0, 1))))


def exclude_upward_sheets(views, size):
    """Withhold unverified upward sheets whose fitted normal follows the camera."""
    candidates = [entry for entry in upward_planes(views, size)
                  if entry[1]['plane_points'] >= .94 * entry[1]['points']
                  and not entry[1]['plane_raw_points'] and entry[1]['tilt_deg'] >= 25
                  and entry[1]['image_plane_angle_deg'] <= 5]
    rejected = {}
    for i, (source, details, region, coefficients) in enumerate(candidates):
        for target, other, other_region, other_coefficients in candidates[i + 1:]:
            if angle_from_normal(np.asarray(details['normal']) @ other['normal']) < 8:
                continue
            shared = min(overlap(source, target, region, other_region), overlap(target, source, other_region, region))
            if shared >= .25:
                rejected[source['key']] = coefficients
                rejected[target['key']] = other_coefficients
    filtered, withheld = [], {}
    for view in views:
        if view['key'] not in rejected:
            filtered.append(view)
            continue
        normal = rejected[view['key']]
        height = view['eye'] @ normal[:3] + view['depth'] * (view['directions'] @ normal[:3]) + normal[3]
        mask = (view['depth'] > 0) & ~view['raw'] & (abs(height) <= 2 * size)
        filtered.append({**view, 'depth': np.where(mask, 0, view['depth'])})
        withheld[view['key']] = int(mask.sum())
    return filtered, withheld


def audit(scan, size):
    frames, _ = receive(scan)
    settings = Counter()
    for path in scan.glob('*.rsc'):
        meta, *_ = decode_packet(path.read_bytes())
        settings[str(meta.get('capture_requested_interval_ms', 'unknown'))] += 1
    return dict(interval_settings_ms=dict(settings), pair_motion=pair_motion(frames),
                upward_planes=[details for _, details, _, _ in upward_planes([frame.view for frame in frames], size)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scan', type=Path)
    parser.add_argument('--size', type=float, default=.0125, help='Voxel size for the diagnostic plane tolerance, in meters')
    args = parser.parse_args()
    print(json.dumps(audit(args.scan, args.size), indent=2))
