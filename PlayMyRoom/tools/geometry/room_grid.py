"""Estimate an orthogonal voxel grid from the dominant surfaces of a room scan."""

import numpy as np
import open3d as o3d


def estimate_room_grid(points, size, approximate_up):
    up_hint = np.array(approximate_up, dtype=float)
    if up_hint.shape != (3,) or not np.isfinite(up_hint).all() or not np.linalg.norm(up_hint):
        raise ValueError('Expected an approximate up direction for the room')
    up_hint /= np.linalg.norm(up_hint)

    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).voxel_down_sample(size)
    initial_count = len(cloud.points)
    min_support = max(100, int(initial_count * .025))
    planes = []
    o3d.utility.random.seed(22)
    for _ in range(8):
        if len(cloud.points) < min_support:
            break
        model, inliers = cloud.segment_plane(.7 * size, 3, 800, probability=.999)
        if len(inliers) < min_support:
            break
        samples = np.asarray(cloud.points)[inliers]
        center = samples.mean(axis=0)
        spread = np.linalg.svd(samples - center, compute_uv=False) / np.sqrt(len(samples))
        if spread[1] >= 8 * size:
            planes.append((np.array(model[:3]), len(inliers), center.tolist()))
        cloud = cloud.select_by_index(inliers, invert=True)

    horizontal = [(normal, count) for normal, count, _ in planes
                  if abs(normal @ up_hint) >= np.cos(np.deg2rad(20))]
    if not horizontal:
        raise ValueError('No broad floor or ceiling plane matched the approximate up direction')
    up = sum(normal * count * np.sign(normal @ up_hint) for normal, count in horizontal)
    up /= np.linalg.norm(up)
    walls = [(normal, count) for normal, count, _ in planes
             if abs(normal @ up) <= np.sin(np.deg2rad(15))]
    if len(walls) < 2:
        raise ValueError('Expected broad wall planes in two directions')

    # Use a world axis only to express angles in the horizontal plane.
    reference = np.eye(3)[np.argmin(np.abs(up))]
    reference -= (reference @ up) * up
    reference /= np.linalg.norm(reference)
    cross = np.cross(up, reference)
    wall_normals, weights = zip(*walls)
    normals = np.stack(wall_normals)
    directions = np.arctan2(normals @ cross, normals @ reference)
    consensus = np.average(np.exp(4j * directions), weights=weights)
    if abs(consensus) < .85:
        raise ValueError('Dominant walls do not agree on an orthogonal grid')
    yaw = np.angle(consensus) / 4
    right = np.cos(yaw) * reference + np.sin(yaw) * cross
    forward = np.cross(right, up)
    rotation = np.column_stack((right, up, forward))
    projected = np.abs(normals @ rotation[:, [0, 2]])
    supported = projected.max(axis=1) >= np.cos(np.deg2rad(15))
    if len(set(projected[supported].argmax(axis=1))) < 2:
        raise ValueError('Only one of the two inferred wall axes has direct support')

    report = []
    for normal, count, center in planes:
        before = np.degrees(np.arccos(np.clip(np.abs(normal).max(), 0, 1)))
        after = np.degrees(np.arccos(np.clip(np.abs(normal @ rotation).max(), 0, 1)))
        report.append(dict(normal=normal.tolist(), center=center, sampled_points=count,
                           deviation_before_deg=float(before), deviation_after_deg=float(after)))
    return rotation, report
