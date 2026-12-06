"""Re-grid observed interiors of tilted vertical patches on their fitted planes."""

import numpy as np
import open3d as o3d
from scipy import ndimage


def oriented_planar_pieces(points, cells, colors):
    """Return the cells left on the main grid, and separate observed plane grids."""
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points)).voxel_down_sample(.85)
    available = np.ones(len(cells), dtype=bool)
    centers = cells + .5
    pieces = []
    fitted = []
    match_distance = 1.05
    o3d.utility.random.seed(22)
    for _ in range(10):
        if len(cloud.points) < 500:
            break
        coefficients, inliers = cloud.segment_plane(.75, 3, 850, probability=.999)
        if len(inliers) < 500:
            break
        samples = np.asarray(cloud.points)[inliers]
        cloud = cloud.select_by_index(inliers, invert=True)
        normal, offset = np.asarray(coefficients[:3]), coefficients[3]
        axis_angle = np.degrees(np.arccos(np.clip(np.abs(normal).max(), 0., 1.)))
        if abs(normal[1]) > .28 or not 7. <= axis_angle <= 35.:
            continue
        center = np.median(samples, axis=0)
        center -= (center @ normal + offset) * normal
        if any(abs(normal @ prior_axis) > .98
               and abs(center @ prior_axis + prior_offset) <= 2 * match_distance + .5
               for prior_axis, prior_offset in fitted):
            continue

        tangent = np.cross([0., 1., 0.], normal)
        tangent /= np.linalg.norm(tangent)
        basis = np.column_stack((tangent, np.cross(normal, tangent), normal))
        projected = np.floor(((samples - center) @ basis)[:, :2]).astype(np.int64)
        low = projected.min(axis=0)
        projected -= low
        occupied = np.zeros(tuple(projected.max(axis=0) + 1), dtype=bool)
        occupied[tuple(projected.T)] = True
        # Erode before component selection so clusters joined by a thin bridge
        # cannot turn into one broad flat patch.
        footprint = np.ones((3, 3), dtype=bool)
        interior = ndimage.binary_erosion(occupied, structure=footprint)
        labels, count = ndimage.label(interior)
        if not count:
            continue
        sizes = np.bincount(labels.ravel())
        supported = (labels != 0) & (sizes[labels] >= 100)

        near = np.flatnonzero(available & (np.abs(centers @ normal + offset) <= match_distance))
        position = np.floor(((centers[near] - center) @ basis)[:, :2]).astype(np.int64) - low
        bounded = ((position >= 0) & (position < np.array(occupied.shape))).all(axis=1)
        near, position = near[bounded], position[bounded]
        matched = supported[tuple(position.T)]
        selected, position = near[matched], position[matched]
        if len(selected) < 100:
            continue
        grid, mapping, samples_per_cell = np.unique(position + low, axis=0, return_inverse=True,
                                                     return_counts=True)
        average = np.zeros((len(grid), 3), dtype=float)
        np.add.at(average, mapping, colors[selected])
        average /= samples_per_cell[:, None]
        local_cells = np.column_stack((grid, np.zeros(len(grid), dtype=np.int64)))
        report = dict(angle_from_main_grid_deg=float(axis_angle), normal=normal.tolist(),
                      replaced_cells=len(selected), observed_tiles=len(grid), center=center.tolist())
        pieces.append((local_cells, average, center, basis, report))
        available[selected] = False
        fitted.append((normal, offset))
    return available, pieces
