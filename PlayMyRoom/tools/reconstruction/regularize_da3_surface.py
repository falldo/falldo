"""Flatten connected, well-supported planar patches in an observed DA3 surface."""

import argparse
from itertools import product
import json
from pathlib import Path
import time

import numpy as np
import open3d as o3d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from tools.geometry.mesh_da3_cloud import write_surface_assets


def face_area_vectors(triangles):
    a, b, c = triangles.transpose(1, 0, 2)
    return np.cross(b - a, c - a)


def limit_triangle_motion(vertices, faces, offset):
    active_faces = faces[np.any(offset[faces] != 0, axis=(1, 2))]
    start = vertices[active_faces]
    delta = offset[active_faces]
    initial = face_area_vectors(start)
    minimum = np.einsum('ij,ij->i', initial, initial) * 1e-5
    corners = [np.array(case).reshape(1, 3, 1)
               for case in product((0., 1.), repeat=3) if any(case)]

    def valid(caps):
        # Face orientation is linear in each vertex's step when the other
        # two steps are fixed. Testing the corners bounds every smaller step.
        valid_steps = np.ones(len(caps), dtype=bool)
        for corner in corners:
            orientation = face_area_vectors(start + caps[:, None, None] * delta * corner)
            valid_steps &= np.einsum('ij,ij->i', initial, orientation) > minimum
        return valid_steps

    upper = np.ones(len(start))
    is_safe = valid(upper)
    lower = is_safe.astype(float)
    start, delta, initial, minimum = (data[~is_safe] for data in (start, delta, initial, minimum))
    lo, hi = np.zeros(len(start)), np.ones(len(start))
    for _ in range(8):
        mid = (lo + hi) * .5
        approved = valid(mid)
        lo = np.where(approved, mid, lo)
        hi = np.where(approved, hi, mid)
    lower[~is_safe] = lo
    limits = np.ones(len(vertices))
    np.minimum.at(limits, active_faces.ravel(), np.repeat(lower, 3))
    return offset * limits[:, None], int(np.count_nonzero(limits < 1))


def local_height_adjustment(points_in_plane, spacing):
    xy, height = points_in_plane[:, :2], points_in_plane[:, 2]
    distances, neighbors = cKDTree(xy).query(xy, k=64)
    neighbor_height = height[neighbors]
    # Use nearby observations to preserve gradual changes in the measured
    # surface and avoid snapping a whole wall to a single fitted offset.
    weights = np.exp(-.5 * (distances / (4 * spacing)) ** 2)
    weights *= np.exp(-.5 * ((neighbor_height - height[:, None]) / (1.6 * spacing)) ** 2)
    return np.sum(weights * (neighbor_height - height[:, None]), axis=1) / weights.sum(axis=1)


def regularize(vertices, faces, spacing):
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(vertices))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=5 * spacing, max_nn=64))
    normals = np.asarray(cloud.normals)
    patches = cloud.detect_planar_patches(
        normal_variance_threshold_deg=50, coplanarity_deg=72, outlier_ratio=.60,
        min_plane_edge_length=12 * spacing, min_num_points=200,
        search_param=o3d.geometry.KDTreeSearchParamKNN(knn=35),
    )
    edges = np.unique(np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1), axis=0)
    first, last = edges.T
    adjacency = coo_matrix(
        (np.ones(2 * len(edges), dtype=bool), (np.r_[first, last], np.r_[last, first])),
        shape=(len(vertices), len(vertices)),
    ).tocsr()
    patch_id = np.full(len(vertices), -1, dtype=int)
    distance_to_plane = np.full(len(vertices), np.inf)
    offset = np.zeros_like(vertices)
    next_region = 0
    for patch in patches:
        normal = patch.R[:, 2]
        local = (vertices - patch.center) @ patch.R
        limits = np.minimum(patch.extent * .5 + spacing, [np.inf, np.inf, 2.5 * spacing])
        align = np.abs(normals @ normal)
        candidates = np.flatnonzero((np.abs(local) <= limits).all(axis=1) & (align >= np.cos(np.deg2rad(32))))
        if len(candidates) < 200:
            continue

        _, labels = connected_components(adjacency[candidates][:, candidates], directed=False)
        for component in np.flatnonzero(np.bincount(labels) >= 200):
            supported = candidates[labels == component]
            distance = np.abs(local[supported, 2])
            adjustment = local_height_adjustment(local[supported], spacing)
            accepted = distance < distance_to_plane[supported]
            selected = supported[accepted]
            patch_id[selected] = next_region
            distance_to_plane[selected] = distance[accepted]
            offset[selected] = np.clip(adjustment[accepted], -2.5 * spacing, 2.5 * spacing)[:, None] * normal
            next_region += 1

    # Blend at the boundary where two patches or a planar and curved surface meet.
    boundary = np.unique(edges[patch_id[first] != patch_id[last]])
    offset[boundary] *= .35

    offset, limited = limit_triangle_motion(vertices, faces, offset)
    corrected = (vertices + offset).astype('<f4')
    moved = np.any(corrected != vertices, axis=1)
    affected = faces[moved[faces].any(axis=1)]
    before = face_area_vectors(vertices[affected])
    after = face_area_vectors(corrected[affected].astype(float))
    if np.any(np.einsum('ij,ij->i', before, after) <= 0):
        raise RuntimeError('Planar projection did not preserve triangle orientation')
    return corrected, {
        'detected_patches': len(patches),
        'applied_regions': len(np.unique(patch_id[moved])),
        'moved_vertices': int(moved.sum()),
        'limited_vertices': limited,
        'maximum_shift_in_source_units': float(np.linalg.norm(corrected - vertices, axis=1).max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    source = args.source
    metadata = json.loads((source / 'viewer.json').read_bytes())
    spacing = metadata['voxel_size_in_source_units']
    mesh = o3d.io.read_triangle_mesh(str(source / 'points.ply'))
    colors = np.fromfile(source / 'colors.bin', dtype=np.uint8).reshape(-1, 3)
    if not mesh.has_triangles() or len(colors) != len(mesh.vertices) or spacing <= 0:
        raise ValueError('Expected a colored triangle mesh and positive sampling spacing')
    vertices = np.asarray(mesh.vertices, dtype='<f4').astype(float)
    faces = np.asarray(mesh.triangles)
    corrected, statistics = regularize(vertices, faces, spacing)
    if not statistics['moved_vertices']:
        raise RuntimeError('No connected planar patch met the projection criteria')
    mesh.vertices = o3d.utility.Vector3dVector(corrected)
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors / 255)
    write_surface_assets(mesh, source, args.output)
    metadata.update(
        method='Open3D planar patch detection with bounded local height regularization',
        regularization=statistics,
        surface_note='넓은 평면의 작은 깊이 흔들림을 줄였습니다. 표면의 연결과 공백은 유지합니다.',
        elapsed_seconds=time.perf_counter() - start,
    )
    (args.output / 'viewer.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps(statistics), flush=True)


if __name__ == '__main__':
    main()
