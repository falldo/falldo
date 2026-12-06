"""Smooth small RGB variations among nearby, similarly oriented voxel faces."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from tools.geometry.mesh_da3_cloud import write_surface_assets


def smooth_face_colors(quads, rgb, voxel_size):
    centers = quads.mean(axis=1) / voxel_size
    normal = np.cross(quads[:, 1] - quads[:, 0], quads[:, 2] - quads[:, 0])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    original = rgb.astype(float) / 255.
    distance, neighbors = cKDTree(centers).query(centers, k=min(16, len(quads)))
    if len(quads) < 4:
        return rgb.copy()
    near = (distance > 0.) & (distance <= 1.5)
    parallel = np.einsum('ij,ikj->ik', normal, normal[neighbors]) >= .96
    rgb_gap = np.linalg.norm(original[:, None] - original[neighbors], axis=2)
    compatible = near & parallel & (rgb_gap <= .22)
    weights = compatible * np.exp(-.5 * ((distance / 1.15) ** 2 + (rgb_gap / .12) ** 2))
    weights[compatible.sum(axis=1) < 3] = 0.
    total = 1. + weights.sum(axis=1, keepdims=True)
    filtered = original
    # The neighborhood and color boundaries remain anchored to the input, so
    # repeating the averaging cannot walk across a strong color edge.
    for _ in range(3):
        filtered = (original + np.einsum('ij,ijk->ik', weights, filtered[neighbors])) / total
    return np.rint(255. * filtered).astype(np.uint8)


def regularize(source, output):
    meta = json.loads((source / 'viewer.json').read_bytes())
    positions = np.fromfile(source / 'points.bin', '<f4').reshape(-1, 3)
    rgb = np.fromfile(source / 'colors.bin', np.uint8).reshape(-1, 3)
    faces = np.fromfile(source / 'triangles.bin', '<u4').reshape(-1, 3)
    voxel_size = meta.get('voxel_size_in_source_units', 0.)
    if not meta.get('voxel_count') or voxel_size <= 0. or len(positions) != len(rgb):
        raise ValueError('Expected a colored voxel mesh with a defined grid size')
    quads = positions.reshape(-1, 4, 3).astype(float)
    face_colors = rgb.reshape(-1, 4, 3)
    expected = (4 * np.arange(len(quads))[:, None, None]
                + np.array([[0, 1, 2], [0, 2, 3]])).reshape(-1, 3)
    if not np.array_equal(faces, expected) or np.any(face_colors != face_colors[:, :1]):
        raise ValueError('Expected flat-colored, independent voxel faces')
    before = face_colors[:, 0]
    after = smooth_face_colors(quads, before, voxel_size)
    rgb = np.repeat(after, 4, axis=0)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(positions),
                                     o3d.utility.Vector3iVector(faces.astype(np.int32)))
    mesh.vertex_colors = o3d.utility.Vector3dVector(rgb / 255.)
    write_surface_assets(mesh, source, output)
    report = {'changed_faces': int(np.any(before != after, axis=1).sum()), 'faces': len(quads)}
    meta.update(color_regularization=report,
                surface_note='이어진 복셀 면 내부의 작은 색 편차를 줄였습니다. 형상과 색 대비가 큰 경계는 보존했습니다.')
    (output / 'viewer.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(regularize(args.source, args.output)))
