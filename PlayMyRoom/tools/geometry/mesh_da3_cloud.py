"""Triangulate an exported DA3 point cloud without extrapolating hidden surfaces."""

import argparse
from base64 import b64decode
import json
from pathlib import Path
import shutil
import struct
import time

import numpy as np
import open3d as o3d


def embed_glb_buffer(path):
    """Move Assimp's data URI into the binary chunk read by GLB importers."""
    data = path.read_bytes()
    magic, version, length, json_length, chunk_id = struct.unpack_from('<4s4I', data)
    if (magic, version, length, chunk_id) != (b'glTF', 2, len(data), 0x4E4F534A):
        raise ValueError('Invalid GLB header')
    if len(data) != 20 + json_length:
        return
    header = json.loads(data[20:])
    buffers = header.get('buffers', [])
    if len(buffers) != 1 or not buffers[0].get('uri', '').startswith('data:application/octet-stream;base64,'):
        raise ValueError('Expected exactly one embedded GLB buffer')
    payload = b64decode(buffers[0].pop('uri').split(',', 1)[1], validate=True)
    if buffers[0]['byteLength'] != len(payload):
        raise ValueError('GLB buffer length disagrees with its data')
    metadata = json.dumps(header, separators=(',', ':')).encode()
    metadata += b' ' * (-len(metadata) % 4)
    payload += b'\0' * (-len(payload) % 4)
    binary = struct.pack('<II', len(payload), 0x004E4942) + payload
    path.write_bytes(struct.pack('<4s4I', b'glTF', 2, 20+len(metadata)+len(binary),
                                 len(metadata), 0x4E4F534A) + metadata + binary)


def write_surface_assets(mesh, source, output):
    mesh.compute_vertex_normals()
    output.mkdir(parents=True, exist_ok=False)
    np.asarray(mesh.vertices, dtype='<f4').tofile(output / 'points.bin')
    np.asarray(mesh.triangles, dtype='<u4').tofile(output / 'triangles.bin')
    colors = np.rint(np.asarray(mesh.vertex_colors).clip(0, 1) * 255).astype(np.uint8)
    colors.tofile(output / 'colors.bin')
    for name in ('cameras.bin', 'camera-colors.bin'):
        shutil.copyfile(source / name, output / name)
    for name in ('scene.glb', 'points.ply'):
        if not o3d.io.write_triangle_mesh(str(output / name), mesh):
            raise RuntimeError(f'Could not export {name}')
    embed_glb_buffer(output / 'scene.glb')


def reconstruct(source, output):
    start = time.perf_counter()
    positions = np.fromfile(source / 'points.bin', dtype='<f4').reshape(-1, 3)
    rgb = np.fromfile(source / 'colors.bin', dtype=np.uint8).reshape(-1, 3)
    if len(positions) < 3 or len(positions) != len(rgb) or not np.isfinite(positions).all():
        raise ValueError('Expected finite XYZ and RGB for each source point')

    lower, upper = np.percentile(positions, [1, 99], axis=0)
    voxel_size = float(np.linalg.norm(upper - lower) / 360)
    if voxel_size <= 0:
        raise ValueError('Point cloud has no spatial extent')

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(positions.astype(np.float64))
    cloud.colors = o3d.utility.Vector3dVector(rgb / 255)
    reduced = cloud.voxel_down_sample(voxel_size)
    reduced.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=3 * voxel_size, max_nn=24))
    reduced.orient_normals_consistent_tangent_plane(16)
    radii = [voxel_size, 1.7 * voxel_size]
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        reduced, o3d.utility.DoubleVector(radii)
    )
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    if not mesh.has_triangles():
        raise RuntimeError('The input did not support a triangle surface')
    write_surface_assets(mesh, source, output)

    source_meta = json.loads((source / 'viewer.json').read_bytes())
    report = {
        'points': len(mesh.vertices),
        'triangles': len(mesh.triangles),
        'display_up': source_meta.get('display_up', [0, 1, 0]),
        'source_points': len(positions),
        'method': 'Open3D ball pivoting',
        'voxel_size_in_source_units': voxel_size,
        'radii_in_source_units': radii,
        'watertight': mesh.is_watertight(),
        'elapsed_seconds': time.perf_counter() - start,
    }
    (output / 'viewer.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(reconstruct(args.source, args.output)), flush=True)


if __name__ == '__main__':
    main()
