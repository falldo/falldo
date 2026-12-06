"""Represent saved DA3 points as colored, occupied voxel cells."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.geometry.oriented_planes import oriented_planar_pieces
from tools.geometry.planar_voxels import planar_voxel_keep_mask, regularize_dominant_top, supported_top_keep_mask
from tools.geometry.room_grid import estimate_room_grid
from tools.geometry.structural_sheets import structural_sheets
from tools.geometry.voxel_rims import regularize_rims
from tools.geometry.voxel_panel_gaps import bridge_panel_gaps
from tools.geometry.voxel_room_shell import complete_room_voxels
from tools.geometry.voxel_surface_repair import remove_isolated_samples, repair_surface
from tools.geometry.wall_completion import fill_remaining_wall_holes, regularize_room_walls


def quad_mesh(quads, face_colors):
    triangles = (4 * np.arange(len(quads), dtype=np.int32)[:, None, None]
                 + np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)).reshape(-1, 3)
    mesh = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(quads.reshape(-1, 3)), o3d.utility.Vector3iVector(triangles),
    )
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.repeat(face_colors, 4, axis=0))
    return mesh


def exposed_voxel_surface(cells, colors, origin, size):
    """Emit one square for each occupied cell side with no occupied neighbor."""
    padded = cells - cells.min(axis=0) + 1
    shape = tuple(padded.max(axis=0) + 2)
    keys = np.ravel_multi_index(padded.T, shape)
    strides = (shape[1] * shape[2], shape[2], 1)
    axes = np.eye(3)
    vertices, face_colors = [], []
    for axis, stride in enumerate(strides):
        u, v = axes[(axis + 1) % 3], axes[(axis + 2) % 3]
        corners = np.stack((np.zeros(3), u, u + v, v))
        for direction in (-1, 1):
            exposed = ~np.isin(keys + direction * stride, keys, kind='sort')
            lower = cells[exposed] + (axes[axis] if direction > 0 else 0)
            ordered = corners if direction > 0 else corners[[0, 3, 2, 1]]
            vertices.append(origin + size * (lower[:, None] + ordered))
            face_colors.append(colors[exposed])

    return quad_mesh(np.concatenate(vertices), np.concatenate(face_colors))


def calibrated_grid_rotation(metadata):
    front_view = metadata.get('front_view')
    if not front_view or 'display_up' not in metadata:
        raise ValueError('The source has no calibrated up and front directions')
    up = np.array(metadata['display_up'], dtype=float)
    front = np.array(front_view['direction'], dtype=float)
    if up.shape != (3,) or front.shape != (3,) or not np.isfinite([up, front]).all():
        raise ValueError('Invalid calibrated directions')
    if np.linalg.norm(up) <= 1e-8:
        raise ValueError('Invalid up direction')
    up /= np.linalg.norm(up)
    front -= (front @ up) * up
    if np.linalg.norm(front) <= 1e-8:
        raise ValueError('Front must have a component perpendicular to up')
    front /= np.linalg.norm(front)
    return np.column_stack((np.cross(up, front), up, front))


def voxelize(source, output, align_to_view_frame=False, stabilize_planes=False, *,
             align_to_room=False, regularize_plane_tops=False, regularize_support_surface=False,
             regularize_connected_surface=False, orient_vertical_planes=False, regularize_surface_rims=False,
             repair_small_details=False, complete_walls=False, reconstruct_structure=False,
             enclose_room=False, voxel_envelope=False, repair_room_details=False):
    if align_to_view_frame and align_to_room:
        raise ValueError('Choose one grid alignment method')
    if enclose_room and not (reconstruct_structure and align_to_room):
        raise ValueError('Room enclosure requires --align-to-room and --reconstruct-structure')
    if voxel_envelope and (not align_to_room or reconstruct_structure or complete_walls or orient_vertical_planes):
        raise ValueError('Voxel enclosure requires --align-to-room without independent surface reconstruction')
    if repair_room_details and not voxel_envelope:
        raise ValueError('Room detail repair requires the shared voxel room path (--voxel-envelope)')
    if (complete_walls or reconstruct_structure) and not align_to_room:
        raise ValueError('Room surface reconstruction needs detected room planes (--align-to-room)')
    if reconstruct_structure and (complete_walls or orient_vertical_planes):
        raise ValueError('Choose one room surface reconstruction method')
    points = np.fromfile(source / 'points.bin', '<f4').reshape(-1, 3)
    rgb = np.fromfile(source / 'colors.bin', np.uint8).reshape(-1, 3)
    if len(points) < 3 or len(points) != len(rgb) or not np.isfinite(points).all():
        raise ValueError('Expected finite XYZ and RGB for each point')
    low, high = np.percentile(points, [1, 99], axis=0)
    size = float(np.linalg.norm(high - low) / 240)
    if size <= 0:
        raise ValueError('Point cloud has no spatial extent')

    metadata = json.loads((source / 'viewer.json').read_bytes())
    grid_to_world = calibrated_grid_rotation(metadata) if align_to_view_frame else np.eye(3)
    room_alignment_failed = False
    if align_to_room:
        try:
            grid_to_world, room_planes = estimate_room_grid(points, size, metadata.get('display_up', [0, 1, 0]))
        except ValueError:
            if not (enclose_room or voxel_envelope):
                raise
            room_alignment_failed = True
            room_planes = []
    aligned = align_to_view_frame or align_to_room
    grid_points = points @ grid_to_world if aligned else points
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(grid_points))
    cloud.colors = o3d.utility.Vector3dVector(rgb / 255)
    grid = o3d.geometry.VoxelGrid.create_from_point_cloud(cloud, size)
    voxels = grid.get_voxels()
    cells = np.array([voxel.grid_index for voxel in voxels], dtype=np.int64)
    colors = np.array([voxel.color for voxel in voxels])
    original_cells, original_colors = cells, colors
    support_surface = regularize_support_surface or regularize_connected_surface
    if (regularize_surface_rims or repair_small_details) and not support_surface:
        raise ValueError('Surface finishing requires a detected support surface')
    if (regularize_plane_tops or support_surface or orient_vertical_planes) and not aligned:
        raise ValueError('Plane top regularization requires an aligned grid')
    if stabilize_planes or regularize_plane_tops or support_surface:
        point_cells = np.floor((grid_points - grid.origin) / size).astype(np.int64)
        unique_cells, counts = np.unique(point_cells, axis=0, return_counts=True)
        support_by_cell = dict(zip(map(tuple, unique_cells), counts))
        support = np.array([support_by_cell[tuple(cell)] for cell in cells])
        if support_surface:
            cells, colors, support_report = regularize_dominant_top(
                cells, support, colors, connected_boundaries=regularize_connected_surface,
            )
        else:
            keep = (supported_top_keep_mask(cells, support, colors) if regularize_plane_tops
                    else planar_voxel_keep_mask(cells, support))
            cells, colors = cells[keep], colors[keep]
    rim_reports = []
    if regularize_surface_rims and 'reference_layer' in support_report:
        cells, colors, rim_reports = regularize_rims(cells, colors, support_report['reference_layer'])
    repair_report = {'filled_cells': 0, 'trimmed_cells': 0, 'isolated_cells': 0}
    if repair_small_details:
        if 'reference_layer' in support_report:
            cells, colors, surface_repairs = repair_surface(cells, colors, support_report['reference_layer'])
            repair_report.update(surface_repairs)
        cells, colors, isolated = remove_isolated_samples(cells, colors, support_by_cell)
        repair_report['isolated_cells'] = isolated
    if complete_walls:
        cells, colors, wall_reports, inferred_walls = regularize_room_walls(
            cells, colors, room_planes, grid_to_world, grid.origin, size,
        )
    if voxel_envelope:
        view = metadata.get('capture_view', {}).get('position')
        camera = (np.asarray(view) @ grid_to_world - grid.origin) / size if view is not None else None
        cells, colors, inferred_voxels, voxel_envelope_report, (shell, openings) = complete_room_voxels(
            cells, colors, room_planes, grid_to_world, grid.origin, size, camera,
        )
        if room_alignment_failed:
            voxel_envelope_report['reason'] = 'no reliable room axes'
        if repair_room_details:
            occupied_source = set(map(tuple, original_cells))
            envelope_cells = set(map(tuple, shell))
            evidence = np.fromiter((tuple(cell) in occupied_source and tuple(cell) not in envelope_cells
                                    for cell in cells), dtype=bool, count=len(cells))
            boards, board_colors = bridge_panel_gaps(cells, colors, evidence, openings)
            wall_cells, wall_colors = fill_remaining_wall_holes(
                cells, original_cells, original_colors, room_planes if voxel_envelope_report['applied'] else [],
                grid_to_world, grid.origin, size, openings,
            )
            additions = dict(zip(map(tuple, boards), board_colors))
            additions.update(zip(map(tuple, wall_cells), wall_colors))
            new_cells = np.asarray(list(additions), dtype=int).reshape(-1, 3)
            cells = np.concatenate((cells, new_cells))
            colors = np.concatenate((colors, np.asarray(list(additions.values())).reshape(-1, 3)))
            inferred_voxels = np.concatenate((inferred_voxels, new_cells))
            room_detail_report = {'connected_panel_cells': len(boards), 'filled_wall_cells': len(wall_cells),
                                  'added_cells': len(new_cells)}
    vertical_reports = []
    structural_reports, inferred_structure = [], []
    kept_voxels = len(cells)
    if reconstruct_structure:
        camera = metadata['capture_view']['position']
        camera = (np.asarray(camera) @ grid_to_world - grid.origin) / size
        remaining, sheets, layout_report = structural_sheets(
            cells, colors, room_planes, grid_to_world, grid.origin, size, camera, enclose=enclose_room,
        )
        kept_voxels = int(remaining.sum())
        mesh = exposed_voxel_surface(cells[remaining], colors[remaining], grid.origin, size)
        for quads, sheet_colors, inferred, report in sheets:
            mesh += quad_mesh(grid.origin + size * quads, sheet_colors)
            inferred_structure.extend(((grid.origin + size * inferred) @ grid_to_world.T).tolist())
            structural_reports.append(report)
    elif orient_vertical_planes:
        remaining, pieces = oriented_planar_pieces((grid_points - grid.origin) / size, cells, colors)
        mesh = exposed_voxel_surface(cells[remaining], colors[remaining], grid.origin, size)
        for local_cells, local_colors, center, basis, report in pieces:
            if repair_small_details:
                local_cells, local_colors, surface_repairs = repair_surface(local_cells, local_colors, 0, axis=2)
                repair_report['filled_cells'] += surface_repairs['filled_cells']
                report['observed_tiles'] = len(local_cells) - surface_repairs['filled_cells']
                report['inferred_tiles'] = surface_repairs['filled_cells']
            patch = exposed_voxel_surface(local_cells, local_colors, np.array([0., 0., -.5]), 1.)
            patch.rotate(basis, center=(0, 0, 0))
            patch.scale(size, center=(0, 0, 0))
            patch.translate(grid.origin + size * center)
            mesh += patch
            vertical_reports.append(report)
    else:
        mesh = exposed_voxel_surface(cells, colors, grid.origin, size)
    if aligned:
        mesh.rotate(grid_to_world, center=(0, 0, 0))
    write_surface_assets(mesh, source, output)

    metadata.update(
        source_points=len(points), points=len(mesh.vertices), triangles=len(mesh.triangles),
        voxel_count=kept_voxels + sum(p['observed_tiles'] + p.get('inferred_tiles', 0) - p['replaced_cells']
                                     for p in vertical_reports),
        voxel_size_in_source_units=size,
        voxel_grid_origin=(grid_to_world @ grid.origin).tolist(),
        voxel_grid_to_world_rotation=grid_to_world.tolist(),
        method='Open3D occupied point-cloud voxel grid with exposed cube faces',
        surface_note='원본 점이 있는 격자 칸만 표시합니다. 칸의 색은 그 안에 있는 점의 평균 색입니다.',
    )
    if align_to_view_frame:
        metadata['surface_note'] = '표면에서 찾은 위·앞 방향에 격자 축을 맞췄습니다. 원본 점이 있는 칸만 표시합니다.'
    if align_to_room:
        metadata['room_grid_planes'] = room_planes
        metadata['surface_note'] = '방의 벽과 바닥에서 격자 방향을 계산했습니다. 원본 점이 있는 칸만 표시합니다.'
    if stabilize_planes:
        metadata.update(
            planar_cells_removed=len(voxels) - len(cells),
            surface_note='넓은 평면 안쪽의 지지가 약한 돌출 복셀을 일부 제거했습니다. 빈 곳을 채우지 않았습니다.',
        )
    if regularize_plane_tops:
        metadata.update(
            planar_cells_removed=len(voxels) - len(cells),
            surface_note='넓고 연결된 평면의 안쪽에서 점이 충분히 관측된 층을 남겼습니다. 빈 칸을 메우지 않았습니다.',
        )
    if support_surface:
        metadata.update(
            dominant_surface=support_report,
            surface_note='가장 넓은 관측 평면의 내부에서만 노출 높이를 맞췄습니다. 빈 열과 경계를 남겼습니다.',
        )
    if regularize_connected_surface:
        metadata['surface_note'] = '연결된 색 차이로 물체 경계를 남기고, 관측 평면 안쪽에서 높이와 보정 경계의 단차를 줄였습니다.'
    if orient_vertical_planes:
        metadata['oriented_planes'] = vertical_reports
        metadata['surface_note'] = ('관측이 이어진 기울어진 면 내부에만 개별 복셀 방향을 적용했습니다. '
                                    '관측이 끊긴 곳은 그대로 남겼습니다.')
    if regularize_surface_rims:
        metadata['regularized_rims'] = rim_reports
        metadata['surface_note'] = '직선 관측이 이어진 상판 가장자리의 한 칸짜리 돌출과 작은 홈을 정리했습니다.'
    if repair_small_details:
        metadata['small_surface_repairs'] = repair_report
        metadata['surface_note'] = '관측된 면 안의 작은 구멍을 추정 보간하고 약한 고립 돌출을 제거했습니다.'
    if complete_walls:
        metadata['wall_completion'] = wall_reports
        metadata['inferred_wall_centers'] = ((grid.origin + size * (inferred_walls + .5)) @ grid_to_world.T).tolist()
        metadata['surface_note'] = '관측 벽의 겹친 층을 정리하고 벽면 안쪽의 일부 공백을 추정 보간했습니다.'
    if reconstruct_structure:
        metadata['structural_surfaces'] = structural_reports
        metadata['inferred_surface_centers'] = inferred_structure
        metadata['surface_note'] = '관측이 이어진 바닥·천장·벽의 내부를 연속 평면으로 만들고 공백 일부를 추정했습니다.'
    if enclose_room:
        if room_alignment_failed:
            layout_report['reason'] = 'no reliable room axes'
        metadata['room_envelope'] = layout_report
        metadata['surface_note'] = ('방 전체의 평면과 벽 범위를 추정해 빠진 부분을 이어 붙였습니다.' if layout_report['applied']
                                    else '방의 경계 관측이 부족해 공간 전체 추정을 생략했습니다.')
    if voxel_envelope:
        metadata['voxel_room_envelope'] = voxel_envelope_report
        metadata['inferred_surface_centers'] = ((grid.origin + size * (inferred_voxels + .5)) @ grid_to_world.T).tolist()
        metadata['surface_note'] = ('바닥·벽·천장과 모서리를 같은 복셀 격자에서 연결했습니다.'
                                    if voxel_envelope_report['applied'] else '방 경계 관측이 부족해 외곽 생성을 생략했습니다.')
    if repair_room_details:
        metadata['room_detail_repairs'] = room_detail_report
        metadata['detail_repair_centers'] = ((grid.origin + size * (new_cells + .5)) @ grid_to_world.T).tolist()
    (output / 'viewer.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    return metadata


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    alignment = parser.add_mutually_exclusive_group()
    alignment.add_argument('--align-to-view-frame', action='store_true',
                           help='Build the voxel grid along the calibrated surface up and front directions')
    alignment.add_argument('--align-to-room', action='store_true',
                           help='Estimate grid directions from the room floor and dominant wall planes')
    treatment = parser.add_mutually_exclusive_group()
    treatment.add_argument('--stabilize-planes', action='store_true',
                           help='Suppress isolated, weak protrusions inside broad grid-aligned planar patches')
    treatment.add_argument('--regularize-plane-tops', action='store_true',
                           help='Expose supported horizontal layers inside broad planar patches')
    treatment.add_argument('--regularize-support-surface', action='store_true',
                           help='Align the dominant observed horizontal surface with boundary protection')
    treatment.add_argument('--regularize-connected-surface', action='store_true',
                           help='Regularize the main surface while protecting coherent object regions and boundaries')
    parser.add_argument('--orient-vertical-planes', action='store_true',
                        help='Align observed tilted vertical interiors to their own plane axes')
    parser.add_argument('--regularize-surface-rims', action='store_true',
                        help='Finish supported straight rims of the detected horizontal surface')
    parser.add_argument('--repair-small-details', action='store_true',
                        help='Bridge enclosed pinholes and remove weak isolated voxel details')
    parser.add_argument('--complete-walls', action='store_true',
                        help='Regularize observed wall layers and infer bounded wall gaps')
    parser.add_argument('--reconstruct-structure', action='store_true',
                        help='Replace supported room plane interiors with continuous structural sheets')
    parser.add_argument('--enclose-room', action='store_true',
                        help='Infer unobserved faces only when a room envelope is supported')
    parser.add_argument('--voxel-envelope', action='store_true',
                        help='Join room boundaries in a shared occupancy grid instead of independent sheets')
    parser.add_argument('--repair-room-details', action='store_true',
                        help='Bridge short observed panel breaks and enclosed residual wall holes')
    args = parser.parse_args()
    result = voxelize(args.source, args.output, args.align_to_view_frame, args.stabilize_planes,
                      align_to_room=args.align_to_room, regularize_plane_tops=args.regularize_plane_tops,
                      regularize_support_surface=args.regularize_support_surface,
                      regularize_connected_surface=args.regularize_connected_surface,
                      orient_vertical_planes=args.orient_vertical_planes,
                      regularize_surface_rims=args.regularize_surface_rims,
                      repair_small_details=args.repair_small_details, complete_walls=args.complete_walls,
                      reconstruct_structure=args.reconstruct_structure, enclose_room=args.enclose_room,
                      voxel_envelope=args.voxel_envelope, repair_room_details=args.repair_room_details)
    print(json.dumps({key: result[key] for key in ('voxel_count', 'voxel_size_in_source_units', 'triangles',
                                                  'planar_cells_removed', 'dominant_surface',
                                                  'oriented_planes', 'regularized_rims',
                                                  'small_surface_repairs', 'wall_completion',
                                                  'structural_surfaces', 'room_envelope',
                                                  'voxel_room_envelope', 'room_detail_repairs') if key in result}),
          flush=True)
