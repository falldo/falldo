"""Compare geometry-only gap repair with furniture-labelled multi-view repair."""

import argparse
from colorsys import hsv_to_rgb
import importlib.util
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image
from scipy.spatial import cKDTree

from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.geometry.room_grid import estimate_room_grid
from tools.geometry.voxel_panel_gaps import bridge_panel_gaps
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def read_frames(source, reader_path, *, include_poses=False, depth_stride=4, manifest_path=None):
    spec = importlib.util.spec_from_file_location('colmap_model', reader_path)
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    model = source / 'merge_dslr_iphone/colmap/sparse_render_rgb'
    cameras = reader.read_cameras_binary(model / 'cameras.bin')
    images = {shot.name: shot for shot in reader.read_images_binary(model / 'images.bin').values()}
    manifest = json.loads((manifest_path or source / 'subset.json').read_bytes())
    holdout = set(manifest.get('held', manifest['frames'][3::4]))
    frames = []
    for key in manifest['frames']:
        photo = manifest['rgb'][key]
        shot = images[photo.split('/images/', 1)[1]]
        camera = cameras[shot.camera_id]
        if camera.model != 'OPENCV':
            raise ValueError(f'Unexpected camera model {camera.model}')
        with Image.open(source / manifest['depth'][key]) as image:
            if image.size != (camera.width, camera.height):
                raise ValueError(f'Depth size and calibration disagree in {key}')
            depth = np.asarray(image, dtype=np.float32)[::depth_stride, ::depth_stride] * .001
        frames.append((key, source / photo, camera, shot, shot.qvec2rotmat(), depth, key in holdout))
    if include_poses:
        iphone = [images[name] for name in sorted(images) if name.startswith('iphone/')]
        return frames, iphone
    return frames


def horizontal_depth_samples(depth, x, y, z, pixel_x, pixel_y, step_x, step_y, camera_up):
    """Find locally upward-facing depth samples away from depth discontinuities."""
    inside = (pixel_x > 0) & (pixel_y > 0) & (pixel_x < depth.shape[1]-1) & (pixel_y < depth.shape[0]-1)
    selected = np.flatnonzero(inside)
    u, v = pixel_x[selected], pixel_y[selected]
    left, right = depth[v, u-1], depth[v, u+1]
    top, bottom = depth[v-1, u], depth[v+1, u]
    neighbors = np.stack((left, right, top, bottom))
    continuous = ((neighbors > .1) & (abs(neighbors-z[selected]) < .035)).all(axis=0)
    dx, dy = right-left, bottom-top
    tx = np.column_stack((x[selected]*dx + step_x*(right+left), y[selected]*dx, dx))
    ty = np.column_stack((x[selected]*dy, y[selected]*dy + step_y*(bottom+top), dy))
    normal = np.cross(tx, ty)
    # Camera +z is forward and +y down. Negating the cross product points
    # normals into the observed half-space, so undersides do not vote.
    horizontal = np.zeros(len(z), dtype=bool)
    horizontal[selected] = continuous & (-normal @ camera_up > .85*np.linalg.norm(normal, axis=1))
    return horizontal


def samples(frame, masks, *, world_up=None):
    key, photo, camera, shot, rotation, depth, _ = frame
    fx, fy, cx, cy, k1, k2, p1, p2 = camera.params
    stride = camera.width / depth.shape[1]
    mask_y, mask_x = np.nonzero((depth > .1) & (depth < 5.))
    z = depth[mask_y, mask_x]
    x = (stride * mask_x + .5 - cx) / fx
    y = (stride * mask_y + .5 - cy) / fy
    points = (np.column_stack((x*z, y*z, z)) - shot.tvec) @ rotation
    # Depth was rendered through the undistorted pinhole. RGB and the masks
    # are in the original camera image, so map samples through its distortion.
    radius = x*x + y*y
    scale = 1. + k1 * radius + k2 * radius**2
    u = fx * (x * scale + 2*p1*x*y + p2*(radius + 2*x*x)) + cx
    v = fy * (y * scale + p1*(radius + 2*y*y) + 2*p2*x*y) + cy
    image = Image.open(photo).convert('RGB')
    image.thumbnail((960, 960))
    u = (u * image.width / camera.width).astype(int)
    v = (v * image.height / camera.height).astype(int)
    valid = (0 <= u) & (u < image.width) & (0 <= v) & (v < image.height)
    u, v = u[valid], v[valid]
    with np.load(masks / f'{key}.npz') as detections:
        membership = [(category, score, mask[v, u]) for category, score, mask in
                      zip(detections['categories'], detections['scores'], detections['masks'])]
    result = points[valid], np.asarray(image)[v, u], membership
    if world_up is None:
        return result
    horizontal = horizontal_depth_samples(depth, x, y, z, mask_x, mask_y, stride/fx, stride/fy, rotation @ world_up)
    return (*result, horizontal[valid])


def associate(voxel_indices, observations, count):
    tracks = []
    for indices, frame in zip(voxel_indices, observations):
        used = set()
        for category, score, mask in frame:
            support = np.unique(indices[mask])
            if len(support) < 18:
                continue
            best, best_overlap = None, .18
            for i, track in enumerate(tracks):
                if track['category'] != category or i in used:
                    continue
                overlap = np.intersect1d(track['support'], support, assume_unique=True).size
                fraction = overlap / min(len(track['support']), len(support))
                if overlap >= 18 and fraction > best_overlap:
                    best, best_overlap = i, fraction
            if best is None:
                best = len(tracks)
                tracks.append(dict(category=category, support=support, weight=np.zeros(count), views=np.zeros(count, 'u1')))
            used.add(best)
            track = tracks[best]
            track['support'] = np.union1d(track['support'], support)
            track['weight'][support] += score
            track['views'][support] += 1
    if not tracks:
        return np.full(count, -1), tracks
    weights = np.stack([np.where(t['views'] >= 2, t['weight'], 0.) for t in tracks])
    best = weights.argmax(axis=0)
    vote = weights[best, np.arange(count)]
    weights[best, np.arange(count)] = 0
    best[(vote <= 0) | (vote < 1.25 * weights.max(axis=0))] = -1
    return best, tracks


def upright_gaps(cells, palette, group, existing):
    occupied = set(map(tuple, cells[group]))
    result = {}
    for x, y, z in occupied:
        if (x, y-1, z) not in occupied or (x, y+1, z) in occupied:
            continue
        for gap in range(1, 5):
            end = (x, y+gap+1, z)
            if end not in occupied:
                continue
            start = (x, y, z)
            if (x, y+gap+2, z) in occupied and np.linalg.norm(palette[start]-palette[end]) <= .22:
                for step in range(1, gap+1):
                    key = (x, y+step, z)
                    if key not in existing:
                        alpha = step / (gap+1)
                        result[key] = (1-alpha)*palette[start] + alpha*palette[end]
            break
    return result


def visibility(positions, frames, tolerance):
    seen_empty = np.zeros(len(positions), int)
    seen_surface = seen_empty.copy()
    for _, _, camera, shot, rotation, depth, _ in frames:
        fx, fy, cx, cy = camera.params[:4]
        stride = camera.width / depth.shape[1]
        camera_points = positions @ rotation.T + shot.tvec
        z = camera_points[:, 2]
        front = np.flatnonzero(z > .1)
        u = np.rint((camera_points[front, 0] * fx / z[front] + cx - .5)/stride).astype(int)
        v = np.rint((camera_points[front, 1] * fy / z[front] + cy - .5)/stride).astype(int)
        inside = (u > 0) & (v > 0) & (u < depth.shape[1]-1) & (v < depth.shape[0]-1)
        u, v, which = u[inside], v[inside], front[inside]
        around = np.stack([depth[v+dy, u+dx] for dx,dy in [(0,0),(-1,0),(1,0),(0,-1),(0,1)]])
        seen_empty[which] += (around > z[which] + tolerance).all(axis=0)
        seen_surface[which] += np.abs(around[0] - z[which]) <= tolerance
    return seen_empty, seen_surface


def run(source, masks, reader, output):
    frames = read_frames(source, reader)
    training = [frame for frame in frames if not frame[-1]]
    held = [frame for frame in frames if frame[-1]]
    xyz, rgb, observations = map(list, zip(*(samples(frame, masks) for frame in training)))
    points = np.concatenate(xyz)
    size = .025
    rotation, _ = estimate_room_grid(points, size, [0, 0, 1])
    grid_points = points @ rotation
    origin = np.floor(grid_points.min(axis=0) / size) * size
    cells, index, counts = np.unique(np.floor((grid_points-origin)/size).astype(int), axis=0,
                                     return_inverse=True, return_counts=True)
    color = np.column_stack([np.bincount(index, channel) / counts for channel in np.concatenate(rgb).T]) / 255
    index_by_frame = np.split(index, np.cumsum([len(frame) for frame in xyz])[:-1])
    ids, tracks = associate(index_by_frame, observations, len(cells))
    evidence = np.ones(len(cells), bool)
    empty = np.empty((0, 3), int)
    base_cells, base_rgb = bridge_panel_gaps(cells, color, evidence, empty)
    proposals = {}
    vertical = set()
    existing = set(map(tuple, cells))
    palette = dict(zip(map(tuple, cells), color))
    track_report = []
    for i, track in enumerate(tracks):
        group = ids == i
        if group.sum() < 18:
            continue
        track_report.append({'id': i, 'category': str(track['category']), 'voxels': int(group.sum()),
                             'center_m': ((origin + size*(cells[group].mean(axis=0)+.5)) @ rotation.T).tolist()})
        if track['category'] not in {'desk', 'bookcase'}:
            continue
        bridged, colors = bridge_panel_gaps(cells, color, group, empty, widths=(1,2,3,4))
        linear = upright_gaps(cells, palette, group, existing)
        vertical.update((i, key) for key in linear)
        for key, rgb in list(zip(map(tuple, bridged), colors)) + list(linear.items()):
            proposals.setdefault(key, {})[i] = rgb
    clean = {key: next(iter(votes.items())) for key, votes in proposals.items() if len(votes) == 1}
    trial = np.array(list(clean), int).reshape(-1,3)
    to_world = lambda c: (origin + size*(c+.5)) @ rotation.T
    open_train, surface_train = visibility(to_world(trial), training, .036)
    accepted = (open_train == 0) | ((open_train == 1) & (surface_train >= 2))
    repaired = trial[accepted]
    repaired_rgb = np.array([clean[tuple(cell)][1] for cell in repaired]).reshape(-1,3)

    ref_mesh = o3d.io.read_triangle_mesh(str(source/'scans/mesh_aligned_0.05.ply'))
    reference = o3d.t.geometry.RaycastingScene()
    reference.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(ref_mesh))

    def evaluate(candidate):
        if not len(candidate):
            return {'added': 0, 'near_reference': 0, 'seen_empty': 0, 'seen_surface': 0}
        world = to_world(candidate)
        open_hold, surface_hold = visibility(world, held, .036)
        distance = reference.compute_distance(o3d.core.Tensor(world.astype('f4'))).numpy()
        return {'added': len(candidate), 'near_reference': int((distance <= .03).sum()),
                'seen_empty': int(((open_hold > 0) & (surface_hold == 0)).sum()),
                'seen_surface': int((surface_hold > 0).sum())}

    report = dict(frames=len(training), held=len(held), tagged=int((ids >= 0).sum()), observed=len(cells),
                  proposals=len(trial), vetoed=int((~accepted).sum()), tracks=track_report,
                  geometry=evaluate(base_cells), tagged_repair=evaluate(repaired))
    target_ids = [t['id'] for t in track_report if t['category'] in {'desk', 'bookcase'}]
    target_cells = cells[np.isin(ids, target_ids)]
    if len(target_cells):
        distance, _ = cKDTree(target_cells).query(base_cells)
        report['geometry_near_tags'] = evaluate(base_cells[distance <= 2.])
    report['shared_proposals'] = len(set(map(tuple, repaired)) & set(map(tuple, base_cells)))
    for track in track_report:
        part = [cell for cell in repaired if clean[tuple(cell)][0] == track['id']]
        track['repair'] = evaluate(np.asarray(part).reshape(-1, 3))
        track['repair']['vertical_candidates'] = sum((track['id'], tuple(cell)) in vertical for cell in part)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')

    _, _, _, shot, r, _, _ = training[0]
    eye = -shot.tvec @ r
    view = {'position': eye.tolist(), 'target': (eye + r[2]).tolist(), 'up': rotation[:,1].tolist()}
    lines = np.array([[-shot.tvec @ r, -shot.tvec @ r + .13*r[2]] for _,_,_,shot,r,_,_ in training])
    lines.astype('<f4').tofile(output/'cameras.bin')
    np.tile([64,116,191], (lines.size//3,1)).astype('u1').tofile(output/'camera-colors.bin')

    def export(name, base, added, added_rgb, description):
        grid = np.concatenate((cells, added))
        mesh = exposed_voxel_surface(grid, np.concatenate((base, added_rgb)), origin, size)
        mesh.rotate(rotation, center=(0,0,0))
        folder = output / name
        write_surface_assets(mesh, output, folder)
        meta = dict(points=len(mesh.vertices), triangles=len(mesh.triangles), voxel_count=len(grid),
                    capture_view=view, display_up=view['up'], start_at_capture=True, surface_note=description,
                    detail_repair_centers=to_world(added).tolist())
        (folder/'viewer.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')

    export('geometry', color, base_cells, base_rgb, '같은 공식 프레임의 관측 복셀을 만들고 짧은 틈을 형상만으로 보간했습니다.')
    export('tagged', color, repaired, repaired_rgb, '같은 물체의 관측 조각을 연결한 후보입니다. 추정 복셀을 따로 표시할 수 있습니다.')
    palette = np.array([hsv_to_rgb((.09 + .618034*i) % 1., .62, .91) for i in range(len(tracks))]).reshape(-1,3)
    tint = color.copy()
    furniture = [i for i, track in enumerate(tracks) if track['category'] in {'desk', 'bookcase', 'chair'}]
    marked = np.isin(ids, furniture)
    tint[marked] = .25*color[marked] + .75*palette[ids[marked]]
    added_tint = np.array([palette[clean[tuple(c)][0]] for c in repaired]).reshape(-1,3)
    export('labels', tint, repaired, added_tint, '여러 사진에서 일치한 물체마다 색을 지정했습니다. 같은 격자에서 복원 결과와 비교할 수 있습니다.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'masks', 'colmap_reader', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.source, args.masks, args.colmap_reader, args.output)
