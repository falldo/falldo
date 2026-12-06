"""Use registered RGB-D furniture observations to patch an existing voxel room."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree

from tools.geometry.comparison_geometry import similarity_from_centers
from tools.geometry.furniture_completion import (attached_observations, bounded_shape_completion, propagate_labels,
                                  supported_chain_caps, supported_floor_contacts, supported_vertical_chains)
from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.objects.scan_furniture_voxels import associate, read_frames, samples, visibility
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def frustum_poses(path):
    """Read the five vertices of each DA3 frustum from its exported 15 line segments."""
    frusta = np.fromfile(path, '<f4').reshape(-1, 30, 3)
    centers, directions = [], []
    for lines in frusta:
        corners = np.unique(lines, axis=0)
        if len(corners) != 5:
            raise ValueError('Expected five unique vertices per DA3 camera frustum')
        fits = []
        for i in range(5):
            face = np.delete(corners, i, axis=0)
            _, singular, basis = np.linalg.svd(face - face.mean(axis=0))
            fits.append((singular[-1], basis[-1]))
        apex = int(np.argmin([error for error, _ in fits]))
        normal = fits[apex][1]
        centers.append(corners[apex])
        directions.append(normal * np.sign(normal @ (corners.mean(axis=0) - corners[apex])))
    return np.array(centers), np.array(directions)


def register(base, shots, voxel_size):
    centers, forward = frustum_poses(base / 'cameras.bin')
    rotations = np.array([shot.qvec2rotmat() for shot in shots])
    source = np.array([-shot.tvec @ rotation for shot, rotation in zip(shots, rotations)])
    stride = round((len(source) - 1) / (len(centers) - 1))
    if stride < 1 or len(centers) < 10:
        raise ValueError('Insufficient paired camera poses')
    selected = np.arange(len(centers)) * stride
    held = np.arange(len(selected)) % 5 == 2
    fits = []
    for offset in range(min(stride, len(source) - selected[-1])):
        index = selected + offset
        for reverse in (False, True):
            xyz, directions = (centers[::-1], forward[::-1]) if reverse else (centers, forward)
            scale, rotation, shift, residual, _ = similarity_from_centers(source[index[~held]], xyz[~held])
            angles = np.rad2deg(np.arccos(np.clip(((rotations[index[~held], 2] @ rotation.T) * directions[~held]).sum(axis=1), -1, 1)))
            score = np.median(residual) / voxel_size + np.median(angles) / 5.
            fits.append((score, scale, rotation, shift, xyz, directions, index, reverse))
    if not fits:
        raise ValueError('No constant-interval camera pairing fits these inputs')
    _, scale, rotation, shift, xyz, directions, index, reverse = min(fits, key=lambda fit: fit[0])
    dist = np.linalg.norm(scale * source[index[held]] @ rotation.T + shift - xyz[held], axis=1)
    angle = np.rad2deg(np.arccos(np.clip(((rotations[index[held], 2] @ rotation.T) * directions[held]).sum(axis=1), -1, 1)))
    stats = dict(stride=stride, offset=int(index[0]), reversed_order=reverse, scale=scale, fit=int((~held).sum()),
                 held=int(held.sum()), median_mapped_error=float(np.median(dist)),
                 p90_mapped_error=float(np.quantile(dist, .9)), p90_angle=float(np.quantile(angle, .9)))
    if stats['p90_mapped_error'] > .8 * voxel_size or stats['p90_angle'] > 2.:
        raise ValueError(f'Holdout camera alignment exceeded the repair tolerance: {stats}')
    return scale, rotation, shift, stats


def existing_room(base, meta):
    vertices = np.fromfile(base / 'points.bin', '<f4').reshape(-1, 4, 3)
    colors = np.fromfile(base / 'colors.bin', 'u1').reshape(-1, 4, 3)
    rotation = np.asarray(meta['voxel_grid_to_world_rotation'])
    origin = np.asarray(meta['voxel_grid_origin'])
    size = meta['voxel_size_in_source_units']
    lattice = (vertices - origin) @ rotation / size
    if np.max(np.abs(lattice - lattice.round())) > 1e-4:
        raise ValueError('Baseline must be a single voxel grid')
    lattice = lattice.round().astype(int)
    normals = np.cross(lattice[:, 1] - lattice[:, 0], lattice[:, 2] - lattice[:, 0])
    lower = lattice.min(axis=1)
    owners = lower - normals.clip(0, 1)
    neighbors = owners + normals
    runs = {}
    for x, y, z in lower[normals[:, 0] != 0]:
        runs.setdefault((y, z), []).append(x)
    occupied = set()
    for (y, z), xs in runs.items():
        xs.sort()
        if len(xs) % 2:
            raise ValueError('Unclosed voxel row in baseline')
        for left, right in zip(xs[::2], xs[1::2]):
            occupied.update((x, y, z) for x in range(left, right))
    if len(occupied) != meta['voxel_count'] or any(tuple(c) not in occupied for c in owners):
        raise ValueError('Baseline surface does not match its recorded voxel count')
    return vertices, colors, neighbors, occupied


def supported_patches(cells, measured, anchors):
    """Keep observed patches attached to the matching surface in the base room."""
    lower = cells.min(axis=0) - 1
    grid = cells - lower
    shape = tuple(grid.max(axis=0) + 2)
    patch = np.zeros(shape, bool)
    patch[tuple(grid[measured].T)] = True
    label, _ = ndimage.label(patch)
    attached = np.zeros(shape, bool)
    attached[tuple(grid[anchors].T)] = True
    contact = patch & ndimage.binary_dilation(attached)
    supported = np.bincount(label[contact], minlength=label.max() + 1) >= 2
    supported[0] = False
    return supported[label[tuple(grid.T)]]


def check_held_views(base_mesh, updated_mesh, frames, to_base, scale, size, centers, *, lost_faces=None):
    scenes = []
    for mesh in (base_mesh, updated_mesh):
        scene = o3d.t.geometry.RaycastingScene()
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        scenes.append(scene)
    covered = np.zeros(len(centers), bool)
    totals = dict(previous=0, proposed=0, improved=0, regressed=0, empty_conflicts=0, tested=0)
    rotation = (to_base(np.eye(3)) - to_base(np.zeros(3))) / scale
    for _, _, camera, shot, pose, depth, _ in frames:
        source_centers = (centers - to_base(np.zeros(3))) @ rotation.T / scale
        camera_centers = source_centers @ pose.T + shot.tvec
        cx, cy, cz = camera_centers.T
        fx, fy, x0, y0 = camera.params[:4]
        stride = camera.width / depth.shape[1]
        in_view = np.flatnonzero(cz > .1)
        u = np.rint((fx * cx[in_view] / cz[in_view] + x0 - .5) / stride).astype(int)
        v = np.rint((fy * cy[in_view] / cz[in_view] + y0 - .5) / stride).astype(int)
        valid = (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
        u, v, which = u[valid], v[valid], in_view[valid]
        if not len(u):
            continue
        measured = depth[v, u] * scale
        visible = (measured > .1) & (np.abs(measured - cz[which] * scale) <= 1.25 * size)
        covered[which[visible]] = True
        pixels = np.unique(np.vstack([np.column_stack((u+dx, v+dy)) for dx in (-1,0,1) for dy in (-1,0,1)]), axis=0)
        x, y = pixels.T
        keep = (x >= 0) & (y >= 0) & (x < depth.shape[1]) & (y < depth.shape[0])
        x, y = x[keep], y[keep]
        measured = depth[y, x] * scale
        direction = np.column_stack(((stride*x+.5-x0)/fx, (stride*y+.5-y0)/fy, np.ones(len(x)))) @ pose @ rotation
        eye = to_base(-shot.tvec @ pose)
        rays = o3d.core.Tensor(np.column_stack((np.broadcast_to(eye, direction.shape), direction)).astype('f4'))
        intersections = [scene.cast_rays(rays) for scene in scenes]
        hits = [hit['t_hit'].numpy() for hit in intersections]
        valid = measured > .1
        old, new = [valid & (np.abs(distance-measured) <= 1.5 * size) for distance in hits]
        totals['tested'] += int(valid.sum())
        totals['previous'] += int(old.sum())
        totals['proposed'] += int(new.sum())
        totals['improved'] += int((new & ~old).sum())
        totals['regressed'] += int((old & ~new).sum())
        if lost_faces is not None:
            lost_faces.update(map(int, intersections[0]['primitive_ids'].numpy()[old & ~new]//2))
        totals['empty_conflicts'] += int((valid & (hits[1] < measured-1.5*size) & (hits[1]+.5*size < hits[0])).sum())
    totals['confirmed_centers'] = int(covered.sum())
    return totals


def make_mesh(faces, colors):
    count = len(faces)
    triangle = (np.arange(count)[:, None, None] * 4 + [[0, 1, 2], [0, 2, 3]]).reshape(-1, 3)
    mesh = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(faces.reshape(-1, 3)),
                                    o3d.utility.Vector3iVector(triangle))
    mesh.vertex_colors = o3d.utility.Vector3dVector(colors.reshape(-1, 3) / 255.)
    return mesh


def merge_with_room(vertices, colors, adjacent, occupied, added, palette, origin, basis, size):
    """Retain existing voxel geometry and hide only faces covered by new neighbors."""
    additions = set(map(tuple, added))
    keep = np.fromiter((tuple(cell) not in additions for cell in adjacent), dtype=bool, count=len(adjacent))
    new_mesh = exposed_voxel_surface(added, palette, np.zeros(3), 1.)
    faces = np.asarray(new_mesh.vertices).reshape(-1, 4, 3)
    normals = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]).astype(int)
    neighbors = faces.min(axis=1).astype(int) + normals.clip(-1, 0)
    visible = np.fromiter((tuple(cell) not in occupied for cell in neighbors), dtype=bool, count=len(neighbors))
    mapped = origin + (faces[visible] * size) @ basis.T
    rgb = np.rint(np.asarray(new_mesh.vertex_colors).reshape(-1, 4, 3)[visible] * 255).astype('u1')
    mesh = make_mesh(np.concatenate((vertices[keep], mapped)), np.concatenate((colors[keep], rgb)))
    return mesh, int((~keep).sum())


def repair_face_support(before, centers, frames, scale, rotation, shift, basis, size, *, edge_aware=False):
    """Reject cubes whose visible faces cross confidently observed empty space."""
    template = exposed_voxel_surface(np.zeros((1, 3), int), np.ones((1, 3)), np.zeros(3), 1.)
    relative_faces = ((np.asarray(template.vertices).reshape(6, 4, 3) - .5) * size) @ basis.T
    cube_faces = centers[:, None, None] + relative_faces
    candidate = make_mesh(cube_faces.reshape(-1, 4, 3), np.zeros((6*len(centers), 4, 3)))
    scenes = [o3d.t.geometry.RaycastingScene(), o3d.t.geometry.RaycastingScene()]
    for scene, mesh in zip(scenes, (before, candidate)):
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    vertices = (cube_faces.reshape(len(centers), -1, 3) - shift) @ rotation / scale
    support = np.zeros(len(centers), int)
    conflicts = np.zeros(len(centers), int)
    tolerance = size * 1.25
    for _, _, camera, shot, pose, depth, _ in frames:
        fx, fy, x0, y0 = camera.params[:4]
        stride = camera.width / depth.shape[1]
        xyz = vertices @ pose.T + shot.tvec
        xyz = xyz[(xyz[..., 2] > .1).all(axis=1)]
        if not len(xyz):
            continue
        projected = (xyz[..., :2] / xyz[..., 2:] * [fx, fy] + [x0-.5, y0-.5]) / stride
        limit = np.array(depth.shape[::-1])
        lower = np.clip(np.floor(projected.min(axis=1)).astype(int), 0, limit)
        upper = np.clip(np.ceil(projected.max(axis=1)).astype(int)+1, 0, limit)
        pixels = np.zeros(depth.shape, bool)
        for (u0, v0), (u1, v1) in zip(lower, upper):
            pixels[v0:v1, u0:u1] = True
        v, u = np.nonzero(pixels & (depth > .1))
        if not len(u):
            continue
        eye = scale * (-shot.tvec @ pose) @ rotation.T + shift
        direction = np.column_stack(((stride*u+.5-x0)/fx, (stride*v+.5-y0)/fy, np.ones(len(u)))) @ pose @ rotation.T
        rays = np.column_stack((np.broadcast_to(eye, direction.shape), direction)).astype('f4')
        base_distance = scenes[0].cast_rays(o3d.core.Tensor(rays))['t_hit'].numpy()
        hits = scenes[1].cast_rays(o3d.core.Tensor(rays))
        proposed = hits['t_hit'].numpy()
        observed = depth[v, u] * scale
        nearer = proposed + .25 * size < base_distance
        owners = hits['primitive_ids'].numpy() // 12
        gains = nearer & (np.abs(proposed - observed) <= tolerance) & (np.abs(base_distance - observed) > tolerance)
        blocks = nearer & (proposed < observed - tolerance)
        support[np.unique(owners[gains])] += 1
        if edge_aware:
            pixel_count = np.bincount(owners[nearer], minlength=len(centers))
            bad_count = np.bincount(owners[blocks], minlength=len(centers))
            conflicts += (bad_count >= 2) & (bad_count > .35 * pixel_count)
        else:
            conflicts[np.unique(owners[blocks])] += 1
    return support, conflicts


def trial(base, source, masks, reader, output, *, complete_parts=False, extend_occluded=False,
          support_chains=False, floor_contacts=False):
    metadata = json.loads((base / 'viewer.json').read_bytes())
    vertices, colors, adjacent, occupied = existing_room(base, metadata)
    origin = np.asarray(metadata['voxel_grid_origin'])
    basis = np.asarray(metadata['voxel_grid_to_world_rotation'])
    size = metadata['voxel_size_in_source_units']
    frames, shots = read_frames(source, reader, include_poses=True, depth_stride=2 if complete_parts else 4)
    training = [frame for frame in frames if not frame[-1]]
    held = [frame for frame in frames if frame[-1]]
    scale, rotation, shift, alignment = register(base, shots, size)
    print(json.dumps({'alignment': alignment}), flush=True)

    def to_base(x):
        return scale * np.asarray(x) @ rotation.T + shift

    def cell_centers(c):
        return origin + ((c + .5) * size) @ basis.T

    samples_by_frame = [samples(frame, masks) for frame in training]
    points = np.concatenate([to_base(points) for points, _, _ in samples_by_frame])
    rgb = np.concatenate([rgb for _, rgb, _ in samples_by_frame])
    cells, indices, counts = np.unique(np.floor((points-origin) @ basis / size).astype(int), axis=0,
                                       return_inverse=True, return_counts=True)
    frame_indices = np.split(indices, np.cumsum([len(points) for points, _, _ in samples_by_frame])[:-1])
    labels, tracks = associate(frame_indices, [tags for _, _, tags in samples_by_frame], len(cells))
    palette = np.column_stack([np.bincount(indices, channel) / counts for channel in rgb.T]) / 255.
    is_occupied = np.fromiter((tuple(cell) in occupied for cell in cells), dtype=bool, count=len(cells))
    centers = cell_centers(cells)
    structural = np.zeros(len(cells), bool)
    planes = metadata['room_grid_planes']
    horizontal = [p for p in planes if abs(np.asarray(p['normal']) @ basis[:, 1]) > .9]
    floor = min(horizontal, key=lambda plane: np.asarray(plane['center']) @ basis[:, 1])
    ceiling = max(horizontal, key=lambda plane: np.asarray(plane['center']) @ basis[:, 1])
    floor_level = int(np.floor((np.asarray(floor['center']) - origin) @ basis[:,1] / size))
    for plane in planes:
        normal = np.asarray(plane['normal'])
        if abs(normal @ basis[:, 1]) > .9 and plane not in (floor, ceiling):
            continue
        if complete_parts and plane is floor:
            structural |= cells[:,1] <= floor_level
        else:
            structural |= np.abs((centers - plane['center']) @ normal) < 1.75 * size

    if complete_parts:
        views = np.zeros(len(cells), dtype=int)
        for frame in frame_indices:
            views[np.unique(frame)] += 1
        labels = propagate_labels(cells, palette, labels, (views >= 2) & ~structural)
    candidate = np.flatnonzero((labels >= 0) & ~structural & ~is_occupied)
    model_centers = (centers[candidate] - shift) @ rotation / scale
    empty, present = visibility(model_centers, training, 1.25 * size / scale)
    supported = np.zeros(len(cells), bool)
    supported[candidate] = (present >= 2) & (empty == 0)
    add = np.zeros(len(cells), bool)
    active = {'desk', 'chair'} if complete_parts else {'desk', 'bookcase'}
    for i, track in enumerate(tracks):
        if track['category'] not in active:
            continue
        members = np.flatnonzero((labels == i) & ~structural)
        if len(members) < 18:
            continue
        if complete_parts:
            missing = attached_observations(cells[members], supported[members], occupied, floor_level)
        else:
            missing = supported_patches(cells[members], supported[members], is_occupied[members])
        add[members[missing]] = True

    before = make_mesh(vertices, colors)
    proposed_count = int(add.sum())
    for _ in range(0 if support_chains else 2):
        if not add.any():
            break
        gains, blocks = repair_face_support(before, centers[add], training, scale, rotation, shift, basis, size,
                                            edge_aware=complete_parts)
        remove = (gains == 0) | (blocks > 0)
        if not remove.any():
            break
        add[np.flatnonzero(add)[remove]] = False
    added = cells[add]
    added_rgb = palette[add]
    instance = labels[add]
    inferred = np.empty((0,3), int)
    if support_chains:
        chain_cells = {}
        measured_cells = set()
        ambiguous = set()
        for i, track in enumerate(tracks):
            if track['category'] not in active:
                continue
            members = (labels == i) & ~structural
            measured = set(map(tuple, cells[members & supported]))
            anchors = set(map(tuple, cells[members & is_occupied]))
            accepted = set()
            for chain in supported_vertical_chains(measured, anchors, occupied, floor_level):
                points = cell_centers(np.array(chain))
                open_views, _ = visibility((points-shift) @ rotation / scale, training, 1.25*size/scale)
                if open_views.any():
                    continue
                accepted.update(chain)
            columns = {(x,z) for x,_,z in accepted}
            for column in columns:
                for cap in supported_chain_caps(column, measured, anchors, occupied | accepted):
                    points = cell_centers(np.array(cap))
                    open_views, _ = visibility((points-shift) @ rotation / scale, training, 1.25*size/scale)
                    if not open_views.any():
                        accepted.update(cap)
            if floor_contacts:
                accepted.update(supported_floor_contacts(measured, occupied, floor_level))
            for key in accepted:
                if key in chain_cells and chain_cells[key] != i:
                    ambiguous.add(key)
                chain_cells[key] = i
                if key in measured:
                    measured_cells.add(key)
        ordered = sorted(chain_cells.keys() - ambiguous)
        inferred = np.array([key for key in ordered if key not in measured_cells], int).reshape(-1,3)
        added = np.asarray(ordered, int).reshape(-1,3)
        instance = np.array([chain_cells[key] for key in ordered])
        added_rgb = np.zeros((len(added),3))
        for i in np.unique(instance):
            members = np.flatnonzero(labels == i)
            _, nearest = cKDTree(cells[members]).query(added[instance == i])
            added_rgb[instance == i] = palette[members[nearest]]
    if extend_occluded:
        predicted = {}
        ambiguous = set()
        current = occupied | set(map(tuple, added))
        for i, track in enumerate(tracks):
            if track['category'] not in active:
                continue
            evidence = (labels == i) & (is_occupied | add) & ~structural
            if evidence.sum() < 20:
                continue
            proposed = sorted(bounded_shape_completion(cells[evidence], current, floor_level))
            if not proposed:
                continue
            distance, nearby = cKDTree(cells[evidence]).query(proposed)
            for cell, radius, rgb_value in zip(proposed, distance, palette[evidence][nearby]):
                if radius > 2.1:
                    continue
                if cell in predicted:
                    ambiguous.add(cell)
                predicted[cell] = (i, rgb_value)
        inferred = np.array([cell for cell in predicted if cell not in ambiguous]).reshape(-1,3)
        if len(inferred):
            world = cell_centers(inferred)
            empty, _ = visibility((world - shift) @ rotation / scale, training, size / scale)
            _, blocks = repair_face_support(before, world, training, scale, rotation, shift, basis, size)
            inferred = inferred[(empty == 0) & (blocks == 0)]
            if len(inferred):
                instance = np.r_[instance, [predicted[tuple(cell)][0] for cell in inferred]]
                added_rgb = np.concatenate((added_rgb, [predicted[tuple(cell)][1] for cell in inferred]))
                added = np.concatenate((added, inferred))
    counts_by_track = [dict(id=i, category=str(track['category']), cells=int((instance == i).sum()))
                       for i, track in enumerate(tracks) if (instance == i).any()]
    metadata['localized_furniture_trial'] = dict(alignment=alignment, raw_candidates=proposed_count, added=len(added),
                                                 inferred=len(inferred), tracks=counts_by_track)
    output.mkdir(parents=True, exist_ok=False)
    report = output/'report.json'
    if not len(added):
        report.write_text(json.dumps(metadata['localized_furniture_trial'], indent=2), encoding='utf-8')
        return

    after, buried = merge_with_room(vertices, colors, adjacent, occupied, added, added_rgb, origin, basis, size)
    scores = check_held_views(before, after, held, to_base, scale, size, cell_centers(added))
    for record in counts_by_track:
        record['held_view_evaluation'] = check_held_views(before, after, held, to_base, scale, size,
                                                         cell_centers(added[instance == record['id']]))
    summary = metadata['localized_furniture_trial']
    summary.update(scores=scores, buried_faces=buried, original_cells_preserved=len(occupied))
    report.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    metadata.update(points=len(after.vertices), triangles=len(after.triangles), voxel_count=len(occupied)+len(added),
                    detail_repair_centers=cell_centers(added).tolist(),
                    part_completion_inferred_centers=cell_centers(inferred).tolist(),
                    surface_note='실내 v17의 격자와 색 위에 등록된 사진·깊이에서 같은 가구로 확인된 면 조각을 덧붙였습니다.')
    write_surface_assets(after, base, output/'candidate')
    (output/'candidate/viewer.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'source', 'masks', 'colmap_reader', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--complete-parts', action='store_true')
    parser.add_argument('--extend-occluded', action='store_true')
    parser.add_argument('--support-chains', action='store_true')
    parser.add_argument('--floor-contacts', action='store_true', help='Evaluate additional observed foot contact proposals')
    args = parser.parse_args()
    if (args.extend_occluded or args.support_chains) and not args.complete_parts:
        parser.error('Part completion requires --complete-parts')
    if args.extend_occluded and args.support_chains:
        parser.error('Choose one completion candidate type')
    if args.floor_contacts and not args.support_chains:
        parser.error('--floor-contacts requires --support-chains')
    trial(args.base, args.source, args.masks, args.colmap_reader, args.output,
          complete_parts=args.complete_parts, extend_occluded=args.extend_occluded,
          support_chains=args.support_chains, floor_contacts=args.floor_contacts)
