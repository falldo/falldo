"""Assign photographed instances to visible mesh faces using agreement across views."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def prepare(workspace, images, output, sequences):
    import pycolmap
    from tools.experiments.photo_mvs_review import save_view

    models = [pycolmap.Reconstruction(path) for path in (workspace / 'sparse').iterdir() if path.is_dir()]
    model = max(models, key=lambda candidate: candidate.num_reg_images())
    output.mkdir(parents=True, exist_ok=False)
    for sequence in sequences:
        name = f'{sequence:04d}.jpg'
        image = model.find_image_with_name(name)
        if image is None or not image.has_pose:
            raise ValueError(f'{name} is not registered in the selected COLMAP model')
        save_view(output, name, images / name, image.camera, image.cam_from_world(), -90)


def observed_faces(scene, output, tracking, sequence, ids):
    import open3d as o3d

    with np.load(output / f'view-{sequence:04d}.jpg.npz') as view:
        photo = view['rgb']
        rays = view['rays']
        turn = int(view['turn'])
    hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)
    visible = np.isfinite(hit['t_hit'].numpy())
    faces = np.where(visible, hit['primitive_ids'].numpy().astype(int), -1)
    size = (photo.shape[1], photo.shape[0])
    masks = []
    for instance in ids:
        with Image.open(tracking / f'{sequence:04d}-id{instance}.png') as image:
            mask = image.convert('L').resize(size, Image.Resampling.NEAREST)
        masks.append(np.asarray(mask).ravel() > 0)
    return photo, turn, faces, np.asarray(masks)


def assign_faces(views, triangle_count, ids):
    positives = np.zeros((len(ids), triangle_count), dtype=int)
    for _, _, faces, masks in views:
        visible = faces >= 0
        hits = np.bincount(faces[visible], minlength=triangle_count)
        unique_mask = masks.sum(axis=0) == 1
        for index, mask in enumerate(masks):
            votes = np.bincount(faces[visible & mask & unique_mask], minlength=triangle_count)
            positives[index] += (votes >= 2) & (votes >= .60 * hits)
    chosen = (positives >= 2) & ((positives > 0).sum(axis=0) == 1)
    return np.asarray(ids) @ chosen


def assign_visible_samples(mesh, scene, output, tracking, train, ids):
    import open3d as o3d

    samples = np.asarray(mesh.vertices)[np.asarray(mesh.triangles)].mean(axis=1)
    votes = np.zeros((len(ids), len(samples)), dtype=np.int32)
    for sequence in train:
        with np.load(output / f'view-{sequence:04d}.jpg.npz') as view:
            if str(view['camera_model']) != 'SIMPLE_RADIAL':
                raise ValueError('Visible face sampling requires a SIMPLE_RADIAL COLMAP camera')
            focal, cx, cy, radial = view['camera_params']
            rotation, offset, image_scale = view['rotation'], view['translation'], float(view['image_scale'])
            height, width = view['rgb'].shape[:2]
        camera_xyz = samples @ rotation.T + offset
        depths = camera_xyz[:, 2]
        xy = camera_xyz[:, :2] / np.where(depths > 0, depths, 1)[:, None]
        warped = xy * (1 + radial * (xy**2).sum(axis=1, keepdims=True))
        pixels = np.floor((warped * focal + [cx, cy]) * image_scale).astype(int)
        x, y = pixels.T
        inside = np.flatnonzero((depths > 0) & (x >= 0) & (x < width) & (y >= 0) & (y < height))
        center = -offset @ rotation
        directions = samples[inside] - center
        rays = np.column_stack((np.broadcast_to(center, directions.shape), directions)).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)['t_hit'].numpy()
        # The centroid is already on the mesh. A nearer intersection occludes it.
        visible = inside[np.abs(hit - 1) < .0001]
        labels = []
        for instance in ids:
            with Image.open(tracking / f'{sequence:04d}-id{instance}.png') as image:
                mask = np.asarray(image.convert('L').resize((width, height), Image.Resampling.NEAREST)) > 0
                labels.append(mask[y[visible], x[visible]])
        labels = np.asarray(labels)
        votes[:, visible] += labels & (labels.sum(axis=0) == 1)
    supervised = (votes >= 2) & ((votes > 0).sum(axis=0) == 1)
    return np.asarray(ids) @ supervised


def measure(predicted, masks, ids):
    results = []
    for instance, target in zip(ids, masks):
        found = predicted == instance
        correct = int((found & target).sum())
        count = int(target.sum())
        others = int((target & (predicted > 0) & ~found).sum())
        results.append(dict(id=int(instance), annotated_pixels=count, predicted_pixels=int(found.sum()),
                            precision=correct / int(found.sum()) if found.any() else None,
                            recall=correct / count if count else None,
                            assigned_other_instance=others / count if count else None))
    return results


def draw_overlays(photo, masks, ids, turn):
    result = photo.reshape(-1, 3).copy()
    palette = np.array([[255,178,76], [107,241,216], [255,117,172], [155,174,255], [190,229,101]])
    for instance, selection in zip(ids, masks):
        color = palette[(instance - 1) % len(palette)]
        result[selection] = .49 * result[selection] + .51 * color
    return Image.fromarray(result.reshape(photo.shape)).rotate(turn, expand=True)


def run(workspace, tracking, output, train, held, ids, whole_face_vote):
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(workspace / 'surface.ply'))
    if not mesh.has_triangles():
        raise ValueError('The surface mesh has no triangles')
    if not whole_face_vote:
        mesh = mesh.subdivide_midpoint(number_of_iterations=1)
    scene = o3d.t.geometry.RaycastingScene(nthreads=4)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    if whole_face_vote:
        training_views = [observed_faces(scene, output, tracking, seq, ids) for seq in train]
        assigned = assign_faces(training_views, len(mesh.triangles), ids)
    else:
        assigned = assign_visible_samples(mesh, scene, output, tracking, train, ids)
    for instance in ids:
        if not (assigned == instance).any():
            continue
        part = o3d.geometry.TriangleMesh(mesh)
        part.remove_triangles_by_mask(assigned != instance)
        part.remove_unreferenced_vertices()
        part.compute_vertex_normals()
        if not o3d.io.write_triangle_mesh(str(output / f'instance-{instance}.ply'), part):
            raise RuntimeError(f'Could not save instance {instance}')
    photo, turn, faces, masks = observed_faces(scene, output, tracking, held, ids)
    predicted = np.where(faces >= 0, assigned[faces], 0)
    panels = (Image.fromarray(photo).rotate(turn, expand=True), draw_overlays(photo, masks, ids, turn),
              draw_overlays(photo, [predicted == instance for instance in ids], ids, turn))
    width, height = panels[0].size
    canvas = Image.new('RGB', (3 * width, height + 40), '#151f2a')
    draw = ImageDraw.Draw(canvas)
    for column, (panel, label) in enumerate(zip(panels, ('Photo', 'Held masks', 'Projected 3D instances'))):
        draw.text((column * width + 10, 8), label, fill='white', font_size=17)
        canvas.paste(panel, (column * width, 40))
    canvas.save(output / 'instance-comparison.jpg', quality=94)
    original = json.loads((workspace / 'sfm.json').read_bytes())
    result = dict(training_mask_views=train, held_mask_view=held,
                  held_photo_used_for_original_mesh=f'{held:04d}.jpg' in original['input_sha256'],
                  method='whole_face_pixel_vote' if whole_face_vote else 'visible_subface_centroids',
                  face_counts={instance: int((assigned == instance).sum()) for instance in ids},
                  metrics=measure(predicted, masks, ids))
    (output / 'instance-report.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('workspace', type=Path)
    parser.add_argument('images', type=Path)
    parser.add_argument('tracking', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--train', type=int, nargs='+', required=True)
    parser.add_argument('--held', type=int, required=True)
    parser.add_argument('--ids', type=int, nargs='+', required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--held-rays', type=Path, help='Prepared rays for a localized hold-out photograph')
    parser.add_argument('--whole-face-vote', action='store_true', help='Compare with votes on the original faces')
    args = parser.parse_args()
    if len(set(args.train)) != len(args.train) or len(args.train) < 2 or args.held in args.train:
        parser.error('Use distinct training views and exclude the held view')
    if len(set(args.ids)) != len(args.ids) or min(args.ids) <= 0:
        parser.error('Use distinct positive instance IDs')
    if args.prepare:
        if args.held_rays:
            from shutil import copyfile
            prepare(args.workspace, args.images, args.output, args.train)
            copyfile(args.held_rays, args.output / f'view-{args.held:04d}.jpg.npz')
        else:
            prepare(args.workspace, args.images, args.output, [*args.train, args.held])
    else:
        run(args.workspace, args.tracking, args.output, args.train, args.held, args.ids, args.whole_face_vote)


if __name__ == '__main__':
    main()
