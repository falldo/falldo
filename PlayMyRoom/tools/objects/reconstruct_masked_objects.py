"""Make independent meshes from the recorded depth inside tracked object masks."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

from tools.experiments.compare_object_mesh import assess, ray_scene, read_view
from tools.geometry.shape_geometry import project_world, rotation_matrix


def load_object_views(scan, tracking, sequences, obj):
    views = []
    last_raw = 0
    for seq in sorted(sequences):
        polygon = obj['upright_polygons'].get(str(seq))
        if not polygon:
            with Image.open(tracking / f"{seq:04d}-id{obj['id']}.png") as image:
                if image.getbbox() is None:
                    continue
        view = read_view(scan, tracking, seq, obj['id'], polygon, last_raw)
        last_raw = max(last_raw, int(view['meta']['raw_timestamp_ns']))
        views.append(view)
    return views


def object_points(views):
    observed = []
    counts = {}
    for view in views:
        valid = view['raw_inside']
        counts[view['sequence']] = int(valid.sum())
        if valid.sum() < 25:
            continue
        rays = view['raw_rays'][valid]
        points = rays[:, :3] + rays[:, 3:] * view['depth'][valid, None]
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=.028, max_nn=24))
        cloud.orient_normals_towards_camera_location(view['meta']['camera_translation_m'])
        observed.append(cloud)
    if len(observed) < 2:
        raise ValueError(f'Less than two views with reliable object depth: {counts}')
    joined = o3d.geometry.PointCloud()
    for cloud in observed:
        joined += cloud
    return joined.voxel_down_sample(.004).normalize_normals(), counts


def observed_faces(mesh, points, views):
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    centers = vertices[triangles].mean(axis=1)
    tree = cKDTree(points)
    keep = (tree.query(centers)[0] <= .025) & (tree.query(vertices)[0][triangles] <= .03).all(axis=1)
    votes = np.zeros(len(triangles), dtype=int)
    contradictions = np.zeros(len(triangles), dtype=int)
    for view in views:
        meta = view['meta']
        rotation = rotation_matrix(meta['camera_rotation_xyzw'])
        z = -((centers - meta['camera_translation_m']) @ rotation)[:, 2]
        photo_mask = binary_dilation(view['region'], iterations=4)
        pixels = np.rint(project_world(centers, meta)).astype(int)
        x, y = pixels.T
        h, w = view['region'].shape
        seen = np.flatnonzero((z > .2) & (x >= 0) & (x < w) & (y >= 0) & (y < h))
        votes[seen] += photo_mask[y[seen], x[seen]]
        depth_w, depth_h = meta['depth_width'], meta['depth_height']
        index = (y[seen] * depth_h // h) * depth_w + x[seen] * depth_w // w
        contradictions[seen] += view['raw_outside'][index] & (z[seen] + .05 < view['depth'][index])
    return keep & (votes >= 2) & (contradictions < 2)


def reconstruct(views, color):
    cloud, counts = object_points(views)
    mesh, _ = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(cloud, depth=7, linear_fit=True, n_threads=4)
    keep = observed_faces(mesh, np.asarray(cloud.points), views)
    mesh.remove_triangles_by_mask(~keep)
    mesh.remove_unreferenced_vertices()
    mesh.paint_uniform_color(color)
    mesh.compute_vertex_normals()
    if not mesh.has_triangles():
        raise ValueError('No mesh faces passed the observation checks')
    return mesh, dict(input_raw_samples=counts, point_count=len(cloud.points), kept_faces=len(mesh.triangles),
                      discarded_faces=int((~keep).sum()))


def review_object(folder, held, prior, candidate):
    scenes = {'prior': ray_scene(prior), 'candidate': ray_scene(candidate)}
    result = {}
    canvas = Image.new('RGB', (920, 35 + 345 * len(held)), '#151e26')
    draw = ImageDraw.Draw(canvas)
    for col, label in enumerate(('Held photo', 'Reference mask', 'Prior surface', 'Reconstructed object')):
        draw.text((col * 230 + 8, 8), label, fill='white', font_size=16)
    for row, view in enumerate(held):
        metrics, panels = assess(view, scenes)
        result[view['sequence']] = metrics
        for col, panel in enumerate(panels):
            im = ImageOps.contain(panel, (216, 311))
            canvas.paste(im, (col * 230 + (230-im.width)//2, 35 + row * 345))
        draw.text((8, 351 + row * 345), f"Held frame {view['sequence']}", fill='white', font_size=14)
    canvas.save(folder / 'comparison.jpg', quality=94)
    return result


def run(args):
    plan = json.loads(args.plan.read_bytes())
    if set(plan['training']) & set(plan['held']) or len(plan['training']) < 2 or not plan['held']:
        raise ValueError('Training and held views must be disjoint')
    transform = json.loads(args.baseline_alignment.read_bytes())
    rotation = np.asarray(transform['rotation'])
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(training=plan['training'], held=plan['held'], intended_use='review_only', objects={})
    combined = o3d.geometry.TriangleMesh()
    for obj in plan['objects']:
        target = args.output / str(int(obj['id']))
        target.mkdir()
        training = load_object_views(args.scan, args.tracking, plan['training'], obj)
        held = load_object_views(args.scan, args.tracking, plan['held'], obj)
        mesh, details = reconstruct(training, obj['color'])
        prior = o3d.io.read_triangle_mesh(str(args.baseline_directory / f"instance-{obj['id']}.ply"))
        prior.vertices = o3d.utility.Vector3dVector(transform['scale'] * np.asarray(prior.vertices) @ rotation.T + transform['offset_m'])
        details['held_views'] = review_object(target, held, prior, mesh)
        details['quantitative_gate'] = len(held) == len(plan['held']) and all(
            v['candidate']['mask_iou'] >= v['prior']['mask_iou'] and
            v['candidate']['raw_within_5cm_fraction'] >= v['prior']['raw_within_5cm_fraction'] and
            v['candidate']['background_intrusions'] <= v['prior']['background_intrusions']
            for v in details['held_views'].values())
        if not o3d.io.write_triangle_mesh(str(target / 'object.ply'), mesh):
            raise RuntimeError(f'Failed to save object {obj["id"]}')
        report['objects'][obj['name']] = details
        combined += mesh
    if not o3d.io.write_triangle_mesh(str(args.output / 'preview.ply'), combined):
        raise RuntimeError('Failed to save the combined object preview')
    (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scan', 'tracking', 'plan', 'baseline_directory', 'baseline_alignment', 'output'):
        parser.add_argument(name, type=Path)
    run(parser.parse_args())
