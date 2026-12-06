"""Render untextured meshes from actual capture poses and localize one held-out photo."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def save_view(workspace, name, photo, camera, pose, turn=0):
    width, height = Image.open(photo).size
    scale = min(1.0, 880 / max(width, height))
    out_width, out_height = round(width * scale), round(height * scale)
    y, x = np.indices((out_height, out_width))
    pixels = np.column_stack(((x.ravel() + .5) / scale, (y.ravel() + .5) / scale))
    unit_xy = camera.cam_from_img(pixels)
    rotation = pose.rotation.matrix()
    camera_rays = np.column_stack((unit_xy, np.ones(len(pixels))))
    directions = camera_rays @ rotation
    origin = -pose.translation @ rotation
    rays = np.column_stack((np.broadcast_to(origin, directions.shape), directions))
    rgb = Image.open(photo).convert("RGB").resize((out_width, out_height))
    np.savez_compressed(workspace / f"view-{name}.npz", rays=rays.astype(np.float32), rgb=np.asarray(rgb), turn=turn,
                        camera_model=camera.model.name, camera_params=camera.params, rotation=rotation,
                        translation=pose.translation, image_scale=scale)


def prepare(workspace, images, held, turn):
    import pycolmap

    models = [pycolmap.Reconstruction(path) for path in sorted((workspace / "sparse").iterdir()) if path.is_dir()]
    model = max(models, key=lambda candidate: candidate.num_reg_images())
    registered = sorted((model.images[i] for i in model.reg_image_ids()), key=lambda image: image.name)
    if held is None:
        for index in (0, len(registered) // 2, len(registered) - 1):
            image = registered[index]
            save_view(workspace, image.name, images / image.name, image.camera, image.cam_from_world())
        return

    # Localize the extra image against the frozen model in a separate feature database.
    eval_db = workspace / "review.db"
    shutil.copyfile(workspace / "database.db", eval_db)
    pycolmap.extract_features(eval_db, held.parent, [held.name], device=pycolmap.Device.cpu)
    pycolmap.match_exhaustive(eval_db, matching_options=pycolmap.FeatureMatchingOptions(num_threads=4),
                             device=pycolmap.Device.cpu)
    db = pycolmap.Database.open(eval_db)
    image = db.read_image_with_name(held.name)
    points = db.read_keypoints(image.image_id)[:, :2]
    camera = db.read_camera(image.camera_id)
    peers = [i.camera.params for i in registered
             if i.camera.model == camera.model and (i.camera.width, i.camera.height) == (camera.width, camera.height)]
    if not peers:
        raise RuntimeError("No compatible training intrinsics for the held photo")
    # These JPEGs were captured with one camera. Their EXIF-free database camera
    # has COLMAP's default focal length, so use only calibrated training views.
    camera.params = np.median(peers, axis=0)
    pairs = defaultdict(set)
    for reference in registered:
        if not db.exists_two_view_geometry(image.image_id, reference.image_id):
            continue
        matches = db.read_two_view_geometry(image.image_id, reference.image_id).inlier_matches
        for held_index, ref_index in matches:
            point = reference.points2D[ref_index]
            if point.has_point3D():
                pairs[int(held_index)].add(point.point3D_id)
    candidates = [(index, next(iter(ids))) for index, ids in pairs.items() if len(ids) == 1]
    if len(candidates) < 20:
        raise RuntimeError(f"Only {len(candidates)} unique held-photo 2D/3D matches")
    uv = np.array([points[index] for index, _ in candidates])
    xyz = np.array([model.points3D[point].xyz for _, point in candidates])
    options = pycolmap.AbsolutePoseEstimationOptions()
    options.ransac.max_error = 2.0
    pose = pycolmap.estimate_absolute_pose(uv, xyz, camera, options)
    if pose is None or pose["num_inliers"] < 20:
        raise RuntimeError("Could not localize the held photo from at least 20 inliers")
    inside = pose["inlier_mask"]
    error = np.linalg.norm(camera.img_from_cam(pose["cam_from_world"] * xyz[inside]) - uv[inside], axis=1)
    summary = {"photo": held.name, "pnp_candidates": len(candidates), "pnp_inliers": int(inside.sum()),
               "pose_fit_median_px": float(np.median(error)), "added_to_mesh_input": False,
               "intrinsics": camera.params.tolist(), "calibrated_from_training_images": len(peers)}
    (workspace / "held-localization.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (workspace / f"localization-{held.stem}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    save_view(workspace, held.name, held, camera, pose["cam_from_world"], turn)
    print(summary)


def render(workspace, turn, rough_only, upright_roi):
    import open3d as o3d

    scenes = {}
    inventory = {}
    names = ("surface",) if rough_only else ("surface", "refined")
    for name in names:
        mesh = o3d.io.read_triangle_mesh(str(workspace / f"{name}.ply"))
        if not mesh.has_triangles() or not np.isfinite(np.asarray(mesh.vertices)).all():
            raise RuntimeError(f"Invalid mesh: {name}")
        scene = o3d.t.geometry.RaycastingScene(nthreads=4)
        scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
        scenes[name] = scene
        inventory[name] = {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles), "ray_coverage": {}}
    rows = []
    for view_path in sorted(workspace.glob("view-*.npz")):
        with np.load(view_path) as view:
            rgb, rays = view["rgb"], view["rays"]
            rotation = turn if turn else int(view["turn"])
            dense_neighbor = None
            if view_path.name == "view-0011.jpg.npz":
                from scipy.ndimage import distance_transform_edt

                # COLMAP SIMPLE_RADIAL projection of the already fused points. This
                # counts a projected neighbor, even if it is occluded or on a different surface.
                cloud = np.asarray(o3d.io.read_point_cloud(str(workspace / "fused.ply")).points)
                camera = cloud @ view["rotation"].T + view["translation"]
                xy = camera[camera[:, 2] > 0]
                xy = xy[:, :2] / xy[:, 2, None]
                f, cx, cy, radial = view["camera_params"]
                uv = (xy * f * (1 + radial * (xy * xy).sum(axis=1, keepdims=True)) + [cx, cy]) * view["image_scale"]
                pixels = np.floor(uv).astype(int)
                w, h = rgb.shape[1], rgb.shape[0]
                pixels = pixels[(pixels[:, 0] >= 0) & (pixels[:, 0] < w) & (pixels[:, 1] >= 0) & (pixels[:, 1] < h)]
                occupied = np.zeros((h, w), dtype=bool)
                occupied[pixels[:, 1], pixels[:, 0]] = True
                dense_neighbor = distance_transform_edt(~occupied).ravel() <= 3
        row = [Image.fromarray(rgb)]
        center_direction = rays[len(rays) // 2, 3:].copy()
        center_direction /= np.linalg.norm(center_direction)
        light = center_direction + np.array([.31, -.48, .19])
        light /= np.linalg.norm(light)
        for name, scene in scenes.items():
            hit = scene.cast_rays(o3d.core.Tensor(rays), nthreads=4)
            valid = np.isfinite(hit["t_hit"].numpy())
            brightness = .28 + .67 * abs(hit["primitive_normals"].numpy()[valid] @ light)
            shaded = np.full((len(rays), 3), [20, 29, 39], dtype=np.uint8)
            shaded[valid] = (brightness[:, None] * [217, 228, 235]).astype(np.uint8)
            row.append(Image.fromarray(shaded.reshape(rgb.shape)))
            inventory[name]["ray_coverage"][view_path.stem] = float(valid.mean())
            if upright_roi:
                hit_image = Image.fromarray(valid.reshape(rgb.shape[:2])).rotate(rotation, expand=True)
                x0, y0, x1, y1 = upright_roi
                if not (0 <= x0 < x1 <= hit_image.width and 0 <= y0 < y1 <= hit_image.height):
                    raise ValueError("Upright ROI is outside the rendered photo")
                inventory[name].setdefault("upright_roi", {})[view_path.stem] = {
                    "bounds_xyxy": upright_roi,
                    "hit_fraction": float(np.asarray(hit_image.crop(upright_roi)).mean()),
                }
            if dense_neighbor is not None and (~valid).any() and valid.any():
                inventory[name]["dense_point_within_3px"] = {
                    "mesh_hit": float(dense_neighbor[valid].mean()),
                    "mesh_miss": float(dense_neighbor[~valid].mean()),
                    "scope": "Image projection only, includes occluded points and nearby surfaces",
                }
        rows.append([image.rotate(rotation, expand=True) for image in row])
    if not rows:
        raise RuntimeError("Prepare calibrated views before rendering")
    panel_width, panel_height = 480, 426
    canvas = Image.new("RGB", (panel_width * (1 + len(names)), 42 + panel_height * len(rows)), "#141d27")
    draw = ImageDraw.Draw(canvas)
    for index, label in enumerate(("Input photo", "OpenMVS mesh", "OpenMVS refined mesh")[:1 + len(names)]):
        draw.text((index * panel_width + 12, 12), label, fill="white", font_size=19)
    for y, row in enumerate(rows):
        for x, image in enumerate(row):
            image = ImageOps.contain(image, (panel_width - 12, panel_height - 12))
            canvas.paste(image, (x * panel_width + (panel_width - image.width) // 2, 42 + y * panel_height))
    prefix = "rough-" if rough_only else ""
    canvas.save(workspace / f"{prefix}comparison.jpg", quality=91)
    (workspace / f"{prefix}mesh-review.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace", type=Path)
    parser.add_argument("--images", type=Path, help="Prepare views using the original COLMAP images")
    parser.add_argument("--held", type=Path, help="Optional JPEG omitted from SfM and mesh generation")
    parser.add_argument("--turn", type=int, default=0)
    parser.add_argument("--rough-only", action="store_true")
    parser.add_argument("--upright-roi", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    args = parser.parse_args()
    if args.images:
        prepare(args.workspace, args.images, args.held, args.turn)
    else:
        render(args.workspace, args.turn, args.rough_only, args.upright_roi)
