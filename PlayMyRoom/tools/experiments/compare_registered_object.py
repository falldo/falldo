"""Compare an object completion against an existing room in reserved RGB-D views."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from tools.experiments.compare_object_mesh import cast, iou, ray_scene
from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.objects.refine_registered_furniture import make_mesh


def read_view(path):
    with np.load(path) as data:
        depth = data['depth'].ravel()
        shape = data['depth'].shape
        direction = data['directions'].reshape(-1, 3)
        region = data['region']
        rgb = data['preview']
        eye = data['eye']
    return dict(depth=depth, shape=shape, region=region.ravel(), rgb=rgb, eye=eye,
                inside=binary_erosion(region, iterations=2).ravel() & (depth > .1),
                outside=(~binary_dilation(region, iterations=3)).ravel() & (depth > .1),
                rays=np.column_stack((np.broadcast_to(eye, direction.shape), direction)))


def fitting_views(views, records, count=4):
    """Choose covered views with different viewing directions, starting at the model image."""
    best, *remaining = sorted(records, key=lambda record: record['score'], reverse=True)
    picked = [best['key']]
    view = views[picked[0]]
    points = view['eye'] + view['rays'][view['inside'], 3:]*view['depth'][view['inside'], None]
    center = np.median(points, axis=0)
    vectors = {}
    for key, sample in views.items():
        offset = sample['eye'] - center
        vectors[key] = offset / np.linalg.norm(offset)
    while remaining and len(picked) < count:
        index = max(range(len(remaining)), key=lambda i: remaining[i]['score']**.5 *
                    (1.01-max(vectors[remaining[i]['key']]@vectors[key] for key in picked)))
        picked.append(remaining.pop(index)['key'])
    return picked


def align(mesh, views, floor):
    """Fit a single generated shape using camera-aligned depth, silhouettes and a floor bound."""
    scene = ray_scene(mesh)
    samples = []
    observed = []
    for view in views:
        subset = np.zeros(view['shape'], bool)
        subset[::3, ::3] = True
        subset = subset.ravel()
        rays = view['rays'][subset]
        raw = view['depth'][subset]
        region = view['region'][subset]
        inside = view['inside'][subset]
        observed.append(rays[inside, :3] + rays[inside, 3:]*raw[inside, None])
        samples.append((rays, raw, region, inside))
    if min(map(len, observed)) < 25:
        raise ValueError('The fitting views need more depth inside the tracked object')
    lo, hi = np.quantile(np.concatenate(observed), [.02, .98], axis=0)
    vertices = np.asarray(mesh.vertices)
    canonical_center = (vertices.min(axis=0) + vertices.max(axis=0))/2
    z_span = np.ptp(vertices[:, 2])
    scale0 = (hi[1]-max(lo[1], floor))/z_span
    if not np.isfinite(scale0) or scale0 <= 0:
        raise ValueError('Object scale could not be estimated from depth')
    center = (lo+hi)/2
    forward = views[0]['eye'] - center
    forward[1] = 0
    forward /= np.linalg.norm(forward)
    up = np.array([0., 1., 0.])
    basis = np.column_stack((forward, np.cross(up, forward), up))
    extent = np.ptp(np.concatenate(observed), axis=0).max()

    def transform(params):
        yaw = Rotation.from_euler('y', params[3]).as_matrix()
        return scale0*np.exp(params[4]), yaw@basis, center+params[:3]

    def loss(params):
        scale, rotation, shift = transform(params)
        scores = []
        for rays, raw, mask, inside in samples:
            origins = (rays[:, :3]-shift) @ rotation / scale + canonical_center
            directions = rays[:, 3:] @ rotation / scale
            depth, _ = cast(scene, np.column_stack((origins, directions)))
            # The chair can be behind a desk in the image. It counts as a
            # false positive only where it projects in front of that surface.
            visible = np.isfinite(depth) & (mask | (raw <= .1) | (depth < raw-.035))
            error = np.minimum(abs(raw[inside]-depth[inside]), .16).mean()
            scores.append(1-iou(mask, visible) + error/.11)
        base = shift[1] - .5*z_span*scale
        return float(np.mean(scores) + 5*max(0., floor-base-.02) + max(0., base-floor-.055))

    fits = []
    for yaw in (0., np.pi/2, np.pi, -np.pi/2):
        limits = [(-.16*extent, .16*extent)]*3 + [(yaw-1., yaw+1.), (-.36,.36)]
        fit = minimize(loss, [0., 0., 0., yaw, 0.], bounds=limits, method='Powell',
                       options=dict(maxfev=280, xtol=.002, ftol=.004))
        fits.append(fit)
    choice = min(fits, key=lambda fit: fit.fun)
    scale, rotation, shift = transform(choice.x)
    mesh.vertices = o3d.utility.Vector3dVector(scale*(vertices-canonical_center)@rotation.T+shift)
    mesh.compute_vertex_normals()
    return dict(scale=scale, translation=shift.tolist(), rotation=rotation.tolist(),
                costs=[float(fit.fun) for fit in fits], floor_delta=float(np.asarray(mesh.vertices)[:, 1].min()-floor))


def fuse_observations(views, floor, resolution):
    """Reconstruct an instance from its calibrated color and depth observations."""
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=resolution, sdf_trunc=4*resolution,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        depth_sampling_stride=1)
    for view in views:
        height, width = view['shape']
        directions = view['rays'][:, 3:].reshape(height, width, 3)
        du = (directions[0, -1]-directions[0, 0])/(width-1)
        dv = (directions[-1, 0]-directions[0, 0])/(height-1)
        inv_fx, inv_fy = np.linalg.norm(du), np.linalg.norm(dv)
        right, down = du/inv_fx, dv/inv_fy
        down -= (down@right)*right
        down /= np.linalg.norm(down)
        forward = np.cross(right, down)
        rotation = np.stack((right, down, forward))
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = -rotation@view['eye']
        cx, cy = -(rotation@directions[0, 0])[:2]/[inv_fx, inv_fy]
        intrinsics = o3d.camera.PinholeCameraIntrinsic(width, height, 1/inv_fx, 1/inv_fy, cx, cy)
        depth = view['depth']
        world_y = view['eye'][1]+depth*view['rays'][:, 4]
        region = binary_erosion(view['region'].reshape(height, width), iterations=1).ravel()
        # Mask boundaries are unreliable near the floor and when the object is
        # partially occluded. Keep the independently observed foreground only.
        depth = np.where(region & (world_y > floor+resolution), depth, 0).reshape(height, width)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(view['rgb']), o3d.geometry.Image(depth.astype(np.float32)),
            depth_scale=1., depth_trunc=5., convert_rgb_to_intensity=False)
        volume.integrate(rgbd, intrinsics, pose)
    mesh = volume.extract_triangle_mesh()
    mesh.compute_vertex_normals()
    return mesh


def evaluate(view, baseline, object_scene, floor, *, tolerance=.045):
    rays, depth, inside, outside = (view[name] for name in ('rays', 'depth', 'inside', 'outside'))
    old, old_normals = cast(baseline, rays)
    new, new_normals = cast(object_scene, rays)
    visible = np.isfinite(new) & (view['region'] | (depth <= .1) | (new < depth-.035))
    before_match = inside & (abs(old-depth) <= tolerance)
    object_match = inside & (abs(new-depth) <= tolerance)
    fused = np.minimum(old, new)
    after_match = inside & (abs(fused-depth) <= tolerance)
    new_intrusion = outside & (new < depth-tolerance) & (new+.012 < old)
    room_y = view['eye'][1] + rays[:, 4]*depth
    lower = inside & (room_y-floor < .45)
    scores = dict(samples=int(inside.sum()), before=int(before_match.sum()), object=int(object_match.sum()),
                  with_overlay=int(after_match.sum()), object_iou=iou(view['region'], visible),
                  gained=int((after_match & ~before_match).sum()), lost=int((before_match & ~after_match).sum()),
                  new_intrusions=int(new_intrusion.sum()),
                  lower=dict(samples=int(lower.sum()), before=int((before_match & lower).sum()),
                             object=int((object_match & lower).sum()),
                             with_overlay=int((after_match & lower).sum())))

    def shade(normals, present):
        rgb = np.full((len(depth), 3), 31, np.uint8)
        brightness = .31 + .63*abs(normals[present] @ [.46, .74, .49])
        rgb[present] = brightness[:, None]*[216, 227, 239]
        return Image.fromarray(rgb.reshape((*view['shape'], 3)))

    rgb = Image.fromarray(view['rgb'])
    previous = shade(old_normals, np.isfinite(old))
    candidate = shade(new_normals, visible)
    normals = np.where((new < old)[:, None], new_normals, old_normals)
    overlay = shade(normals, np.isfinite(fused))
    return scores, (rgb, previous, candidate, overlay)


def compare(base, views_dir, output, mesh_path=None, *, preview=False):
    setup = json.loads((views_dir/'views.json').read_bytes())
    training = {item['key']: read_view(views_dir/f"{item['key']}.npz") for item in setup['training']}
    fitting = fitting_views(training, setup['training'], count=4 if mesh_path else len(training))
    reserved = {item['key']: read_view(views_dir/f"{item['key']}.npz") for item in setup['audit']}
    if len(reserved) < 2:
        raise ValueError('At least two audit views must contain the selected instance')
    inputs = [training[key] for key in fitting]
    if mesh_path:
        candidate = o3d.io.read_triangle_mesh(str(mesh_path))
        transform = align(candidate, inputs, setup['floor'])
    else:
        candidate = fuse_observations(inputs, setup['floor'], setup['size']/3)
        transform = dict(method='calibrated_instance_tsdf', voxel=setup['size']/3)
    print('Object candidate', transform, flush=True)
    room = make_mesh(np.fromfile(base/'points.bin', '<f4').reshape(-1, 4, 3),
                     np.fromfile(base/'colors.bin', 'u1').reshape(-1, 4, 3))
    metadata = json.loads((base/'viewer.json').read_bytes())
    basis = np.asarray(metadata['voxel_grid_to_world_rotation'])
    origin = np.asarray(metadata['voxel_grid_origin'])
    room.vertices = o3d.utility.Vector3dVector((np.asarray(room.vertices)-origin)@basis)
    baseline, proposed = ray_scene(room), ray_scene(candidate)
    report = dict(fitting=fitting, registration=transform, views={})
    output.mkdir(parents=True, exist_ok=False)
    output_mesh = o3d.geometry.TriangleMesh(candidate)
    output_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(candidate.vertices)@basis.T+origin)
    output_mesh.compute_vertex_normals()
    if not o3d.io.write_triangle_mesh(str(output/'object-in-room.ply'), output_mesh):
        raise RuntimeError('Unable to save the fitted model')
    sheet = Image.new('RGB', (1080, 36+263*len(reserved)), '#17212b')
    draw = ImageDraw.Draw(sheet)
    for column, label in enumerate(('Audit photograph', 'v23 room', 'Object candidate', 'Room + candidate')):
        draw.text((column*270+9, 10), label, fill='white', font_size=16)
    for row, (name, frame) in enumerate(reserved.items()):
        scores, panels = evaluate(frame, baseline, proposed, setup['floor'])
        report['views'][name] = scores
        for col, panel in enumerate(panels):
            panel = ImageOps.contain(panel, (268, 234))
            sheet.paste(panel, (col*270+(270-panel.width)//2, 34+row*263))
        draw.text((9, 270+row*263), name, fill='white')
    sheet.save(output/'comparison.jpg', quality=93)
    (output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    if preview:
        folder = output/'viewer'
        write_surface_assets(output_mesh, base, folder)
        eye = training[setup['generation']]['eye']@basis.T+origin
        focus = output_mesh.get_axis_aligned_bounding_box().get_center()
        details = dict(points=len(output_mesh.vertices), triangles=len(output_mesh.triangles),
                       display_up=basis[:, 1].tolist(), start_at_capture=True,
                       capture_view=dict(position=eye.tolist(), target=focus.tolist(), up=basis[:, 1].tolist()),
                       surface_note='여러 시점으로 복원한 의자 단독 표면입니다. 사진에서 가려진 접합부와 바퀴 일부가 남아 있습니다.')
        (folder/'viewer.json').write_text(json.dumps(details, ensure_ascii=False), encoding='utf-8')
    print(report['views'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'views', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--mesh', type=Path, help='Fit a generated mesh instead of fusing RGB-D observations')
    parser.add_argument('--preview', action='store_true', help='Export the object on its own for the existing 3D viewer')
    args = parser.parse_args()
    compare(args.base, args.views, args.output, args.mesh, preview=args.preview)
