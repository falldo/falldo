"""Keep capture poses, rays, training views and fusion fixed in a room depth comparison."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.ndimage import map_coordinates, maximum_filter, minimum_filter

from tools.capture.audit_room_capture import upward_planes
from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.reconstruction.reconstruct_room_surfaces import evaluate_room, fuse_room, voxelize_surface
from tools.reconstruction.run_live_room_reconstruction import camera_metadata, receive, transform
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def on_capture_rays(view, predicted, intrinsic, *, check_edges=True):
    """Sample DA3's processed image on the original ARCore depth pixel rays."""
    ray = view['directions'] @ view['pose'][:3, :3].T
    pixels = ray @ intrinsic.T
    x, y = np.moveaxis(pixels[..., :2] / pixels[..., 2, None], -1, 0)
    depth = map_coordinates(predicted, (y, x), order=1, mode='constant', cval=0).astype(np.float32)
    valid = np.isfinite(depth) & (depth >= .2) & (depth <= 5.)
    depth = np.where(valid, depth, 0.)
    # Match the capture adapter's depth edge rejection on the common depth grid.
    if check_edges:
        far = maximum_filter(depth, size=3, mode='nearest')
        near = minimum_filter(np.where(depth > 0, depth, np.inf), size=3, mode='nearest')
        depth[far - near > .06] = 0
    return {**view, 'depth': depth, 'raw': np.zeros_like(view['raw'])}


def compare(scan, reference, experiment):
    selection = json.loads((experiment/'selection.json').read_bytes())
    report = json.loads((experiment/'da3/report.json').read_bytes())
    wanted = selection['training_sequences']
    if scan.name != selection['session'] or wanted != [row['sequence'] for row in report['inputs']]:
        raise ValueError('DA3 and ARCore must use the same scan frames in the same order')
    frames, _ = receive(scan)
    loaded = {int(f.key.rsplit('_', 1)[1]): f.view for f in frames}
    settings = json.loads((reference/'camera-source/viewer.json').read_bytes())
    basis = np.asarray(settings['voxel_grid_to_world_rotation'])
    with np.load(reference/'observed/voxels.npz') as observed:
        size = float(observed['size'])
    train = [loaded[index] for index in wanted]
    with np.load(experiment/'da3/hybrid/prediction.npz') as data:
        if len(data['depth']) != len(train) or not np.allclose(data['extrinsics'], [v['pose'][:3, :] for v in train], atol=1e-4):
            raise ValueError('DA3 prediction is not expressed in the input ARCore camera poses')
        alternate = [on_capture_rays(view, depth, intrinsic) for view, depth, intrinsic in
                     zip(train, data['depth'], data['intrinsics'])]
    train = [transform(view, basis) for view in train]
    alternate = [transform(view, basis) for view in alternate]
    held = [transform(loaded[index], basis) for index in selection['held_out_sequences']]
    metadata = camera_metadata(experiment/'camera-source', train, basis, settings['room_grid_planes'], size)
    surfaces = []
    for name, views in (('arcore-depth', train), ('da3-depth', alternate)):
        surface = fuse_room(views, size)
        if not surface.has_triangles():
            raise ValueError(f'{name} did not produce a surface')
        cells, colors, _ = voxelize_surface(surface, size)
        folder = experiment/name
        folder.mkdir()
        np.savez_compressed(folder/'voxels.npz', cells=cells, colors=colors, size=size)
        mesh = exposed_voxel_surface(cells, colors, np.zeros(3), size)
        surfaces.append(mesh)
        viewer_mesh = o3d.geometry.TriangleMesh(mesh)
        viewer_mesh.vertices = o3d.utility.Vector3dVector(np.asarray(mesh.vertices) @ basis.T)
        write_surface_assets(viewer_mesh, experiment/'camera-source', folder/'viewer')
        viewer = {**metadata, 'points': len(mesh.vertices), 'triangles': len(mesh.triangles), 'voxel_count': len(cells)}
        (folder/'viewer/viewer.json').write_text(json.dumps(viewer), encoding='utf-8')
    raw = [{**view, 'depth': np.where(view['raw'], view['depth'], 0.)} for view in held if view['raw'].any()]
    evaluation = dict(training_sequences=wanted, held_out_sequences=selection['held_out_sequences'], voxel_m=size,
                      raw_depth_fitting=False, held_depth=evaluate_room(*surfaces, held, size),
                      held_raw=evaluate_room(*surfaces, raw, size),
                      upward_arcore=[row for _, row, _, _ in upward_planes(train, size)],
                      upward_da3=[row for _, row, _, _ in upward_planes(alternate, size)])
    (experiment/'geometry-comparison.json').write_text(json.dumps(evaluation, indent=2), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scan', 'reference', 'experiment'):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))
