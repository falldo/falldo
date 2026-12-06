"""Prepare tracked-object RGB-D views in a common, upright room coordinate system."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_erosion

from tools.objects.refine_registered_furniture import register
from tools.objects.scan_furniture_voxels import associate, read_frames, samples


def registered_pixels(frame, mask, room_points, world_directions, scale):
    key, photo_path, camera, shot, pose, depth, _ = frame
    fx, fy, cx, cy, k1, k2, p1, p2 = camera.params
    y, x = np.indices(depth.shape)
    stride = camera.width / depth.shape[1]
    nx = (stride*x + .5 - cx) / fx
    ny = (stride*y + .5 - cy) / fy
    radius = nx*nx + ny*ny
    distortion = 1 + k1*radius + k2*radius**2
    u = ((fx*(nx*distortion + 2*p1*nx*ny + p2*(radius+2*nx*nx)) + cx)*mask.shape[1]/camera.width).astype(int)
    v = ((fy*(ny*distortion + p1*(radius+2*ny*ny) + 2*p2*nx*ny) + cy)*mask.shape[0]/camera.height).astype(int)
    in_photo = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
    region = np.zeros(depth.shape, bool)
    region[in_photo] = mask[v[in_photo], u[in_photo]]
    if not region.any():
        raise ValueError(f'No calibrated pixels for {key}')
    top, left = np.maximum(0, np.argwhere(region).min(axis=0)-24)
    bottom, right = np.minimum(depth.shape, np.argwhere(region).max(axis=0)+25)
    crop = np.s_[top:bottom, left:right]
    image = np.asarray(ImageOps.contain(Image.open(photo_path).convert('RGB'), (960, 960)))
    preview = np.zeros((*depth.shape, 3), np.uint8)
    preview[in_photo] = image[v[in_photo], u[in_photo]]
    eye = room_points(-shot.tvec @ pose)
    directions = np.stack((nx[crop], ny[crop], np.ones(region[crop].shape)), axis=-1) @ pose @ world_directions
    return dict(region=region[crop], depth=depth[crop]*scale, directions=directions.astype('f4'),
                eye=eye, preview=preview[crop])


def prepare(base, source, masks, reader, manifest, output, target):
    metadata = json.loads((base/'viewer.json').read_bytes())
    origin = np.asarray(metadata['voxel_grid_origin'])
    basis = np.asarray(metadata['voxel_grid_to_world_rotation'])
    size = metadata['voxel_size_in_source_units']
    selection = json.loads(manifest.read_bytes())
    frames, shots = read_frames(source, reader, include_poses=True, manifest_path=manifest)
    fitting = [frame for frame in frames if not frame[-1]]
    audit = [frame for frame in frames if frame[0] in selection['audit']]
    if len(audit) != len(set(selection['audit'])) or any(not frame[-1] for frame in audit):
        raise ValueError('Every audit frame must be present and excluded from fitting')
    scale, rotation, shift, alignment = register(base, shots, size)
    direction_map = rotation.T @ basis

    def room_points(points):
        return scale*np.asarray(points) @ direction_map + (shift-origin) @ basis

    # Associate only fitting frames. The audit masks are associated afterwards
    # to the fixed instance so they cannot introduce a track or influence the fit.
    training_samples = [samples(frame, masks) for frame in fitting]
    xyz = np.concatenate([room_points(points) for points, _, _ in training_samples])
    cells, inverse = np.unique(np.floor(xyz/size).astype(int), axis=0, return_inverse=True)
    indices = np.split(inverse, np.cumsum([len(sample[0]) for sample in training_samples])[:-1])
    labels, tracks = associate(indices, [sample[2] for sample in training_samples], len(cells))
    if not 0 <= target < len(tracks):
        raise ValueError('Choose a tracked object ID to compare')
    target_category = tracks[target]['category']
    stable = set(map(tuple, cells[labels == target]))
    track_sets = {i: set(map(tuple, cells[labels == i])) for i, track in enumerate(tracks)
                  if track['category'] == target_category}

    def match(frame, sampled):
        key = frame[0]
        points, _, memberships = sampled
        lattice = np.floor(room_points(points)/size).astype(int)
        with np.load(masks/f'{key}.npz') as data:
            photo_masks = data['masks']
        choices = []
        for idx, (category, _, membership) in enumerate(memberships):
            if category != target_category:
                continue
            observed = set(map(tuple, lattice[membership]))
            overlap = len(observed & stable)
            competitor = max((len(observed & other) for tag, other in track_sets.items() if tag != target), default=0)
            if overlap >= max(20, competitor*1.6) and overlap/len(observed) >= .20:
                mask = photo_masks[idx]
                # Favor a large, uncropped image with more of the track visible.
                border = any(np.any(edge) for edge in (mask[:6], mask[-6:], mask[:, :6], mask[:, -6:]))
                score = overlap*np.sqrt(mask.sum())*(.35 if border else 1.)
                choices.append((score, idx, overlap))
        if not choices:
            return None
        score, idx, overlap = max(choices)
        return photo_masks[idx], dict(key=key, overlap=overlap, score=float(score))

    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for group, group_frames in (('training', fitting), ('audit', audit)):
        results[group] = []
        for i, frame in enumerate(group_frames):
            sampled = training_samples[i] if group == 'training' else samples(frame, masks)
            matched = match(frame, sampled)
            if matched is None:
                continue
            mask, record = matched
            results[group].append(record)
            np.savez_compressed(output/f'{frame[0]}.npz', **registered_pixels(
                frame, mask, room_points, direction_map, scale))
            photo = ImageOps.contain(Image.open(frame[1]).convert('RGB'), (960, 960))
            photo.save(output/f'{frame[0]}-photo.jpg', quality=95)
            Image.fromarray(mask).save(output/f'{frame[0]}-mask.png')
    if len(results['training']) < 3 or len(results['audit']) < 2:
        raise ValueError(f'Insufficient independent matches: {results}')
    results['training'].sort(key=lambda rec: rec['score'], reverse=True)
    results['generation'] = results['training'][0]['key']
    results['basis'] = basis.tolist()
    results['origin'] = origin.tolist()
    results['size'] = size
    results['camera_alignment'] = alignment
    results['floor'] = min((np.asarray(plane['center'])-origin)@basis[:, 1]
                           for plane in metadata['room_grid_planes']
                           if abs(np.asarray(plane['normal'])@basis[:, 1]) > .9)
    sheet = Image.new('RGB', (640, 200*((len(results['training'])+len(results['audit'])+2)//3)), '#17212b')
    for i, record in enumerate(results['training']+results['audit']):
        frame = record['key']
        with np.load(output/f'{frame}.npz') as view:
            rgb, region = view['preview'].copy(), view['region']
        edge = region & ~binary_erosion(region, iterations=2)
        rgb[edge] = [101, 241, 214]
        thumb = ImageOps.contain(Image.fromarray(rgb), (206, 176))
        x, y = i%3*213, i//3*200
        sheet.paste(thumb, (x+(213-thumb.width)//2, y))
        ImageDraw.Draw(sheet).text((x+3, y+180), frame, fill='white')
    sheet.save(output/'input-review.jpg', quality=92)
    (output/'views.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
    print(results['generation'], len(results['training']), len(results['audit']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'source', 'masks', 'reader', 'manifest', 'output'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--track', required=True, type=int)
    args = parser.parse_args()
    prepare(args.base, args.source, args.masks, args.reader, args.manifest, args.output, args.track)
