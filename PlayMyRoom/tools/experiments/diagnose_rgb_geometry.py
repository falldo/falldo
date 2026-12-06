"""RGB-only triangulation diagnostic using recorded poses, not independent physical truth.

No depth, object dimensions, cuboid or support plane enters triangulation. The held-out
image is matched only after tracks and positions have been fixed from training images.
"""
import argparse
import hashlib
import io
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pc-viewer'))
from live_scan import decode_packet
from tools.geometry.depth_fusion import camera_matrix
from tools.geometry.shape_geometry import project_world, reference_intrinsic, rotation_matrix, fit_support_plane, rays_world


def projection(meta):
    k, extrinsic = camera_matrix(meta)
    k = k.copy()
    k[0] *= meta['reference_rgb_width'] / meta['depth_width']
    k[1] *= meta['reference_rgb_height'] / meta['depth_height']
    return k @ extrinsic[:3], k, extrinsic


def triangulate(observations):
    """Multi-view DLT followed by pixel-only refinement; no depth residual."""
    if len(observations) < 2:
        raise ValueError('Need two camera observations')
    rows = []
    for meta, uv in observations:
        p, _, _ = projection(meta)
        rows.extend([uv[0] * p[2] - p[0], uv[1] * p[2] - p[1]])
    _, singular, vt = np.linalg.svd(np.array(rows))
    if singular[-2] < singular[0] * 1e-8:
        raise ValueError('Degenerate camera geometry')
    if abs(vt[-1, 3]) < 1e-10:
        raise ValueError('Triangulation at infinity')
    point = vt[-1, :3] / vt[-1, 3]
    def residual(x):
        return np.concatenate([project_world(x[None], m)[0] - uv for m, uv in observations])
    point = least_squares(residual, point, loss='soft_l1', f_scale=.5, max_nfev=50).x
    errors = np.array([np.linalg.norm(project_world(point[None], m)[0] - uv) for m, uv in observations])
    camera_z = np.array([-((point - m['camera_translation_m']) @ rotation_matrix(m['camera_rotation_xyzw']))[2]
                         for m, _ in observations])
    rays = np.array([point - m['camera_translation_m'] for m, _ in observations])
    rays /= np.linalg.norm(rays, axis=1)[:, None]
    angle = float(np.degrees(np.arccos(np.clip((rays @ rays.T).min(), -1, 1))))
    return point, errors, camera_z, angle


def epipolar_errors(a, b, uv1, uv2):
    _, k1, e1 = projection(a)
    _, k2, e2 = projection(b)
    relative = e2 @ np.linalg.inv(e1)
    x, y, z = relative[:3, 3]
    skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    f = np.linalg.inv(k2).T @ skew @ relative[:3, :3] @ np.linalg.inv(k1)
    p = np.column_stack((uv1, np.ones(len(uv1))))
    q = np.column_stack((uv2, np.ones(len(uv2))))
    l2, l1 = p @ f.T, q @ f
    numerator = abs(np.sum(q * l2, axis=1))
    return np.maximum(numerator / np.maximum(np.linalg.norm(l1[:, :2], axis=1), 1e-12),
                      numerator / np.maximum(np.linalg.norm(l2[:, :2], axis=1), 1e-12))


def mutual_matches(a, b):
    import cv2
    if a is None or b is None or len(a) < 2 or len(b) < 2:
        return []
    matcher = cv2.BFMatcher()
    def ratio(x, y):
        return {m[0].queryIdx: m[0] for m in matcher.knnMatch(x, y, k=2)
                if len(m) == 2 and m[0].distance < .65 * m[1].distance}
    forward, reverse = ratio(a, b), ratio(b, a)
    return [(i, m.trainIdx, float(m.distance)) for i, m in forward.items()
            if m.trainIdx in reverse and reverse[m.trainIdx].trainIdx == i]


def statistics(values):
    a = np.asarray(values, dtype=float)
    return dict(samples=len(a), signed_median_mm=float(np.median(a) * 1000),
                absolute_median_mm=float(np.median(abs(a)) * 1000),
                signed_p10_mm=float(np.percentile(a, 10) * 1000),
                signed_p90_mm=float(np.percentile(a, 90) * 1000)) if len(a) else dict(samples=0)


def rotation_homography(before, after):
    _, k1, e1 = projection(before)
    _, k2, e2 = projection(after)
    return k2 @ e2[:3, :3] @ e1[:3, :3].T @ np.linalg.inv(k1)


def heldout_pose_probe(tracks, meta):
    """Fit the held-out camera on half the RGB tracks; validate on untouched tracks.

    This is a diagnostic branch, not a held-out score of the original reconstruction.
    No geometry/packet/camera metadata is changed or promoted to production.
    """
    import cv2
    eligible_indices = [i for i, t in enumerate(tracks) if t['held_out_reprojection_px'] is not None
                        and not any(o['category'] == 'box' for o in t['observations'])]
    eligible = [tracks[i] for i in eligible_indices]
    if len(eligible) < 16:
        return dict(status='insufficient_non_box_rgb_tracks', candidates=len(eligible), adopted=False)
    order = np.random.default_rng(17).permutation(len(eligible))
    split = len(order) // 2
    calibrate, validate = order[:split], order[split:]
    xyz = np.array([t['point'] for t in eligible], dtype='float64')
    uv = np.array([next(o['uv'] for o in t['observations'] if o['sequence'] == meta['sequence']) for t in eligible], dtype='float64')
    _, k, original = projection(meta)
    rvec, _ = cv2.Rodrigues(original[:3, :3])
    tvec = original[:3, 3].copy()
    cv2.setRNGSeed(17)
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(xyz[calibrate], uv[calibrate], k, None, rvec, tvec,
            useExtrinsicGuess=True, iterationsCount=200, reprojectionError=1.5, confidence=.99,
            flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return dict(status='pnp_failed', candidates=len(eligible), adopted=False)
    predicted, _ = cv2.projectPoints(xyz[validate], rvec, tvec, k, None)
    after = np.linalg.norm(predicted[:, 0] - uv[validate], axis=1)
    before = np.array([eligible[i]['held_out_reprojection_px'] for i in validate])
    changed_r, _ = cv2.Rodrigues(rvec)
    changed_center = -changed_r.T @ tvec.reshape(3)
    angle = float(np.degrees(np.arccos(np.clip((np.trace(changed_r @ original[:3, :3].T) - 1) / 2, -1, 1))))
    camera_z = (xyz @ changed_r.T + tvec.reshape(3))[:, 2]
    improves = bool(np.median(after) < np.median(before) and np.percentile(after, 95) <= np.percentile(before, 95)
                    and np.all(camera_z > .2))
    return dict(status='diagnostic_only' if improves else 'rejected_unstable_or_not_improved',
                validation_improved=improves, adopted=False, geometry_frozen=True,
                calibration_tracks=calibrate.tolist(), validation_tracks=validate.tolist(),
                eligible_original_track_indices=eligible_indices,
                calibration_count=len(calibrate), calibration_inliers=len(inliers), validation_count=len(validate),
                before_validation_median_px=float(np.median(before)), after_validation_median_px=float(np.median(after)),
                before_validation_p95_px=float(np.percentile(before, 95)), after_validation_p95_px=float(np.percentile(after, 95)),
                camera_center_change_mm=float(np.linalg.norm(changed_center - meta['camera_translation_m']) * 1000),
                camera_rotation_change_degrees=angle,
                validation_residuals=[dict(original_track=eligible_indices[i], observed_uv=uv[i].tolist(),
                    before_px=float(before[j]), after_px=float(after[j]), after_uv=predicted[j, 0].tolist())
                    for j, i in enumerate(validate)],
                caveat='Recorded-pose triangulation and planar scene ambiguity remain; not a physical pose accuracy test.')


def compare_selected_region_depth(root, report):
    """Compare sparse RGB positions against depth; no shape fitting or depth correction."""
    candidates = [t for t in report['tracks'] + report['flow_tracks'] if t['held_out_consistent']
                  and all(o['category'] == 'box' for o in t['observations'])]
    unique = []
    for track in candidates:
        if not any(np.linalg.norm(np.array(track['point']) - other['point']) < .003 for other in unique):
            unique.append(track)
    desk = [t for t in report['tracks'] if t['held_out_consistent']
            and sum(o['category'] == 'desk' for o in t['observations']) >= 3]
    result = dict(scope='sparse validated RGB features on one reviewed region, not a complete 3D model',
                  unique_box_tracks=len(unique), deduplication_radius_m=.003, desk_tracks=len(desk),
                  depth_used_for_rgb_geometry=False, box_shape_assumption_used=False, user_dimensions_used=False,
                  physical_accuracy_verified=False, shape_quality_accepted=False)
    if len(unique) < 6 or len(desk) < 30:
        return dict(**result, status='insufficient_validated_region_or_support_features')
    plane, inside = fit_support_plane(np.array([t['point'] for t in desk]), threshold=.006)
    metadata = {s: decode_packet((root / f'{s:04d}.rsc').read_bytes())[0]
                for s in report['training_sequences'] + [report['held_out_sequence']]}
    full_differences, raw_differences, full_heights, point_results = [], [], [], []
    for track in unique:
        rgb_height = float(np.array(track['point']) @ plane[:3] + plane[3])
        current = []
        for observation in track['observations']:
            m = metadata[observation['sequence']]
            if observation['full_mm'] >= 200:
                full_differences.append(observation['full_mm'] * .001 - observation['rgb_z_m'])
                position = np.array(m['camera_translation_m']) + rays_world(np.array([observation['uv']]), m)[0] * observation['full_mm'] * .001
                current.append(float(position @ plane[:3] + plane[3]))
            if observation['raw_mm'] >= 200 and observation['confidence'] >= 128:
                raw_differences.append(observation['raw_mm'] * .001 - observation['rgb_z_m'])
        full_heights.extend(current)
        point_results.append(dict(point=track['point'], method=track['method'], observations=track['observations'],
                                  rgb_height_cm=rgb_height * 100, full_height_median_cm=float(np.median(current) * 100) if current else None))
    height = np.array([p['rgb_height_cm'] for p in point_results])
    result.update(status='sparse_region_depth_compared', desk_plane=plane.tolist(), desk_plane_inliers=int(inside.sum()),
                  box_height_above_rgb_desk_median_cm=float(np.median(height)),
                  box_height_range_cm=[float(height.min()), float(height.max())],
                  full_minus_rgb_median_cm=float(np.median(full_differences) * 100), full_comparisons=len(full_differences),
                  high_confidence_raw_minus_rgb_median_cm=float(np.median(raw_differences) * 100) if raw_differences else None,
                  high_confidence_raw_comparisons=len(raw_differences),
                  same_features_full_height_median_cm=float(np.median(full_heights) * 100),
                  same_features_full_height_range_cm=[float(min(full_heights) * 100), float(max(full_heights) * 100)],
                  point_results=point_results,
                  caveat='Uses recorded ARCore poses and reviewed model masks. Raw samples are sparse. RGB and depth statistics are correlated within a track. No hidden sides or entire surface verified.')
    return result


def run(directory, train=(7, 9, 10, 11), held_out=12):
    import cv2
    if held_out in train or len(set(train)) < 3:
        raise ValueError('Need three distinct training views and a separate held-out view')
    cv2.setNumThreads(4)
    root = Path(directory)
    folder = root / 'structure' / 'rgb_geometry'
    folder.mkdir(parents=True, exist_ok=True)
    timing = []
    for path in sorted(root.glob('[0-9][0-9][0-9][0-9].rsc')):
        packet = path.read_bytes()
        meta = decode_packet(packet)[0]
        timing.append(dict(sequence=meta['sequence'], frame_timestamp_ns=int(meta['frame_timestamp_ns']),
                           source_sha256=hashlib.sha256(packet).hexdigest()))
    intervals = np.diff([m['frame_timestamp_ns'] for m in timing]) / 1e6
    selection = json.loads((root / 'objects/region_review.json').read_bytes())
    data = {}
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=.008)
    for seq in list(train) + [held_out]:
        path = root / f'{seq:04d}.rsc'
        decoded = decode_packet(path.read_bytes())
        meta = decoded[0]
        image = np.array(Image.open(io.BytesIO(decoded[-1])).convert('RGB'))
        kp, desc = sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), None)
        objects = json.loads((root / 'objects' / f'{seq:04d}' / 'detections.json').read_bytes())['objects']
        index = selection['object_indices'].get(str(seq))
        box = np.zeros(image.shape[:2], bool)
        desk = np.zeros_like(box)
        for obj in objects:
            mask = np.array(Image.open(root / 'objects' / f'{seq:04d}' / obj['mask'])) > 0
            if obj['index'] == index:
                box |= mask
            if obj['category'] == 'desk':
                desk |= mask
        for obj in objects:
            if obj['category'] != 'desk':
                desk &= ~(np.array(Image.open(root / 'objects' / f'{seq:04d}' / obj['mask'])) > 0)
        # Labels only classify diagnostics; they do not constrain matching/triangulation.
        data[seq] = dict(meta=meta, decoded=decoded, image=image, points=np.array([k.pt for k in kp]),
                         desc=desc, box=binary_erosion(box, iterations=8),
                         desk=binary_erosion(desk, iterations=8), source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    # Merge only image-feature/pose-consistent pair edges, with one feature per frame.
    parent, members = {}, {}
    def find(key):
        if key not in parent:
            parent[key] = key
            members[key] = {key[0]: key}
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key
    pairs = []
    for a, b in combinations(train, 2):
        matches = mutual_matches(data[a]['desc'], data[b]['desc'])
        uv1 = np.array([data[a]['points'][i] for i, _, _ in matches])
        uv2 = np.array([data[b]['points'][j] for _, j, _ in matches])
        epi = epipolar_errors(data[a]['meta'], data[b]['meta'], uv1, uv2) if len(matches) else np.array([])
        kept = 0
        for (i, j, _), error in zip(matches, epi):
            if error > 1:
                continue
            try:
                point, errors, z, angle = triangulate([(data[a]['meta'], data[a]['points'][i]),
                                                       (data[b]['meta'], data[b]['points'][j])])
            except ValueError:
                continue
            if errors.max() > 1 or z.min() < .2 or z.max() > 3 or angle < 3:
                continue
            ra, rb = find((a, i)), find((b, j))
            if ra != rb and not (members[ra].keys() & members[rb].keys()):
                parent[rb] = ra
                members[ra].update(members[rb])
            kept += 1
        pairs.append(dict(sequences=[a, b],mutual_ratio_matches=len(matches),
                          epipolar_median_px=float(np.median(epi)) if len(epi) else None,
                          epipolar_p95_px=float(np.percentile(epi, 95)) if len(epi) else None,
                          geometry_consistent_pairs=kept))
    held_matches = {seq: {i: j for i, j, _ in mutual_matches(data[seq]['desc'], data[held_out]['desc'])}
                    for seq in train}
    def record_track(obs, held_uv, method):
        try:
            point, errors, z, angle = triangulate([(data[s]['meta'], uv) for s, uv in obs])
        except ValueError:
            return None
        if errors.max() > 1 or z.min() < .2 or z.max() > 3 or angle < 3:
            return None
        held_error = float(np.linalg.norm(project_world(point[None], data[held_out]['meta'])[0] - held_uv)) if held_uv is not None else None
        samples = []
        for seq, uv in obs + ([(held_out, held_uv)] if held_uv is not None else []):
            frame = data[seq]
            x, y = np.clip(np.rint(uv).astype(int), [0, 0], np.array(frame['box'].shape[::-1]) - 1)
            category = 'box' if frame['box'][y, x] else 'desk' if frame['desk'][y, x] else 'other'
            full, raw, conf = frame['decoded'][1:4]
            dx, dy = np.clip(np.rint(uv / 4).astype(int), [0, 0], [159, 89])
            camera = (point - frame['meta']['camera_translation_m']) @ rotation_matrix(frame['meta']['camera_rotation_xyzw'])
            samples.append(dict(sequence=seq, uv=uv.tolist(), category=category, rgb_z_m=float(-camera[2]),
                                raw_mm=int(raw[dy, dx]), confidence=int(conf[dy, dx]), full_mm=int(full[dy, dx])))
        return dict(point=point.tolist(), method=method, training_observations=len(obs),
                    training_max_reprojection_px=float(errors.max()), parallax_degrees=angle,
                    held_out_reprojection_px=held_error,
                    held_out_consistent=held_error is not None and held_error <= 1.5, observations=samples)

    tracks = []
    for key in list(parent):
        if find(key) != key or len(members[key]) < 3:
            continue
        obs = sorted(members[key].values())
        targets = [held_matches[s][i] for s, i in obs if i in held_matches[s]]
        target = targets[0] if targets and len(set(targets)) == 1 else None
        record = record_track([(s, data[s]['points'][i]) for s, i in obs],
                              data[held_out]['points'][target] if target is not None else None, 'mutual_sift')
        if record is not None:
            tracks.append(record)
    # Controlled fallback for the observed shortage of box SIFT correspondences.
    # Intermediate photos preserve point identity only; no depth/pose correction is fitted.
    flow_tracks, flow_sources, flow_counts = [], [], {}
    if held_out > max(train):
        frames, frame_meta = {}, {}
        for seq in range(min(train), held_out + 1):
            body = (root / f'{seq:04d}.rsc').read_bytes()
            decoded = decode_packet(body)
            frames[seq] = np.array(Image.open(io.BytesIO(decoded[-1])).convert('L'))
            frame_meta[seq] = decoded[0]
            flow_sources.append(dict(sequence=seq, sha256=hashlib.sha256(body).hexdigest()))
        first = min(train)
        for mode, category in [(mode, category) for mode in ['unwarped', 'rotation_compensated'] for category in ['box', 'desk']]:
            label = mode + '_' + category
            initial = cv2.goodFeaturesToTrack(frames[first], maxCorners=300, qualityLevel=.002,
                                             minDistance=4, mask=data[first][category].astype('uint8') * 255, blockSize=3)
            if initial is None:
                flow_counts[label] = dict(initial=0, roundtrip_survivors=0, accepted_geometry=0)
                continue
            initial = initial.astype('float32')
            alive = np.ones(len(initial), bool)
            positions = {first: initial[:, 0].copy()}
            previous = initial
            for seq in range(first + 1, held_out + 1):
                source_image, source_points = frames[seq - 1], previous
                if mode == 'rotation_compensated':
                    h = rotation_homography(frame_meta[seq - 1], frame_meta[seq])
                    source_image = cv2.warpPerspective(source_image, h, frames[seq].shape[::-1])
                    source_points = cv2.perspectiveTransform(previous, h).astype('float32')
                current, ok, error = cv2.calcOpticalFlowPyrLK(source_image, frames[seq], source_points, None,
                     winSize=(31, 31), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .01))
                backward, back_ok, _ = cv2.calcOpticalFlowPyrLK(frames[seq], source_image, current, None,
                     winSize=(31, 31), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, .01))
                alive &= (ok[:, 0] > 0) & (back_ok[:, 0] > 0) & (error[:, 0] < 15)
                alive &= np.linalg.norm(backward[:, 0] - source_points[:, 0], axis=1) < .7
                alive &= np.isfinite(current[:, 0]).all(axis=1)
                flow_counts.setdefault(label, dict(initial=len(initial), steps=[]))['steps'].append(dict(sequence=seq, survivors=int(alive.sum())))
                positions[seq] = current[:, 0].copy()
                previous = current
            accepted = 0
            for index in np.where(alive)[0]:
                record = record_track([(seq, positions[seq][index]) for seq in train], positions[held_out][index], mode + '_roundtrip_lucas_kanade')
                if record is not None:
                    record['initial_region'] = category
                    flow_tracks.append(record)
                    accepted += 1
            flow_counts[label].update(roundtrip_survivors=int(alive.sum()), accepted_geometry=accepted)

    def summarize(records):
        summary = {}
        for category in ['box', 'desk', 'other']:
            current = [t for t in records if t['held_out_consistent'] and any(o['category'] == category for o in t['observations'])]
            sample = [o for t in current for o in t['observations'] if o['category'] == category]
            raw = [o['raw_mm'] * .001 - o['rgb_z_m'] for o in sample if 200 <= o['raw_mm'] <= 5000 and o['confidence'] >= 128]
            full = [o['full_mm'] * .001 - o['rgb_z_m'] for o in sample if 200 <= o['full_mm'] <= 5000]
            summary[category] = dict(held_out_consistent_tracks=len(current), raw_minus_rgb=statistics(raw), full_minus_rgb=statistics(full))
        return summary
    summary = summarize(tracks)
    flow_summary = summarize(flow_tracks)
    flow_method_summaries = {mode: summarize([t for t in flow_tracks if t['method'].startswith(mode + '_')])
                             for mode in ['unwarped', 'rotation_compensated']}
    pose_probe = heldout_pose_probe(tracks, data[held_out]['meta'])
    m = data[train[0]]['meta']
    a = np.array(m['depth_to_image_affine']).reshape(2, 3)
    f1, f2, c1, c2 = m['image_intrinsics_fx_fy_cx_cy']
    cpu = np.array([[f1, 0, c1], [0, f2, c2], [0, 0, 1.]])
    transform = np.vstack((a, [0, 0, 1.])) @ np.diag([1 / m['reference_rgb_width'], 1 / m['reference_rgb_height'], 1])
    derived = np.linalg.inv(transform) @ cpu
    fx, fy, cx, cy = reference_intrinsic(m)
    crop = dict(jpeg_width=data[train[0]]['image'].shape[1], jpeg_height=data[train[0]]['image'].shape[0],
                cpu_to_reference_intrinsic=derived.tolist(), depth_scaled_intrinsic=[fx, fy, cx, cy],
                principal_difference_px=[float(derived[0, 2] - cx), float(derived[1, 2] - cy)],
                pixel_center_sampling_not_physical_calibration=True)
    report = dict(method='mutual_SIFT_tracks_multiview_RGB_DLT_and_pixel_refinement_recorded_ARCore_poses',
                  training_sequences=list(train), held_out_sequence=held_out, held_out_used_for_triangulation=False,
                  depth_used_for_triangulation=False, object_shape_used_for_triangulation=False,
                  physical_accuracy_verified=False, shape_quality_accepted=False,
                  limits='Uses recorded ARCore poses; sparse RGB checks are not independent physical truth. Masks classify samples only. Samples within a track are correlated.',
                  crop=crop, pairs=pairs, tracks=tracks, summary=summary,
                  flow_tracks=flow_tracks, flow_counts=flow_counts, flow_summary=flow_summary, flow_sources=flow_sources,
                  flow_method_summaries=flow_method_summaries,
                  heldout_camera_probe=pose_probe,
                  sources=[dict(sequence=s, sha256=data[s]['source_sha256']) for s in data],
                  selection_sha256=hashlib.sha256((root/'objects/region_review.json').read_bytes()).hexdigest())
    report['capture_intervals'] = dict(median_ms=float(np.median(intervals)), min_ms=float(intervals.min()),
                                      max_ms=float(intervals.max()), frames=timing)
    report['code_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['opencv_version'] = cv2.__version__
    region_comparison = compare_selected_region_depth(root, report)
    (folder / 'box_depth_diagnosis.json').write_text(json.dumps(region_comparison, indent=2) + '\n', encoding='utf-8')
    (folder / 'report.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(tracks=len(tracks), held_out_consistent=sum(t['held_out_consistent'] for t in tracks),
                          summary=summary, flow_summary=flow_summary,
                          region_comparison={k: v for k, v in region_comparison.items() if k != 'point_results'},
                          flow_counts={k: {a: b for a, b in v.items() if a != 'steps'} for k, v in flow_counts.items()},
                          pose_probe={k: v for k, v in pose_probe.items() if k not in ('calibration_tracks', 'validation_tracks', 'eligible_original_track_indices', 'validation_residuals')}), indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--train', type=int, nargs='+', default=[7, 9, 10, 11])
    parser.add_argument('--held-out', type=int, default=12)
    args = parser.parse_args()
    run(args.directory, args.train, args.held_out)
