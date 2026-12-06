"""Evaluate the fixed four-view comparison without changing geometry to fit references."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates
from tools.geometry.comparison_geometry import similarity_from_centers, similarity_from_camera_frames, camera_centers, backproject, grid_faces
from tools.geometry.depth_fusion import camera_matrix
from tools.experiments.refine_local_structure import evaluate, save_mesh
from tools.experiments.render_structure_review import shaded

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'pc-viewer'))
from live_scan import decode_packet, input_quality
OUT = ROOT / '.local-output/da3-comparison'
SCAN = ROOT / '.local-output/live-scans/dc2139749b474e0cba266031deb06879'
TRAIN = [6, 13, 20, 30]


def stats(values):
    a = np.asarray(values, float)
    return dict(count=int(a.size), median=float(np.median(a)), p95=float(np.percentile(a, 95)),
                min=float(a.min()), max=float(a.max())) if a.size else None


def sample_world(depth, k, e, uv):
    x, y = np.asarray(uv) * [depth.shape[1]/640, depth.shape[0]/360]
    z = float(map_coordinates(depth, [[y], [x]], order=1, mode='nearest')[0])
    c = np.array([(x-k[0, 2])*z/k[0, 0], (y-k[1, 2])*z/k[1, 1], z])
    return (c-e[:3, 3]) @ e[:3, :3]


def run():
    selection = json.loads((SCAN / 'objects/region_review.json').read_bytes())
    views = {}
    for seq in TRAIN+[37]:
        data = decode_packet((SCAN / f'{seq:04d}.rsc').read_bytes())
        objects = json.loads((SCAN / f'objects/{seq:04d}/detections.json').read_bytes())['objects']
        obj = next(o for o in objects if o['index'] == selection['object_indices'][str(seq)])
        mask = np.asarray(Image.open(SCAN / f'objects/{seq:04d}' / obj['mask'])) > 0
        views[seq] = dict(metadata=data[0], mask=mask, depth=data[1:4], decoded=data)
    box = json.loads((SCAN / 'structure/rgb_geometry/box_depth_diagnosis.json').read_bytes())
    reference = json.loads((SCAN / 'structure/rgb_geometry/report.json').read_bytes())
    plane = np.array(box['desk_plane'])
    desk_tracks = [t for t in reference['tracks'] if t['held_out_consistent'] and
                   sum(o['sequence'] in TRAIN and o['category'] == 'desk' for o in t['observations']) >= 3]
    expected_e = np.array([camera_matrix(views[s]['metadata'])[1] for s in TRAIN])
    expected_centers = camera_centers(expected_e)
    methods = {}
    last = 0
    begin = time.perf_counter()
    ar_frames = []
    raw_counts = []
    for seq in TRAIN:
        m, full, raw, conf, *_ = views[seq]['decoded']
        quality = input_quality(m, full, raw, conf, last)
        strong = (raw >= 200) & (raw <= 5000) & (conf >= 128) & quality['new_raw'] & (abs(quality['raw_age_ms']) <= 2000)
        depth = np.where(strong, raw, np.where((full >= 200) & (full <= 5000), full, 0)).astype(float)*.001
        k, e = camera_matrix(m)
        ar_frames.append((depth, k, e)); raw_counts.append(int(strong.sum()))
        last = max(last, int(m['raw_timestamp_ns']))
    methods['arcore'] = dict(frames=ar_frames, scale=1., rotation=np.eye(3), translation=np.zeros(3),
                             baseline_prepare_seconds=time.perf_counter()-begin, strong_raw_pixels=raw_counts)
    validation = dict(hybrid_extrinsics_match=False, hybrid_intrinsics_match=False, processed_image_errors=[])
    for name in ['da3', 'da3_camera_frames', 'hybrid']:
        with np.load(OUT / f'{"da3" if name.startswith("da3") else name}.npz') as a:
            arrays = {k: a[k].copy() for k in a.files}
        e = arrays['extrinsics']; k = arrays['intrinsics']; depth = arrays['depth']
        if name.startswith('da3'):
            scale, rotation, translation, residual, singular = similarity_from_centers(camera_centers(e), expected_centers)
            if name == 'da3_camera_frames':
                scale, rotation, translation, residual = similarity_from_camera_frames(e, expected_e)
            orientation_errors = []
            for predicted, expected in zip(e, expected_e):
                relative = expected[:3,:3]@rotation@predicted[:3,:3].T
                orientation_errors.append(float(np.rad2deg(np.arccos(np.clip((np.trace(relative)-1)/2,-1,1)))))
            alignment = dict(scale=scale, camera_center_residual_m=residual.tolist(),
                             camera_orientation_errors_degrees=orientation_errors,
                             rotation_basis='training_camera_orientations' if name=='da3_camera_frames' else 'training_camera_centers_only',
                             trajectory_singular_values=singular.tolist(),
                             native_camera_centers=camera_centers(e).tolist(),
                             target_camera_centers_m=expected_centers.tolist(),
                             evaluation_only=True, metric_scale_independently_recovered=False)
        else:
            scale, rotation, translation = 1., np.eye(3), np.zeros(3)
            alignment = dict(input_poses_and_intrinsics_provided=True, metric_scale_independently_recovered=False)
            validation['hybrid_extrinsics_match'] = bool(np.allclose(e, expected_e[:, :3], atol=1e-6))
            expected_k = np.array([camera_matrix(views[s]['metadata'])[0] for s in TRAIN])
            expected_k[:, 0] *= depth.shape[2]/160
            expected_k[:, 1] *= depth.shape[1]/90
            validation['hybrid_intrinsics_match'] = bool(np.allclose(k, expected_k, atol=1e-4))
        # The model API promises original input order. Verify processed RGB order and resize.
        for i, seq in enumerate(TRAIN):
            rgb = Image.open(SCAN / f'objects/{seq:04d}/reference.png').convert('RGB')
            # Approximate PIL resize checks view order, not exact OpenCV preprocessing.
            resized = np.asarray(rgb.resize((504,280),Image.Resampling.BOX))
            error = float(abs(resized.astype(float)-arrays['processed_images'][i]).mean())
            if error > 8: raise ValueError('Unexpected processed image/view order')
            validation['processed_image_errors'].append(dict(method=name, sequence=seq, approximate_resize_mean_abs_rgb_255=error))
        methods[name] = dict(frames=list(zip(depth, k, e)), scale=scale, rotation=rotation,
                             translation=translation, alignment=alignment)
    assert validation['hybrid_extrinsics_match'] and validation['hybrid_intrinsics_match'], validation
    # All points below use input views only; no held-out RGB enters alignment or geometry.
    result = dict(training_sequences=TRAIN, held_out_sequence=37, independent_physical_truth=False,
                  user_dimensions_used=False, common_grid=[160,90], mesh_jump_m=.06,
                  reference_box_height_cm=box['box_height_above_rgb_desk_median_cm'],
                  reference_desk_tracks=len(desk_tracks), validation=validation, methods={})
    for name, method in methods.items():
        def transform(p): return method['scale']*np.asarray(p)@method['rotation'].T+method['translation']
        def point(seq, uv): return transform(sample_world(*method['frames'][TRAIN.index(seq)], uv))
        desk_points = [point(o['sequence'], o['uv']) for t in desk_tracks for o in t['observations']
                       if o['sequence'] in TRAIN and o['category'] == 'desk']
        desk_points = np.asarray(desk_points)
        mean = desk_points.mean(0)
        _, _, vt = np.linalg.svd(desk_points-mean, full_matrices=False)
        normal = vt[-1]
        if normal @ plane[:3] < 0: normal = -normal
        own_plane = np.r_[normal, -normal@mean]
        box_points, residuals, scatter, per_track = [], [], [], []
        for t in box['point_results']:
            pts = np.array([point(o['sequence'], o['uv']) for o in t['observations'] if o['sequence'] in TRAIN])
            box_points.extend(pts)
            residuals.extend(np.linalg.norm(pts-t['point'], axis=1)*100)
            radius = np.linalg.norm(pts-pts.mean(0), axis=1)*100
            scatter.extend(radius)
            per_track.append(dict(reference=t['point'], measured=pts.tolist(), radius_cm=radius.tolist()))
        box_points = np.array(box_points)
        category_checks = {}
        for category in ['desk','other']:
            errors, radii, track_count = [], [], 0
            for track in reference['tracks']:
                obs = [o for o in track['observations'] if o['sequence'] in TRAIN and o['category']==category]
                if not track['held_out_consistent'] or len(obs)<3: continue
                points = np.array([point(o['sequence'],o['uv']) for o in obs])
                errors.extend(np.linalg.norm(points-track['point'],axis=1)*100)
                radii.extend(np.linalg.norm(points-points.mean(0),axis=1)*100)
                track_count += 1
            category_checks[category] = dict(tracks=track_count, point_distance_to_rgb_reference_cm=stats(errors),
                                             cross_view_radius_cm=stats(radii))
        vertices, faces = [], []
        for depth, k, e in method['frames']:
            y, x = np.indices((90,160)); h,w=depth.shape
            common = map_coordinates(depth, [y*h/90, x*w/160], order=1, mode='nearest')
            common_k = k.copy(); common_k[0] *= 160/w; common_k[1] *= 90/h
            points = transform(backproject(common, common_k, e))
            f = grid_faces(common*method['scale']) + sum(len(v) for v in vertices)
            vertices.append(points); faces.append(f)
        vertices, faces = np.vstack(vertices), np.vstack(faces)
        mesh = OUT / f'{name}.ply'; save_mesh(mesh,vertices,faces)
        held = evaluate(vertices, faces, views[37], plane, views[37]['metadata'])
        held_own = evaluate(vertices, faces, views[37], own_plane, views[37]['metadata'])
        row = dict(box_height_over_rgb_desk_cm=stats((box_points@plane[:3]+plane[3])*100),
                   box_height_over_own_desk_cm=stats((box_points@own_plane[:3]+own_plane[3])*100),
                   box_point_distance_to_rgb_reference_cm=stats(residuals),
                   same_feature_cross_view_radius_cm=stats(scatter),
                   desk_distance_to_rgb_plane_cm=stats((desk_points@plane[:3]+plane[3])*100),
                   desk_absolute_residual_to_own_plane_cm=stats(abs(desk_points@normal+own_plane[3])*100),
                   own_desk_plane=own_plane.tolist(), desk_tilt_vs_rgb_degrees=float(np.rad2deg(np.arccos(np.clip(normal@plane[:3],-1,1)))),
                   held_out_rgb_plane=held, held_out_own_plane=held_own, per_track=per_track,
                   alignment=method.get('alignment'), strong_raw_pixels=method.get('strong_raw_pixels'))
        row['additional_sparse_rgb_checks'] = category_checks
        result['methods'][name] = row
        print(name, json.dumps({k:v for k,v in row.items() if k not in ['per_track','own_desk_plane']}),flush=True)
    result['artifacts'] = [dict(path=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in OUT.glob('*.npz')]
    (OUT / 'analysis.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    render(views, result)


def render(views, result):
    m = views[37]['metadata']
    images = [Image.open(io.BytesIO(views[37]['decoded'][-1])).convert('RGB')]
    images += [shaded(OUT / f'{n}.ply', m) for n in ['arcore','da3_camera_frames','hybrid']]
    # Native camera is sideways; preserve the same image transformation in all columns.
    a=m['texture_to_view_affine']; turns=round(np.arctan2(a[3],a[0])/(np.pi/2))%4
    mask = Image.fromarray(views[37]['mask']).rotate(-90*turns,expand=True)
    l,t,r,b=mask.getbbox(); cx,cy=(l+r)/2,(t+b)/2
    side=max(r-l,b-t)+80; crop=tuple(map(int,(cx-side/2,cy-side/2,cx+side/2,cy+side/2)))
    canvas = Image.new('RGB',(1440,640),'#101b2a');d=ImageDraw.Draw(canvas)
    font='C:/Windows/Fonts/malgun.ttf'; title=ImageFont.truetype(font,26); text=ImageFont.truetype(font,19)
    d.text((24,16),'같은 4장으로 만든 실제 형상 · 입력에서 제외한 37번 시점',font=title,fill='white')
    labels=['실제 사진','ARCore','DA3 단독 · 평가용 자세 정합','ARCore 자세 + DA3']
    for i,(im,label) in enumerate(zip(images,labels)):
        x=20+i*355;d.text((x,70),label,font=text,fill='white')
        canvas.paste(im.rotate(-90*turns,expand=True).crop(crop).resize((335,335),Image.Resampling.NEAREST),(x,110))
        if i:
            row=result['methods'][['arcore','da3_camera_frames','hybrid'][i-1]]
            d.text((x,464),f"상자 특징점 높이: {row['box_height_over_rgb_desk_cm']['median']:.1f} cm",font=text,fill='#d3dfeb')
            d.text((x,500),f"RGB 참조점 거리: {row['box_point_distance_to_rgb_reference_cm']['median']:.1f} cm",font=text,fill='#d3dfeb')
    d.text((24,554),'새 평활화·상자 피팅·숨은 면 채우기 없음. 색칠 대신 단색 법선 음영으로 형상을 비교.',font=text,fill='#c2d3e2')
    d.text((24,590),'RGB 참조는 ARCore 자세에 의존하며 실측 정답이 아니다. DA3 단독의 cm는 외부 축척 정합 후 수치.',font=text,fill='#edc690')
    canvas.save(OUT / 'comparison.png')


if __name__ == '__main__': run()
