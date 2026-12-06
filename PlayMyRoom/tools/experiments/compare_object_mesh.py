"""Register a generated object mesh from training views and compare it in held views."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import sys

import numpy as np
import open3d as o3d
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from tools.geometry.shape_geometry import rays_world

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pc-viewer'))
from live_scan import decode_packet, input_quality


def read_view(scan, tracking, seq, track, polygon, last_raw):
    meta, full, raw, conf, _, jpeg = decode_packet((scan / f'{seq:04d}.rsc').read_bytes())
    if meta['sequence'] != seq or meta.get('pose_reference_id') != scan.name:
        raise ValueError(f'Frame {seq} has a different capture reference')
    quality = input_quality(meta, full, raw, conf, last_raw)
    photo = Image.open(BytesIO(jpeg)).convert('RGB')
    if polygon:
        mask = Image.new('1', photo.size).rotate(-90, expand=True)
        ImageDraw.Draw(mask).polygon([tuple(xy) for xy in polygon], fill=1)
        mask = mask.rotate(90, expand=True)
    else:
        with Image.open(tracking / f'{seq:04d}-id{track}.png') as mask_file:
            mask = mask_file.convert('L')
    region = np.asarray(mask) > 0
    if photo.size != mask.size or not region.any():
        raise ValueError(f'Frame {seq} needs a nonempty native-resolution mask')
    depth = raw * .001
    valid = ((conf >= 128) & (depth >= .2) & (depth <= 3.5)
             & (quality['status'] in ('RAW_AND_FULL', 'RAW_ONLY')))
    du, dv = np.meshgrid(np.arange(raw.shape[1]), np.arange(raw.shape[0]))
    xy = np.column_stack((du.ravel() * photo.width / raw.shape[1], dv.ravel() * photo.height / raw.shape[0]))
    x, y = np.rint(xy).astype(int).T
    raw_inside = binary_erosion(region, iterations=4)[y,x] & valid.ravel()
    raw_outside = ~binary_dilation(region, iterations=4)[y,x] & valid.ravel()
    return dict(meta=meta, photo=photo, region=region, depth=depth.ravel(), raw_inside=raw_inside,
                raw_outside=raw_outside, raw_rays=make_rays(xy,meta), sequence=seq)


def make_rays(uv, meta):
    direction = rays_world(uv, meta)
    origin = np.broadcast_to(meta['camera_translation_m'], direction.shape)
    return np.column_stack((origin,direction))


def pixels_in_region(region, pad, stride):
    y, x = np.where(region)
    x0 = max(0, x.min() - pad)
    x1 = min(region.shape[1], x.max() + pad + 1)
    y0 = max(0, y.min() - pad)
    y1 = min(region.shape[0], y.max() + pad + 1)
    u, v = np.meshgrid(np.arange(x0,x1,stride), np.arange(y0,y1,stride))
    return np.column_stack((u.ravel(),v.ravel()))


def ray_scene(mesh):
    if not mesh.has_triangles():
        raise ValueError('The mesh has no triangles')
    scene = o3d.t.geometry.RaycastingScene(nthreads=2)
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    return scene


def cast(scene, rays):
    result = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)), nthreads=2)
    return result['t_hit'].numpy(), result['primitive_normals'].numpy()


def iou(actual,predicted):
    return float((actual & predicted).sum() / max(1,(actual | predicted).sum()))


def fitting_view(frame):
    region = frame['region']
    pixels = pixels_in_region(region,28,4)
    x,y = pixels.T
    sample_count = len(pixels)
    selected = frame['raw_inside']
    raw = frame['raw_rays'][selected]
    paired = np.concatenate((make_rays(pixels,frame['meta']),raw))
    return paired,sample_count,region[y,x],frame['depth'][selected]


def align(candidate, training):
    observed = []
    for frame in training:
        selected = frame['raw_inside']
        rays = frame['raw_rays'][selected]
        observed.append(rays[:,:3] + rays[:,3:] * frame['depth'][selected,None])
    if min(len(points) for points in observed) < 35:
        raise ValueError('Not enough high-confidence depth inside the object in each fitting view')
    lo,hi = np.quantile(np.concatenate(observed),[.02,.98],axis=0)
    center = (lo + hi) / 2
    bbox = candidate.get_axis_aligned_bounding_box()
    canonical_center = np.asarray(bbox.get_center())
    height = float(bbox.get_extent()[2])
    if height <= 0:
        raise ValueError('No up-axis extent in the generated mesh')
    scale0 = (hi[1]-lo[1]) / height
    if scale0 <= 0:
        raise ValueError('Cannot estimate object scale from depths')

    forward = np.asarray(training[0]['meta']['camera_translation_m']) - center
    forward[1] = 0
    forward /= np.linalg.norm(forward)
    up = np.array([0.,1.,0.])
    base_rotation = np.column_stack((forward,np.cross(up,forward),up))
    scene = ray_scene(candidate)
    samples = [fitting_view(frame) for frame in training]

    def transform(params):
        translation = center + params[:3]
        rotation = Rotation.from_euler('yxz',params[3:6]).as_matrix() @ base_rotation
        return scale0 * np.exp(params[6]),rotation,translation

    def loss(params):
        scale,rotation,translation = transform(params)
        errors = []
        for rays,num_mask,mask,raw in samples:
            local_o = (rays[:,:3]-translation) @ rotation / scale + canonical_center
            local_d = rays[:,3:] @ rotation / scale
            depths,_ = cast(scene,np.column_stack((local_o,local_d)))
            silhouette = iou(mask,np.isfinite(depths[:num_mask]))
            depth_error = np.minimum(abs(raw-depths[num_mask:]),.15).mean() / .10
            errors.append((1-silhouette) + depth_error)
        return float(np.mean(errors))

    results = []
    for yaw in (-np.pi/2,0,np.pi/2,np.pi):
        start = np.array([0,0,-.015,yaw,0,0,0.])
        bounds = [(-.09,.09)]*3 + [(yaw-1.,yaw+1.),(-.25,.25),(-.25,.25),(-.4,.4)]
        trial = minimize(loss,start,method='Powell',bounds=bounds,options={'maxfev':460,'xtol':.001,'ftol':.003})
        results.append(trial)
    best = min(results,key=lambda trial:trial.fun)
    scale,rotation,translation = transform(best.x)
    candidate.vertices = o3d.utility.Vector3dVector((np.asarray(candidate.vertices)-canonical_center) @ rotation.T * scale + translation)
    candidate.compute_vertex_normals()
    return dict(scale=float(scale), rotation=rotation.tolist(), translation_m=translation.tolist(),
                canonical_center=canonical_center.tolist(), objective=float(best.fun), starts=[float(x.fun) for x in results],
                fitting_depth_samples=[len(x) for x in observed], dimensions_m=candidate.get_axis_aligned_bounding_box().get_extent().tolist())


def assess(view, scenes):
    photo = view['photo']
    y,x = np.indices((photo.height,photo.width))
    rays = make_rays(np.column_stack((x.ravel(),y.ravel())),view['meta'])
    actual = view['region'].ravel()
    out = {}
    original = np.asarray(photo)
    tint = original.reshape(-1,3).copy()
    tint[actual] = .55*tint[actual] + .45*np.array([143,209,200])
    panels = [photo,Image.fromarray(tint.reshape(original.shape))]
    crop = view['region'].copy().ravel()
    for name,scene in scenes.items():
        distances,normals = cast(scene,rays)
        visible = np.isfinite(distances)
        crop |= visible
        raw_depth,_ = cast(scene,view['raw_rays'])
        inside,outside = view['raw_inside'],view['raw_outside']
        error = abs(raw_depth[inside]-view['depth'][inside])
        tested = np.isfinite(raw_depth) & outside
        intrusive = tested & (raw_depth + .05 < view['depth'])
        out[name] = dict(mask_iou=iou(actual,visible), expected_raw=int(inside.sum()),
                         raw_within_5cm=int((error<=.05).sum()),
                         raw_within_5cm_fraction=float((error<=.05).sum()/max(1,inside.sum())),
                         background_raw_hits=int(tested.sum()),background_intrusions=int(intrusive.sum()))
        shade = np.full((len(rays),3),[23,32,43],dtype=np.uint8)
        illumination = np.clip(.38+.61*abs(normals[visible] @ [.45,.68,.55]),.38,1.)
        shade[visible] = illumination[:,None]*[206,219,228]
        panels.append(Image.fromarray(shade.reshape(original.shape)))
    box = Image.fromarray(crop.reshape(view['region'].shape)).rotate(-90,expand=True).getbbox()
    panel_size = panels[0].rotate(-90,expand=True).size
    x0,y0,x1,y1 = box
    box = (max(0,x0-15),max(0,y0-15),min(panel_size[0],x1+15),min(panel_size[1],y1+15))
    return out,[panel.rotate(-90,expand=True).crop(box) for panel in panels]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('scan','tracking','plan','candidate','baseline','baseline_alignment','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    trial = json.loads(args.plan.read_bytes())
    train,held = trial['training'],trial['held']
    if len(train)<2 or not held or set(train)&set(held) or trial['generation_view'] not in train:
        raise ValueError('Use at least two fitting frames and disjoint held frames')
    frames = {}
    last_raw = 0
    for seq in sorted(set(train+held)):
        frame = read_view(args.scan,args.tracking,seq,trial['instance_id'],trial['upright_polygons'].get(str(seq)),last_raw)
        last_raw = max(last_raw,int(frame['meta']['raw_timestamp_ns']))
        frames[seq] = frame
    candidate = o3d.io.read_triangle_mesh(str(args.candidate))
    prior = o3d.io.read_triangle_mesh(str(args.baseline))
    alignment = json.loads(args.baseline_alignment.read_bytes())
    prior.vertices = o3d.utility.Vector3dVector(alignment['scale'] * np.asarray(prior.vertices) @ np.asarray(alignment['rotation']).T + alignment['offset_m'])
    fitted = align(candidate,[frames[s] for s in train])
    args.output.mkdir(parents=True,exist_ok=False)
    for mesh,name in [(prior,'prior-room.ply'),(candidate,'generated-room.ply')]:
        mesh.compute_vertex_normals()
        if not o3d.io.write_triangle_mesh(str(args.output/name),mesh):
            raise RuntimeError(f'Could not save {name}')
    scenes = {'prior':ray_scene(prior),'candidate':ray_scene(candidate)}
    report = dict(training=train,held=held,generation_view=trial['generation_view'],registration=fitted,views={})
    panel_w,panel_h = 244,369
    canvas = Image.new('RGB',(panel_w*4,42+panel_h*len(held)),'#151e26')
    draw = ImageDraw.Draw(canvas)
    for col,label in enumerate(('Held photo','Reference mask','Existing item mesh','TripoSR candidate')):
        draw.text((col*panel_w+10,10),label,fill='white',font_size=17)
    for row,seq in enumerate(held):
        metrics,panels = assess(frames[seq],scenes)
        report['views'][seq] = metrics
        y = 42 + row*panel_h
        for col,im in enumerate(panels):
            im = ImageOps.contain(im,(panel_w-12,panel_h-30))
            canvas.paste(im,(col*panel_w+(panel_w-im.width)//2,y))
        draw.text((12,y+panel_h-24),f'Held frame {seq}',fill='white',font_size=14)
    report['replacement_gate'] = all(v['candidate']['mask_iou'] > v['prior']['mask_iou']
                                     and v['candidate']['raw_within_5cm_fraction'] > v['prior']['raw_within_5cm_fraction']
                                     and v['candidate']['background_intrusions'] <= v['prior']['background_intrusions']
                                     for v in report['views'].values())
    canvas.save(args.output/'comparison.jpg',quality=94)
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
