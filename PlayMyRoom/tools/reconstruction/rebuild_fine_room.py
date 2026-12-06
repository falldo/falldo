"""Reconstruct fine room voxels and test photo silhouettes for thin supports."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree

from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.reconstruction.rebuild_room_from_depth_votes import depth_returns, free_views
from tools.reconstruction.reconstruct_room_surfaces import evaluate_room, reconstruction_inputs, voxelize_surface
from tools.reconstruction.reconstruct_visible_surface import observed_views
from tools.objects.refine_registered_furniture import existing_room
from tools.objects.refine_voxel_objects import face_owners, object_label_runs
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def bridge_supported_components(anchors, eligible, votes):
    """Accept a narrow, silhouette-supported path between two observed pieces."""
    connected = ndimage.generate_binary_structure(3,3)
    parts, count = ndimage.label(anchors,structure=connected)
    sizes = np.bincount(parts.ravel(),minlength=count+1)
    border = anchors & ndimage.binary_dilation(eligible,structure=connected)
    endpoints = np.argwhere(border)
    indices = parts[tuple(endpoints.T)]
    reliable = sizes[indices]>=5
    endpoints,indices = endpoints[reliable],indices[reliable]
    groups = {ident:endpoints[indices==ident] for ident in np.unique(indices)}
    trees = {ident:cKDTree(group) for ident,group in groups.items()}
    paths = np.zeros_like(eligible)
    for a,b in combinations(groups,2):
        left,right = groups[a],groups[b]
        distances,near = trees[b].query(left,k=min(4,len(right)),distance_upper_bound=14.)
        distances = distances.reshape(len(left),-1)
        near = near.reshape(len(left),-1)
        pairs = np.argwhere((distances>=2.)&(distances<=14.))
        if not len(pairs):
            continue
        lengths = distances[tuple(pairs.T)]
        for i,j in pairs[np.argsort(lengths)[:32]]:
            start,finish = left[i],right[near[i,j]]
            steps = int(np.ceil(np.linalg.norm(start-finish)*2))
            line = np.unique(np.rint(np.linspace(start,finish,steps+1)).astype(int),axis=0)
            positions = tuple(line.T)
            spans = eligible[positions]
            if spans.any() and (spans | anchors[positions]).all() and votes[positions][spans].min()>=3:
                paths[tuple(line[spans].T)] = True
                break
    # A missing bridge occupies only its supported path. Broad silhouette
    # overlap by itself is insufficient evidence for thickness.
    return paths.ravel()


def project(points, view):
    """Project room positions into a registered, cropped photo and depth map."""
    rays = view['directions']
    h, w = view['depth'].shape
    dx, dy = (rays[0,-1]-rays[0,0])/(w-1), (rays[-1,0]-rays[0,0])/(h-1)
    sx, sy = np.linalg.norm(dx), np.linalg.norm(dy)
    right, down = dx/sx, dy/sy
    down = down-(down@right)*right
    down /= np.linalg.norm(down)
    camera = (points-view['eye'])@np.stack((right,down,np.cross(right,down))).T
    depth = camera[:,2]
    idx = np.flatnonzero(depth>.05)
    origin = np.array([right@rays[0,0]/sx,down@rays[0,0]/sy])
    u,v = np.rint(camera[idx,:2]/depth[idx,None]/[sx,sy]-origin).astype(int).T
    inside = (u>=0)&(u<w)&(v>=0)&(v<h)
    return idx[inside], u[inside], v[inside], depth[idx[inside]]


def supported_silhouettes(directory, size, occupied):
    """Infer short missing support spans from overlapping instance silhouettes."""
    manifest = json.loads((directory/'views.json').read_bytes())
    floor = manifest['floor']
    views, observations = [], []
    for item in manifest['training']:
        with np.load(directory/(item['key']+'.npz')) as data:
            view = {key:data[key] for key in ('eye','region','depth','directions','preview')}
        depth = view['depth']
        xyz = view['eye'] + view['directions']*depth[:,:,None]
        pick = view['region'] & (depth>.1) & (xyz[:,:,1]>floor+.035) & (xyz[:,:,1]<floor+.34)
        observations.append(xyz[pick])
        view['tolerant'] = ndimage.binary_dilation(view['region'],iterations=1)
        views.append(view)
    points = np.concatenate(observations)
    if len(points)<30:
        return np.empty((0,3),int), np.empty((0,3))
    lower,upper = np.floor(np.quantile(points,[.015,.985],axis=0)/size).astype(int)
    lower -= 2
    upper += 2
    lower[1] = int(np.floor((floor+.04)/size))
    if np.prod(upper-lower+1)>1_000_000:
        raise ValueError(f'Instance support region is too large in {directory}')
    dims = tuple(upper-lower+1)
    cells = np.indices(dims).reshape(3,-1).T+lower
    centers = (cells+.5)*size
    near,_ = cKDTree(points).query(centers)
    is_existing = np.zeros(dims,dtype=bool)
    inside = ((occupied>=lower)&(occupied<=upper)).all(axis=1)
    is_existing[tuple((occupied[inside]-lower).T)] = True
    is_existing = is_existing.ravel()
    positive, negative = np.zeros((2,len(cells)),dtype=int)
    rgb_sum = np.zeros((len(cells),3))
    for view in views:
        idx,u,v,d = project(centers,view)
        known = view['depth'][v,u]
        foreground = view['region'][v,u]
        agrees = foreground & ((known<=.1)|(d<=known+2*size))
        through = ~view['tolerant'][v,u] & (known>d+2*size)
        positive[idx[agrees]] += 1
        negative[idx[through]] += 1
        rgb_sum[idx[agrees]] += view['preview'][v[agrees],u[agrees]]
    # Require three agreeing views and limited contradictory looks. Dilating
    # the result into a shared silhouette can fill empty space between parts.
    trial = (positive>=3)&(negative*3<=positive)&(near<=.105)&~is_existing
    anchor = (is_existing & (near<1.2*size) & (positive>=2) & (negative<=positive)).reshape(dims)
    trial = bridge_supported_components(anchor,trial.reshape(dims),positive.reshape(dims))
    print(directory.name,'support candidates',int(trial.sum()),flush=True)
    return cells[trial],rgb_sum[trial]/(positive[trial,None]*255)


def confirmed_structure(base, meta, cells, old, old_colors, training, fine):
    """Preserve existing structure coverage and recover only supported room surfaces."""
    _,_,_,archived = existing_room(base,meta)
    coarse = meta['voxel_size_in_source_units']
    origin = np.asarray(meta['voxel_grid_origin'])
    basis = np.asarray(meta['voxel_grid_to_world_rotation'])
    parent = np.floor((cells+.5)*fine/coarse).astype(int)
    known = set(map(tuple,parent))
    flat = sorted((p for p in meta['room_grid_planes'] if abs(np.asarray(p['normal'])@basis[:,1])>.95),
                  key=lambda p: np.asarray(p['center'])@basis[:,1])
    planes = flat[:1]+flat[-1:]+[p for p in meta['room_grid_planes'] if abs(np.asarray(p['normal'])@basis[:,1])<.15]
    colors = dict(zip(map(tuple,old),old_colors))
    additions = {}
    preserved = np.zeros(len(old),dtype=bool)
    ratio = round(coarse/fine)
    for p in planes:
        normal = np.asarray(p['normal'])@basis
        point = (np.asarray(p['center'])-origin)@basis
        axis = np.argmax(abs(normal))
        if abs(normal[axis])<.985:
            continue
        preserved |= abs(((old+.5)*coarse-point)@normal)<.55*coarse
        missing = (archived | colors.keys()) - known
        query = np.array(sorted(missing),dtype=int).reshape(-1,3)
        query = query[abs(((query+.5)*coarse-point)@normal)<.68*coarse]
        if not len(query):
            continue
        centers = (query+.5)*coarse
        tangent = np.delete(np.arange(3),axis)
        # Keep the projected plane height near the recorded plane center.
        centers[:,axis] -= ((centers-point)@normal)/normal[axis]
        observed = observed_views(centers,training,.70*coarse).sum(axis=1)
        eligible = np.fromiter((tuple(q) in colors for q in query),bool,len(query)) | (observed>=2)
        clear = free_views(query,training,coarse)==0
        repeat = np.indices((ratio,ratio)).reshape(2,-1).T
        for cell in query[eligible&clear]:
            tile = np.repeat((cell*ratio)[None,:],len(repeat),axis=0)
            tile[:,tangent] += repeat
            tile[:,axis] += ratio//2
            for key in map(tuple,tile):
                additions[key] = colors.get(tuple(cell), [.66,.65,.62])
    offsets = np.indices((ratio,ratio,ratio)).reshape(3,-1).T
    for cell,color in zip(old[preserved],old_colors[preserved]):
        additions.update((key,color) for key in map(tuple,cell*ratio+offsets))
    return additions,int(preserved.sum())


def run(base,source,reader,manifest,original,baseline,labels,output,instance):
    meta,training,held,_ = reconstruction_inputs(base,source,reader,manifest)
    coarse = meta['voxel_size_in_source_units']
    size = coarse / 2
    mesh = o3d.io.read_triangle_mesh(str(original/'observed-surfaces.ply'))
    cells,colors,_ = voxelize_surface(mesh,size)
    with np.load(baseline/'voxels.npz') as data:
        before,before_colors = data['cells'],data['colors']
        previous_connections = data['inferred']
    saved = dict(zip(map(tuple,cells),colors))
    base_set = set(map(tuple,before))
    old_parent = set(map(tuple,cells//2))
    restored = base_set-old_parent
    hits,votes,palette = depth_returns(training,size)
    add = (votes>=2)&np.fromiter((tuple(cell) in restored for cell in hits//2),bool,len(hits))
    saved.update(zip(map(tuple,hits[add]),palette[add]))
    room_add, preserved = confirmed_structure(base,meta,np.array(list(saved)),before,before_colors,training,size)
    saved.update(room_add)
    inferred = set()
    prior_colors = dict(zip(map(tuple,before),before_colors))
    offsets = np.indices((2,2,2)).reshape(3,-1).T
    for cell in previous_connections:
        for child in map(tuple,2*cell+offsets):
            if child not in saved:
                saved[child] = prior_colors[tuple(cell)]
                inferred.add(child)
    carried = len(inferred)
    for directory in instance:
        supported,rgb = supported_silhouettes(directory,size,np.array(list(saved)))
        saved.update(zip(map(tuple,supported),rgb))
        inferred.update(map(tuple,supported))
    result_cells = np.array(sorted(saved))
    result_colors = np.array([saved[tuple(cell)] for cell in result_cells])
    geometry = exposed_voxel_surface(result_cells,result_colors,np.zeros(3),size)
    old_mesh = exposed_voxel_surface(before,before_colors,np.zeros(3),coarse)
    metrics = evaluate_room(old_mesh,geometry,held,coarse)
    output.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(output/'voxels.npz',cells=result_cells,colors=result_colors,size=size,
                        inferred=np.array(sorted(inferred),int).reshape(-1,3))
    report = dict(size=size,voxels=len(result_cells),structure_cells=len(room_add),inferred=len(inferred),
                  carried_connections=carried,preserved_structure_parents=preserved,
                  observed_detail=int(add.sum()),comparison=metrics,instance_inputs=[str(path) for path in instance])
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print({k:v for k,v in report.items() if k not in ('comparison','instance_inputs')},flush=True)
    export(base,labels,output,meta,geometry,coarse,size,len(result_cells),inferred)


def export(base, labels, output, metadata, mesh, coarse, size, voxel_count, inferred, *, added_labels=None):
    origin = np.asarray(metadata['voxel_grid_origin'])
    basis = np.asarray(metadata['voxel_grid_to_world_rotation'])
    grid = np.rint(np.asarray(mesh.vertices).reshape(-1,4,3)/size).astype(int)
    owners,_ = face_owners(grid)
    label_meta = json.loads((labels/'viewer/viewer.json').read_bytes())
    with np.load(labels/'instances.npz') as data:
        tag_lookup = {tuple(cell):ident for cell,ident in zip(data['cells'],data['voxel_ids']) if ident}
    face_ids = [tag_lookup.get(tuple(cell),0) for cell in np.floor((owners+.5)*size/coarse).astype(int)]
    if added_labels:
        face_ids = [added_labels.get(tuple(cell), ident) for cell, ident in zip(owners, face_ids)]
    recognized = {item['id'] for item in label_meta['object_labels']}
    face_ids = np.array([ident if ident in recognized else 0 for ident in face_ids])
    mesh.vertices = o3d.utility.Vector3dVector(origin+np.asarray(mesh.vertices)@basis.T)
    folder = output/'viewer'
    write_surface_assets(mesh,base,folder)
    keys = ('capture_view','display_up','start_at_capture','voxel_grid_origin','voxel_grid_to_world_rotation')
    meta = {key:metadata[key] for key in keys if key in metadata}
    meta.update(points=len(mesh.vertices),triangles=len(mesh.triangles),voxel_count=voxel_count,
                voxel_size_in_source_units=size,object_label_runs=object_label_runs(face_ids),
                object_labels=label_meta['object_labels'],
                inferred_surface_centers=(origin+((np.array(sorted(inferred)).reshape(-1,3)+.5)*size)@basis.T).tolist(),
                method='Fine observed room voxels and multi-view silhouette support')
    (folder/'viewer.json').write_text(json.dumps(meta,ensure_ascii=False),encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('base','source','reader','manifest','original','baseline','labels','output'):
        parser.add_argument(argument,type=Path)
    parser.add_argument('--instance',type=Path,action='append',default=[])
    run(**vars(parser.parse_args()))
