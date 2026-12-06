"""Repair object-labelled surfaces in an existing room voxel grid."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from tools.geometry.furniture_completion import propagate_labels
from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.objects.refine_registered_furniture import (check_held_views, existing_room, make_mesh, merge_with_room, register,
                                         repair_face_support)
from tools.objects.scan_furniture_voxels import associate, read_frames, samples, visibility
from tools.geometry.voxel_panel_gaps import bridge_panel_gaps
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


FACES = np.vstack((np.eye(3, dtype=int), -np.eye(3, dtype=int)))
EDGE_CORNERS = [(u,v) for u in FACES for v in FACES if u@v == 0]
OBJECT_NAMES = {'chair': '의자', 'desk': '책상', 'bookcase': '책장'}
OBJECT_COLORS = ('#e87764', '#69b9df', '#80c487', '#daad59', '#ba9ae7', '#51c2b0', '#e998bd',
                 '#a8bd57', '#6e9de7', '#d79567', '#d76ea3', '#90cec9', '#cda77b', '#89ada3')


def occupancy_grid(points):
    low = points.min(axis=0)-1
    local = points-low
    grid = np.zeros(tuple(local.max(axis=0)+2), bool)
    grid[tuple(local.T)] = True
    return grid, local


def components(points, *, diagonal=True):
    if not len(points):
        return
    grid, local = occupancy_grid(points)
    structure = np.ones((3, 3, 3), bool) if diagonal else ndimage.generate_binary_structure(3, 1)
    labels, _ = ndimage.label(grid, structure=structure)
    ids = labels[tuple(local.T)]
    counts = np.bincount(ids)
    # Group once rather than scanning the entire room for each component.
    ordered = np.argsort(ids, kind='stable')
    for indexes in np.split(ordered, np.cumsum(counts[1:])[:-1]):
        yield points[indexes]


def face_owners(faces):
    normals = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0]).astype(int)
    return faces.min(axis=1).astype(int)-normals.clip(0,1), normals


def edited_mesh(vertices, colors, adjacent, occupied, additions, removed, origin, basis, size):
    """Preserve exposed old faces and generate only faces changed by the edits."""
    final = (occupied-removed) | set(additions)
    lattice = np.rint((vertices-origin)@basis/size).astype(int)
    owners, _ = face_owners(lattice)
    keep = np.fromiter((tuple(owner) not in removed and tuple(neighbor) not in additions
                        for owner, neighbor in zip(owners, adjacent)), bool, len(owners))
    exposed_by_removal = {tuple(np.asarray(cell)+delta) for cell in removed for delta in FACES} & final
    new_owners = sorted(set(additions) | exposed_by_removal)
    if not new_owners:
        return make_mesh(vertices[keep], colors[keep]), owners[keep]
    new_set = set(new_owners)
    previous_faces = {}
    for owner, neighbor, color in zip(owners, adjacent, colors):
        key = tuple(owner)
        if key in new_set:
            previous_faces.setdefault(key, {})[tuple(neighbor)] = color
    # Expose all sides against the full final occupancy, including unchanged neighbors.
    expanded = sorted(new_set | ({tuple(np.asarray(cell)+delta) for cell in new_set for delta in FACES} & final))
    local = exposed_voxel_surface(np.array(expanded), np.zeros((len(expanded),3)), np.zeros(3), 1.)
    faces = np.asarray(local.vertices).reshape(-1,4,3)
    face_cells, normals = face_owners(faces)
    new_faces, new_colors, exported_owners = [], [], []
    for cell, face, neighbor in zip(face_cells, faces, face_cells+normals):
        key, other = tuple(cell), tuple(neighbor)
        if key not in new_set or other in final or other in previous_faces.get(key, {}):
            continue
        if key in additions:
            color = np.rint(additions[key]*255).astype('u1')
        else:
            choices = list(previous_faces.get(key, {}).values())
            color = np.rint(np.median(np.concatenate(choices), axis=0)).astype('u1') if choices else [128]*3
        new_faces.append(origin+(face*size)@basis.T)
        new_colors.append(np.broadcast_to(color,(4,3)))
        exported_owners.append(cell)
    return (make_mesh(np.concatenate((vertices[keep],np.asarray(new_faces).reshape(-1,4,3))),
                      np.concatenate((colors[keep],np.asarray(new_colors).reshape(-1,4,3)))),
            np.concatenate((owners[keep],np.asarray(exported_owners).reshape(-1,3))))


def floor_and_structure(meta, basis, origin, size, centers):
    planes = meta['room_grid_planes']
    flat = sorted((p for p in planes if abs(np.asarray(p['normal'])@basis[:,1]) > .9),
                  key=lambda p: np.asarray(p['center'])@basis[:,1])
    floor = int(np.floor((np.asarray(flat[0]['center'])-origin)@basis[:,1]/size))
    structural = np.zeros(len(centers), bool)
    for plane in flat[:1]+flat[-1:]+[p for p in planes if abs(np.asarray(p['normal'])@basis[:,1]) < .2]:
        structural |= abs((centers-np.asarray(plane['center']))@np.asarray(plane['normal'])) < .70*size
    return floor, structural


def desk_top(points):
    levels = Counter(points[:,1])
    high = np.quantile(points[:,1], .72)
    top = max((level for level in levels if level >= high), key=levels.get)
    return top, points[abs(points[:,1]-top)<=1][:,[0,2]]


def desk_footprints(points, occupied, floor, top, top_cells):
    """Find thin upright runs beneath the desk's repeatedly observed horizontal surface."""
    top_cells = set(map(tuple,top_cells))
    sections = {}
    for x,y,z in points:
        if floor < y < top-1 and any((x+dx,z+dz) in top_cells for dx in (-1,0,1) for dz in (-1,0,1)):
            sections.setdefault((x,z),set()).add(y)
    detected = []
    for (x,z), levels in sections.items():
        ordered = sorted(levels)
        if len(ordered) < 6 or ordered[-1]-ordered[0] < 7:
            continue
        if ordered[0] > floor+6:
            continue
        if ordered[-1] < top-7:
            # A chair or drawer may hide the upper leg. The lower segment
            # must show a long, narrow run starting at the floor.
            width = [sum(y in sections.get((x+dx,z+dz), ()) for dx in (-1,0,1) for dz in (-1,0,1))
                     for y in ordered[2:-2]]
            if ordered[0] > floor+3 or ordered[-1]-ordered[0] < 10 or np.median(width) > 5:
                continue
        if len(ordered)/(ordered[-1]-ordered[0]+1) < .55:
            continue
        kept = [int(y) for y in range(floor+1,top) if (x,y,z) in occupied]
        if len(set(kept) & set(ordered)) < max(4,.25*len(ordered)):
            continue
        candidates = [(x,y,z) for y in ordered if (x,y,z) not in occupied]
        if candidates:
            detected.append(dict(x=int(x), z=int(z), top=int(top), levels=list(map(int,ordered)),
                                 occupied=kept,
                                 observed_missing=candidates))
    return sorted(detected,key=lambda run: len(run['observed_missing']),reverse=True)


def measured_rim_samples(cells, anchors):
    """Keep measured cells that complete a local corner of an existing panel."""
    return [index for index, point in enumerate(cells) if any(
        tuple(point+u) in anchors and tuple(point+v) in anchors and tuple(point+u+v) in anchors
        for u,v in EDGE_CORNERS)]


def object_label_runs(face_ids):
    """Store contiguous ranges of vertices sharing an object ID in the viewer metadata."""
    if not len(face_ids):
        return []
    boundaries = np.flatnonzero(np.r_[True,face_ids[:-1]!=face_ids[1:],True])
    return [[int(start*4),int(stop*4),int(face_ids[start])]
            for start,stop in zip(boundaries[:-1],boundaries[1:]) if face_ids[start]]


def process(base, source, masks, reader, manifest, output, preview_frame=None):
    meta = json.loads((base/'viewer.json').read_bytes())
    vertices, colors, adjacent, occupied = existing_room(base, meta)
    size, origin, basis = (meta['voxel_size_in_source_units'], np.array(meta['voxel_grid_origin']),
                           np.array(meta['voxel_grid_to_world_rotation']))
    frames, shots = read_frames(source,reader,include_poses=True,depth_stride=2,manifest_path=manifest)
    fitting = [frame for frame in frames if not frame[-1]]
    held = [frame for frame in frames if frame[-1]]
    scale, rotation, shift, alignment = register(base,shots,size)

    def to_base(points):
        return scale*np.asarray(points)@rotation.T+shift

    def center(points):
        return origin+((np.asarray(points).reshape(-1,3)+.5)*size)@basis.T

    def evidence(points):
        return visibility((center(points)-shift)@rotation/scale,fitting,1.0*size/scale)

    observations = [samples(frame,masks) for frame in fitting]
    xyz = np.concatenate([to_base(points) for points,_,_ in observations])
    cells, inverse, counts = np.unique(np.floor((xyz-origin)@basis/size).astype(int),axis=0,
                                       return_inverse=True,return_counts=True)
    indices = np.split(inverse,np.cumsum([len(points) for points,_,_ in observations])[:-1])
    tags, tracks = associate(indices,[tag for _,_,tag in observations],len(cells))
    rgb = np.concatenate([rgb for _,rgb,_ in observations])
    palette = np.column_stack([np.bincount(inverse,channel)/counts for channel in rgb.T])/255
    floor, structural = floor_and_structure(meta,basis,origin,size,center(cells))
    strong = tags.copy()
    tags[structural] = -1
    views = np.zeros(len(cells),int)
    for index in indices:
        views[np.unique(index)] += 1
    tags = propagate_labels(cells,palette,tags,(views >= 2) & ~structural)
    in_room = np.fromiter((tuple(cell) in occupied for cell in cells),bool,len(cells))
    label_map = {tuple(cell): int(tag) for cell,tag in zip(cells[in_room & (tags>=0)], tags[in_room & (tags>=0)])}
    before = make_mesh(vertices,colors)

    room_cells = np.asarray(sorted(occupied))
    isolated = [group for group in components(room_cells) if len(group)<=14]
    small = np.concatenate(isolated).reshape(-1,3) if isolated else np.empty((0,3),int)
    empty, present = evidence(small)
    score_by_cell = {tuple(cell):(a,b) for cell,a,b in zip(small,empty,present)}
    removal_groups = []
    for group in isolated:
        if group[:,1].min() <= floor+1:
            continue
        support = np.array([score_by_cell[tuple(cell)] for cell in group])
        # Preserve observed disconnected surfaces, which may be attached
        # behind the scan or be legitimate thin parts of a larger object.
        if (support[:,1] >= 2).any():
            continue
        if (support[:,0] >= 2).any() or (len(group)<=2 and not support[:,1].any()):
            removal_groups.append(set(map(tuple,group)))

    grid, local = occupancy_grid(room_cells)
    face_kernel = ndimage.generate_binary_structure(3,1)
    face_kernel[1,1,1] = False
    diagonal_kernel = np.ones((3,3,3), bool)
    diagonal_kernel[1,1,1] = False
    face_neighbors = ndimage.convolve(grid.astype('u1'),face_kernel)[tuple(local.T)]
    all_neighbors = ndimage.convolve(grid.astype('u1'),diagonal_kernel)[tuple(local.T)]
    tips = room_cells[(face_neighbors==1) & (all_neighbors<=4) & (room_cells[:,1]>floor+1)]
    _, on_plane = floor_and_structure(meta,basis,origin,size,center(tips))
    tips = tips[~on_plane]
    contradict, measured = evidence(tips)
    small_keys = set(map(tuple, small))
    removal_groups.extend({key} for key in map(tuple,tips[(contradict>=2) & (measured==0)])
                          if key not in small_keys)
    removed = set().union(*removal_groups)
    initial_removed = len(removed)

    proposed = {}
    depth_labels = {}
    reports = []
    for track_id, track in enumerate(tracks):
        tagged = np.flatnonzero((tags==track_id) & ~structural)
        anchors = tagged[in_room[tagged]]
        if track['category'] not in OBJECT_NAMES or len(anchors)<25:
            continue
        occupied_tag = set(map(tuple,cells[anchors]))
        rim, rim_rgb = bridge_panel_gaps(cells[anchors],palette[anchors],np.ones(len(anchors),bool),
                                         occupied,widths=(1,2))
        for cell,color in zip(rim,rim_rgb):
            proposed.setdefault(tuple(cell),{})[track_id] = ('edge',color)
        measured_rim = tagged[~in_room[tagged] & (views[tagged]>=2)]
        for index in measured_rim_samples(cells[measured_rim],occupied_tag):
            sample = measured_rim[index]
            proposed.setdefault(tuple(cells[sample]),{})[track_id] = ('edge',palette[sample])
        if track['category'] != 'desk':
            continue
        support = track['support']
        near_anchor = cKDTree(cells[tagged]).query(cells[support])[0] <= 3.
        eligible = support[(~structural[support]) & (cells[support,1]>floor) & near_anchor &
                           ((tags[support] == track_id) | (tags[support] == -1))]
        top, tabletop = desk_top(cells[tagged])
        near_table = np.flatnonzero((tags==-1) & (views>=2) & ~structural &
                                    (cells[:,1]>floor) & (cells[:,1]<top-1))
        close_to_table = cKDTree(tabletop).query(cells[near_table][:,[0,2]],p=np.inf)[0] <= 1
        selected = np.unique(np.concatenate((eligible,tagged,near_table[close_to_table])))
        vacancy, seen = evidence(cells[selected])
        observed = selected[(vacancy==0) & (seen>=2)]
        record = dict(track=track_id, anchors=len(occupied_tag), observed=len(observed),
                      columns=desk_footprints(cells[observed],occupied,floor,top,tabletop))
        lookup = {tuple(cells[i]): int(i) for i in observed}
        for column in record['columns']:
            missing = column.pop('observed_missing')
            column['missing'] = [[int(c) for c in cell] for cell in missing]
            column['missing_without_stable_mask'] = int(sum(strong[lookup[cell]]!=track_id for cell in missing))
            for level in column['occupied']:
                cell = (column['x'],level,column['z'])
                if cell in lookup:
                    depth_labels.setdefault(cell,set()).add(track_id)
            for cell in missing:
                proposed.setdefault(cell,{})[track_id] = ('leg',palette[lookup[cell]])
        reports.append(record)
    acceptable = {cell:next(iter(tags.items())) for cell,tags in proposed.items() if len(tags)==1 and cell not in occupied}
    label_map.update({cell:next(iter(owners)) for cell,owners in depth_labels.items()
                      if len(owners)==1 and cell not in label_map})
    coords = np.asarray(list(acceptable),int).reshape(-1,3)
    if len(coords):
        empty,present = evidence(coords)
        support,blocks = repair_face_support(before,center(coords),fitting,scale,rotation,shift,basis,size,edge_aware=True)
        coords = coords[(empty==0) & (present>=2) & (support>0) & (blocks==0)]
    added = {}
    for group in components(coords):
        keys = set(map(tuple,group))
        kinds = {acceptable[key][1][0] for key in keys}
        if len({acceptable[key][0] for key in keys}) != 1:
            continue
        tag = acceptable[next(iter(keys))][0]
        neighbors = {tuple(np.asarray(key)+delta) for key in keys for delta in FACES} & (occupied-removed)
        touches = {key for key in neighbors if label_map.get(key)==tag}
        if ('leg' in kinds and not touches) or ('leg' not in kinds and len(touches)<2):
            continue
        colors_group = {key:acceptable[key][1][1] for key in keys}
        candidate,_ = merge_with_room(vertices,colors,adjacent,occupied,group,
                                      np.array([colors_group[tuple(cell)] for cell in group]),origin,basis,size)
        score = check_held_views(before,candidate,held,to_base,scale,size,center(group))
        if score['improved'] and not (score['regressed'] or score['empty_conflicts']):
            added.update(colors_group)
            label_map.update({key:tag for key in keys})
    removed_first_check = None
    if removed:
        removed_mesh,_ = edited_mesh(vertices,colors,adjacent,occupied,{},removed,origin,basis,size)
        lost_faces = set()
        removed_first_check = check_held_views(before,removed_mesh,held,to_base,scale,size,center(sorted(removed)),
                                               lost_faces=lost_faces)
        old_owners,_ = face_owners(np.rint((vertices-origin)@basis/size).astype(int))
        protected = {tuple(old_owners[i]) for i in lost_faces}
        accepted_removals = [group for group in removal_groups if not group & protected]
        removed = set().union(*accepted_removals)
        removed_mesh,_ = edited_mesh(vertices,colors,adjacent,occupied,{},removed,origin,basis,size)
        removal_score = check_held_views(before,removed_mesh,held,to_base,scale,size,center(sorted(removed)))
        if removal_score['regressed'] > 0:
            removed.clear()
    else:
        removal_score = None
    result, owners = edited_mesh(vertices,colors,adjacent,occupied,added,removed,origin,basis,size)
    changed = sorted(set(added) | removed)
    scores = check_held_views(before,result,held,to_base,scale,size,center(changed)) if changed else None
    face_ids = np.array([label_map.get(tuple(cell),-1)+1 for cell in owners],dtype='<u2')
    labels = []
    categories = Counter()
    for value in np.unique(face_ids):
        if value == 0:
            continue
        selected = face_ids==value
        if len(np.unique(owners[selected],axis=0)) < 25:
            face_ids[selected] = 0
            continue
        category = tracks[value-1]['category']
        categories[category] += 1
        labels.append(dict(id=int(value),name=f'{OBJECT_NAMES.get(category,category)} {categories[category]}',
                           color=OBJECT_COLORS[len(labels) % len(OBJECT_COLORS)]))
    counts = Counter(acceptable[cell][1][0] for cell in added)
    output.mkdir(parents=True,exist_ok=False)
    record = dict(alignment=alignment, floor=floor, small_components=len(isolated), isolated_cells=len(small),
                  removal_candidates=initial_removed, unfiltered_removal_check=removed_first_check,
                  removed_detached=sum(cell in small_keys for cell in removed),
                  removed=[list(map(int,cell)) for cell in sorted(removed)], removal_check=removal_score,
                  proposed=len(acceptable), added=[dict(cell=list(map(int,cell)),kind=acceptable[cell][1][0],
                         track=int(acceptable[cell][0])) for cell in sorted(added)],
                  groups=dict(counts), scores=scores, desks=reports, objects=labels)
    (output/'report.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf-8')
    folder = output/'viewer'
    write_surface_assets(result,base,folder)
    meta.update(points=len(result.vertices),triangles=len(result.triangles),voxel_count=len(occupied)+len(added)-len(removed),
                object_labels=labels,object_label_runs=object_label_runs(face_ids),detail_repair_centers=center(changed).tolist(),
                surface_note='방 격자에서 관측이 뒷받침되는 가구의 테두리와 지지부를 보정했습니다.')
    if preview_frame:
        _,_,_,shot,pose,_,_ = next(frame for frame in frames if frame[0]==preview_frame)
        legs = [cell for cell in added if acceptable[cell][1][0]=='leg']
        targets = center(legs if legs else changed)
        eye = to_base(-shot.tvec@pose)
        target = np.median(targets,axis=0) if len(targets) else eye+pose[2]@rotation.T
        meta['capture_view'] = dict(position=eye.tolist(),target=target.tolist(),up=basis[:,1].tolist())
        meta['start_at_capture'] = True
    (folder/'viewer.json').write_text(json.dumps(meta,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(dict(removed=len(removed), added=dict(counts), scores=scores, proposed=len(acceptable),
                          desk_columns=[len(desk['columns']) for desk in reports], objects=len(labels))),flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','source','masks','reader','manifest','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--preview-frame',help='Choose the starting camera for visual comparison')
    args = parser.parse_args()
    process(args.base,args.source,args.masks,args.reader,args.manifest,args.output,args.preview_frame)
