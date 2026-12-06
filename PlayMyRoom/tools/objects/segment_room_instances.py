"""Associate category-free masks on reconstructed 3D surfaces and export room voxels."""

import argparse
from collections import Counter
from colorsys import hsv_to_rgb
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from tools.geometry.mesh_da3_cloud import write_surface_assets
from tools.reconstruction.reconstruct_room_surfaces import reconstruction_inputs
from tools.objects.refine_voxel_objects import face_owners, object_label_runs
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def samples_mask_support(view, tree, structural, masks, size):
    u,v = view['uv']
    depth = view['depth']
    valid = depth > 0
    xyz = view['eye'] + depth[valid,None]*view['directions'][valid]
    distance, nodes = tree.query(xyz,workers=4)
    inside = (distance<.70*size) & ~structural[nodes]
    u,v,nodes = u[valid][inside],v[valid][inside],nodes[inside]
    visible = np.unique(nodes)
    proposals = []
    for score,mask in zip(masks['scores'],masks['masks']):
        members = np.unique(nodes[mask[v,u]])
        if len(members)>=24 and len(members)<.55*len(visible):
            proposals.append((float(score),members))
    return visible,proposals


def associate_masks(views, regions, point_count):
    """Join masks using overlap on the surface visible to both cameras."""
    frame = np.asarray([i for i,items in enumerate(regions) for _ in items])
    proposals = [item for items in regions for item in items]
    if not proposals:
        return []
    points = np.concatenate([item[1] for item in proposals])
    boundaries = np.r_[0,np.cumsum([len(item[1]) for item in proposals])]
    matrix = csr_matrix((np.ones(len(points),np.int32),points,boundaries),shape=(len(frame),point_count))
    node = np.concatenate(views)
    seen_from = np.repeat(np.arange(len(views)),[len(nodes) for nodes in views])
    visible = csr_matrix((np.ones(len(node),np.int32),(node,seen_from)),shape=(point_count,len(views)))
    shared = (matrix@visible).toarray()
    overlaps = matrix@matrix.T
    overlap = overlaps.tocoo()
    enough = np.maximum(24,.22*np.diff(boundaries))
    keep = (overlap.row<overlap.col)&(frame[overlap.row]!=frame[overlap.col])&(overlap.data>=20)
    left,right,same = overlap.row[keep],overlap.col[keep],overlap.data[keep]
    a,b = shared[left,frame[right]],shared[right,frame[left]]
    score = same/np.maximum(a+b-same,1)
    coverage = same/np.maximum(np.minimum(np.diff(boundaries)[left],np.diff(boundaries)[right]),1)
    selected = (score>=.49)&(coverage>=.19)
    pairs = sorted(zip(score[selected],left[selected],right[selected]),reverse=True)
    parent = np.arange(len(proposals))
    members = [{int(i)} for i in frame]
    group_nodes = [[i] for i in range(len(proposals))]

    def root(index):
        while parent[index]!=index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for _,i,j in pairs:
        a,b = root(i),root(j)
        if a==b or members[a]&members[b]:
            continue
        first,second = group_nodes[a],group_nodes[b]
        ab = shared[np.ix_(first,frame[second])]
        ba = shared[np.ix_(second,frame[first])].T
        mutual = (ab>=enough[first,None])&(ba>=enough[None,second])
        if mutual.any() and (mutual & (overlaps[first][:,second].toarray()<.16*np.minimum(ab,ba))).any():
            continue
        if len(members[a])<len(members[b]):
            a,b = b,a
        parent[b] = a
        members[a].update(members[b])
        group_nodes[a].extend(group_nodes[b])
    groups = {}
    for index,item in enumerate(proposals):
        groups.setdefault(root(index),[]).append(item)
    tracks = []
    for hits in groups.values():
        if len(hits)<2:
            continue
        points,votes = np.unique(np.concatenate([members for _,members in hits]),return_counts=True)
        if len(points)<44:
            continue
        track = dict(points=points,votes=votes,views=len(hits),quality=float(np.mean([score for score,_ in hits])))
        tracks.append(track)
    return sorted(tracks,key=lambda track:len(track['points']),reverse=True)


def assign_instances(tracks, point_count):
    ids = np.zeros(point_count,np.int32)
    scores = np.zeros(point_count)
    accepted = []
    for track in tracks:
        points,votes = track['points'],track['votes']
        overlapping = np.bincount(ids[points],minlength=len(accepted)+1)
        if len(overlapping)>1 and overlapping[1:].max()>=.85*len(points):
            continue
        # Keep a single global owner even where proposals overlap. A mask
        # supported by several cameras can claim additional surface beyond
        # the small patch observed in every view.
        evidence = track['quality']*(1+np.log1p(votes))*np.log1p(track['views'])
        better = evidence>scores[points]
        if better.sum()<24:
            continue
        accepted.append(dict(views=track['views'],quality=track['quality']))
        ids[points[better]] = len(accepted)
        scores[points[better]] = evidence[better]
    return ids,accepted


def merge_parts(ids, instances, views, regions, points, size):
    """Join nearby parts when several original masks actually cover them together."""
    joint = Counter()
    for visible, proposals in zip(views,regions):
        counts = np.bincount(ids[visible],minlength=len(instances)+1)
        frame_votes = set()
        for _,mask in proposals:
            support = np.bincount(ids[mask],minlength=len(counts))
            inside = np.flatnonzero((support>=24)&(support>=.56*counts))
            inside = inside[inside>0]
            # Whole-room and multi-furniture masks are poor part evidence.
            if 2<=len(inside)<=4 and support[inside].sum()>=.75*len(mask):
                frame_votes.update(combinations(map(int,inside),2))
        joint.update(frame_votes)
    member_points = {i:points[ids==i] for i in np.unique(ids[ids>0])}
    parent = np.arange(len(instances)+1)

    def root(index):
        while parent[index]!=index:
            index = parent[index]
        return index

    merged = []
    for (i,j),count in joint.most_common():
        if count<3:
            break
        a,b = root(i),root(j)
        if a==b:
            continue
        smaller,bigger = sorted((member_points[i],member_points[j]),key=len)
        distance = cKDTree(bigger).query(smaller)[0]
        contacts = int((distance<=1.1*size).sum())
        if contacts<max(8,.035*len(smaller)):
            continue
        parent[b] = a
        merged.append(dict(parts=[i,j],supporting_views=count,boundary_samples=contacts))
    return np.asarray([root(i) for i in parent])[ids],merged


def structure_points(points, normals, meta, origin, basis, size):
    planes = meta['room_grid_planes']
    flat = sorted([p for p in planes if abs(np.asarray(p['normal'])@basis[:,1])>.9],
                  key=lambda p:np.asarray(p['center'])@basis[:,1])
    background = np.zeros(len(points),bool)
    for p in flat[:1]+flat[-1:]+[p for p in planes if abs(np.asarray(p['normal'])@basis[:,1])<.2]:
        normal = np.asarray(p['normal'])@basis
        position = (np.asarray(p['center'])-origin)@basis
        background |= (abs((points-position)@normal)<1.0*size)&(abs(normals@normal)>.65)
    return background


def voxel_object_ids(closest,tree,ids,background,size):
    # Transfer whole surface membership at rasterization time, with a short
    # consensus check for samples that lie between nearby surface anchors.
    dist,neighbors = tree.query(closest,k=4,workers=4)
    owners = ids[neighbors[:,0]].copy()
    for first in np.flatnonzero((owners==0)&~background[neighbors[:,0]]):
        near = ids[neighbors[first,1:]][dist[first,1:]<=.67*size]
        near = near[near>0]
        if len(near)>=2 and np.all(near==near[0]):
            owners[first] = near[0]
    return owners


def export_prepared(base, masks, fusion, output, meta, training):
    meta = meta.copy()
    size,origin,basis = (meta['voxel_size_in_source_units'],np.asarray(meta['voxel_grid_origin']),
                         np.asarray(meta['voxel_grid_to_world_rotation']))
    surface = o3d.io.read_triangle_mesh(str(fusion/'observed-surfaces.ply'))
    surface.compute_vertex_normals()
    anchors = o3d.geometry.PointCloud(surface.vertices)
    anchors.normals = surface.vertex_normals
    anchors = anchors.voxel_down_sample(size*.55)
    points = np.asarray(anchors.points)
    tree = cKDTree(points)
    background = structure_points(points,np.asarray(anchors.normals),meta,origin,basis,size)
    visible,proposals = [],[]
    for view in training:
        with np.load(masks/f"{view['key']}.npz") as data:
            nodes,regions = samples_mask_support(view,tree,background,data,size)
        visible.append(nodes)
        proposals.append(regions)
    tracks = associate_masks(visible,proposals,len(points))
    labels,accepted = assign_instances(tracks,len(points))
    labels,merges = merge_parts(labels,accepted,visible,proposals,points,size)
    print('Masks',sum(map(len,proposals)),'associated tracks',len(tracks),'objects',len(accepted),flush=True)
    if not accepted:
        raise ValueError('No object had agreement across views')
    with np.load(fusion/'voxels.npz') as data:
        cells,palette,closest = [data[key] for key in ('cells','colors','closest')]
    ids = voxel_object_ids(closest,tree,labels,background,size)
    # Build one exposed surface for the full room. Color tags live in viewer
    # metadata and never change positions or the underlying photo colors.
    mesh = exposed_voxel_surface(cells,palette,np.zeros(3),1.)
    geometry = np.asarray(mesh.vertices)
    owners,_ = face_owners(geometry.reshape(-1,4,3))
    lookup = {tuple(cell):ident for cell,ident in zip(cells,ids) if ident}
    face_ids = np.fromiter((lookup.get(tuple(owner),0) for owner in owners),np.int32,len(owners))
    object_labels = []
    for ident in np.unique(face_ids):
        if ident==0:
            continue
        members = cells[ids==ident]
        if len(members)<18:
            face_ids[face_ids==ident] = 0
            continue
        color = hsv_to_rgb(((len(object_labels)+1)*.61803398875)%1,.58,.91)
        label = dict(id=int(ident),name=f'물체 {len(object_labels)+1}',
                     color='#'+''.join(f'{round(255*c):02x}' for c in color))
        label.update(accepted[ident-1],voxel_count=len(members),
                     bounds=[members.min(axis=0).tolist(),members.max(axis=0).tolist()])
        object_labels.append(label)
    mesh.vertices = o3d.utility.Vector3dVector(origin+geometry*size@basis.T)
    output.mkdir(parents=True,exist_ok=False)
    folder = output/'viewer'
    write_surface_assets(mesh,base,folder)
    for key in ('detail_repair_centers','inferred_surface_centers','inferred_wall_centers','structural_surfaces'):
        meta.pop(key,None)
    meta.update(points=len(mesh.vertices),triangles=len(mesh.triangles),voxel_count=len(cells),
                object_labels=object_labels,object_label_runs=object_label_runs(face_ids),
                surface_note='여러 시점의 깊이에서 얻은 방 표면과 자동으로 연결한 물체 영역을 같은 격자에 표시합니다.')
    (folder/'viewer.json').write_text(json.dumps(meta,ensure_ascii=False),encoding='utf-8')
    report = dict(view_count=len(training), detected_masks=sum(map(len,proposals)), instance_count=len(object_labels),
                  labelled_volumes=object_labels,part_merges=merges)
    (output/'instances.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    np.savez_compressed(output/'instances.npz',points=points,point_ids=labels,cells=cells,voxel_ids=ids)
    print(json.dumps(dict(objects=len(object_labels), labelled_voxels=int((ids>0).sum()))),flush=True)


def export_scene(base,source,reader,manifest,masks,fusion,output):
    meta,training,_,_ = reconstruction_inputs(base,source,reader,manifest)
    export_prepared(base,masks,fusion,output,meta,training)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('base','source','reader','manifest','masks','fusion','output'):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    export_scene(args.base,args.source,args.reader,args.manifest,args.masks,args.fusion,args.output)
