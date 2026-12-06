"""Test straight support connections between observed fragments using registered RGB."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree

from tools.experiments.compare_object_mesh import cast, ray_scene
from tools.experiments.compare_registered_object import read_view
from tools.reconstruction.rebuild_fine_room import export, project
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def read_instance(directory, *, phase):
    index = json.loads((directory/'views.json').read_bytes())
    views = []
    for entry in index[phase]:
        with np.load(directory/(entry['key']+'.npz')) as data:
            view = {key:data[key] for key in ('eye','region','depth','directions','preview')}
        view['image'] = view['preview']@np.array([.2126,.7152,.0722])
        views.append(view)
    return index['floor'],views


def endpoint_groups(cells, floor, views, size):
    """Find separated low support pieces with measured, object-local anchors."""
    observations = []
    for view in views:
        depth = view['depth']
        points = view['eye'] + view['directions']*depth[:,:,None]
        visible = view['region'] & (depth>.1) & (points[:,:,1]>floor+.04) & (points[:,:,1]<floor+.29)
        observations.append(points[visible])
    points = np.concatenate(observations)
    if len(points)<40:
        return []
    bounds = np.quantile(points,[.003,.997],axis=0)
    lower,upper = np.floor((bounds+np.array([[-.02,-.005,-.02],[.02,.005,.02]]))/size).astype(int)
    selected = cells[((cells>=lower)&(cells<=upper)).all(axis=1)]
    distance,_ = cKDTree(points).query((selected+.5)*size)
    selected = selected[distance<1.25*size]
    local = selected-lower+1
    grid = np.zeros(tuple(upper-lower+3),bool)
    grid[tuple(local.T)] = True
    structure = ndimage.generate_binary_structure(3,3)
    ids,count = ndimage.label(grid,structure=structure)
    sizes = np.bincount(ids[tuple(local.T)],minlength=count+1)
    edge = grid & ~ndimage.binary_erosion(grid,structure=ndimage.generate_binary_structure(3,1))
    return [np.argwhere(edge & (ids==i))+lower-1 for i in np.flatnonzero(sizes>=4) if i]


def lines_between(groups, size):
    """Build a reproducible set of line hypotheses from measured endpoints."""
    trees = [cKDTree(group) for group in groups]
    for a,b in combinations(range(len(groups)),2):
        left,right = groups[a],groups[b]
        distances,nearest = trees[b].query(left,k=min(4,len(right)),distance_upper_bound=.31/size)
        distances = distances.reshape(len(left),-1)
        nearest = nearest.reshape(len(left),-1)
        available = np.argwhere((distances>=3.)&np.isfinite(distances))
        if not len(available):
            continue
        delta = right[nearest[tuple(available.T)]]-left[available[:,0]]
        narrow = np.abs(delta[:,1])<np.linalg.norm(delta[:,[0,2]],axis=1)*.70
        available = available[narrow]
        if not len(available):
            continue
        start = left[available[:,0]]
        finish = right[nearest[tuple(available.T)]]
        # Spread hypotheses over distinct endpoint pairs so a single bad
        # quantized corner cannot dominate a component pair.
        ordered = np.argsort(distances[tuple(available.T)],kind='stable')
        key = np.column_stack((start[ordered]//2,finish[ordered]//2))
        _,distinct = np.unique(key,axis=0,return_index=True)
        keep = ordered[np.sort(distinct)[:70]]
        yield a,b,start[keep],finish[keep]


def ridge_evidence(paths, view, size):
    """Look for a narrow ridge whose center contrasts with both sides."""
    count,steps,_ = paths.shape
    flat = paths.reshape(-1,3)
    ids,u,v,depth = project(flat,view)
    uv = np.full((len(flat),2),np.nan)
    uv[ids] = np.column_stack((u,v))
    uv = uv.reshape(count,steps,2)
    direction = uv[:,-1]-uv[:,0]
    length = np.linalg.norm(direction,axis=1)
    good = np.isfinite(length)&(length>=5)
    perpendicular = np.zeros_like(direction)
    perpendicular[good] = direction[good][:,::-1]*[-1,1]/length[good,None]
    span = np.clip(.09*length,2.1,4.2)
    sides = perpendicular[ids//steps]*np.where(np.isfinite(span),span,0.)[ids//steps,None]
    px = np.column_stack((u,v))
    left = np.rint(px-sides).astype(int)
    right = np.rint(px+sides).astype(int)
    h,w = view['depth'].shape
    legal = good[ids//steps]&((left>=0)&(right>=0)&(left<[w,h])&(right<[w,h])).all(axis=1)
    ids,u,v,depth,left,right = (value[legal] for value in (ids,u,v,depth,left,right))
    known = view['depth'][v,u]
    visible = (known<=.1)|(known>=depth-2*size)
    low = view['image'][left[:,1],left[:,0]]
    high = view['image'][right[:,1],right[:,0]]
    center = view['image'][v,u]
    contrast = np.maximum(np.minimum(low-center,high-center),np.minimum(center-low,center-high))
    # Width and signed contrast on both sides reject floor texture edges.
    # Invalid or occluded rays contribute no positive or negative evidence.
    vote = np.zeros(len(flat),dtype=np.uint8)
    vote[ids[visible&(contrast>=12.)]] = 1
    checked = np.zeros(len(flat),dtype=np.uint8)
    checked[ids[visible]] = 1
    return vote.reshape(count,steps),checked.reshape(count,steps)


def links_from_groups(groups, views, size):
    tested = supported = 0
    results = []
    for a,b,start,finish in lines_between(groups,size):
        points = ((start+.5)[:,None,:]*(1-np.linspace(.0,1.,15)[None,:,None]) +
                  (finish+.5)[:,None,:]*np.linspace(.0,1.,15)[None,:,None])*size
        batches = [ridge_evidence(points,view,size) for view in views]
        signs = np.stack([values[0][:,2:-2] for values in batches])
        visible = np.stack([values[1][:,2:-2] for values in batches])
        views_supporting = (signs.sum(axis=2)>=6).sum(axis=0)
        observations = signs.sum(axis=0)
        minimum = (observations>=2).sum(axis=1)
        tested += len(start)
        valid = np.flatnonzero((views_supporting>=3)&(minimum>=8))
        supported += len(valid)
        if not len(valid):
            continue
        score = signs.sum(axis=(0,2))/np.maximum(1,visible.sum(axis=(0,2)))
        best = max(valid,key=lambda i:(views_supporting[i],minimum[i],score[i]))
        results.append(dict(a=a,b=b,start=start[best],finish=finish[best],
                            support=int(views_supporting[best]),reprojection_rate=float(score[best])))
    # Accept strongest links first and keep a forest across fragment groups.
    accepted, parent = [], list(range(len(groups)))
    for result in sorted(results,key=lambda x:(x['support'],x['reprojection_rate']),reverse=True):
        first,second = result['a'],result['b']
        while parent[first]!=first:
            first = parent[first]
        while parent[second]!=second:
            second = parent[second]
        if first!=second:
            parent[first] = second
            accepted.append(result)
    return accepted,dict(groups=len(groups),tested=tested,supported=supported)


def proposed_links(cells, directory, size):
    floor,views = read_instance(directory,phase='training')
    groups = endpoint_groups(cells,floor,views,size)
    return links_from_groups(groups,views,size)


def rasterize(links, occupied):
    result = set()
    for link in links:
        a,b = link['start'],link['finish']
        samples = int(np.ceil(np.linalg.norm(a-b)*3))+1
        result.update(map(tuple,np.rint(np.linspace(a,b,samples)).astype(int)))
    return np.array(sorted(result-occupied),dtype=int).reshape(-1,3)


def verify(directory, scene, extra, floor):
    index = json.loads((directory/'views.json').read_bytes())
    rows = []
    for record in index['audit']:
        view = read_view(directory/(record['key']+'.npz'))
        rays,depth = view['rays'],view['depth']
        prior,_ = cast(scene,rays)
        addition,_ = cast(extra,rays)
        changed = addition+.005<prior
        low = rays[:,1]+rays[:,4]*addition<floor+.38
        tests = changed&low
        rows.append(dict(frame=record['key'],visible=int(tests.sum()),
                         photo_inside=int((tests&view['region']).sum()),
                         new_occlusion=int((tests&view['outside']&(addition+.045<depth)).sum())))
    return rows


def run(base, labels, baseline, output, instances):
    with np.load(baseline/'voxels.npz') as data:
        cells,colors,size,inferred = data['cells'],data['colors'],float(data['size']),data['inferred']
    old = exposed_voxel_surface(cells,colors,np.zeros(3),size)
    scene = ray_scene(old)
    occupied = set(map(tuple,cells))
    accepted,report = [],{}
    for directory in instances:
        links, stats = proposed_links(cells,directory,size)
        missing = rasterize(links,occupied)
        stats.update(links=[{**entry,'start':entry['start'].tolist(),'finish':entry['finish'].tolist()} for entry in links],
                     proposed_cells=len(missing),accepted=False)
        if len(missing):
            meta = json.loads((directory/'views.json').read_bytes())
            proposed = exposed_voxel_surface(missing,np.zeros((len(missing),3)),np.zeros(3),size)
            audit = verify(directory,scene,ray_scene(proposed),meta['floor'])
            visible = sum(row['visible'] for row in audit)
            inside = sum(row['photo_inside'] for row in audit)
            conflict = sum(row['new_occlusion'] for row in audit)
            stats.update(audit=audit)
            if visible>=20 and inside>=.85*visible and conflict<=.05*visible:
                accepted.append(missing)
                stats['accepted'] = True
        report[directory.name] = stats
        print(directory.name,stats,flush=True)
    output.mkdir(parents=True,exist_ok=False)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not accepted:
        return
    new = np.unique(np.concatenate(accepted),axis=0)
    _,nearest = cKDTree(cells).query(new)
    final = np.concatenate((cells,new))
    palette = np.concatenate((colors,colors[nearest]))
    np.savez_compressed(output/'voxels.npz',cells=final,colors=palette,size=size,
                        inferred=np.concatenate((inferred,new)))
    geometry = exposed_voxel_surface(final,palette,np.zeros(3),size)
    meta = json.loads((base/'viewer.json').read_bytes())
    export(base,labels,output,meta,geometry,meta['voxel_size_in_source_units'],size,len(final),
           set(map(tuple,np.concatenate((inferred,new)))))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('base','labels','baseline','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('instances',type=Path,nargs='+')
    run(**vars(parser.parse_args()))
