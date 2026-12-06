"""Repair measured fragments of an isolated object with registered photo evidence."""

import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage
from scipy.spatial import cKDTree

from tools.experiments.compare_object_mesh import cast, ray_scene
from tools.reconstruction.rebuild_fine_room import project
from tools.reconstruction.reconstruct_room_surfaces import voxelize_surface
from tools.objects.repair_photo_supported_gaps import links_from_groups, read_instance, ridge_evidence
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def component_ids(cells):
    lower = cells.min(axis=0)
    grid = np.zeros(cells.max(axis=0)-lower+1,dtype=bool)
    scaled = tuple((cells-lower).T)
    grid[scaled] = True
    labels,_ = ndimage.label(grid)
    return labels[scaled]


def remove_foreign_components(points, labels, views):
    """Drop positive observations of another object, including large fragments."""
    remove = np.zeros(len(points),dtype=bool)
    for ident in np.unique(labels):
        part = np.flatnonzero(labels==ident)
        block = points[part]
        contrary = []
        agreed = rejected = 0
        for view in views:
            i,u,v,predicted = project(block,view)
            depth = view['depth'][v,u]
            same = (depth>.1)&(abs(depth-predicted)<.022)
            mask = view['region'][v,u]
            inside = int((same&mask).sum())
            outside = int((same&~mask).sum())
            agreed += inside
            rejected += outside
            if outside>=.33*len(part) and outside>=2.5*max(inside,1):
                direction = view['eye']-block.mean(axis=0)
                contrary.append(direction/np.linalg.norm(direction))
        if rejected>=max(2.5*agreed,len(part)) and any(a@b<.985 for a,b in combinations(contrary,2)):
            remove[part] = True
    return remove


def upright_links(cells, labels, size):
    """Find a short upward continuation from an observed slender component."""
    for ident in np.unique(labels):
        component = cells[labels==ident]
        if np.ptp(component[:,1])*size<.12 or len(component)<70:
            continue
        upper = component[:,1].max()
        recent = component[:,1]>=upper-round(.065/size)
        top = component[recent]
        if np.ptp(top[:,[0,2]],axis=0).max()*size>.072:
            continue
        levels = np.unique(top[:,1])
        if len(levels)<5:
            continue
        centers = np.array([np.median(top[top[:,1]==level][:,[0,2]],axis=0) for level in levels])
        fit = np.linalg.lstsq(np.column_stack((levels-levels[-1],np.ones(len(levels)))),centers,rcond=None)[0]
        if np.linalg.norm(fit[0])>.38:
            continue
        radius = np.clip(.43*np.median([np.ptp(top[top[:,1]==level][:,[0,2]],axis=0).max()+1
                                       for level in levels]),1.3,.022/size)
        other = cells[labels!=ident]
        reach = min(.16/size,8*radius+3)
        above = other[(other[:,1]>upper+1)&(other[:,1]<=upper+reach)]
        if not len(above):
            continue
        predicted = (above[:,1]-upper)[:,None]*fit[0]+fit[1]
        hit = np.linalg.norm(above[:,[0,2]]-predicted,axis=1)<=radius
        if not hit.any():
            continue
        level = int(above[hit,1].min())
        start = np.array([fit[1,0],upper-1,fit[1,1]])
        stop = np.array([fit[1,0],level,fit[1,1]])
        stop[[0,2]] += (level-upper)*fit[0]
        yield start,stop,radius


def capsule_cells(start, stop, radius):
    """Sample a short connection on the same lattice as the observed ends."""
    padding = int(np.ceil(radius))
    lower = np.floor(np.minimum(start,stop)).astype(int)-padding
    upper = np.ceil(np.maximum(start,stop)).astype(int)+padding+1
    cells = np.column_stack(np.where(np.ones(upper-lower,dtype=bool)))+lower
    direction = stop-start
    t = np.clip((cells-start)@direction/(direction@direction),0,1)
    return cells[np.linalg.norm(cells-(start+t[:,None]*direction),axis=1)<=radius]


def seen_links(cells, colors, visible, views, size):
    if not len(cells):
        return []
    mesh = exposed_voxel_surface(cells,colors,np.zeros(3),size)
    scene = ray_scene(mesh)
    report = []
    for view in views:
        shape = view['depth'].shape
        directions = view['directions'].reshape(-1,3)
        rays = np.column_stack((np.broadcast_to(view['eye'],directions.shape),directions))
        old,_ = cast(visible,rays)
        new,_ = cast(scene,rays)
        actual = view['depth'].ravel()
        region = ndimage.binary_dilation(view['region'],iterations=2).ravel()
        changed = (new+.003<old)&((actual<=.1)|(actual>=new-.024))
        report.append(dict(visible=int(changed.sum()),supported=int((changed&region).sum()),
                           conflict=int((changed&~region&(actual>.1)&(new+.032<actual)).sum()),
                           pixels=int(np.prod(shape))))
    return report


def run(mesh_file, observation_dir, output, earlier_links=None):
    meta = json.loads((observation_dir/'views.json').read_bytes())
    origin,basis = map(np.asarray,(meta['origin'],meta['basis']))
    floor,training = read_instance(observation_dir,phase='training')
    _,held = read_instance(observation_dir,phase='audit')
    training_keys = {x['key'] for x in meta['training']}
    if training_keys & {x['key'] for x in meta['audit']}:
        raise ValueError('Training and validation views must be disjoint')
    mesh = o3d.io.read_triangle_mesh(str(mesh_file))
    mesh.vertices = o3d.utility.Vector3dVector((np.asarray(mesh.vertices)-origin)@basis)
    size = meta['size']/4
    before,colors,_ = voxelize_surface(mesh,size)
    ids = component_ids(before)
    foreign = remove_foreign_components((before+.5)*size,ids,training)
    kept,palette = before[~foreign],colors[~foreign]
    kept_ids = ids[~foreign]
    output.mkdir(parents=True,exist_ok=False)
    low = (kept[:,1]+.5)*size<floor+.23
    groups = [kept[low&(kept_ids==ident)] for ident in np.unique(kept_ids[low])]
    groups = [part for part in groups if len(part)>=14]
    photo, search = links_from_groups(groups,training,size)
    observed = ray_scene(exposed_voxel_surface(kept,palette,np.zeros(3),size))
    room = set(map(tuple,kept))
    tree = cKDTree(kept)
    candidates = [('upright',*link) for link in upright_links(kept,kept_ids,size)]
    candidates += [('rgb',link['start'],link['finish'],1.6) for link in photo]
    if earlier_links is not None:
        history = json.loads(earlier_links.read_bytes()).get(observation_dir.name,{})
        if history.get('accepted'):
            for link in history['links']:
                a,b = [2*(np.asarray(link[key])+.5)-.5 for key in ('start','finish')]
                candidates.append(('previous-rgb',a,b,1.6))
    # Accept each proposed joint against untouched audit frames individually.
    accepted, diagnostics = [], []
    for kind,start,stop,radius in candidates:
        proposal = capsule_cells(start,stop,radius)
        unique = np.array([cell for cell in proposal if tuple(cell) not in room],dtype=int).reshape(-1,3)
        if not len(unique):
            continue
        endpoint = np.rint(np.stack((start,stop))).astype(int)
        _,indexes = tree.query(endpoint)
        labels = kept_ids[indexes]
        # On already-observed surfaces the caps must attach to different pieces.
        near = cKDTree(proposal).query(kept)[0]<=1.01
        attachments = np.unique(kept_ids[near])
        direction_line = ((np.linspace(0,1,13)[:,None]*(stop-start)+start)+.5)*size
        ridge = [int(ridge_evidence(direction_line[None],view,size)[0].sum()) for view in training]
        source_votes = sum(value>=4 for value in ridge)
        if kind=='upright':
            # The new material extends the shaft, so take its color below the joint.
            end = np.linalg.norm(kept-start,axis=1)<=max(3.,radius+.8)
            measured = end&(kept_ids==labels[0])
            color = np.median(palette[measured],axis=0) if measured.any() else palette[indexes[0]]
        else:
            color = np.median(palette[indexes],axis=0)
        rgb = np.repeat(color[None,:],len(unique),axis=0)
        audit = seen_links(unique,rgb,observed,held,size)
        visible = sum(row['visible'] for row in audit)
        support = sum(row['supported'] for row in audit)
        conflict = sum(row['conflict'] for row in audit)
        separate = len(attachments)>1 and len(set(labels))>1
        fit = seen_links(unique,rgb,observed,training,size)
        fit_visible = sum(row['visible'] for row in fit)
        fit_inside = sum(row['supported'] for row in fit)
        fit_conflict = sum(row['conflict'] for row in fit)
        actual_support = (fit_visible>=18 and fit_inside>=.94*fit_visible and
                          fit_conflict<=max(1,.015*fit_visible)) if kind=='upright' else source_votes>=3
        passed = separate and actual_support and visible>=12 and support>=.90*visible and conflict==0
        diagnostics.append(dict(kind=kind,source_votes=source_votes,attachments=attachments.tolist(),
                                endpoints=labels.tolist(),audit=audit,visible=visible,support=support,
                                fit_visible=fit_visible,fit_inside=fit_inside,fit_conflict=fit_conflict,
                                first=start.tolist(),last=stop.tolist(),
                                conflict=conflict,accepted=passed))
        if passed:
            accepted.append((unique,rgb))
            room.update(map(tuple,unique))
    added = np.vstack([a for a,_ in accepted]) if accepted else np.empty((0,3),dtype=int)
    final = np.vstack((kept,added))
    colors_final = np.vstack([palette,*[b for _,b in accepted]])
    reports = dict(before_components=len(np.unique(ids)),after_components=len(np.unique(component_ids(final))),
                   removed_components=int(len(np.unique(ids[foreign]))),removed=int(foreign.sum()),
                   added=len(added),photo_search=search,links=diagnostics)
    (output/'report.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    np.savez_compressed(output/'voxels.npz',before=before,before_colors=colors,cells=final,
                        colors=colors_final,removed=before[foreign],added=added,size=size)
    print(json.dumps(reports),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('mesh_file','observation_dir','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--earlier-links',type=Path,help='Previously confirmed room connections to check at this resolution')
    run(**vars(parser.parse_args()))
