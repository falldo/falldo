"""Recover missing room-plane patches from depth footprints and photo continuity."""

import argparse
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy import ndimage

from tools.experiments.compare_object_mesh import cast, ray_scene
from tools.reconstruction.rebuild_fine_room import export
from tools.reconstruction.reconstruct_room_surfaces import reconstruction_inputs
from tools.objects.refine_registered_furniture import existing_room
from tools.objects.refine_voxel_objects import face_owners
from tools.geometry.room_envelope import infer_envelope, preserve_openings
from tools.geometry.voxelize_da3_cloud import exposed_voxel_surface


def footprint_evidence(points, normal, level, views, coarse):
    """Measure support over a tile footprint, distinguishing occlusion and free space."""
    axis = int(np.argmax(abs(normal)))
    tangent = np.delete(np.arange(3),axis)
    offsets = np.zeros((5,3))
    offsets[1:,tangent] = np.array([[-1,-1],[-1,1],[1,-1],[1,1]])*.35*coarse
    offsets[:,axis] = -(offsets[:,tangent]@normal[tangent])/normal[axis]
    samples = (points[:,None,:]+offsets).reshape(-1,3)
    measured = np.zeros(len(points),dtype=int)
    appearance = np.zeros(len(points),dtype=int)
    open_views = np.zeros(len(points),dtype=int)
    rgb = np.zeros((len(points),3))
    rgb_count = np.zeros(len(points),dtype=int)
    for view in views:
        pose = view['pose']
        camera = samples@pose[:3,:3].T+pose[:3,3]
        idx = np.flatnonzero(camera[:,2]>.1)
        k = view['intrinsic'].intrinsic_matrix
        uv = np.rint(camera[idx,:2]/camera[idx,2,None]*k.diagonal()[:2]+k[:2,2]).astype(int)
        h,w = view['depth'].shape
        inside = ((uv>=0)&(uv<[w,h])).all(axis=1)
        idx = idx[inside]
        if not len(idx):
            continue
        u,v = uv[inside].T
        depth = view['depth'][v,u]
        delta = depth-camera[idx,2]
        hits = (depth>.1)&(abs(delta)<.85*coarse)
        # One positively measured farther surface certifies an open ray.
        through = (depth>.1)&(delta>2.5*coarse)
        echoes = np.bincount(idx[hits]//5,minlength=len(points))
        measured += echoes>=2
        open_views += np.bincount(idx[through]//5,minlength=len(points))>=2
        if axis!=1 and not hits.any():
            continue
        photo = view['rgb'][v,u].astype(float)/255
        trusted = hits.copy()
        if axis==1:
            # Textureless ceiling or floor can have invalid depth. Accept
            # appearance evidence only close to an actual plane return in
            # the same image and with a matching local surface color.
            z = view['depth']
            normal_ray = view['directions']@normal
            plane_pixels = (z>.1)&(abs(view['eye']@normal+normal_ray*z-level)<.8*coarse)
            if plane_pixels.any():
                dist,nearest = ndimage.distance_transform_edt(~plane_pixels,return_indices=True)
                near_rgb = view['rgb'][nearest[0,v,u],nearest[1,v,u]].astype(float)/255
                same = (dist[v,u]<=24)&(np.linalg.norm(photo-near_rgb,axis=1)<.14)
                same &= (depth<=.1)|hits
                appearance += np.bincount(idx[same]//5,minlength=len(points))>=3
                trusted |= same
        rgb_count += np.bincount(idx[trusted]//5,minlength=len(points))
        for channel in range(3):
            rgb[:,channel] += np.bincount(idx[trusted]//5,weights=photo[trusted,channel],minlength=len(points))
    return measured,appearance,open_views,rgb/np.maximum(rgb_count[:,None],1)


def plane_candidate(positions, normal, center, baseline, views, coarse, size, inside):
    axis = int(np.argmax(abs(normal)))
    tangent = np.delete(np.arange(3),axis)
    # The prior supplies the room domain. Test whether each quarter-tile's
    # own rays really support its extrapolation before occupying it.
    grid = np.floor(positions).astype(int)
    planar = abs((baseline+.5)*size@normal-center@normal)<1.1*coarse
    surface = np.unique(baseline[planar][:,tangent]//2,axis=0)
    if not len(surface):
        return np.empty((0,3),int),np.empty((0,3)),np.empty(0,bool),{}
    xy = grid[:,tangent]
    low = np.vstack((xy,surface)).min(axis=0)-1
    dimensions = tuple((np.vstack((xy,surface))-low).max(axis=0)+2)
    domain = np.zeros(dimensions,dtype=bool)
    found = domain.copy()
    domain[tuple((xy-low).T)] = True
    found[tuple((surface-low).T)] = True
    opening = preserve_openings(found,domain) if axis!=1 else np.zeros_like(found)
    ids = tuple((xy-low).T)
    eligible = ~found[ids]&~opening[ids]
    points = positions[eligible]*coarse
    if not len(points):
        return np.empty((0,3),int),np.empty((0,3)),np.empty(0,bool),{}
    measured,appearance,open_views,colors = footprint_evidence(points,normal,center@normal,views,coarse)
    supported = measured>=2
    guessed = (axis==1)&(appearance>=2)&(measured<2)
    keep = (supported|guessed)&(open_views==0)
    offsets = np.indices((2,2)).reshape(2,-1).T
    tiles = np.repeat((grid[eligible][keep]*2)[:,None,:],len(offsets),axis=1)
    tiles[:,:,tangent] += offsets
    uv = (tiles[:,:,tangent]+.5)*size
    y = (center@normal - uv@normal[tangent])/normal[axis]
    # Quantize the visible face facing the room, rather than the containing
    # cube. With floor(), all hits on the underside of a ceiling move toward
    # the camera, and shallow angles amplify that systematic depth error.
    face = np.rint(y/size).astype(int)
    tiles[:,:,axis] = face - int(inside[axis]>center[axis])
    report = dict(tested=len(points),through=int((open_views>0).sum()),opening_prior=int(opening[ids].sum()),
                  supported=int((keep&supported).sum()),appearance=int((keep&guessed).sum()))
    return tiles.reshape(-1,3),np.repeat(colors[keep],len(offsets),axis=0),np.repeat(guessed[keep],len(offsets)),report


def check_patch(before, patch, views, tolerance):
    """Validate visible additions against held depth before replacing the room version."""
    rows = {}
    for view in views:
        depth = view['depth'][::2,::2].ravel()
        valid = depth>.1
        directions = view['directions'][::2,::2].reshape(-1,3)[valid]
        rays = np.column_stack((np.broadcast_to(view['eye'],directions.shape),directions))
        prior,_ = cast(before,rays)
        added,_ = cast(patch,rays)
        old_delta = abs(prior-depth[valid])
        error = added-depth[valid]
        changed = added+.003<prior
        good = abs(error)<=tolerance
        rows[view['key']] = dict(visible=int(changed.sum()),
                                gained=int((changed&good&(old_delta>tolerance)).sum()),
                                lost=int((changed&~good&(old_delta<=tolerance)).sum()),
                                early=int((changed&(error<-tolerance)).sum()))
    return rows


def remove_blocked_cells(cells, colors, frames, size, *, tolerance):
    """Reject cells whose actual exposed faces intercept measured free space."""
    mesh = exposed_voxel_surface(cells,colors,np.zeros(3),size)
    faces = np.rint(np.asarray(mesh.vertices).reshape(-1,4,3)/size).astype(int)
    owners,_ = face_owners(faces)
    scene = ray_scene(mesh)
    conflicts = np.zeros(len(owners),dtype=bool)
    for view in frames:
        depth = view['depth'][::2,::2].ravel()
        useful = depth>.1
        directions = view['directions'][::2,::2].reshape(-1,3)[useful]
        rays = np.column_stack((np.broadcast_to(view['eye'],directions.shape),directions))
        hits = scene.cast_rays(o3d.core.Tensor(rays.astype('f4')),nthreads=4)
        error = hits['t_hit'].numpy()-depth[useful]
        early = error < -tolerance
        conflicts[hits['primitive_ids'].numpy()[early]//2] = True
    removed = set(map(tuple,owners[conflicts]))
    return removed


def run(base, source, reader, manifest, baseline, labels, output, *, ceiling_only=False):
    meta,training,held,_ = reconstruction_inputs(base,source,reader,manifest)
    coarse = meta['voxel_size_in_source_units']
    origin = np.asarray(meta['voxel_grid_origin'])
    basis = np.asarray(meta['voxel_grid_to_world_rotation'])
    eye = (np.asarray(meta['capture_view']['position'])-origin)@basis/coarse
    planes = [(np.asarray(p['normal'])@basis,(np.asarray(p['center'])-origin)@basis)
              for p in meta['room_grid_planes']]
    _,_,_,previous_room = existing_room(base,meta)
    envelope = infer_envelope(np.array(sorted(previous_room)),[(n,c/coarse) for n,c in planes],eye)
    if envelope is None:
        raise ValueError('The baseline does not establish a room envelope')
    with np.load(baseline/'voxels.npz') as data:
        cells,colors,size,inferred = data['cells'],data['colors'],float(data['size']),data['inferred']
    if not np.isclose(coarse,2*size):
        raise ValueError('The baseline needs a grid at half the room-reference spacing')
    current = exposed_voxel_surface(cells,colors,np.zeros(3),size)
    before = ray_scene(current)
    saved = dict(zip(map(tuple,cells),colors))
    estimates = set(map(tuple,inferred))
    records = {}
    additions = {}
    for index,positions in envelope.targets.items():
        normal,center = planes[index]
        if ceiling_only and (np.argmax(abs(normal))!=1 or not np.isclose(center[1]/coarse,envelope.ceiling)):
            continue
        patch,palette,guess,report = plane_candidate(positions,normal,center,cells,training,coarse,size,eye*coarse)
        unique = {tuple(cell):(color,bool(predicted)) for cell,color,predicted in zip(patch,palette,guess)
                  if tuple(cell) not in saved}
        if not unique:
            continue
        proposed = np.array(list(unique))
        paint = np.array([color for color,_ in unique.values()])
        blocked = remove_blocked_cells(proposed,paint,training,size,tolerance=1.7*size)
        unique = {cell:info for cell,info in unique.items() if cell not in blocked}
        if not unique:
            continue
        proposed = np.array(list(unique))
        paint = np.array([color for color,_ in unique.values()])
        candidate = exposed_voxel_surface(proposed,paint,np.zeros(3),size)
        audit = check_patch(before,ray_scene(candidate),held,1.35*size)
        total = {key:sum(row[key] for row in audit.values()) for key in ('visible','gained','lost','early')}
        checked = set()
        # Only trim proposed faces for which the validation split shows a real
        # foreground conflict. Validate the resulting scene on fresh views.
        if total['gained']>=15 and total['gained']>=4*total['lost'] and total['early']>10:
            checked = remove_blocked_cells(proposed,paint,held,size,tolerance=1.35*size)
            unique = {cell:info for cell,info in unique.items() if cell not in checked}
            if not unique:
                continue
            proposed = np.array(list(unique))
            paint = np.array([color for color,_ in unique.values()])
            candidate = exposed_voxel_surface(proposed,paint,np.zeros(3),size)
            audit = check_patch(before,ray_scene(candidate),held,1.35*size)
            total = {key:sum(row[key] for row in audit.values()) for key in ('visible','gained','lost','early')}
        records[index] = dict(axis=int(np.argmax(abs(normal))),candidate=len(proposed),removed_blocking=len(blocked),
                              removed_validation=len(checked),**report,validation=total)
        # Entire physical patches are selected from the evidence assembled
        # above, using a reserved validation set only for regression gating.
        accept = total['gained']>=15 and total['gained']>=4*total['lost'] and total['early']<=10
        records[index]['accepted'] = accept
        if accept:
            additions.update((key,color) for key,(color,_) in unique.items())
            estimates.update(key for key,(_,guess) in unique.items() if guess)
        print(index,records[index],flush=True)
    output.mkdir(parents=True,exist_ok=False)
    report = dict(planes=records,added=len(additions),retained=len(cells),estimated=len(estimates)-len(inferred),
                  ceiling_only=ceiling_only)
    (output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if not additions:
        return
    final = np.concatenate((cells,np.array(list(additions))))
    palette = np.concatenate((colors,np.array(list(additions.values()))))
    geometry = exposed_voxel_surface(final,palette,np.zeros(3),size)
    np.savez_compressed(output/'voxels.npz',cells=final,colors=palette,size=size,
                        inferred=np.array(sorted(estimates)).reshape(-1,3))
    export(base,labels,output,meta,geometry,coarse,size,len(final),estimates)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','source','reader','manifest','baseline','labels','output'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--ceiling-only',action='store_true',help='Evaluate the ceiling separately from vertical and floor candidates')
    run(**vars(parser.parse_args()))
