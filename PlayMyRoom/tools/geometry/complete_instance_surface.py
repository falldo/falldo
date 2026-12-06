"""Close small, supported gaps in an individual observed surface."""

import argparse
from dataclasses import dataclass
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree


@dataclass
class Boundary:
    indices: np.ndarray
    center: np.ndarray
    frame: np.ndarray
    radius: float
    flatness: float
    outward: np.ndarray
    inward: float
    adjacent: np.ndarray


def boundaries(points, faces):
    """Follow oriented boundary half-edges whose vertices each have degree two."""
    triangles = np.column_stack((faces[:, 1], faces[:, 2], faces[:, 0]))
    opposite = np.roll(faces, -2, axis=1).ravel()
    directed = np.column_stack((faces.ravel(), triangles.ravel()))
    _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                   return_inverse=True, return_counts=True)
    edge = counts[inverse] == 1
    rim = directed[edge]
    interior = opposite[edge]
    source, target = rim.T
    unique, degree = np.unique(rim, return_counts=True)
    regular = set(map(int, unique[degree == 2]))
    successor = {int(a): (int(b), int(c)) for (a,b),c in zip(rim,interior)
                 if a in regular and b in regular}
    done = set()
    for first in successor:
        if first in done:
            continue
        loop, neighbors = [], []
        vertex = first
        while vertex in successor and vertex not in done:
            done.add(vertex)
            loop.append(vertex)
            vertex, neighbor = successor[vertex]
            neighbors.append(neighbor)
        if vertex != first or len(loop) < 6:
            continue
        indices = np.array(loop)
        xyz = points[indices]
        next_xyz = np.roll(xyz,-1,axis=0)
        weights = np.linalg.norm(next_xyz-xyz,axis=1)
        if np.any(weights <= 1e-9):
            continue
        midpoints = (xyz+next_xyz)*.5
        center = np.average(midpoints,axis=0,weights=weights)
        _,_,frame = np.linalg.svd((midpoints-center)*np.sqrt(weights[:,None]),full_matrices=False)
        radial = center-midpoints
        radius = float(np.average(np.linalg.norm(radial,axis=1),weights=weights))
        if radius <= 1e-8:
            continue
        unit_edges = (next_xyz-xyz)/weights[:,None]
        conormal = midpoints-points[neighbors]
        conormal -= unit_edges*(conormal*unit_edges).sum(axis=1,keepdims=True)
        size = np.linalg.norm(conormal,axis=1)
        conormal /= np.maximum(size,1e-9)[:,None]
        radial /= np.maximum(np.linalg.norm(radial,axis=1),1e-9)[:,None]
        inward = float(np.average((conormal*radial).sum(axis=1),weights=weights))
        outward = np.average(conormal,axis=0,weights=weights)
        flatness = float(np.max(np.abs((xyz-center)@frame[2]))/radius)
        yield Boundary(indices,center,frame,radius,flatness,outward,inward,np.array(neighbors))


def arc(points):
    closed = np.vstack((points,points[0]))
    distance = np.r_[0,np.cumsum(np.linalg.norm(np.diff(closed,axis=0),axis=1))]
    return closed,distance/distance[-1]


def sample_ring(points, fractions):
    closed,distance = arc(points)
    return np.column_stack([np.interp(fractions,distance,column) for column in closed.T])


def stitch(first, second, points):
    """Triangulate two ordered rings without moving either boundary."""
    _,a = arc(points[first])
    _,b = arc(points[second])
    faces = []
    i = j = 0
    while i < len(first) or j < len(second):
        ai,bj = first[i%len(first)],second[j%len(second)]
        if j == len(second) or (i < len(first) and a[i+1] <= b[j+1]):
            i += 1
            faces.append((first[i%len(first)],ai,bj))
        else:
            j += 1
            faces.append((ai,bj,second[j%len(second)]))
    return np.array(faces,dtype=int)


def bridge(points, colors, left, right):
    first = left.indices
    last = right.indices[::-1]
    count = int(np.clip(max(len(first),len(last)),12,72))
    s = np.arange(count)/count
    left_xyz = sample_ring(points[first],s)
    al = left_xyz-left.center
    rclosed,rdist = arc(points[last])
    # Use cyclic arc-length correspondence while retaining the two observed rims.
    start = min(range(len(last)), key=lambda index: np.mean(np.linalg.norm(
        al-sample_ring(rclosed[:-1],(s+rdist[index])%1)+right.center,axis=1)))
    last = np.roll(last,-start)
    right_xyz = sample_ring(points[last],s)
    length = np.linalg.norm(right.center-left.center)
    tangent_a = left.outward/np.linalg.norm(left.outward)*length
    tangent_b = -right.outward/np.linalg.norm(right.outward)*length
    rings = []
    color_rings = []
    _,ldist = arc(points[first])
    _,rdist = arc(points[last])
    ca = np.column_stack([np.interp(s,ldist,np.r_[v,v[0]]) for v in colors[first].T])
    cb = np.column_stack([np.interp(s,rdist,np.r_[v,v[0]]) for v in colors[last].T])
    for t in (.25,.5,.75):
        rings.append((2*t**3-3*t**2+1)*left_xyz+(-2*t**3+3*t**2)*right_xyz+
                     (t**3-2*t**2+t)*tangent_a+(t**3-t**2)*tangent_b)
        color_rings.append((1-t)*ca+t*cb)
    extra = np.vstack(rings)
    indices = np.arange(len(points),len(points)+len(extra)).reshape(3,count)
    all_rings = [first,*indices,last]
    combined = np.vstack((points,extra))
    return extra,np.vstack(color_rings),np.vstack([stitch(a,b,combined) for a,b in
                                                    zip(all_rings,all_rings[1:])])


def close_hole(points, colors, loop):
    rim = loop.indices
    # A simple star-shaped boundary admits a small disk with its rim fixed.
    uvw = (points[rim]-loop.center)@loop.frame.T
    x,y = uvw[:,:2].T
    signed = x*np.roll(y,-1)-y*np.roll(x,-1)
    star = not (np.any(signed < -1e-8) and np.any(signed > 1e-8))
    fit_indices = np.unique(np.r_[rim,loop.adjacent])
    uv = (points[fit_indices]-loop.center)@loop.frame.T/loop.radius
    u,v,w = uv.T
    polynomial = np.column_stack((np.ones(len(u)),u,v,u*u,u*v,v*v))
    coeff,_,rank,_ = np.linalg.lstsq(polynomial,w,rcond=None)
    if rank < 6 or np.sqrt(np.mean((polynomial@coeff-w)**2))>.12 or abs(coeff[0])>.45:
        return None
    if not star:
        faces = triangulate_polygon(uvw[:,:2])
        if faces is None:
            return None
        centers = uvw[faces].mean(axis=1)
        u,v = (centers[:,:2]/loop.radius).T
        polynomial = np.column_stack((np.ones(len(u)),u,v,u*u,u*v,v*v))
        centers[:,2] = polynomial@coeff*loop.radius
        centers = centers@loop.frame+loop.center
        a,b,c = rim[faces].T
        mid = np.arange(len(points),len(points)+len(faces))
        patch = np.column_stack((np.r_[b,c,a],np.r_[a,b,c],np.tile(mid,3)))
        return centers,colors[rim[faces]].mean(axis=1),patch
    # The center follows the curvature of the observed shoulder. A second
    # ring blends this fitted surface into the exact captured boundary.
    u,v = (uvw[:,:2]/(2*loop.radius)).T
    polynomial = np.column_stack((np.ones(len(u)),u,v,u*u,u*v,v*v))
    ring = np.column_stack((uvw[:,:2]/2, (polynomial@coeff*loop.radius+uvw[:,2]*.5+coeff[0]*loop.radius*.5)/2))
    extra = np.vstack((ring,[0,0,coeff[0]*loop.radius]))@loop.frame+loop.center
    inner = np.arange(len(points),len(points)+len(rim))
    center = inner[-1]+1
    sides = stitch(rim,inner,np.vstack((points,extra)))
    disk = np.column_stack((np.roll(inner,-1),inner,np.full(len(inner),center)))
    return extra,np.vstack((colors[rim],colors[rim].mean(axis=0))),np.vstack((sides,disk))


def triangulate_polygon(polygon):
    """Triangulate a simple planar polygon, including concave sampled rims."""
    def cross(a,b):
        return a[...,0]*b[...,1]-a[...,1]*b[...,0]

    signs = cross(polygon,np.roll(polygon,-1,axis=0))
    orientation = np.sign(signs.sum())
    span = np.ptp(polygon,axis=0).max()
    tolerance = 1e-9*span*span
    pending = list(range(len(polygon)))
    faces = []
    while len(pending)>3:
        for i,b in enumerate(pending):
            a,c = pending[i-1],pending[(i+1)%len(pending)]
            A,B,C = polygon[[a,b,c]]
            if orientation*cross(B-A,C-B)<=tolerance:
                continue
            rest = polygon[[j for j in pending if j not in (a,b,c)]]
            inside = ((orientation*cross(B-A,rest-A)>=-tolerance)&
                      (orientation*cross(C-B,rest-B)>=-tolerance)&
                      (orientation*cross(A-C,rest-C)>=-tolerance))
            if not inside.any():
                faces.append((a,b,c))
                del pending[i]
                break
        else:
            return None
    faces.append(tuple(pending))
    return np.asarray(faces,dtype=int)


def complete(points, triangles, colors, *, max_gap=.12, max_hole=.075, accept=None):
    """Return the repaired mesh and the original triangle count for provenance."""
    loops = list(boundaries(points,triangles))
    near = {}
    pairs = []
    edge_ids = [i for i,loop in enumerate(loops) if loop.flatness<=.40 and np.linalg.norm(loop.outward)>=.64]
    for i,j in combinations(edge_ids,2):
        a,b = loops[i],loops[j]
        offset = b.center-a.center
        length = np.linalg.norm(offset)
        radius_ratio = min(a.radius,b.radius)/max(a.radius,b.radius)
        if not (.008 < length <= min(max_gap,3.8*min(a.radius,b.radius))) or radius_ratio < .60:
            continue
        direction = offset/length
        alignment = min(a.outward@direction,-b.outward@direction)
        if alignment < .58 or abs(a.frame[2]@b.frame[2]) < .75:
            continue
        score = length/(alignment*radius_ratio)
        near.setdefault(i,[]).append(score)
        near.setdefault(j,[]).append(score)
        pairs.append((score,i,j))
    occupied = set()
    original_count = len(triangles)
    patches = []

    def append(patch):
        nonlocal points, triangles, colors
        extra,rgb,faces = patch
        geometry = np.vstack((points,extra))
        if accept is not None and not accept(geometry[faces]):
            return False
        points = geometry
        colors = np.vstack((colors,rgb))
        triangles = np.vstack((triangles,faces))
        return True

    for score,i,j in sorted(pairs):
        if i in occupied or j in occupied:
            continue
        if any(sum(candidate<=1.15*score for candidate in near[k])!=1 for k in (i,j)):
            continue
        if append(bridge(points,colors,loops[i],loops[j])):
            occupied.update((i,j))
            patches.append(('bridge',i,j))
    for i,loop in enumerate(loops):
        if (i not in occupied and 2*loop.radius<=max_hole and
                loop.flatness<.48 and loop.inward>.50):
            patch = close_hole(points,colors,loop)
            if patch is not None and append(patch):
                patches.append(('surface',i))
    return points, triangles, colors, dict(boundaries=len(loops), patches=patches,
                                          original_faces=original_count, added_faces=len(triangles)-original_count)


def empty_space_guard(empty_points, clearance):
    """Reject patches that cover points supported as free by camera rays."""
    tree = cKDTree(empty_points)

    def accept(triangles):
        edge = (triangles+np.roll(triangles,1,axis=1))/2
        samples = np.vstack((triangles.mean(axis=1),edge.reshape(-1,3)))
        return bool((tree.query(samples)[0]>=clearance).all())

    return accept


def registered_view_guard(views, *, rendered_depth=False, to_grid=None):
    """Protect visible free space while keeping occlusion and missing depth unknown."""
    from tools.reconstruction.rebuild_fine_room import project

    silhouettes = [binary_dilation(view['region']) for view in views]

    def accept(triangles):
        points = triangles.mean(axis=1)
        if to_grid is not None:
            points = to_grid(points)
        anchor = points.mean(axis=0)
        supporting = []
        contradictory = []
        for view, silhouette in zip(views,silhouettes):
            ids,u,v,candidate = project(points,view)
            if len(ids)<max(4,.18*len(points)):
                continue
            depth = view['depth'][v,u]
            in_mask = silhouette[v,u]
            valid = depth>.1
            visible = valid & (candidate<=depth+.018)
            if visible.sum()<max(4,.18*len(points)):
                continue
            offset = view['eye']-anchor
            direction = offset/np.linalg.norm(offset)
            early = visible & (candidate<depth-.026)
            # A benchmark render can look through a hole in its reference
            # mesh. Its own distance adds no empty-space evidence inside RGB.
            conflict = visible & (~in_mask | (early & (not rendered_depth)))
            if conflict.sum()>=max(4,.15*visible.sum()):
                contradictory.append(direction)
            elif (visible & in_mask).sum()>=.83*visible.sum():
                supporting.append(direction)
        separated = lambda candidates: any(a@b<.985 for a,b in combinations(candidates,2))
        return not separated(contradictory) and separated(supporting)

    return accept


def main():
    import open3d as o3d

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--empty-points',type=Path,help='Array of 3D points confirmed empty, in the input coordinates')
    parser.add_argument('--views',type=Path,help='Registered object observations with a views.json training split')
    parser.add_argument('--rendered-depth',action='store_true',help='Depth rendered from an incomplete reference mesh')
    args = parser.parse_args()
    mesh = o3d.io.read_triangle_mesh(str(args.input))
    if not mesh.has_triangles():
        parser.error('Input needs a triangle surface isolated to one object')
    mesh.remove_duplicated_vertices().remove_duplicated_triangles().remove_degenerate_triangles()
    xyz = np.asarray(mesh.vertices)
    colors = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else np.full(xyz.shape,.58)
    guards = []
    if args.empty_points is not None:
        guards.append(empty_space_guard(np.load(args.empty_points),.006))
    if args.views:
        index = json.loads((args.views/'views.json').read_bytes())
        views = []
        held = {entry['key'] for entry in index.get('audit',[])}
        for entry in index['training']:
            if entry['key'] in held:
                continue
            with np.load(args.views/(entry['key']+'.npz')) as data:
                views.append({key:data[key] for key in ('eye','region','depth','directions')})
        if len(views)<2:
            parser.error('At least two fitting views distinct from audit views are required')
        origin,basis = np.asarray(index['origin']),np.asarray(index['basis'])
        guards.append(registered_view_guard(views,rendered_depth=args.rendered_depth,
                                            to_grid=lambda x:(x-origin)@basis))
    xyz,faces,colors,report = complete(xyz,np.asarray(mesh.triangles),colors,
                                      accept=lambda patch:all(guard(patch) for guard in guards))
    report['guards'] = len(guards)
    result = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(xyz),o3d.utility.Vector3iVector(faces))
    result.vertex_colors = o3d.utility.Vector3dVector(colors)
    result.compute_vertex_normals()
    args.output.mkdir(parents=True,exist_ok=False)
    if not o3d.io.write_triangle_mesh(str(args.output/'surface.ply'),result):
        raise OSError('Could not write the object surface')
    np.save(args.output/'inferred-faces.npy',np.arange(report['original_faces'],len(faces),dtype=int))
    (args.output/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
