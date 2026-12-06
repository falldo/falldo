"""Check source identity, cross-view IDs and inferred geometry without claiming real accuracy."""
import argparse
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
from tools.geometry.shape_geometry import project_world,sample_polygon,polygon_distance


def check(directory):
    directory=Path(directory);root=directory/'objects';report=json.loads((root/'reconstruction.json').read_bytes())
    frames={f['sequence']:f for f in report['frames']}
    for seq,frame in frames.items():
        assert hashlib.sha256((directory/f'{seq:04d}.rsc').read_bytes()).hexdigest()==frame['source_sha256']
        assert frame['session_id']==report['session_id']
        ids=[p['track_id'] for p in frame['objects'] if 'track_id' in p]
        assert len(ids)==len(set(ids)),'Two objects assigned to one track in a frame'
        for p in frame['objects']:
            mask=np.array(Image.open(root/f'{seq:04d}'/p['mask']))
            assert mask.shape==(frame['metadata']['reference_rgb_height'],frame['metadata']['reference_rgb_width'])
            assert int((mask>0).sum())==p['pixel_count']
    accepted=[]
    for mesh in report['meshes']:
        v=np.array(mesh['vertices_world_m']);faces=np.array(mesh['faces'])
        assert np.isfinite(v).all() and faces.min()>=0 and faces.max()<len(v)
        assert not mesh['physical_dimensions_verified']
        if mesh['category']=='desk':continue
        plane=np.array(mesh['support_plane']);np.testing.assert_allclose(np.linalg.norm(plane[:3]),1,atol=1e-7)
        n=4 if mesh['kind']=='cuboid' else len(v)//2
        np.testing.assert_allclose(v[:n]@plane[:3]+plane[3],0,atol=1e-7)
        track=next(t for t in report['tracks'] if t['id']==mesh['id'])
        for view in mesh['views']:
            frame=frames[view['sequence']];obs=next(o for o in track['observations'] if o['sequence']==view['sequence'])
            obj=next(p for p in frame['objects'] if p['index']==obs['index'])
            mask=np.array(Image.open(root/f"{frame['sequence']:04d}"/obj['mask']))>0
            assert not (mask[:2].any() or mask[-2:].any() or mask[:,:2].any() or mask[:,-2:].any()),'Truncated contour used as full silhouette'
            contours,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            polygon=cv2.approxPolyDP(cv2.convexHull(max(contours,key=cv2.contourArea)),1.,True).reshape(-1,2)
            uv=project_world(v,frame['metadata']);hull=uv[ConvexHull(uv).vertices]
            errors=np.r_[polygon_distance(sample_polygon(hull,48),polygon),polygon_distance(sample_polygon(polygon,48),hull)]
            assert abs(float(np.median(errors))-view['boundary_median_px'])<1e-6
        if mesh['accepted']:
            assert len(mesh['views'])>=3 and max(r['boundary_median_px'] for r in mesh['views'])<8
            if mesh.get('excluded_views'):assert len(mesh['views'])/mesh['candidate_view_count']>=.8
            accepted.append(mesh['id'])
    print(f'PASS: {len(frames)} source frames, unique per-view IDs, mask pixels, support/indices and reprojections; accepted={accepted}')
    print('Semantic labels, track identity and physical dimensions still require review. This is a file/geometry check.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);check(p.parse_args().directory)
