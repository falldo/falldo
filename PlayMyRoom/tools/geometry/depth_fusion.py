"""Confidence-weighted, projective TSDF on an Open3D CPU sparse grid.

Open3D supplies storage/frustum selection/marching cubes. No semantic shape priors,
surface smoothing, hole filling, or automatic registration is applied here.
"""
import numpy as np
from scipy.ndimage import maximum_filter,minimum_filter


def camera_matrix(meta):
    from tools.geometry.shape_geometry import rotation_matrix
    # ARCore camera (+X right,+Y up,-Z forward) -> OpenCV (+X right,+Y down,+Z forward).
    rotation=rotation_matrix(meta['camera_rotation_xyzw'])@np.diag([1.,-1.,-1.])
    pose=np.eye(4);pose[:3,:3]=rotation;pose[:3,3]=meta['camera_translation_m']
    fx,fy,cx,cy=meta['depth_intrinsics_fx_fy_cx_cy']
    return np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]]),np.linalg.inv(pose)


def prepare_depth(meta,full,raw,confidence,*,fresh_raw=True,raw_only=False,edge_jump=.06,depth_max=3.):
    high=(raw>=200)&(raw<=depth_max*1000)&(confidence>=128)&fresh_raw
    full_valid=(full>=200)&(full<=depth_max*1000)
    if raw_only:full_valid[:]=False
    depth=np.where(high,raw,np.where(full_valid,full,0)).astype('float32')*.001
    # Do not integrate pixels adjacent to a large measured depth discontinuity as a curtain.
    far=maximum_filter(depth,size=3,mode='nearest')
    near=minimum_filter(np.where(depth>0,depth,np.inf),size=3,mode='nearest')
    edge=(far-near)>edge_jump
    valid=(depth>0)&~edge
    high &=valid
    weights=np.where(high,confidence.astype('float32')/255,.12)*valid
    return np.where(valid,depth,0).astype('float32'),weights.astype('float32'),high


class WeightedTSDF:
    def __init__(self,voxel=.0075,trunc=.03,depth_max=3.,max_blocks=16000):
        import open3d as o3d
        if not 0<voxel<=trunc<.2:raise ValueError('Invalid voxel/truncation sizes')
        self.o3d=o3d;self.voxel=voxel;self.trunc=trunc;self.depth_max=depth_max;self.max_blocks=max_blocks
        self.grid=o3d.t.geometry.VoxelBlockGrid(attr_names=('tsdf','weight','raw_weight','raw_free_weight','color'),
            attr_dtypes=(o3d.core.float32,)*5,attr_channels=((1,),(1,),(1,),(1,),(3,)),
            voxel_size=voxel,block_resolution=8,block_count=4000,device=o3d.core.Device('CPU:0'))
        self.frames=0

    def integrate(self,meta,depth,pixel_weight,raw_mask,rgb,bounds=None):
        if not np.any(depth):return 0
        o3d=self.o3d;k,extrinsic=camera_matrix(meta)
        kt=o3d.core.Tensor(k,dtype=o3d.core.float64);et=o3d.core.Tensor(extrinsic,dtype=o3d.core.float64)
        image=o3d.t.geometry.Image(np.ascontiguousarray(depth))
        blocks=self.grid.compute_unique_block_coordinates(image,kt,et,depth_scale=1.,depth_max=self.depth_max,
                                                         trunc_voxel_multiplier=self.trunc/self.voxel)
        if len(blocks)==0:return 0
        block_array=np.unique(blocks.numpy(),axis=0).astype('int32')
        if bounds is not None:
            low,high=bounds;starts=block_array*(8*self.voxel);ends=starts+8*self.voxel
            keep=np.all(ends>=low,axis=1)&np.all(starts<=high,axis=1);block_array=block_array[keep]
        if not len(block_array):return 0
        if self.grid.hashmap().size()+len(block_array)>self.max_blocks:
            # Conservative preallocation bound, even when some keys may already exist.
            raise ValueError('Sparse grid block budget reached; reduce scan extent or resolution')
        blocks=o3d.core.Tensor(block_array,dtype=o3d.core.int32)
        self.grid.hashmap().activate(blocks)
        buffers,_=self.grid.hashmap().find(blocks)
        coordinates,indices=self.grid.voxel_coordinates_and_flattened_indices(buffers)
        xyz=coordinates.numpy();flat=indices.numpy().reshape(-1)
        camera=xyz@extrinsic[:3,:3].T+extrinsic[:3,3]
        z=camera[:,2];positive=z>.1;safe=np.maximum(z,.001)
        u=np.rint(k[0,0]*camera[:,0]/safe+k[0,2]).astype(int)
        v=np.rint(k[1,1]*camera[:,1]/safe+k[1,2]).astype(int)
        h,w=depth.shape;keep=positive&(u>=0)&(u<w)&(v>=0)&(v<h)
        if bounds is not None:keep &=np.all(xyz>=bounds[0],axis=1)&np.all(xyz<=bounds[1],axis=1)
        selected=np.flatnonzero(keep);x,y=u[selected],v[selected]
        measured=depth[y,x];weight=pixel_weight[y,x];sdf=measured-z[selected]
        keep=(measured>0)&(weight>0)&(sdf>=-self.trunc)
        selected=selected[keep];x,y=x[keep],y[keep];sdf=np.minimum(sdf[keep]/self.trunc,1.)
        weight=weight[keep];idx=flat[selected]
        # .numpy() is a CPU view into Open3D's current attribute buffers; reacquire after activation.
        volume_weight=self.grid.attribute('weight').numpy().reshape(-1)
        tsdf=self.grid.attribute('tsdf').numpy().reshape(-1)
        raw_weight=self.grid.attribute('raw_weight').numpy().reshape(-1)
        raw_free_weight=self.grid.attribute('raw_free_weight').numpy().reshape(-1)
        color=self.grid.attribute('color').numpy().reshape(-1,3)
        old=volume_weight[idx].copy();total=old+weight
        tsdf[idx]=(tsdf[idx]*old+sdf*weight)/total
        color[idx]=(color[idx]*old[:,None]+rgb[y,x]*weight[:,None])/total[:,None]
        raw_weight[idx]+=weight*raw_mask[y,x]
        raw_free_weight[idx]+=weight*raw_mask[y,x]*(sdf>=.95)
        volume_weight[idx]=total;self.frames+=1
        return len(idx)

    def extract(self):
        mesh=self.grid.extract_triangle_mesh(weight_threshold=.3).to_legacy()
        if len(mesh.vertex_colors) and np.asarray(mesh.vertex_colors).max()>1.01:
            mesh.vertex_colors=self.o3d.utility.Vector3dVector(np.asarray(mesh.vertex_colors)/255.)
        if len(mesh.vertex_colors):mesh.vertex_colors=self.o3d.utility.Vector3dVector(np.clip(np.asarray(mesh.vertex_colors),0,1))
        return mesh

    def field_summary(self):
        active=self.grid.hashmap().active_buf_indices()
        _,indices=self.grid.voxel_coordinates_and_flattened_indices(active);idx=indices.numpy().reshape(-1)
        weight=self.grid.attribute('weight').numpy().reshape(-1)[idx]
        raw=self.grid.attribute('raw_weight').numpy().reshape(-1)[idx]
        tsdf=self.grid.attribute('tsdf').numpy().reshape(-1)[idx]
        return dict(active_blocks=int(self.grid.hashmap().size()),allocated_voxels=len(idx),
            sampled_voxels=int((weight>0).sum()),unobserved_allocated_voxels=int((weight==0).sum()),
            raw_weighted_voxels=int((raw>0).sum()),
            sampled_near_surface_free_candidates=int(((weight>0)&(raw>0)&(tsdf>.9)).sum()),
            note='Unallocated space remains unknown. Positive TSDF is local ray evidence, not global navigability.')

    def state_samples(self,limit=8000):
        """A bounded visualization of local surface/free evidence and adjacent unknown voxels."""
        active=self.grid.hashmap().active_buf_indices()
        coords,indices=self.grid.voxel_coordinates_and_flattened_indices(active)
        idx=indices.numpy().reshape(-1);points=coords.numpy()
        weight=self.grid.attribute('weight').numpy().reshape(-1)[idx]
        raw=self.grid.attribute('raw_weight').numpy().reshape(-1)[idx]
        sdf=self.grid.attribute('tsdf').numpy().reshape(-1)[idx]
        raw_free=self.grid.attribute('raw_free_weight').numpy().reshape(-1)[idx]
        sampled=weight.reshape(-1,8,8,8)>0
        adjacent=np.zeros_like(sampled)
        for axis in (1,2,3):
            a=[slice(None)]*4;b=a.copy();a[axis]=slice(1,None);b[axis]=slice(None,-1)
            adjacent[tuple(a)]|=sampled[tuple(b)];adjacent[tuple(b)]|=sampled[tuple(a)]
        masks=[(weight>0)&(raw>0)&(abs(sdf)<.25),
               (raw_free>=1.5)&(sdf>.95),
               (weight==0)&adjacent.reshape(-1)]
        positions=[];states=[];counts=[]
        for category,mask in enumerate(masks):
            chosen=np.flatnonzero(mask);counts.append(len(chosen))
            if len(chosen)>limit:chosen=chosen[np.linspace(0,len(chosen)-1,limit,dtype=int)]
            positions.extend(points[chosen]);states.extend([category]*len(chosen))
        return np.asarray(positions,dtype='<f4').reshape(-1,3),np.asarray(states,dtype='uint8'),counts


def audit_vertices(points,frames,tolerance=.025):
    """Independent current-depth evidence; hidden/invalid pixels never count as free space."""
    count=len(points);raw_support=np.zeros(count,dtype='uint16');full_support=np.zeros(count,dtype='uint16')
    contradictions=np.zeros(count,dtype='uint16');last_raw=0
    for frame in frames:
        meta,full,raw,conf,rgb,_=frame;k,e=camera_matrix(meta)
        fresh=int(meta['raw_timestamp_ns'])>last_raw;last_raw=max(last_raw,int(meta['raw_timestamp_ns']))
        depth,_,high=prepare_depth(meta,full,raw,conf,fresh_raw=fresh)
        for start in range(0,count,50000):
            p=points[start:start+50000]@e[:3,:3].T+e[:3,3];z=p[:,2];safe=np.maximum(z,.001)
            u=np.rint(k[0,0]*p[:,0]/safe+k[0,2]).astype(int);v=np.rint(k[1,1]*p[:,1]/safe+k[1,2]).astype(int)
            h,w=depth.shape;valid=(z>.2)&(u>=0)&(u<w)&(v>=0)&(v<h)
            local=np.flatnonzero(valid);x,y=u[local],v[local];index=local+start
            observed=depth[y,x];strong=high[y,x];delta=observed-z[local]
            raw_support[index]+=strong&(abs(delta)<=tolerance)
            full_support[index]+=(observed>0)&~strong&(abs(delta)<=tolerance)
            contradictions[index]+=strong&(conf[y,x]>=180)&(delta>.05)
    return raw_support,full_support,contradictions


def trim_mesh(mesh,frames,voxel,raw_only=False):
    import open3d as o3d
    points=np.asarray(mesh.vertices);faces=np.asarray(mesh.triangles)
    raw,full,contradiction=audit_vertices(points,frames)
    supported=((raw>=2) if raw_only else (raw+full>=2))&(contradiction<2)
    keep=np.all(supported[faces],axis=1)
    centers=points[faces].mean(axis=1)
    center_raw,center_full,center_free=audit_vertices(centers,frames)
    keep &= ((center_raw>=2) if raw_only else (center_raw+center_full>=2))&(center_free<2)
    for a,b in [(0,1),(1,2),(2,0)]:keep &=np.linalg.norm(points[faces[:,a]]-points[faces[:,b]],axis=1)<=3*voxel
    kept_faces=faces[keep];used=np.unique(kept_faces);mapping=np.full(len(points),-1,dtype=int);mapping[used]=np.arange(len(used))
    result=o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(points[used]),o3d.utility.Vector3iVector(mapping[kept_faces]))
    if len(mesh.vertex_colors):result.vertex_colors=o3d.utility.Vector3dVector(np.asarray(mesh.vertex_colors)[used])
    result.compute_vertex_normals()
    raw_supported=raw[used]>=2
    provenance=dict(raw_views=raw[used].tolist(),full_views=full[used].tolist(),free_contradictions=contradiction[used].tolist())
    statistics=dict(extracted_vertices=len(points),extracted_triangles=len(faces),kept_vertices=len(used),kept_triangles=len(kept_faces),
        removed_triangles=int((~keep).sum()),raw_supported_vertices=int(raw_supported.sum()),
        full_dependent_vertices=int((~raw_supported).sum()),
        raw_supported_triangles=int((np.all(raw_supported[mapping[kept_faces]],axis=1)&(center_raw[keep]>=2)).sum()) if len(kept_faces) else 0)
    provenance['triangle_raw_views']=center_raw[keep].tolist()
    return result,provenance,statistics
