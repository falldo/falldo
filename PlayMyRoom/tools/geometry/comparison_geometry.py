"""Geometry shared by the three-method evaluation. No shape or physical-size priors."""
import numpy as np


def similarity_from_centers(source, target):
    x, y = np.asarray(source, float), np.asarray(target, float)
    if x.shape != y.shape or x.ndim != 2 or x.shape[1] != 3 or len(x) < 3:
        raise ValueError('Need matching camera centers')
    xc, yc = x-x.mean(0), y-y.mean(0)
    singular = np.linalg.svd(xc, compute_uv=False)
    if singular[1] < 1e-4 or singular[1]/singular[0] < .005:
        raise ValueError('Camera-center trajectory is nearly collinear')
    u, values, vt = np.linalg.svd(yc.T @ xc / len(x))
    sign = np.ones(3); sign[-1] = np.linalg.det(u @ vt)
    rotation = u @ np.diag(sign) @ vt
    scale = float((values*sign).sum()/np.mean(np.sum(xc*xc, axis=1)))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid scale alignment')
    translation = y.mean(0)-scale*rotation@x.mean(0)
    residual = np.linalg.norm(scale*x@rotation.T+translation-y, axis=1)
    return scale, rotation, translation, residual, singular


def camera_centers(extrinsics):
    e = np.asarray(extrinsics)
    return -np.einsum('nij,nj->ni', e[:, :3, :3].transpose(0, 2, 1), e[:, :3, 3])


def similarity_from_camera_frames(source, target):
    """Secondary control: rotation from camera orientations, scale/offset from centers.

    Uses only the training cameras, never image features, depth or physical dimensions.
    Useful when the path is nearly straight and centers poorly constrain roll about it.
    """
    source, target = np.asarray(source), np.asarray(target)
    rotations = np.array([t[:3,:3].T@s[:3,:3] for s,t in zip(source,target)])
    u, _, vt = np.linalg.svd(rotations.sum(0))
    sign = np.ones(3); sign[-1] = np.linalg.det(u@vt)
    rotation = u@np.diag(sign)@vt
    x,y = camera_centers(source),camera_centers(target)
    xc,yc=x-x.mean(0),y-y.mean(0)
    scale=float(np.sum((xc@rotation.T)*yc)/np.sum(xc*xc))
    if not np.isfinite(scale) or scale<=0: raise ValueError('Invalid camera-frame scale')
    translation=y.mean(0)-scale*rotation@x.mean(0)
    residual=np.linalg.norm(scale*x@rotation.T+translation-y,axis=1)
    return scale,rotation,translation,residual


def backproject(depth, intrinsic, extrinsic):
    h, w = depth.shape
    y, x = np.indices((h, w))
    camera = np.column_stack(((x.ravel()-intrinsic[0, 2])*depth.ravel()/intrinsic[0, 0],
                              (y.ravel()-intrinsic[1, 2])*depth.ravel()/intrinsic[1, 1], depth.ravel()))
    return (camera-extrinsic[:3, 3]) @ extrinsic[:3, :3]


def grid_faces(depth, jump=.06):
    h, w = depth.shape
    index = np.arange(h*w).reshape(h, w)
    faces = np.vstack((np.column_stack((index[:-1, :-1].ravel(), index[:-1, 1:].ravel(), index[1:, :-1].ravel())),
                       np.column_stack((index[:-1, 1:].ravel(), index[1:, 1:].ravel(), index[1:, :-1].ravel()))))
    z = depth.ravel()[faces]
    return faces[(z.min(1)>.2) & (z.max(1)<5) & (np.ptp(z, axis=1)<=jump)]
