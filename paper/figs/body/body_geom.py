"""Geometry of Figure 2: model-frame decode and the pinhole of the model frames (as the serving layer's frame code)."""
import numpy as np

K = dict(road=(910., 256., 47.6), wide=(455., 256., 151.8))
SLOT = dict(road=0, wide=1)
# hinge footprint about the rear axle, lib/drivable_hinge.py CORNERS (Pacifica)
FRONT, REAR, HALF = 4.049, -1.127, 1.1485


def rgb(frame, cam="wide"):
    """(2, 6, 128, 256) uint8 -> (256, 512, 3) uint8: Y from the four packed channels, chroma upsampled, libjpeg's full-range YCbCr."""
    f = np.asarray(frame)[SLOT[cam]].astype(np.float32)
    Y = np.empty((256, 512), np.float32)
    Y[0::2, 0::2], Y[1::2, 0::2], Y[0::2, 1::2], Y[1::2, 1::2] = f[0], f[1], f[2], f[3]
    U, V = (np.repeat(np.repeat(f[i], 2, 0), 2, 1) - 128 for i in (4, 5))
    return np.clip(np.stack([Y + 1.402 * V, Y - .344136 * U - .714136 * V, Y + 1.772 * U], -1), 0, 255).astype(np.uint8)


def project(P, cam_t, cam="wide"):
    """Rig-frame points (n, 3), x forward, y left, z up -> pixels (n, 2) and depth (n,) along x."""
    P = np.asarray(P, float).reshape(-1, 3) - np.asarray(cam_t, float)
    f, cx, cy = K[cam]
    x = np.where(np.abs(P[:, 0]) < 1e-3, 1e-3, P[:, 0])
    return np.c_[cx - f * P[:, 1] / x, cy - f * P[:, 2] / x], P[:, 0]


def clip_near(P, cam_t, near=1.2):
    """Polygon (n, 3) clipped to depth >= near in front of the camera (Sutherland-Hodgman on one plane)."""
    d = np.asarray(P)[:, 0] - cam_t[0] - near
    out = []
    for i in range(len(P)):
        a, b, da, db = P[i], P[(i + 1) % len(P)], d[i], d[(i + 1) % len(P)]
        if da >= 0:
            out.append(a)
        if da * db < 0:
            out.append(a + (b - a) * da / (da - db))
    return np.array(out) if len(out) >= 3 else None


def footprint(pose, z=0., front=FRONT, rear=REAR, half=HALF):
    """Rear-axle pose (x, y, yaw) -> corners (4, 3): front-left, front-right, rear-right, rear-left."""
    x, y, psi = pose
    c, s = np.cos(psi), np.sin(psi)
    L = np.array([[front, half], [front, -half], [rear, -half], [rear, half]])
    return np.c_[x + c * L[:, 0] - s * L[:, 1], y + s * L[:, 0] + c * L[:, 1], np.full(4, z)]


def box_corners(b, z=0., h=0.):
    """(x, y, yaw, length, width) -> corners (4, 3) at height z + h."""
    x, y, psi, l_, w = b
    c, s = np.cos(psi), np.sin(psi)
    L = np.array([[l_, w], [l_, -w], [-l_, -w], [-l_, w]]) / 2
    return np.c_[x + c * L[:, 0] - s * L[:, 1], y + s * L[:, 0] + c * L[:, 1], np.full(4, z + h)]


def to_rig(xyz, anchor, z0):
    """Local-frame points (n, 3) -> rig frame at t0."""
    xyz = np.asarray(xyz, float)
    c, s = np.cos(anchor[2]), np.sin(anchor[2])
    d = xyz[:, :2] - anchor[:2]
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], xyz[:, 2] - z0]


def polylines(edges, eoff, anchor, z0, r=120.):
    """edges_xyz + edges_off -> list of rig-frame polylines near the ego."""
    out = []
    for a, b in zip(eoff[:-1], eoff[1:]):
        p = to_rig(edges[a:b], anchor, z0)
        if len(p) > 1 and (np.hypot(p[:, 0], p[:, 1]) < r).any():
            out.append(p)
    return out
