"""From the simulator's camera image and ego history to the model's input: 8 policy slots and the ego row.

Every delivered JPEG becomes an openpilot road (focal 910) and wide (focal 455) model frame, sampled from that one camera along level, straight rig axes:
nearest pixel of libjpeg's own YCbCr, 2 x 2 chroma mean. A policy slot holds a frame every 0.2 s back to t0 - 1.4 s, encoded as a pair with the slot before it.

On the 10 Hz track the slots are rendered frames. On the 2 Hz track frames exist 0.5 s apart, so a slot is a keyframe where it is one, else the nearest keyframe
re-projected along the ego track through the road plane. That warp also fills the slots older than the first frame of a rollout.
"""
from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import CubicHermiteSpline, CubicSpline

FRAME = (2, 6, 128, 256)                        # [road, wide] x 4 luma planes + 2 chroma planes
W, H = 512, 256
ROAD_K = np.array([[910.0, 0, 256.0], [0, 910.0, 47.6], [0, 0, 1]])
WIDE_K = np.array([[455.0, 0, 256.0], [0, 455.0, 0.5 * (256 + 47.6)], [0, 0, 1]])
VIEW_FROM_DEVICE = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
OPENCV_TO_VEHICLE = np.array([[0.0, 0, 1], [-1, 0, 0], [0, -1, 0]])   # columns: camera x, y, z in vehicle axes
D_FAR = 60.0                                    # m: rays that miss the road plane hit this sphere
SLOT_T = np.round(np.arange(-7, 1) * 0.2, 3)    # the 8 policy slots, oldest first
T_KEY = np.array([-1.5, -1.0, -0.5, 0.0])       # the 4 ego history times
SLOT_US, KEY_US = np.round(SLOT_T * 1e6).astype(np.int64), np.round(T_KEY * 1e6).astype(np.int64)
SLOT_TOL_US = 30_000
T_IDXS = np.array([10.0 * (i / 32) ** 2 for i in range(33)])   # the plan's time grid
T_OUT = np.arange(1, 9) * 0.5                   # the 8 served poses
POOL = ThreadPoolExecutor(len(SLOT_T))
cv2.setNumThreads(1)                            # the slot warps are threaded here


def rot(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def ftheta(p, native):
    """An f-theta camera's parameters and native size -> rays (..., 3) in the camera frame -> pixels (..., 2) on an image of size wh."""
    poly, (c, d, e) = list(p.angle_to_pixeldist_poly), (p.linear_cde.linear_c or 1.0, p.linear_cde.linear_d, p.linear_cde.linear_e)

    def project(rays, wh):
        x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
        rho = np.hypot(x, y)
        th = np.arctan2(rho, z)
        r = sum(float(a) * th ** i for i, a in enumerate(poly))
        px, py = r * x / np.maximum(rho, 1e-12), r * y / np.maximum(rho, 1e-12)
        sx, sy = wh[0] / native[0], wh[1] / native[1]
        return np.stack([(c * px + d * py + p.principal_point_x) * sx, (e * px + py + p.principal_point_y) * sy], -1)
    return project


def pinhole(p):
    """A pinhole camera's parameters (Brown-Conrady distortion) -> rays -> pixels."""
    k1, k2, k3 = (list(p.radial_coeffs) + [0.0] * 3)[:3]
    p1, p2 = (list(p.tangential_coeffs) + [0.0] * 2)[:2]

    def project(rays, wh):
        z = rays[..., 2]
        zs = np.where(z > 1e-6, z, 1.0)
        x, y = rays[..., 0] / zs, rays[..., 1] / zs
        r2 = x * x + y * y
        rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
        u = p.focal_length_x * (x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x)) + p.principal_point_x
        v = p.focal_length_y * (y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y) + p.principal_point_y
        return np.stack([u, v], -1).astype(np.float32)
    return project


class ModelFrames:
    """One camera (project, R camera -> rig) and one delivered image size -> JPEG bytes -> (2, 6, 128, 256) uint8 model frames."""

    def __init__(self, project, R, wh):
        uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
        idx = []
        for K in (ROAD_K, WIDE_K):
            ray = np.stack([uu, vv, np.ones_like(uu)], -1) @ np.linalg.inv(K @ VIEW_FROM_DEVICE).T * np.array([1.0, -1.0, -1.0])
            uv = project(ray @ np.asarray(R, np.float64), wh)      # rig axes (x forward, y left, z up) -> camera frame
            idx.append(np.clip(np.rint(uv[..., 1]), 0, wh[1] - 1).astype(np.int64) * wh[0] + np.clip(np.rint(uv[..., 0]), 0, wh[0] - 1).astype(np.int64))
        self.idx = [3 * np.stack(idx) + c for c in range(3)]       # flat byte offsets of Y, Cb, Cr

    def __call__(self, ycc: np.ndarray) -> np.ndarray:
        Y, U, V = (ycc.reshape(-1).take(i) for i in self.idx)

        def half(c):                                               # 2 x 2 mean rounded half to even, in integers
            c = c.astype(np.uint16)
            s = c[:, 0::2, 0::2] + c[:, 1::2, 0::2] + c[:, 0::2, 1::2] + c[:, 1::2, 1::2]
            return ((s + 1 + ((s >> 2) & 1)) >> 2).astype(np.uint8)
        return np.stack([Y[:, 0::2, 0::2], Y[:, 1::2, 0::2], Y[:, 0::2, 1::2], Y[:, 1::2, 1::2], half(U), half(V)], 1)


def decode(jpeg: bytes) -> np.ndarray:
    """JPEG bytes -> libjpeg's own YCbCr (h, w, 3) uint8."""
    im = Image.open(io.BytesIO(jpeg))
    im.draft("YCbCr", im.size)
    return np.asarray(im.convert("YCbCr"))


# ---------------------------------------------------------------- ego track and history
class EgoTrack:
    """Ego pose (x, y, yaw) in the t0 frame at any t from the 4 history keys: cubic Hermite in x, y, cubic spline in yaw; before the first key constant
    velocity and yaw rate."""

    def __init__(self, P, V):
        vw = np.stack([rot(P[k, 2]) @ V[k] for k in range(4)])
        self.xy0, self.v0, self.yaw = P[0, :2], vw[0], np.unwrap(P[:, 2])
        self._xy, self._yaw = CubicHermiteSpline(T_KEY, P[:, :2], vw, axis=0), CubicSpline(T_KEY, self.yaw)
        self.w0 = (self.yaw[1] - self.yaw[0]) / (T_KEY[1] - T_KEY[0])

    def __call__(self, t: float) -> np.ndarray:
        if t < T_KEY[0]:
            dt = t - T_KEY[0]
            return np.r_[self.xy0 + self.v0 * dt, self.yaw[0] + self.w0 * dt]
        return np.r_[self._xy(t), self._yaw(t)]


def fill_history(pose, vel, yaw_rate: float):
    """pose (m, 3) x, y, yaw in the t0 frame and body velocities (m, 2) of the m <= 4 newest history keys -> (4, 3), (4, 2): the missing older keys are the
    oldest known state run backwards at constant body velocity and yaw rate."""
    pose, vel = np.asarray(pose, np.float64).reshape(-1, 3), np.asarray(vel, np.float64).reshape(-1, 2)
    e = 4 - len(pose)
    P, V = np.zeros((4, 3)), np.zeros((4, 2))
    P[e:], V[e:] = pose, vel
    w, (x0, y0, a0), v = float(yaw_rate), pose[0], vel[0]
    for j in range(e):
        dt = T_KEY[j] - T_KEY[e]
        s, c = (np.sin(w * dt) / w, (1 - np.cos(w * dt)) / w) if abs(w) > 1e-6 else (dt, 0.0)
        P[j] = np.r_[np.array([x0, y0]) + rot(a0) @ np.array([s * v[0] - c * v[1], c * v[0] + s * v[1]]), a0 + w * dt]
        V[j] = v
    return P, V


def ego_row(P, V, acc, cmd) -> np.ndarray:
    """-> (20,) float32 [present, command L / S / R, vx / 10, vy / 10, ax / 3, ay / 3, 4 poses x / 10, y / 10, yaw], oldest pose first."""
    P, V, acc, cmd = (np.asarray(x, np.float32) for x in (P, V, acc, cmd))
    p = np.concatenate([P[:, :2] / 10.0, P[:, 2:3]], -1).reshape(12)
    return np.concatenate([[1.0], cmd[:3], V[-1] / 10.0, acc / 3.0, p]).astype(np.float32)


def to_rear(mu: np.ndarray, cam_xy) -> np.ndarray:
    """Plan (33, 15) in the camera frame (x forward, y right, yaw clockwise) -> rear-axle x, y (left), yaw at T_OUT (8, 3) float32, through the camera's lever arm."""
    p = np.stack([mu[:, 0], -mu[:, 1]], -1).astype(np.float64)
    psi, d = -np.asarray(mu[:, 11], np.float64), np.asarray(cam_xy, np.float64)
    xy = d + p - np.stack([np.cos(psi) * d[0] - np.sin(psi) * d[1], np.sin(psi) * d[0] + np.cos(psi) * d[1]], -1)
    rear = np.concatenate([xy, psi[:, None]], 1)
    return np.stack([np.interp(T_OUT, T_IDXS, rear[:, k]) for k in range(3)], -1).astype(np.float32)


# ---------------------------------------------------------------- slots
def warp_map(K, rays, cam, dst, src):
    """Source pixel coordinates for every destination pixel: the destination ray hits the road plane (or the far sphere), moves with the ego from dst to src."""
    down = -rays[..., 2]
    lam = np.where(down > 1e-6, cam[2] / np.maximum(down, 1e-6), np.inf)
    lam = np.minimum(lam, D_FAR / np.linalg.norm(rays, axis=-1))
    P = cam + lam[..., None] * rays
    Pw = P[..., :2] @ rot(dst[2]).T + dst[:2]
    Ps = (Pw - src[:2]) @ rot(src[2])
    cv = (np.concatenate([Ps, P[..., 2:]], -1) - cam) @ OPENCV_TO_VEHICLE
    z = np.where(cv[..., 2] > 0.1, cv[..., 2], np.nan)
    mx, my = K[0, 0] * cv[..., 0] / z + K[0, 2], K[1, 1] * cv[..., 1] / z + K[1, 2]
    return np.nan_to_num(mx, nan=-1e4).astype(np.float32), np.nan_to_num(my, nan=-1e4).astype(np.float32)


def model_rays(K):
    u, v = np.meshgrid(np.arange(W, dtype=float), np.arange(H, dtype=float))
    return np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ OPENCV_TO_VEHICLE.T


RAYS = model_rays(ROAD_K), model_rays(WIDE_K)


def warp_view(f, K, rays, cam, dst, src):
    """One packed view (6, 128, 256) re-projected from pose src to pose dst, bilinear, border replicate."""
    Y = np.empty((H, W), f.dtype)
    Y[0::2, 0::2], Y[1::2, 0::2], Y[0::2, 1::2], Y[1::2, 1::2] = f[0], f[1], f[2], f[3]
    mx, my = warp_map(K, rays, cam, dst, src)
    Yw = cv2.remap(Y, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    hx, hy = (mx[0::2, 0::2] + mx[1::2, 1::2]) / 4 - 0.25, (my[0::2, 0::2] + my[1::2, 1::2]) / 4 - 0.25   # chroma sites: centres of their 2 x 2 luma blocks
    Uw, Vw = (cv2.remap(np.ascontiguousarray(c), hx, hy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for c in (f[4], f[5]))
    return np.stack([Yw[0::2, 0::2], Yw[1::2, 0::2], Yw[0::2, 1::2], Yw[1::2, 1::2], Uw, Vw], 0)


def warp_frame(f, cam, dst, src):
    return np.stack([warp_view(f[k], K, RAYS[k], cam, dst, src) for k, K in enumerate((ROAD_K, WIDE_K))])


def slots_rendered(frames: dict, t0: int, P, V, cam) -> np.ndarray:
    """frames {time us: model frame} at 10 Hz -> (8, 2, 6, 128, 256). A slot without a frame within SLOT_TOL_US is the nearest real slot warped along the ego track."""
    ts = np.array(sorted(frames), np.int64)
    near = [ts[np.abs(ts - (t0 + d)).argmin()] for d in SLOT_US]
    real = np.array([abs(int(n) - (t0 + int(d))) <= SLOT_TOL_US for n, d in zip(near, SLOT_US)])
    cur = np.zeros((len(SLOT_T),) + FRAME, np.uint8)
    for j in np.flatnonzero(real):
        cur[j] = frames[int(near[j])]
    if not real.all():
        track, ri = EgoTrack(P, V), np.flatnonzero(real)
        for j in np.flatnonzero(~real):
            s = ri[np.abs(ri - j).argmin()]
            cur[j] = warp_frame(cur[s], cam, track(SLOT_T[j]), track(SLOT_T[s]))
    return cur


def slots_warped(keys: list, P, V, cam) -> np.ndarray:
    """keys: the m <= 4 newest keyframes at 2 Hz, the last at t0 -> (8, 2, 6, 128, 256): a keyframe where the slot is one, else the nearest keyframe warped."""
    e, track = 4 - len(keys), EgoTrack(P, V)
    K = [None] * e + list(keys)

    def one(t):
        if t < T_KEY[e] - 1e-9:
            src = e
        else:
            i1 = int(np.searchsorted(T_KEY, t - 1e-9))
            on_key = np.flatnonzero(np.isclose(T_KEY, t))
            if len(on_key):
                return K[on_key[0]]
            src = i1 - 1 if (t - T_KEY[i1 - 1]) / (T_KEY[i1] - T_KEY[i1 - 1]) <= 0.5 else i1
        return warp_frame(K[src], cam, track(t), track(T_KEY[src]))
    return np.stack(list(POOL.map(one, SLOT_T)))
