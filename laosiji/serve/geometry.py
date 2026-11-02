"""Planar points and polylines as the serving layer uses them: frames of a pose (x, y, yaw), arc lengths, repeated points, a chord's excursion."""
from __future__ import annotations

import numpy as np


def to_local(a, X):
    """Rig-frame points X (n, 2) of pose a = (x, y, yaw) -> local frame."""
    c, s = np.cos(a[2]), np.sin(a[2])
    X = np.asarray(X, np.float64).reshape(-1, 2)
    return np.c_[a[0] + c * X[:, 0] - s * X[:, 1], a[1] + s * X[:, 0] + c * X[:, 1]]


def in_rig(a, X):
    """Local-frame points X (n, 2) -> rig frame of pose a = (x, y, yaw)."""
    c, s = np.cos(a[2]), np.sin(a[2])
    d = np.asarray(X, np.float64).reshape(-1, 2) - np.asarray(a[:2], np.float64)
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]]


def finite(wp):
    """Points (n, 2) without the rows that hold a NaN or an infinity."""
    wp = np.asarray(wp, np.float64).reshape(-1, 2)
    return wp[np.isfinite(wp).all(1)]


def arcs(P):
    """Polyline (n, 2) -> arc length at each point (n,)."""
    return np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]


def distinct(P, eps: float):
    """Polyline without the points that lie within eps of the one before."""
    return P[np.r_[True, np.hypot(*np.diff(P, axis=0).T) > eps]] if len(P) > 1 else P


def excursion(a, b, Q):
    """Chords a -> b (n, 2) and points Q (n, m, 2) -> the largest distance of each chord's points from its line (n,)."""
    u = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
    Q = Q - a[:, None]
    return np.abs(Q[..., 0] * u[:, None, 1] - Q[..., 1] * u[:, None, 0]).max(1)
