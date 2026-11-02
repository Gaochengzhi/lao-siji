"""Planar points and polylines as the serving layer holds them, (n, 2) arrays: frames of a pose (x, y, yaw), finite points, repeated points,
a chord's excursion. The transforms are common.from_frame and common.to_frame on point arrays."""
from __future__ import annotations

import numpy as np

from ..common import arc_length as arcs, from_frame, to_frame  # noqa: F401  arcs is re-exported


def to_local(a, X):
    """Rig-frame points X (n, 2) of pose a = (x, y, yaw) -> local frame."""
    X = np.asarray(X, np.float64).reshape(-1, 2)
    return np.c_[from_frame(a, X[:, 0], X[:, 1])]


def in_rig(a, X):
    """Local-frame points X (n, 2) -> rig frame of pose a = (x, y, yaw)."""
    X = np.asarray(X, np.float64).reshape(-1, 2)
    return np.c_[to_frame(a, X[:, 0], X[:, 1])]


def finite(wp):
    """Points (n, 2) without the rows that hold a NaN or an infinity."""
    wp = np.asarray(wp, np.float64).reshape(-1, 2)
    return wp[np.isfinite(wp).all(1)]


def distinct(P, eps: float):
    """Polyline without the points that lie within eps of the one before."""
    return P[np.r_[True, np.hypot(*np.diff(P, axis=0).T) > eps]] if len(P) > 1 else P


def excursion(a, b, Q):
    """Chords a -> b (n, 2) and points Q (n, m, 2) -> the largest distance of each chord's points from its line (n,)."""
    u = (b - a) / np.maximum(np.hypot(*(b - a).T), 1e-9)[:, None]
    Q = Q - a[:, None]
    return np.abs(Q[..., 0] * u[:, None, 1] - Q[..., 1] * u[:, None, 0]).max(1)
