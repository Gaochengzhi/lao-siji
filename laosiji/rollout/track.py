"""The logged ego path: a timed pose track as a path, and what the labels read from it. Poses are (x, y, yaw); "local" is the rollout's local frame,
"row frame" is x forward, y left at a decision's rear-axle anchor."""
from __future__ import annotations

import numpy as np

T_LABEL_US = (np.arange(1, 9) * 500_000).astype(np.int64)    # label times after t0
PATH_ARCS = np.arange(-20.0, 101.0)                          # arcs of a row's path samples relative to the ego's station
V_STOPPED, V_DEPART, V_CREEP, V_CREEP_EGO = 0.5, 1.0, 2.0, 3.0


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def to_row_frame(poses, anchor):
    """Local poses (N, m, 3) -> the row frames at anchor (N, 3); the yaw is not wrapped."""
    c, s = np.cos(anchor[:, 2])[:, None], np.sin(anchor[:, 2])[:, None]
    dx, dy = poses[..., 0] - anchor[:, None, 0], poses[..., 1] - anchor[:, None, 1]
    return np.stack([c * dx + s * dy, -s * dx + c * dy, poses[..., 2] - anchor[:, None, 2]], -1)


class Track:
    """t_us (L,), xyyaw (L, 3). Vertices are the samples that advance more than MIN_STEP from the previous vertex, so a parked log's position noise is
    not path: sv arc, pv position, hv heading, vv the minimum speed of the samples a vertex stands for. Per sample: s = arc of its vertex, v = speed."""
    MIN_STEP = 0.05

    def __init__(self, t_us, xyyaw):
        self.t, self.xy, self.yaw = np.asarray(t_us, np.int64), np.asarray(xyyaw, np.float64)[:, :2], np.unwrap(np.asarray(xyyaw, np.float64)[:, 2])
        keep = [0]
        for i in range(1, len(self.xy)):
            if np.hypot(*(self.xy[i] - self.xy[keep[-1]])) > self.MIN_STEP:
                keep.append(i)
        keep = np.array(keep)
        self.pv, self.hv = self.xy[keep], self.yaw[keep]
        self.sv = np.r_[0.0, np.cumsum(np.hypot(*np.diff(self.pv, axis=0).T))]
        self.len = float(self.sv[-1])
        self.s = self.sv[np.searchsorted(keep, np.arange(len(self.xy)), "right") - 1]
        ts = self.t * 1e-6
        self.v = np.hypot(np.gradient(self.xy[:, 0], ts), np.gradient(self.xy[:, 1], ts)) if len(ts) > 1 else np.zeros(len(ts))
        self.vv = np.minimum.reduceat(self.v, keep)
        self.stops = self._stops()

    def _stops(self):
        """(k, 3) station, start time, departure time of every logged stop."""
        out, i, slow = [], 0, self.v < V_STOPPED
        while i < len(slow):
            if slow[i]:
                j = i
                while j + 1 < len(slow) and slow[j + 1]:
                    j += 1
                dep = np.flatnonzero((self.t > self.t[j]) & (self.v > V_DEPART))
                out.append((float(self.s[i]), int(self.t[i]), int(self.t[dep[0]]) if len(dep) else np.iinfo(np.int64).max))
                i = j + 1
            else:
                i += 1
        return np.array(out, np.float64).reshape(-1, 3)

    def at(self, arc):
        """Arc(s) -> pose(s) (..., 3); straight along the end headings beyond either end."""
        a = np.asarray(arc, np.float64)
        c = np.clip(a, 0.0, self.len)
        h = np.interp(c, self.sv, self.hv)
        d = a - c
        return np.stack([np.interp(c, self.sv, self.pv[:, 0]) + d * np.cos(h), np.interp(c, self.sv, self.pv[:, 1]) + d * np.sin(h), h], -1)

    def speed(self, arc):
        return np.interp(np.clip(arc, 0.0, self.len), self.sv, self.vv)

    def at_time(self, t_us):
        """Time(s) -> (pose(s), arc(s), inside the track's span)."""
        t = np.asarray(t_us, np.int64)
        f = lambda y: np.interp(t, self.t, y)  # noqa: E731
        return np.stack([f(self.xy[:, 0]), f(self.xy[:, 1]), f(self.yaw)], -1), f(self.s), (t >= self.t[0]) & (t <= self.t[-1])

    def project(self, p, lo=-np.inf, hi=np.inf):
        """Point (2,) -> (arc, signed lateral offset, left +) of its nearest point among arcs [lo, hi]; past an end the path continues straight."""
        p, sv, pv = np.asarray(p, np.float64), self.sv, self.pv
        if len(sv) < 2:
            u = np.array([np.cos(self.hv[0]), np.sin(self.hv[0])])
            d = p - pv[0]
            return float(d @ u), float(u[0] * d[1] - u[1] * d[0])
        A, u = pv[:-1], np.diff(pv, axis=0)
        L = np.hypot(u[:, 0], u[:, 1])
        t = np.clip(((p - A) * u).sum(1) / L ** 2, 0.0, 1.0)
        d2 = ((p - A - t[:, None] * u) ** 2).sum(1)
        m = (sv[1:] >= lo) & (sv[:-1] <= hi)
        if not m.any():
            m[len(m) - 1 if lo > sv[-1] else 0] = True
        i = int(np.where(m, d2, np.inf).argmin())
        for end, j, sg in ((i == len(L) - 1 and t[i] == 1.0, -1, 1.0), (i == 0 and t[i] == 0.0, 0, -1.0)):
            if end:
                e = np.array([np.cos(self.hv[j]), np.sin(self.hv[j])])
                d = p - pv[j]
                al = float(d @ e)
                if sg * al > 0:
                    return (self.len if j else 0.0) + al, float(e[0] * d[1] - e[1] * d[0])
        return float(sv[i] + t[i] * L[i]), float((u[i, 0] * (p[1] - A[i, 1]) - u[i, 1] * (p[0] - A[i, 0])) / L[i])

    def follow(self, P, back=5.0, fwd=40.0):
        """Points (N, 2) visited in time order -> (arc (N,), offset (N,)); each projection searches near the previous one, so a path that comes back
        near itself is not jumped across."""
        out, s = np.zeros((len(P), 2)), 0.0
        for i, p in enumerate(P):
            out[i] = self.project(p, s - back, s + fwd)
            s = out[i, 0]
        return out[:, 0], out[:, 1]

    def cue(self, s_ego, t0, v0, lead_gap):
        """"stop" / "creep" / "" for an ego at station s_ego: the log stops ahead, or crawls ahead, for a reason no in-path lead explains."""
        r = max(15.0, v0 ** 2 / 4.0 + 10.0)
        if len(self.stops):
            ds = self.stops[:, 0] - s_ego
            if ((ds >= -2.0) & (ds <= r) & (t0 < self.stops[:, 2]) & (lead_gap > ds + 3.0)).any():
                return "stop"
        if v0 >= V_CREEP_EGO:
            ds = self.s - s_ego
            if ((ds >= 0) & (ds <= r) & (self.t >= t0 - 500_000) & (self.v < V_CREEP) & (lead_gap > ds + 3.0)).any():
                return "creep"
        return ""


def along_track(track: Track, t0, anchor):
    """Each row against the logged path: station, offset, the path at PATH_ARCS in the row frame, the log's own poses over the label times."""
    s_ego, e0 = track.follow(anchor[:, :2])
    turns = 2 * np.pi * np.round((track.at(s_ego)[:, 2] - anchor[:, 2]) / (2 * np.pi))   # branch of the path's unwrapped yaw against the ego's
    arcs = s_ego[:, None] + PATH_ARCS
    path = to_row_frame(track.at(arcs), anchor)
    path[..., 2] -= turns[:, None]
    t = np.c_[t0, t0[:, None] + T_LABEL_US]
    log, _, log_ok = track.at_time(t)
    log = to_row_frame(log, anchor)
    log[..., 2] -= turns[:, None]
    return dict(s_ego=s_ego, e0=e0, path=path[..., :2], path_h=path[..., 2], path_ok=(arcs >= 0) & (arcs <= track.len), path_v=track.speed(arcs), log=log, log_ok=log_ok)
