"""What every package shares: the ego box, the time grids of the model's inputs and plan, and planar angles and rotations.

numpy only: this module loads in the training, the simulator and the driver image environments.
"""
import numpy as np

FRONT, REAR, HALF_W, MID = 4.049, -1.127, 1.1485, 1.461      # nuPlan Pacifica about the rear axle: front, rear, half width, box centre
CORNERS = ((FRONT, HALF_W), (FRONT, -HALF_W), (REAR, HALF_W), (REAR, -HALF_W))
SIDE_MIDPOINTS = ((FRONT, 0.0), (REAR, 0.0), (MID, HALF_W), (MID, -HALF_W))   # a box side over a convex road corner reads negative too

T_IDXS = np.array([10.0 * (i / 32) ** 2 for i in range(33)])  # the plan's time grid (s)
T_POSES = 0.5 * np.arange(1, 9)                               # the 8 poses a plan is served and scored on (s)
SLOT_T = np.round(np.arange(-7, 1) * 0.2, 3)                  # the 8 policy slots, oldest first (s)
T_KEY = np.array([-1.5, -1.0, -0.5, 0.0])                     # the 4 ego history times (s)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def rot(a: float) -> np.ndarray:
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


# Plan geometry shared by the numpy rasters of the rollouts and the torch loss: a plan with its start is read at
# T_PLAN and interpolated linearly onto T_DENSE.
T_PLAN = np.r_[0.0, T_POSES]                                  # the start and the 8 poses (s)
T_DENSE = 0.1 * np.arange(41)                                 # the 0.1 s grid over 4 s


def to_frame(pose, x, y):
    """World points x, y -> the frame of pose = (x0, y0, yaw): x forward, y left. The pose's components broadcast against x and y."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    dx, dy = x - pose[0], y - pose[1]
    return c * dx + s * dy, -s * dx + c * dy


def from_frame(pose, u, v):
    """Points u, v in the frame of pose = (x0, y0, yaw) -> the world; the inverse of to_frame."""
    c, s = np.cos(pose[2]), np.sin(pose[2])
    return pose[0] + c * u - s * v, pose[1] + s * u + c * v


def shift_left(x, y, heading, d):
    """Points x, y moved by d to the left of their heading."""
    return x - d * np.sin(heading), y + d * np.cos(heading)


def arc_length(xy):
    """Polyline (m, 2) -> arc length at each vertex (m,), 0 at the first."""
    return np.r_[0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
