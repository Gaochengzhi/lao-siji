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
