"""What the packages share: the ego box, the plan's time grid, the angle wrap."""
import numpy as np

FRONT, REAR, HALF_W, MID = 4.049, -1.127, 1.1485, 1.461      # nuPlan Pacifica about the rear axle: front, rear, half width, box centre
T_IDXS = np.array([10.0 * (i / 32) ** 2 for i in range(33)])  # the plan's time grid (s)


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
