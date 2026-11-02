# From rollouts to training rows

A sweep rolls one policy through a scene list with the driver dump on. `laosiji/rollout/` turns the dumps, the simulator logs and the scene maps into one row store per sweep. The store layout is in [layout.md](layout.md).

| part | rollouts | kind | rows | rasters | draw weight |
|:--|:--|:--|:--|:--|:--|
| `nuplan` | nuPlan scenes, 2 Hz | `hinge` | decisions that do not overlap an object at t0, within 4 m of the logged path, with 4 s of log left | road, oncoming, soft | uniform |
| `sweep1`, `sweep2`, `sweep4` | PAI scenes, 10 Hz | `relabeled` | decisions before the scorer's first event, fed speed >= 2 m/s, with a label that passes the filters | road | uniform |
| `sweep3` | PAI scenes, 10 Hz | `hinge` | the same states at 2 Hz (`k % 5 == crc32(scene) % 5`), before the first event | road | by road class, standing rows capped |

## Labels of the relabeled rows

A row's target answers one question: from where the policy actually was, where should it go over the next 4 s?

**Path.** The teacher starts from the route the driver received, on the lanes the human took. It shifts that line by the human's own lateral offset from it (smoothed over 10 m, at most 0.5 m), so the label keeps the human's place in the lane. From the policy's state a Frenet quintic closes offset and heading over `clip(horizon x speed, 6, 80)` m. There is no label beyond 5 m of offset or 60 deg of heading.

**Horizon.** The merge horizon is the shortest of 2.0, 2.5 and 3.0 s whose lateral acceleration, read from the 8 label points, stays at or under 4 m/s^2. A row whose 3.0 s label breaks that line is dropped.

**Pace.** The label starts at the policy's own served arc lengths, so at first only the shape changes. Two situations change the rule, first match:

- yield: a pedestrian or rider near the corridor ahead, a moving vehicle crossing or oncoming into it, or the log stops or crawls ahead for a reason no lead explains. The pace stays as served.
- launch: under 3 m/s with no lead within 20 m, or the lead moving.

Off yield, a 0.1 s IDM+ rollout toward a target speed gives a profile. The target is the human's speed ahead, the fastest visible same-direction vehicle, and the curvature limit. The label takes the profile only where it runs ahead of the served plan, so it is never slower than served. It stays under the curvature cap, under the safe gap to in-path leads and, except on launch, under the human's position on the same clock + 8 m. Past the log's end that clock runs on at the human's last speed. A change is reverted where it would break the lateral line, overlap an object the unchanged label does not, or close below the hard gap (1 m + 0.84 s x speed).

**Filters.** The composed label drops the row when it overlaps an object the human line at the same stations clears, when it passes an object outside the human's corridor closer than min(the human's clearance, 0.5 m), or when it closes below the hard gap where the served plan does not.

The human parameters in `pace.FOLLOW` are fixed numbers, fitted once on logged human driving in the PAI training scenes (headways, standstill gap, accelerations, turn lateral acceleration).

## Rasters and hinge rows

**Road.** On PAI scenes the surface is the evaluator's: the ego's component among the cells no same-level road edge crosses, plus lanes and road areas, on the canvas x -8 .. 152 m. A relabeled row gets a raster when its box is on the surface at t0 and its own label stays on it, so a label that leaves the road is never pushed against. A PAI hinge row gets one when the box is on the surface at t0 and at least 1 s of the human's own path keeps 0.3 m from the edge. On nuPlan scenes the surface is lanes and road areas from the same scene loader, on x -8 .. 56 m, for rows on it at t0.

Both tracks read their map through AlpaSim's scene loader, so no nuPlan devkit environment is needed.

**Oncoming and soft.** Per row and per heading bin, the cells whose containing lane runs against that heading, and the same-direction cells outside the ego's own lane chain. Junctions, cells where two containing lanes disagree by more than 30 deg grown by 6 m, are left out.

**Agents.** The 32 actors nearest the rear axle over the 9 box times, from the simulator's actors. On nuPlan scenes actors that outlast the rollout continue on the scene's logged trajectories. A nuPlan row needs 4 s of log after its decision, so a scene set that ends soon after the rollout loses its late decisions.

**Draw weights of `sweep3`.** A road class comes from the human's speed there (median over 51 m): 1.42 at 22 m/s and above, 1.13 at 14 m/s and above, 0.80 below. Rows under 0.5 m/s are held to 5 % of the part's weight.

## Commands

Run from the repository root with `LAOSIJI_DATA` set. The first three take the AlpaSim environment, the last the training environment.

```
$LAOSIJI_DATA/third_party/alpasim/.venv/bin/python -m laosiji.rollout.rows sweep1 --keep-parts
$LAOSIJI_DATA/third_party/alpasim/.venv/bin/python -m laosiji.rollout.rows nuplan --keep-parts
$LAOSIJI_DATA/third_party/alpasim/.venv/bin/python -m laosiji.rollout.rows sweep3
$LAOSIJI_DATA/envs/train/bin/python -m laosiji.rollout.shipped sweep1
```

`--workers` defaults to every core the job may use (its CPU affinity); the chain passes the 32 cores it books, which are the cores the job runner pins it to. `--keep-parts` keeps the per-scene files under `sweeps/<sweep>/parts/`. Without it they are removed after the merge. The job fails when more than 1 % of the scenes fail; the rest of the failures are printed and left out.
