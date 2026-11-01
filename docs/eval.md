# Exam read and score

The exam is 433 scenes in 15 fixed chunk lists, `manifests/scenes/exam/`. The simulator repeats a scene only within an identical list, so the lists stay as they are.

## Read

`scripts/eval/read.py` prints the jobs: one `python -m laosiji.serve.sim` per chunk, each writing `reads/<name>/<chunk>/`, then one CPU scoring job.

```
python scripts/eval/read.py --ckpt /path/to/ckpt-final.pt --name demo > read.json
python -m laosiji.cluster run read.json --log-dir logs/read
```

Run the first line with the Python that runs the simulation: its path goes into the jobs. `--after NAME ...` makes every chunk wait for other jobs of the same list. A chunk books 22 GB of card, 6 cores and 48 GB of RAM.

## Score

`scripts/eval/score.py` takes simulation run dirs and needs the pinned scorer at `$LAOSIJI_DATA/third_party/scorer`. Run it with the AlpaSim venv:

```
$LAOSIJI_DATA/third_party/alpasim/.venv/bin/python scripts/eval/score.py --out reads/demo/score --workers 14 reads/demo/c000 reads/demo/c001
```

The pinned scorer changes only the ground-truth corridor: past the end of the log it measures the ego against the forward ray from the end. Only zero-score rollouts keep their `rollout.asl`, so those are evaluated again with AlpaSim's own code and every run is aggregated again in a scratch mirror; stored runs are not written. Scenes ended by a driver RPC error are dropped, so "scenes scored" can be under 433. One read takes about 2 minutes on 14 workers.

Output in `--out`:

- `scenes.csv`: `scene, score, zero, at_fault, failure`.
- `table.md`: scenes scored, flat mean, zeros, at-fault zeros.

`failure` of a scene:

| value | meaning |
|:--|:--|
| `ok` | score >= 0.98 |
| `rear-hit`, `hit`, `slow` | partial score: rear contact, other contact, no contact |
| `overshoot` | zero; left the corridor first, within 2 m of the end of the log or past it |
| `route-turn` | zero; left the corridor first, at a heading change of 30 deg or more of the log or the ego |
| `AF-front`, `side` | zero; at-fault collision, front or otherwise |
| `offroad` | zero; offroad |
| `zero-other` | any other zero |

Zeros are classed from the flags of the stored rollout; the heading change is taken from 3 s before the event to 15 m past it. At fault means `offroad`, `AF-front` or `side` with score 0.

Three seeds of the final recipe on the exam, for reference. `failure` and scores agree scene by scene with the tables of the driver submission work, except for labels of scenes the corridor fix lifted to full score, which are `ok` here.

| seed | scenes scored | flat mean | zeros | at-fault zeros |
|--:|--:|--:|--:|--:|
| 0 | 432 | 0.9180 | 30 | 24 |
| 1 | 432 | 0.9293 | 27 | 22 |
| 2 | 433 | 0.9081 | 34 | 29 |

## Compare

```
python scripts/eval/compare.py a.csv b.csv
```

prints, over the scenes both reads scored, the two means, the mean of a - b with a bootstrap 95 % CI over scenes (10 000 draws, fixed seed), zeros of each and zeros of one read only, and at-fault zeros:

```
424 common scenes (427 in a, 430 in b)
mean a 0.9108, b 0.9127, a - b -0.0020 [-0.0186, +0.0139]
zeros a 31, b 31; a only 6, b only 6
at-fault zeros a 25, b 24
```
