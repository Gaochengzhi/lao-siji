# Data

Stages 1 and 2 of the chain: fetch every source from its owner, then process navtrain into training samples. No data ships with this repository. Everything lands under `$LAOSIJI_DATA` (`docs/layout.md`).

The endpoint is the Hub's own `HF_ENDPOINT`, default `https://huggingface.co`. A token comes from `HF_TOKEN` or the file `huggingface-cli login` writes. A proxy is your own `http_proxy` / `https_proxy`. Nothing else in these scripts depends on where they run.

Environments: `$A` is the AlpaSim checkout's Python (`third_party/alpasim/.venv/bin/python`), `$T` is `envs/train/bin/python`. Run from the repository root.

## Sources

| source | where | gate | size | used for |
|:--|:--|:--|--:|:--|
| shipped model | HF `commaai/openpilot_driving_models`, one file, pinned by sha256 | none | 766 MB | encoder, policy start |
| nuPlan maps | public nuPlan archive (S3), `nuplan-maps-v1.1.zip` | none to fetch | 1 GB, 1.4 GB on disk | drivable rasters |
| NAVSIM scene filter | GitHub `autonomousvision/navsim`, pinned commit, `navtrain.yaml` | none | 2 MB | the token list |
| OpenScene logs | HF `OpenDriveLab/OpenScene`, `openscene_metadata_trainval.tgz` | none on the page | 7 GB, 14 GB on disk | poses, velocities, commands, camera calibration |
| navtrain blobs | same repo, 32 `navtrain_current_*` + 32 `navtrain_history_*` | none on the page | 449 GB download | front camera images |
| nuPlan AlpaSim scenes | HF `OpenDriveLab/AlpasimChallenge2026_nuplan_track` | none on the page | 2.2 GB map cache, 15 asset shards of 28 to 35 GB, 559 GB on disk | nuPlan rollouts, route features |
| nuPlan logs | public nuPlan archive, range reads of `nuplan-v1.1_test.zip` | none to fetch | 136 sqlite files, 13 GB | the 16 s scene cache |
| NuRec scenes | HF `nvidia/PhysicalAI-Autonomous-Vehicles-NuRec`, branches `26.01` and `26.04` | **gated** | 1152 files, about 2.0 TB | PAI rollouts and exam |

The PAI-AV label dataset is not fetched: no step of the chain reads it.

NuRec: `main` has moved past these scenes, so the script reads the two release branches only. 61 of the 1152 listed scenes are on both branches with different files; the 26.01 file is the one the recipe used. Only the scenes in `manifests/scenes/train` (719) and `manifests/scenes/exam` (433) are fetched.

## Terms

What each source states. This is a reading of the source pages, not legal advice. Read them yourself before downloading.

| source | terms as stated |
|:--|:--|
| shipped model | MIT, on the Hugging Face page |
| OpenScene, navtrain | CC BY-NC-SA 4.0 on the page; the nuPlan terms apply to the underlying data, and nuPlan's own documentation asks for an account |
| nuPlan AlpaSim scenes | CC BY-NC-SA 4.0 on the page. The challenge rules forbid packing scenes into a driver image |
| nuPlan maps, nuPlan logs | the nuScenes, nuPlan, nuImages and nuReality Terms of Use, shipped as `LICENSE` in the maps archive: non-commercial use, data under CC BY-NC-SA 4.0 |
| NuRec | `nvidia-av-dataset` licence, accepted on the page: internal development only, no derivatives or redistribution (section 4.6), benchmark results treated as confidential (section 3), access ends 12 months after download (section 8). It does not say how models trained on the scenes may be used |

Rows, tokens and rasters derived from these sources stay on your machine: the release distributes none of them.

## Fetch

```
$T scripts/data/fetch_model.py
$A scripts/data/fetch_navtrain.py maps filter logs navtrain
$A scripts/data/fetch_scenes.py nuplan
$A scripts/data/fetch_nuplan_logs.py
$A scripts/data/build_after160.py
$A scripts/data/fetch_scenes.py nurec
```

`fetch_model.py` fetches the default base; `fetch_model.py fairytale` the second pinned base into `models/fairytale/` (layout.md, Another base
model). Every script resumes: a rerun skips finished files and continues partial ones. Each Hub file is checked against the Hub's size and sha256. `fetch_navtrain.py` keeps only `CAM_F0` of each archive and deletes the archive after extraction, so 449 GB pass through and about an eighth stays. `build_after160.py` needs no nuPlan devkit: it hands trajdata the log list itself and links the shipped city maps.

A refused NuRec request stops with a message: accept the terms on the dataset page and log in first. Some networks cap one connection hard, and many parallel streams through one proxy can starve each other: `--jobs` sets the parallel files.

## Process

```
$T -m laosiji.chain --offline > stage2.json                 # the jobs below as one list
$T -m laosiji.cluster run stage2.json --log-dir stage2-logs
$T scripts/data/check_stores.py                             # rows, tokens and shipped outputs line up, row counts

# what the list runs:
PYTHONHASHSEED=0 $A scripts/data/rows.py --workers 48       # one CPU job, about 2 minutes
$T scripts/data/tokens.py navtrain.00 --workers 8           # one GPU job per part: navtrain.00 .. 11, yawrate.00 .. 11
$T -m laosiji.rollout.shipped navtrain.00                   # shipped.npz, every part
```

`rows.py` writes `rows.npz`, `road.npz` and `render.npz` (what `tokens.py` reads: image paths, calibration, poses, the perturbation) for all parts. `tokens.py` writes `tokens.npy`. The formats are in `docs/layout.md`.

What a row means, in short:

- **navtrain row**: a token of the NAVSIM filter with 3 history and 8 future frames, 103 288 rows, part = rank of the token in sorted order % 12. The fed row is the NAVSIM agent input, except that the ego velocity comes from the poses: the log's velocity field reads about 2.7 % above the pose track. It is the slope at t0 of the quadratic through the last 3 poses, or the field scaled by the log's median ratio below 0.5 m/s. Lateral acceleration is fed as 0. The rows of the 32 logs that used to be held out for monitoring are kept.
- **yaw-rate row**: a navtrain row above 3 m/s, 69 572 rows, seen from a perturbed pose (see `rows.py`). The target is the logged future in the perturbed frame, the raster is the source row's through `road_of`.
- **slots**: the 8 slots at 0.2 s are the keys and warps of the nearest key, by the same code as the driver's 2 Hz track (`laosiji/serve/frames.py`), so tokens are made by the encoder path the driver runs.
- **route**: AlpaSim's own `RouteGeneratorMap` on the log track, one message per decision of an imagined 18-decision rollout, merged by the driver's route memory (`laosiji/serve/route.py`). AlpaSim's map search depends on the hash seed, hence `PYTHONHASHSEED=0`.
- **drivable raster**: signed distance to roadblocks, intersections and car parks, the polygon types of the NAVSIM scorer's drivable check, on a 0.25 m canvas stored at 0.5 m. Read straight from the map's GeoPackage layers; the nuPlan devkit is not needed.

## Measured

One server, 48 cores for `rows.py`, 8 cores and one GPU for `tokens.py`. Each result is compared with an earlier build of the same data, made with the NAVSIM and nuPlan devkits.

| step | item | result |
|:--|:--|:--|
| model | 766 MB | sha256 matched; derived `driving_model.ort.onnx` is byte-identical to the earlier copy, sha256 starts `3f12a0cd` |
| NAVSIM filter | 103 288 tokens, 1192 logs | byte-identical |
| nuPlan maps | 1 GB, 1 hour through a slow proxy, 1.4 GB on disk | same files as the earlier copy, which only adds the devkit's own caches |
| one nuPlan log | 99 s | byte-identical |
| one NuRec scene | 1.8 GB, 146 s | byte-identical |
| map cache + scene configs | 2.2 GB, 262 s, 4.4 GB on disk | 1491 scene configs, read by `rows.py` |
| navtrain archives 25 | 7.4 GB, 1245 s, 520 MB of `CAM_F0` | 76 logs |
| `rows.py`, all logs | 123 s wall, 2.8 GB of `rows.npz`, `road.npz`, `render.npz` | 103 288 + 69 572 rows, no row without a raster, same row sets |
| `build_after160.py`, one log | 9 s | 9 of 9 scenes exactly equal to the earlier 16 s cache |
| `tokens.py` | 44 s for 839 rows, 33 s for 564 rows | below |

Rows against the earlier build, all rows:

| quantity | difference |
|:--|:--|
| navtrain ego row, target, `cam_x`, `lht`, `log` | at most 1.2e-7 |
| corrected velocity against the earlier correction file | at most 1.2e-7 |
| yaw-rate perturbation `off` | exactly equal, 69 572 rows |
| yaw-rate ego row, target | at most 3.8e-6 |
| route features | mean 1.0e-3; 474 rows (0.46 %) differ by more than 0.02. AlpaSim's map search depends on the hash seed, and the earlier build did not fix it |
| drivable raster | sign agrees on 99.88 % of cells, mean 0.019 m, worst 13 m. In a sample of 190 rows the typical worst cell was 0.25 m, one canvas pixel, and the largest case lay deep inside the surface; the cause of the large cases was not traced |
| navtrain tokens, older blobs | 1072 of 1075 rows bit-identical, the worst value differs by 0.023 |
| navtrain tokens, fetched archives | 832 of 839 rows bit-identical, the worst value differs by 0.018 |
| yaw-rate tokens, older blobs, 707 rows | mean relative difference 3e-4, the worst value differs by 0.043 |
| yaw-rate tokens, fetched archives, 564 rows | mean relative difference 3e-4, the worst value differs by 0.031 |

Token rows are those with all 4 frames at hand; the two sets may overlap.

Estimates for a full build, from the numbers above. Tokens need about 45 GB. One navtrain part takes about 9 minutes and one yaw-rate part about 4 on 8 cores, about 2.6 GPU-job hours for all 24. The download is 449 GB + 7 GB + 490 GB + 13 GB + about 2 TB; at the 6 to 8 MB/s measured here that is about 5 days, most of it NuRec.

## Never cold-tested

Run on the smallest real item only, or not at all:

- `fetch_navtrain.py navtrain` without `--only`: 2 of the 64 archives were fetched. 839 rows had all 4 frames in them.
- `fetch_navtrain.py logs` on `trainval`: the 7 GB archive was never fetched by this script. The 476 MB `test` archive went through the same code, when the script still took a `--logs` choice; `rows.py` read pickles from an earlier download.
- `fetch_scenes.py nuplan` asset shards: none of the 15 was fetched, each is over 28 GB. The map cache and the configs were.
- `fetch_scenes.py nurec`: 1 of 1152 scenes. A refused request was not tried: the token used has access.
- `fetch_nuplan_logs.py`: 1 of 136 logs.
- `build_after160.py`: all 1491 scenes were built from the logs on disk. Its agent files equal the earlier cache's on all 1491; the fetch of those logs is the gap above.
- `tokens.py` on a whole part: never. It ran on the 3 133 rows with images on disk, gathered across parts; AGENTS.md, What was run, gives the counts.
- A clean environment: the scripts ran in environments already on the server.
- `HF_ENDPOINT`: only the start of the model download passed through an override. Everything else came from the default endpoint through a proxy of the server's.
