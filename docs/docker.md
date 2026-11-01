# Driver image

`docker/` builds the AlpaSim driver of the PAI track into one image: `laosiji/serve`, `laosiji/model`, the shipped driving model, one checkpoint and the environment of `requirements/train.lock`. No scenes, no weights in git, no host, mirror or proxy. Inside the image `LAOSIJI_DATA` is `/app/data`, with the layout of [layout.md](layout.md).

| file | role |
|:--|:--|
| `docker/Dockerfile` | the image, built from the repository root |
| `docker/Dockerfile.dockerignore` | the repository context: the driver's code and the lock, nothing else |
| `docker/entry.py` | the process: `laosiji.serve.driver`'s service on the challenge's address, and the force-GT steps below |
| `docker/probe.py` | a synthetic rollout against the driver in the same container |

## Build

Three named contexts come from a filled data root: AlpaSim's `src/grpc` after `scripts/setup/alpasim_env.sh` (it holds the compiled stubs), the shipped model, and the run directory of the checkpoint. Docker's BuildKit is required.

```bash
docker build -f docker/Dockerfile \
  --build-context stubs=$LAOSIJI_DATA/third_party/alpasim/src/grpc \
  --build-context model=$LAOSIJI_DATA/models \
  --build-context ckpt=$LAOSIJI_DATA/runs/<name> \
  -t laosiji-driver .
```

`--build-arg PIP_INDEX_URL=<index>` picks the package index. The lock holds hashes and no URL, so any index serving the same files works, and a mirror is what the test build used. The value stays in the image's history.

The last build step loads the model and the checkpoint on the CPU as the runtime user, so a checkpoint that does not load or a file that user cannot read fails the build. A new checkpoint rebuilds only its own thin layer: 10 s against 1 487 s for the first build, nearly all of it `pip`.

## Run

The challenge's limits, with no network at all:

```bash
docker run -d --name laosiji-probe --init --cap-drop ALL --security-opt no-new-privileges:true --read-only \
  --pids-limit 1024 --memory 32g --cpus 8 \
  --tmpfs /tmp:rw,nosuid,nodev,size=2g,mode=1777 --tmpfs /run:rw,nosuid,nodev,size=64m,mode=0755 \
  --network none --gpus device=0 \
  -e ALPASIM_CONTESTANT_REPLICA_INDEX=0 -e ALPASIM_CONTESTANT_REPLICAS=1 laosiji-driver
docker exec laosiji-probe python /app/probe.py --steps 30 --skip 17
```

The service listens on `ALPASIM_DRIVER_HOST:ALPASIM_DRIVER_PORT`, by default `0.0.0.0:6789`, as uid 10001, and logs `listening on` when ready. SIGTERM stops it. A card is required: there is no CPU serving. `probe.py` prints the version, the drive latency and the call counts as one JSON line and raises on a bad response. `--skip N` withholds the first N drive calls.

## Force-GT

A hosted run sets `skip_driver_during_force_gt`: the runtime sends every step's observations through the 1.7 s force-GT and calls `drive` only from the handoff on. The serving layer's state (session clock, previous plan, lead limit) is built by those 17 calls on the local preset, so without them the driver would meet the handoff with none of it.

The image decides such a step itself. Once a step's route has arrived and no drive call followed, the next step's first message triggers the decision, before that message is stored, and the output is discarded. The decision sees exactly what a drive call would have seen.

It is one setting and always on, with no switch. It lives in `docker/entry.py`, because a run under `laosiji.serve.sim` calls `drive` every step and never needs it. On that preset it never fires, so the image serves what `python -m laosiji.serve.driver` serves. Each closed session logs how many steps it decided this way.

## Measured

One RTX 3090, driver 580.178.04, Docker 28.3.3. The checkpoint is one training's `ckpt-final.pt`.

| | |
|:--|:--|
| image size | 7.84 GB (limit 40 GiB) |
| start to `listening on`, warm page cache | 3.9 s, 1.8 GB on the card |
| `drive`, one synthetic rollout | median 33 ms, first call 0.86 s |
| card peak, 4 concurrent rollouts | 3.8 GB (limit 16 GiB) |
| `/tmp` peak | 0.6 MB (limit 2 GiB) |
| SIGTERM to exit | 0.45 s, exit code 0 |

Probe: version `laosiji`, API 0.54.0, session started, 30 of 30 and 13 of 30 drive calls answered, with 0 and 17 steps decided by the driver.

Four scenes through the containerised stack (the challenge's renderer, physics and controller, unmodified, the driver container started as above with its own command, on a network without a route out, Harmonizer off, `rel_front_steering_angle_weight=10`), twice on one list and one card:

| preset | scenes scored | mean score | steps decided by the driver, per session |
|:--|--:|--:|--:|
| local, `drive` every step | 4 | 0.75 | 0 |
| hosted: `skip_driver_during_force_gt=true`, `render_bundling=BATCH_RENDER_RGB` | 4 | 0.75 | 17 |

Every one of the 128 metric values in `results-summary.json` is equal between the two runs; only the run and rollout ids differ. Each run took about 4.5 minutes of simulation. These four scenes prove the image serves and the force-GT steps work. They are not a score.

## Gaps

- The hosted topology was not run: 16 replicas over 4 cards, 2 rollouts each. One replica served 4 concurrent rollouts here.
- No comparison against a `laosiji.serve.sim` run of the same scene list. Both presets ran through the image.
- The image holds the PAI track only. `--track nuplan` is not served, and no nuPlan run went through it.
- The base image came from the test host's local copy at the pinned digest, not from a fresh pull. It is Python 3.11.17; `envs/train` is 3.11.16.
- The lock's torch is built for CUDA 13.0. It ran on driver 580.178.04 only.
- The stubs came from a checkout at the pinned commit on the test host, compiled with protobuf 4.25.1, not from a fresh `alpasim_env.sh`.
- `--build-arg PIP_INDEX_URL` was tested; a build without it, against the default index, was not. The package layer of the final image is the cached layer of the first build.
