# Serving

`laosiji/serve/` turns a checkpoint into an AlpaSim driver and runs one simulation of one scene list. The serving layer is one setting in code: there are no switches, only the two tracks. No part of it is learned, and none of it reads simulator truth: its inputs are the plan, the lead outputs of the same forward pass, the ego state and the route messages.

| file | role |
|:--|:--|
| `sim.py` | the run: wizard, every service as a host process, the check that every scene was scored |
| `driver.py` | the gRPC service: simulator messages to plain values, one session per rollout, the decision to a trajectory message |
| `session.py` | the two tracks' sessions without gRPC: what a rollout received, each decision, the session dump |
| `planner.py` | the encoder and policy forward on the card, captured as one CUDA graph |
| `infer.py` | one decision from still images, a command and the speed, without a simulator (`scripts/demo.py`) |
| `frames.py` | camera image to model frames, the 8 policy slots, the ego row, plan to rear axle |
| `route.py` | route memory: the merged route and the 200 fed route numbers |
| `hold.py`, `takeover.py` | route hold and route takeover (PAI) |
| `speed.py` | cruise profile: where along the path the served poses sit |
| `lead.py` | openpilot's lead MPC, the lead limit of the served speed |
| `reference.py` | the trajectory the controller receives |
| `geometry.py` | planar helpers the others share |

A session takes plain values (`session.Pose`, waypoints, JPEG bytes) and returns a `session.Decision`, so it replays offline with any callable as
its planner. The planner's forward is launch bound (the ONNX graph is interpreted node by node), so on a card it is captured once at start as a
CUDA graph and replayed; the start checks that the replay gives the eager bits and serves eagerly, with a warning, if not. On one card, one
rollout at a time, a PAI decision takes about 24 ms against 44 ms eagerly.

## The run

```
python -m laosiji.serve.sim --out DIR --scenes FILE --ckpt PT --track pai|nuplan [--dump]
```

One card from `CUDA_VISIBLE_DEVICES`, 4 concurrent rollouts, about 22 GB of card memory, 6 cores and 30 GB of RAM, free ports chosen by the process. The renderer's Harmonizer is off. Only the driver's camera is delivered at full size and the eval video is off: on the PAI track every preset camera stays, tiny and once per rollout, because the rollout clock is anchored on the first frame end over all of them; on the nuPlan track the driver's camera is the only one.

The runtime exits 0 even when rollouts failed, so `sim` exits non-zero unless every listed scene has a scored rollout (a scored zero counts).

## `--track pai`: 10 Hz, f-theta, the full serving layer

**Input.** The front wide camera at 10 Hz gives the 8 policy slots directly, every 0.2 s back to t0 - 1.4 s. A slot older than the rollout's first frame is the nearest real slot warped along the ego track. Ego poses are interpolated to t0 - 1.5, 1.0, 0.5, 0 s; older ones are the oldest state run backwards at constant velocity and yaw rate.

**Route.** Every route message goes into one merged polyline, which gives the 200 fed route numbers and the route the speed layer reads.

- Route hold: when a session starts at highway speed on a route drawn one parallel lane over, the model would change lane at the handoff. The route is fed moved into the ego's own lane until the raw route steps away from its own chord, then the offset fades out. The turn command is computed from the fed route.
- Route takeover: through a route reversal the plan does not follow the route, so the served path does, from the moment the reversal is close until the route runs with the ego again. The speed stays the serving layer's.

**Speed.** The path stays the plan's; the serving layer decides where along it the poses sit. The cruise profile rises from the ego speed towards a set speed (the speed at the simulator's handoff, or the plan's own 2 .. 4 s speed when higher), limited by curvature ahead: a lateral acceleration cap on the carried route, and the highest speed the reference can execute unclipped on the route and on the plan. A lane step of the route, an S with no net heading, is not read as a curve. While the model's previous plan asked to stop or brake, the model's own speed profile is a ceiling too. Then the lead limit: openpilot's lead MPC on the model's lead outputs, with a gap calibrated to the human steady gap, as a cap that only removes speed.

**Reference.** The controller is a position-tracking MPC with no term on steering magnitude: a reference that cannot be met by braking is met by steering, and at speed that is a spin. So it receives a reference re-timed from the car's speed and acceleration within braking and jerk bounds, slowing for the path's curvature. Only when the path turns too sharply for the speed the car will really have, or the first arc onto the path does, it receives a forward simulation of a path-tracking law with bounded curvature and curvature rate instead. 41 points at 0.1 s.

## `--track nuplan`: 2 Hz, pinhole, the plan passed through

Frames arrive 0.5 s apart, so a policy slot is a keyframe where it is one, else the nearest keyframe warped along the ego track through the road plane. The route memory is the same, without hold or takeover. The plan goes to the controller unchanged, 8 poses at 0.5 s. Scenes come from `$LAOSIJI_DATA/scenes/nuplan_after160`.

## The session dump

Under `--dump` the driver writes `DIR/sessions/<scene>.npz` at the end of each rollout, from what it actually fed; `docs/layout.md` has the keys. Tokens are stored once per distinct content, and `slots` indexes them. `rollout.asl` stays for every rollout. Without `--dump` it stays for zero-score rollouts only. A session file is about 15 MB on the PAI track (200 decisions, 2.3 tokens per decision) and 4.7 MB on the nuPlan track (18 decisions, 8 tokens per decision).

A list of 10 PAI scenes takes about 7 minutes on one stack (0.111 h; 0.171 to 0.184 h before the forward was replayed from a CUDA graph), a list of 4 nuPlan scenes about 1.6 minutes.

## Acceleration

Measured on one RTX 3090 with nuPlan front-camera frames (1920 x 1080) through `scripts/demo.py`, and through `PaiSession` with `Planner`, the driver's decision path without gRPC.

| | before | now |
|:--|--:|--:|
| load | 3.3 to 4.3 s | 2.1 s |
| forward, encoder and policy | 19 ms | 19 ms |
| speed layer | 1.6 to 2.5 ms | 1.6 to 1.8 ms |
| image preparation, demo, 4 images | 41 to 64 ms | 19 to 25 ms with seen images, 54 to 62 ms with 4 new ones |
| card memory: allocated / reserved / per process | 3.47 / 5.44 / 5.5 GB | 2.69 / 2.89 / 3.0 GiB |

Image preparation splits into 4.1 ms per JPEG decode, 0.55 ms per model frame and 23 ms for the 8 slots when 4 are warped (`frames.warp_map`, 4.7 ms per view). Through `PaiSession`, 2, 4 and 8 concurrent sessions take a median 35, 71 and 150 ms per decision either way: the forward runs one at a time.

Done:

- CUDA-graph replay of the forward (above): the same bits, about 24 ms against 44 ms per PAI decision.
- `Planner(lean=True)`, the default: the graph is read once and each part keeps only the weights it reads (the policy held all 0.8 GB and reads 0.1 GB), and the cached blocks of the forwards run before and during the capture go back to the card. Raw outputs and served trajectories are bit-identical to `lean=False` over 420 decisions in 2 to 8 concurrent sessions, at the same latency.
- Each image is converted to model frames once: the driver on arrival, `infer.py` by content.

Next, in order:

1. Reuse encoder outputs across decisions. On the 10 Hz track 7 of 8 frame pairs repeat from the previous decision; keep tokens per pair and encode only the new one. Expected: most of the encoder's share of the 19 ms, and less activation memory. Not bit-identical: the encoder batch changes from 8 to 1, and the batch size alone moves plans (item 3). Re-read the exam before adopting it. Slots warped along the ego track (during the first 1.4 s of a rollout, and at every decision on the 2 Hz track) change each time and cannot be reused.
2. Cache `warp_map` per relative pose, or compute it on the card in float64. Expected: most of the 23 ms of slot warps on the 2 Hz track and in the demo; little on the 10 Hz track. The maps should stay bit-identical in float64; check that the remapped frames do.
3. Smaller encoder batches. One pair at a time holds 1.25 GB instead of 2.9 GB, with a 37 ms forward against 19 ms, and moves plans by up to 3.3 cm at 4 s (cuDNN picks other kernels per batch size). Only where memory matters more than identical bits.
4. CPU. The graph computes in float16. torch 2.14 (the locked environment) took 0.65 to 0.74 s per forward on a 224-core host; torch 2.7.1 runs float16 convolutions on one thread, 7 times slower than float32, which makes it unusable. A float32 CPU path changes the outputs.
5. Re-measure `docs/docker.md`. Its card memory (1.8 GB at start, 3.8 GB with 4 rollouts) and latency predate the CUDA-graph replay and `lean`.
