# Serving

`laosiji/serve/` turns a checkpoint into an AlpaSim driver and runs one simulation of one scene list. The serving layer is one setting in code: there are no switches, only the two tracks. No part of it is learned, and none of it reads simulator truth: its inputs are the plan, the lead outputs of the same forward pass, the ego state and the route messages.

| file | role |
|:--|:--|
| `sim.py` | the run: wizard, every service as a host process, the check that every scene was scored |
| `driver.py` | the gRPC service, one session per rollout, the encoder and policy forward, the session dump |
| `frames.py` | camera image to model frames, the 8 policy slots, the ego row, plan to rear axle |
| `route.py` | route memory, route hold, route takeover |
| `speed.py` | cruise profile and lead limit: where along the path the served poses sit |
| `reference.py` | the trajectory the controller receives |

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

A list of 29 PAI scenes takes about 18 minutes on one stack.
