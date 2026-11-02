# Setup

From a GPU Linux host and one variable, `LAOSIJI_DATA`, to the training and driver environment, AlpaSim, the scorer and the renderer. Every command below was run on a test host from the committed locks, except where the text says otherwise. Paths are in [layout.md](layout.md).

## Host

Tested on Ubuntu 22.04, x86_64, NVIDIA driver 595.91.07, gcc-11 11.4.0, CUDA toolkit 12.8. Training needs a card with more than 50 GB: it peaks at 49.6 GB.

| needed | why |
|:--|:--|
| `uv` 0.12.15 | builds both environments |
| `gcc-11`, `g++-11`, `build-essential` | native builds; `CC` and `CXX` below |
| CUDA toolkit 12.8, `nvcc` on `PATH` | gsplat compiles its CUDA kernels on first use |
| `git`, `curl`, `tar`, `python3` | sources and the renderer pull |
| `libgl1` | listed by upstream's Dockerfile for AlpaSim's OpenCV |

Disk: about 16 GB for the environments and sources, up to 18 GB of uv cache while building, 53 GB for the renderer while it unpacks and 38 GB after.

```bash
curl -LsSf https://astral.sh/uv/0.12.15/install.sh | env UV_UNMANAGED_INSTALL=$HOME/uv-bin sh
export PATH=$HOME/uv-bin:$PATH
export LAOSIJI_DATA=/path/to/data
export CUDA_HOME=/path/to/cuda-12.8 PATH=$CUDA_HOME/bin:$PATH CC=/usr/bin/gcc-11 CXX=/usr/bin/g++-11 MAX_JOBS=4
```

## Steps

Run from the repository root. Each script can be rerun; only the checkout and the environment it owns are touched.

```bash
bash scripts/setup/train_env.sh     # envs/train, Python 3.11.16, requirements/train.lock
bash scripts/setup/alpasim_env.sh   # third_party/alpasim at its commit + .venv, Python 3.12.14
bash scripts/setup/scorer.sh        # third_party/scorer, source only
bash scripts/setup/renderer.sh      # third_party/nre-rootfs: not run end to end, see Gaps
bash scripts/setup/check.sh         # needs one card in CUDA_VISIBLE_DEVICES
```

`check.sh` prints one line per item and exits non-zero on any failure. It was seen failing with the renderer absent (exit 1) and passing with it present (exit 0).

No Harmonizer step: it is off.

`alpasim_env.sh` installs 11 workspace members editable, and `src/physics` is one of them. Its `warp-lang` 1.18.0 is in `requirements/alpasim.lock`. Both are needed by the `pai` track and are missing from a plain install of upstream's other members. Upstream's source is not patched.

## Measured

Download sizes are exact, summed from the wheels the locks select. Times are one run and follow the network, so read them as an example rather than a cost.

| step | download | on disk | wall time |
|:--|--:|--:|--:|
| `train_env.sh` | 3.14 GB | 5.6 GB + 203 MB interpreters | 579 s |
| `alpasim_env.sh` | 4.93 GB, plus the toolchain and crates | 9.9 GB, of which Rust 644 MB | 1 139 s |
| `scorer.sh` | small | 18 MB | 53 s |
| `check.sh`, first run | none | 53 MB of compiled kernels | 131 s |
| `check.sh`, later runs | none | | 11 s |

Those wheels came through an index sustaining about 6 MB/s on one stream. On the same host and hour, an index at 1 MB/s or less had not finished `train_env.sh` after 50 minutes, so the choice of index decides the time. Measure on a real large wheel for at least 90 s before relying on a rate. The `train_env.sh` time above excludes the interpreter download, which an interrupted first attempt had already done.

`renderer.sh --probe` fetched the manifest, checked it against the digest (41 layers, 14.3 GB) and fetched, checked and unpacked one 29.8 MB layer in 132 s. That layer ran at 0.24 MB/s on one stream. At that rate the whole image would take about 16 hours, so plan for the pull on your own link.

A fresh `envs/train` from a filled uv cache took 8 s.

## Versions

| environment | locked | against the environment the results were produced in |
|:--|--:|:--|
| `envs/train` | 38 packages | every package at the same version; torch 2.14.0+cu130, numpy 2.4.6, onnx 1.23.0, protobuf 7.36.2. Packages the release does not import are gone |
| AlpaSim venv | 210 + 11 members | `uv pip freeze` identical; torch 2.9.1+cu128, numpy 2.5.3, gsplat 1.5.3, warp-lang 1.18.0 |

On the card: `check.sh` ran both torch builds and a gsplat rasterization, and the driver's gRPC stubs loaded in `envs/train`. One forward of `laosiji.model.policy` on the shipped model gave finite outputs of shape (2, 18452), peak 1.09 GB.

## Slow or restricted networks

Nothing here sets a proxy or a mirror. Use the standard variables in your own shell; these were used in the test:

| variable | reaches |
|:--|:--|
| `UV_INDEX_URL` | every wheel; the locks hold hashes and no URL, so any index serving the same files works |
| `UV_PYTHON_INSTALL_MIRROR` | the interpreters |
| `HTTPS_PROXY`, `NO_PROXY` | git, `curl`, uv, rustup and cargo. Keep a nearby index in `NO_PROXY` |

The best route can differ per destination: in the test the wheels went direct and GitHub and Rust through a proxy.

## Rebuilding a lock

Edit `requirements/*.in`, then run `scripts/setup/lock.sh` with uv 0.12.15. Pins already in a lock stay unless the `.in` moves them. It was run from a machine that reaches PyPI directly, so hashes come from PyPI.

## Gaps

- `renderer.sh` without `--probe` was not run: the 38 GB pull was not cold-tested. Its fetch and unpack functions ran on the one probed layer only, and the handling of whiteout entries was not confirmed by that layer. `check.sh` passed against an existing unpack of the same digest, linked in with a hand-written completion marker. That unpack came from an earlier tool, not from this script.
- The test host was already provisioned, including `libgl1`, so the host table is not proven minimal. No install of a host package is documented because none was run.
- No simulation ran here. This page proves the environments import, reach the card and match the locks.
- Hash-checked: wheels and the build-time packages in `requirements/alpasim-build.lock`. Pinned by version only: the uv binary, the interpreters and the Rust toolchain. Crates follow upstream's `Cargo.lock`.
- The scorer commit is fetched by hash and is no longer the head of its pull request. The fetch worked when this was written; it depends on GitHub keeping that commit reachable.
- `check.sh` compiles gsplat's kernels into torch's extension directory, by default in your home; set `TORCH_EXTENSIONS_DIR` to move it. The test set it.
