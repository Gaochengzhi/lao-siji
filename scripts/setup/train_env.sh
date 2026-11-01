#!/usr/bin/env bash
# Training and driver environment: envs/train, exactly requirements/train.lock.
source "$(dirname "$0")/common.sh"
uv python install "$TRAIN_PYTHON"
[[ -x $TRAIN/bin/python ]] || uv venv --python "$TRAIN_PYTHON" "$TRAIN"
uv pip sync --python "$TRAIN/bin/python" --require-hashes "$REQ/train.lock"
uv pip check --python "$TRAIN/bin/python"
"$TRAIN/bin/python" -c 'import PIL, cv2, grpc, onnx, scipy, tensorboard, torch, yaml; print("torch", torch.__version__, "cuda", torch.version.cuda)'
