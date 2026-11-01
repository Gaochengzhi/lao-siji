# The AlpaSim driver of the PAI track as an image: docs/docker.md. Build from the repository root.
# Named contexts: `stubs` AlpaSim's src/grpc with its compiled stubs, `model` the directory of driving_model.ort.onnx, `ckpt` the directory of ckpt-final.pt.
# Layers run from the most stable to the least, so a new checkpoint costs one thin layer.
FROM python:3.11-slim-bookworm@sha256:0a310eeecf4e1f5a0743f9a6520c90c88d089c903ca5fd283f501e3a805f5f89

# The standard index variable, unset by default; the lock holds hashes and no URL, so any index serving the same files works.
ARG PIP_INDEX_URL
ENV LAOSIJI_DATA=/app/data PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HOME=/tmp TMPDIR=/tmp CUDA_CACHE_PATH=/tmp/nv \
    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    ALPASIM_DRIVER_HOST=0.0.0.0 ALPASIM_DRIVER_PORT=6789
WORKDIR /app

RUN --mount=type=bind,source=requirements/train.lock,target=/tmp/train.lock --mount=type=cache,target=/tmp/pip-cache \
    pip install --cache-dir /tmp/pip-cache --no-deps --require-hashes --progress-bar off -r /tmp/train.lock && pip check

COPY --from=stubs pyproject.toml /app/data/third_party/alpasim/src/grpc/
COPY --from=stubs alpasim_grpc/v0/*.py /app/data/third_party/alpasim/src/grpc/alpasim_grpc/v0/
COPY --from=model --chmod=644 driving_model.ort.onnx /app/data/models/

COPY laosiji/__init__.py laosiji/common.py laosiji/paths.py /app/laosiji/
COPY laosiji/model /app/laosiji/model
COPY laosiji/serve /app/laosiji/serve
COPY docker/entry.py docker/probe.py /app/
RUN mkdir -p /app/data/runs/final && chmod -R a+rX /app \
    && groupadd --gid 10001 alpasim \
    && useradd --uid 10001 --gid 10001 --no-create-home --home-dir /tmp --shell /usr/sbin/nologin alpasim

COPY --from=ckpt --chmod=644 ckpt-final.pt /app/data/runs/final/

EXPOSE 6789
STOPSIGNAL SIGTERM
USER 10001:10001
# Fails the build, not the first rollout, on a checkpoint that does not load or a file the runtime user cannot read.
RUN python /app/entry.py --check
CMD ["python", "/app/entry.py"]
