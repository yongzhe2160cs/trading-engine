# syntax=docker/dockerfile:1
#
# Production image for the Antigravity TSMOM trading engine.
#
# Design notes:
#   * Base is python:3.12-slim — pyproject.toml pins `requires-python = ">=3.12"`
#     and requirements.txt was frozen from a 3.12 venv, so 3.11 will not build.
#   * Only production deps (requirements.txt) are installed — no dev/ML tooling.
#   * Secrets are NEVER baked in. The .env is mounted at runtime
#     (`docker run --env-file .env ...` or the compose `env_file:` directive).
#   * Runs as an unprivileged user. Writable runtime data (SQLite db, logs,
#     OHLCV cache) lives under /app/data and /app/logs, which compose mounts as
#     a named volume so state survives container recreation.
#   * ENTRYPOINT is `python`; default CMD is run_tsmom_live.py. The trader,
#     dashboard and monitor services share this one image and override the
#     command (see docker-compose.yml).

FROM python:3.14-slim AS base

# - PYTHONUNBUFFERED so logs stream to journald/docker logs without buffering.
# - PYTHONDONTWRITEBYTECODE keeps the layer clean (no __pycache__).
# - PIP_NO_CACHE_DIR keeps the image small.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install build-time system deps, install Python deps, then drop the build deps
# in the same layer so they never reach the final image. Dependencies are copied
# and installed before the source so the (slow) pip layer is cached across code
# changes.
COPY requirements.txt ./
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends build-essential; \
    pip install --no-cache-dir -r requirements.txt; \
    apt-get purge -y --auto-remove build-essential; \
    rm -rf /var/lib/apt/lists/*

# Copy the application source. .dockerignore keeps secrets, caches, the venvs
# and large result dumps out of the build context.
COPY . .

# Create the unprivileged runtime user and the writable runtime dirs, and hand
# them to that user so the non-root process can write state.
# config/settings.py creates data/, results/ and logs/ at import time, so all
# three must be writable by the runtime user.
RUN useradd --create-home --uid 10001 trader \
    && mkdir -p /app/data/cache /app/logs /app/results \
    && chown -R trader:trader /app/data /app/logs /app/results
USER trader

# A bare `python -c` liveness probe; per-service HTTP/heartbeat checks are
# defined in docker-compose.yml where the command (and thus the right check)
# is known.
HEALTHCHECK NONE

# OCI image labels (placed last to keep the expensive pip layer cached).
# `image.source` makes GitHub auto-link the GHCR package to this repo and
# enables provenance; dynamic labels (version/revision/created) are added at
# build time by the Publish workflow's metadata-action.
LABEL org.opencontainers.image.title="trading-engine" \
      org.opencontainers.image.description="Antigravity TSMOM crypto-perps trading engine (trader daemon + dashboard + monitor)" \
      org.opencontainers.image.source="https://github.com/yongzhe2160cs/trading-engine" \
      org.opencontainers.image.documentation="https://github.com/yongzhe2160cs/trading-engine/blob/main/DEPLOYMENT.md"

ENTRYPOINT ["python"]
CMD ["run_tsmom_live.py"]
