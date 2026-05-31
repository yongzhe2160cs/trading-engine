#!/usr/bin/env bash
#
# One-command update + restart for the trading engine. Idempotent: safe to run
# repeatedly. Auto-detects the deployment mode (docker-compose vs systemd) unless
# you force it.
#
#   scripts/deploy.sh                 # auto-detect mode, deploy
#   scripts/deploy.sh --mode docker   # force docker-compose
#   scripts/deploy.sh --mode systemd  # force systemd
#   scripts/deploy.sh --no-pull       # skip git pull (deploy current checkout)
#   scripts/deploy.sh --branch main   # pull a specific branch (default: main)
#
# What it does:
#   1. git pull origin <branch>   (fast-forward; skipped with --no-pull)
#   2. install deps               (docker: rebuild image; systemd: pip install)
#   3. restart the services       (docker compose up -d / systemctl restart)
#
# Secrets are never touched: it refuses to start if .env is missing and never
# prints its contents.

set -euo pipefail

# Repo root = parent of this script's dir, regardless of where it's invoked from.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd)"
cd "${REPO_ROOT}"

MODE="auto"
BRANCH="main"
DO_PULL=1

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)    MODE="${2:?--mode needs a value}"; shift 2 ;;
    --branch)  BRANCH="${2:?--branch needs a value}"; shift 2 ;;
    --no-pull) DO_PULL=0; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

log() { printf '\033[1;34m[deploy]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[deploy]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[deploy]\033[0m %s\n' "$*" >&2; exit 1; }

# ── Detect deployment mode ────────────────────────────────────────────────────
detect_mode() {
  if [[ -f docker-compose.yml ]] && command -v docker >/dev/null 2>&1 \
     && docker compose version >/dev/null 2>&1; then
    echo "docker"; return
  fi
  if command -v systemctl >/dev/null 2>&1 \
     && systemctl list-unit-files trading-engine.target >/dev/null 2>&1; then
    echo "systemd"; return
  fi
  echo "none"
}

if [[ "${MODE}" == "auto" ]]; then
  MODE="$(detect_mode)"
  log "auto-detected mode: ${MODE}"
fi

# ── Preconditions ─────────────────────────────────────────────────────────────
if [[ ! -f .env ]]; then
  warn ".env not found — copy .env.example to .env and fill in credentials."
  [[ "${MODE}" != "none" ]] && die "refusing to deploy without .env"
fi

# ── 1. Update source ──────────────────────────────────────────────────────────
if [[ "${DO_PULL}" -eq 1 ]]; then
  if [[ -d .git ]]; then
    log "pulling origin/${BRANCH} (fast-forward only)…"
    git fetch origin "${BRANCH}"
    git checkout "${BRANCH}"
    git pull --ff-only origin "${BRANCH}"
  else
    warn "not a git checkout — skipping pull"
  fi
else
  log "--no-pull: deploying current checkout ($(git rev-parse --short HEAD 2>/dev/null || echo unknown))"
fi

# ── 2 + 3. Install deps & restart, per mode ───────────────────────────────────
case "${MODE}" in
  docker)
    command -v docker >/dev/null 2>&1 || die "docker not installed"
    log "building image & (re)starting compose stack…"
    docker compose up -d --build
    log "pruning dangling images…"
    docker image prune -f >/dev/null 2>&1 || true
    log "stack status:"
    docker compose ps
    ;;

  systemd)
    command -v systemctl >/dev/null 2>&1 || die "systemctl not available"
    # Pick the venv pip if present, else system pip3.
    PIP="pip3"
    [[ -x .venv/bin/pip ]] && PIP=".venv/bin/pip"
    log "installing production deps (${PIP})…"
    ${PIP} install --upgrade -r requirements.txt
    # Re-sync unit files in case they changed in this update, then restart.
    if [[ -d deploy/systemd ]]; then
      log "syncing systemd unit files…"
      sudo cp deploy/systemd/*.service deploy/systemd/*.target deploy/systemd/*.timer /etc/systemd/system/
      sudo systemctl daemon-reload
    fi
    log "restarting trading-engine.target…"
    sudo systemctl restart trading-engine.target
    sudo systemctl --no-pager status trading-engine.target || true
    ;;

  none)
    die "no deployment mode detected. Install docker+compose or the systemd units (deploy/systemd/README.md), or pass --mode."
    ;;

  *)
    die "unknown --mode '${MODE}' (expected: docker | systemd | auto)"
    ;;
esac

log "deploy complete."
