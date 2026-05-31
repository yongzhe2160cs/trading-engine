#!/usr/bin/env bash
#
# Back up (or restore) the engine's durable state — the SQLite databases
# (metrics.db, alerts.db) and the JSON state files (live_state.json,
# tsmom_state.json, heartbeat.json). Idempotent and cron-safe.
#
# The SQLite files are copied with the online-backup API (a consistent snapshot
# even while the daemon is writing) rather than a raw cp, which could capture a
# torn page. JSON files are written atomically by the app, so a plain copy is
# safe.
#
#   scripts/backup.sh                      # snapshot ./data -> ./backups, keep 14
#   scripts/backup.sh --data-dir /opt/trading-engine/data --out-dir /var/backups/trader
#   scripts/backup.sh --keep 30            # retain the 30 most recent archives
#   scripts/backup.sh --restore <archive>  # restore a snapshot back into --data-dir
#
# Docker (named volume) — run in a throwaway container with a host backup dir:
#   docker run --rm --entrypoint bash \
#     -v trading-engine_trader-data:/app/data -v "$PWD/backups:/app/backups" \
#     trading-engine:latest scripts/backup.sh
#
# Output: <out-dir>/trading-state-YYYYMMDD-HHMMSS.tar.gz

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd)"

DATA_DIR="${REPO_ROOT}/data"
OUT_DIR="${REPO_ROOT}/backups"
KEEP=14
RESTORE=""

# Prefer the project venv python, else system python3 (for the sqlite backup).
PYTHON="python3"
[[ -x "${REPO_ROOT}/.venv/bin/python" ]] && PYTHON="${REPO_ROOT}/.venv/bin/python"
command -v python >/dev/null 2>&1 && [[ "${PYTHON}" == "python3" ]] && ! command -v python3 >/dev/null 2>&1 && PYTHON="python"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir) DATA_DIR="${2:?}"; shift 2 ;;
    --out-dir)  OUT_DIR="${2:?}"; shift 2 ;;
    --keep)     KEEP="${2:?}"; shift 2 ;;
    --restore)  RESTORE="${2:?}"; shift 2 ;;
    -h|--help)  sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

log() { printf '\033[1;34m[backup]\033[0m %s\n' "$*"; }
die() { printf '\033[1;31m[backup]\033[0m %s\n' "$*" >&2; exit 1; }

# SQLite files (relative to DATA_DIR) and JSON state files (under cache/).
SQLITE_FILES=(alerts.db metrics.db)
JSON_FILES=(cache/live_state.json cache/tsmom_state.json cache/heartbeat.json)

# ── Restore mode ──────────────────────────────────────────────────────────────
if [[ -n "${RESTORE}" ]]; then
  [[ -f "${RESTORE}" ]] || die "archive not found: ${RESTORE}"
  log "restoring ${RESTORE} -> ${DATA_DIR}"
  mkdir -p "${DATA_DIR}"
  tar -xzf "${RESTORE}" -C "${DATA_DIR}" --strip-components=1
  log "restore complete. Restart the engine to pick up the restored state."
  exit 0
fi

# ── Backup mode ───────────────────────────────────────────────────────────────
[[ -d "${DATA_DIR}" ]] || die "data dir not found: ${DATA_DIR}"

STAMP="$(date -u +%Y%m%d-%H%M%S)"
STAGE="$(mktemp -d)"
trap 'rm -rf "${STAGE}"' EXIT
SNAP="${STAGE}/trading-state-${STAMP}"
mkdir -p "${SNAP}/cache"

backed_up=0

for db in "${SQLITE_FILES[@]}"; do
  src="${DATA_DIR}/${db}"
  if [[ -f "${src}" ]]; then
    log "snapshotting ${db} (online backup)…"
    "${PYTHON}" - "${src}" "${SNAP}/${db}" <<'PY'
import sqlite3, sys
src, dst = sys.argv[1], sys.argv[2]
# timeout=30 sets a 30s busy-timeout: if the live daemon holds a write lock when
# the backup starts, wait for it instead of failing the cron job with the
# default 5s "database is locked". The backup API itself also retries busy pages
# within this window.
s = sqlite3.connect(src, timeout=30)
d = sqlite3.connect(dst)
with d:
    s.backup(d)          # consistent snapshot, safe while the writer is live
d.close(); s.close()
PY
    backed_up=$((backed_up + 1))
  fi
done

for jf in "${JSON_FILES[@]}"; do
  src="${DATA_DIR}/${jf}"
  if [[ -f "${src}" ]]; then
    cp -p "${src}" "${SNAP}/${jf}"
    backed_up=$((backed_up + 1))
  fi
done

if [[ "${backed_up}" -eq 0 ]]; then
  log "no state files found under ${DATA_DIR} — nothing to back up (fresh deploy?)."
  exit 0
fi

mkdir -p "${OUT_DIR}"
ARCHIVE="${OUT_DIR}/trading-state-${STAMP}.tar.gz"
tar -czf "${ARCHIVE}" -C "${STAGE}" "trading-state-${STAMP}"
log "wrote ${ARCHIVE} (${backed_up} file(s), $(du -h "${ARCHIVE}" | cut -f1))"

# ── Retention: keep the newest ${KEEP} archives ──────────────────────────────
# Portable (no mapfile/readarray — works on bash 3.2). The timestamped names
# never contain spaces or newlines, so parsing `ls -t` is safe here (SC2012:
# we specifically want mtime order, which `find` can't give portably).
# shellcheck disable=SC2012
ls -1t "${OUT_DIR}"/trading-state-*.tar.gz 2>/dev/null | tail -n +"$((KEEP + 1))" | while IFS= read -r old; do
  log "pruning old backup: $(basename "${old}")"
  rm -f "${old}"
done

# shellcheck disable=SC2012
retained="$(ls -1 "${OUT_DIR}"/trading-state-*.tar.gz 2>/dev/null | wc -l | tr -d ' ')"
log "done. ${retained} archive(s) retained (keep=${KEEP})."
