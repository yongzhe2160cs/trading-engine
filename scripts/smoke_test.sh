#!/usr/bin/env bash
#
# Post-deploy smoke test. Verifies the stack is actually HEALTHY, not just
# "started" — run it right after scripts/deploy.sh. Exits 0 if every critical
# check passes, non-zero otherwise (so it slots into a deploy pipeline).
#
# Checks:
#   1. GET /health returns 200 with {"status":"ok"}.
#   2. The trading loop heartbeat is fresh (heartbeat_age_s < --max-heartbeat-age).
#      A null heartbeat (no loop running yet) is a WARNING, not a failure, so a
#      dashboard-only box still passes.
#   3. Service layer is up: docker compose services running, or the systemd
#      target active (auto-detected; skip with --no-services).
#
#   scripts/smoke_test.sh
#   scripts/smoke_test.sh --host 10.0.0.5 --port 8080 --max-heartbeat-age 600
#   scripts/smoke_test.sh --no-services        # only probe /health

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" >/dev/null 2>&1 && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." >/dev/null 2>&1 && pwd)"
cd "${REPO_ROOT}"

HOST="localhost"
PORT="8080"
MAX_HB_AGE="300"
CHECK_SERVICES=1

PYTHON="python3"
[[ -x "${REPO_ROOT}/.venv/bin/python" ]] && PYTHON="${REPO_ROOT}/.venv/bin/python"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --host) HOST="${2:?}"; shift 2 ;;
    --port) PORT="${2:?}"; shift 2 ;;
    --max-heartbeat-age) MAX_HB_AGE="${2:?}"; shift 2 ;;
    --no-services) CHECK_SERVICES=0; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

pass() { printf '\033[1;32m[ PASS ]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[ WARN ]\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m[ FAIL ]\033[0m %s\n' "$*"; FAILED=1; }

FAILED=0

# ── 1 + 2. /health and heartbeat freshness ────────────────────────────────────
URL="http://${HOST}:${PORT}/health"
if ! body="$(curl -fsS --max-time 10 "${URL}" 2>/dev/null)"; then
  fail "/health unreachable at ${URL}"
else
  # Parse the JSON once; emit "status|age" for the shell to read.
  parsed="$(printf '%s' "${body}" | "${PYTHON}" -c '
import json, sys
d = json.load(sys.stdin)
age = d.get("heartbeat_age_s")
print((d.get("status") or "none") + "|" + ("null" if age is None else str(age)))
' 2>/dev/null || echo "parse-error|null")"
  status="${parsed%%|*}"
  age="${parsed##*|}"

  if [[ "${status}" == "ok" ]]; then
    pass "/health → 200 status=ok"
  else
    fail "/health status='${status}' (expected ok)"
  fi

  if [[ "${age}" == "null" ]]; then
    warn "no heartbeat yet (trading loop not running, or dashboard-only deploy)"
  elif awk -v a="${age}" -v m="${MAX_HB_AGE}" 'BEGIN{exit !(a < m)}'; then
    pass "heartbeat fresh (${age}s < ${MAX_HB_AGE}s)"
  else
    fail "heartbeat STALE (${age}s ≥ ${MAX_HB_AGE}s) — the trading loop may be dead"
  fi
fi

# ── 3. Service layer (docker compose / systemd) ───────────────────────────────
if [[ "${CHECK_SERVICES}" -eq 1 ]]; then
  if [[ -f docker-compose.yml ]] && command -v docker >/dev/null 2>&1 \
     && docker compose ps >/dev/null 2>&1; then
    running="$(docker compose ps --status running --services 2>/dev/null | sort | tr '\n' ' ')"
    if [[ -n "${running}" ]]; then
      pass "docker services running: ${running}"
    else
      fail "no docker compose services are running"
    fi
  elif command -v systemctl >/dev/null 2>&1 \
       && systemctl list-unit-files trading-engine.target >/dev/null 2>&1; then
    if systemctl is-active --quiet trading-engine.target; then
      pass "systemd trading-engine.target is active"
    else
      fail "systemd trading-engine.target is not active"
    fi
  else
    warn "no docker/systemd deployment detected — skipping service check"
  fi
fi

echo
if [[ "${FAILED}" -ne 0 ]]; then
  printf '\033[1;31mSMOKE TEST FAILED\033[0m\n'
  exit 1
fi
printf '\033[1;32mSMOKE TEST PASSED\033[0m\n'
