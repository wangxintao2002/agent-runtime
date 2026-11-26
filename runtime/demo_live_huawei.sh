#!/usr/bin/env bash
# 30-Second Live Technical Demo for Huawei Expert Review
# Demonstrates:
#   1. SMT-aware single-NUMA clean physical core auto-probing
#   2. Real delegated Linux cgroup v2 lane creation + unified HTTP Hook & Upstream LLM Proxy
#   3. Live PreToolUse command alignment + LLM_INFLIGHT proactive core reclaim + 250ms reactive demotion + self-calibration
#   4. Clean zero-leftover cgroup teardown audit
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=================================================================="
echo "  AgentOS Multi-Agent Runtime — Live System Verification Demo"
echo "=================================================================="
echo ""
echo "[1/4] Probing cleanest idle physical CPUs on NUMA 1 (SMT-aware)..."
python3 runtime/agentos_cli.py probe-cpus --count 16 --numa-node 1

echo ""
echo "[2/4] Generating ready-to-use Claude Code native HTTP hook config..."
python3 runtime/agentos_cli.py gen-config --url http://127.0.0.1:19090 --task-group code

echo ""
echo "[3/4] Running live delegated Linux cgroup v2 E2E & Upstream LLM Proxy tests..."
echo "      (verifies sub-ms prediction, parallelism alignment, LLM_INFLIGHT reclaim,"
echo "       250ms pgid reactive demotion, Call #2 online self-calibration, zero escapes)"
systemd-run --user --scope --quiet --collect -- python3 -m unittest \
  runtime/tests/test_runtime_e2e.py runtime/tests/test_proxy_cli.py -v

echo ""
echo "[4/4] Post-run Linux cgroup v2 leftover audit..."
python3 - <<'PY'
import os
from pathlib import Path
base = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice/user@{os.getuid()}.service")
left = [p.name for p in base.glob("agentos_*")]
print("LEFTOVER_CGROUPS:", left)
assert not left, f"Found leaked cgroups: {left}"
print("STATUS: 100% CLEAN (ZERO LEAKED CGROUPS)")
PY
