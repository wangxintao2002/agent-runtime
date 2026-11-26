"""Real 537-trace tool call specs, controlled parallel reference calls, and pre-exec light/heavy classifier."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any


HERE = Path(__file__).resolve().parent
EXP2_DIR = HERE.parent / "exp2_static_drift"
EXP5A_DIR = HERE.parent / "exp5a_predictability"
ENTER_CGROUP = EXP2_DIR / "enter_cgroup.py"
DEFAULT_CORPUS = Path(
    "/home/wxt/multi-agent/gateway/experiments/claude-deepseek/runs/ungated-scale-discovery-20261019-r3/scale537-r1-corpus.json"
)
BCB_PYTHON = "/home/wxt/multi-agent/gateway/experiments/heterogeneous-agent-workloads/.venv-bigcode-full/bin/python"

THREAD_CAP_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)

# Import Exp 2 trace staging and Exp 5a pre-exec command classifier directly (no duplication)
if str(EXP2_DIR) not in sys.path:
    sys.path.insert(0, str(EXP2_DIR))
if str(EXP5A_DIR) not in sys.path:
    sys.path.insert(0, str(EXP5A_DIR))
import extract_dataset as exp5a_extract  # noqa: E402
import trace_runner as exp2_runner  # noqa: E402


# 12 diverse REAL recorded high-CPU calls from the 537 traces (6 BCB + 6 SWE across distinct repos/patterns)
REAL_3C_CALLS: list[dict[str, str]] = [
    {"id": "real_bcb_99", "instance_id": "BigCodeBench/99", "tool_prefix": "call_00_ET_WOh", "family": "real_bcb", "label": "BCB/99 (matplotlib+scipy)"},
    {"id": "real_bcb_726", "instance_id": "BigCodeBench/726", "tool_prefix": "call_00_4u1icB", "family": "real_bcb", "label": "BCB/726 (双check.py)"},
    {"id": "real_bcb_623", "instance_id": "BigCodeBench/623", "tool_prefix": "call_00_rMRv0F", "family": "real_bcb", "label": "BCB/623 (sklearn+plt)"},
    {"id": "real_bcb_880", "instance_id": "BigCodeBench/880", "tool_prefix": "call_00_ET_Kcr", "family": "real_bcb", "label": "BCB/880 (KMeans)"},
    {"id": "real_bcb_926", "instance_id": "BigCodeBench/926", "tool_prefix": "call_00_ET_0Aj", "family": "real_bcb", "label": "BCB/926 (pandas+sqlite)"},
    {"id": "real_bcb_57", "instance_id": "BigCodeBench/57", "tool_prefix": "call_00_ET_x4m", "family": "real_bcb", "label": "BCB/57 (pandas+corr)"},
    {"id": "real_swe_zarr", "instance_id": "zarr-developers__zarr-python-1447", "tool_prefix": "call_00_CxOiP9", "family": "real_swe", "label": "SWE/zarr (pytest)"},
    {"id": "real_swe_dask", "instance_id": "dask__dask-10380", "tool_prefix": "call_00_ET_Hew", "family": "real_swe", "label": "SWE/dask (pytest)"},
    {"id": "real_swe_sqllin", "instance_id": "reata__sqllineage-90", "tool_prefix": "call_00_VDBOa5", "family": "real_swe", "label": "SWE/sqllineage (pytest)"},
    {"id": "real_swe_pydicom", "instance_id": "pydicom__pydicom-1562", "tool_prefix": "call_00_9refvu", "family": "real_swe", "label": "SWE/pydicom (pytest)"},
    {"id": "real_swe_pint", "instance_id": "hgrecco__pint-1113", "tool_prefix": "call_00_LNRaAM", "family": "real_swe", "label": "SWE/pint (pytest长测)"},
    {"id": "real_swe_nx", "instance_id": "networkx__networkx-2386", "tool_prefix": "call_01_GL5gTI", "family": "real_swe", "label": "SWE/networkx (python脚本)"},
]

# 4 explicitly separated controlled parallel/serial reference workloads (same hardware & cgroup boundary)
CONTROLLED_3C_CALLS: list[dict[str, str]] = [
    {
        "id": "ctrl_numpy_gemm",
        "family": "ctrl_parallel",
        "label": "对照: NumPy BLAS大矩阵",
        "code": (
            "import numpy as np; rng=np.random.default_rng(42); "
            "A=rng.standard_normal((2200,2200)); B=rng.standard_normal((2200,2200)); "
            "C=A@B; C=C@A; assert C.shape==(2200,2200)"
        ),
    },
    {
        "id": "ctrl_sklearn_rf",
        "family": "ctrl_parallel",
        "label": "对照: Sklearn随机森林(n_jobs)",
        "code": (
            "from sklearn.datasets import make_classification; "
            "from sklearn.ensemble import RandomForestClassifier; "
            "X,y=make_classification(n_samples=16000,n_features=20,random_state=42); "
            "m=RandomForestClassifier(n_estimators=80,n_jobs=-1,random_state=42).fit(X,y); "
            "assert len(m.estimators_)==80"
        ),
    },
    {
        "id": "ctrl_mp_workers",
        "family": "ctrl_parallel",
        "label": "对照: 多进程并行工作池(8w)",
        "code": (
            "import concurrent.futures, math\n"
            "def work(s): return sum(math.isqrt(i*i+s) for i in range(1, 3200000))\n"
            "with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:\n"
            "    res=list(ex.map(work, range(8)))\n"
            "assert len(res)==8"
        ),
    },
    {
        "id": "ctrl_serial_py",
        "family": "ctrl_serial",
        "label": "对照: 纯单线程Python计算",
        "code": (
            "import math\n"
            "s=sum(math.isqrt(i*i+7) for i in range(1, 9000000))\n"
            "assert s>0"
        ),
    },
]

# Real SWE light calls (<0.25s) for Sub-Experiment 3b (HOL blocking)
REAL_LIGHT_CALLS: list[dict[str, str]] = [
    {"id": "light_uni_ls", "instance_id": "jbradberry__universe-31", "tool_prefix": "call_00_urvepGV"},
    {"id": "light_uni_git", "instance_id": "jbradberry__universe-31", "tool_prefix": "call_00_9uc1uYw"},
    {"id": "light_np_git", "instance_id": "numpy__numpydoc-101", "tool_prefix": "call_00_P8Bpxxf"},
    {"id": "light_np_grep", "instance_id": "numpy__numpydoc-101", "tool_prefix": "call_01_G9VCZfJ"},
    {"id": "light_np_ls", "instance_id": "numpy__numpydoc-101", "tool_prefix": "call_00_WBQ31ZL"},
    {"id": "light_edk_grep", "instance_id": "tianocore__edk2-pytool-library-372", "tool_prefix": "call_01_Sg8cYYX"},
    {"id": "light_edk_git", "instance_id": "tianocore__edk2-pytool-library-372", "tool_prefix": "call_00_p330I4o"},
    {"id": "light_api_git", "instance_id": "marshmallow-code__apispec-539", "tool_prefix": "call_00_78mpAJC"},
    {"id": "light_nx_sed", "instance_id": "networkx__networkx-2386", "tool_prefix": "call_01_BQre38D"},
    {"id": "light_nx_diff", "instance_id": "networkx__networkx-2386", "tool_prefix": "call_00_xyHTWPJ"},
]


def classify_preexec_heavy(tool_name: str, tool_input: dict[str, Any] | None) -> bool:
    """Strictly pre-execution light/heavy classifier matching Exp 5a's zero-training T1 rule."""
    cmd = str((tool_input or {}).get("command") or "")
    cls = exp5a_extract.classify_command(tool_name, cmd)
    return cls in ("test_runner", "python_exec")


def apply_thread_cap(env: dict[str, str], max_threads: int | None) -> dict[str, str]:
    out = dict(env)
    for k in THREAD_CAP_ENV_KEYS:
        out.pop(k, None)
    if max_threads is not None:
        val = str(max_threads)
        for k in THREAD_CAP_ENV_KEYS:
            out[k] = val
    return out


@dataclass
class PreparedCall:
    call_id: str
    family: str  # "real_bcb", "real_swe", "ctrl_parallel", "ctrl_serial", "real_light"
    label: str
    kind: str  # "real" or "controlled"
    ws: Path
    env: dict[str, str]
    argv: list[str]  # command to exec inside cgroup (after enter_cgroup.py <cg> <cwd>)
    tool_name: str
    tool_input: dict[str, Any]
    predicted_heavy: bool
    expected_failed: bool = False


def load_corpus_index(corpus_path: Path = DEFAULT_CORPUS) -> dict[str, dict[str, Any]]:
    data = json.loads(corpus_path.read_text(encoding="utf-8"))
    tasks = data["tasks"] if isinstance(data, dict) else data
    return {t["instance_id"]: t for t in tasks}


def prepare_real_call(
    item: dict[str, str],
    corpus_index: dict[str, dict[str, Any]],
    work_root: Path,
    setup_cgroup: Path,
) -> PreparedCall:
    """Reconstruct exact pre-call workspace state (applying prior Write/Edit steps) without touching source corpus."""
    iid = item["instance_id"]
    tprefix = item["tool_prefix"]
    spec = exp2_runner.extract_task_spec(corpus_index[iid], sys.executable)
    ws, _tmp, env = exp2_runner.stage_workspace(spec, work_root, qa_service_url=None)

    target_step = None
    for st in spec.steps:
        if st.kind == "tool" and st.tool_use_id.startswith(tprefix):
            target_step = st
            break
        if st.kind == "tool" and st.tool_name in ("Write", "Edit"):
            exp2_runner.run_tool_step(st, ws, env, setup_cgroup, spec.original_workspace)

    if target_step is None:
        raise RuntimeError(f"Tool call {tprefix} not found in task {iid}")

    remapped_input = exp2_runner.remap_paths(target_step.tool_input or {}, spec.original_workspace, str(ws))
    cmd_str = str(remapped_input.get("command") or "")
    argv = ["/bin/bash", "--noprofile", "--norc", "-c", cmd_str]
    pred_heavy = classify_preexec_heavy(target_step.tool_name, remapped_input)

    return PreparedCall(
        call_id=item["id"],
        family=item.get("family", "real_light"),
        label=item.get("label", item["id"]),
        kind="real",
        ws=ws,
        env=env,
        argv=argv,
        tool_name=target_step.tool_name,
        tool_input=remapped_input,
        predicted_heavy=pred_heavy,
        expected_failed=target_step.expected_failed,
    )


def prepare_controlled_call(item: dict[str, str], work_root: Path) -> PreparedCall:
    ws = work_root / "workspace"
    tmp = work_root / "tmp"
    ws.mkdir(parents=True, exist_ok=True)
    tmp.mkdir(parents=True, exist_ok=True)
    env = {
        "PATH": f"{Path(BCB_PYTHON).parent}:/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "HOME": str(tmp),
        "TMPDIR": str(tmp),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONUNBUFFERED": "1",
    }
    argv = [BCB_PYTHON, "-c", item["code"]]
    return PreparedCall(
        call_id=item["id"],
        family=item["family"],
        label=item["label"],
        kind="controlled",
        ws=ws,
        env=env,
        argv=argv,
        tool_name="Bash",
        tool_input={"command": f"python -c <{item['id']}>"},
        predicted_heavy=True,
    )


def exec_prepared_call(
    call: PreparedCall,
    cgroup_dir: Path,
    max_threads: int | None = None,
    timeout_s: float = 90.0,
) -> dict[str, Any]:
    """Run one prepared call inside target cgroup_dir, returning exact wall-clock and returncode."""
    run_env = apply_thread_cap(call.env, max_threads)
    t0 = time.monotonic()
    timed_out = False
    err_tail = ""
    try:
        proc = subprocess.run(
            [sys.executable, str(ENTER_CGROUP), str(cgroup_dir), str(call.ws), *call.argv],
            env=run_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
        rc = proc.returncode
        if rc != 0 and not call.expected_failed:
            err_tail = proc.stderr.decode("utf-8", errors="replace")[-240:]
    except subprocess.TimeoutExpired:
        rc = -9
        timed_out = True
        err_tail = f"timeout>{timeout_s}s"
    dt = time.monotonic() - t0
    return {
        "wall_s": dt,
        "returncode": rc,
        "timed_out": timed_out,
        "ok": (not timed_out) and (rc == 0 or call.expected_failed),
        "error": err_tail,
    }


def generate_3b_arrival_schedule(
    n_light: int = 40,
    n_heavy: int = 10,
    window_s: float = 12.0,
    seed: int = 20261123,
) -> list[dict[str, Any]]:
    """Generate deterministic mixed arrival schedule (80% real light + 20% real heavy over window_s)."""
    rng = random.Random(seed)
    events: list[dict[str, Any]] = []
    # Heavy calls arrive in realistic waves across [0.0, 0.72 * window_s] so they overlap steady light traffic
    heavy_times = sorted(rng.uniform(0.0, window_s * 0.72) for _ in range(n_heavy))
    # Guarantee an early burst of 2 heavy calls near t=0.05s so HOL behavior is deterministic across seeds
    if n_heavy >= 2:
        heavy_times[0] = 0.05
        heavy_times[1] = 0.12
    for idx, t in enumerate(heavy_times):
        events.append({"seq": -1, "arrival_s": round(t, 4), "true_class": "heavy", "pool_idx": idx})

    # Light calls arrive steadily across [0.15, window_s]
    light_times = sorted(rng.uniform(0.15, window_s) for _ in range(n_light))
    for idx, t in enumerate(light_times):
        events.append({"seq": -1, "arrival_s": round(t, 4), "true_class": "light", "pool_idx": idx})

    events.sort(key=lambda e: (e["arrival_s"], 0 if e["true_class"] == "heavy" else 1))
    for seq, ev in enumerate(events):
        ev["seq"] = seq
    return events
