"""Cross-ecosystem real tool workloads for Experiment 6 (16-physical-core generality & oversubscription).

Covers 6 distinct tool ecosystems with zero network calls:
  1. Python (real 537-trace Claude Code heavy calls: BigCodeBench/726 & SWE/zarr)
  2. Node.js v20 (`node --test` multi-process worker pool)
  3. Go 1.26 (`go test -count=1 ./...` multi-package parallel compiler + test runner)
  4. C++17 (`ninja` + `g++ -O2` multi-process parallel build)
  5. Rust 1.96 (`cargo build --workspace` multi-crate parallel compiler + LLVM codegen)
  6. General Utility (`zstd -T0` multi-threaded compression on realistic mixed text/JSON corpus)
"""
from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable


HERE = Path(__file__).resolve().parent
EXP2_DIR = HERE.parent / "exp2_static_drift"
EXP3_DIR = HERE.parent / "exp3_micro_contention"
ENTER_CGROUP = EXP2_DIR / "enter_cgroup.py"

if str(EXP3_DIR) not in sys.path:
    sys.path.append(str(EXP3_DIR))
import workloads as exp3_wl  # noqa: E402


NODE_BIN = shutil.which("node") or "/home/wxt/.nvm/versions/node/v20.20.2/bin/node"
GO_BIN = shutil.which("go") or "/home/wxt/.local/go/bin/go"
CARGO_BIN = shutil.which("cargo") or "/home/wxt/.cargo/bin/cargo"
GXX_BIN = shutil.which("g++") or "/usr/bin/g++"
NINJA_BIN = shutil.which("ninja") or "/home/wxt/.local/bin/ninja"
ZSTD_BIN = shutil.which("zstd") or "/home/wxt/miniconda3/bin/zstd"

THREAD_ENV_KEYS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@dataclass
class EcoWorkload:
    wid: str
    ecosystem: str
    label: str
    scaling_class: str  # "low_parallel_oversub" or "true_parallel"
    ws: Path
    env: dict[str, str]
    build_cmd: Callable[[int | None], tuple[list[str], dict[str, str]]]
    pre_run_clean: Callable[[], None] = field(default=lambda: None)


def _base_env() -> dict[str, str]:
    env = dict(os.environ)
    extra_paths = [
        str(Path(NODE_BIN).parent),
        str(Path(GO_BIN).parent),
        str(Path(CARGO_BIN).parent),
        str(Path(NINJA_BIN).parent),
        str(Path(ZSTD_BIN).parent),
    ]
    env["PATH"] = ":".join(extra_paths) + ":" + env.get("PATH", "")
    for k in THREAD_ENV_KEYS + ("GOMAXPROCS", "CARGO_BUILD_JOBS", "RAYON_NUM_THREADS", "UV_THREADPOOL_SIZE"):
        env.pop(k, None)
    return env


def stage_python_real(
    wid: str,
    real_id: str,
    label: str,
    corpus_index: dict[str, dict[str, Any]],
    staging_dir: Path,
    setup_cgroup: Path,
) -> EcoWorkload:
    spec_map = {x["id"]: x for x in exp3_wl.REAL_3C_CALLS}
    pcall = exp3_wl.prepare_real_call(spec_map[real_id], corpus_index, staging_dir, setup_cgroup)

    def _build(p: int | None) -> tuple[list[str], dict[str, str]]:
        e = exp3_wl.apply_thread_cap(pcall.env, p)
        return list(pcall.argv), e

    return EcoWorkload(
        wid=wid,
        ecosystem="Python",
        label=label,
        scaling_class="low_parallel_oversub",
        ws=pcall.ws,
        env=pcall.env,
        build_cmd=_build,
    )


def stage_node_test_suite(ws: Path, n_files: int = 24, rounds: int = 18000) -> EcoWorkload:
    """Real Node.js v20 `node --test` suite with 24 independent test files (crypto + JSON + regex)."""
    ws.mkdir(parents=True, exist_ok=True)
    tests_dir = ws / "tests"
    tests_dir.mkdir(exist_ok=True)
    test_files: list[str] = []
    for i in range(n_files):
        fp = tests_dir / f"suite_{i:02d}.test.mjs"
        fp.write_text(
            f"""import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';

test('suite {i:02d}: crypto digest and JSON transform', () => {{
  let acc = 'seed-{i:02d}';
  for (let r = 0; r < {rounds}; r++) {{
    acc = crypto.createHash('sha256').update(acc).digest('hex');
  }}
  const payload = Array.from({{ length: 240 }}, (_, k) => ({{
    id: k + {i} * 1000,
    tag: acc.slice(0, 16),
    score: (k * 37 + {i}) % 997,
  }}));
  const raw = JSON.stringify(payload);
  const parsed = JSON.parse(raw);
  assert.equal(parsed.length, 240);
  assert.equal(acc.length, 64);
}});
""",
            encoding="utf-8",
        )
        test_files.append(f"tests/suite_{i:02d}.test.mjs")

    base_env = _base_env()

    def _build(p: int | None) -> tuple[list[str], dict[str, str]]:
        e = dict(base_env)
        if p is None:
            cmd = [NODE_BIN, "--test", *test_files]
        else:
            e["UV_THREADPOOL_SIZE"] = str(p)
            cmd = [NODE_BIN, "--test", f"--test-concurrency={p}", *test_files]
        return cmd, e

    return EcoWorkload(
        wid="node_test",
        ecosystem="Node.js",
        label="Node.js (`node --test` 24文件)",
        scaling_class="true_parallel",
        ws=ws,
        env=base_env,
        build_cmd=_build,
    )


def stage_go_test_module(ws: Path, n_pkgs: int = 16, iters: int = 160000) -> EcoWorkload:
    """Real Go 1.26 multi-package module (`go test -count=1 ./...`) using stdlib only."""
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "go.mod").write_text("module exp6bench\n\ngo 1.22\n", encoding="utf-8")
    gocache = ws / ".gocache"
    gocache.mkdir(exist_ok=True)
    for i in range(n_pkgs):
        pkg_dir = ws / f"pkg{i:02d}"
        pkg_dir.mkdir(exist_ok=True)
        (pkg_dir / "lib.go").write_text(
            f"""package pkg{i:02d}

import (
\t"crypto/sha256"
\t"encoding/hex"
\t"encoding/json"
\t"sort"
)

type Item struct {{
\tID    int    `json:"id"`
\tToken string `json:"token"`
\tVal   int    `json:"val"`
}}

func Compute(seed string, n int) string {{
\tbuf := []byte(seed)
\tfor k := 0; k < n; k++ {{
\t\tsum := sha256.Sum256(buf)
\t\tbuf = sum[:]
\t}}
\titems := make([]Item, 128)
\tfor j := range items {{
\t\titems[j] = Item{{ID: j, Token: hex.EncodeToString(buf[:8]), Val: (j*31 + {i}) % 251}}
\t}}
\tsort.Slice(items, func(a, b int) bool {{ return items[a].Val < items[b].Val }})
\traw, _ := json.Marshal(items)
\tfinal := sha256.Sum256(raw)
\treturn hex.EncodeToString(final[:])
}}
""",
            encoding="utf-8",
        )
        (pkg_dir / "lib_test.go").write_text(
            f"""package pkg{i:02d}

import "testing"

func TestCompute(t *testing.T) {{
\tout := Compute("go-seed-{i:02d}", {iters})
\tif len(out) != 64 {{
\t\tt.Fatalf("unexpected len: %d", len(out))
\t}}
}}
""",
            encoding="utf-8",
        )

    base_env = _base_env()
    # Keep Go's shared stdlib cache intact for fast startup, use -count=1 to force full execution every trial
    base_env["GOCACHE"] = str(gocache)

    def _build(p: int | None) -> tuple[list[str], dict[str, str]]:
        e = dict(base_env)
        if p is None:
            cmd = [GO_BIN, "test", "-count=1", "./..."]
        else:
            e["GOMAXPROCS"] = str(p)
            cmd = [GO_BIN, "test", "-count=1", f"-p={p}", f"-parallel={p}", "./..."]
        return cmd, e

    return EcoWorkload(
        wid="go_test",
        ecosystem="Go",
        label="Go (`go test ./...` 16包)",
        scaling_class="true_parallel",
        ws=ws,
        env=base_env,
        build_cmd=_build,
    )


def stage_cpp_ninja_build(ws: Path, n_units: int = 24) -> EcoWorkload:
    """Real C++17 `ninja` + `g++ -O2` build of 24 template/STL-heavy translation units."""
    ws.mkdir(parents=True, exist_ok=True)
    src_dir = ws / "src"
    obj_dir = ws / "obj"
    src_dir.mkdir(exist_ok=True)
    obj_dir.mkdir(exist_ok=True)

    ninja_lines = [
        "rule cxx",
        f"  command = {GXX_BIN} -std=c++17 -O2 -c $in -o $out",
        "  description = CXX $out",
        "",
    ]
    objs: list[str] = []
    for i in range(n_units):
        src = src_dir / f"unit_{i:02d}.cpp"
        src.write_text(
            f"""#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace mod_{i:02d} {{

template <typename T, int N>
T poly_eval(const std::array<T, N>& coeffs, T x) {{
    T acc = T(0);
    for (int k = N - 1; k >= 0; --k) acc = acc * x + coeffs[k];
    return acc;
}}

template <int K>
double run_stage(int n) {{
    std::vector<double> xs(n);
    std::iota(xs.begin(), xs.end(), 1.0 + {i});
    std::array<double, K> coeffs;
    for (int j = 0; j < K; ++j) coeffs[j] = 0.01 * (j + 1 + {i});
    double total = 0.0;
    for (double v : xs) total += poly_eval<double, K>(coeffs, std::sin(v));
    std::sort(xs.begin(), xs.end(), [](double a, double b) {{ return a > b; }});
    return total + xs.front();
}}

uint64_t entry_{i:02d}(int n) {{
    std::map<std::string, double> m;
    std::unordered_map<int, std::vector<double>> um;
    m["a"] = run_stage<4>(n);
    m["b"] = run_stage<6>(n);
    m["c"] = run_stage<8>(n);
    m["d"] = run_stage<10>(n);
    for (int k = 0; k < 8; ++k) um[k] = {{m["a"], m["b"], m["c"], m["d"]}};
    return static_cast<uint64_t>(std::abs(m["a"] + m["b"] + m["c"] + m["d"]) * 1000.0) + um.size();
}}

}} // namespace mod_{i:02d}
""",
            encoding="utf-8",
        )
        obj = f"obj/unit_{i:02d}.o"
        objs.append(obj)
        ninja_lines.append(f"build {obj}: cxx src/unit_{i:02d}.cpp")

    ninja_lines.append(f"build all: phony {' '.join(objs)}")
    ninja_lines.append("default all")
    (ws / "build.ninja").write_text("\n".join(ninja_lines) + "\n", encoding="utf-8")

    base_env = _base_env()

    def _clean() -> None:
        if obj_dir.exists():
            shutil.rmtree(obj_dir)
        obj_dir.mkdir(exist_ok=True)
        for stale in (".ninja_log", ".ninja_deps"):
            fp = ws / stale
            if fp.exists():
                fp.unlink()

    def _build(p: int | None) -> tuple[list[str], dict[str, str]]:
        e = dict(base_env)
        if p is None:
            cmd = [NINJA_BIN]
        else:
            cmd = [NINJA_BIN, f"-j{p}"]
        return cmd, e

    return EcoWorkload(
        wid="cpp_ninja",
        ecosystem="C++",
        label="C++ (`ninja` + `g++ -O2` 24单元)",
        scaling_class="true_parallel",
        ws=ws,
        env=base_env,
        build_cmd=_build,
        pre_run_clean=_clean,
    )


def stage_rust_cargo_build(ws: Path, n_crates: int = 16) -> EcoWorkload:
    """Real Rust 1.96 `cargo build --workspace` across 16 pure-std crates (zero network)."""
    ws.mkdir(parents=True, exist_ok=True)
    members = [f'"crates/c{i:02d}"' for i in range(n_crates)]
    (ws / "Cargo.toml").write_text(
        f"[workspace]\nresolver = \"2\"\nmembers = [{', '.join(members)}]\n",
        encoding="utf-8",
    )
    target_dir = ws / "target"
    for i in range(n_crates):
        cdir = ws / "crates" / f"c{i:02d}"
        (cdir / "src").mkdir(parents=True, exist_ok=True)
        (cdir / "Cargo.toml").write_text(
            f'[package]\nname = "c{i:02d}"\nversion = "0.1.0"\nedition = "2021"\n',
            encoding="utf-8",
        )
        # Non-trivial generic + std collections code so rustc + LLVM codegen does real compilation work
        fns = []
        for k in range(10):
            fns.append(
                f"""pub fn stage_{k}<T: Copy + Ord + std::fmt::Debug>(mut xs: Vec<T>, tag: &str) -> (usize, String) {{
    xs.sort();
    xs.dedup();
    let mut map: std::collections::BTreeMap<usize, String> = std::collections::BTreeMap::new();
    for (idx, item) in xs.iter().enumerate() {{
        map.insert(idx + {i + k}, format!("{{}}-{{:?}}", tag, item));
    }}
    let joined = map.values().cloned().collect::<Vec<_>>().join(",");
    (map.len(), joined)
}}"""
            )
        (cdir / "src" / "lib.rs").write_text(
            "\n".join(fns)
            + f"""
pub fn dispatch_{i:02d}(n: usize) -> usize {{
    let a: Vec<u64> = (0..n as u64).map(|x| x.wrapping_mul(6364136223846793005).wrapping_add({i})).collect();
    let b: Vec<i64> = (0..n as i64).map(|x| x * 17 - {i}).collect();
    let mut acc = 0usize;
    acc += stage_0(a.clone(), "s0").0;
    acc += stage_1(b.clone(), "s1").0;
    acc += stage_2(a.clone(), "s2").0;
    acc += stage_3(b.clone(), "s3").0;
    acc += stage_4(a.clone(), "s4").0;
    acc += stage_5(b.clone(), "s5").0;
    acc += stage_6(a.clone(), "s6").0;
    acc += stage_7(b.clone(), "s7").0;
    acc += stage_8(a, "s8").0;
    acc += stage_9(b, "s9").0;
    acc
}}
""",
            encoding="utf-8",
        )

    base_env = _base_env()
    base_env["CARGO_TARGET_DIR"] = str(target_dir)

    def _clean() -> None:
        if target_dir.exists():
            shutil.rmtree(target_dir)

    def _build(p: int | None) -> tuple[list[str], dict[str, str]]:
        e = dict(base_env)
        if p is None:
            cmd = [CARGO_BIN, "build", "--workspace", "--offline", "--quiet"]
        else:
            e["CARGO_BUILD_JOBS"] = str(p)
            cmd = [CARGO_BIN, "build", "--workspace", "--offline", "--quiet", "-j", str(p)]
        return cmd, e

    return EcoWorkload(
        wid="rust_cargo",
        ecosystem="Rust",
        label="Rust (`cargo build` 16-crate)",
        scaling_class="true_parallel",
        ws=ws,
        env=base_env,
        build_cmd=_build,
        pre_run_clean=_clean,
    )


def stage_zstd_compress(ws: Path, size_mib: int = 32) -> EcoWorkload:
    """Non-coding general utility: `zstd -T0 -12` compressing a realistic non-repeating structured corpus."""
    ws.mkdir(parents=True, exist_ok=True)
    inp = ws / "corpus.jsonl"
    out = ws / "corpus.jsonl.zst"
    # Generate genuinely non-repeating realistic semi-compressible log/JSON payload via fast deterministic PRNG
    # (every 4 KiB block uses fresh pseudo-random hex/words so LZ long-range dedup cannot trivialize compression)
    import random
    rng = random.Random(20261124)
    vocab = [
        "scheduler", "cgroup", "cpuset", "latency", "throughput", "retrieval", "workspace", "subprocess",
        "compiler", "artifact", "telemetry", "pressure", "reclaim", "parallelism", "oversubscribe", "budget",
        "trajectory", "checkpoint", "gradient", "embedding", "tokenizer", "pipeline", "sandbox", "runtime",
        "controller", "throttled", "snapshot", "eviction", "allocator", "profiler", "benchmark", "metrics",
    ]
    target_bytes = size_mib * 1024 * 1024
    with inp.open("wb") as f:
        written = 0
        rec_id = 0
        buf: list[str] = []
        while written < target_bytes:
            w1 = vocab[rng.randrange(len(vocab))]
            w2 = vocab[rng.randrange(len(vocab))]
            w3 = vocab[rng.randrange(len(vocab))]
            tok = f"{rng.getrandbits(64):016x}{rng.getrandbits(64):016x}"
            line = (
                f'{{"id":{rec_id},"ts":{1764000000+rec_id},"op":"{w1}.{w2}","tag":"{w3}",'
                f'"val":{rng.randrange(1000000)},"sig":"{tok}","ok":true}}\n'
            )
            buf.append(line)
            rec_id += 1
            if len(buf) >= 2048:
                raw = "".join(buf).encode("utf-8")
                f.write(raw)
                written += len(raw)
                buf.clear()
        if buf:
            f.write("".join(buf).encode("utf-8"))

    base_env = _base_env()

    def _clean() -> None:
        if out.exists():
            out.unlink()

    def _build(p: int | None) -> tuple[list[str], dict[str, str]]:
        e = dict(base_env)
        tflag = "-T0" if p is None else f"-T{p}"
        cmd = [ZSTD_BIN, tflag, "-B2M", "-12", "-f", "-q", str(inp), "-o", str(out)]
        return cmd, e

    return EcoWorkload(
        wid="util_zstd",
        ecosystem="General CLI",
        label=f"通用工具 (`zstd -T0` {size_mib}MB压缩)",
        scaling_class="true_parallel",
        ws=ws,
        env=base_env,
        build_cmd=_build,
        pre_run_clean=_clean,
    )


def exec_eco_workload(
    wl: EcoWorkload,
    slot_cgroup: Path,
    parallelism: int | None,
    timeout_s: float = 180.0,
) -> dict[str, Any]:
    wl.pre_run_clean()
    cmd, env = wl.build_cmd(parallelism)
    t0 = time.monotonic()
    rc = 0
    err: str | None = None
    try:
        proc = subprocess.run(
            [sys.executable, str(ENTER_CGROUP), str(slot_cgroup), str(wl.ws), *cmd],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=timeout_s,
        )
        rc = proc.returncode
        if rc != 0:
            err = proc.stderr.decode("utf-8", errors="replace")[-300:]
    except subprocess.TimeoutExpired:
        rc = -9
        err = f"timeout>{timeout_s}s"
    except Exception as exc:
        rc = -1
        err = repr(exc)
    return {
        "wall_s": time.monotonic() - t0,
        "ok": rc == 0 and err is None,
        "returncode": rc,
        "error": err,
    }


def probe_cpu_visibility(slot_cgroup: Path, ws: Path) -> dict[str, Any]:
    """Audit what core count each ecosystem runtime reports inside a 16-core cgroup cpuset."""
    env = _base_env()

    def _run_out(argv: list[str]) -> str:
        res = subprocess.run(
            [sys.executable, str(ENTER_CGROUP), str(slot_cgroup), str(ws), *argv],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=20.0,
        )
        return (res.stdout or res.stderr).strip()

    return {
        "nproc": _run_out(["nproc"]),
        "nproc_all": _run_out(["nproc", "--all"]),
        "python_os_cpu_count": _run_out([sys.executable, "-c", "import os; print(os.cpu_count())"]),
        "python_sched_getaffinity": _run_out([sys.executable, "-c", "import os; print(len(os.sched_getaffinity(0)))"]),
        "node_os_cpus_length": _run_out([NODE_BIN, "-e", "console.log(require('os').cpus().length)"]),
        "node_available_parallelism": _run_out([NODE_BIN, "-e", "console.log(require('os').availableParallelism())"]),
    }
