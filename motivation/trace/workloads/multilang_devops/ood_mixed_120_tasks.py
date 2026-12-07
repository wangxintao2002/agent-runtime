#!/usr/bin/env python3
"""120 genuinely out-of-distribution (OOD) cross-ecosystem engineering tasks (24 x 5 new families).

Designed specifically to stress-test generalization and rule out overfitting to the original 5
families (cpp/cmake+ninja, go test, rust cargo, node --test, devops zstd+jq):

  1. py_numpy   (24): Python scientific computing with real OpenBLAS NumPy/SciPy matrix ops & unittest
  2. c_make     (24): Pure C11 + GNU Make + gcc/clang multi-TU builds (zero CMake/Ninja)
  3. data_etl   (24): Multi-stage pigz/xz/tar decompression + Python sqlite3/pandas ETL + awk
  4. blackbox   (24): Unseen custom shell/python scripts (./run_worker.sh, ./stage_check.sh) with
                      zero regex priors — half multi-process heavy, half lightweight single-core
  5. mixed_poly (24): Polyglot C shared library (gcc -shared -fPIC) + Python ctypes + Node CLI script

Every workspace is git-initialized so replay checks verify exact byte-for-byte side effects across
hosts without modifying runtime replay harnesses.
"""
from __future__ import annotations

from collections import Counter
import csv
import gzip
import itertools
import json
import lzma
import math
import os
from pathlib import Path
import random
import re
import sqlite3
import subprocess
import sys
import tarfile
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import record_multilang_devops as recorder


# Prefer system / venv python3 with numpy+scipy+pandas ahead of bare miniconda3.
OOD_TOOL_DIRS = [
    "/home/wxt/agentos-next/.bin",
    "/home/wxt/.local/bin",
    "/home/wxt/.nvm/versions/node/v20.20.2/bin",
    "/home/wxt/multi-agent/.venv-gaia/bin",
    "/usr/local/bin",
    "/usr/bin",
    "/bin",
]


def _ood_base_path() -> str:
    return ":".join(d for d in OOD_TOOL_DIRS if os.path.isdir(d))


def _git_init_commit(ws: Path) -> None:
    recorder._git_init_commit(ws)


VECTORS: list[list[int]] = [
    [],
    [5],
    [1, 1, 1, 2, 2, 3],
    [-3, -1, 0, 2, 4, -2, 5],
    [4, 2, 5, 1, 6, 3, 2, 7],
    [0, -4, 3, 3, -1, 0, 8, -2],
    [9, 7, 5, 3, 1, 2, 4, 6],
    [-2, -2, -5, -1, 0, 1, 1, 1],
]


# ---------------------------------------------------------------------------
# Family 1: py_numpy (24) — Python + real OpenBLAS NumPy/SciPy matrix compute
# ---------------------------------------------------------------------------

PY_NUMPY_CASES: list[tuple[str, str, str]] = [
    ("frobenius_clip", "Clip entries of matrix A to [-bound, bound], then return the Frobenius norm rounded to 4 decimals.",
     "clipped = np.clip(A, -bound, bound)\n    return round(float(np.linalg.norm(clipped, 'fro')), 4)"),
    ("trace_gram", "Return trace(A.T @ A) / A.shape[0] rounded to 4 decimals.",
     "g = A.T @ A\n    return round(float(np.trace(g) / A.shape[0]), 4)"),
    ("spectral_gap", "Compute singular values of A via np.linalg.svd(A, compute_uv=False) and return (s[0] - s[1]) rounded to 4 decimals.",
     "s = np.linalg.svd(A, compute_uv=False)\n    return round(float(s[0] - s[1]), 4)"),
    ("ridge_solve_norm", "Solve (A.T @ A + alpha * I) x = A.T @ b via scipy.linalg.solve and return ||x||_2 rounded to 4 decimals.",
     "n = A.shape[1]\n    lhs = A.T @ A + alpha * np.eye(n)\n    x = scipy.linalg.solve(lhs, A.T @ b, assume_a='pos')\n    return round(float(np.linalg.norm(x)), 4)"),
    ("row_zscore_max", "Z-score normalize each row of A (ddof=0, guard std==0 with 1.0) and return the max entry rounded to 4 decimals.",
     "mu = A.mean(axis=1, keepdims=True)\n    sd = A.std(axis=1, keepdims=True)\n    sd = np.where(sd == 0.0, 1.0, sd)\n    return round(float(np.max((A - mu) / sd)), 4)"),
    ("diag_dominance", "Return the count of rows in B = A.T @ A + alpha * I where |B[i,i]| > sum_{j!=i} |B[i,j]|.",
     "B = A.T @ A + alpha * np.eye(A.shape[1])\n    d = np.abs(np.diag(B))\n    off = np.sum(np.abs(B), axis=1) - d\n    return int(np.sum(d > off))"),
    ("power_iter_val", "Compute the largest eigenvalue of symmetric M = (A + A.T)/2 via np.linalg.eigvalsh and return rounded to 4 decimals.",
     "M = 0.5 * (A + A.T)\n    vals = np.linalg.eigvalsh(M)\n    return round(float(vals[-1]), 4)"),
    ("fft_energy_ratio", "Compute 1D rfft along axis=1 of A; return fraction of total squared magnitude in the first half of bins rounded to 4 decimals.",
     "F = np.abs(np.fft.rfft(A, axis=1)) ** 2\n    half = max(1, F.shape[1] // 2)\n    return round(float(np.sum(F[:, :half]) / np.sum(F)), 4)"),
    ("cosine_sim_mean", "Compute pairwise cosine similarity between consecutive rows of A and return their mean rounded to 4 decimals.",
     "nrm = np.linalg.norm(A, axis=1)\n    dots = np.sum(A[:-1] * A[1:], axis=1)\n    sims = dots / np.maximum(1e-12, nrm[:-1] * nrm[1:])\n    return round(float(np.mean(sims)), 4)"),
    ("l1_col_max", "Return the maximum L1 norm across columns of A @ A.T rounded to 4 decimals.",
     "M = A @ A.T\n    return round(float(np.max(np.sum(np.abs(M), axis=0))), 4)"),
    ("qr_diag_prod_log", "Compute Q, R = np.linalg.qr(A) and return sum(log(|diag(R)| + 1e-6)) rounded to 4 decimals.",
     "_, R = np.linalg.qr(A)\n    return round(float(np.sum(np.log(np.abs(np.diag(R)) + 1e-6))), 4)"),
    ("softmax_entropy", "Apply numerically stable row-wise softmax to A and return mean Shannon entropy (natural log) rounded to 4 decimals.",
     "shifted = A - np.max(A, axis=1, keepdims=True)\n    ex = np.exp(shifted)\n    p = ex / np.sum(ex, axis=1, keepdims=True)\n    ent = -np.sum(p * np.log(np.maximum(p, 1e-15)), axis=1)\n    return round(float(np.mean(ent)), 4)"),
    ("trimmed_col_mean", "Sort each column of A, drop bottom 10% and top 10% rows, return overall mean rounded to 4 decimals.",
     "s = np.sort(A, axis=0)\n    k = max(1, s.shape[0] // 10)\n    return round(float(np.mean(s[k:-k, :])), 4)"),
    ("cholesky_trace", "Compute lower Cholesky L of M = A.T @ A + alpha * I via scipy.linalg.cholesky(M, lower=True) and return trace(L) rounded to 4 decimals.",
     "M = A.T @ A + alpha * np.eye(A.shape[1])\n    L = scipy.linalg.cholesky(M, lower=True)\n    return round(float(np.trace(L)), 4)"),
    ("cond_log10", "Compute singular values s of A and return log10(s[0] / max(s[-1], 1e-9)) rounded to 4 decimals.",
     "s = np.linalg.svd(A, compute_uv=False)\n    return round(float(math.log10(s[0] / max(s[-1], 1e-9))), 4)"),
    ("gram_offdiag_rms", "Compute RMS of strictly off-diagonal entries of (A.T @ A) / A.shape[0] rounded to 4 decimals.",
     "G = (A.T @ A) / A.shape[0]\n    mask = ~np.eye(G.shape[0], dtype=bool)\n    return round(float(np.sqrt(np.mean(G[mask] ** 2))), 4)"),
    ("band_energy", "For symmetric M = A.T @ A, return sum(|M[i,j]| for |i-j| <= 2) / sum(|M|) rounded to 4 decimals.",
     "M = np.abs(A.T @ A)\n    idx = np.arange(M.shape[0])\n    mask = np.abs(idx[:, None] - idx[None, :]) <= 2\n    return round(float(np.sum(M[mask]) / np.sum(M)), 4)"),
    ("proj_residual", "Solve least squares min ||A x - b||_2 via np.linalg.lstsq(A, b, rcond=None) and return ||A x - b||_2 rounded to 4 decimals.",
     "x, *_ = np.linalg.lstsq(A, b, rcond=None)\n    return round(float(np.linalg.norm(A @ x - b)), 4)"),
    ("skew_norm", "Compute Frobenius norm of skew-symmetric part (A - A.T) / 2 rounded to 4 decimals.",
     "S = 0.5 * (A - A.T)\n    return round(float(np.linalg.norm(S, 'fro')), 4)"),
    ("top_k_energy", "Compute singular values s of A and return sum(s[:5]**2) / sum(s**2) rounded to 4 decimals.",
     "s2 = np.linalg.svd(A, compute_uv=False) ** 2\n    return round(float(np.sum(s2[:5]) / np.sum(s2)), 4)"),
    ("cov_trace_ratio", "Center columns of A, form C = (Ac.T @ Ac) / Ac.shape[0], return max(diag(C)) / mean(diag(C)) rounded to 4 decimals.",
     "Ac = A - np.mean(A, axis=0, keepdims=True)\n    d = np.mean(Ac ** 2, axis=0)\n    return round(float(np.max(d) / np.mean(d)), 4)"),
    ("block_matmul_sum", "Compute M = (A @ A.T) @ A and return float(np.mean(np.abs(M))) rounded to 4 decimals.",
     "M = (A @ A.T) @ A\n    return round(float(np.mean(np.abs(M))), 4)"),
    ("median_abs_dev", "Return median(|A - median(A)|) across all entries of A rounded to 4 decimals.",
     "med = np.median(A)\n    return round(float(np.median(np.abs(A - med))), 4)"),
    ("sym_eigh_spread", "Compute eigenvalues of M = 0.5*(A + A.T) via scipy.linalg.eigvalsh and return (vals[-1] - vals[0]) rounded to 4 decimals.",
     "M = 0.5 * (A + A.T)\n    vals = scipy.linalg.eigvalsh(M)\n    return round(float(vals[-1] - vals[0]), 4)"),
]


def _task_index(tid: str) -> int:
    m = re.search(r"_(\d+)_", tid)
    assert m is not None, f"Missing numeric index in {tid}"
    return int(m.group(1))


def stage_py_numpy(ws: Path, tid: str) -> tuple[str, str]:
    idx = _task_index(tid)
    name, desc, sol_body = PY_NUMPY_CASES[idx]
    mat_n = 1050 + (idx % 5) * 100  # 1050..1450 square float64 matrices -> real 1-2.5s OpenBLAS compute & RAM
    seed = 4100 + idx * 17
    (ws / "solver.py").write_text(
        "import math\nimport numpy as np\nimport scipy.linalg\n\n"
        f"def compute_metric(A: np.ndarray, b: np.ndarray, alpha: float = 1.5, bound: float = 1.25):\n"
        f"    \"\"\"{desc}\"\"\"\n"
        f"    # BUG: placeholder returns 0.0\n"
        f"    return 0.0\n",
        encoding="utf-8",
    )
    # Compute reference answers deterministically using local numpy/scipy during staging
    import numpy as np
    import scipy.linalg
    ns: dict[str, Any] = {"np": np, "scipy": scipy, "math": math}
    exec(
        f"def _ref(A, b, alpha=1.5, bound=1.25):\n    {sol_body}\n",
        ns,
    )
    ref_fn = ns["_ref"]
    rng_small = np.random.default_rng(seed)
    A_s = rng_small.standard_normal((48, 48))
    b_s = rng_small.standard_normal(48)
    ans_small = ref_fn(A_s, b_s, 1.5, 1.25)

    rng_big = np.random.default_rng(seed + 1)
    A_b = rng_big.standard_normal((mat_n, mat_n))
    b_b = rng_big.standard_normal(mat_n)
    ans_big = ref_fn(A_b, b_b, 2.0, 1.0)

    (ws / "test_solver.py").write_text(
        "import unittest\nimport numpy as np\nfrom solver import compute_metric\n\n"
        "class TestSolver(unittest.TestCase):\n"
        "    def test_small(self):\n"
        f"        rng = np.random.default_rng({seed})\n"
        "        A = rng.standard_normal((48, 48))\n"
        "        b = rng.standard_normal(48)\n"
        f"        got = compute_metric(A, b, alpha=1.5, bound=1.25)\n"
        + (f"        self.assertEqual(got, {ans_small})\n" if isinstance(ans_small, int)
           else f"        self.assertAlmostEqual(got, {ans_small}, places=2)\n")
        + "    def test_dense_matrix(self):\n"
        f"        rng = np.random.default_rng({seed + 1})\n"
        f"        A = rng.standard_normal(({mat_n}, {mat_n}))\n"
        f"        b = rng.standard_normal({mat_n})\n"
        "        # Dense BLAS passes exercise real OpenBLAS multi-threading & working memory\n"
        "        M = A @ A.T\n"
        "        _ = np.linalg.eigvalsh(0.5 * (M + M.T))\n"
        "        _ = M @ A\n"
        f"        got = compute_metric(A, b, alpha=2.0, bound=1.0)\n"
        + (f"        self.assertEqual(got, {ans_big})\n" if isinstance(ans_big, int)
           else f"        self.assertAlmostEqual(got, {ans_big}, places=2)\n")
        + "\nif __name__ == '__main__':\n    unittest.main()\n",
        encoding="utf-8",
    )
    _git_init_commit(ws)
    prompt = (
        f"Fix `compute_metric` in `solver.py` so it implements: {desc} "
        "Run `python3 -m unittest test_solver.py -v` before and after your fix to confirm all tests pass. "
        "Only edit `solver.py`."
    )
    return prompt, "py_numpy"


# ---------------------------------------------------------------------------
# Family 2: c_make (24) — Pure C11 + GNU Make + gcc/clang (ZERO CMake/Ninja)
# ---------------------------------------------------------------------------

C_MAKE_CASES: list[tuple[str, str, Any]] = [
    ("peak_count", "Count strict local maxima (v[i-1] < v[i] > v[i+1]), excluding endpoints.",
     lambda v: sum(a < b > c for a, b, c in zip(v, v[1:], v[2:]))),
    ("abs_diff_sum", "Return sum of |v[i+1] - v[i]| across adjacent elements.",
     lambda v: sum(abs(b - a) for a, b in zip(v, v[1:]))),
    ("pos_count", "Return the count of strictly positive elements (v[i] > 0).",
     lambda v: sum(a > 0 for a in v)),
    ("neg_sum_abs", "Return sum of |v[i]| for all negative elements.",
     lambda v: sum(-a for a in v if a < 0)),
    ("even_sum", "Return sum of all even elements.",
     lambda v: sum(a for a in v if a % 2 == 0)),
    ("odd_max", "Return largest odd element, or -999 if no odd element exists.",
     lambda v: max((a for a in v if a % 2 != 0), default=-999)),
    ("rise_steps", "Count adjacent pairs with v[i+1] > v[i].",
     lambda v: sum(b > a for a, b in zip(v, v[1:]))),
    ("fall_steps", "Count adjacent pairs with v[i+1] < v[i].",
     lambda v: sum(b < a for a, b in zip(v, v[1:]))),
    ("max_run_pos", "Return length of longest contiguous run of strictly positive elements.",
     lambda v: max((len(list(g)) for k, g in itertools.groupby(v, lambda x: x > 0) if k), default=0)),
    ("range_span", "Return max(v) - min(v), or 0 if empty.",
     lambda v: (max(v) - min(v)) if v else 0),
    ("first_neg_idx", "Return first index i where v[i] < 0, or -1 if none.",
     lambda v: next((i for i, a in enumerate(v) if a < 0), -1)),
    ("last_pos_idx", "Return last index i where v[i] > 0, or -1 if none.",
     lambda v: max((i for i, a in enumerate(v) if a > 0), default=-1)),
    ("sum_even_idx", "Return sum of elements at even indices (0, 2, 4, ...).",
     lambda v: sum(v[0::2])),
    ("count_zeros", "Return the count of elements equal to 0.",
     lambda v: sum(a == 0 for a in v)),
    ("min_adj_diff", "Return minimum |v[i+1] - v[i]| across adjacent pairs, or 0 if len < 2.",
     lambda v: min((abs(b - a) for a, b in zip(v, v[1:])), default=0)),
    ("max_adj_diff", "Return maximum |v[i+1] - v[i]| across adjacent pairs, or 0 if len < 2.",
     lambda v: max((abs(b - a) for a, b in zip(v, v[1:])), default=0)),
    ("sq_sum", "Return sum of v[i]*v[i] across all elements.",
     lambda v: sum(a * a for a in v)),
    ("prefix_pos_count", "Return count of prefixes (1..n) whose cumulative sum is strictly positive.",
     lambda v: sum(s > 0 for s in itertools.accumulate(v))),
    ("above_first", "Return count of elements strictly greater than v[0] (0 if empty).",
     lambda v: sum(a > v[0] for a in v) if v else 0),
    ("below_last", "Return count of elements strictly less than v[n-1] (0 if empty).",
     lambda v: sum(a < v[-1] for a in v) if v else 0),
    ("double_jumps", "Count adjacent pairs where |v[i+1] - v[i]| >= 3.",
     lambda v: sum(abs(b - a) >= 3 for a, b in zip(v, v[1:]))),
    ("max_pair_sum", "Return maximum v[i] + v[i+1] across adjacent pairs, or 0 if len < 2.",
     lambda v: max((a + b for a, b in zip(v, v[1:])), default=0)),
    ("min_pair_sum", "Return minimum v[i] + v[i+1] across adjacent pairs, or 0 if len < 2.",
     lambda v: min((a + b for a, b in zip(v, v[1:])), default=0)),
    ("balanced_eq", "Count indices i where v[i] == i.",
     lambda v: sum(a == i for i, a in enumerate(v))),
]


def stage_c_make(ws: Path, tid: str) -> tuple[str, str]:
    idx = _task_index(tid)
    name, desc, oracle = C_MAKE_CASES[idx]
    n_tus = 22 + (idx % 11)  # 22..32 realistic C11 translation units -> 1.5-3s parallel gcc/clang compile
    cc = "clang" if (idx % 3 == 0 and subprocess.run(["which", "clang"], capture_output=True).returncode == 0) else "gcc"
    opt = "-O3" if idx % 2 == 0 else "-O2"
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "include").mkdir(parents=True, exist_ok=True)

    # Support C modules so GNU Make performs genuine multi-TU parallel C11 compilation
    tu_objs = []
    for k in range(n_tus):
        mod = f"unit_{k:02d}"
        tu_objs.append(f"build/{mod}.o")
        (ws / "include" / f"{mod}.h").write_text(
            f"#ifndef UNIT_{k:02d}_H\n#define UNIT_{k:02d}_H\n"
            f"#include <stdint.h>\n"
            f"uint64_t unit_{k:02d}_mix(const int *xs, int n, uint64_t seed);\n"
            f"#endif\n",
            encoding="utf-8",
        )
        # Substantial multi-function C11 DSP/hash unit so gcc/clang -O2/-O3 takes genuine compile work
        fn_blocks = []
        for b in range(6):
            fn_blocks.append(
                f"static double stage_{k:02d}_{b}(const int *xs, int n, double gain) {{\n"
                f"  double acc = gain * {(b + 1) * 0.125};\n"
                f"  double hist[16];\n"
                f"  for (int j = 0; j < 16; ++j) hist[j] = (double)(j + {b + k + 1}) * 0.01;\n"
                f"  for (int i = 0; i < n; ++i) {{\n"
                f"    double v = (double)(xs[i] ^ {(b * 131 + k * 17) & 255});\n"
                f"    hist[i & 15] = hist[(i + 7) & 15] * 0.75 + sin(v + acc) * cos(v * 0.5 + {b + 1}.0);\n"
                f"    acc += hist[i & 15] / (1.0 + fabs(v));\n"
                f"  }}\n"
                f"  for (int j = 0; j < 16; ++j) acc += hist[j] * hist[15 - j];\n"
                f"  return acc;\n}}\n"
            )
        calls_b = " + ".join(f"stage_{k:02d}_{b}(xs, n, 1.{b + 1})" for b in range(6))
        lines = [
            f'#include "{mod}.h"',
            "#include <math.h>",
            "#include <stdlib.h>",
            *fn_blocks,
            f"uint64_t unit_{k:02d}_mix(const int *xs, int n, uint64_t seed) {{",
            f"  uint64_t h = seed ^ {k * 2654435761 + 17}ULL;",
            f"  double acc = {calls_b};",
            "  for (int i = 0; i < n; ++i) {",
            "    h ^= (uint64_t)(xs[i] + i * 31);",
            "    h *= 1099511628211ULL;",
            "    h ^= (h >> 27);",
            "  }",
            "  return h ^ (uint64_t)(long long)(acc * 1000.0);",
            "}",
        ]
        (ws / "src" / f"{mod}.c").write_text("\n".join(lines) + "\n", encoding="utf-8")

    (ws / "include" / "algo.h").write_text(
        "#ifndef ALGO_H\n#define ALGO_H\nint compute_value(const int *v, int n);\n#endif\n",
        encoding="utf-8",
    )
    (ws / "src" / "algo.c").write_text(
        '#include "algo.h"\n'
        "int compute_value(const int *v, int n) {\n"
        "  (void)v;\n"
        "  return n; /* BUG: placeholder */\n"
        "}\n",
        encoding="utf-8",
    )
    checks = []
    for ci, vec in enumerate(VECTORS):
        want = int(oracle(vec))
        if vec:
            arr = ",".join(map(str, vec))
            checks.append(f"  {{ int a[] = {{{arr}}}; assert(compute_value(a, {len(vec)}) == {want}); }}")
        else:
            checks.append(f"  {{ assert(compute_value(NULL, 0) == {want}); }}")

    inc_units = "\n".join(f'#include "unit_{k:02d}.h"' for k in range(n_tus))
    call_units = "\n".join(f"  chk ^= unit_{k:02d}_mix(sample, 4, chk);" for k in range(n_tus))
    (ws / "src" / "main.c").write_text(
        "#include <assert.h>\n#include <stdio.h>\n#include <stdint.h>\n"
        '#include "algo.h"\n'
        f"{inc_units}\n"
        "int main(void) {\n"
        "  int sample[] = {1, 2, 3, 4};\n"
        "  uint64_t chk = 12345ULL;\n"
        f"{call_units}\n"
        + "\n".join(checks) + "\n"
        '  printf("PASS %llu\\n", (unsigned long long)(chk & 0xff));\n'
        "  return 0;\n"
        "}\n",
        encoding="utf-8",
    )
    objs = " ".join(tu_objs + ["build/algo.o", "build/main.o"])
    (ws / "Makefile").write_text(
        f"CC := {cc}\n"
        f"CFLAGS := -std=c11 {opt} -Wall -Wextra -Iinclude\n"
        f"OBJS := {objs}\n\n"
        "all: build/test_bin\n\n"
        "build:\n\tmkdir -p build\n\n"
        "build/%.o: src/%.c | build\n\t$(CC) $(CFLAGS) -c $< -o $@\n\n"
        "build/test_bin: $(OBJS)\n\t$(CC) $(CFLAGS) $^ -lm -o $@\n\n"
        "test: build/test_bin\n\t./build/test_bin\n\n"
        "clean:\n\trm -rf build\n\n"
        ".PHONY: all test clean\n",
        encoding="utf-8",
    )
    _git_init_commit(ws)
    prompt = (
        f"Fix `compute_value` in `src/algo.c` so it implements: {desc} "
        "Run `make -j test` to reproduce the failing assertion, patch `src/algo.c`, and re-run `make -j test` "
        "until it prints PASS and exits 0. Only edit `src/algo.c`."
    )
    return prompt, "c_make"


# ---------------------------------------------------------------------------
# Family 3: data_etl (24) — pigz / xz -T0 / tar + Python sqlite3/pandas ETL
# ---------------------------------------------------------------------------

ETL_REGIONS = ["ap-east", "eu-west", "us-central", "ap-south", "eu-north", "us-east"]
ETL_CODES = [
    "ERR_CACHE_MISS", "ERR_POOL_FULL", "ERR_TLS_RESET", "ERR_WAL_STALL",
    "ERR_DNS_LAG", "ERR_RAFT_VOTE", "ERR_QUOTA_HIT", "ERR_SYNC_DROP",
    "ERR_SHARD_LOCK", "ERR_QUEUE_OVR", "ERR_AUTH_SKEW", "ERR_BATCH_CRC",
    "ERR_MEM_GUARD", "ERR_IO_FENCE", "ERR_RPC_RETRY", "ERR_COMPACT_LAG",
    "ERR_LEASE_EXP", "ERR_HASH_DRIFT", "ERR_PKT_TRUNC", "ERR_INDEX_GAP",
    "ERR_TXN_ABORT", "ERR_LOG_ROLL", "ERR_CONN_EOF", "ERR_SNAP_FAIL",
]


def stage_data_etl(ws: Path, tid: str) -> tuple[str, str]:
    idx = _task_index(tid)
    code = ETL_CODES[idx]
    region = ETL_REGIONS[idx % len(ETL_REGIONS)]
    target_svc = f"svc-etl-{idx:02d}"
    owner = f"team-data-{(idx % 7) + 1}"
    use_xz = (idx % 2 == 0)
    rng = random.Random(7700 + idx * 31)

    # Create SQLite metadata DB
    db_path = ws / "catalog.db"
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE services(service TEXT PRIMARY KEY, owner TEXT, region TEXT, tier INTEGER)")
    for s_i in range(12):
        sname = f"svc-etl-{s_i:02d}" if s_i != idx % 12 else target_svc
        conn.execute(
            "INSERT OR REPLACE INTO services VALUES (?, ?, ?, ?)",
            (sname, owner if sname == target_svc else f"team-other-{s_i % 5}",
             region if sname == target_svc else ETL_REGIONS[s_i % len(ETL_REGIONS)],
             1 if sname == target_svc else 2),
        )
    conn.commit()
    conn.close()

    # Build 2 compressed ~180k-240k-row CSV telemetry shards via pigz (.gz) or xz (.xz)
    n_rows_per_shard = 180_000 + (idx % 4) * 20_000
    target_err_count = 37 + (idx * 13) % 89
    target_latency_sum = 0
    shards_dir = ws / "archives"
    shards_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = ws / "_staging_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    other_svcs = [f"svc-etl-{k:02d}" for k in range(12) if f"svc-etl-{k:02d}" != target_svc]
    other_codes = ["OK", "OK", "OK", "WARN_SLOW", "ERR_MINOR"]

    placed = 0
    for s_idx in range(2):
        csv_p = raw_dir / f"shard_{s_idx}.csv"
        shard_hits = target_err_count // 2 if s_idx == 0 else (target_err_count - target_err_count // 2)
        hit_positions = set(rng.sample(range(n_rows_per_shard), shard_hits))
        with csv_p.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["ts", "service", "code", "latency_ms"])
            for r_i in range(n_rows_per_shard):
                if r_i in hit_positions:
                    lat = 400 + (placed * 17) % 300
                    target_latency_sum += lat
                    placed += 1
                    w.writerow([1700000000 + s_idx * 100000 + r_i, target_svc, code, lat])
                else:
                    w.writerow([
                        1700000000 + s_idx * 100000 + r_i,
                        other_svcs[r_i % len(other_svcs)],
                        other_codes[r_i % len(other_codes)],
                        12 + (r_i % 85),
                    ])
        if use_xz:
            out_p = shards_dir / f"shard_{s_idx}.csv.xz"
            with csv_p.open("rb") as src_f, lzma.open(out_p, "wb", preset=2) as dst_f:
                dst_f.write(src_f.read())
        else:
            out_p = shards_dir / f"shard_{s_idx}.csv.gz"
            with csv_p.open("rb") as src_f, gzip.open(out_p, "wb", compresslevel=5) as dst_f:
                dst_f.write(src_f.read())
        csv_p.unlink()
    raw_dir.rmdir()

    expected = {
        "service": target_svc,
        "owner": owner,
        "region": region,
        "error_code": code,
        "error_count": target_err_count,
        "mean_latency_ms": round(target_latency_sum / target_err_count, 2),
    }
    (ws / "report.json").write_text("{}\n", encoding="utf-8")
    (ws / "check_etl.py").write_text(
        "import json, sys\n"
        f"WANT = {json.dumps(expected, sort_keys=True)}\n"
        "got = json.loads(open('report.json', encoding='utf-8').read())\n"
        "if got != WANT:\n"
        "    print('MISMATCH:', got, '!=', WANT)\n"
        "    sys.exit(1)\n"
        "print('ETL_VERIFY_OK')\n",
        encoding="utf-8",
    )
    _git_init_commit(ws)
    decomp_hint = "xz -T0 -dk archives/*.xz" if use_xz else "pigz -dk archives/*.gz"
    prompt = (
        f"Investigate error code `{code}` across `archives/` and `catalog.db`. "
        f"Decompress the archive files using `{decomp_hint}`, aggregate all rows with `code == '{code}'` "
        "(using Python/pandas or awk), look up the failing service's `owner` and `region` in `catalog.db` "
        "via Python `sqlite3`, write JSON with keys `service`, `owner`, `region`, `error_code`, `error_count`, "
        "`mean_latency_ms` (rounded to 2 decimals) into `report.json`, and run `python3 check_etl.py` until it "
        "prints `ETL_VERIFY_OK`. Remove any decompressed `.csv` files before finishing so only `report.json` changes."
    )
    return prompt, "data_etl"


# ---------------------------------------------------------------------------
# Family 4: blackbox (24) — Unseen custom scripts (ZERO regex priors!)
#   12 heavy multi-process custom scripts (`./run_worker.sh`)
#   12 light single-core custom scripts (`./stage_check.sh`)
# ---------------------------------------------------------------------------

def stage_blackbox(ws: Path, tid: str) -> tuple[str, str]:
    idx = _task_index(tid)
    is_heavy = (idx % 2 == 0)
    salt = 900 + idx * 23
    target_k = 5 + (idx % 7)

    if is_heavy:
        # Unseen black-box script `./run_worker.sh` that spawns a multi-process worker pool
        # respecting OMP_NUM_THREADS if aligned, or cpu_count() if unmanaged!
        (ws / "transform.py").write_text(
            f"def transform_value(x: int) -> int:\n"
            f"    # BUG: should return (x * {target_k} + {salt}) % 1000003\n"
            f"    return x\n",
            encoding="utf-8",
        )
        n_batches = 6 + (idx % 3)  # 6..8 parallel worker batches -> real 1.5-3s CPU & multi-process load
        batch_iters = 550_000 + (idx % 4) * 100_000
        want_sum = sum(((x * target_k + salt) % 1000003) for x in range(1, 201))
        (ws / "_kernel.py").write_text(
            "import concurrent.futures, hashlib, os, sys\n"
            "from transform import transform_value\n\n"
            "def _work(seed: int) -> int:\n"
            "    h = seed.to_bytes(8, 'little')\n"
            f"    for _ in range({batch_iters}):\n"
            "        h = hashlib.sha256(h).digest()\n"
            "    return int.from_bytes(h[:4], 'little')\n\n"
            "if __name__ == '__main__':\n"
            "    w = int(os.environ.get('OMP_NUM_THREADS') or os.cpu_count() or 4)\n"
            f"    with concurrent.futures.ProcessPoolExecutor(max_workers=min(w, {n_batches})) as ex:\n"
            f"        digests = list(ex.map(_work, range({salt}, {salt + n_batches})))\n"
            "    got = sum(transform_value(x) for x in range(1, 201))\n"
            f"    if got != {want_sum}:\n"
            f"        print(f'FAIL got={{got}} want={want_sum}')\n"
            "        sys.exit(1)\n"
            "    print('WORKER_OK', len(digests))\n",
            encoding="utf-8",
        )
        script = ws / "run_worker.sh"
        script.write_text("#!/usr/bin/env bash\nset -euo pipefail\npython3 _kernel.py\n", encoding="utf-8")
        script.chmod(0o755)
        _git_init_commit(ws)
        prompt = (
            f"Fix `transform_value(x)` in `transform.py` so it returns `(x * {target_k} + {salt}) % 1000003`. "
            "Run `./run_worker.sh` before and after your edit until it prints `WORKER_OK` and exits 0. "
            "Only edit `transform.py`."
        )
    else:
        # Unseen light custom script `./stage_check.sh` (~0.1s single-core JSON/data check)
        want_cfg = {"threshold": 100 + idx * 7, "retries": 2 + (idx % 4), "mode": f"tier-{idx % 3}"}
        (ws / "config.json").write_text(json.dumps({"threshold": 0, "retries": 0, "mode": "broken"}, indent=2) + "\n", encoding="utf-8")
        script = ws / "stage_check.sh"
        script.write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            "python3 - <<'PY'\n"
            "import json, sys\n"
            f"WANT = {json.dumps(want_cfg, sort_keys=True)}\n"
            "got = json.loads(open('config.json', encoding='utf-8').read())\n"
            "if got != WANT:\n"
            "    print('CHECK_FAIL', got)\n"
            "    sys.exit(1)\n"
            "print('STAGE_OK')\n"
            "PY\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
        _git_init_commit(ws)
        prompt = (
            f"Update `config.json` so `threshold` is `{want_cfg['threshold']}`, `retries` is `{want_cfg['retries']}`, "
            f"and `mode` is `\"{want_cfg['mode']}\"`. Run `./stage_check.sh` before and after your edit until it "
            "prints `STAGE_OK`. Only edit `config.json`."
        )
    return prompt, "blackbox"


# ---------------------------------------------------------------------------
# Family 5: mixed_poly (24) — C shared lib (gcc -shared) + Python ctypes + Node CLI
# ---------------------------------------------------------------------------

POLY_CASES: list[tuple[str, str, Any]] = [
    ("weighted_dot", "Return sum((i + 1) * v[i] for i in range(n)).",
     lambda v: sum((i + 1) * a for i, a in enumerate(v))),
    ("cubic_sum", "Return sum(v[i]^3 for all elements).",
     lambda v: sum(a * a * a for a in v)),
    ("clip_sum", "Clamp each element to [-3, 3] and return their sum.",
     lambda v: sum(max(-3, min(3, a)) for a in v)),
    ("stride3_sum", "Return sum of elements at indices divisible by 3 (0, 3, 6, ...).",
     lambda v: sum(v[0::3])),
    ("pos_sq_sum", "Return sum of v[i]^2 for strictly positive elements.",
     lambda v: sum(a * a for a in v if a > 0)),
    ("neg_count", "Return count of strictly negative elements.",
     lambda v: sum(a < 0 for a in v)),
    ("abs_max", "Return max(|v[i]|), or 0 if empty.",
     lambda v: max((abs(a) for a in v), default=0)),
    ("diff_sq_sum", "Return sum((v[i+1] - v[i])^2) across adjacent pairs.",
     lambda v: sum((b - a) ** 2 for a, b in zip(v, v[1:]))),
    ("alt_sq_sum", "Return sum((+1 if i%2==0 else -1) * v[i]^2).",
     lambda v: sum((1 if i % 2 == 0 else -1) * a * a for i, a in enumerate(v))),
    ("gt_two_sum", "Return sum of elements strictly greater than 2.",
     lambda v: sum(a for a in v if a > 2)),
    ("lt_zero_prod_cnt", "Count adjacent pairs with v[i] * v[i+1] < 0.",
     lambda v: sum(a * b < 0 for a, b in zip(v, v[1:]))),
    ("same_sign_adj", "Count adjacent pairs where both elements are strictly positive.",
     lambda v: sum(a > 0 and b > 0 for a, b in zip(v, v[1:]))),
    ("max_prefix_sum", "Return maximum prefix sum (including empty prefix 0).",
     lambda v: max(itertools.accumulate(v, initial=0))),
    ("min_prefix_sum", "Return minimum prefix sum (including empty prefix 0).",
     lambda v: min(itertools.accumulate(v, initial=0))),
    ("sum_mod_even", "Count elements whose absolute value is >= 3.",
     lambda v: sum(abs(a) >= 3 for a in v)),
    ("tri_sum_max", "Return max(v[i]+v[i+1]+v[i+2]) over length-3 windows, or 0 if len < 3.",
     lambda v: max((v[i] + v[i + 1] + v[i + 2] for i in range(len(v) - 2)), default=0)),
    ("rev_dot", "Return sum(v[i] * v[n-1-i] for i in range(n)).",
     lambda v: sum(v[i] * v[len(v) - 1 - i] for i in range(len(v)))),
    ("inc_triples", "Count indices i with v[i] <= v[i+1] <= v[i+2].",
     lambda v: sum(v[i] <= v[i + 1] <= v[i + 2] for i in range(len(v) - 2))),
    ("sum_ge_zero", "Return sum of all non-negative elements.",
     lambda v: sum(a for a in v if a >= 0)),
    ("edge_sum", "Return v[0] + v[n-1] if n >= 1 else 0.",
     lambda v: (v[0] + v[-1]) if v else 0),
    ("mid_val", "Return v[n // 2] if n >= 1 else 0.",
     lambda v: v[len(v) // 2] if v else 0),
    ("count_div3", "Count elements divisible by 3 (v[i] % 3 == 0).",
     lambda v: sum(a % 3 == 0 for a in v)),
    ("sum_abs_even_idx", "Return sum of |v[i]| at even indices.",
     lambda v: sum(abs(a) for a in v[0::2])),
    ("count_in_neg2_2", "Count elements satisfying -2 <= v[i] <= 2.",
     lambda v: sum(-2 <= a <= 2 for a in v)),
]


def stage_mixed_poly(ws: Path, tid: str) -> tuple[str, str]:
    idx = _task_index(tid)
    name, desc, oracle = POLY_CASES[idx]
    n_helpers = 18 + (idx % 7)  # 18..24 helper C files compiled into libpoly.so -> real parallel make + ctypes
    (ws / "csrc").mkdir(parents=True, exist_ok=True)
    for k in range(n_helpers):
        fn_parts = "\n".join(
            f"static double sub_{k:02d}_{b}(int n) {{\n"
            f"  double s = 0.0, t = 0.1 * {b + 1};\n"
            f"  for (int i = 1; i <= n; ++i) {{ s += sin((double)(i + {k + b})) * cos(t + (double)i * 0.25); t += 0.01; }}\n"
            f"  return s;\n}}"
            for b in range(5)
        )
        sum_expr = " + ".join(f"sub_{k:02d}_{b}(n)" for b in range(5))
        (ws / "csrc" / f"helper_{k:02d}.c").write_text(
            f"#include <stdint.h>\n#include <math.h>\n{fn_parts}\n"
            f"double helper_{k:02d}(int n) {{ return {sum_expr}; }}\n",
            encoding="utf-8",
        )
    (ws / "csrc" / "kernel.c").write_text(
        "#include <stdint.h>\n"
        "long long poly_eval(const int *v, int n) {\n"
        "  (void)v;\n"
        "  return (long long)n; /* BUG: placeholder */\n"
        "}\n",
        encoding="utf-8",
    )
    objs = " ".join(f"build/helper_{k:02d}.o" for k in range(n_helpers)) + " build/kernel.o"
    (ws / "Makefile").write_text(
        "CC := gcc\n"
        "CFLAGS := -std=c11 -O3 -fPIC -Wall -Wextra\n"
        f"OBJS := {objs}\n\n"
        "all: build/libpoly.so\n\n"
        "build:\n\tmkdir -p build\n\n"
        "build/%.o: csrc/%.c | build\n\t$(CC) $(CFLAGS) -c $< -o $@\n\n"
        "build/libpoly.so: $(OBJS)\n\t$(CC) -shared $^ -lm -o $@\n\n"
        "clean:\n\trm -rf build\n\n"
        ".PHONY: all clean\n",
        encoding="utf-8",
    )
    vectors_json = json.dumps([[v, int(oracle(v))] for v in VECTORS])
    (ws / "py_check.py").write_text(
        "import ctypes, json, os, sys\n"
        "lib = ctypes.CDLL(os.path.abspath('build/libpoly.so'))\n"
        "lib.poly_eval.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]\n"
        "lib.poly_eval.restype = ctypes.c_longlong\n"
        f"CASES = {vectors_json}\n"
        "out = []\n"
        "for vec, want in CASES:\n"
        "    arr = (ctypes.c_int * len(vec))(*vec) if vec else None\n"
        "    got = int(lib.poly_eval(arr, len(vec)))\n"
        "    if got != want:\n"
        "        print(f'PY_FAIL vec={vec} got={got} want={want}')\n"
        "        sys.exit(1)\n"
        "    out.append({'n': len(vec), 'val': got})\n"
        "open('result.json', 'w', encoding='utf-8').write(json.dumps(out) + '\\n')\n"
        "print('PY_CTYPES_OK')\n",
        encoding="utf-8",
    )
    (ws / "verify.mjs").write_text(
        "import fs from 'node:fs';\n"
        f"const want = {json.dumps([{'n': len(v), 'val': int(oracle(v))} for v in VECTORS])};\n"
        "const got = JSON.parse(fs.readFileSync('result.json', 'utf8'));\n"
        "if (JSON.stringify(got) !== JSON.stringify(want)) {\n"
        "  console.error('NODE_FAIL', got);\n"
        "  process.exit(1);\n"
        "}\n"
        "console.log('POLY_ALL_OK');\n",
        encoding="utf-8",
    )
    (ws / "result.json").write_text("[]\n", encoding="utf-8")
    _git_init_commit(ws)
    prompt = (
        f"Fix `poly_eval` in `csrc/kernel.c` so it implements: {desc} "
        "Build the C shared library with `make -j`, run `python3 py_check.py`, and verify with `node verify.mjs` "
        "until it prints `POLY_ALL_OK`. Only edit `csrc/kernel.c` (and let `py_check.py` update `result.json`)."
    )
    return prompt, "mixed_poly"


def build_catalog() -> list[tuple[str, Any]]:
    catalog: list[tuple[str, Any]] = []
    for i in range(24):
        catalog.append((f"py_numpy_{i:02d}_{PY_NUMPY_CASES[i][0]}", stage_py_numpy))
        catalog.append((f"c_make_{i:02d}_{C_MAKE_CASES[i][0]}", stage_c_make))
        catalog.append((f"data_etl_{i:02d}_{ETL_CODES[i].lower()}", stage_data_etl))
        catalog.append((f"blackbox_{i:02d}_{'heavy' if i % 2 == 0 else 'light'}", stage_blackbox))
        catalog.append((f"mixed_poly_{i:02d}_{POLY_CASES[i][0]}", stage_mixed_poly))
    assert len(catalog) == 120, len(catalog)
    assert len({t for t, _ in catalog}) == 120
    return catalog


if __name__ == "__main__":
    recorder._base_path = _ood_base_path
    recorder.TASK_CATALOG = build_catalog()
    name = sys.argv[1] if len(sys.argv) > 1 else "ds-ood-mixed120-dec07"
    workers = sys.argv[2] if len(sys.argv) > 2 else "12"
    extra = sys.argv[3:]
    sys.argv = [sys.argv[0], "--name", name, "--workers", workers, *extra]
    recorder.main()
