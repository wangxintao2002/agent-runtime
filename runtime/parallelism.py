"""Cross-ecosystem non-invasive parallelism-to-budget alignment injector.

Aligns both environment thread/worker pools (OpenBLAS/OMP/MKL/Go/Node/Cargo/Rayon)
and safe CLI concurrency flags (ninja, make, go test, node --test, cargo, zstd, pytest-xdist)
to the dynamically allocated core budget `budget_cores`, eliminating blind oversubscription
without modifying any external CLI tool source code.
"""
from __future__ import annotations

import re

# Thread/worker pool environment variables respected across Python/C++/Go/Node/Rust ecosystems
UNIVERSAL_THREAD_ENV_KEYS: tuple[str, ...] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "GOMAXPROCS",
    "UV_THREADPOOL_SIZE",
    "CARGO_BUILD_JOBS",
    "RAYON_NUM_THREADS",
    "RUST_TEST_THREADS",
    "MAKEFLAGS_JOBS",
)


# Implicit dense-BLAS user-space spinlock pools that default to host nproc (64-128 threads)
# and cause severe futex livelocks if left unbounded on single-core fast-lane processes.
FAST_LANE_BLAS_ENV_KEYS: tuple[str, ...] = (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def align_fast_lane_environment(base_env: dict[str, str]) -> dict[str, str]:
    """Bound hidden BLAS spinlock pools to 1 thread for single-core fast-lane calls."""
    out = dict(base_env)
    for k in FAST_LANE_BLAS_ENV_KEYS:
        out[k] = "1"
    return out


def align_environment(base_env: dict[str, str], parallelism: int | None) -> dict[str, str]:
    """Return a clean copy of `base_env` with cross-ecosystem thread-pool knobs aligned."""
    out = dict(base_env)
    for k in UNIVERSAL_THREAD_ENV_KEYS:
        out.pop(k, None)
    if parallelism is None:
        return out
    p = max(1, int(parallelism))
    val = str(p)
    for k in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "GOMAXPROCS",
        "UV_THREADPOOL_SIZE",
        "CARGO_BUILD_JOBS",
        "RAYON_NUM_THREADS",
        "RUST_TEST_THREADS",
    ):
        out[k] = val
    return out


def align_shell_command(command: str, parallelism: int | None) -> str:
    """Safely align known parallel CLI tools inside a shell command string to `parallelism`.

    Conservative by design: only rewrites unambiguous top-level build/test/compression flags
    and never mutates quoted strings or unrelated commands.
    """
    if parallelism is None or not command.strip():
        return command
    p = max(1, int(parallelism))
    cmd = command

    # 1. `zstd ... -T0` or `zstd ... -T<N>` -> `-T{p}`
    if re.search(r"\bzstd\b", cmd):
        if re.search(r"(?<=\s)-T\d+\b", cmd):
            cmd = re.sub(r"(?<=\s)-T\d+\b", f"-T{p}", cmd)
        else:
            cmd = re.sub(r"\bzstd\b", f"zstd -T{p}", cmd, count=1)

    # 2. `ninja` (defaults to nproc+2) -> `ninja -j{p}`
    if re.search(r"\bninja\b", cmd):
        if re.search(r"(?<=\s)-j\s*\d+\b", cmd):
            cmd = re.sub(r"(?<=\s)-j\s*\d+\b", f"-j{p}", cmd)
        else:
            cmd = re.sub(r"\bninja\b", f"ninja -j{p}", cmd, count=1)

    # 3. `make ... -j` (unbounded or fixed) -> `make -j{p}`
    if re.search(r"\bmake\b", cmd):
        if re.search(r"(?<=\s)-j(?:\s*\d+)?(?=\s|$)", cmd):
            cmd = re.sub(r"(?<=\s)-j(?:\s*\d+)?(?=\s|$)", f"-j{p}", cmd)
        elif re.search(r"\bmake\s+(?!-j)", cmd):
            cmd = re.sub(r"\bmake\b", f"make -j{p}", cmd, count=1)

    # 4. `cargo build/test/check` -> `-j {p}` (in addition to CARGO_BUILD_JOBS env)
    if re.search(r"\bcargo\s+(?:build|test|check|clippy)\b", cmd):
        if re.search(r"(?<=\s)(?:-j|--jobs)\s*\d+\b", cmd):
            cmd = re.sub(r"(?<=\s)(?:-j|--jobs)\s*\d+\b", f"-j {p}", cmd)
        else:
            cmd = re.sub(r"\b(cargo\s+(?:build|test|check|clippy))\b", rf"\1 -j {p}", cmd, count=1)

    # 5. `go test` -> `-p={p} -parallel={p}` (in addition to GOMAXPROCS env)
    if re.search(r"\bgo\s+test\b", cmd):
        if not re.search(r"(?<=\s)-p(?:=|\s)\d+\b", cmd):
            cmd = re.sub(r"\bgo\s+test\b", f"go test -p={p} -parallel={p}", cmd, count=1)

    # 6. `node --test` -> `--test-concurrency={p}`
    if re.search(r"\bnode\s+.*--test\b", cmd):
        if re.search(r"--test-concurrency(?:=|\s)\d+\b", cmd):
            cmd = re.sub(r"--test-concurrency(?:=|\s)\d+\b", f"--test-concurrency={p}", cmd)
        else:
            cmd = re.sub(r"(--test)\b", rf"\1 --test-concurrency={p}", cmd, count=1)

    # 7. `jest` -> `--maxWorkers={p}`
    if re.search(r"\bjest\b", cmd):
        if re.search(r"--maxWorkers(?:=|\s)\S+", cmd):
            cmd = re.sub(r"--maxWorkers(?:=|\s)\S+", f"--maxWorkers={p}", cmd)
        else:
            cmd = re.sub(r"\bjest\b", f"jest --maxWorkers={p}", cmd, count=1)

    # 8. `pytest -n auto` -> `pytest -n {p}`
    if re.search(r"\bpytest\b", cmd) and re.search(r"(?<=\s)-n\s*(?:auto|\d+)\b", cmd):
        cmd = re.sub(r"(?<=\s)-n\s*(?:auto|\d+)\b", f"-n {p}", cmd)

    return cmd


def align_argv(argv: tuple[str, ...], parallelism: int | None) -> list[str]:
    """Align explicit argv list for known cross-ecosystem CLI executables."""
    if parallelism is None or not argv:
        return list(argv)
    p = max(1, int(parallelism))
    args = list(argv)
    exe = args[0].rsplit("/", 1)[-1]

    if exe == "zstd":
        out = [a for a in args if not re.match(r"^-T\d+$", a)]
        out.insert(1, f"-T{p}")
        return out

    if exe == "ninja":
        out = [a for a in args if not re.match(r"^-j\d*$", a)]
        out.insert(1, f"-j{p}")
        return out

    if exe == "go" and len(args) >= 2 and args[1] == "test":
        out = [a for a in args if not re.match(r"^-p=\d+$", a) and not re.match(r"^-parallel=\d+$", a)]
        out[2:2] = [f"-p={p}", f"-parallel={p}"]
        return out

    if exe == "node" and "--test" in args:
        out = [a for a in args if not a.startswith("--test-concurrency")]
        idx = out.index("--test")
        out.insert(idx + 1, f"--test-concurrency={p}")
        return out

    if exe == "cargo" and len(args) >= 2 and args[1] in ("build", "test", "check", "clippy"):
        out: list[str] = []
        skip_next = False
        for a in args:
            if skip_next:
                skip_next = False
                continue
            if a in ("-j", "--jobs"):
                skip_next = True
                continue
            if re.match(r"^(?:-j|--jobs=)\d+$", a):
                continue
            out.append(a)
        out[2:2] = ["-j", str(p)]
        return out

    return args
