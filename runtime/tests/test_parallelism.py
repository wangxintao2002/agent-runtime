"""Unit tests for cross-ecosystem parallelism-to-budget alignment."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from runtime.parallelism import (
    FAST_LANE_BLAS_ENV_KEYS,
    align_argv,
    align_environment,
    align_fast_lane_environment,
    align_shell_command,
)


class TestParallelismAlignment(unittest.TestCase):
    def test_env_alignment(self) -> None:
        env = align_environment({"PATH": "/usr/bin", "OMP_NUM_THREADS": "64"}, 4)
        self.assertEqual(env["OMP_NUM_THREADS"], "4")
        self.assertEqual(env["OPENBLAS_NUM_THREADS"], "4")
        self.assertEqual(env["GOMAXPROCS"], "4")
        self.assertEqual(env["UV_THREADPOOL_SIZE"], "4")
        self.assertEqual(env["CARGO_BUILD_JOBS"], "4")
        self.assertEqual(env["RAYON_NUM_THREADS"], "4")
        self.assertEqual(env["PATH"], "/usr/bin")

        cleared = align_environment(env, None)
        self.assertNotIn("OMP_NUM_THREADS", cleared)
        self.assertNotIn("GOMAXPROCS", cleared)

    def test_fast_lane_blas_alignment(self) -> None:
        base = {"PATH": "/usr/bin", "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "64"}
        fast = align_fast_lane_environment(base)
        for key in FAST_LANE_BLAS_ENV_KEYS:
            self.assertEqual(fast[key], "1")
        # Must not clobber unrelated keys or OMP_NUM_THREADS
        self.assertEqual(fast["OMP_NUM_THREADS"], "8")
        self.assertEqual(fast["PATH"], "/usr/bin")
        # Must return a copy
        self.assertEqual(base["OPENBLAS_NUM_THREADS"], "64")

    def test_shell_command_alignment(self) -> None:
        self.assertIn("-T4", align_shell_command("zstd -T0 -9 in.dat -o out.zst", 4))
        self.assertNotIn("-T0", align_shell_command("zstd -T0 -9 in.dat -o out.zst", 4))
        self.assertEqual(align_shell_command("ninja", 2), "ninja -j2")
        self.assertEqual(align_shell_command("ninja -j16 all", 4), "ninja -j4 all")
        self.assertIn("-j4", align_shell_command("make -j all", 4))
        self.assertIn("-j 2", align_shell_command("cargo build --workspace", 2))
        self.assertIn("-p=2 -parallel=2", align_shell_command("go test -count=1 ./...", 2))
        self.assertIn("--test-concurrency=4", align_shell_command("node --test tests/*.mjs", 4))
        self.assertIn("--maxWorkers=2", align_shell_command("npx jest tests/", 2))
        self.assertIn("-n 4", align_shell_command("pytest -n auto tests/", 4))
        # Unrelated commands must stay untouched
        self.assertEqual(align_shell_command("git diff HEAD~1", 2), "git diff HEAD~1")
        self.assertEqual(align_shell_command("rg pattern src/", 2), "rg pattern src/")

    def test_argv_alignment(self) -> None:
        self.assertEqual(align_argv(("zstd", "-T0", "-9", "a"), 4), ["zstd", "-T4", "-9", "a"])
        self.assertEqual(align_argv(("ninja", "all"), 2), ["ninja", "-j2", "all"])
        self.assertEqual(align_argv(("go", "test", "./..."), 4), ["go", "test", "-p=4", "-parallel=4", "./..."])
        self.assertEqual(align_argv(("node", "--test", "a.mjs"), 2), ["node", "--test", "--test-concurrency=2", "a.mjs"])
        self.assertEqual(align_argv(("cargo", "build", "--quiet"), 4), ["cargo", "build", "-j", "4", "--quiet"])


if __name__ == "__main__":
    unittest.main()
