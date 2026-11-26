#!/usr/bin/env python3
"""Minimal atomic cgroup v2 entry wrapper: moves self into <cgroup_dir>, chdirs to <cwd>, then execs."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def main() -> None:
    if len(sys.argv) < 4:
        sys.stderr.write("Usage: enter_cgroup.py <cgroup_dir> <cwd> <cmd> [args...]\n")
        sys.exit(2)
    cgroup_dir = Path(sys.argv[1])
    cwd = sys.argv[2]
    cmd = sys.argv[3:]
    (cgroup_dir / "cgroup.procs").write_text(f"{os.getpid()}\n", encoding="utf-8")
    os.chdir(cwd)
    os.execvp(cmd[0], cmd)


if __name__ == "__main__":
    main()
