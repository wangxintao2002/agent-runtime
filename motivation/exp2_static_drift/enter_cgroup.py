#!/usr/bin/env python3
"""Migrate self into target cgroup v2 directory, chdir, then exec the real tool command."""
from __future__ import annotations

import os
from pathlib import Path
import sys


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit("Usage: enter_cgroup.py <cgroup_dir> <cwd> <cmd> [args...]")
    cgroup_dir = Path(sys.argv[1])
    cwd = sys.argv[2]
    cmd = sys.argv[3:]
    (cgroup_dir / "cgroup.procs").write_text(f"{os.getpid()}\n", encoding="utf-8")
    os.chdir(cwd)
    os.execvpe(cmd[0], cmd, os.environ)


if __name__ == "__main__":
    main()
