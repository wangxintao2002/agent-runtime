"""Read-only measurements for a NUMA-pinned benchmark on a shared host."""
from pathlib import Path
import os
import time

from runtime.bench_multilang_recorded_16c import parse_cpu_range

ROOT = Path(
    os.environ.get("AGENTOS_CGROUP_ROOT")
    or (Path("/sys/fs/cgroup/user.slice") / f"user-{os.getuid()}.slice" / f"user@{os.getuid()}.service")
)
DEVICES = ("sda", "sdb")
GIB = 2**30


def snapshot(cpus, numa_node=1):
    siblings = set()
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        siblings.update(parse_cpu_range(path.read_text().strip()))
    names = {f"cpu{cpu}" for cpu in siblings}
    ticks = sum(sum(int(v[i]) for i in (1,2,3,6,7,8))
                for line in Path("/proc/stat").read_text().splitlines()
                if (v:=line.split()) and v[0] in names)
    node = {}
    for line in Path(f"/sys/devices/system/node/node{numa_node}/meminfo").read_text().splitlines():
        v = line.split()
        node[v[2].rstrip(":")] = int(v[3]) * 1024
    group_cpu = 0
    group_anon = 0
    groups = []
    for p in ROOT.glob("agentos_ml_*"):
        try:
            if "populated 1" not in (p/"cgroup.events").read_text(): continue
            groups.append(p.name)
            cpu = dict(l.split() for l in (p/"cpu.stat").read_text().splitlines())
            group_cpu += int(cpu["usage_usec"])/1e6
            anon = next(l for l in (p/"memory.numa_stat").read_text().splitlines() if l.startswith("anon "))
            group_anon += int(dict(x.split("=") for x in anon.split()[1:]).get(f"N{numa_node}",0))
        except FileNotFoundError:
            continue
    def pressure(resource):
        return int(Path("/proc/pressure",resource).read_text().splitlines()[0].split()[-1].split("=")[1])
    # Per-process storage traffic can be hidden by ptrace restrictions. Disk busy time is host-wide.
    disk = {dev:int(Path("/sys/block",dev,"stat").read_text().split()[9]) for dev in DEVICES}
    return dict(unix=time.time(),host_cpu_s=ticks/os.sysconf("SC_CLK_TCK"),group_cpu_s=group_cpu,
                groups=sorted(groups),headroom_gib=sum(node[k] for k in ("MemFree","Active(file)","Inactive(file)"))/GIB,
                outside_anon_gib=(node["AnonPages"]-group_anon)/GIB,memory_psi_us=pressure("memory"),
                io_psi_us=pressure("io"),disk_busy_ms=disk)


def window(samples):
    a,b = samples[0], samples[-1]
    dt = b["unix"]-a["unix"]
    return dict(cpu_cores=(b["host_cpu_s"]-a["host_cpu_s"])/dt,
                headroom_min_gib=min(s["headroom_gib"] for s in samples),
                external_anon_gib=sum(s["outside_anon_gib"] for s in samples)/len(samples),
                external_anon_range_gib=max(s["outside_anon_gib"] for s in samples)-min(s["outside_anon_gib"] for s in samples),
                mem_psi_pct=(b["memory_psi_us"]-a["memory_psi_us"])/dt/10000,
                disk_busy_pct={d:(b["disk_busy_ms"][d]-a["disk_busy_ms"][d])/dt/10 for d in DEVICES},
                other_bench=any(s["groups"] for s in samples))


def quiet(w):
    return (not w["other_bench"] and w["cpu_cores"] <= 1 and w["headroom_min_gib"] >= 96
            and w["external_anon_range_gib"] <= 4 and w["mem_psi_pct"] <= 1
            and max(w["disk_busy_pct"].values()) <= 15)


def comparable(w, reference):
    return (abs(w["external_anon_gib"] - reference["external_anon_gib"]) <= 12
            and abs(w["cpu_cores"] - reference["cpu_cores"]) <= 0.5
            and all(abs(w["disk_busy_pct"][d]-reference["disk_busy_pct"][d]) <= 10 for d in DEVICES))
