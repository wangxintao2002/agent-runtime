"""Join environmental telemetry to the timed interval for each finished trial."""
import argparse
import json
from pathlib import Path
import statistics


def interval(folder, path):
    trial=json.loads(path.read_bytes())
    if "measurement_start_unix" in trial:
        start=trial["measurement_start_unix"]
    else:
        launches={r["instance_id"]:r["start_s"] for r in trial["outcomes"]}
        profiles=json.loads((folder/"initial-profiles.json").read_bytes())
        # The per-run profile directory is created immediately after the launch timestamp.
        start=statistics.median(p["created_unix"]-launches[p["instance_id"]] for p in profiles)
    return trial,start


def summarize(folder):
    device=[json.loads(l) for l in (folder/"device-io.jsonl").read_bytes().splitlines()]
    host=[json.loads(l) for l in (folder/"environment.jsonl").read_bytes().splitlines()]
    result=[]
    for path in sorted(folder.glob("pair-*.json")):
        if path.name.endswith("-preflight.json"):continue
        d,start=interval(folder,path)
        s=d["sustained"]
        lo,hi=start+s["start_s"],start+s["end_s"]
        points=[r for r in host if lo<=r["unix"]<=hi and r["groups"]]
        disk=[r for r in device if lo<=r["unix"]<=hi]
        if len(points)<2 or len(disk)<2:
            raise ValueError(f"Insufficient environmental samples for {path.name}")
        da,db=disk[0],disk[-1]
        dt=db["unix"]-da["unix"]
        stats={}
        for dev in da["devices"]:
            a,b=da["devices"][dev],db["devices"][dev]
            stats[dev]=dict(busy_pct=round((b["busy_ms"]-a["busy_ms"])/dt/10,1),
                read_mib_s=round((b["read_sectors"]-a["read_sectors"])*512/2**20/dt,2),
                write_mib_s=round((b["write_sectors"]-a["write_sectors"])*512/2**20/dt,2))
        a,b=points[0],points[-1]
        if a["groups"] != b["groups"]:
            raise ValueError("Sampling crossed cgroup boundaries")
        pre=json.loads((folder/(path.stem+"-preflight.json")).read_bytes())
        result.append(dict(arm=path.stem,start_unix=start,from_measured_start_s=s["start_s"],
            until_measured_start_s=s["end_s"],preflight_node_memory_gib=round(pre["headroom_gib"],1),
            median_external_anon_gib=round(statistics.median(x["outside_anon_gib"] for x in points),1),
            background_cpu_cores=round(((b["host_cpu_s"]-a["host_cpu_s"])-(b["group_cpu_s"]-a["group_cpu_s"]))/(b["unix"]-a["unix"]),2),
            devices=stats,disk_observed_seconds=round(dt,1),memory_psi_some_pct=d["mem_psi_some_pct"],
            io_psi_some_pct=d["io_psi_some_pct"]))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    folder=p.parse_args().folder
    result=summarize(folder)
    (folder/"measured-environment.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
