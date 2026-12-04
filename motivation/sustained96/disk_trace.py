"""Sample backing devices and top-level cgroup IO counters during idle checks and trials."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def snapshot(devices):
    rows={}
    for dev in devices:
        path=Path("/sys/block",dev)
        counters=list(map(int,(path/"stat").read_text().split()))
        rows[dev]=dict(read_ops=counters[0],read_sectors=counters[2],write_ops=counters[4],
                       write_sectors=counters[6],busy_ms=counters[9],weighted_busy_ms=counters[10])
        devno=(path/"dev").read_text().strip()
        groups={}
        for name in ("user.slice","system.slice","machine.slice"):
            stats=Path("/sys/fs/cgroup",name,"io.stat")
            if not stats.exists():continue
            for line in stats.read_text().splitlines():
                fields=line.split()
                if fields[0]==devno:
                    groups[name]={k:int(v) for k,v in (field.split("=") for field in fields[1:])}
                    break
        rows[dev]["groups"]=groups
    return dict(unix=time.time(),devices=rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--unit",required=True)
    args=parser.parse_args()
    with args.out.open("a",buffering=1) as log:
        while subprocess.run(["systemctl","--user","is-active","--quiet",args.unit]).returncode==0:
            print(json.dumps(snapshot(("sda","sdb"))),file=log)
            time.sleep(5)
