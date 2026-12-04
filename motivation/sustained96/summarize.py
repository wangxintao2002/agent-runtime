"""Compare matched replays in a preselected full-load window and across the full batch."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import statistics


LINUX = "baseline_claude_unmanaged"
MANAGED = "agentos_claude_managed"


def clean(row):
    return (row["returncode"] == 0
            and row["expected_turns"] == row["replayed_turns"]
            and row["extra_requests"] == 0 and row["tool_counts_match"]
            and row["recorded_output_match"] is True)


def occupancy(jobs, left, right, slots):
    changes = defaultdict(int)
    for row in jobs:
        start = max(left, row["start_s"])
        end = min(right, row["end_s"])
        if start < end:
            changes[start] += 1
            changes[end] -= 1
    active = total = full = 0
    previous = left
    for when, delta in sorted(changes.items()):
        total += (when - previous) * active
        if active == slots:
            full += when - previous
        active += delta
        previous = when
    return total / (right-left), full / (right-left)


def read_arm(folder, plan, pair, policy, path=None):
    trial_path = path or folder / f"pair-{pair}-{policy}.json"
    trial = json.loads(trial_path.read_bytes())
    jobs = sorted(trial["outcomes"], key=lambda r:r["end_s"])
    slots = plan["slots"]
    assert len(jobs) == plan["executions_per_arm"]
    expected = {(tid, epoch) for tid in plan["task_ids"] for epoch in range(3)}
    assert {(j["trace_id"], j["epoch"]) for j in jobs} == expected
    by_trace = defaultdict(list)
    for job in jobs:
        by_trace[job["trace_id"]].append(job)
    for group in by_trace.values():
        assert all(b["start_s"] >= a["end_s"] for a,b in zip(group,group[1:]))
    offer = sorted(jobs,key=lambda r:r["offer_rank"])
    assert [r["offer_rank"] for r in offer] == list(range(len(jobs)))
    end_rank = plan.get("steady_end_rank", len(jobs) - 2 * slots)
    left, right = jobs[slots-1]["end_s"], jobs[end_rank-1]["end_s"]
    middle = [r for r in jobs if left < r["end_s"] <= right]
    accepted = [r for r in middle if clean(r)]
    mean, full = occupancy(jobs,left,right,slots)
    measured = trial["sustained"]
    assert measured["clean_completions"] == len(accepted)
    assert 0 < measured["max_inflight"] <= slots
    assert abs(measured["mean_inflight"]-mean)<1e-6
    complete = sum(clean(r) for r in jobs)
    row = dict(pair=pair, arm=policy, measured_s=right-left, mean_concurrency=mean,
               peak_concurrency=measured["max_inflight"], fraction_at_full_slots=full, steady_clean=len(accepted),
               steady_all=len(middle), steady_per_min=len(accepted)*60/(right-left),
               steady_exits_per_min=len(middle)*60/(right-left),
               steady_by_family=dict(Counter(j["task_group"] for j in accepted)),
               batch_s=trial["makespan_s"], batch_valid=complete,
               batch_clean_per_min=complete*60/trial["makespan_s"],
               cli_fail=trial["failed_claude_agents"], oom=trial["oom_kills"], escapes=trial["escapes"],
               turn_mismatch=sum(j["expected_turns"]!=j["replayed_turns"] or j["extra_requests"]>0 for j in jobs),
               tool_mismatch=sum(not j["tool_counts_match"] for j in jobs),
               recorded_output_match=dict(Counter(str(j["recorded_output_match"]) for j in jobs)),
               cli_mean=trial["agent_wall_mean_s"], cli_median=statistics.median(j["wall_s"] for j in jobs),
               cli_p95=trial["agent_wall_p95_s"], peak_pids=trial["peak_pids"],
               batch_landmarks_s={str(pct): jobs[math.ceil(len(jobs)*pct/100)-1]["end_s"]
                                  for pct in (50,90,95,100)},
               peak_gib=trial["peak_memory_gib"],
               cpu_s=trial["total_cpu_s"], group_times=trial["agent_wall_by_group"],
               bash_by_family=trial["bash_wall_by_group"],
               cpu_psi_some_pct=trial["cpu_psi_some_pct"],
               io_psi_some_pct=trial["io_psi_some_pct"], mem_psi_some_pct=trial["mem_psi_some_pct"])
    if plan["family_counts"].get("qa"):
        row["retrieval"] = trial["retrieval_stats"]
    return row, [(r["trace_id"],r["epoch"]) for r in offer]


def summarize(folder):
    plan = json.loads((folder/"plan.json").read_bytes())
    rows, pairs = [], []
    for pair in range(1, plan["pairs"]+1):
        linux, first_order = read_arm(folder,plan,pair,LINUX)
        managed, second_order = read_arm(folder,plan,pair,MANAGED)
        assert first_order == second_order
        rows.extend([linux,managed])
        fields = {"steady_pct":"steady_per_min", "batch_pct":"batch_clean_per_min",
                  "makespan_pct":"batch_s", "cli_p95_pct":"cli_p95", "cli_median_pct":"cli_median",
                  "cpu_time_pct":"cpu_s", "peak_memory_pct":"peak_gib", "peak_pids_pct":"peak_pids"}
        delta = {key: (managed[field]/linux[field]-1)*100 if linux[field] else None
                 for key, field in fields.items() if field}
        if "retrieval" in linux:
            a, b = linux["retrieval"].get("p95_ms"), managed["retrieval"].get("p95_ms")
            delta["retrieval_p95_pct"] = (b/a-1)*100 if a and b is not None and managed["retrieval"].get("count") else None
        pairs.append(dict(pair=pair,**delta))
    steady = [p["steady_pct"] for p in pairs if p["steady_pct"] is not None]
    result = dict(rows=rows,pairs=pairs,mean_pair_steady_pct=statistics.mean(steady) if steady else None)
    (folder/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path)
    print(json.dumps(summarize(parser.parse_args().folder),indent=2))
