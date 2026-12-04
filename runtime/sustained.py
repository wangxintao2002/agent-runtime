"""Metrics for a fixed, finite backlog with immediate completion-driven refill."""
from collections import Counter


def summarize_sustained(rows, slots, end_rank=None):
    starts = sorted(r["start_s"] for r in rows)
    ends = sorted(r["end_s"] for r in rows)
    # Fix both endpoints by completion rank before comparing policies.
    begin = max(starts[slots-1], ends[slots-1])
    if end_rank is None:
        end_rank = len(rows) - 2 * slots
    if not slots < end_rank <= len(rows) - slots:
        raise ValueError("The measurement ranks must exclude startup and drain")
    end = ends[end_rank - 1]
    if not end > begin:
        raise ValueError("No steady-state observation interval")
    observed = [r for r in rows if begin < r["end_s"] <= end]
    valid = [r for r in observed if r["returncode"] == 0
             and r["replayed_turns"] == r["expected_turns"] and not r["extra_requests"]
             and r["tool_counts_match"] and r["recorded_output_match"] is True]
    duration = end - begin
    area = sum(max(0, min(r["end_s"], end) - max(r["start_s"], begin)) for r in rows)
    events = sorted([(r["start_s"], 1) for r in rows] + [(r["end_s"], -1) for r in rows])
    active = peak = 0
    for _, change in events:
        active += change
        peak = max(peak, active)
    return dict(start_s=begin, end_s=end, duration_s=duration, completions=len(observed),
                clean_completions=len(valid), clean_per_min=len(valid)*60/duration,
                mean_inflight=area/duration, max_inflight=peak,
                counts_by_family=dict(Counter(r["task_group"] for r in valid)))


def drive_closed_loop(staged, worker, slots, seed, mode):
    """Offer equal numbers per family and never run the same recorded task twice concurrently."""
    from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
    import random
    import time
    rng = random.Random(seed)
    pending = []
    for epoch in sorted({j["epoch"] for j in staged}):
        buckets = {}
        for item in staged:
            if item["epoch"] == epoch:
                buckets.setdefault(item["family"], []).append(item)
        for items in buckets.values():
            rng.shuffle(items)
        while any(buckets.values()):
            families = list(buckets)
            rng.shuffle(families)
            for family in families:
                if buckets[family]:
                    pending.append(buckets[family].pop())
    for i,item in enumerate(pending):
        item["offer_rank"] = i
    started = time.monotonic()
    active = {}
    busy_ids = set()
    outcomes = []
    with ThreadPoolExecutor(max_workers=slots) as ex:
        while pending or active:
            while pending and len(active) < slots:
                index = next((i for i,j in enumerate(pending) if j["trace_id"] not in busy_ids), None)
                if index is None:
                    break
                item = pending.pop(index)
                busy_ids.add(item["trace_id"])
                active[ex.submit(worker, item)] = item
            done, _ = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                item = active.pop(future)
                busy_ids.remove(item["trace_id"])
                data = future.result()
                outcomes.append(dict(data, trace_id=item["trace_id"], epoch=item["epoch"],
                                     offer_rank=item["offer_rank"]))
                if len(outcomes) % 48 == 0:
                    print(f"{mode}: {len(outcomes)}/{len(staged)} completed in {time.monotonic()-started:.1f}s", flush=True)
    return outcomes
