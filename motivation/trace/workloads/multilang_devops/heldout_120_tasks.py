"""120 genuinely distinct held-out engineering tasks (24 per family x 5 families) for unseen scheduler validation.

Zero task-ID or problem-spec overlap with `dsv41-flash-20261126` (80 tasks) or `ds-sustained40-nov27` (40 tasks).
Uses varied multi-TU / multi-package / multi-crate / multi-module / multi-shard sizes to test real generalization.
"""
from __future__ import annotations

from collections import Counter
import itertools
import math
import sys
from typing import Any

import extra_60_tasks as fixture
import record_multilang_devops as recorder

# 24 distinct algorithmic repair cases per language (96 total) + 24 distinct DevOps incident triage tasks = 120 tasks.
# Every oracle runs over multiple fixed test vectors; only the broken starter code + assertions go into workspaces.

CASES: dict[str, list[tuple[str, str, Any]]] = {
    "cpp": [
        ("plateau_len", "Return the length of the longest contiguous run of equal integers, or 0 if empty.",
         lambda v: max((len(list(g)) for _, g in itertools.groupby(v)), default=0)),
        ("signed_energy", "Return the sum of squares of negative entries minus the sum of positive entries.",
         lambda v: sum(a * a for a in v if a < 0) - sum(a for a in v if a > 0)),
        ("valley_count", "Count strict local minima (a > b < c), excluding endpoints.",
         lambda v: sum(a > b < c for a, b, c in zip(v, v[1:], v[2:]))),
        ("alt_sum", "Return alternating sum v[0] - v[1] + v[2] - v[3] + ..., or 0 if empty.",
         lambda v: sum(a if i % 2 == 0 else -a for i, a in enumerate(v))),
        ("second_distinct", "Return the second largest distinct value, or -999 if fewer than 2 distinct values exist.",
         lambda v: sorted(set(v))[-2] if len(set(v)) >= 2 else -999),
        ("zero_distance", "Return the maximum distance from any index to its nearest zero, or -1 if no zero exists.",
         lambda v: max(min(abs(i - z) for z in [j for j, x in enumerate(v) if x == 0]) for i in range(len(v))) if 0 in v else -1),
        ("prefix_max_hits", "Count indices i where v[i] is strictly greater than all previous elements (v[0] counts).",
         lambda v: sum(i == 0 or v[i] > max(v[:i]) for i in range(len(v)))),
        ("suffix_min_hits", "Count indices i where v[i] is strictly smaller than all later elements (last element counts).",
         lambda v: sum(i == len(v) - 1 or v[i] < min(v[i + 1:]) for i in range(len(v)))),
        ("even_run_max", "Return the maximum sum of any contiguous subarray containing only even integers, or 0.",
         lambda v: max([0] + [sum(g) for k, g in itertools.groupby(v, lambda a: a % 2 == 0) if k])),
        ("step_up_sum", "Sum all positive step increases max(0, v[i+1] - v[i]) across adjacent pairs.",
         lambda v: sum(max(0, b - a) for a, b in zip(v, v[1:]))),
        ("drop_count", "Count adjacent pairs where v[i+1] <= v[i] - 2.",
         lambda v: sum(b <= a - 2 for a, b in zip(v, v[1:]))),
        ("bound_pairs", "Count index pairs i < j with |v[i] - v[j]| <= 2.",
         lambda v: sum(abs(a - b) <= 2 for a, b in itertools.combinations(v, 2))),
        ("pivot_excess", "Count elements strictly greater than the integer floor average (sum // n), or 0 if empty.",
         lambda v: sum(a * len(v) > sum(v) for a in v) if v else 0),
        ("nonneg_prefix", "Return the longest prefix length whose cumulative sum never goes negative.",
         lambda v: next((i for i, s in enumerate(itertools.accumulate(v)) if s < 0), len(v))),
        ("sign_flips", "Ignore zeros; count adjacent sign changes among remaining nonzero elements.",
         lambda v: sum((a > 0) != (b > 0) for a, b in zip([x for x in v if x != 0], [x for x in v if x != 0][1:]))),
        ("triple_asc", "Count length-3 contiguous windows strictly increasing (a < b < c).",
         lambda v: sum(a < b < c for a, b, c in zip(v, v[1:], v[2:]))),
        ("mode_freq", "Return the highest frequency of any value, or 0 if empty.",
         lambda v: max(Counter(v).values(), default=0)),
        ("unique_sum", "Return the sum of elements that appear exactly once in the vector.",
         lambda v: sum(a for a, c in Counter(v).items() if c == 1)),
        ("dup_sum", "Return the sum of distinct values that appear at least twice.",
         lambda v: sum(a for a, c in Counter(v).items() if c >= 2)),
        ("max_pair_prod", "Return maximum product v[i]*v[j] over i<j, or 0 if fewer than 2 elements.",
         lambda v: max((a * b for a, b in itertools.combinations(v, 2)), default=0)),
        ("window_span3", "Return the maximum (max - min) across all length-3 contiguous windows, or 0 if len < 3.",
         lambda v: max((max(v[i:i + 3]) - min(v[i:i + 3]) for i in range(len(v) - 2)), default=0)),
        ("mod5_buckets", "Count how many distinct remainders mod 5 (in 0..4, mathematical floor mod) occur.",
         lambda v: len({a % 5 for a in v})),
        ("k_above_3", "Return sum of (v[i] - 3) for all elements > 3.",
         lambda v: sum(a - 3 for a in v if a > 3)),
        ("mirror_matches", "Count indices i < len(v)//2 where v[i] == v[len(v)-1-i].",
         lambda v: sum(v[i] == v[len(v) - 1 - i] for i in range(len(v) // 2))),
    ],
    "go": [
        ("zig_zag_len", "Return longest contiguous subarray length where adjacent differences strictly alternate sign (0 breaks).",
         lambda v: max([0] + [1 if len(v) == 1 else 0] + [
             j - i for i in range(len(v)) for j in range(i + 1, len(v) + 1)
             if all(v[k] != v[k - 1] for k in range(i + 1, j))
             and all((v[k] - v[k - 1]) * (v[k - 1] - v[k - 2]) < 0 for k in range(i + 2, j))
         ]) if v else 0),
        ("pos_deficit", "Return the minimum starting balance >= 0 so all prefix sums stay >= 0.",
         lambda v: max(0, -min(itertools.accumulate(v, initial=0)))),
        ("odd_index_sum", "Return the sum of elements at odd indices (1, 3, 5, ...).",
         lambda v: sum(v[1::2])),
        ("parity_switches", "Count adjacent pairs (v[i], v[i+1]) with different parity (even vs odd).",
         lambda v: sum((a % 2) != (b % 2) for a, b in zip(v, v[1:]))),
        ("cap_runs", "Count maximal contiguous runs where every element is <= 3.",
         lambda v: sum(k for k, _ in itertools.groupby(v, lambda a: a <= 3))),
        ("last_repeat", "Return the largest index i whose value already appeared earlier, or -1.",
         lambda v: max((i for i, a in enumerate(v) if a in v[:i]), default=-1)),
        ("min_positive", "Return the smallest strictly positive element, or -1 if none.",
         lambda v: min((a for a in v if a > 0), default=-1)),
        ("neg_cluster_sum", "Return the most negative (minimum) sum of any maximal contiguous run of negative numbers, or 0.",
         lambda v: min([0] + [sum(g) for k, g in itertools.groupby(v, lambda a: a < 0) if k])),
        ("strict_dominators", "Count indices i such that v[i] >= 2 * v[i-1] (i >= 1, with both > 0).",
         lambda v: sum(a > 0 and b > 0 and b >= 2 * a for a, b in zip(v, v[1:]))),
        ("range_in_0_5", "Count elements satisfying 0 <= x <= 5.",
         lambda v: sum(0 <= a <= 5 for a in v)),
        ("equal_neighbors", "Count adjacent pairs with v[i] == v[i+1].",
         lambda v: sum(a == b for a, b in zip(v, v[1:]))),
        ("max_gain", "Return maximum v[j] - v[i] for i < j, or 0 if non-increasing / len < 2.",
         lambda v: max([0] + [b - a for a, b in itertools.combinations(v, 2)])),
        ("sum_top3", "Return sum of the up to 3 largest elements (0 if empty).",
         lambda v: sum(sorted(v, reverse=True)[:3])),
        ("sum_bottom2", "Return sum of the up to 2 smallest elements (0 if empty).",
         lambda v: sum(sorted(v)[:2])),
        ("distinct_abs", "Count distinct absolute values |x| in the slice.",
         lambda v: len({abs(a) for a in v})),
        ("zero_wrapped", "Count nonzero elements that have a 0 immediately before OR immediately after them.",
         lambda v: sum(v[i] != 0 and ((i > 0 and v[i - 1] == 0) or (i + 1 < len(v) and v[i + 1] == 0)) for i in range(len(v)))),
        ("weighted_diff", "Return sum of (i+1)*(v[i+1]-v[i]) for i=0..len-2.",
         lambda v: sum((i + 1) * (v[i + 1] - v[i]) for i in range(len(v) - 1))),
        ("threshold_cross", "Count transitions where v[i] < 2 and v[i+1] >= 2.",
         lambda v: sum(a < 2 and b >= 2 for a, b in zip(v, v[1:]))),
        ("median_above", "Count elements strictly greater than upper median sorted(v)[len//2], or 0 if empty.",
         lambda v: sum(a > sorted(v)[len(v) // 2] for a in v) if v else 0),
        ("gap_max_sorted", "Sort a copy of v; return max adjacent gap sorted[i+1] - sorted[i], or 0 if len < 2.",
         lambda v: max((b - a for a, b in zip(sorted(v), sorted(v)[1:])), default=0)),
        ("pair_sum_even", "Count index pairs i < j whose sum v[i] + v[j] is even.",
         lambda v: sum((a + b) % 2 == 0 for a, b in itertools.combinations(v, 2))),
        ("first_neg_after_pos", "Return first index i > 0 with v[i] < 0 and v[i-1] > 0, or -1.",
         lambda v: next((i for i in range(1, len(v)) if v[i] < 0 and v[i - 1] > 0), -1)),
        ("bounded_prefix_k", "Return largest prefix length whose sum of absolute values is <= 10.",
         lambda v: max((i for i in range(len(v) + 1) if sum(abs(x) for x in v[:i]) <= 10), default=0)),
        ("freq_ge2_count", "Count how many distinct values appear 2 or more times.",
         lambda v: sum(c >= 2 for c in Counter(v).values())),
    ],
    "rust": [
        ("stride_sum", "Return sum of elements at indices divisible by 3 (0, 3, 6, ...).",
         lambda v: sum(v[::3])),
        ("trimmed_sum", "Remove one copy of min and one copy of max and sum the rest (0 if len <= 2).",
         lambda v: sum(sorted(v)[1:-1]) if len(v) > 2 else 0),
        ("abs_delta_sum", "Return sum of |v[i+1] - v[i]| across adjacent elements.",
         lambda v: sum(abs(b - a) for a, b in zip(v, v[1:]))),
        ("peak_index", "Return the first index of the maximum value, or -1 if empty.",
         lambda v: v.index(max(v)) if v else -1),
        ("last_min_index", "Return the last index of the minimum value, or -1 if empty.",
         lambda v: max(i for i, a in enumerate(v) if a == min(v)) if v else -1),
        ("nondec_len", "Return length of longest contiguous non-decreasing subarray (v[i] <= v[i+1]).",
         lambda v: max([0] + [j - i for i in range(len(v)) for j in range(i + 1, len(v) + 1)
                              if all(v[k] <= v[k + 1] for k in range(i, j - 1))])),
        ("strict_desc_len", "Return length of longest contiguous strictly decreasing subarray (v[i] > v[i+1]).",
         lambda v: max([0] + [j - i for i in range(len(v)) for j in range(i + 1, len(v) + 1)
                              if all(v[k] > v[k + 1] for k in range(i, j - 1))])),
        ("quad_window_max", "Return maximum sum of any length-4 contiguous window, or 0 if len < 4.",
         lambda v: max((sum(v[i:i + 4]) for i in range(len(v) - 3)), default=0)),
        ("balanced_parity_pref", "Count nonempty prefixes having equal counts of even and odd integers.",
         lambda v: sum(sum(x % 2 == 0 for x in v[:i]) * 2 == i for i in range(1, len(v) + 1))),
        ("pos_minus_neg_cnt", "Return (count of positive elements) minus (count of negative elements); zeros ignored.",
         lambda v: sum(1 for a in v if a > 0) - sum(1 for a in v if a < 0)),
        ("sum_of_max2_adj", "Return max(v[i] + v[i+1]) over adjacent pairs, or 0 if len < 2.",
         lambda v: max((a + b for a, b in zip(v, v[1:])), default=0)),
        ("zero_island_max", "Return length of longest contiguous run of zeros.",
         lambda v: max((len(list(g)) for k, g in itertools.groupby(v, lambda a: a == 0) if k), default=0)),
        ("clip_diff_sum", "Clamp each element to [0, 4] and return sum of squared clipped values.",
         lambda v: sum(min(4, max(0, a)) ** 2 for a in v)),
        ("div3_count", "Count elements divisible by 3 (including 0 and negative multiples).",
         lambda v: sum(a % 3 == 0 for a in v)),
        ("pair_gt_6", "Count index pairs i < j with v[i] + v[j] > 6.",
         lambda v: sum(a + b > 6 for a, b in itertools.combinations(v, 2))),
        ("prefix_parity_xor", "Count nonempty prefixes whose sum is odd.",
         lambda v: sum(s % 2 != 0 for s in itertools.accumulate(v))),
        ("suffix_pos_len", "Return length of the longest suffix consisting solely of strictly positive numbers.",
         lambda v: next((i for i, a in enumerate(reversed(v)) if a <= 0), len(v))),
        ("distinct_pairs_eq", "Count index pairs i < j with v[i] == v[j].",
         lambda v: sum(a == b for a, b in itertools.combinations(v, 2))),
        ("max_abs_prefix", "Return max |prefix_sum| over all nonempty prefixes, or 0 if empty.",
         lambda v: max((abs(s) for s in itertools.accumulate(v)), default=0)),
        ("monotone_blocks", "Count transitions where adjacent step direction changes from up (<) to down (>) ignoring equal pairs.",
         lambda v: sum(a > 0 and b < 0 for a, b in zip(
             [y - x for x, y in zip(v, v[1:]) if y != x],
             [y - x for x, y in zip(v, v[1:]) if y != x][1:],
         ))),
        ("weighted_pos_idx", "Sum (i+1) for every index i where v[i] > 0.",
         lambda v: sum(i + 1 for i, a in enumerate(v) if a > 0)),
        ("first_ge_prev_sum", "Return first index i >= 1 where v[i] >= sum(v[:i]), or -1.",
         lambda v: next((i for i in range(1, len(v)) if v[i] >= sum(v[:i])), -1)),
        ("min_adj_diff", "Return minimum |v[i+1] - v[i]| across adjacent pairs, or -1 if len < 2.",
         lambda v: min((abs(b - a) for a, b in zip(v, v[1:])), default=-1)),
        ("span_nonzero", "Return distance between first and last nonzero indices (last - first), or -1 if no nonzero.",
         lambda v: (max(i for i, a in enumerate(v) if a != 0) - min(i for i, a in enumerate(v) if a != 0))
         if any(a != 0 for a in v) else -1),
    ],
    "node": [
        ("window_min_max", "Return the maximum over all length-3 windows of the window minimum, or 0 if len < 3.",
         lambda v: max((min(v[i:i + 3]) for i in range(len(v) - 2)), default=0)),
        ("cum_neg_count", "Count nonempty prefixes whose cumulative sum is strictly negative.",
         lambda v: sum(s < 0 for s in itertools.accumulate(v))),
        ("step_flat_count", "Count adjacent pairs where |v[i+1] - v[i]| <= 1.",
         lambda v: sum(abs(b - a) <= 1 for a, b in zip(v, v[1:]))),
        ("tail_even_len", "Return length of longest suffix of even integers.",
         lambda v: next((i for i, a in enumerate(reversed(v)) if a % 2 != 0), len(v))),
        ("head_odd_len", "Return length of longest prefix of odd integers.",
         lambda v: next((i for i, a in enumerate(v) if a % 2 == 0), len(v))),
        ("pos_ratio_pct", "Return integer floor(100 * count(x > 0) / len(v)), or 0 if empty.",
         lambda v: (100 * sum(a > 0 for a in v)) // len(v) if v else 0),
        ("pair_prod_neg", "Count index pairs i < j with v[i] * v[j] < 0.",
         lambda v: sum(a * b < 0 for a, b in itertools.combinations(v, 2))),
        ("sum_even_vals", "Return sum of all even-valued elements.",
         lambda v: sum(a for a in v if a % 2 == 0)),
        ("sum_odd_vals", "Return sum of all odd-valued elements.",
         lambda v: sum(a for a in v if a % 2 != 0)),
        ("max_window2_diff", "Return max(v[i+1] - v[i]) over adjacent pairs, or -999 if len < 2.",
         lambda v: max((b - a for a, b in zip(v, v[1:])), default=-999)),
        ("min_window2_sum", "Return min(v[i] + v[i+1]) over adjacent pairs, or 0 if len < 2.",
         lambda v: min((a + b for a, b in zip(v, v[1:])), default=0)),
        ("unique_count", "Return count of distinct integers in the array.",
         lambda v: len(set(v))),
        ("singleton_count", "Count values that appear exactly once.",
         lambda v: sum(c == 1 for c in Counter(v).values())),
        ("max_idx_gap_eq", "Return maximum index distance j - i among pairs with v[i] == v[j], or -1 if all distinct.",
         lambda v: max((j - i for i in range(len(v)) for j in range(i + 1, len(v)) if v[i] == v[j]), default=-1)),
        ("running_max_sum", "Return sum of running maximums max(v[0..i]) for i=0..len-1 (0 if empty).",
         lambda v: sum(itertools.accumulate(v, max))),
        ("running_min_sum", "Return sum of running minimums min(v[0..i]) for i=0..len-1 (0 if empty).",
         lambda v: sum(itertools.accumulate(v, min))),
        ("strict_peak_sum", "Return sum of all strict local maxima (excluding endpoints).",
         lambda v: sum(b for a, b, c in zip(v, v[1:], v[2:]) if a < b > c)),
        ("zero_split_max", "Split by zeros into contiguous nonzero segments; return max segment sum (0 if none).",
         lambda v: max([0] + [sum(g) for k, g in itertools.groupby(v, lambda a: a != 0) if k])),
        ("above_first_cnt", "Count elements strictly greater than v[0], or 0 if empty.",
         lambda v: sum(a > v[0] for a in v[1:]) if v else 0),
        ("below_last_cnt", "Count elements strictly smaller than v[-1], or 0 if empty.",
         lambda v: sum(a < v[-1] for a in v[:-1]) if v else 0),
        ("weighted_abs_sum", "Return sum of (i+1) * |v[i]|.",
         lambda v: sum((i + 1) * abs(a) for i, a in enumerate(v))),
        ("k_pairs_sum_4", "Count index pairs i < j with v[i] + v[j] == 4.",
         lambda v: sum(a + b == 4 for a, b in itertools.combinations(v, 2))),
        ("first_drop_idx", "Return smallest index i >= 1 with v[i] < v[i-1], or -1 if non-decreasing.",
         lambda v: next((i for i in range(1, len(v)) if v[i] < v[i - 1]), -1)),
        ("clamp_neg3_3", "Clamp every element to [-3, 3] and return total sum.",
         lambda v: sum(min(3, max(-3, a)) for a in v)),
    ],
}

# 24 brand-new DevOps incident codes/services/zones/teams with varied shard counts (2-3) and error counts (21-79)
DEVOPS_CODES = [
    "LEASE_LOST", "QUORUM_SPLIT", "COMPACT_STALL", "INDEX_CORRUPT", "FD_EXHAUSTED", "SOCK_BACKLOG",
    "CERT_MISMATCH", "DNS_SERVFAIL", "LOCK_DEADLOCK", "POOL_STARVED", "SNAPSHOT_FAIL", "RING_DESYNC",
    "CACHE_STAMPEDE", "CLOCK_SKEW", "DISK_RO_MOUNT", "OOM_REAPER", "HEARTBEAT_MISS", "SCHEMA_DRIFT",
    "RPC_TIMEOUT", "TXN_CONFLICT", "GC_PAUSE_HI", "PIPE_BROKEN", "QUOTA_EXCEED", "AUTH_EXPIRED",
]

VECTORS = [
    [],
    [0],
    [4, 4, 4, 1],
    [5, -2, 0, 3, 3, -4, 7],
    [8, -1, 6, 0, 2, -3, 1, 0],
    [-5, -2, -9],
    [1, 0, 2, 0, 1, 6, 6, 4],
    [2, 5, 1, 4, 0, 3],
]

STAGE_FN = {
    "cpp": fixture.stage_cpp_extra,
    "go": fixture.stage_go_extra,
    "rust": fixture.stage_rust_extra,
    "node": fixture.stage_node_extra,
    "devops": fixture.stage_devops_extra,
}


def install() -> list[tuple[str, Any]]:
    ids: list[tuple[str, Any]] = []
    for i in range(24):
        for family, specs in CASES.items():
            name, desc, oracle = specs[i]
            tid = f"{family}_ho_{name}"
            checks = [(",".join(map(str, v)), int(oracle(v))) for v in VECTORS]
            if family == "cpp":
                fixture.CPP_EXTRA_SPECS[tid] = dict(
                    tus=8 + (i % 8),  # varied 8..15 translation units
                    desc=desc,
                    hdr="#pragma once\n#include <vector>\nint metric(std::vector<int> x);\n",
                    src='#include "engine.hpp"\nint metric(std::vector<int> x) { return static_cast<int>(x.size()); }\n',
                    tst='#include "engine.hpp"\n#include <cassert>\nint main() {\n'
                    + "\n".join(f"  assert(metric({{{v}}}) == {n});" for v, n in checks)
                    + "\n  return 0;\n}\n",
                )
            elif family == "go":
                fixture.GO_EXTRA_SPECS[tid] = dict(
                    pkgs=7 + (i % 7),  # varied 7..13 packages
                    desc=desc,
                    code="package core\nfunc Metric(x []int) int { return len(x) }\n",
                    test='package core\nimport "testing"\nfunc TestCases(t *testing.T) {\n'
                    + "\n".join(
                        f'  if got := Metric([]int{{{v}}}); got != {n} {{ t.Errorf("case {ci}: got %d want {n}", got) }}'
                        for ci, (v, n) in enumerate(checks)
                    )
                    + "\n}\n",
                )
            elif family == "rust":
                fixture.RUST_EXTRA_SPECS[tid] = dict(
                    crates=6 + (i % 5),  # varied 6..10 crates
                    desc=desc,
                    lib="pub fn metric(x: &[i32]) -> i32 { x.len() as i32 }\n"
                    "#[cfg(test)]\nmod tests {\n  use super::*;\n  #[test]\n  fn cases() {\n"
                    + "\n".join(f"    assert_eq!(metric(&[{v}]), {n});" for v, n in checks)
                    + "\n  }\n}\n",
                )
            else:
                fixture.NODE_EXTRA_SPECS[tid] = dict(
                    files=9 + (i % 7),  # varied 9..15 test/module files
                    desc=desc,
                    src="export function metric(x) { return x.length; }\n",
                    tst="import test from 'node:test';\nimport assert from 'node:assert/strict';\n"
                    "import { metric } from '../src/app.mjs';\n"
                    "test('metric', () => {\n"
                    + "\n".join(f"  assert.equal(metric([{v}]), {n});" for v, n in checks)
                    + "\n});\n",
                )
            ids.append((tid, STAGE_FN[family]))

        code = DEVOPS_CODES[i]
        tid = f"devops_ho_{code.lower()}"
        n_shards = 2 if (i % 3 != 2) else 3  # varied 2..3 compressed zstd log shards
        err_cnt = 21 + ((i * 11) % 59)
        fixture.DEVOPS_EXTRA_CONFIGS[tid] = (
            f"svc-ho-{code.lower()}",
            code,
            f"zone-ho-{(i % 6) + 1}",
            f"sre-team-{(i % 9) + 1}",
            err_cnt,
            n_shards,
        )
        ids.append((tid, STAGE_FN["devops"]))

    assert len(ids) == 120, f"Expected 120 held-out tasks, got {len(ids)}"
    assert len({t for t, _ in ids}) == 120, "Duplicate held-out task IDs"
    return ids


if __name__ == "__main__":
    new_catalog = install()
    name = sys.argv[1] if len(sys.argv) > 1 else "ds-heldout120-dec04"
    workers = sys.argv[2] if len(sys.argv) > 2 else "12"
    extra = sys.argv[3:]
    recorder.TASK_CATALOG = new_catalog
    sys.argv = [sys.argv[0], "--name", name, "--workers", workers, *extra]
    recorder.main()
