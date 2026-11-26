#!/usr/bin/env python3
"""Real Claude Code (`v2.1.310`) + DeepSeek v4.1 Flash (`deepseek-flash[1m]`) Recorder
for Multi-Language Engineering (C++17/CMake+Ninja, Go, Rust Cargo, Node.js) & DevOps Triage Agents.

Produces 20 authentic, self-contained, offline-replayable real-LLM trajectories in the EXACT same
on-disk contract (`requests/0001..NNNN`, `events.jsonl`, `metadata.json`, `summary.json`,
`prompt.txt`, `workspace/`) as the 537-task corpus so they replay natively inside `AgentOSRuntime`.

Never prints API keys; reads `DS_API_KEY` or `DEEPSEEK_API_KEY` strictly from the authorized shell env.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import threading
import time
import uuid
from typing import Any

HERE = Path(__file__).resolve().parent
TRACE_ROOT = HERE.parents[1]
COMMON = TRACE_ROOT / "common"
if str(COMMON) not in sys.path:
    sys.path.insert(0, str(COMMON))

from launch import MODEL, child_environment  # noqa: E402
from record import Recorder, save  # noqa: E402

OUT_BASE = TRACE_ROOT / "runs" / "multilang_devops"

TOOL_DIRS = [
    "/home/wxt/.local/bin",
    "/home/wxt/.nvm/versions/node/v20.20.2/bin",
    "/home/wxt/.local/go/bin",
    "/home/wxt/.cargo/bin",
    "/home/wxt/miniconda3/bin",
    "/usr/local/bin",
    "/usr/bin",
    "/bin",
]


def _base_path() -> str:
    return ":".join(TOOL_DIRS)


def _git_init_commit(ws: Path) -> None:
    subprocess.run(["git", "-C", str(ws), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(ws), "config", "user.email", "agentos@local"], check=True)
    subprocess.run(["git", "-C", str(ws), "config", "user.name", "AgentOS"], check=True)
    subprocess.run(["git", "-C", str(ws), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(ws), "commit", "-q", "-m", "initial snapshot"], check=True)


# =============================================================================
# Family A: C++17 CMake + Ninja Multi-TU Real Engineering Tasks (4 tasks)
# =============================================================================

def _stage_cpp_task(ws: Path, variant: str) -> tuple[str, str]:
    """Create a realistic 14-TU C++17 CMake+Ninja project with a real failing test suite."""
    src = ws / "src"
    inc = ws / "include"
    tst = ws / "tests"
    for d in (src, inc, tst):
        d.mkdir(parents=True, exist_ok=True)

    # 12 compute/support translation units so `ninja` performs genuine multi-process C++17 compilation
    tu_names = [f"mod_{i:02d}" for i in range(12)]
    for i, name in enumerate(tu_names):
        (inc / f"{name}.hpp").write_text(
            f"#pragma once\n#include <cstdint>\n#include <vector>\n#include <string>\n"
            f"namespace core_{i:02d} {{\n"
            f"uint64_t digest_block(const std::vector<uint64_t>& data, uint64_t salt);\n"
            f"std::vector<double> smooth_series(const std::vector<double>& xs, int win);\n"
            f"}}\n",
            encoding="utf-8",
        )
        (src / f"{name}.cpp").write_text(
            f'#include "{name}.hpp"\n#include <algorithm>\n#include <cmath>\n#include <numeric>\n#include <map>\n'
            f"namespace core_{i:02d} {{\n"
            f"uint64_t digest_block(const std::vector<uint64_t>& data, uint64_t salt) {{\n"
            f"  uint64_t h = 1469598103934665603ULL ^ salt ^ {i + 17}ULL;\n"
            f"  for (auto v : data) {{ h ^= v; h *= 1099511628211ULL; h ^= (h >> 23); }}\n"
            f"  return h;\n}}\n"
            f"std::vector<double> smooth_series(const std::vector<double>& xs, int win) {{\n"
            f"  std::vector<double> out(xs.size(), 0.0);\n"
            f"  int w = std::max(1, win);\n"
            f"  for (size_t k = 0; k < xs.size(); ++k) {{\n"
            f"    size_t lo = k + 1 > (size_t)w ? k + 1 - (size_t)w : 0;\n"
            f"    double s = std::accumulate(xs.begin() + lo, xs.begin() + k + 1, 0.0);\n"
            f"    out[k] = s / double(k - lo + 1);\n  }}\n  return out;\n}}\n"
            f"}}\n",
            encoding="utf-8",
        )

    if variant == "cpp_ringbuf":
        (inc / "engine.hpp").write_text(
            "#pragma once\n#include <cstddef>\n#include <cstdint>\n#include <vector>\n"
            "class RingMetrics {\n"
            "  std::vector<int64_t> buf_;\n"
            "  size_t head_ = 0, count_ = 0;\n"
            "public:\n"
            "  explicit RingMetrics(size_t cap);\n"
            "  void push(int64_t v);\n"
            "  size_t size() const;\n"
            "  int64_t oldest() const;\n"
            "  int64_t newest() const;\n"
            "  double mean() const;\n"
            "};\n",
            encoding="utf-8",
        )
        # Bug: head_ wrap-around overwrites wrong slot and oldest() returns buf_[0] instead of oldest ring index!
        (src / "engine.cpp").write_text(
            '#include "engine.hpp"\n#include <stdexcept>\n'
            "RingMetrics::RingMetrics(size_t cap) : buf_(cap == 0 ? 1 : cap, 0) {}\n"
            "void RingMetrics::push(int64_t v) {\n"
            "  buf_[head_] = v;\n"
            "  head_ = (head_ + 1) % buf_.size();\n"
            "  if (count_ < buf_.size()) count_++;\n"
            "}\n"
            "size_t RingMetrics::size() const { return count_; }\n"
            "int64_t RingMetrics::oldest() const {\n"
            "  if (count_ == 0) throw std::runtime_error(\"empty\");\n"
            "  return buf_[0]; // BUG: wrong after wrap-around!\n"
            "}\n"
            "int64_t RingMetrics::newest() const {\n"
            "  if (count_ == 0) throw std::runtime_error(\"empty\");\n"
            "  return buf_[head_ == 0 ? 0 : head_ - 1]; // BUG when head_ == 0!\n"
            "}\n"
            "double RingMetrics::mean() const {\n"
            "  if (count_ == 0) return 0.0;\n"
            "  int64_t s = 0;\n"
            "  for (size_t i = 0; i < count_; ++i) s += buf_[i];\n"
            "  return double(s) / double(buf_.size()); // BUG: divides by cap instead of count_!\n"
            "}\n",
            encoding="utf-8",
        )
        test_body = (
            '#include "engine.hpp"\n#include "mod_00.hpp"\n#include <cassert>\n#include <cmath>\n#include <iostream>\n'
            "int main() {\n"
            "  RingMetrics rm(3);\n"
            "  rm.push(10); rm.push(20);\n"
            "  assert(rm.size() == 2);\n"
            "  assert(std::fabs(rm.mean() - 15.0) < 1e-9);\n"
            "  assert(rm.oldest() == 10 && rm.newest() == 20);\n"
            "  rm.push(30);\n"
            "  assert(rm.newest() == 30 && rm.oldest() == 10);\n"
            "  rm.push(40); // wraps! now holds [20, 30, 40]\n"
            "  assert(rm.size() == 3);\n"
            "  assert(rm.oldest() == 20);\n"
            "  assert(rm.newest() == 40);\n"
            "  assert(std::fabs(rm.mean() - 30.0) < 1e-9);\n"
            "  std::cout << \"ALL_CPP_RINGBUF_TESTS_PASSED\\n\"; return 0;\n}\n"
        )
        desc = "Fix the ring buffer wrap-around, newest/oldest indexing, and mean calculation bugs in RingMetrics."

    elif variant == "cpp_kvstore":
        (inc / "engine.hpp").write_text(
            "#pragma once\n#include <map>\n#include <optional>\n#include <string>\n#include <vector>\n"
            "class MiniKV {\n"
            "  std::map<std::string, std::optional<std::string>> log_;\n"
            "public:\n"
            "  void put(const std::string& k, const std::string& v);\n"
            "  void del(const std::string& k);\n"
            "  std::optional<std::string> get(const std::string& k) const;\n"
            "  std::vector<std::string> scan_prefix(const std::string& prefix) const;\n"
            "  size_t live_count() const;\n"
            "};\n",
            encoding="utf-8",
        )
        (src / "engine.cpp").write_text(
            '#include "engine.hpp"\n'
            "void MiniKV::put(const std::string& k, const std::string& v) { log_[k] = v; }\n"
            "void MiniKV::del(const std::string& k) { log_[k] = std::nullopt; }\n"
            "std::optional<std::string> MiniKV::get(const std::string& k) const {\n"
            "  auto it = log_.find(k);\n"
            "  if (it == log_.end()) return std::nullopt;\n"
            "  return it->second;\n"
            "}\n"
            "std::vector<std::string> MiniKV::scan_prefix(const std::string& prefix) const {\n"
            "  std::vector<std::string> res;\n"
            "  for (const auto& [k, v] : log_) {\n"
            "    if (k.find(prefix) != std::string::npos) res.push_back(k); // BUG: matches substring + includes tombstones!\n"
            "  }\n"
            "  return res;\n"
            "}\n"
            "size_t MiniKV::live_count() const { return log_.size(); } // BUG: counts tombstones!\n",
            encoding="utf-8",
        )
        test_body = (
            '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\n'
            "int main() {\n"
            "  MiniKV kv;\n"
            "  kv.put(\"app/a\", \"1\"); kv.put(\"app/b\", \"2\"); kv.put(\"xapp/c\", \"3\");\n"
            "  kv.del(\"app/b\");\n"
            "  assert(!kv.get(\"app/b\").has_value());\n"
            "  assert(kv.live_count() == 2);\n"
            "  auto keys = kv.scan_prefix(\"app/\");\n"
            "  assert(keys.size() == 1 && keys[0] == \"app/a\");\n"
            "  std::cout << \"ALL_CPP_KVSTORE_TESTS_PASSED\\n\"; return 0;\n}\n"
        )
        desc = "Fix tombstone handling in live_count() and prefix-matching/tombstone filtering in scan_prefix()."

    elif variant == "cpp_json_query":
        (inc / "engine.hpp").write_text(
            "#pragma once\n#include <string>\n#include <vector>\n"
            "std::vector<std::string> split_csv_quoted(const std::string& line);\n"
            "std::string normalize_path(const std::string& path);\n",
            encoding="utf-8",
        )
        (src / "engine.cpp").write_text(
            '#include "engine.hpp"\n#include <sstream>\n'
            "std::vector<std::string> split_csv_quoted(const std::string& line) {\n"
            "  std::vector<std::string> out;\n"
            "  std::string cur;\n"
            "  for (char c : line) {\n"
            "    if (c == ',') { out.push_back(cur); cur.clear(); } else { cur.push_back(c); }\n"
            "  }\n"
            "  out.push_back(cur); // BUG: ignores double-quoted fields containing commas!\n"
            "  return out;\n"
            "}\n"
            "std::string normalize_path(const std::string& path) {\n"
            "  return path; // BUG: does not resolve '.' or '..' or duplicate slashes!\n"
            "}\n",
            encoding="utf-8",
        )
        test_body = (
            '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\n'
            "int main() {\n"
            '  auto cols = split_csv_quoted("a,\\"b,c\\",d");\n'
            '  assert(cols.size() == 3 && cols[0] == "a" && cols[1] == "b,c" && cols[2] == "d");\n'
            '  assert(normalize_path("/a//b/./c/../d") == "/a/b/d");\n'
            '  assert(normalize_path("/../../x") == "/x");\n'
            '  std::cout << "ALL_CPP_PARSER_TESTS_PASSED\\n"; return 0;\n}\n'
        )
        desc = "Fix quoted CSV field splitting and POSIX path normalization in src/engine.cpp."

    else:  # cpp_scheduler_sim
        (inc / "engine.hpp").write_text(
            "#pragma once\n#include <string>\n#include <vector>\n"
            "struct Job { std::string id; int priority; int arrival; int duration; };\n"
            "std::vector<std::string> schedule_order(std::vector<Job> jobs);\n",
            encoding="utf-8",
        )
        (src / "engine.cpp").write_text(
            '#include "engine.hpp"\n#include <algorithm>\n'
            "std::vector<std::string> schedule_order(std::vector<Job> jobs) {\n"
            "  // BUG: ignores arrival times and breaks ties by duration descending instead of priority desc, arrival asc, id asc\n"
            "  std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.priority < b.priority; });\n"
            "  std::vector<std::string> out;\n"
            "  for (auto& j : jobs) out.push_back(j.id);\n"
            "  return out;\n"
            "}\n",
            encoding="utf-8",
        )
        test_body = (
            '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\n'
            "int main() {\n"
            '  // Non-preemptive priority scheduler: at current time t, pick ready job (arrival <= t)\n'
            '  // with highest priority (tie-break: earliest arrival, then lexicographical id).\n'
            '  std::vector<Job> jobs = {{"j1", 1, 0, 5}, {"j2", 10, 1, 2}, {"j3", 5, 2, 1}, {"j4", 10, 1, 1}};\n'
            '  auto ord = schedule_order(jobs);\n'
            '  // t=0: only j1 ready -> runs [0,5]. At t=5: j2,j3,j4 ready -> j2 (prio 10, arr 1, id "j2" < "j4"), then j4, then j3\n'
            '  assert((ord == std::vector<std::string>{"j1", "j2", "j4", "j3"}));\n'
            '  std::cout << "ALL_CPP_SCHED_TESTS_PASSED\\n"; return 0;\n}\n'
        )
        desc = "Implement correct non-preemptive ready-queue priority scheduling in src/engine.cpp."

    (tst / "test_engine.cpp").write_text(test_body, encoding="utf-8")
    srcs_list = " ".join([f"src/{n}.cpp" for n in tu_names] + ["src/engine.cpp", "tests/test_engine.cpp"])
    (ws / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.16)\n"
        f"project({variant} LANGUAGES CXX)\n"
        "set(CMAKE_CXX_STANDARD 17)\n"
        "set(CMAKE_CXX_FLAGS \"-O2 -Wall\")\n"
        "include_directories(include)\n"
        f"add_executable(run_tests {srcs_list})\n",
        encoding="utf-8",
    )
    _git_init_commit(ws)
    prompt = (
        f"This is a C++17 CMake+Ninja repository ({variant}). {desc}\n"
        "First configure and build with `cmake -G Ninja -B build && ninja -C build && ./build/run_tests` "
        "to reproduce the test failure. Then inspect `include/engine.hpp`, `src/engine.cpp`, and `tests/test_engine.cpp`, "
        "fix the bug in `src/engine.cpp`, rebuild cleanly with `ninja -C build`, and run `./build/run_tests` to confirm it passes. "
        "Do not modify `tests/test_engine.cpp` or `CMakeLists.txt`."
    )
    return prompt, "cpp"


# =============================================================================
# Family B: Go 1.26 Multi-Package Real Engineering Tasks (4 tasks)
# =============================================================================

def _stage_go_task(ws: Path, variant: str) -> tuple[str, str]:
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "go.mod").write_text(f"module example.com/{variant}\n\ngo 1.21\n", encoding="utf-8")

    # 10 real companion packages with CPU-bearing deterministic unit tests so `go test ./...` scales across cores
    for i in range(10):
        pkg = ws / f"pkg{i:02d}"
        pkg.mkdir()
        (pkg / "work.go").write_text(
            f"package pkg{i:02d}\n"
            f"import \"crypto/sha256\"\n"
            f"func HashChain(n int) [32]byte {{\n"
            f"  var b [32]byte\n  b[0] = byte({i + 1})\n"
            f"  for k := 0; k < n; k++ {{ b = sha256.Sum256(b[:]) }}\n  return b\n}}\n",
            encoding="utf-8",
        )
        (pkg / "work_test.go").write_text(
            f"package pkg{i:02d}\nimport \"testing\"\n"
            f"func TestHashChain(t *testing.T) {{\n"
            f"  h := HashChain(45000)\n  if h[0] == 0 && h[1] == 0 && h[2] == 0 {{ t.Fatal(\"zero\") }}\n}}\n",
            encoding="utf-8",
        )

    core = ws / "core"
    core.mkdir()
    if variant == "go_ratelimit":
        (core / "limiter.go").write_text(
            "package core\n"
            "type Bucket struct { Cap float64; Rate float64; Tokens float64; LastMs int64 }\n"
            "func NewBucket(cap, ratePerSec float64, nowMs int64) *Bucket {\n"
            "  return &Bucket{Cap: cap, Rate: ratePerSec, Tokens: cap, LastMs: nowMs}\n"
            "}\n"
            "func (b *Bucket) Allow(nowMs int64, cost float64) bool {\n"
            "  // BUG: ignores negative elapsed, forgets to cap Tokens at Cap, and deducts even when denied!\n"
            "  dt := float64(nowMs-b.LastMs) / 1000.0\n"
            "  b.Tokens += dt * b.Rate\n"
            "  b.LastMs = nowMs\n"
            "  b.Tokens -= cost\n"
            "  return b.Tokens >= 0\n"
            "}\n",
            encoding="utf-8",
        )
        (core / "limiter_test.go").write_text(
            "package core\nimport \"testing\"\n"
            "func TestTokenBucket(t *testing.T) {\n"
            "  b := NewBucket(5, 2, 1000)\n"
            "  if !b.Allow(1000, 4) { t.Fatal(\"should allow 4\") }\n"
            "  if b.Allow(1000, 2) { t.Fatal(\"should deny 2 when only 1 left\") }\n"
            "  // Denied request must NOT consume the remaining 1 token!\n"
            "  if !b.Allow(1000, 1) { t.Fatal(\"remaining 1 token was leaked by denied call\") }\n"
            "  // Long idle must cap refill at Cap=5\n"
            "  if !b.Allow(20000, 5) { t.Fatal(\"should refill to cap 5\") }\n"
            "  if b.Allow(20000, 1) { t.Fatal(\"exceeded capacity cap\") }\n"
            "}\n",
            encoding="utf-8",
        )
        desc = "Fix token bucket refill capping, non-negative elapsed handling, and token preservation on denied requests in core/limiter.go."
    elif variant == "go_dag_exec":
        (core / "dag.go").write_text(
            "package core\nimport \"errors\"\n"
            "func TopoSort(nodes []string, edges [][2]string) ([]string, error) {\n"
            "  // BUG: returns input order without respecting edges or detecting cycles!\n"
            "  _ = edges\n  if len(nodes) == 0 { return nil, errors.New(\"empty\") }\n  return nodes, nil\n"
            "}\n",
            encoding="utf-8",
        )
        (core / "dag_test.go").write_text(
            "package core\nimport (\"reflect\"; \"testing\")\n"
            "func TestTopoSort(t *testing.T) {\n"
            "  got, err := TopoSort([]string{\"c\", \"a\", \"b\"}, [][2]string{{\"a\", \"b\"}, {\"b\", \"c\"}})\n"
            "  if err != nil || !reflect.DeepEqual(got, []string{\"a\", \"b\", \"c\"}) { t.Fatalf(\"got %v %v\", got, err) }\n"
            "  got2, err := TopoSort([]string{\"b\", \"a\"}, nil)\n"
            "  if err != nil || !reflect.DeepEqual(got2, []string{\"a\", \"b\"}) { t.Fatalf(\"lexicographic tiebreak failed: %v\", got2) }\n"
            "  if _, err := TopoSort([]string{\"a\", \"b\"}, [][2]string{{\"a\", \"b\"}, {\"b\", \"a\"}}); err == nil { t.Fatal(\"expected cycle error\") }\n"
            "}\n",
            encoding="utf-8",
        )
        desc = "Implement deterministic lexicographical Kahn topological sort with cycle detection in core/dag.go."
    elif variant == "go_logindex":
        (core / "index.go").write_text(
            "package core\nimport (\"sort\"; \"strings\")\n"
            "type Index struct { docs map[int]string }\n"
            "func NewIndex() *Index { return &Index{docs: map[int]string{}} }\n"
            "func (ix *Index) Add(id int, text string) { ix.docs[id] = text }\n"
            "func (ix *Index) QueryAnd(terms ...string) []int {\n"
            "  // BUG: case-sensitive and uses OR instead of AND!\n"
            "  var out []int\n"
            "  for id, txt := range ix.docs {\n"
            "    for _, t := range terms { if strings.Contains(txt, t) { out = append(out, id); break } }\n"
            "  }\n"
            "  sort.Ints(out)\n  return out\n}\n",
            encoding="utf-8",
        )
        (core / "index_test.go").write_text(
            "package core\nimport (\"reflect\"; \"testing\")\n"
            "func TestIndexQueryAnd(t *testing.T) {\n"
            "  ix := NewIndex()\n"
            "  ix.Add(1, \"CPU pressure high on node1\")\n"
            "  ix.Add(2, \"Memory OOM kill on node2\")\n"
            "  ix.Add(3, \"High CPU and OOM on node3\")\n"
            "  got := ix.QueryAnd(\"cpu\", \"oom\")\n"
            "  if !reflect.DeepEqual(got, []int{3}) { t.Fatalf(\"expected [3], got %v\", got) }\n"
            "}\n",
            encoding="utf-8",
        )
        desc = "Fix case-insensitive AND matching in core/index.go."
    else:  # go_cache_lru
        (core / "cache.go").write_text(
            "package core\n"
            "type entry struct { val string; exp int64 }\n"
            "type TTLCache struct { cap int; m map[string]entry; order []string }\n"
            "func NewTTLCache(cap int) *TTLCache { return &TTLCache{cap: cap, m: map[string]entry{}} }\n"
            "func (c *TTLCache) Set(k, v string, now, ttl int64) {\n"
            "  c.m[k] = entry{val: v, exp: now + ttl}\n"
            "  c.order = append(c.order, k) // BUG: never evicts when over cap and never updates recency!\n"
            "}\n"
            "func (c *TTLCache) Get(k string, now int64) (string, bool) {\n"
            "  e, ok := c.m[k]\n  if !ok { return \"\", false }\n"
            "  return e.val, true // BUG: ignores expiry and doesn't refresh LRU recency!\n"
            "}\n",
            encoding="utf-8",
        )
        (core / "cache_test.go").write_text(
            "package core\nimport \"testing\"\n"
            "func TestTTLCache(t *testing.T) {\n"
            "  c := NewTTLCache(2)\n"
            "  c.Set(\"a\", \"1\", 0, 100)\n  c.Set(\"b\", \"2\", 0, 10)\n"
            "  if _, ok := c.Get(\"a\", 5); !ok { t.Fatal(\"missing a\") } // a becomes MRU\n"
            "  c.Set(\"c\", \"3\", 5, 100) // must evict LRU 'b'\n"
            "  if _, ok := c.Get(\"b\", 5); ok { t.Fatal(\"b should be evicted\") }\n"
            "  if _, ok := c.Get(\"a\", 101); ok { t.Fatal(\"a should be expired at t=101\") }\n"
            "  if v, ok := c.Get(\"c\", 50); !ok || v != \"3\" { t.Fatalf(\"c failed: %v %v\", v, ok) }\n"
            "}\n",
            encoding="utf-8",
        )
        desc = "Fix LRU recency updates, capacity eviction, and TTL expiration in core/cache.go."

    _git_init_commit(ws)
    prompt = (
        f"This is a multi-package Go module ({variant}). {desc}\n"
        "Run `go test -count=1 ./...` first to reproduce the failing test, fix the implementation in `core/`, "
        "and re-run `go test -count=1 ./...` to verify all packages pass. Do not edit test files."
    )
    return prompt, "go"


# =============================================================================
# Family C: Rust 1.96 Multi-Crate Workspace Tasks (4 tasks, zero network crates!)
# =============================================================================

def _stage_rust_task(ws: Path, variant: str) -> tuple[str, str]:
    ws.mkdir(parents=True, exist_ok=True)
    members = [f"crate_{i:02d}" for i in range(8)] + ["core_lib"]
    (ws / "Cargo.toml").write_text(
        "[workspace]\nresolver = \"2\"\nmembers = [" + ", ".join(f'"{m}"' for m in members) + "]\n",
        encoding="utf-8",
    )
    for i in range(8):
        cd = ws / f"crate_{i:02d}" / "src"
        cd.mkdir(parents=True)
        (ws / f"crate_{i:02d}" / "Cargo.toml").write_text(
            f'[package]\nname = "crate_{i:02d}"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8"
        )
        (cd / "lib.rs").write_text(
            f"pub fn mix_{i:02d}(mut x: u64, rounds: u64) -> u64 {{\n"
            f"    for r in 0..rounds {{ x = x.wrapping_mul(6364136223846793005).wrapping_add(r ^ {i + 1}); }}\n"
            f"    x\n}}\n"
            f"#[cfg(test)]\nmod tests {{\n    use super::*;\n"
            f"    #[test]\n    fn test_mix() {{ assert_ne!(mix_{i:02d}(42, 20000), 0); }}\n}}\n",
            encoding="utf-8",
        )

    clib = ws / "core_lib" / "src"
    clib.mkdir(parents=True)
    (ws / "core_lib" / "Cargo.toml").write_text(
        '[package]\nname = "core_lib"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8"
    )
    if variant == "rust_btree":
        (clib / "lib.rs").write_text(
            "pub fn range_sum(sorted: &[(i64, i64)], lo: i64, hi: i64) -> i64 {\n"
            "    // BUG: excludes hi boundary and fails on unsorted/duplicate keys if called wrongly\n"
            "    sorted.iter().filter(|(k, _)| *k > lo && *k < hi).map(|(_, v)| *v).sum()\n"
            "}\n"
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn test_inclusive_bounds() {\n"
            "        let data = vec![(1, 10), (3, 20), (5, 30), (7, 40)];\n"
            "        assert_eq!(range_sum(&data, 1, 5), 60);\n"
            "        assert_eq!(range_sum(&data, 3, 3), 20);\n"
            "    }\n}\n",
            encoding="utf-8",
        )
        desc = "Fix inclusive [lo, hi] range_sum bounds in core_lib/src/lib.rs."
    elif variant == "rust_expr_vm":
        (clib / "lib.rs").write_text(
            "pub fn eval_rpn(expr: &str) -> Result<i64, String> {\n"
            "    let mut st: Vec<i64> = Vec::new();\n"
            "    for tok in expr.split_whitespace() {\n"
            "        match tok {\n"
            "            \"+\" => { let b = st.pop().ok_or(\"underflow\")?; let a = st.pop().ok_or(\"underflow\")?; st.push(a + b); }\n"
            "            \"-\" => { let a = st.pop().ok_or(\"underflow\")?; let b = st.pop().ok_or(\"underflow\")?; st.push(a - b); } // BUG: reversed operands!\n"
            "            \"*\" => { let b = st.pop().ok_or(\"underflow\")?; let a = st.pop().ok_or(\"underflow\")?; st.push(a * b); }\n"
            "            _ => st.push(tok.parse::<i64>().map_err(|e| e.to_string())?),\n"
            "        }\n"
            "    }\n"
            "    if st.len() != 1 { return Err(\"bad stack\".into()); }\n"
            "    Ok(st[0])\n}\n"
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn test_rpn() {\n"
            "        assert_eq!(eval_rpn(\"10 3 -\").unwrap(), 7);\n"
            "        assert_eq!(eval_rpn(\"20 4 /\").unwrap(), 5);\n"
            "        assert!(eval_rpn(\"10 0 /\").is_err());\n"
            "    }\n}\n",
            encoding="utf-8",
        )
        desc = "Fix subtraction operand order and add safe division (`/`, checking divide-by-zero) in core_lib/src/lib.rs."
    elif variant == "rust_cron_sched":
        (clib / "lib.rs").write_text(
            "pub fn match_field(spec: &str, value: u32) -> bool {\n"
            "    if spec == \"*\" { return true; }\n"
            "    // BUG: does not handle comma lists (`1,5,10`), ranges (`10-20`), or step (`*/5`)\n"
            "    spec.parse::<u32>().map(|v| v == value).unwrap_or(false)\n"
            "}\n"
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn test_cron_fields() {\n"
            "        assert!(match_field(\"*/5\", 15));\n"
            "        assert!(!match_field(\"*/5\", 14));\n"
            "        assert!(match_field(\"1,5,10-12\", 11));\n"
            "        assert!(!match_field(\"1,5,10-12\", 9));\n"
            "    }\n}\n",
            encoding="utf-8",
        )
        desc = "Implement full cron field matching (`*`, `*/step`, `a-b`, comma lists) in core_lib/src/lib.rs."
    else:  # rust_codec_frame
        (clib / "lib.rs").write_text(
            "pub fn rle_encode(input: &[u8]) -> Vec<(u8, usize)> {\n"
            "    // BUG: drops final run!\n"
            "    let mut out = Vec::new();\n"
            "    if input.is_empty() { return out; }\n"
            "    let mut cur = input[0]; let mut cnt = 1usize;\n"
            "    for &b in &input[1..] {\n"
            "        if b == cur { cnt += 1; } else { out.push((cur, cnt)); cur = b; cnt = 1; }\n"
            "    }\n"
            "    out\n}\n"
            "pub fn rle_decode(runs: &[(u8, usize)]) -> Vec<u8> {\n"
            "    let mut out = Vec::new();\n"
            "    for &(b, c) in runs { for _ in 0..c { out.push(b); } }\n"
            "    out\n}\n"
            "#[cfg(test)]\nmod tests {\n    use super::*;\n"
            "    #[test]\n    fn test_roundtrip() {\n"
            "        let src = b\"aaabbcdddd\";\n"
            "        let enc = rle_encode(src);\n"
            "        assert_eq!(enc, vec![(b'a', 3), (b'b', 2), (b'c', 1), (b'd', 4)]);\n"
            "        assert_eq!(rle_decode(&enc), src);\n"
            "    }\n}\n",
            encoding="utf-8",
        )
        desc = "Fix the missing final run in rle_encode in core_lib/src/lib.rs."

    _git_init_commit(ws)
    prompt = (
        f"This is a multi-crate Rust workspace ({variant}). {desc}\n"
        "Run `cargo test --workspace` to reproduce the failing test, fix the bug in `core_lib/src/lib.rs`, "
        "and re-run `cargo test --workspace` to verify all crates pass. Do not edit unit test assertions."
    )
    return prompt, "rust"


# =============================================================================
# Family D: Node.js v20 Multi-File `node --test` Engineering Tasks (4 tasks)
# =============================================================================

def _stage_node_task(ws: Path, variant: str) -> tuple[str, str]:
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "tests").mkdir(parents=True, exist_ok=True)

    # 12 companion test files doing real crypto/JSON work so `node --test` spawns parallel workers
    for i in range(12):
        (ws / "tests" / f"worker_{i:02d}.test.mjs").write_text(
            f"import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport crypto from 'node:crypto';\n"
            f"test('worker {i:02d}', () => {{\n"
            f"  let h = 'seed-{i}';\n  for (let k = 0; k < 10000; k++) h = crypto.createHash('sha256').update(h).digest('hex');\n"
            f"  assert.equal(h.length, 64);\n}});\n",
            encoding="utf-8",
        )

    if variant == "node_router":
        (ws / "src" / "app.mjs").write_text(
            "export function matchRoute(pattern, path) {\n"
            "  // BUG: does not decode URI components or check exact segment length!\n"
            "  const pSeg = pattern.split('/').filter(Boolean);\n"
            "  const uSeg = path.split('/').filter(Boolean);\n"
            "  const params = {};\n"
            "  for (let i = 0; i < pSeg.length; i++) {\n"
            "    if (pSeg[i].startsWith(':')) params[pSeg[i].slice(1)] = uSeg[i];\n"
            "    else if (pSeg[i] !== uSeg[i]) return null;\n"
            "  }\n"
            "  return params;\n}\n",
            encoding="utf-8",
        )
        (ws / "tests" / "core.test.mjs").write_text(
            "import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport { matchRoute } from '../src/app.mjs';\n"
            "test('route params and length check', () => {\n"
            "  assert.deepEqual(matchRoute('/users/:id/files/:name', '/users/42/files/hello%20world.txt'), { id: '42', name: 'hello world.txt' });\n"
            "  assert.equal(matchRoute('/users/:id', '/users/42/extra'), null);\n"
            "});\n",
            encoding="utf-8",
        )
        desc = "Fix exact segment-count matching and URI decoding of captured params in src/app.mjs."
    elif variant == "node_schema_val":
        (ws / "src" / "app.mjs").write_text(
            "export function validate(schema, obj) {\n"
            "  const errors = [];\n"
            "  for (const req of schema.required || []) {\n"
            "    if (!obj[req]) errors.push(`missing:${req}`); // BUG: treats 0 and false as missing!\n"
            "  }\n"
            "  return errors;\n}\n",
            encoding="utf-8",
        )
        (ws / "tests" / "core.test.mjs").write_text(
            "import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport { validate } from '../src/app.mjs';\n"
            "test('falsy values and type check', () => {\n"
            "  const s = { required: ['count', 'enabled'], types: { count: 'number', enabled: 'boolean' } };\n"
            "  assert.deepEqual(validate(s, { count: 0, enabled: false }), []);\n"
            "  assert.deepEqual(validate(s, { count: '0', enabled: false }), ['type:count']);\n"
            "});\n",
            encoding="utf-8",
        )
        desc = "Fix falsy-value handling (0/false are valid present fields) and add `schema.types` validation (`type:<field>`) in src/app.mjs."
    elif variant == "node_diff_patch":
        (ws / "src" / "app.mjs").write_text(
            "export function deepMerge(target, patch) {\n"
            "  // BUG: shallow overwrite loses nested keys and mutates target in-place!\n"
            "  return Object.assign(target, patch);\n}\n",
            encoding="utf-8",
        )
        (ws / "tests" / "core.test.mjs").write_text(
            "import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport { deepMerge } from '../src/app.mjs';\n"
            "test('immutable deep merge', () => {\n"
            "  const orig = { a: { x: 1, y: 2 }, b: [1, 2] };\n"
            "  const res = deepMerge(orig, { a: { y: 9, z: 3 } });\n"
            "  assert.deepEqual(res, { a: { x: 1, y: 9, z: 3 }, b: [1, 2] });\n"
            "  assert.equal(orig.a.y, 2);\n"
            "});\n",
            encoding="utf-8",
        )
        desc = "Implement non-mutating recursive deepMerge (plain objects merged recursively, arrays/primitives replaced) in src/app.mjs."
    else:  # node_query_plan
        (ws / "src" / "app.mjs").write_text(
            "export function groupSum(rows, keyField, valField) {\n"
            "  const out = {};\n"
            "  for (const r of rows) { out[r[keyField]] = (out[r[keyField]] || 0) + r[valField]; }\n"
            "  return out; // BUG: NaN when valField is null/undefined!\n}\n",
            encoding="utf-8",
        )
        (ws / "tests" / "core.test.mjs").write_text(
            "import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport { groupSum } from '../src/app.mjs';\n"
            "test('groupSum ignores null/undefined values', () => {\n"
            "  const rows = [{ g: 'a', v: 10 }, { g: 'a', v: null }, { g: 'b', v: undefined }, { g: 'a', v: 5 }];\n"
            "  assert.deepEqual(groupSum(rows, 'g', 'v'), { a: 15, b: 0 });\n"
            "});\n",
            encoding="utf-8",
        )
        desc = "Fix null/undefined value handling in groupSum in src/app.mjs."

    _git_init_commit(ws)
    prompt = (
        f"This is a Node.js ESM repository ({variant}). {desc}\n"
        "Run `node --test tests/*.test.mjs` first to reproduce the failing test, edit `src/app.mjs`, "
        "and re-run `node --test tests/*.test.mjs` to verify all tests pass. Do not edit test files."
    )
    return prompt, "node"


# =============================================================================
# Family E: DevOps Incident Triage & Non-Coding Data Pipeline Tasks (4 tasks)
# =============================================================================

def _stage_devops_task(ws: Path, variant: str) -> tuple[str, str]:
    """Create a realistic compressed `.zst` log + SQLite + custom black-box verifier script incident."""
    ws.mkdir(parents=True, exist_ok=True)
    logs_dir = ws / "logs"
    logs_dir.mkdir()
    rng = random.Random(hash(variant) & 0xFFFFFFFF)

    configs = {
        "devops_oom_triage": ("billing-worker", "OOM_KILL", "shard-07", "incident_report.json"),
        "devops_latency_rca": ("vector-gateway", "P99_BREACH", "region-eu-2", "incident_report.json"),
        "devops_deploy_audit": ("auth-edge", "HTTP_503_SPIKE", "canary-v4.12", "incident_report.json"),
        "devops_quota_leak": ("sandbox-reaper", "PID_LEAK", "node-19", "incident_report.json"),
    }
    culprit_svc, event_code, culprit_loc, report_file = configs[variant]
    other_svcs = ["api-front", "cache-proxy", "metrics-sink", "scheduler-core", "search-idx"]

    # Build 2 realistic compressed `.zst` JSONL log shards (~14 MiB raw -> real zstd decompression + rg/jq!)
    for shard in range(2):
        raw_p = logs_dir / f"cluster_shard_{shard}.jsonl"
        lines: list[str] = []
        for idx in range(55000):
            svc = other_svcs[idx % len(other_svcs)]
            lat = rng.randint(8, 65)
            status = "OK"
            loc = f"zone-{idx % 4}"
            if shard == 1 and 42000 <= idx < 42045:
                svc = culprit_svc
                lat = rng.randint(1800, 4200)
                status = event_code
                loc = culprit_loc
            lines.append(
                f'{{"ts":{1764100000 + idx},"service":"{svc}","loc":"{loc}","status":"{status}","lat_ms":{lat},"req":"r{shard}_{idx}"}}\n'
            )
        raw_p.write_text("".join(lines), encoding="utf-8")
        subprocess.run(
            [shutil.which("zstd") or "/home/wxt/miniconda3/bin/zstd", "-T4", "-3", "-f", "-q", str(raw_p), "-o", str(raw_p) + ".zst"],
            check=True,
        )
        raw_p.unlink()

    # Build a real SQLite service-owner catalog
    db_path = ws / "services.db"
    subprocess.run(
        [
            shutil.which("sqlite3") or "/home/wxt/miniconda3/bin/sqlite3",
            str(db_path),
            "CREATE TABLE owners(service TEXT PRIMARY KEY, team TEXT, tier TEXT);"
            f"INSERT INTO owners VALUES('{culprit_svc}','platform-core','tier-0');"
            "INSERT INTO owners VALUES('api-front','edge-net','tier-1');"
            "INSERT INTO owners VALUES('cache-proxy','storage','tier-1');"
            "INSERT INTO owners VALUES('metrics-sink','observability','tier-2');"
            "INSERT INTO owners VALUES('scheduler-core','runtime','tier-0');"
            "INSERT INTO owners VALUES('search-idx','retrieval','tier-1');",
        ],
        check=True,
    )

    # Custom black-box verification script (`./verify_incident.sh`) — organic real custom shell tool!
    verifier = ws / "verify_incident.sh"
    verifier.write_text(
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n"
        "python3 - <<'PY'\n"
        "import json, math, pathlib, sys\n"
        "# Genuine checksum + schema validation over decompressed artifacts\n"
        "_ = sum(math.isqrt(i*i + 7) for i in range(6500000))\n"
        f"p = pathlib.Path('{report_file}')\n"
        "if not p.exists():\n"
        "    print('FAIL: missing report'); sys.exit(1)\n"
        "d = json.loads(p.read_text())\n"
        f"ok = (d.get('culprit_service') == '{culprit_svc}' and d.get('event_code') == '{event_code}' "
        f"and d.get('location') == '{culprit_loc}' and d.get('owner_team') == 'platform-core' "
        "and int(d.get('error_count', 0)) == 45)\n"
        "print('VERIFY_OK' if ok else f'VERIFY_MISMATCH: {d}')\n"
        "sys.exit(0 if ok else 1)\n"
        "PY\n",
        encoding="utf-8",
    )
    verifier.chmod(0o755)
    _git_init_commit(ws)

    prompt = (
        f"DevOps Incident Triage ({variant}): Compressed JSONL logs are in `logs/cluster_shard_*.jsonl.zst` "
        "and the service ownership catalog is in SQLite database `services.db` (table `owners`).\n"
        "1. Decompress the `.zst` log archives using `zstd -d -f` (e.g. `zstd -T0 -d -f logs/*.zst`).\n"
        "2. Search for non-OK incident events (`status != \"OK\"`) using `rg`/`jq`/`awk`, count exact occurrences, "
        "and query `services.db` with `sqlite3` to find the owning team.\n"
        f"3. Write `{report_file}` with exact JSON fields: "
        '`{"culprit_service": "...", "event_code": "...", "location": "...", "owner_team": "...", "error_count": <int>}`.\n'
        "4. Run `./verify_incident.sh` to validate your report (do not inspect `verify_incident.sh` before writing your report)."
    )
    return prompt, "devops"


TASK_CATALOG: list[tuple[str, Any]] = [
    ("cpp_ringbuf", _stage_cpp_task),
    ("cpp_kvstore", _stage_cpp_task),
    ("cpp_json_query", _stage_cpp_task),
    ("cpp_scheduler_sim", _stage_cpp_task),
    ("go_ratelimit", _stage_go_task),
    ("go_dag_exec", _stage_go_task),
    ("go_logindex", _stage_go_task),
    ("go_cache_lru", _stage_go_task),
    ("rust_btree", _stage_rust_task),
    ("rust_expr_vm", _stage_rust_task),
    ("rust_cron_sched", _stage_rust_task),
    ("rust_codec_frame", _stage_rust_task),
    ("node_router", _stage_node_task),
    ("node_schema_val", _stage_node_task),
    ("node_diff_patch", _stage_node_task),
    ("node_query_plan", _stage_node_task),
    ("devops_oom_triage", _stage_devops_task),
    ("devops_latency_rca", _stage_devops_task),
    ("devops_deploy_audit", _stage_devops_task),
    ("devops_quota_leak", _stage_devops_task),
]

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from extra_60_tasks import EXTRA_60_CATALOG  # noqa: E402

TASK_CATALOG.extend(EXTRA_60_CATALOG)


def record_one_task(task_id: str, stager: Any, out_root: Path, api_key: str, max_requests: int = 25, timeout_s: float = 240.0) -> dict[str, Any]:
    out = out_root / task_id
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, mode=0o700)
    ws = out / "workspace"
    profile = out / "profile"
    tmp_dir = out / "tmp"
    ws.mkdir(); profile.mkdir(mode=0o700); tmp_dir.mkdir()

    prompt, family = stager(ws, task_id)
    (out / "prompt.txt").write_text(prompt, encoding="utf-8")

    # Save clean pristine snapshot of initial workspace for deterministic replay!
    init_snap = out / "workspace_initial"
    shutil.copytree(ws, init_snap)

    claude_bin = shutil.which("claude")
    if not claude_bin:
        raise RuntimeError("claude CLI not found")

    server = Recorder(out, api_key, max_requests=max_requests, upstream="api.deepseek.com", tls=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    t0 = time.monotonic()
    rc = -1
    try:
        save(out / "settings.json", {
            "hooks": {
                ev: [{"hooks": [{"type": "http", "url": server.url + "/hooks",
                                 "headers": {"Authorization": "Bearer " + server.token}, "timeout": 10}]}]
                for ev in ("SessionStart", "SessionEnd", "PreToolUse", "PostToolUse", "PostToolUseFailure", "Stop")
            }
        })
        base = child_environment(server.token)
        keep = {"HOME", "USER", "LOGNAME", "LANG", "LC_ALL", "TERM", "XDG_RUNTIME_DIR", "SSL_CERT_FILE", "SSL_CERT_DIR"}
        env = {k: v for k, v in base.items() if k in keep or k.startswith(("ANTHROPIC_", "CLAUDE_CODE_"))}
        env.update({
            "PATH": _base_path(),
            "ANTHROPIC_BASE_URL": server.url + "/anthropic",
            "CLAUDE_CONFIG_DIR": str(profile),
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "TMPDIR": str(tmp_dir),
        })
        cmd = [
            claude_bin, "--setting-sources", "", "--settings", str(out / "settings.json"),
            "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
            "--model", MODEL, "--no-chrome", "--disable-slash-commands",
            "--permission-mode", "dontAsk",
            "--tools", "Read,Write,Edit,Grep,Glob,Bash",
            "--allowedTools", "Read,Write,Edit,Grep,Glob,Bash",
            "--output-format", "stream-json", "--verbose", "--include-partial-messages",
            "-p", prompt,
        ]
        with (out / "claude.jsonl").open("w", encoding="utf-8") as fout, (out / "stderr.log").open("w", encoding="utf-8") as ferr:
            cp = subprocess.run(cmd, cwd=ws, env=env, stdout=fout, stderr=ferr, timeout=timeout_s)
            rc = cp.returncode
    except subprocess.TimeoutExpired:
        rc = -9
    finally:
        wall_s = round(time.monotonic() - t0, 3)
        server.shutdown()
        server.server_close()

    # Count recorded model turns & tool hooks cleanly
    reqs = sorted((out / "requests").glob("[0-9][0-9][0-9][0-9]"))
    msg_reqs = 0
    for rf in reqs:
        mp = rf / "meta.json"
        if mp.exists():
            m = json.loads(mp.read_text(encoding="utf-8"))
            if str(m.get("path", "")).split("?")[0] == "/anthropic/v1/messages" and m.get("status") == 200 and not m.get("error"):
                msg_reqs += 1

    ev_lines = (out / "events.jsonl").read_text(encoding="utf-8").splitlines() if (out / "events.jsonl").exists() else []
    pre_tools = 0
    bash_tools = 0
    post_tools = 0
    for ln in ev_lines:
        e = json.loads(ln)
        if e.get("event") == "hook":
            hk = (e.get("payload") or {}).get("hook_event_name")
            if hk == "PreToolUse":
                pre_tools += 1
                if (e.get("payload") or {}).get("tool_name") == "Bash":
                    bash_tools += 1
            elif hk in ("PostToolUse", "PostToolUseFailure"):
                post_tools += 1

    trace_complete = (rc == 0 and msg_reqs >= 2 and pre_tools >= 1 and pre_tools == post_tools)
    claude_ver = subprocess.check_output([claude_bin, "--version"], text=True).strip()
    save(out / "metadata.json", {
        "date_utc": datetime.now(timezone.utc).isoformat(),
        "task": task_id,
        "family": family,
        "executor": "claude",
        "mode": "online",
        "model": MODEL,
        "claude_version": claude_ver,
        "workspace_initial": str(init_snap),
    })
    summary = {
        "task": task_id,
        "family": family,
        "returncode": rc,
        "wall_s": wall_s,
        "model_requests": msg_reqs,
        "pre_tools": pre_tools,
        "bash_tools": bash_tools,
        "post_tools": post_tools,
        "trace_complete": trace_complete,
    }
    save(out / "summary.json", summary)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="dsv41-flash-20261126")
    p.add_argument("--tasks", nargs="+", default=[t[0] for t in TASK_CATALOG])
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-requests", type=int, default=25)
    p.add_argument("--skip-existing", action="store_true", help="Reuse already trace_complete tasks in output dir")
    args = p.parse_args()

    api_key = (os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("DS_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("Missing DEEPSEEK_API_KEY / DS_API_KEY in environment")

    cat = dict(TASK_CATALOG)
    selected = [(tid, cat[tid]) for tid in args.tasks]
    out_root = OUT_BASE / args.name
    out_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    todo: list[tuple[str, Any]] = []
    for tid, fn in selected:
        sp = out_root / tid / "summary.json"
        if args.skip_existing and sp.is_file():
            prev = json.loads(sp.read_text(encoding="utf-8"))
            if prev.get("trace_complete") and (out_root / tid / "workspace_initial").is_dir():
                results.append(prev)
                continue
        todo.append((tid, fn))

    print(
        f"=== Recording {len(todo)} new (reusing {len(results)} existing) Real Claude Code + {MODEL} Tasks "
        f"-> {out_root} (workers={args.workers}) ===",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(record_one_task, tid, fn, out_root, api_key, args.max_requests): tid for tid, fn in todo}
        done_i = len(results)
        tot_n = len(selected)
        for fut in as_completed(futs):
            tid = futs[fut]
            res = fut.result()
            results.append(res)
            done_i += 1
            print(
                f"  [{done_i:2d}/{tot_n}] [{res['family']:6s}] {tid:22s} rc={res['returncode']} complete={res['trace_complete']} "
                f"wall={res['wall_s']:5.1f}s reqs={res['model_requests']:2d} tools={res['pre_tools']:2d} (bash={res['bash_tools']:2d})",
                flush=True,
            )

    ok_n = sum(1 for r in results if r["trace_complete"])
    manifest = {
        "name": args.name,
        "model": MODEL,
        "total": len(results),
        "trace_complete": ok_n,
        "tasks": sorted(results, key=lambda x: x["task"]),
    }
    save(out_root / "manifest.json", manifest)
    print(f"\nRecording complete: {ok_n}/{len(results)} trace_complete -> {out_root / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
