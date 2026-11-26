"""60 additional genuinely distinct multi-language & DevOps engineering tasks (12 per family × 5 families).

Combined with the initial 20 tasks in `record_multilang_devops.py`, forms an 80-task (`16 × 5`)
100% real-LLM recorded multi-language + DevOps benchmark corpus (plus 16 real HotpotQA = 96 unique agents).
"""
from __future__ import annotations

from pathlib import Path
import random
import shutil
import subprocess
from typing import Any


def _git_init_commit(ws: Path) -> None:
    subprocess.run(["git", "-C", str(ws), "init", "-q"], check=True)
    subprocess.run(["git", "-C", str(ws), "config", "user.email", "agentos@local"], check=True)
    subprocess.run(["git", "-C", str(ws), "config", "user.name", "AgentOS"], check=True)
    subprocess.run(["git", "-C", str(ws), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(ws), "commit", "-q", "-m", "initial snapshot"], check=True)


# =============================================================================
# 12 Additional Distinct C++17 CMake + Ninja Tasks
# =============================================================================

CPP_EXTRA_SPECS: dict[str, dict[str, Any]] = {
    "cpp_interval_merge": {
        "tus": 12,
        "hdr": "#pragma once\n#include <utility>\n#include <vector>\nusing Interval = std::pair<int,int>;\nstd::vector<Interval> merge_intervals(std::vector<Interval> ivs);\n",
        "src": '#include "engine.hpp"\n#include <algorithm>\nstd::vector<Interval> merge_intervals(std::vector<Interval> ivs) {\n  // BUG: forgets to sort by start and fails to merge touching intervals [1,3],[3,5]\n  std::vector<Interval> out;\n  for (auto& iv : ivs) {\n    if (out.empty() || out.back().second <= iv.first) out.push_back(iv);\n    else out.back().second = std::max(out.back().second, iv.second);\n  }\n  return out;\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\nint main() {\n  auto r = merge_intervals({{5,7},{1,3},{3,4},{2,6},{9,10}});\n  assert((r == std::vector<Interval>{{1,7},{9,10}}));\n  assert(merge_intervals({}).empty());\n  std::cout << "PASS_INTERVAL_MERGE\\n"; return 0;\n}\n',
        "desc": "Fix sorting and touching/overlapping interval merging in merge_intervals() in src/engine.cpp.",
    },
    "cpp_bitset_ops": {
        "tus": 11,
        "hdr": "#pragma once\n#include <cstddef>\n#include <cstdint>\n#include <vector>\nclass MiniBitSet {\n  size_t nbits_;\n  std::vector<uint64_t> words_;\npublic:\n  explicit MiniBitSet(size_t n);\n  void set(size_t idx);\n  void clear(size_t idx);\n  bool test(size_t idx) const;\n  size_t count() const;\n};\n",
        "src": '#include "engine.hpp"\nMiniBitSet::MiniBitSet(size_t n) : nbits_(n), words_((n + 63) / 64, 0) {}\nvoid MiniBitSet::set(size_t idx) { if (idx < nbits_) words_[idx / 64] |= (1ULL << (idx % 64)); }\nvoid MiniBitSet::clear(size_t idx) { if (idx < nbits_) words_[idx / 64] &= (1ULL << (idx % 64)); } // BUG: missing bitwise ~ !\nbool MiniBitSet::test(size_t idx) const { return idx < nbits_ && ((words_[idx / 64] >> (idx % 64)) & 1ULL) != 0; }\nsize_t MiniBitSet::count() const {\n  size_t c = 0;\n  for (auto w : words_) if (w != 0) c++; // BUG: counts non-zero words instead of set bits!\n  return c;\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\nint main() {\n  MiniBitSet bs(130);\n  bs.set(0); bs.set(5); bs.set(64); bs.set(129);\n  assert(bs.count() == 4);\n  bs.clear(5);\n  assert(!bs.test(5) && bs.test(0) && bs.test(64) && bs.count() == 3);\n  std::cout << "PASS_BITSET\\n"; return 0;\n}\n',
        "desc": "Fix MiniBitSet::clear() bitwise mask and MiniBitSet::count() popcount in src/engine.cpp.",
    },
    "cpp_varint_codec": {
        "tus": 13,
        "hdr": "#pragma once\n#include <cstdint>\n#include <vector>\nstd::vector<uint8_t> encode_uvarint(uint64_t v);\nbool decode_uvarint(const std::vector<uint8_t>& buf, uint64_t& out);\n",
        "src": '#include "engine.hpp"\nstd::vector<uint8_t> encode_uvarint(uint64_t v) {\n  std::vector<uint8_t> out;\n  while (v >= 0x80) { out.push_back(uint8_t((v & 0x7F) | 0x80)); v >>= 7; }\n  out.push_back(uint8_t(v));\n  return out;\n}\nbool decode_uvarint(const std::vector<uint8_t>& buf, uint64_t& out) {\n  // BUG: forgets shift increment and ignores truncated continuation byte!\n  out = 0;\n  for (uint8_t b : buf) { out |= uint64_t(b & 0x7F); }\n  return !buf.empty();\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\nint main() {\n  for (uint64_t v : {0ULL, 1ULL, 127ULL, 128ULL, 300ULL, 16384ULL, 1234567890123ULL}) {\n    auto enc = encode_uvarint(v); uint64_t dec = 0;\n    assert(decode_uvarint(enc, dec) && dec == v);\n  }\n  uint64_t bad = 0;\n  assert(!decode_uvarint({0x80, 0x81}, bad));\n  std::cout << "PASS_VARINT\\n"; return 0;\n}\n',
        "desc": "Fix multi-byte LEB128 shift accumulation and truncated-input validation in decode_uvarint() in src/engine.cpp.",
    },
    "cpp_sliding_max": {
        "tus": 12,
        "hdr": "#pragma once\n#include <vector>\nstd::vector<int> sliding_window_max(const std::vector<int>& nums, int k);\n",
        "src": '#include "engine.hpp"\nstd::vector<int> sliding_window_max(const std::vector<int>& nums, int k) {\n  // BUG: returns minimum instead of maximum and mishandles k <= 0 or k > size\n  std::vector<int> out;\n  for (size_t i = 0; i + (size_t)k <= nums.size(); ++i) {\n    int m = nums[i];\n    for (int j = 1; j < k; ++j) if (nums[i + j] < m) m = nums[i + j];\n    out.push_back(m);\n  }\n  return out;\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\nint main() {\n  auto r = sliding_window_max({1, 3, -1, -3, 5, 3, 6, 7}, 3);\n  assert((r == std::vector<int>{3, 3, 5, 5, 6, 7}));\n  assert(sliding_window_max({1, 2}, 5).empty());\n  assert(sliding_window_max({4, 2}, 0).empty());\n  std::cout << "PASS_SLIDING_MAX\\n"; return 0;\n}\n',
        "desc": "Fix sliding_window_max() to compute window maximums and safely handle edge window sizes in src/engine.cpp.",
    },
    "cpp_trie_prefix": {
        "tus": 14,
        "hdr": "#pragma once\n#include <string>\n#include <vector>\nclass PrefixSet {\n  std::vector<std::string> words_;\npublic:\n  void insert(const std::string& w);\n  bool contains(const std::string& w) const;\n  size_t count_with_prefix(const std::string& p) const;\n};\n",
        "src": '#include "engine.hpp"\nvoid PrefixSet::insert(const std::string& w) { words_.push_back(w); } // BUG: allows duplicates!\nbool PrefixSet::contains(const std::string& w) const {\n  for (const auto& s : words_) if (s == w) return true;\n  return false;\n}\nsize_t PrefixSet::count_with_prefix(const std::string& p) const {\n  size_t c = 0;\n  for (const auto& s : words_) if (s.find(p) != std::string::npos) c++; // BUG: substring instead of prefix!\n  return c;\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\nint main() {\n  PrefixSet ps;\n  ps.insert("app"); ps.insert("app"); ps.insert("apple"); ps.insert("myapple");\n  assert(ps.contains("app") && !ps.contains("ap"));\n  assert(ps.count_with_prefix("app") == 2);\n  assert(ps.count_with_prefix("my") == 1);\n  std::cout << "PASS_TRIE_PREFIX\\n"; return 0;\n}\n',
        "desc": "Deduplicate inserted words and match strict prefix (not substring) in PrefixSet in src/engine.cpp.",
    },
    "cpp_hist_pct": {
        "tus": 11,
        "hdr": "#pragma once\n#include <vector>\ndouble percentile(std::vector<double> xs, double q);\n",
        "src": '#include "engine.hpp"\n#include <algorithm>\ndouble percentile(std::vector<double> xs, double q) {\n  if (xs.empty()) return 0.0;\n  // BUG: forgets to sort xs and uses wrong nearest-rank index\n  size_t idx = size_t(q * xs.size());\n  if (idx >= xs.size()) idx = xs.size() - 1;\n  return xs[idx];\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <cmath>\n#include <iostream>\nint main() {\n  // Nearest-rank on sorted vector: index = floor(clamp(q,0,1) * (n - 1))\n  std::vector<double> v = {50.0, 10.0, 40.0, 20.0, 30.0};\n  assert(std::fabs(percentile(v, 0.0) - 10.0) < 1e-9);\n  assert(std::fabs(percentile(v, 0.5) - 30.0) < 1e-9);\n  assert(std::fabs(percentile(v, 1.0) - 50.0) < 1e-9);\n  assert(std::fabs(percentile({}, 0.95) - 0.0) < 1e-9);\n  std::cout << "PASS_HIST_PCT\\n"; return 0;\n}\n',
        "desc": "Sort input samples and compute exact clamped nearest-rank percentile in src/engine.cpp.",
    },
    "cpp_matrix_mul": {
        "tus": 13,
        "hdr": "#pragma once\n#include <vector>\nusing Mat = std::vector<std::vector<int>>;\nMat mat_transpose(const Mat& a);\nMat mat_mul(const Mat& a, const Mat& b);\n",
        "src": '#include "engine.hpp"\nMat mat_transpose(const Mat& a) {\n  if (a.empty()) return {};\n  Mat out(a.size(), std::vector<int>(a[0].size(), 0)); // BUG: wrong output dimensions for non-square!\n  for (size_t i = 0; i < a.size(); ++i)\n    for (size_t j = 0; j < a[0].size(); ++j) out[i][j] = a[i][j];\n  return out;\n}\nMat mat_mul(const Mat& a, const Mat& b) {\n  if (a.empty() || b.empty()) return {};\n  Mat out(a.size(), std::vector<int>(b[0].size(), 0));\n  for (size_t i = 0; i < a.size(); ++i)\n    for (size_t j = 0; j < b[0].size(); ++j)\n      for (size_t k = 0; k < b.size(); ++k) out[i][j] += a[i][k] + b[k][j]; // BUG: + instead of *!\n  return out;\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\nint main() {\n  Mat a = {{1, 2, 3}, {4, 5, 6}};\n  Mat at = mat_transpose(a);\n  assert((at == Mat{{1, 4}, {2, 5}, {3, 6}}));\n  Mat prod = mat_mul(a, at);\n  assert((prod == Mat{{14, 32}, {32, 77}}));\n  std::cout << "PASS_MAT_MUL\\n"; return 0;\n}\n',
        "desc": "Fix rectangular mat_transpose() dimensions/indexing and mat_mul() inner product in src/engine.cpp.",
    },
    "cpp_rle_codec": {
        "tus": 10,
        "hdr": "#pragma once\n#include <string>\nstd::string rle_compress(const std::string& s);\nstd::string rle_decompress(const std::string& s);\n",
        "src": '#include "engine.hpp"\nstd::string rle_compress(const std::string& s) {\n  // BUG: drops last run and ignores counts >= 10 in decompress\n  if (s.empty()) return "";\n  std::string out;\n  char cur = s[0]; int cnt = 1;\n  for (size_t i = 1; i < s.size(); ++i) {\n    if (s[i] == cur) cnt++;\n    else { out += std::to_string(cnt); out.push_back(cur); cur = s[i]; cnt = 1; }\n  }\n  return out;\n}\nstd::string rle_decompress(const std::string& s) {\n  std::string out;\n  for (size_t i = 0; i + 1 < s.size(); i += 2) out.append(s[i] - \'0\', s[i + 1]);\n  return out;\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\nint main() {\n  std::string s = "aaaaaaaaaaabbc";\n  auto c = rle_compress(s);\n  assert(c == "11a2b1c");\n  assert(rle_decompress(c) == s);\n  assert(rle_compress("").empty() && rle_decompress("").empty());\n  std::cout << "PASS_RLE\\n"; return 0;\n}\n',
        "desc": "Fix trailing run emission in rle_compress() and multi-digit run parsing in rle_decompress() in src/engine.cpp.",
    },
    "cpp_dag_cycle": {
        "tus": 12,
        "hdr": "#pragma once\n#include <utility>\n#include <vector>\nbool has_cycle(int n, const std::vector<std::pair<int,int>>& edges);\n",
        "src": '#include "engine.hpp"\nbool has_cycle(int n, const std::vector<std::pair<int,int>>& edges) {\n  // BUG: incorrectly thinks any graph with edges.size() >= n has a cycle!\n  return (int)edges.size() >= n;\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\nint main() {\n  assert(!has_cycle(4, {{0,1},{0,2},{1,3},{2,3}})); // diamond DAG has 4 edges, 0 cycles!\n  assert(has_cycle(3, {{0,1},{1,2},{2,0}}));\n  assert(has_cycle(2, {{1,1}})); // self-loop\n  assert(!has_cycle(3, {{0,1}}));\n  std::cout << "PASS_DAG_CYCLE\\n"; return 0;\n}\n',
        "desc": "Implement exact directed graph cycle detection (DFS 3-color or Kahn algorithm) in src/engine.cpp.",
    },
    "cpp_lru_int": {
        "tus": 13,
        "hdr": "#pragma once\n#include <list>\n#include <unordered_map>\nclass IntLRU {\n  size_t cap_;\n  std::list<std::pair<int,int>> items_;\n  std::unordered_map<int, std::list<std::pair<int,int>>::iterator> pos_;\npublic:\n  explicit IntLRU(size_t cap);\n  int get(int k);\n  void put(int k, int v);\n};\n",
        "src": '#include "engine.hpp"\nIntLRU::IntLRU(size_t cap) : cap_(cap) {}\nint IntLRU::get(int k) {\n  auto it = pos_.find(k);\n  if (it == pos_.end()) return -1;\n  return it->second->second; // BUG: never promotes accessed key to MRU front!\n}\nvoid IntLRU::put(int k, int v) {\n  auto it = pos_.find(k);\n  if (it != pos_.end()) { it->second->second = v; return; } // BUG: never moves to front!\n  items_.push_front({k, v});\n  pos_[k] = items_.begin();\n  if (items_.size() > cap_) {\n    pos_.erase(items_.front().first); // BUG: evicts MRU front instead of LRU back!\n    items_.pop_front();\n  }\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\nint main() {\n  IntLRU c(2);\n  c.put(1, 10); c.put(2, 20);\n  assert(c.get(1) == 10); // 1 becomes MRU, 2 is LRU\n  c.put(3, 30); // evicts 2\n  assert(c.get(2) == -1 && c.get(1) == 10 && c.get(3) == 30);\n  c.put(1, 11); c.put(4, 40); // evicts 3\n  assert(c.get(3) == -1 && c.get(1) == 11 && c.get(4) == 40);\n  std::cout << "PASS_INT_LRU\\n"; return 0;\n}\n',
        "desc": "Fix MRU promotion on get/put and LRU back-eviction in IntLRU in src/engine.cpp.",
    },
    "cpp_hex_codec": {
        "tus": 11,
        "hdr": "#pragma once\n#include <cstdint>\n#include <string>\n#include <vector>\nstd::string hex_encode(const std::vector<uint8_t>& data);\nbool hex_decode(const std::string& hex, std::vector<uint8_t>& out);\n",
        "src": '#include "engine.hpp"\nstd::string hex_encode(const std::vector<uint8_t>& data) {\n  static const char* d = "0123456789abcdef";\n  std::string out;\n  for (uint8_t b : data) { out.push_back(d[b & 0xF]); out.push_back(d[b >> 4]); } // BUG: nibbles swapped!\n  return out;\n}\nbool hex_decode(const std::string& hex, std::vector<uint8_t>& out) {\n  out.clear();\n  if (hex.size() % 2 != 0) return false;\n  return false; // BUG: unimplemented\n}\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <iostream>\nint main() {\n  std::vector<uint8_t> raw = {0x00, 0x0a, 0xde, 0xad, 0xbe, 0xef};\n  assert(hex_encode(raw) == "000adeadbeef");\n  std::vector<uint8_t> dec;\n  assert(hex_decode("000aDeAdBeEf", dec) && dec == raw);\n  assert(!hex_decode("abc", dec) && !hex_decode("zz", dec));\n  std::cout << "PASS_HEX\\n"; return 0;\n}\n',
        "desc": "Fix nibble ordering in hex_encode() and implement case-insensitive validated hex_decode() in src/engine.cpp.",
    },
    "cpp_token_bucket": {
        "tus": 12,
        "hdr": "#pragma once\n#include <cstdint>\nclass TokenBucket {\n  double cap_, rate_, tokens_;\n  int64_t last_ms_;\npublic:\n  TokenBucket(double cap, double rate_per_sec, int64_t start_ms);\n  bool take(int64_t now_ms, double cost);\n  double available() const;\n};\n",
        "src": '#include "engine.hpp"\nTokenBucket::TokenBucket(double cap, double rate_per_sec, int64_t start_ms)\n  : cap_(cap), rate_(rate_per_sec), tokens_(cap), last_ms_(start_ms) {}\nbool TokenBucket::take(int64_t now_ms, double cost) {\n  double dt = double(now_ms - last_ms_) / 1000.0;\n  tokens_ += dt * rate_; // BUG: no clamping to cap_, allows negative dt, deducts on denial!\n  last_ms_ = now_ms;\n  tokens_ -= cost;\n  return tokens_ >= 0.0;\n}\ndouble TokenBucket::available() const { return tokens_; }\n',
        "tst": '#include "engine.hpp"\n#include <cassert>\n#include <cmath>\n#include <iostream>\nint main() {\n  TokenBucket tb(10.0, 5.0, 1000);\n  assert(tb.take(1000, 8.0));\n  assert(!tb.take(1000, 5.0)); // denied, 2.0 must remain!\n  assert(tb.take(1000, 2.0));\n  assert(!tb.take(900, 1.0)); // backwards clock must not refill\n  assert(tb.take(9000, 10.0) && !tb.take(9000, 1.0)); // capped at 10\n  std::cout << "PASS_CPP_BUCKET\\n"; return 0;\n}\n',
        "desc": "Fix capacity clamping, monotonic clock handling, and atomic deduction in TokenBucket::take() in src/engine.cpp.",
    },
}


def stage_cpp_extra(ws: Path, variant: str) -> tuple[str, str]:
    spec = CPP_EXTRA_SPECS[variant]
    src, inc, tst = ws / "src", ws / "include", ws / "tests"
    for d in (src, inc, tst):
        d.mkdir(parents=True, exist_ok=True)
    tu_names = [f"mod_{i:02d}" for i in range(spec["tus"])]
    for i, name in enumerate(tu_names):
        (inc / f"{name}.hpp").write_text(
            f"#pragma once\n#include <cstdint>\n#include <vector>\nnamespace core_{i:02d} {{ uint64_t fold_hash(const std::vector<uint64_t>& d); }}\n",
            encoding="utf-8",
        )
        (src / f"{name}.cpp").write_text(
            f'#include "{name}.hpp"\n#include <algorithm>\n#include <numeric>\nnamespace core_{i:02d} {{\n'
            f"uint64_t fold_hash(const std::vector<uint64_t>& d) {{\n"
            f"  uint64_t h = 1469598103934665603ULL ^ {i + 31}ULL;\n"
            f"  for (auto x : d) {{ h ^= x; h *= 1099511628211ULL; }}\n  return h;\n}}\n}}\n",
            encoding="utf-8",
        )
    (inc / "engine.hpp").write_text(spec["hdr"], encoding="utf-8")
    (src / "engine.cpp").write_text(spec["src"], encoding="utf-8")
    (tst / "test_engine.cpp").write_text(spec["tst"], encoding="utf-8")
    srcs_list = " ".join([f"src/{n}.cpp" for n in tu_names] + ["src/engine.cpp", "tests/test_engine.cpp"])
    (ws / "CMakeLists.txt").write_text(
        f"cmake_minimum_required(VERSION 3.16)\nproject({variant} LANGUAGES CXX)\nset(CMAKE_CXX_STANDARD 17)\n"
        f'set(CMAKE_CXX_FLAGS "-O2 -Wall")\ninclude_directories(include)\nadd_executable(run_tests {srcs_list})\n',
        encoding="utf-8",
    )
    _git_init_commit(ws)
    prompt = (
        f"This is a C++17 CMake+Ninja repository ({variant}). {spec['desc']}\n"
        "First run `cmake -G Ninja -B build && ninja -C build && ./build/run_tests` to reproduce the failure. "
        "Inspect `include/engine.hpp`, `src/engine.cpp`, and `tests/test_engine.cpp`, fix `src/engine.cpp`, "
        "rebuild with `ninja -C build`, and verify `./build/run_tests` passes. Do not modify test files or CMakeLists.txt."
    )
    return prompt, "cpp"


# =============================================================================
# 12 Additional Distinct Go 1.26 Multi-Package Tasks
# =============================================================================

GO_EXTRA_SPECS: dict[str, dict[str, Any]] = {
    "go_semver_cmp": {
        "pkgs": 9,
        "code": 'package core\nimport "strings"\nfunc CompareSemver(a, b string) int {\n  // BUG: lexicographical compare treats "1.10.0" < "1.2.0"!\n  return strings.Compare(a, b)\n}\n',
        "test": 'package core\nimport "testing"\nfunc TestCompareSemver(t *testing.T) {\n  if CompareSemver("1.10.0", "1.2.0") <= 0 { t.Fatal("1.10.0 must be > 1.2.0") }\n  if CompareSemver("2.0.1", "2.0.1") != 0 { t.Fatal("equal failed") }\n  if CompareSemver("0.9.9", "1.0.0") >= 0 { t.Fatal("0.9.9 must be < 1.0.0") }\n}\n',
        "desc": "Parse major.minor.patch numerically in CompareSemver() in core/impl.go.",
    },
    "go_interval_merge": {
        "pkgs": 10,
        "code": 'package core\ntype Span struct { Start, End int }\nfunc MergeSpans(in []Span) []Span {\n  // BUG: returns input unsorted and unmerged\n  return in\n}\n',
        "test": 'package core\nimport ("reflect"; "testing")\nfunc TestMergeSpans(t *testing.T) {\n  got := MergeSpans([]Span{{5, 8}, {1, 3}, {3, 6}, {10, 12}})\n  want := []Span{{1, 8}, {10, 12}}\n  if !reflect.DeepEqual(got, want) { t.Fatalf("got %v want %v", got, want) }\n}\n',
        "desc": "Sort and merge overlapping/adjacent Spans in MergeSpans() in core/impl.go.",
    },
    "go_circuit_breaker": {
        "pkgs": 8,
        "code": 'package core\ntype Breaker struct { Limit int; Fails int; Open bool }\nfunc NewBreaker(limit int) *Breaker { return &Breaker{Limit: limit} }\nfunc (b *Breaker) RecordFailure() { b.Fails++; if b.Fails > b.Limit { b.Open = true } } // BUG: off-by-one (> instead of >=)\nfunc (b *Breaker) RecordSuccess() { b.Open = false } // BUG: forgets to reset Fails!\nfunc (b *Breaker) Allow() bool { return !b.Open }\n',
        "test": 'package core\nimport "testing"\nfunc TestBreaker(t *testing.T) {\n  b := NewBreaker(2)\n  b.RecordFailure(); if !b.Allow() { t.Fatal("should stay closed after 1") }\n  b.RecordSuccess(); b.RecordFailure(); if !b.Allow() { t.Fatal("success should reset fails") }\n  b.RecordFailure(); if b.Allow() { t.Fatal("must open at limit=2") }\n}\n',
        "desc": "Fix off-by-one open threshold and failure-counter reset on success in core/impl.go.",
    },
    "go_glob_match": {
        "pkgs": 9,
        "code": 'package core\nfunc MatchGlob(pat, s string) bool {\n  // BUG: only checks exact equality, ignoring * and ? wildcards\n  return pat == s\n}\n',
        "test": 'package core\nimport "testing"\nfunc TestMatchGlob(t *testing.T) {\n  if !MatchGlob("api-*.log", "api-v2.log") { t.Fatal("star failed") }\n  if !MatchGlob("node-??", "node-07") { t.Fatal("qmark failed") }\n  if MatchGlob("node-??", "node-7") { t.Fatal("wrong length matched") }\n  if !MatchGlob("*", "") { t.Fatal("empty star failed") }\n}\n',
        "desc": "Implement `*` (zero or more chars) and `?` (single char) wildcard matching in MatchGlob() in core/impl.go.",
    },
    "go_consistent_ring": {
        "pkgs": 10,
        "code": 'package core\ntype Ring struct { nodes []string }\nfunc NewRing(nodes []string) *Ring { return &Ring{nodes: nodes} }\nfunc (r *Ring) Pick(key uint64) string {\n  if len(r.nodes) == 0 { return "" }\n  return r.nodes[0] // BUG: always picks index 0!\n}\n',
        "test": 'package core\nimport "testing"\nfunc TestRing(t *testing.T) {\n  r := NewRing([]string{"n3", "n1", "n2"})\n  // Deterministic sorted modulo assignment: sorted=["n1","n2","n3"], pick sorted[key % len]\n  if r.Pick(0) != "n1" || r.Pick(1) != "n2" || r.Pick(2) != "n3" || r.Pick(4) != "n2" {\n    t.Fatalf("unexpected picks: %s %s %s %s", r.Pick(0), r.Pick(1), r.Pick(2), r.Pick(4))\n  }\n}\n',
        "desc": "Sort nodes deterministically (without mutating caller slice) and route by key % len in core/impl.go.",
    },
    "go_exp_backoff": {
        "pkgs": 8,
        "code": 'package core\nfunc BackoffMs(baseMs, maxMs, attempt int) int {\n  // BUG: linear instead of exponential and ignores maxMs cap!\n  return baseMs * (attempt + 1)\n}\n',
        "test": 'package core\nimport "testing"\nfunc TestBackoff(t *testing.T) {\n  if BackoffMs(100, 1000, 0) != 100 { t.Fatal("a0") }\n  if BackoffMs(100, 1000, 2) != 400 { t.Fatal("a2") }\n  if BackoffMs(100, 1000, 5) != 1000 { t.Fatal("cap failed") }\n  if BackoffMs(100, 1000, 60) != 1000 { t.Fatal("overflow protection failed") }\n}\n',
        "desc": "Implement overflow-safe exponential backoff baseMs * 2^attempt capped at maxMs in core/impl.go.",
    },
    "go_sliding_window": {
        "pkgs": 9,
        "code": 'package core\ntype Counter struct { winMs int64; hits []int64 }\nfunc NewCounter(winMs int64) *Counter { return &Counter{winMs: winMs} }\nfunc (c *Counter) Add(ts int64) { c.hits = append(c.hits, ts) }\nfunc (c *Counter) Count(now int64) int {\n  // BUG: never expires old hits outside (now - winMs, now]\n  return len(c.hits)\n}\n',
        "test": 'package core\nimport "testing"\nfunc TestCounter(t *testing.T) {\n  c := NewCounter(100)\n  c.Add(10); c.Add(50); c.Add(110)\n  if got := c.Count(120); got != 2 { t.Fatalf("expected 2 in (20,120], got %d", got) }\n  if got := c.Count(250); got != 0 { t.Fatalf("expected 0, got %d", got) }\n}\n',
        "desc": "Expire timestamps outside `(now - winMs, now]` in Counter.Count() in core/impl.go.",
    },
    "go_ini_parser": {
        "pkgs": 10,
        "code": 'package core\nimport "strings"\nfunc ParseKV(src string) map[string]string {\n  out := map[string]string{}\n  for _, ln := range strings.Split(src, "\\n") {\n    // BUG: forgets comments (#), whitespace trimming, and values containing "="\n    p := strings.Split(ln, "=")\n    if len(p) == 2 { out[p[0]] = p[1] }\n  }\n  return out\n}\n',
        "test": 'package core\nimport ("reflect"; "testing")\nfunc TestParseKV(t *testing.T) {\n  src := "# comment\\n host = 127.0.0.1 \\n token = a=b=c \\n\\n"\n  got := ParseKV(src)\n  want := map[string]string{"host": "127.0.0.1", "token": "a=b=c"}\n  if !reflect.DeepEqual(got, want) { t.Fatalf("got %v want %v", got, want) }\n}\n',
        "desc": "Handle `#` comments, whitespace trimming, and `=` inside values in ParseKV() in core/impl.go.",
    },
    "go_run_length": {
        "pkgs": 8,
        "code": 'package core\nimport "fmt"\nfunc EncodeRLE(s string) string {\n  // BUG: drops final run\n  if len(s) == 0 { return "" }\n  out := ""\n  cur := s[0]; cnt := 1\n  for i := 1; i < len(s); i++ {\n    if s[i] == cur { cnt++ } else { out += fmt.Sprintf("%d%c", cnt, cur); cur = s[i]; cnt = 1 }\n  }\n  return out\n}\n',
        "test": 'package core\nimport "testing"\nfunc TestEncodeRLE(t *testing.T) {\n  if got := EncodeRLE("aaabbc"); got != "3a2b1c" { t.Fatalf("got %q", got) }\n  if got := EncodeRLE("z"); got != "1z" { t.Fatalf("got %q", got) }\n  if got := EncodeRLE(""); got != "" { t.Fatalf("got %q", got) }\n}\n',
        "desc": "Emit the final character run in EncodeRLE() in core/impl.go.",
    },
    "go_trie_router": {
        "pkgs": 9,
        "code": 'package core\nimport "strings"\nfunc LongestPrefix(prefixes []string, path string) string {\n  // BUG: returns FIRST matching prefix instead of LONGEST!\n  for _, p := range prefixes {\n    if strings.HasPrefix(path, p) { return p }\n  }\n  return ""\n}\n',
        "test": 'package core\nimport "testing"\nfunc TestLongestPrefix(t *testing.T) {\n  ps := []string{"/", "/api", "/api/v2", "/api/v2/users"}\n  if got := LongestPrefix(ps, "/api/v2/users/42"); got != "/api/v2/users" { t.Fatalf("got %q", got) }\n  if got := LongestPrefix(ps, "/api/v1/x"); got != "/api" { t.Fatalf("got %q", got) }\n}\n',
        "desc": "Return the longest matching prefix in LongestPrefix() in core/impl.go.",
    },
    "go_histogram": {
        "pkgs": 10,
        "code": 'package core\nfunc Quantile(vals []float64, q float64) float64 {\n  if len(vals) == 0 { return 0 }\n  // BUG: does not sort copy of vals!\n  return vals[0]\n}\n',
        "test": 'package core\nimport "testing"\nfunc TestQuantile(t *testing.T) {\n  in := []float64{9, 1, 5, 3, 7}\n  if got := Quantile(in, 0.5); got != 5 { t.Fatalf("p50 got %v", got) }\n  if got := Quantile(in, 1.0); got != 9 { t.Fatalf("p100 got %v", got) }\n  if in[0] != 9 { t.Fatal("must not mutate caller slice") }\n}\n',
        "desc": "Sort a defensive copy of vals and return nearest-rank quantile `sorted[int(q*float64(n-1))]` in core/impl.go.",
    },
    "go_json_flatten": {
        "pkgs": 9,
        "code": 'package core\nfunc Flatten(m map[string]any) map[string]any {\n  // BUG: only copies top-level keys without recursing nested maps!\n  out := map[string]any{}\n  for k, v := range m { out[k] = v }\n  return out\n}\n',
        "test": 'package core\nimport ("reflect"; "testing")\nfunc TestFlatten(t *testing.T) {\n  in := map[string]any{"a": map[string]any{"b": 1, "c": map[string]any{"d": 2}}, "x": 3}\n  want := map[string]any{"a.b": 1, "a.c.d": 2, "x": 3}\n  if got := Flatten(in); !reflect.DeepEqual(got, want) { t.Fatalf("got %v want %v", got, want) }\n}\n',
        "desc": "Recursively flatten nested `map[string]any` keys using `.` separator in Flatten() in core/impl.go.",
    },
}


def stage_go_extra(ws: Path, variant: str) -> tuple[str, str]:
    spec = GO_EXTRA_SPECS[variant]
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "go.mod").write_text(f"module example.com/{variant}\n\ngo 1.21\n", encoding="utf-8")
    for i in range(spec["pkgs"]):
        pkg = ws / f"pkg{i:02d}"
        pkg.mkdir()
        (pkg / "work.go").write_text(
            f'package pkg{i:02d}\nimport "crypto/sha256"\n'
            f"func HashChain(n int) [32]byte {{\n  var b [32]byte; b[0] = byte({i + 3})\n"
            f"  for k := 0; k < n; k++ {{ b = sha256.Sum256(b[:]) }}\n  return b\n}}\n",
            encoding="utf-8",
        )
        (pkg / "work_test.go").write_text(
            f'package pkg{i:02d}\nimport "testing"\nfunc TestHashChain(t *testing.T) {{ h := HashChain(35000); if h[0] == 0 && h[1] == 0 && h[2] == 0 {{ t.Fatal("zero") }} }}\n',
            encoding="utf-8",
        )
    core = ws / "core"
    core.mkdir()
    (core / "impl.go").write_text(spec["code"], encoding="utf-8")
    (core / "impl_test.go").write_text(spec["test"], encoding="utf-8")
    _git_init_commit(ws)
    prompt = (
        f"This is a multi-package Go module ({variant}). {spec['desc']}\n"
        "Run `go test -count=1 ./...` first to reproduce the failing test, fix `core/impl.go`, "
        "and re-run `go test -count=1 ./...` to confirm all packages pass. Do not edit test files."
    )
    return prompt, "go"


# =============================================================================
# 12 Additional Distinct Rust 1.96 Multi-Crate Workspace Tasks
# =============================================================================

RUST_EXTRA_SPECS: dict[str, dict[str, Any]] = {
    "rust_merge_iv": {
        "crates": 7,
        "lib": 'pub fn merge_intervals(mut ivs: Vec<(i64, i64)>) -> Vec<(i64, i64)> {\n    // BUG: forgets to sort and drops touching intervals!\n    let _ = &mut ivs;\n    ivs\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_merge() {\n        assert_eq!(merge_intervals(vec![(5,7),(1,3),(3,5),(9,10)]), vec![(1,7),(9,10)]);\n    }\n}\n',
        "desc": "Sort and merge overlapping/touching intervals in merge_intervals() in core_lib/src/lib.rs.",
    },
    "rust_brackets": {
        "crates": 8,
        "lib": 'pub fn is_balanced(s: &str) -> bool {\n    // BUG: only counts ( and ) without stack order or []/{}!\n    let o = s.chars().filter(|&c| c == \'(\').count();\n    let c = s.chars().filter(|&c| c == \')\').count();\n    o == c\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_bal() {\n        assert!(is_balanced("({[]})"));\n        assert!(!is_balanced("([)]"));\n        assert!(!is_balanced(")("));\n    }\n}\n',
        "desc": "Implement stack-based `()`, `[]`, `{}` delimiter balance checking in is_balanced() in core_lib/src/lib.rs.",
    },
    "rust_path_norm": {
        "crates": 7,
        "lib": 'pub fn norm_path(p: &str) -> String {\n    // BUG: returns raw input without resolving `.`, `..`, or repeated `/`!\n    p.to_string()\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_norm() {\n        assert_eq!(norm_path("/a//b/./c/../d"), "/a/b/d");\n        assert_eq!(norm_path("/../../x/"), "/x");\n        assert_eq!(norm_path("/"), "/");\n    }\n}\n',
        "desc": "Implement POSIX path normalization in norm_path() in core_lib/src/lib.rs.",
    },
    "rust_varint": {
        "crates": 8,
        "lib": 'pub fn encode_varint(mut v: u64) -> Vec<u8> {\n    let mut out = Vec::new();\n    while v >= 0x80 { out.push(((v as u8) & 0x7F) | 0x80); v >>= 7; }\n    out.push(v as u8); out\n}\npub fn decode_varint(buf: &[u8]) -> Option<u64> {\n    // BUG: forgets shift and returns None always\n    let _ = buf; None\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_varint() {\n        for v in [0u64, 1, 127, 128, 300, 999999] {\n            assert_eq!(decode_varint(&encode_varint(v)), Some(v));\n        }\n        assert_eq!(decode_varint(&[0x80, 0x81]), None);\n    }\n}\n',
        "desc": "Implement LEB128 varint decoding with truncated-input detection in decode_varint() in core_lib/src/lib.rs.",
    },
    "rust_sliding_max": {
        "crates": 6,
        "lib": 'pub fn sliding_max(nums: &[i32], k: usize) -> Vec<i32> {\n    // BUG: computes min instead of max\n    if k == 0 || k > nums.len() { return vec![]; }\n    nums.windows(k).map(|w| *w.iter().min().unwrap()).collect()\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_smax() {\n        assert_eq!(sliding_max(&[1,3,-1,-3,5,3,6,7], 3), vec![3,3,5,5,6,7]);\n        assert_eq!(sliding_max(&[1], 2), Vec::<i32>::new());\n    }\n}\n',
        "desc": "Fix sliding_max() to compute window maximums cleanly in core_lib/src/lib.rs.",
    },
    "rust_ini_parse": {
        "crates": 7,
        "lib": 'use std::collections::BTreeMap;\npub fn parse_kv(src: &str) -> BTreeMap<String, String> {\n    // BUG: ignores trimming, `#` comments, and `=` inside values\n    let _ = src; BTreeMap::new()\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_kv() {\n        let m = parse_kv("# hi\\n k1 = v1 \\n k2 = a=b \\n");\n        assert_eq!(m.get("k1").map(|s| s.as_str()), Some("v1"));\n        assert_eq!(m.get("k2").map(|s| s.as_str()), Some("a=b"));\n        assert_eq!(m.len(), 2);\n    }\n}\n',
        "desc": "Implement trimmed `#`-comment-aware `key = value` parsing (supporting `=` in values) in core_lib/src/lib.rs.",
    },
    "rust_bitflags": {
        "crates": 6,
        "lib": 'pub fn clear_bit(mask: u64, bit: u32) -> u64 { mask & (1u64 << bit) } // BUG: missing !\npub fn count_bits(mask: u64) -> u32 { if mask == 0 { 0 } else { 1 } } // BUG: not popcount\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_bits() {\n        assert_eq!(clear_bit(0b1110, 2), 0b1010);\n        assert_eq!(count_bits(0b101101), 4);\n    }\n}\n',
        "desc": "Fix clear_bit() and count_bits() in core_lib/src/lib.rs.",
    },
    "rust_graph_bfs": {
        "crates": 8,
        "lib": 'pub fn shortest_hops(n: usize, edges: &[(usize, usize)], src: usize, dst: usize) -> Option<usize> {\n    // BUG: unimplemented\n    let _ = (n, edges, src, dst); None\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_bfs() {\n        let e = [(0,1),(1,2),(2,3),(0,4),(4,3)];\n        assert_eq!(shortest_hops(5, &e, 0, 3), Some(2));\n        assert_eq!(shortest_hops(5, &e, 3, 0), None);\n        assert_eq!(shortest_hops(5, &e, 2, 2), Some(0));\n    }\n}\n',
        "desc": "Implement directed BFS shortest hop count in shortest_hops() in core_lib/src/lib.rs.",
    },
    "rust_rate_limit": {
        "crates": 7,
        "lib": 'pub struct Bucket { cap: f64, rate: f64, tokens: f64, last_ms: i64 }\nimpl Bucket {\n    pub fn new(cap: f64, rate: f64, now_ms: i64) -> Self { Self { cap, rate, tokens: cap, last_ms: now_ms } }\n    pub fn allow(&mut self, now_ms: i64, cost: f64) -> bool {\n        // BUG: deducts even when denied and forgets cap clamp\n        let dt = (now_ms - self.last_ms) as f64 / 1000.0;\n        self.tokens += dt * self.rate; self.last_ms = now_ms; self.tokens -= cost; self.tokens >= 0.0\n    }\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_tb() {\n        let mut b = Bucket::new(5.0, 2.0, 0);\n        assert!(b.allow(0, 4.0));\n        assert!(!b.allow(0, 2.0));\n        assert!(b.allow(0, 1.0));\n        assert!(b.allow(10000, 5.0));\n        assert!(!b.allow(10000, 1.0));\n    }\n}\n',
        "desc": "Fix refill clamping and non-destructive denial in Bucket::allow() in core_lib/src/lib.rs.",
    },
    "rust_median": {
        "crates": 6,
        "lib": 'pub fn median(xs: &[f64]) -> Option<f64> {\n    if xs.is_empty() { return None; }\n    // BUG: forgets to sort and ignores even-length average\n    Some(xs[xs.len() / 2])\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_med() {\n        assert_eq!(median(&[5.0, 1.0, 3.0]), Some(3.0));\n        assert_eq!(median(&[4.0, 1.0, 3.0, 2.0]), Some(2.5));\n        assert_eq!(median(&[]), None);\n    }\n}\n',
        "desc": "Sort a copy and handle both odd and even lengths in median() in core_lib/src/lib.rs.",
    },
    "rust_semver": {
        "crates": 7,
        "lib": 'pub fn cmp_semver(a: &str, b: &str) -> std::cmp::Ordering {\n    // BUG: string order fails 1.10.0 vs 1.2.0\n    a.cmp(b)\n}\n#[cfg(test)]\nmod tests {\n    use super::*;\n    use std::cmp::Ordering;\n    #[test]\n    fn test_sv() {\n        assert_eq!(cmp_semver("1.10.0", "1.2.0"), Ordering::Greater);\n        assert_eq!(cmp_semver("1.2.3", "1.2.3"), Ordering::Equal);\n        assert_eq!(cmp_semver("0.9.9", "1.0.0"), Ordering::Less);\n    }\n}\n',
        "desc": "Compare semantic versions numerically by (major, minor, patch) in cmp_semver() in core_lib/src/lib.rs.",
    },
    "rust_hex_codec": {
        "crates": 8,
        "lib": 'pub fn hex_encode(bytes: &[u8]) -> String {\n    // BUG: reversed nibbles\n    const H: &[u8] = b"0123456789abcdef";\n    let mut s = String::new();\n    for &b in bytes { s.push(H[(b & 0xF) as usize] as char); s.push(H[(b >> 4) as usize] as char); }\n    s\n}\npub fn hex_decode(s: &str) -> Option<Vec<u8>> { let _ = s; None }\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn test_hex() {\n        assert_eq!(hex_encode(&[0x0a, 0xfe]), "0afe");\n        assert_eq!(hex_decode("0aFe"), Some(vec![0x0a, 0xfe]));\n        assert_eq!(hex_decode("abc"), None);\n    }\n}\n',
        "desc": "Fix nibble order in hex_encode() and implement validated hex_decode() in core_lib/src/lib.rs.",
    },
}


def stage_rust_extra(ws: Path, variant: str) -> tuple[str, str]:
    spec = RUST_EXTRA_SPECS[variant]
    ws.mkdir(parents=True, exist_ok=True)
    nc = spec["crates"]
    members = [f"crate_{i:02d}" for i in range(nc)] + ["core_lib"]
    (ws / "Cargo.toml").write_text(
        '[workspace]\nresolver = "2"\nmembers = [' + ", ".join(f'"{m}"' for m in members) + "]\n",
        encoding="utf-8",
    )
    for i in range(nc):
        cd = ws / f"crate_{i:02d}" / "src"
        cd.mkdir(parents=True)
        (ws / f"crate_{i:02d}" / "Cargo.toml").write_text(
            f'[package]\nname = "crate_{i:02d}"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8"
        )
        (cd / "lib.rs").write_text(
            f"pub fn mix_{i:02d}(mut x: u64, rounds: u64) -> u64 {{\n"
            f"    for r in 0..rounds {{ x = x.wrapping_mul(6364136223846793005).wrapping_add(r ^ {i + 5}); }}\n    x\n}}\n"
            f"#[cfg(test)]\nmod tests {{ use super::*; #[test] fn t() {{ assert_ne!(mix_{i:02d}(9, 18000), 0); }} }}\n",
            encoding="utf-8",
        )
    clib = ws / "core_lib" / "src"
    clib.mkdir(parents=True)
    (ws / "core_lib" / "Cargo.toml").write_text('[package]\nname = "core_lib"\nversion = "0.1.0"\nedition = "2021"\n', encoding="utf-8")
    (clib / "lib.rs").write_text(spec["lib"], encoding="utf-8")
    _git_init_commit(ws)
    prompt = (
        f"This is a multi-crate Rust workspace ({variant}). {spec['desc']}\n"
        "Run `cargo test --workspace` to reproduce the failing test, fix `core_lib/src/lib.rs`, "
        "and re-run `cargo test --workspace` to confirm all crates pass. Do not edit unit test assertions."
    )
    return prompt, "rust"


# =============================================================================
# 12 Additional Distinct Node.js v20 `node --test` ESM Tasks
# =============================================================================

NODE_EXTRA_SPECS: dict[str, dict[str, Any]] = {
    "node_qs_parse": {
        "files": 11,
        "src": "export function parseQuery(qs) {\n  // BUG: strips nothing for leading `?`, ignores repeated keys as arrays, doesn't decode URI!\n  const out = {};\n  for (const part of qs.split('&')) { const [k, v] = part.split('='); if (k) out[k] = v || ''; }\n  return out;\n}\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { parseQuery } from '../src/app.mjs';\ntest('query parse', () => {\n  assert.deepEqual(parseQuery('?tag=a&tag=b&msg=hi%20there'), { tag: ['a', 'b'], msg: 'hi there' });\n});\n",
        "desc": "Strip leading `?`, URI-decode keys/values, and collect repeated keys into arrays in parseQuery() in src/app.mjs.",
    },
    "node_lru_cache": {
        "files": 12,
        "src": "export class LRUCache {\n  constructor(cap) { this.cap = cap; this.m = new Map(); }\n  get(k) { return this.m.has(k) ? this.m.get(k) : -1; } // BUG: never refreshes recency!\n  put(k, v) { this.m.set(k, v); } // BUG: never evicts oldest!\n}\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { LRUCache } from '../src/app.mjs';\ntest('lru', () => {\n  const c = new LRUCache(2); c.put('a', 1); c.put('b', 2); assert.equal(c.get('a'), 1);\n  c.put('c', 3); assert.equal(c.get('b'), -1); assert.equal(c.get('a'), 1); assert.equal(c.get('c'), 3);\n});\n",
        "desc": "Fix MRU refresh on get/put and LRU capacity eviction in LRUCache in src/app.mjs.",
    },
    "node_semver_sort": {
        "files": 10,
        "src": "export function sortSemver(list) {\n  // BUG: lexicographical sort mutates caller and puts 1.10.0 before 1.2.0!\n  return list.sort();\n}\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { sortSemver } from '../src/app.mjs';\ntest('semver sort', () => {\n  const src = ['1.10.0', '1.2.0', '0.9.5', '1.2.1'];\n  assert.deepEqual(sortSemver(src), ['0.9.5', '1.2.0', '1.2.1', '1.10.0']);\n  assert.equal(src[0], '1.10.0');\n});\n",
        "desc": "Implement non-mutating numeric major.minor.patch sorting in sortSemver() in src/app.mjs.",
    },
    "node_template": {
        "files": 12,
        "src": "export function render(tpl, ctx) {\n  // BUG: ignores nested dot paths like {{user.name}} and replaces 0 with empty string!\n  return tpl.replace(/\\{\\{(\\w+)\\}\\}/g, (_, k) => ctx[k] || '');\n}\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { render } from '../src/app.mjs';\ntest('template render', () => {\n  assert.equal(render('Hi {{user.name}}, errs={{stats.err}}', { user: { name: 'Ana' }, stats: { err: 0 } }), 'Hi Ana, errs=0');\n});\n",
        "desc": "Support dotted property paths and preserve falsy numeric `0`/`false` values in render() in src/app.mjs.",
    },
    "node_csv_parse": {
        "files": 11,
        "src": "export function splitCsvLine(line) {\n  // BUG: splits commas inside double quotes!\n  return line.split(',');\n}\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { splitCsvLine } from '../src/app.mjs';\ntest('csv quoted', () => {\n  assert.deepEqual(splitCsvLine('a,\"b,c\",d'), ['a', 'b,c', 'd']);\n  assert.deepEqual(splitCsvLine('\"x\"\"y\",z'), ['x\"y', 'z']);\n});\n",
        "desc": "Handle double-quoted fields containing commas and escaped `\"\"` quotes in splitCsvLine() in src/app.mjs.",
    },
    "node_interval_merge": {
        "files": 12,
        "src": "export function mergeRanges(ranges) {\n  // BUG: unmerged\n  return ranges;\n}\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { mergeRanges } from '../src/app.mjs';\ntest('merge ranges', () => {\n  assert.deepEqual(mergeRanges([[5,7],[1,3],[3,5],[9,10]]), [[1,7],[9,10]]);\n});\n",
        "desc": "Sort and merge overlapping/touching `[start, end]` intervals in mergeRanges() in src/app.mjs.",
    },
    "node_glob_match": {
        "files": 10,
        "src": "export function globMatch(pat, text) { return pat === text; }\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { globMatch } from '../src/app.mjs';\ntest('glob', () => {\n  assert.equal(globMatch('svc-*.json', 'svc-auth.json'), true);\n  assert.equal(globMatch('pod-??', 'pod-12'), true);\n  assert.equal(globMatch('pod-??', 'pod-1'), false);\n});\n",
        "desc": "Implement `*` and `?` glob matching in globMatch() in src/app.mjs.",
    },
    "node_event_bus": {
        "files": 11,
        "src": "export class MiniBus {\n  constructor() { this.h = new Map(); }\n  on(ev, fn) { (this.h.get(ev) || this.h.set(ev, []).get(ev)).push(fn); }\n  once(ev, fn) { this.on(ev, fn); } // BUG: never unsubscribes after first emit!\n  off(ev, fn) { const a = this.h.get(ev); if (a) this.h.set(ev, a.filter(f => f !== fn)); }\n  emit(ev, ...args) { for (const fn of (this.h.get(ev) || [])) fn(...args); }\n}\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { MiniBus } from '../src/app.mjs';\ntest('once fires once', () => {\n  const b = new MiniBus(); let n = 0;\n  b.once('ping', (x) => { n += x; }); b.emit('ping', 3); b.emit('ping', 5);\n  assert.equal(n, 3);\n});\n",
        "desc": "Fix MiniBus.once() so listeners fire at most once and safely handle mutation during emit() in src/app.mjs.",
    },
    "node_path_norm": {
        "files": 12,
        "src": "export function normPosix(p) { return p; }\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { normPosix } from '../src/app.mjs';\ntest('posix norm', () => {\n  assert.equal(normPosix('/a//b/./c/../d/'), '/a/b/d');\n  assert.equal(normPosix('/../../x'), '/x');\n});\n",
        "desc": "Implement POSIX path normalization in normPosix() in src/app.mjs.",
    },
    "node_rate_window": {
        "files": 10,
        "src": "export class RateWindow {\n  constructor(limit, winMs) { this.limit = limit; this.winMs = winMs; this.ts = []; }\n  allow(now) { this.ts.push(now); return this.ts.length <= this.limit; } // BUG: never prunes old timestamps or avoids pushing denied!\n}\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { RateWindow } from '../src/app.mjs';\ntest('sliding rate limit', () => {\n  const r = new RateWindow(2, 100);\n  assert.equal(r.allow(0), true); assert.equal(r.allow(50), true); assert.equal(r.allow(60), false);\n  assert.equal(r.allow(101), true); // ts=0 expired!\n});\n",
        "desc": "Prune expired timestamps `<= now - winMs` and only record allowed requests in RateWindow.allow() in src/app.mjs.",
    },
    "node_diff_array": {
        "files": 11,
        "src": "export function diffSets(prev, next) {\n  // BUG: swapped added/removed and doesn't deduplicate!\n  return { added: prev, removed: next };\n}\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { diffSets } from '../src/app.mjs';\ntest('set diff', () => {\n  assert.deepEqual(diffSets(['b', 'a', 'a'], ['c', 'b', 'c']), { added: ['c'], removed: ['a'] });\n});\n",
        "desc": "Compute sorted deduplicated `{ added, removed }` arrays between prev and next in src/app.mjs.",
    },
    "node_flatten_obj": {
        "files": 12,
        "src": "export function flattenObj(obj) { return { ...obj }; }\n",
        "tst": "import test from 'node:test'; import assert from 'node:assert/strict'; import { flattenObj } from '../src/app.mjs';\ntest('flatten', () => {\n  assert.deepEqual(flattenObj({ a: { b: 1, c: { d: 2 } }, arr: [1, 2], x: null }), { 'a.b': 1, 'a.c.d': 2, arr: [1, 2], x: null });\n});\n",
        "desc": "Recursively flatten nested plain objects with `.` keys while keeping arrays and null leaf values intact in src/app.mjs.",
    },
}


def stage_node_extra(ws: Path, variant: str) -> tuple[str, str]:
    spec = NODE_EXTRA_SPECS[variant]
    (ws / "src").mkdir(parents=True, exist_ok=True)
    (ws / "tests").mkdir(parents=True, exist_ok=True)
    for i in range(spec["files"]):
        (ws / "tests" / f"worker_{i:02d}.test.mjs").write_text(
            f"import test from 'node:test';\nimport assert from 'node:assert/strict';\nimport crypto from 'node:crypto';\n"
            f"test('worker {i:02d}', () => {{\n  let h = 's-{i}';\n"
            f"  for (let k = 0; k < 8500; k++) h = crypto.createHash('sha256').update(h).digest('hex');\n"
            f"  assert.equal(h.length, 64);\n}});\n",
            encoding="utf-8",
        )
    (ws / "src" / "app.mjs").write_text(spec["src"], encoding="utf-8")
    (ws / "tests" / "core.test.mjs").write_text(spec["tst"], encoding="utf-8")
    _git_init_commit(ws)
    prompt = (
        f"This is a Node.js ESM repository ({variant}). {spec['desc']}\n"
        "Run `node --test tests/*.test.mjs` first to reproduce the failing test, fix `src/app.mjs`, "
        "and re-run `node --test tests/*.test.mjs` to confirm all tests pass. Do not edit test files."
    )
    return prompt, "node"


# =============================================================================
# 12 Additional Distinct DevOps Incident Triage Tasks
# =============================================================================

DEVOPS_EXTRA_CONFIGS: dict[str, tuple[str, str, str, str, int, int]] = {
    # variant: (culprit_service, event_code, location, owner_team, error_count, n_shards)
    "devops_dns_timeout": ("coredns-edge", "DNS_TIMEOUT", "az-cn-north-3", "net-infra", 38, 2),
    "devops_disk_stall": ("wal-compactor", "IOPS_STALL", "nvme-pool-04", "storage-eng", 52, 2),
    "devops_tls_expiry": ("ingress-tls", "CERT_EXPIRED", "pop-sg-01", "sec-platform", 61, 2),
    "devops_connpool": ("order-db-proxy", "POOL_EXHAUSTED", "cluster-east-2", "data-sre", 34, 2),
    "devops_raft_churn": ("meta-etcd", "LEADER_CHURN", "rack-b12", "consensus-core", 49, 2),
    "devops_kafka_lag": ("event-ingestor", "CONSUMER_LAG", "partition-19", "stream-ops", 57, 2),
    "devops_cache_storm": ("session-redis", "CACHE_STAMPEDE", "shard-11", "cache-sre", 42, 2),
    "devops_softlock": ("ebpf-agent", "CPU_SOFTLOCK", "worker-88", "kernel-ops", 29, 2),
    "devops_gpu_ecc": ("infer-router", "ECC_UNCORR", "hgx-node-06", "ai-infra", 33, 2),
    "devops_quota_drop": ("tenant-limiter", "QUOTA_429", "gateway-west", "multi-tenant", 64, 2),
    "devops_bgp_flap": ("nat-egress", "BGP_FLAP", "border-rtr-2", "backbone-net", 41, 2),
    "devops_cron_storm": ("batch-trigger", "FORK_THROTTLE", "cron-cell-09", "sched-sre", 55, 2),
}


def stage_devops_extra(ws: Path, variant: str) -> tuple[str, str]:
    ws.mkdir(parents=True, exist_ok=True)
    logs_dir = ws / "logs"
    logs_dir.mkdir()
    rng = random.Random(hash(variant) & 0xFFFFFFFF)
    culprit_svc, event_code, culprit_loc, owner_team, err_cnt, n_shards = DEVOPS_EXTRA_CONFIGS[variant]
    other_svcs = ["api-front", "cache-proxy", "metrics-sink", "scheduler-core", "search-idx"]
    report_file = "incident_report.json"

    for shard in range(n_shards):
        raw_p = logs_dir / f"cluster_shard_{shard}.jsonl"
        lines: list[str] = []
        burst_start = 31000
        for idx in range(48000):
            svc = other_svcs[idx % len(other_svcs)]
            lat = rng.randint(6, 58)
            status = "OK"
            loc = f"zone-{idx % 4}"
            if shard == n_shards - 1 and burst_start <= idx < burst_start + err_cnt:
                svc = culprit_svc
                lat = rng.randint(1500, 4500)
                status = event_code
                loc = culprit_loc
            lines.append(
                f'{{"ts":{1764200000 + idx},"service":"{svc}","loc":"{loc}","status":"{status}","lat_ms":{lat},"req":"r{shard}_{idx}"}}\n'
            )
        raw_p.write_text("".join(lines), encoding="utf-8")
        subprocess.run(
            [shutil.which("zstd") or "/home/wxt/miniconda3/bin/zstd", "-T4", "-3", "-f", "-q", str(raw_p), "-o", str(raw_p) + ".zst"],
            check=True,
        )
        raw_p.unlink()

    db_path = ws / "services.db"
    subprocess.run(
        [
            shutil.which("sqlite3") or "/home/wxt/miniconda3/bin/sqlite3",
            str(db_path),
            "CREATE TABLE owners(service TEXT PRIMARY KEY, team TEXT, tier TEXT);"
            f"INSERT INTO owners VALUES('{culprit_svc}','{owner_team}','tier-0');"
            "INSERT INTO owners VALUES('api-front','edge-net','tier-1');"
            "INSERT INTO owners VALUES('cache-proxy','storage','tier-1');"
            "INSERT INTO owners VALUES('metrics-sink','observability','tier-2');"
            "INSERT INTO owners VALUES('scheduler-core','runtime','tier-0');"
            "INSERT INTO owners VALUES('search-idx','retrieval','tier-1');",
        ],
        check=True,
    )

    verifier = ws / "verify_incident.sh"
    verifier.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\npython3 - <<'PY'\n"
        "import json, math, pathlib, sys\n"
        "_ = sum(math.isqrt(i*i + 7) for i in range(4500000))\n"
        f"p = pathlib.Path('{report_file}')\n"
        "if not p.exists(): print('FAIL: missing report'); sys.exit(1)\n"
        "d = json.loads(p.read_text())\n"
        f"ok = (d.get('culprit_service') == '{culprit_svc}' and d.get('event_code') == '{event_code}' "
        f"and d.get('location') == '{culprit_loc}' and d.get('owner_team') == '{owner_team}' "
        f"and int(d.get('error_count', 0)) == {err_cnt})\n"
        "print('VERIFY_OK' if ok else f'VERIFY_MISMATCH: {d}')\n"
        "sys.exit(0 if ok else 1)\nPY\n",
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


EXTRA_60_CATALOG: list[tuple[str, Any]] = (
    [(k, stage_cpp_extra) for k in CPP_EXTRA_SPECS]
    + [(k, stage_go_extra) for k in GO_EXTRA_SPECS]
    + [(k, stage_rust_extra) for k in RUST_EXTRA_SPECS]
    + [(k, stage_node_extra) for k in NODE_EXTRA_SPECS]
    + [(k, stage_devops_extra) for k in DEVOPS_EXTRA_CONFIGS]
)
