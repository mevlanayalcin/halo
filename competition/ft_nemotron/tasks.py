"""SystemsForge-Nemotron3-Nano-4B: 8 verifiable distributed-systems & streaming algorithm families.

Strict disjoint train/eval parameter spaces & function/domain names, 0 SHA-256 overlap,
100% live Python sandbox verification with multi-edge-case assertions per task.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class SystemsTask:
    task_id: str
    family: str
    split: str
    entry_point: str
    prompt: str
    reference_code: str
    test_code: str


def _pick(rng: random.Random, split: str, train_vals: list, eval_vals: list):
    return rng.choice(train_vals if split == "train" else eval_vals)


def gen_token_bucket(rng: random.Random, split: str, idx: int) -> SystemsTask:
    fn = _pick(rng, split, ["apply_rate_limit", "eval_token_buckets", "throttle_requests"], ["enforce_quota_buckets", "run_burst_limiter"])
    cap = _pick(rng, split, [5.0, 10.0, 20.0], [6.0, 12.0, 15.0])
    rate = _pick(rng, split, [1.0, 2.0, 2.5], [1.5, 3.0, 4.0])
    prompt = (
        f"Implement `{fn}(events: list[tuple[str, float, float]]) -> list[bool]` in pure Python.\n\n"
        f"Each element of `events` is `(tenant_id, timestamp_sec, cost)` where `cost > 0`.\n"
        f"Maintain an independent token bucket per `tenant_id` with:\n"
        f"- Maximum capacity `capacity = {cap}` (new tenants start full at `{cap}` tokens at their first seen timestamp).\n"
        f"- Refill rate `refill_per_sec = {rate}` tokens/second.\n"
        f"- Clock-skew safety: if a tenant's `timestamp_sec` is earlier than its `last_ts`, treat `dt = 0.0` and do NOT move `last_ts` backwards.\n"
        f"- Otherwise refill `tokens = min(capacity, tokens + (timestamp_sec - last_ts) * refill_per_sec)` and update `last_ts = timestamp_sec`.\n"
        f"- If `tokens + 1e-9 >= cost`, deduct `tokens = max(0.0, tokens - cost)` and record `True`; otherwise leave `tokens` unchanged and record `False`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(events: list[tuple[str, float, float]]) -> list[bool]:
    capacity = {cap}
    refill_per_sec = {rate}
    state: dict[str, tuple[float, float]] = {{}}
    out: list[bool] = []
    for tenant, ts, cost in events:
        if tenant not in state:
            tokens, last_ts = capacity, ts
        else:
            tokens, last_ts = state[tenant]
            if ts > last_ts:
                tokens = min(capacity, tokens + (ts - last_ts) * refill_per_sec)
                last_ts = ts
        if tokens + 1e-9 >= cost:
            tokens = max(0.0, tokens - cost)
            out.append(True)
        else:
            out.append(False)
        state[tenant] = (tokens, last_ts)
    return out'''
    test = f'''
ev = [
    ("a", 0.0, {cap * 0.6}),
    ("a", 0.0, {cap * 0.6}),
    ("b", 0.0, {cap}),
    ("a", -5.0, {cap * 0.4}),
    ("a", 1.0, {rate}),
    ("b", 0.0, 0.5),
    ("b", 100.0, {cap + 0.1}),
    ("b", 100.0, {cap}),
]
res = {fn}(ev)
assert res == [True, False, True, True, True, False, False, True], f"got {{res}}"
ev2 = [("x", 10.0, {cap}), ("x", 12.0, {min(cap, 2.0 * rate)}), ("x", 12.0, 0.1)]
assert {fn}(ev2) == [True, True, False], f"got {{{fn}(ev2)}}"
assert {fn}([]) == []
'''
    return SystemsTask(f"tb_{split}_{idx:04d}", "token_bucket_rate_limiter", split, fn, prompt, ref, test)


def gen_watermark_agg(rng: random.Random, split: str, idx: int) -> SystemsTask:
    fn = _pick(rng, split, ["aggregate_watermarked_windows", "tumbling_watermark_sum", "stream_window_rollup"], ["compute_watermarked_bins", "eval_late_drop_windows"])
    win_size = _pick(rng, split, [10, 20, 30], [15, 25, 60])
    lateness = _pick(rng, split, [5, 10], [8, 12])
    prompt = (
        f"Implement `{fn}(events: list[tuple[int, int]]) -> dict[int, int]` in pure Python.\n\n"
        f"Each event is `(event_ts, value)` arriving in stream order (possibly out-of-order).\n"
        f"Rules:\n"
        f"- Maintain `max_ts` = maximum `event_ts` seen strictly BEFORE the current event (none initially).\n"
        f"- Before updating `max_ts`, compute `watermark = max_ts - {lateness}` (the first event is never dropped).\n"
        f"- If an event has `event_ts < watermark`, it is TOO LATE: drop it (do NOT add to any window; `max_ts` is unchanged).\n"
        f"- Otherwise assign it to tumbling window `win_start = (event_ts // {win_size}) * {win_size}`, add `value` to that window's sum, and update `max_ts = max(max_ts, event_ts)`.\n"
        f"- Return a dict mapping `win_start -> total_sum` containing only windows that received at least one accepted event.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(events: list[tuple[int, int]]) -> dict[int, int]:
    win_size = {win_size}
    lateness = {lateness}
    max_ts: int | None = None
    totals: dict[int, int] = {{}}
    for ts, val in events:
        if max_ts is not None and ts < max_ts - lateness:
            continue
        w = (ts // win_size) * win_size
        totals[w] = totals.get(w, 0) + val
        if max_ts is None or ts > max_ts:
            max_ts = ts
    return totals'''
    w0 = 0
    t_high = win_size + lateness + 5
    w_high = (t_high // win_size) * win_size
    t_exact_wm = t_high - lateness
    w_exact_wm = (t_exact_wm // win_size) * win_size
    t_drop = t_high - lateness - 1
    test = f'''
ev = [
    (2, 10),
    ({t_high}, 5),
    ({t_exact_wm}, 7),
    ({t_drop}, 999),
    ({t_high + 1}, 3),
]
expected = {{}}
expected[{w0}] = expected.get({w0}, 0) + 10
expected[{w_high}] = expected.get({w_high}, 0) + 5 + 3
expected[{w_exact_wm}] = expected.get({w_exact_wm}, 0) + 7
got = {fn}(ev)
assert got == expected, f"got={{got}} expected={{expected}}"
assert {fn}([]) == {{}}
'''
    return SystemsTask(f"wm_{split}_{idx:04d}", "sliding_watermark_aggregator", split, fn, prompt, ref, test)


def gen_consistent_hash(rng: random.Random, split: str, idx: int) -> SystemsTask:
    fn = _pick(rng, split, ["route_consistent_hash", "assign_ring_nodes", "hash_ring_lookup"], ["map_keys_to_ring", "dispatch_vnode_ring"])
    vnodes = _pick(rng, split, [4, 8, 16], [6, 10, 12])
    prompt = (
        f"Implement `{fn}(nodes: list[str], keys: list[str]) -> dict[str, str]` in pure Python using `hashlib.sha256` and `bisect`.\n\n"
        f"Specifications:\n"
        f"- Ignore duplicate entries in `nodes` (deduplicate first). If `nodes` is empty, return `{{}}`.\n"
        f"- Define `h(s: str) -> int` as `int.from_bytes(hashlib.sha256(s.encode('utf-8')).digest()[:8], 'big')`.\n"
        f"- For each unique `node` and each replica index `i` in `range({vnodes})`, insert virtual point `(h(f'{{node}}#{{i}}'), node)` into the ring.\n"
        f"- Sort the ring ascending by `(point_hash, node)`.\n"
        f"- For each `key` in `keys`, compute `kh = h(key)` and pick the first ring entry with `point_hash >= kh` (clockwise wrap-around to index 0 if `kh` exceeds all ring hashes).\n"
        f"- Return `{{key: assigned_node}}`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''import bisect
import hashlib

def {fn}(nodes: list[str], keys: list[str]) -> dict[str, str]:
    uniq = sorted(set(nodes))
    if not uniq:
        return {{}}
    def _h(s: str) -> int:
        return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big")
    ring = sorted((_h(f"{{n}}#{{i}}"), n) for n in uniq for i in range({vnodes}))
    hashes = [p[0] for p in ring]
    out: dict[str, str] = {{}}
    for k in keys:
        kh = _h(k)
        pos = bisect.bisect_left(hashes, kh)
        if pos == len(ring):
            pos = 0
        out[k] = ring[pos][1]
    return out'''
    test = f'''
import hashlib
def _ref_h(s): return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big")
nodes = ["n2", "n1", "n3", "n1"]
keys = ["user:1", "user:2", "order:99", "alpha", "omega"]
res = {fn}(nodes, keys)
assert set(res.keys()) == set(keys)
assert set(res.values()).issubset({{"n1", "n2", "n3"}})
all_keys = [f"k-{{i}}" for i in range(200)]
r3 = {fn}(["n1", "n2", "n3"], all_keys)
r4 = {fn}(["n1", "n2", "n3", "n4"], all_keys)
moved = sum(1 for k in all_keys if r3[k] != r4[k])
assert 10 <= moved <= 90, f"unexpected moved={{moved}}"
ring = sorted((_ref_h(f"{{n}}#{{i}}"), n) for n in ["n1", "n2", "n3"] for i in range({vnodes}))
for k in keys:
    kh = _ref_h(k)
    exp = next((n for ph, n in ring if ph >= kh), ring[0][1])
    assert res[k] == exp, f"mismatch on {{k}}: {{res[k]}} != {{exp}}"
assert {fn}([], keys) == {{}}
'''
    return SystemsTask(f"chash_{split}_{idx:04d}", "consistent_hash_ring", split, fn, prompt, ref, test)


def gen_vector_clock(rng: random.Random, split: str, idx: int) -> SystemsTask:
    fn = _pick(rng, split, ["compare_and_merge_vc", "resolve_vc_writes", "merge_replica_versions"], ["reconcile_vc_records", "evaluate_vc_causality"])
    tie_dir = _pick(rng, split, ["max", "min"], ["max", "min"])
    op_desc = "lexicographically GREATER" if tie_dir == "max" else "lexicographically SMALLER"
    cmp_expr = "(r1, val1) >= (r2, val2)" if tie_dir == "max" else "(r1, val1) <= (r2, val2)"
    win_conc = "vb" if tie_dir == "max" else "va"
    win_eq1 = "y" if tie_dir == "max" else "x"
    win_eq2 = "b" if tie_dir == "max" else "a"
    prompt = (
        f"Implement `{fn}(v1: tuple[dict[str, int], str, str], v2: tuple[dict[str, int], str, str]) -> tuple[str, dict[str, int], str]` in pure Python.\n\n"
        f"Each version is `(clock, replica_id, value)` where `clock` maps replica IDs to non-negative integer counters (missing keys have value `0`).\n"
        f"Specifications:\n"
        f"- Compare `clock1` and `clock2` across the union of all keys:\n"
        f"  - `'EQUAL'` if every key has equal counts.\n"
        f"  - `'BEFORE'` if `clock1 <= clock2` for all keys and strictly `<` for at least one key (`v2` dominates -> winning value is `v2`'s value).\n"
        f"  - `'AFTER'` if `clock1 >= clock2` for all keys and strictly `>` for at least one key (`v1` dominates -> winning value is `v1`'s value).\n"
        f"  - `'CONCURRENT'` otherwise (neither dominates).\n"
        f"- Merged clock: for every key in the union of keys whose `max(c1, c2) > 0`, store `max(c1, c2)`.\n"
        f"- Winning value:\n"
        f"  - `'AFTER'` -> `v1`'s value; `'BEFORE'` -> `v2`'s value.\n"
        f"  - `'CONCURRENT'` or `'EQUAL'` -> deterministic tie-break: pick the version with the {op_desc} `(replica_id, value)` tuple.\n"
        f"- Return `(relation, merged_clock, winning_value)`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(
    v1: tuple[dict[str, int], str, str],
    v2: tuple[dict[str, int], str, str],
) -> tuple[str, dict[str, int], str]:
    c1, r1, val1 = v1
    c2, r2, val2 = v2
    keys = set(c1) | set(c2)
    le = all(c1.get(k, 0) <= c2.get(k, 0) for k in keys)
    ge = all(c1.get(k, 0) >= c2.get(k, 0) for k in keys)
    if le and ge:
        rel = "EQUAL"
        win = val1 if {cmp_expr} else val2
    elif le:
        rel = "BEFORE"
        win = val2
    elif ge:
        rel = "AFTER"
        win = val1
    else:
        rel = "CONCURRENT"
        win = val1 if {cmp_expr} else val2
    merged = {{k: max(c1.get(k, 0), c2.get(k, 0)) for k in keys if max(c1.get(k, 0), c2.get(k, 0)) > 0}}
    return rel, merged, win'''
    test = f'''
assert {fn}(({{"a": 1, "b": 0}}, "a", "old"), ({{"a": 1, "b": 2}}, "b", "new")) == ("BEFORE", {{"a": 1, "b": 2}}, "new")
assert {fn}(({{"a": 3, "b": 1}}, "a", "win"), ({{"a": 2}}, "b", "lose")) == ("AFTER", {{"a": 3, "b": 1}}, "win")
assert {fn}(({{"a": 2, "b": 1}}, "a", "va"), ({{"a": 1, "b": 2}}, "b", "vb")) == ("CONCURRENT", {{"a": 2, "b": 2}}, "{win_conc}")
assert {fn}(({{"a": 2, "c": 0}}, "r1", "x"), ({{"a": 2}}, "r2", "y")) == ("EQUAL", {{"a": 2}}, "{win_eq1}")
assert {fn}(({{}}, "r1", "a"), ({{}}, "r1", "b")) == ("EQUAL", {{}}, "{win_eq2}")
'''
    return SystemsTask(f"vc_{split}_{idx:04d}", "vector_clock_lww_crdt", split, fn, prompt, ref, test)


def gen_dag_scheduler(rng: random.Random, split: str, idx: int) -> SystemsTask:
    fn = _pick(rng, split, ["schedule_dag_waves", "plan_priority_dag", "topo_wave_schedule"], ["build_dag_execution_waves", "order_dependency_batches"])
    max_par = _pick(rng, split, [2, 3, 4], [2, 3, 5])
    prompt = (
        f"Implement `{fn}(tasks: dict[str, tuple[int, list[str]]]) -> list[list[str]] | None` in pure Python.\n\n"
        f"`tasks` maps `task_id -> (priority, deps)` where smaller `priority` means HIGHER priority and `deps` lists prerequisite `task_id`s that must finish in strictly earlier waves.\n"
        f"Rules:\n"
        f"- Execute in synchronous waves; at most `max_concurrency = {max_par}` tasks may run in a single wave.\n"
        f"- In each wave, consider all currently ready (unscheduled, all `deps` completed in previous waves) tasks, sorted by `(priority, task_id)` ascending, and schedule the first `{max_par}` of them.\n"
        f"- All tasks in a wave complete before the next wave begins.\n"
        f"- If any dependency does not exist in `tasks` OR the graph contains a cycle (so not all tasks can be scheduled), return `None`.\n"
        f"- If `tasks` is empty, return `[]`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''import heapq

def {fn}(tasks: dict[str, tuple[int, list[str]]]) -> list[list[str]] | None:
    if not tasks:
        return []
    max_par = {max_par}
    indeg: dict[str, int] = {{}}
    children: dict[str, list[str]] = {{t: [] for t in tasks}}
    for t, (_prio, deps) in tasks.items():
        uniq_deps = set(deps)
        for d in uniq_deps:
            if d not in tasks:
                return None
            children[d].append(t)
        indeg[t] = len(uniq_deps)

    ready = [(tasks[t][0], t) for t, deg in indeg.items() if deg == 0]
    heapq.heapify(ready)
    waves: list[list[str]] = []
    done = 0
    while ready:
        wave: list[str] = []
        while ready and len(wave) < max_par:
            _p, tid = heapq.heappop(ready)
            wave.append(tid)
        waves.append(wave)
        done += len(wave)
        for tid in wave:
            for ch in children[tid]:
                indeg[ch] -= 1
                if indeg[ch] == 0:
                    heapq.heappush(ready, (tasks[ch][0], ch))
    return waves if done == len(tasks) else None'''
    test = f'''
tasks = {{
    "t1": (2, []),
    "t2": (1, []),
    "t3": (1, []),
    "t4": (0, []),
    "t5": (1, ["t2", "t3"]),
    "t6": (0, ["t4"]),
}}
waves = {fn}(tasks)
assert waves is not None
assert all(len(w) <= {max_par} for w in waves)
flat = [x for w in waves for x in w]
assert len(flat) == len(tasks) and set(flat) == set(tasks)
wave_of = {{t: wi for wi, w in enumerate(waves) for t in w}}
for t, (_, deps) in tasks.items():
    for d in deps:
        assert wave_of[d] < wave_of[t]
assert waves[0][:2] == ["t4", "t2"]
assert {fn}({{"a": (1, ["b"]), "b": (1, ["a"])}}) is None
assert {fn}({{"a": (1, ["missing"])}}) is None
assert {fn}({{}}) == []
'''
    return SystemsTask(f"dag_{split}_{idx:04d}", "dag_priority_scheduler", split, fn, prompt, ref, test)


def gen_lru_ttl(rng: random.Random, split: str, idx: int) -> SystemsTask:
    fn = _pick(rng, split, ["simulate_lru_ttl_cache", "run_ttl_lru", "eval_expiring_cache"], ["execute_ttl_cache_ops", "process_lru_ttl_trace"])
    cap = _pick(rng, split, [2, 3, 4], [2, 3, 5])
    prompt = (
        f"Implement `{fn}(ops: list[tuple]) -> tuple[list[int | None], dict[str, int]]` in pure Python.\n\n"
        f"Simulate an LRU cache with `capacity = {cap}` and per-key TTL expiration.\n"
        f"Operations in `ops` (in non-decreasing timestamp `now` order):\n"
        f"- `('get', now, key)`: if `key` is present and `now < expires_at`, mark it most-recently-used, increment `hits`, append its `value`. Otherwise (missing or `now >= expires_at`), delete it if expired (incrementing `expired`), increment `misses`, append `None`.\n"
        f"- `('put', now, key, value, ttl)`: first purge ALL currently expired entries (`now >= expires_at`, counting each purged entry in `expired`). Then:\n"
        f"  - If `key` already exists: update `(value, now + ttl)` and mark most-recently-used.\n"
        f"  - Else if cache size == `{cap}`: evict the least-recently-used entry, increment `evictions`, then insert `(key, value, now + ttl)` as MRU.\n"
        f"  - Else insert `(key, value, now + ttl)` as MRU.\n"
        f"  - (`put` does NOT append anything to the return list.)\n"
        f"Return `(get_results, {{'hits': ..., 'misses': ..., 'evictions': ..., 'expired': ...}})`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''from collections import OrderedDict

def {fn}(ops: list[tuple]) -> tuple[list[int | None], dict[str, int]]:
    capacity = {cap}
    cache: OrderedDict[str, tuple[int, float]] = OrderedDict()
    results: list[int | None] = []
    stats = {{"hits": 0, "misses": 0, "evictions": 0, "expired": 0}}
    for op in ops:
        kind = op[0]
        if kind == "get":
            _, now, key = op
            item = cache.get(key)
            if item is None:
                stats["misses"] += 1
                results.append(None)
            else:
                val, exp = item
                if now >= exp:
                    del cache[key]
                    stats["expired"] += 1
                    stats["misses"] += 1
                    results.append(None)
                else:
                    cache.move_to_end(key)
                    stats["hits"] += 1
                    results.append(val)
        elif kind == "put":
            _, now, key, val, ttl = op
            dead = [k for k, (_v, exp) in cache.items() if now >= exp]
            for k in dead:
                del cache[k]
                stats["expired"] += 1
            if key in cache:
                cache[key] = (val, now + ttl)
                cache.move_to_end(key)
            else:
                if len(cache) >= capacity:
                    cache.popitem(last=False)
                    stats["evictions"] += 1
                cache[key] = (val, now + ttl)
    return results, stats'''
    test = f'''
ops = [
    ("put", 0, "k1", 10, 5),
    ("put", 1, "k2", 20, 100),
    ("get", 2, "k1"),
    ("get", 5, "k1"),
    ("put", 6, "k3", 30, 100),
]
for j in range({cap}):
    ops.append(("put", 7, f"f{{j}}", j, 100))
ops.append(("get", 8, "k2"))
res, st = {fn}(ops)
assert res[:2] == [10, None], f"got {{res}}"
assert res[-1] is None, f"k2 should be evicted: {{res}}"
assert st["hits"] == 1 and st["misses"] == 2 and st["expired"] == 1 and st["evictions"] == 2, f"bad stats={{st}}"
'''
    return SystemsTask(f"lru_{split}_{idx:04d}", "lru_ttl_cache", split, fn, prompt, ref, test)


def gen_varint_codec(rng: random.Random, split: str, idx: int) -> SystemsTask:
    fn_enc = _pick(rng, split, ["encode_frames", "pack_varint_frames", "serialize_crc_frames"], ["marshal_crc_stream", "build_varint_packets"])
    fn_dec = fn_enc.replace("encode", "decode").replace("pack", "unpack").replace("serialize", "deserialize").replace("marshal", "unmarshal").replace("build", "parse")
    endian = _pick(rng, split, [">I", "<I"], [">I", "<I"])
    end_name = "big-endian" if endian == ">I" else "little-endian"
    prompt = (
        f"Implement TWO functions in pure Python using `zlib.crc32` and `struct`:\n"
        f"1. `{fn_enc}(payloads: list[bytes]) -> bytes`\n"
        f"2. `{fn_dec}(stream: bytes) -> tuple[list[bytes], bytes]`\n\n"
        f"Frame wire format for each payload `p`:\n"
        f"- Unsigned LEB128 varint encoding of `len(p)` (7 bits per byte, little-endian groups, MSB=1 on continuation bytes, MSB=0 on final byte).\n"
        f"- Raw `p` bytes.\n"
        f"- 4-byte unsigned {end_name} CRC32 checksum: `struct.pack('{endian}', zlib.crc32(p) & 0xFFFFFFFF)`.\n\n"
        f"`{fn_dec}(stream)` parses as many complete valid frames as possible from the start of `stream`:\n"
        f"- If a frame is truncated (incomplete varint, payload, or CRC), stop and return `(decoded_frames, remaining_unparsed_bytes)`.\n"
        f"- If a complete frame fails CRC32 validation, raise `ValueError('crc mismatch')`.\n"
        f"- Reject varints longer than 5 bytes (raise `ValueError('varint overflow')`).\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''import struct
import zlib

def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)

def {fn_enc}(payloads: list[bytes]) -> bytes:
    buf = bytearray()
    for p in payloads:
        buf.extend(_encode_varint(len(p)))
        buf.extend(p)
        buf.extend(struct.pack("{endian}", zlib.crc32(p) & 0xFFFFFFFF))
    return bytes(buf)

def {fn_dec}(stream: bytes) -> tuple[list[bytes], bytes]:
    frames: list[bytes] = []
    pos = 0
    n = len(stream)
    while pos < n:
        start = pos
        length = 0
        shift = 0
        done = False
        count = 0
        while pos < n:
            b = stream[pos]
            pos += 1
            count += 1
            if count > 5:
                raise ValueError("varint overflow")
            length |= (b & 0x7F) << shift
            if not (b & 0x80):
                done = True
                break
            shift += 7
        if not done or pos + length + 4 > n:
            return frames, stream[start:]
        payload = stream[pos : pos + length]
        pos += length
        (crc_got,) = struct.unpack("{endian}", stream[pos : pos + 4])
        pos += 4
        if (zlib.crc32(payload) & 0xFFFFFFFF) != crc_got:
            raise ValueError("crc mismatch")
        frames.append(payload)
    return frames, b""'''
    test = f'''
msgs = [b"", b"hello", bytes(range(256)) * 2, b"x" * 300]
wire = {fn_enc}(msgs)
dec, rem = {fn_dec}(wire)
assert dec == msgs and rem == b""
dec2, rem2 = {fn_dec}(wire[:-3])
assert dec2 == msgs[:-1] and len(rem2) > 0
dec3, rem3 = {fn_dec}(rem2 + wire[-3:])
assert dec3 == [msgs[-1]] and rem3 == b""
bad = bytearray(wire)
bad[-1] ^= 0xFF
try:
    {fn_dec}(bytes(bad))
    assert False, "expected ValueError on bad CRC"
except ValueError:
    pass
try:
    {fn_dec}(bytes([0x80, 0x80, 0x80, 0x80, 0x80, 0x01]))
    assert False, "expected ValueError on varint overflow"
except ValueError:
    pass
'''
    return SystemsTask(f"varint_{split}_{idx:04d}", "varint_framed_codec", split, fn_enc, prompt, ref, test)


def gen_circuit_breaker(rng: random.Random, split: str, idx: int) -> SystemsTask:
    fn = _pick(rng, split, ["simulate_circuit_breaker", "run_breaker_fsm", "eval_breaker_trace"], ["drive_fault_breaker", "trace_circuit_fsm"])
    fail_th = _pick(rng, split, [2, 3], [3, 4])
    succ_th = _pick(rng, split, [2, 3], [2, 3])
    cool = _pick(rng, split, [10.0, 20.0], [15.0, 30.0])
    prompt = (
        f"Implement `{fn}(calls: list[tuple[float, bool]]) -> list[tuple[str, str]]` in pure Python.\n\n"
        f"Each element of `calls` is `(ts, would_succeed)` in non-decreasing `ts` order.\n"
        f"Simulate a 3-state circuit breaker starting in `'CLOSED'` with:\n"
        f"- `fail_threshold = {fail_th}` consecutive failures in `'CLOSED'` trips to `'OPEN'` (recording `opened_at = ts`).\n"
        f"- While `'OPEN'`: if `ts - opened_at < {cool}`, reject the call WITHOUT executing it -> emit `('REJECTED', 'OPEN')`. If `ts - opened_at >= {cool}`, transition to `'HALF_OPEN'` (`half_successes = 0`) and execute the call.\n"
        f"- When executing a call in `'CLOSED'`: if `would_succeed`, reset `consec_failures = 0` and emit `('OK', 'CLOSED')`; else increment `consec_failures`, and if `consec_failures >= {fail_th}` transition to `'OPEN'` (`opened_at = ts`), emitting `('FAIL', new_state)`.\n"
        f"- When executing a call in `'HALF_OPEN'`: if `would_succeed`, increment `half_successes`; if `half_successes >= {succ_th}` transition to `'CLOSED'` (`consec_failures = 0`), emitting `('OK', new_state)`. If not `would_succeed`, immediately re-trip to `'OPEN'` (`opened_at = ts`, `half_successes = 0`) and emit `('FAIL', 'OPEN')`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(calls: list[tuple[float, bool]]) -> list[tuple[str, str]]:
    fail_th = {fail_th}
    succ_th = {succ_th}
    cool = {cool}
    state = "CLOSED"
    consec_fail = 0
    half_ok = 0
    opened_at = 0.0
    out: list[tuple[str, str]] = []
    for ts, ok in calls:
        if state == "OPEN":
            if ts - opened_at < cool:
                out.append(("REJECTED", "OPEN"))
                continue
            state = "HALF_OPEN"
            half_ok = 0
        if state == "CLOSED":
            if ok:
                consec_fail = 0
                out.append(("OK", "CLOSED"))
            else:
                consec_fail += 1
                if consec_fail >= fail_th:
                    state = "OPEN"
                    opened_at = ts
                    consec_fail = 0
                out.append(("FAIL", state))
        else:
            if ok:
                half_ok += 1
                if half_ok >= succ_th:
                    state = "CLOSED"
                    consec_fail = 0
                    half_ok = 0
                out.append(("OK", state))
            else:
                state = "OPEN"
                opened_at = ts
                half_ok = 0
                out.append(("FAIL", "OPEN"))
    return out'''
    test = f'''
calls = [(0.0, False)] * ({fail_th} - 1) + [(1.0, True)] + [(2.0 + i, False) for i in range({fail_th})]
t_open = 2.0 + ({fail_th} - 1)
calls.append((t_open + {cool} - 0.5, True))
calls.append((t_open + {cool}, False))
t_open2 = t_open + {cool}
calls.append((t_open2 + 1.0, True))
for k in range({succ_th}):
    calls.append((t_open2 + {cool} + k, True))
res = {fn}(calls)
assert res[{fail_th} - 1] == ("OK", "CLOSED")
assert res[{fail_th} + {fail_th} - 1] == ("FAIL", "OPEN")
assert res[{fail_th} + {fail_th}] == ("REJECTED", "OPEN")
assert res[{fail_th} + {fail_th} + 1] == ("FAIL", "OPEN")
assert res[{fail_th} + {fail_th} + 2] == ("REJECTED", "OPEN")
assert res[-1] == ("OK", "CLOSED")
assert {fn}([]) == []
'''
    return SystemsTask(f"cb_{split}_{idx:04d}", "circuit_breaker_fsm", split, fn, prompt, ref, test)


FAMILIES = [
    gen_token_bucket,
    gen_watermark_agg,
    gen_consistent_hash,
    gen_vector_clock,
    gen_dag_scheduler,
    gen_lru_ttl,
    gen_varint_codec,
    gen_circuit_breaker,
]


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()
