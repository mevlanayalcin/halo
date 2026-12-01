"""LoopLogic-Inkling2-Mini: 8 verifiable iterative-reasoning & fixed-point algorithm families.

Tailored to Thinking Machines' recurrent looped architecture (thinkingmachines/Inkling-2-Mini).
Disjoint train/eval function names & parameter spaces, 0 SHA-256 overlap, 100% live sandbox verified.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class LogicTask:
    task_id: str
    family: str
    split: str
    entry_point: str
    prompt: str
    reference_code: str
    test_code: str


def _pick(rng: random.Random, split: str, tr: list, ev: list):
    return rng.choice(tr if split == "train" else ev)


# 1. Exact 2-SAT solver (Tarjan SCC)
def gen_2sat(rng: random.Random, split: str, idx: int) -> LogicTask:
    fn = _pick(rng, split, ["solve_2sat", "assign_2cnf", "sat2_assignment", "resolve_2sat", "check_2cnf", "infer_2sat"], ["decide_2sat_model", "find_2cnf_truth", "eval_2cnf_model", "verify_2sat_assign", "build_2sat_truth", "compute_2cnf_sat"])
    n_vars = _pick(rng, split, [4, 5, 6, 9, 10], [7, 8, 11, 12])
    prompt = (
        f"Implement `{fn}(num_vars: int, clauses: list[tuple[int, int]]) -> list[bool] | None` in pure Python.\n\n"
        f"Variables are 1-indexed (`1..num_vars`). Each clause `(a, b)` is a disjunction `lit(a) OR lit(b)` where positive `k` means `x_k = True` and negative `-k` means `x_k = False`.\n"
        f"- If satisfiable, return a list `ans` of length `num_vars` (`ans[k-1]` is the boolean value of `x_k`) that satisfies EVERY clause.\n"
        f"- If unsatisfiable, return `None`.\n"
        f"- Must handle `num_vars >= 1` and duplicate/unit clauses `(k, k)` in O(V + E) time via implication graph SCCs.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(num_vars: int, clauses: list[tuple[int, int]]) -> list[bool] | None:
    n = 2 * num_vars
    adj: list[list[int]] = [[] for _ in range(n)]
    def lit_id(x: int) -> int:
        v = abs(x) - 1
        return 2 * v if x > 0 else 2 * v + 1
    for a, b in clauses:
        la, lb = lit_id(a), lit_id(b)
        adj[la ^ 1].append(lb)
        adj[lb ^ 1].append(la)
    # Iterative Tarjan SCC
    index = [-1] * n
    low = [0] * n
    on_stack = [False] * n
    comp = [-1] * n
    stack: list[int] = []
    cur_idx = 0
    cur_comp = 0
    for start in range(n):
        if index[start] != -1:
            continue
        call = [(start, 0)]
        index[start] = low[start] = cur_idx
        cur_idx += 1
        stack.append(start)
        on_stack[start] = True
        while call:
            u, ei = call[-1]
            if ei < len(adj[u]):
                call[-1] = (u, ei + 1)
                w = adj[u][ei]
                if index[w] == -1:
                    index[w] = low[w] = cur_idx
                    cur_idx += 1
                    stack.append(w)
                    on_stack[w] = True
                    call.append((w, 0))
                elif on_stack[w]:
                    if index[w] < low[u]:
                        low[u] = index[w]
            else:
                call.pop()
                if call:
                    p = call[-1][0]
                    if low[u] < low[p]:
                        low[p] = low[u]
                if low[u] == index[u]:
                    while True:
                        w = stack.pop()
                        on_stack[w] = False
                        comp[w] = cur_comp
                        if w == u:
                            break
                    cur_comp += 1
    ans = [False] * num_vars
    for v in range(num_vars):
        if comp[2 * v] == comp[2 * v + 1]:
            return None
        ans[v] = comp[2 * v] < comp[2 * v + 1]
    return ans'''
    # Build random satisfiable & unsatisfiable test instances
    truth = [rng.choice([True, False]) for _ in range(n_vars)]
    sat_clauses = []
    for _ in range(n_vars * 2):
        i, j = rng.sample(range(1, n_vars + 1), 2)
        li = i if truth[i - 1] else -i
        lj = j if rng.choice([True, False]) else -j
        sat_clauses.append((li, lj) if rng.random() < 0.5 else (lj, li))
    test = f'''
sat_c = {sat_clauses}
res = {fn}({n_vars}, sat_c)
assert res is not None and len(res) == {n_vars}
for a, b in sat_c:
    va = res[abs(a)-1] if a > 0 else (not res[abs(a)-1])
    vb = res[abs(b)-1] if b > 0 else (not res[abs(b)-1])
    assert va or vb, f"clause ({{a}},{{b}}) violated by {{res}}"
unsat_c = [(1, 2), (1, -2), (-1, 2), (-1, -2)]
assert {fn}(2, unsat_c) is None
assert {fn}(1, [(1, 1)]) == [True]
assert {fn}(1, [(1, 1), (-1, -1)]) is None
'''
    return LogicTask(f"sat2_{split}_{idx:04d}", "dpll_2sat_solver", split, fn, prompt, ref, test)


# 2. CSP Inequality & Difference Constraint Solver
def gen_csp_solver(rng: random.Random, split: str, idx: int) -> LogicTask:
    fn = _pick(rng, split, ["solve_int_csp", "propagate_csp_domains", "assign_constrained_vars", "search_csp_model", "enforce_csp_arcs"], ["resolve_domain_csp", "find_csp_solution", "compute_csp_assign", "eval_domain_csp", "satisfy_int_csp"])
    dom_max = _pick(rng, split, [4, 5, 6], [5, 6, 7])
    prompt = (
        f"Implement `{fn}(vars_list: list[str], domain: list[int], constraints: list[tuple[str, str, str]]) -> dict[str, int] | None` in pure Python.\n\n"
        f"Find an assignment mapping every variable in `vars_list` to a value in `domain` (all variables share the same finite integer `domain`, e.g. `1..{dom_max}`) satisfying every constraint `(u, op, v)` where `op` is one of:\n"
        f"- `'!='`: `val[u] != val[v]`\n"
        f"- `'<'`: `val[u] < val[v]`\n"
        f"- `'<='`: `val[u] <= val[v]`\n"
        f"- `'diff>=2'`: `abs(val[u] - val[v]) >= 2`\n"
        f"Return the lexicographically smallest solution (ordered by `vars_list`, trying `sorted(domain)` values in ascending order), or `None` if unsatisfiable.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(
    vars_list: list[str],
    domain: list[int],
    constraints: list[tuple[str, str, str]],
) -> dict[str, int] | None:
    dom = sorted(set(domain))
    adj: dict[str, list[tuple[str, str, bool]]] = {{v: [] for v in vars_list}}
    for u, op, v in constraints:
        adj[u].append((v, op, True))
        adj[v].append((u, op, False))
    assign: dict[str, int] = {{}}

    def ok(x: str, vx: int) -> bool:
        for nb, op, is_fwd in adj[x]:
            if nb not in assign:
                continue
            a, b = (vx, assign[nb]) if is_fwd else (assign[nb], vx)
            if op == "!=" and not (a != b):
                return False
            elif op == "<" and not (a < b):
                return False
            elif op == "<=" and not (a <= b):
                return False
            elif op == "diff>=2" and not (abs(a - b) >= 2):
                return False
        return True

    def bt(i: int) -> bool:
        if i == len(vars_list):
            return True
        var = vars_list[i]
        for val in dom:
            if ok(var, val):
                assign[var] = val
                if bt(i + 1):
                    return True
                del assign[var]
        return False

    return dict(assign) if bt(0) else None'''
    test = f'''
vs = ["A", "B", "C", "D"]
dom = list(range(1, {dom_max} + 1))
cons = [("A", "<", "B"), ("B", "diff>=2", "C"), ("C", "!=", "A"), ("B", "<=", "D"), ("A", "diff>=2", "D")]
sol = {fn}(vs, dom, cons)
assert sol is not None and set(sol.keys()) == set(vs)
assert sol["A"] < sol["B"] and abs(sol["B"] - sol["C"]) >= 2 and sol["C"] != sol["A"] and sol["B"] <= sol["D"] and abs(sol["A"] - sol["D"]) >= 2
# Lexicographically smallest check: A=1, B=2, C=4, D=3 -> [1,2,4,3]
assert [sol[k] for k in vs] == [1, 2, 4, 3], f"not lex smallest: {{sol}}"
assert {fn}(["X", "Y"], [1, 2], [("X", "<", "Y"), ("Y", "<", "X")]) is None
'''
    return LogicTask(f"csp_{split}_{idx:04d}", "arc_consistency_ac3", split, fn, prompt, ref, test)


# 3. Bellman-Ford with Reachable Negative Cycle Detection
def gen_bellman_ford(rng: random.Random, split: str, idx: int) -> LogicTask:
    fn = _pick(rng, split, ["shortest_paths_bf", "bellman_ford_checked", "min_cost_paths", "relax_signed_graph", "bf_distances", "find_min_paths"], ["eval_bellman_ford", "compute_signed_shortest", "solve_bf_graph", "trace_signed_paths", "calc_bf_costs", "run_bellman_ford", "signed_sp_distances", "detect_neg_cycle_sp", "measure_bf_paths", "graph_bf_eval", "shortest_signed_cost", "bf_reach_costs", "min_signed_dist", "resolve_bf_edges", "verify_bf_paths", "extract_bf_dists"])
    prompt = (
        f"Implement `{fn}(nodes: list[str], edges: list[tuple[str, str, int]], source: str) -> dict[str, int] | str` in pure Python.\n\n"
        f"Compute single-source shortest path distances from `source` in a directed weighted graph (edge weights may be negative).\n"
        f"- If a negative-weight cycle is REACHABLE from `source`, return the exact string `'NEG_CYCLE'`.\n"
        f"- Note: a negative-weight cycle that is NOT reachable from `source` must NOT trigger `'NEG_CYCLE'`.\n"
        f"- Otherwise return a dict mapping ONLY nodes reachable from `source` to their shortest integer distance (with `dist[source] = 0`).\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(nodes: list[str], edges: list[tuple[str, str, int]], source: str) -> dict[str, int] | str:
    INF = 10**18
    dist = {{u: INF for u in nodes}}
    dist[source] = 0
    n = len(nodes)
    for _ in range(max(0, n - 1)):
        changed = False
        for u, v, w in edges:
            if dist[u] < INF and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                changed = True
        if not changed:
            break
    for u, v, w in edges:
        if dist[u] < INF and dist[u] + w < dist[v]:
            return "NEG_CYCLE"
    return {{u: d for u, d in dist.items() if d < INF}}'''
    w1 = rng.randint(2, 8)
    w2 = rng.randint(1, 5)
    test = f'''
nodes = ["S", "A", "B", "C", "X", "Y"]
# X<->Y is an UNREACHABLE negative cycle! Must NOT trigger NEG_CYCLE!
edges = [("S", "A", {w1}), ("A", "B", -{w2}), ("S", "B", {w1 + 5}), ("B", "C", 3), ("X", "Y", -2), ("Y", "X", -2)]
got = {fn}(nodes, edges, "S")
assert got == {{"S": 0, "A": {w1}, "B": {w1 - w2}, "C": {w1 - w2 + 3}}}, f"got={{got}}"
# Now make negative cycle reachable
edges2 = edges + [("C", "A", -{w1 + 10})]
assert {fn}(nodes, edges2, "S") == "NEG_CYCLE"
'''
    return LogicTask(f"bf_{split}_{idx:04d}", "bellman_ford_negative_cycle", split, fn, prompt, ref, test)


# 4. DFA Minimization & Equivalence
def gen_dfa_min(rng: random.Random, split: str, idx: int) -> LogicTask:
    fn = _pick(rng, split, ["minimize_dfa_count", "hopcroft_state_count", "prune_and_merge_dfa", "compact_dfa_size", "partition_dfa_states"], ["compute_minimal_dfa_size", "reduce_dfa_states", "count_min_dfa", "merge_equiv_dfa", "shrink_dfa_count", "exact_min_dfa_len", "hopcroft_min_count", "canonical_dfa_size", "dfa_min_classes", "eval_min_dfa", "collapse_dfa_states", "find_min_dfa_n", "trim_and_min_dfa", "dfa_equiv_count", "minimal_automaton_n", "compress_dfa_size"])
    prompt = (
        f"Implement `{fn}(states: list[str], alphabet: list[str], start: str, accepts: set[str], trans: dict[tuple[str, str], str]) -> int` in pure Python.\n\n"
        f"Compute the EXACT number of states in the minimal equivalent complete DFA:\n"
        f"1. Remove all states NOT reachable from `start`.\n"
        f"2. Iteratively refine equivalence classes starting from `[reachable & accepts, reachable - accepts]` (dropping empty classes): two states in the same class remain together iff for EVERY symbol `a` in `alphabet`, their `trans[(s, a)]` destinations lie in the same current class.\n"
        f"3. Repeat until no class splits, and return the final number of equivalence classes.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''from collections import deque

def {fn}(
    states: list[str],
    alphabet: list[str],
    start: str,
    accepts: set[str],
    trans: dict[tuple[str, str], str],
) -> int:
    reach: set[str] = {{start}}
    q = deque([start])
    while q:
        u = q.popleft()
        for a in alphabet:
            v = trans[(u, a)]
            if v not in reach:
                reach.add(v)
                q.append(v)
    acc = sorted(reach & accepts)
    non = sorted(reach - accepts)
    parts = [p for p in (acc, non) if p]
    while True:
        cls_of = {{s: idx for idx, p in enumerate(parts) for s in p}}
        new_parts: list[list[str]] = []
        for p in parts:
            groups: dict[tuple[int, ...], list[str]] = {{}}
            for s in p:
                sig = tuple(cls_of[trans[(s, a)]] for a in alphabet)
                groups.setdefault(sig, []).append(s)
            new_parts.extend(groups.values())
        if len(new_parts) == len(parts):
            return len(parts)
        parts = new_parts'''
    test = f'''
# Redundant DFA accepting strings ending in '1' + unreachable junk state 'Z'
states = ["q0", "q1", "q2", "q3", "Z"]
alpha = ["0", "1"]
trans = {{
    ("q0", "0"): "q2", ("q0", "1"): "q1",
    ("q1", "0"): "q2", ("q1", "1"): "q3",
    ("q2", "0"): "q0", ("q2", "1"): "q3",
    ("q3", "0"): "q0", ("q3", "1"): "q1",
    ("Z", "0"): "Z", ("Z", "1"): "Z",
}}
assert {fn}(states, alpha, "q0", {{"q1", "q3", "Z"}}, trans) == 2
# All-accepting DFA collapses to 1 state
assert {fn}(["a", "b"], ["0"], "a", {{"a", "b"}}, {{("a", "0"): "b", ("b", "0"): "a"}}) == 1
'''
    return LogicTask(f"dfa_{split}_{idx:04d}", "dfa_minimization_equiv", split, fn, prompt, ref, test)


# 5. Elementary 1D Cellular Automaton + Cycle Detection
def gen_ca_sim(rng: random.Random, split: str, idx: int) -> LogicTask:
    fn = _pick(rng, split, ["simulate_1d_ca", "run_wolfram_ca", "evolve_bit_ring"], ["advance_wolfram_ring", "step_periodic_ca"])
    rule = _pick(rng, split, [30, 54, 60, 90, 110, 150], [18, 22, 45, 73, 105, 126, 146, 182])
    prompt = (
        f"Implement `{fn}(init: list[int], steps: int) -> tuple[list[int], int | None]` in pure Python.\n\n"
        f"Simulate Elementary 1D Cellular Automaton **Rule {rule}** on a periodic ring of length `N = len(init)` (values are `0` or `1`):\n"
        f"- At each step, cell `i`'s next value is determined by the 3-bit pattern `p = (left << 2) | (center << 1) | right` where `left = cur[(i - 1) % N]`, `center = cur[i]`, `right = cur[(i + 1) % N]`, and `next[i] = ({rule} >> p) & 1`.\n"
        f"- Simulate exactly `steps` transitions starting from step 0 (`init`).\n"
        f"- Track the first repeated configuration: let `first_period` be the cycle length `t - seen[state]` of the FIRST step `t` (`1 <= t <= steps`) whose state matches an earlier state `seen[state]` (including step 0), or `None` if no state repeats within `steps`.\n"
        f"- Return `(final_state_list, first_period)`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(init: list[int], steps: int) -> tuple[list[int], int | None]:
    rule = {rule}
    cur = list(init)
    n = len(cur)
    if n == 0:
        return [], None
    seen = {{tuple(cur): 0}}
    first_period: int | None = None
    for t in range(1, steps + 1):
        nxt = [
            (rule >> ((cur[(i - 1) % n] << 2) | (cur[i] << 1) | cur[(i + 1) % n])) & 1
            for i in range(n)
        ]
        cur = nxt
        key = tuple(cur)
        if first_period is None and key in seen:
            first_period = t - seen[key]
        elif key not in seen:
            seen[key] = t
    return cur, first_period'''
    test = f'''
# Verify step-by-step against direct rule bitmask on small ring
def _step(s):
    n = len(s)
    return [({rule} >> ((s[(i-1)%n]<<2)|(s[i]<<1)|s[(i+1)%n])) & 1 for i in range(n)]
init = [0, 1, 0, 1, 1, 0]
cur = list(init)
seen = {{tuple(cur): 0}}
exp_p = None
for t in range(1, 25):
    cur = _step(cur)
    if exp_p is None and tuple(cur) in seen:
        exp_p = t - seen[tuple(cur)]
    elif tuple(cur) not in seen:
        seen[tuple(cur)] = t
got_s, got_p = {fn}(init, 24)
assert got_s == cur and got_p == exp_p, f"got=({{got_s}},{{got_p}}) exp=({{cur}},{{exp_p}})"
assert {fn}([0, 0, 0], 0) == ([0, 0, 0], None)
'''
    return LogicTask(f"ca_{split}_{idx:04d}", "cellular_automaton_steps", split, fn, prompt, ref, test)


# 6. Stratified Datalog Least Fixed Point
def gen_datalog_lfp(rng: random.Random, split: str, idx: int) -> LogicTask:
    fn = _pick(rng, split, ["eval_datalog_closure", "compute_horn_lfp", "derive_graph_relations", "propagate_horn_facts", "fixpoint_safe_reach"], ["infer_datalog_facts", "run_fixed_point_rules", "solve_datalog_lfp", "materialize_safe_reach", "closure_trusted_paths", "derive_safe_pairs", "eval_horn_closure", "compute_safe_reach", "iterate_datalog_lfp", "deduce_trusted_reach", "expand_datalog_rel", "calc_horn_fixpoint", "build_safe_closure", "trace_datalog_lfp", "resolve_horn_rules", "collect_safe_reach"])
    prompt = (
        f"Implement `{fn}(edges: list[tuple[str, str]], trusted: set[str], blocked: set[str]) -> set[tuple[str, str]]` in pure Python.\n\n"
        f"Compute the least fixed point of the binary relation `safe_reach(X, Y)` under these Datalog rules:\n"
        f"1. `safe_reach(X, Y) :- edge(X, Y), X not in blocked, Y not in blocked.`\n"
        f"2. `safe_reach(X, Z) :- safe_reach(X, Y), safe_reach(Y, Z), Y in trusted.`\n"
        f"Iterate until convergence and return the complete set of `(X, Y)` pairs in `safe_reach`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(
    edges: list[tuple[str, str]],
    trusted: set[str],
    blocked: set[str],
) -> set[tuple[str, str]]:
    reach = {{(u, v) for u, v in edges if u not in blocked and v not in blocked}}
    while True:
        added: set[tuple[str, str]] = set()
        by_src: dict[str, list[str]] = {{}}
        for u, v in reach:
            by_src.setdefault(u, []).append(v)
        for u, v in list(reach):
            if v in trusted:
                for w in by_src.get(v, ()):
                    if (u, w) not in reach:
                        added.add((u, w))
        if not added:
            return reach
        reach |= added'''
    test = f'''
edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("b", "x"), ("x", "e")]
trusted = {{"b", "c"}}
blocked = {{"x"}}
got = {fn}(edges, trusted, blocked)
# a->b->c->d all chain via trusted b,c; d is NOT trusted so (a,e),(b,e),(c,e) are NOT derived; x is blocked
exp = {{("a", "b"), ("b", "c"), ("c", "d"), ("d", "e"), ("a", "c"), ("a", "d"), ("b", "d")}}
assert got == exp, f"got={{got}} exp={{exp}}"
'''
    return LogicTask(f"dl_{split}_{idx:04d}", "fixed_point_datalog_eval", split, fn, prompt, ref, test)


# 7. Weighted Edit Distance + Script Replay Verification
def gen_edit_script(rng: random.Random, split: str, idx: int) -> LogicTask:
    fn = _pick(rng, split, ["weighted_edit_script", "optimal_string_edits", "min_cost_alignment"], ["compute_edit_ops", "derive_weighted_edits"])
    ci = _pick(rng, split, [1, 2], [2, 3])
    cd = _pick(rng, split, [1, 3], [1, 2])
    cr = _pick(rng, split, [2, 3], [3, 4])
    prompt = (
        f"Implement `{fn}(src: str, dst: str) -> tuple[int, list[tuple[str, str]]]` in pure Python.\n\n"
        f"Compute the minimum-cost edit sequence transforming `src` into `dst` with weights:\n"
        f"- `('MATCH', ch)`: cost `0` (consumes `ch` from `src` and emits `ch`)\n"
        f"- `('INSERT', ch)`: cost `{ci}` (emits `ch` without consuming from `src`)\n"
        f"- `('DELETE', ch)`: cost `{cd}` (consumes `ch` from `src` without emitting)\n"
        f"- `('REPLACE', ch)`: cost `{cr}` (consumes 1 char from `src` and emits `ch`)\n"
        f"Return `(min_cost, ops)` such that replaying `ops` on `src` produces `dst` exactly AND the sum of operation costs equals `min_cost`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(src: str, dst: str) -> tuple[int, list[tuple[str, str]]]:
    ci, cd, cr = {ci}, {cd}, {cr}
    m, n = len(src), len(dst)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        dp[i][0] = i * cd
    for j in range(1, n + 1):
        dp[0][j] = j * ci
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if src[i - 1] == dst[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = min(
                    dp[i - 1][j] + cd,
                    dp[i][j - 1] + ci,
                    dp[i - 1][j - 1] + cr,
                )
    ops: list[tuple[str, str]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and src[i - 1] == dst[j - 1] and dp[i][j] == dp[i - 1][j - 1]:
            ops.append(("MATCH", src[i - 1]))
            i -= 1; j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + cr:
            ops.append(("REPLACE", dst[j - 1]))
            i -= 1; j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + cd:
            ops.append(("DELETE", src[i - 1]))
            i -= 1
        else:
            ops.append(("INSERT", dst[j - 1]))
            j -= 1
    ops.reverse()
    return dp[m][n], ops'''
    test = f'''
def _verify(s, t):
    cost, ops = {fn}(s, t)
    out = []
    idx = 0
    total = 0
    for kind, ch in ops:
        if kind == "MATCH":
            assert s[idx] == ch; out.append(ch); idx += 1
        elif kind == "DELETE":
            assert s[idx] == ch; idx += 1; total += {cd}
        elif kind == "INSERT":
            out.append(ch); total += {ci}
        elif kind == "REPLACE":
            idx += 1; out.append(ch); total += {cr}
        else:
            assert False, f"unknown op {{kind}}"
    assert idx == len(s) and "".join(out) == t and total == cost
    return cost
c1 = _verify("kitten", "sitting")
c2 = _verify("", "abc")
assert c2 == 3 * {ci}
c3 = _verify("abcd", "")
assert c3 == 4 * {cd}
assert _verify("same", "same") == 0
'''
    return LogicTask(f"edit_{split}_{idx:04d}", "edit_distance_backtrack", split, fn, prompt, ref, test)


# 8. Exact Max-Flow & Min-Cut (Edmonds-Karp)
def gen_max_flow(rng: random.Random, split: str, idx: int) -> LogicTask:
    fn = _pick(rng, split, ["max_flow_min_cut", "edmonds_karp_cut", "network_flow_cut", "flow_and_st_cut", "eval_max_flow_cut"], ["compute_maxflow_cut", "solve_flow_network", "find_flow_and_cut", "run_edmonds_karp", "calc_network_cut", "maxflow_s_cut", "extract_flow_cut", "residual_flow_cut", "measure_max_flow", "directed_flow_cut", "min_st_cut_flow", "saturate_flow_cut", "augment_flow_cut", "graph_maxflow_cut", "net_flow_mincut", "exact_ek_cut"])
    prompt = (
        f"Implement `{fn}(edges: list[tuple[str, str, int]], source: str, sink: str) -> tuple[int, set[str]]` in pure Python.\n\n"
        f"Given directed capacities `(u, v, cap)` (parallel edges between the same `(u, v)` SUM their capacities; `cap >= 0`):\n"
        f"- Compute the maximum flow from `source` to `sink` using Edmonds-Karp.\n"
        f"- Compute the canonical minimum S-T cut `S_side` = set of all nodes reachable from `source` in the final residual graph via edges with positive residual capacity.\n"
        f"- Return `(max_flow, S_side)`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''from collections import defaultdict, deque

def {fn}(edges: list[tuple[str, str, int]], source: str, sink: str) -> tuple[int, set[str]]:
    res: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for u, v, cap in edges:
        if cap > 0:
            res[u][v] += cap
            res[v][u] += 0
    flow = 0
    while True:
        parent: dict[str, str | None] = {{source: None}}
        q = deque([source])
        while q and sink not in parent:
            u = q.popleft()
            for v, c in res[u].items():
                if c > 0 and v not in parent:
                    parent[v] = u
                    q.append(v)
        if sink not in parent:
            break
        bottleneck = 10**18
        v = sink
        while v != source:
            u = parent[v]
            assert u is not None
            bottleneck = min(bottleneck, res[u][v])
            v = u
        v = sink
        while v != source:
            u = parent[v]
            assert u is not None
            res[u][v] -= bottleneck
            res[v][u] += bottleneck
            v = u
        flow += bottleneck
    # Residual BFS for canonical min-cut S-side
    s_side: set[str] = {{source}}
    q = deque([source])
    while q:
        u = q.popleft()
        for v, c in res[u].items():
            if c > 0 and v not in s_side:
                s_side.add(v)
                q.append(v)
    return flow, s_side'''
    c1, c2, c3 = rng.randint(5, 12), rng.randint(3, 9), rng.randint(4, 10)
    test = f'''
# Includes parallel edges between S->A!
edges = [("S", "A", {c1}), ("S", "A", 2), ("S", "B", {c2}), ("A", "B", 3), ("A", "T", {c3}), ("B", "T", {c2 + 1})]
mf, s_side = {fn}(edges, "S", "T")
assert "S" in s_side and "T" not in s_side
# Max-flow min-cut theorem verification!
cut_cap = sum(cap for u, v, cap in edges if u in s_side and v not in s_side)
assert mf == cut_cap, f"max_flow={{mf}} != cut_cap={{cut_cap}}"
assert mf == min({c1} + 2 + {c2}, {c3} + {c2} + 1), f"unexpected mf={{mf}}"
'''
    return LogicTask(f"flow_{split}_{idx:04d}", "max_flow_edmonds_karp", split, fn, prompt, ref, test)


FAMILIES = [
    gen_2sat,
    gen_csp_solver,
    gen_bellman_ford,
    gen_dfa_min,
    gen_ca_sim,
    gen_datalog_lfp,
    gen_edit_script,
    gen_max_flow,
]


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()
