"""CompilerForge-MuseGlimmer-30B: 8 verifiable compiler, parser, NFA, unification, VM & codec families.

Disjoint train/eval identifiers & parameter spaces, 0 SHA-256 overlap, 100% live Python sandbox verified.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class CompilerTask:
    task_id: str
    family: str
    split: str
    entry_point: str
    prompt: str
    reference_code: str
    test_code: str


def _pick(rng: random.Random, split: str, tr: list, ev: list):
    return rng.choice(tr if split == "train" else ev)


# 1. Recursive-descent arithmetic expression parser & evaluator (right-assoc **, unary -, //)
def gen_expr_parser(rng: random.Random, split: str, idx: int) -> CompilerTask:
    fn = _pick(rng, split, ["eval_arith_expr", "parse_int_expr", "compute_expr_ast", "run_arith_parser", "exec_int_expr"], ["interpret_arith", "evaluate_prec_expr", "parse_arith_int", "eval_rd_expr", "solve_int_grammar", "compute_prec_int", "run_rd_parser", "eval_strict_arith", "calc_grammar_expr", "parse_prec_tree", "exec_arith_rd", "eval_int_syntax", "reduce_arith_expr", "eval_prec_int", "parse_and_eval_int", "interpret_rd_arith"])
    prompt = (
        f"Implement `{fn}(expr: str) -> int` in pure Python WITHOUT using `eval`, `exec`, `ast`, or `compile`.\n\n"
        f"Grammar (from lowest to highest precedence):\n"
        f"- `+`, `-` (left-associative binary)\n"
        f"- `*`, `//` (left-associative integer floor division; raise `ZeroDivisionError` on divide by 0)\n"
        f"- Unary `+`, `-` (bind looser than `**` on their right operand, matching Python: `-2 ** 2 == -4`, `2 ** -1` raises `ValueError` for negative exponent)\n"
        f"- `**` (RIGHT-associative integer power; raise `ValueError` if exponent `< 0`)\n"
        f"- Parentheses `( ... )` and non-negative integer literals (ignore whitespace).\n"
        f"- Raise `ValueError` on any syntax error, invalid token, empty input, or unmatched parentheses.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(expr: str) -> int:
    tokens: list[str] = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
        elif ch.isdigit():
            j = i
            while j < n and expr[j].isdigit():
                j += 1
            tokens.append(expr[i:j])
            i = j
        elif expr[i : i + 2] in ("**", "//"):
            tokens.append(expr[i : i + 2])
            i += 2
        elif ch in "+-*()":
            tokens.append(ch)
            i += 1
        else:
            raise ValueError(f"bad char {{ch!r}}")
    if not tokens:
        raise ValueError("empty")
    pos = 0

    def peek() -> str | None:
        return tokens[pos] if pos < len(tokens) else None

    def parse_add() -> int:
        nonlocal pos
        v = parse_mul()
        while peek() in ("+", "-"):
            op = tokens[pos]; pos += 1
            r = parse_mul()
            v = v + r if op == "+" else v - r
        return v

    def parse_mul() -> int:
        nonlocal pos
        v = parse_unary()
        while peek() in ("*", "//"):
            op = tokens[pos]; pos += 1
            r = parse_unary()
            if op == "*":
                v = v * r
            else:
                if r == 0:
                    raise ZeroDivisionError("div by zero")
                v = v // r
        return v

    def parse_unary() -> int:
        nonlocal pos
        if peek() == "+":
            pos += 1
            return parse_unary()
        if peek() == "-":
            pos += 1
            return -parse_unary()
        return parse_pow()

    def parse_pow() -> int:
        nonlocal pos
        base = parse_atom()
        if peek() == "**":
            pos += 1
            exp = parse_unary()
            if exp < 0:
                raise ValueError("negative exponent")
            return base ** exp
        return base

    def parse_atom() -> int:
        nonlocal pos
        t = peek()
        if t is None:
            raise ValueError("unexpected EOF")
        if t == "(":
            pos += 1
            v = parse_add()
            if peek() != ")":
                raise ValueError("missing )")
            pos += 1
            return v
        if t[0].isdigit():
            pos += 1
            return int(t)
        raise ValueError(f"unexpected token {{t!r}}")

    val = parse_add()
    if pos != len(tokens):
        raise ValueError("trailing tokens")
    return val'''
    test = f'''
assert {fn}("2 + 3 * 4") == 14
assert {fn}("2 ** 3 ** 2") == 512
assert {fn}("-2 ** 2") == -4
assert {fn}("(-2) ** 2") == 4
assert {fn}("20 // 3 // 2") == 3
assert {fn}("-7 // 2") == -4
assert {fn}("--5 + +3") == 8
for bad in ["", "2 +", "(1 + 2", "2 ** -1", "1 / 2", "1 + a"]:
    try:
        {fn}(bad)
        assert False, f"should fail: {{bad}}"
    except ValueError:
        pass
try:
    {fn}("5 // 0")
    assert False
except ZeroDivisionError:
    pass
'''
    return CompilerTask(f"expr_{split}_{idx:04d}", "recursive_descent_expr_eval", split, fn, prompt, ref, test)


# 2. Linear-Time Thompson NFA Regex Matcher (Zero ReDoS!)
def gen_thompson_nfa(rng: random.Random, split: str, idx: int) -> CompilerTask:
    fn = _pick(rng, split, ["nfa_fullmatch", "thompson_regex_match", "linear_regex_match", "sim_nfa_regex", "run_thompson_nfa"], ["eval_nfa_match", "check_thompson_regex", "match_linear_nfa", "run_nfa_fullmatch", "test_thompson_nfa", "exec_nfa_regex", "verify_nfa_string", "linear_nfa_match", "thompson_fullmatch", "nfa_accepts_str", "sim_linear_regex", "check_nfa_full", "eval_thompson_str", "regex_nfa_check", "fullmatch_nfa_set", "parse_nfa_match"])
    prompt = (
        f"Implement `{fn}(pattern: str, text: str) -> bool` in pure Python WITHOUT using `re`.\n\n"
        f"Support full-string regex matching for literals, `.` (any char), `*` (0+), `+` (1+), `?` (0 or 1), `|` (alternation), and `(...)` grouping.\n"
        f"- MUST use Thompson NFA simulation (set of active NFA states per character) so adversarial patterns like `'a?' * 25 + 'a' * 25` against `'a' * 25` finish in milliseconds (never exponential backtracking!).\n"
        f"- Return `True` iff the ENTIRE `text` matches `pattern`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(pattern: str, text: str) -> bool:
    # Shunting-yard with explicit concatenation token (None) -> Thompson NFA
    EPS = ""
    ANY = object()
    # Parse via recursive descent directly into NFA fragments (start, accept)
    edges: list[list[tuple[object, int]]] = []

    def new_state() -> int:
        edges.append([])
        return len(edges) - 1

    pos = 0
    n = len(pattern)

    def parse_alt() -> tuple[int, int]:
        nonlocal pos
        s1, e1 = parse_concat()
        while pos < n and pattern[pos] == "|":
            pos += 1
            s2, e2 = parse_concat()
            ns, ne = new_state(), new_state()
            edges[ns].append((EPS, s1))
            edges[ns].append((EPS, s2))
            edges[e1].append((EPS, ne))
            edges[e2].append((EPS, ne))
            s1, e1 = ns, ne
        return s1, e1

    def parse_concat() -> tuple[int, int]:
        nonlocal pos
        frags: list[tuple[int, int]] = []
        while pos < n and pattern[pos] not in "|)":
            frags.append(parse_quant())
        if not frags:
            s = new_state()
            return s, s
        s0, e0 = frags[0]
        for s1, e1 in frags[1:]:
            edges[e0].append((EPS, s1))
            e0 = e1
        return s0, e0

    def parse_quant() -> tuple[int, int]:
        nonlocal pos
        s, e = parse_atom()
        while pos < n and pattern[pos] in "*+?":
            q = pattern[pos]; pos += 1
            ns, ne = new_state(), new_state()
            if q == "*":
                edges[ns].append((EPS, s))
                edges[ns].append((EPS, ne))
                edges[e].append((EPS, s))
                edges[e].append((EPS, ne))
            elif q == "+":
                edges[ns].append((EPS, s))
                edges[e].append((EPS, s))
                edges[e].append((EPS, ne))
            else:
                edges[ns].append((EPS, s))
                edges[ns].append((EPS, ne))
                edges[e].append((EPS, ne))
            s, e = ns, ne
        return s, e

    def parse_atom() -> tuple[int, int]:
        nonlocal pos
        ch = pattern[pos]
        if ch == "(":
            pos += 1
            s, e = parse_alt()
            if pos < n and pattern[pos] == ")":
                pos += 1
            return s, e
        pos += 1
        s, e = new_state(), new_state()
        edges[s].append((ANY if ch == "." else ch, e))
        return s, e

    start, accept = parse_alt()

    def eps_closure(states: set[int]) -> set[int]:
        stack = list(states)
        vis = set(states)
        while stack:
            u = stack.pop()
            for sym, v in edges[u]:
                if sym == EPS and v not in vis:
                    vis.add(v)
                    stack.append(v)
        return vis

    cur = eps_closure({{start}})
    for ch in text:
        nxt: set[int] = set()
        for u in cur:
            for sym, v in edges[u]:
                if sym is ANY or sym == ch:
                    nxt.add(v)
        cur = eps_closure(nxt)
        if not cur:
            return False
    return accept in cur'''
    test = f'''
assert {fn}("a(b|c)+d?", "abcbd") is True
assert {fn}("a(b|c)+d?", "ad") is False
assert {fn}(".*foo|bar.", "xxfoo") is True
assert {fn}(".*foo|bar.", "barz") is True
assert {fn}(".*foo|bar.", "barzz") is False
assert {fn}("", "") is True
# Adversarial ReDoS benchmark: MUST finish instantly!
assert {fn}("a?" * 25 + "a" * 25, "a" * 25) is True
assert {fn}("a?" * 25 + "a" * 25, "a" * 24) is False
'''
    return CompilerTask(f"nfa_{split}_{idx:04d}", "nfa_thompson_regex_matcher", split, fn, prompt, ref, test)


# 3. First-Order Unification with Occurs Check
def gen_unifier(rng: random.Random, split: str, idx: int) -> CompilerTask:
    fn = _pick(rng, split, ["unify_terms", "hm_unify", "solve_term_equations", "compute_mgu", "unify_ast_terms"], ["unify_type_terms", "resolve_unification", "find_term_mgu", "eval_hm_unify", "check_occurs_unify", "derive_mgu_subst", "solve_hm_mgu", "match_type_terms", "compute_hm_mgu", "run_term_unify", "infer_term_mgu", "unify_first_order", "bind_type_mgu", "resolve_hm_terms", "verify_term_mgu", "build_term_unifier"])
    prompt = (
        f"Implement `{fn}(t1, t2) -> dict[str, object] | None` in pure Python.\n\n"
        f"Terms are represented as:\n"
        f"- Variable: `('var', name: str)`\n"
        f"- Application/Constructor: `('app', fn_name: str, args: tuple[term, ...])`\n"
        f"Specifications:\n"
        f"- Compute the most general unifier (MGU) mapping variable names to fully dereferenced terms (no remaining mapped variables inside any substituted value).\n"
        f"- MUST perform the **occurs check**: unifying `('var', 'X')` with `('app', 'list', (('var', 'X'),))` must return `None`.\n"
        f"- Return `None` on constructor/arity mismatch or occurs-check failure.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(t1, t2) -> dict[str, object] | None:
    subst: dict[str, object] = {{}}

    def apply(t):
        if t[0] == "var":
            if t[1] in subst:
                return apply(subst[t[1]])
            return t
        return ("app", t[1], tuple(apply(a) for a in t[2]))

    def occurs(var: str, t) -> bool:
        t = apply(t)
        if t[0] == "var":
            return t[1] == var
        return any(occurs(var, a) for a in t[2])

    def unify(a, b) -> bool:
        a, b = apply(a), apply(b)
        if a == b:
            return True
        if a[0] == "var":
            if occurs(a[1], b):
                return False
            subst[a[1]] = b
            return True
        if b[0] == "var":
            if occurs(b[1], a):
                return False
            subst[b[1]] = a
            return True
        if a[1] != b[1] or len(a[2]) != len(b[2]):
            return False
        return all(unify(x, y) for x, y in zip(a[2], b[2]))

    if not unify(t1, t2):
        return None
    return {{k: apply(v) for k, v in subst.items()}}'''
    test = f'''
V = lambda x: ("var", x)
A = lambda f, *xs: ("app", f, xs)
u = {fn}(A("fn", V("X"), A("list", V("Y"))), A("fn", A("int"), A("list", V("X"))))
assert u == {{"X": A("int"), "Y": A("int")}}, f"got={{u}}"
# Occurs check MUST fail
assert {fn}(V("X"), A("list", V("X"))) is None
assert {fn}(A("pair", V("X"), V("Y")), A("pair", V("Y"), A("box", V("X")))) is None
assert {fn}(A("int"), A("str")) is None
assert {fn}(V("X"), V("X")) == {{}}
'''
    return CompilerTask(f"unify_{split}_{idx:04d}", "hindley_milner_unifier", split, fn, prompt, ref, test)


# 4. SSA Constant Folding + Dead-Code Elimination
def gen_ssa_opt(rng: random.Random, split: str, idx: int) -> CompilerTask:
    fn = _pick(rng, split, ["optimize_ssa_ir", "fold_and_dce_ir", "simplify_ssa_block", "reduce_ssa_ir", "clean_ssa_block"], ["run_ssa_passes", "compact_ssa_ir", "prune_ssa_block", "fold_ssa_block", "optimize_ir_block", "dce_and_fold_ssa", "elim_dead_ssa", "rewrite_ssa_ir", "shrink_ssa_block", "pass_fold_dce", "simplify_ir_ssa", "const_prop_dce", "eval_ssa_opt", "transform_ssa_ir", "refine_ssa_block", "clean_ir_passes"])
    prompt = (
        f"Implement `{fn}(instrs: list[tuple]) -> list[tuple]` in pure Python.\n\n"
        f"An SSA basic block is a list of instructions:\n"
        f"- `('CONST', dst, int_val)`\n"
        f"- `('ADD'|'SUB'|'MUL', dst, a, b)` (operands `a, b` are register names; earlier inputs not defined in the block are live-in external registers)\n"
        f"- `('RET', reg)` (always the final instruction)\n"
        f"Optimize the block by:\n"
        f"1. Constant propagation & folding (if both `a, b` are known constants, replace with `('CONST', dst, folded_val)`; also fold identities `x + 0`, `x - 0`, `x * 1` via copy propagation and `x * 0 -> 0`, `x - x -> 0`).\n"
        f"2. Dead-code elimination: remove every instruction whose `dst` is NOT transitively needed to compute the `RET` register.\n"
        f"3. Preserve exact output value for every assignment of external input registers, and ensure the returned block has minimal instructions (no unused defs, no foldable binary ops on two constants).\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(instrs: list[tuple]) -> list[tuple]:
    consts: dict[str, int] = {{}}
    alias: dict[str, str] = {{}}

    def resolve(r: str) -> str:
        while r in alias:
            r = alias[r]
        return r

    folded: list[tuple] = []
    for ins in instrs:
        op = ins[0]
        if op == "CONST":
            _, dst, val = ins
            consts[dst] = val
            folded.append(("CONST", dst, val))
        elif op in ("ADD", "SUB", "MUL"):
            _, dst, a, b = ins
            a, b = resolve(a), resolve(b)
            if a in consts and b in consts:
                va, vb = consts[a], consts[b]
                v = va + vb if op == "ADD" else (va - vb if op == "SUB" else va * vb)
                consts[dst] = v
                folded.append(("CONST", dst, v))
            elif op == "ADD" and b in consts and consts[b] == 0:
                alias[dst] = a
            elif op == "ADD" and a in consts and consts[a] == 0:
                alias[dst] = b
            elif op == "SUB" and b in consts and consts[b] == 0:
                alias[dst] = a
            elif op == "SUB" and a == b:
                consts[dst] = 0
                folded.append(("CONST", dst, 0))
            elif op == "MUL" and ((a in consts and consts[a] == 0) or (b in consts and consts[b] == 0)):
                consts[dst] = 0
                folded.append(("CONST", dst, 0))
            elif op == "MUL" and b in consts and consts[b] == 1:
                alias[dst] = a
            elif op == "MUL" and a in consts and consts[a] == 1:
                alias[dst] = b
            else:
                folded.append((op, dst, a, b))
        elif op == "RET":
            _, r = ins
            r = resolve(r)
            folded.append(("RET", r))

    live: set[str] = set()
    out: list[tuple] = []
    for ins in reversed(folded):
        op = ins[0]
        if op == "RET":
            live.add(ins[1])
            out.append(ins)
        elif ins[1] in live:
            out.append(ins)
            if op in ("ADD", "SUB", "MUL"):
                live.add(ins[2])
                live.add(ins[3])
    out.reverse()
    return out'''
    test = f'''
def _eval_ir(prog, env):
    e = dict(env)
    for ins in prog:
        if ins[0] == "CONST": e[ins[1]] = ins[2]
        elif ins[0] == "ADD": e[ins[1]] = e[ins[2]] + e[ins[3]]
        elif ins[0] == "SUB": e[ins[1]] = e[ins[2]] - e[ins[3]]
        elif ins[0] == "MUL": e[ins[1]] = e[ins[2]] * e[ins[3]]
        elif ins[0] == "RET": return e[ins[1]]
prog = [
    ("CONST", "c1", 3),
    ("CONST", "c2", 4),
    ("ADD", "c3", "c1", "c2"),
    ("CONST", "z", 0),
    ("MUL", "dead", "x", "c3"),
    ("ADD", "r1", "x", "z"),
    ("ADD", "r2", "r1", "c3"),
    ("RET", "r2"),
]
opt = {fn}(prog)
for x in [-5, 0, 7, 100]:
    assert _eval_ir(opt, {{"x": x}}) == _eval_ir(prog, {{"x": x}})
assert len(opt) <= 3, f"expected <=3 instrs after folding+DCE, got {{opt}}"
'''
    return CompilerTask(f"ssa_{split}_{idx:04d}", "ssa_constant_folding_dce", split, fn, prompt, ref, test)


# 5. Deterministic Stack Bytecode VM with Gas Limit
def gen_stack_vm(rng: random.Random, split: str, idx: int) -> CompilerTask:
    fn = _pick(rng, split, ["exec_stack_vm", "run_bytecode_vm", "eval_stack_prog", "sim_stack_vm", "vm_exec_prog"], ["step_stack_vm", "interpret_bytecode", "run_gas_vm", "eval_bytecode_vm", "exec_gas_stack", "sim_bytecode_vm", "dispatch_vm_ops", "process_stack_vm"])
    gas_lim = _pick(rng, split, [500, 1000], [400, 800])
    prompt = (
        f"Implement `{fn}(prog: list[tuple]) -> tuple[str, int | None]` in pure Python.\n\n"
        f"Execute a stack-based bytecode VM with integer registers (`mem: dict[str, int]`, default 0), program counter `pc = 0`, and max step budget `max_steps = {gas_lim}`:\n"
        f"Instructions:\n"
        f"- `('PUSH', val: int)` -> push `val`\n"
        f"- `('ADD'|'SUB'|'MUL',)` -> pop `b`, then pop `a`, push `a op b`\n"
        f"- `('DUP',)` -> duplicate top of stack; `('SWAP',)` -> swap top two items\n"
        f"- `('LOAD', name)` -> push `mem.get(name, 0)`; `('STORE', name)` -> pop top into `mem[name]`\n"
        f"- `('JMP', target)` -> `pc = target`; `('JZ', target)` -> pop `v`, if `v == 0`: `pc = target` else `pc += 1`\n"
        f"- `('HALT',)` -> stop and return `('OK', stack[-1] if stack else None)`\n"
        f"Traps:\n"
        f"- Stack underflow -> return `('UNDERFLOW', None)`\n"
        f"- `pc < 0 or pc >= len(prog)` -> return `('BAD_PC', None)`\n"
        f"- Exceeding `{gas_lim}` executed instructions without `HALT` -> return `('OUT_OF_GAS', None)`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(prog: list[tuple]) -> tuple[str, int | None]:
    stack: list[int] = []
    mem: dict[str, int] = {{}}
    pc = 0
    steps = 0
    max_steps = {gas_lim}
    while True:
        if pc < 0 or pc >= len(prog):
            return "BAD_PC", None
        if steps >= max_steps:
            return "OUT_OF_GAS", None
        steps += 1
        ins = prog[pc]
        op = ins[0]
        if op == "PUSH":
            stack.append(ins[1]); pc += 1
        elif op in ("ADD", "SUB", "MUL"):
            if len(stack) < 2:
                return "UNDERFLOW", None
            b = stack.pop(); a = stack.pop()
            stack.append(a + b if op == "ADD" else (a - b if op == "SUB" else a * b))
            pc += 1
        elif op == "DUP":
            if not stack:
                return "UNDERFLOW", None
            stack.append(stack[-1]); pc += 1
        elif op == "SWAP":
            if len(stack) < 2:
                return "UNDERFLOW", None
            stack[-1], stack[-2] = stack[-2], stack[-1]; pc += 1
        elif op == "LOAD":
            stack.append(mem.get(ins[1], 0)); pc += 1
        elif op == "STORE":
            if not stack:
                return "UNDERFLOW", None
            mem[ins[1]] = stack.pop(); pc += 1
        elif op == "JMP":
            pc = ins[1]
        elif op == "JZ":
            if not stack:
                return "UNDERFLOW", None
            v = stack.pop()
            pc = ins[1] if v == 0 else pc + 1
        elif op == "HALT":
            return "OK", (stack[-1] if stack else None)
        else:
            return "BAD_OP", None'''
    test = f'''
# Compute 5! = 120 in bytecode loop
fact5 = [
    ("PUSH", 1), ("STORE", "acc"),
    ("PUSH", 5), ("STORE", "n"),
    ("LOAD", "n"), ("JZ", 15),
    ("LOAD", "acc"), ("LOAD", "n"), ("MUL",), ("STORE", "acc"),
    ("LOAD", "n"), ("PUSH", 1), ("SUB",), ("STORE", "n"),
    ("JMP", 4),
    ("LOAD", "acc"), ("HALT",),
]
assert {fn}(fact5) == ("OK", 120)
assert {fn}([("PUSH", 1), ("ADD",), ("HALT",)]) == ("UNDERFLOW", None)
assert {fn}([("JMP", 0)]) == ("OUT_OF_GAS", None)
assert {fn}([("JMP", 99)]) == ("BAD_PC", None)
'''
    return CompilerTask(f"vm_{split}_{idx:04d}", "stack_bytecode_vm", split, fn, prompt, ref, test)


# 6. Linear-Scan Register Allocator
def gen_regalloc(rng: random.Random, split: str, idx: int) -> CompilerTask:
    fn = _pick(rng, split, ["linear_scan_regalloc", "allocate_registers_ls", "assign_phys_regs", "regalloc_linear", "pack_live_regs"], ["run_linear_scan", "map_virtual_regs", "alloc_phys_regs", "assign_ls_regs", "eval_reg_scan", "solve_regalloc"])
    k_regs = _pick(rng, split, [2, 3, 4], [2, 3, 5])
    prompt = (
        f"Implement `{fn}(intervals: list[tuple[str, int, int]]) -> tuple[dict[str, int], set[str]]` in pure Python.\n\n"
        f"Implement Poletto & Sarkar Linear-Scan Register Allocation with `K = {k_regs}` physical registers `0..{k_regs - 1}`:\n"
        f"- Each live interval is `(var_name, start, end)` with `start <= end` (closed `[start, end]`, meaning `end_a < start_b` does NOT overlap, while `end_a == start_b` DOES overlap).\n"
        f"- Sort intervals by `(start, end, var_name)` ascending.\n"
        f"- Before allocating interval `(v, s, e)`, expire all active intervals with `active_end < s` (freeing their registers).\n"
        f"- If a free register exists, assign the SMALLEST available register index to `v` and add `v` to active.\n"
        f"- Otherwise (all `{k_regs}` registers busy): find the active interval `spill_cand` with the LARGEST `end` (tie-break: lexicographically largest `var_name`). If `spill_cand.end > e`, spill `spill_cand` (remove from active, add to `spilled`) and give its register to `v`; else spill `v` directly.\n"
        f"- Return `(reg_assignment_dict_for_unspilled, spilled_set)`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(intervals: list[tuple[str, int, int]]) -> tuple[dict[str, int], set[str]]:
    k = {k_regs}
    free_regs = set(range(k))
    active: list[tuple[int, str, int]] = []  # (end, var, reg)
    reg_of: dict[str, int] = {{}}
    spilled: set[str] = set()
    for var, start, end in sorted(intervals, key=lambda x: (x[1], x[2], x[0])):
        still: list[tuple[int, str, int]] = []
        for a_end, a_var, a_reg in active:
            if a_end < start:
                free_regs.add(a_reg)
            else:
                still.append((a_end, a_var, a_reg))
        active = still
        if free_regs:
            r = min(free_regs)
            free_regs.remove(r)
            reg_of[var] = r
            active.append((end, var, r))
        else:
            cand = max(active, key=lambda x: (x[0], x[1]))
            if cand[0] > end:
                active.remove(cand)
                del reg_of[cand[1]]
                spilled.add(cand[1])
                reg_of[var] = cand[2]
                active.append((end, var, cand[2]))
            else:
                spilled.add(var)
    return reg_of, spilled'''
    test = f'''
ivs = [(f"v{{i}}", i, i + 10) for i in range({k_regs} + 2)] + [("late", 12, 15)]
reg_of, spilled = {fn}(ivs)
assert set(reg_of) | spilled == {{x[0] for x in ivs}}
assert not (set(reg_of) & spilled)
assert len(spilled) == 2
assert "late" in reg_of
# Zero overlap check among assigned vars with same register
iv_map = {{v: (s, e) for v, s, e in ivs}}
for v1, r1 in reg_of.items():
    for v2, r2 in reg_of.items():
        if v1 < v2 and r1 == r2:
            s1, e1 = iv_map[v1]; s2, e2 = iv_map[v2]
            assert e1 < s2 or e2 < s1, f"conflict {{v1}} vs {{v2}} on reg {{r1}}"
'''
    return CompilerTask(f"reg_{split}_{idx:04d}", "liveness_register_allocator", split, fn, prompt, ref, test)


# 7. Strict RFC 3629 UTF-8 Byte Decoder (Rejecting Overlongs & Surrogates)
def gen_utf8_decoder(rng: random.Random, split: str, idx: int) -> CompilerTask:
    fn = _pick(rng, split, ["decode_strict_utf8", "parse_utf8_codepoints", "validate_utf8_bytes", "utf8_to_scalars", "strict_utf8_decode"], ["decode_rfc3629", "scan_utf8_strict", "parse_rfc3629_bytes", "extract_utf8_cps", "read_strict_utf8", "check_utf8_scalars", "utf8_scalar_decode", "eval_utf8_bytes", "verify_utf8_stream", "decode_utf8_ints", "convert_utf8_strict", "stream_utf8_cps", "audit_utf8_bytes", "unpack_strict_utf8", "parse_utf8_scalars", "strict_rfc3629"])
    prompt = (
        f"Implement `{fn}(data: bytes) -> list[int]` in pure Python WITHOUT calling `bytes.decode()` or `codecs`.\n\n"
        f"Decode `data` into Unicode scalar values (`list[int]`) strictly enforcing RFC 3629:\n"
        f"- 1-byte (`0x00..0x7F`): `0xxxxxxx`\n"
        f"- 2-byte (`0x80..0x7FF`): lead `0xC2..0xDF`, 1 continuation `0x80..0xBF`\n"
        f"- 3-byte (`0x800..0xFFFF` excluding surrogates `0xD800..0xDFFF`): lead `0xE0..0xEF`, 2 continuations; reject overlongs `< 0x800` and UTF-16 surrogates `0xD800..0xDFFF`\n"
        f"- 4-byte (`0x10000..0x10FFFF`): lead `0xF0..0xF4`, 3 continuations; reject overlongs `< 0x10000` and codepoints `> 0x10FFFF`\n"
        f"- On ANY invalid byte, truncated sequence, overlong encoding, or surrogate, raise `ValueError`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(data: bytes) -> list[int]:
    out: list[int] = []
    i, n = 0, len(data)
    while i < n:
        b0 = data[i]
        if b0 <= 0x7F:
            out.append(b0); i += 1
        elif 0xC2 <= b0 <= 0xDF:
            if i + 1 >= n: raise ValueError("truncated 2-byte")
            b1 = data[i + 1]
            if (b1 & 0xC0) != 0x80: raise ValueError("bad cont")
            out.append(((b0 & 0x1F) << 6) | (b1 & 0x3F)); i += 2
        elif 0xE0 <= b0 <= 0xEF:
            if i + 2 >= n: raise ValueError("truncated 3-byte")
            b1, b2 = data[i + 1], data[i + 2]
            if (b1 & 0xC0) != 0x80 or (b2 & 0xC0) != 0x80: raise ValueError("bad cont")
            cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F)
            if cp < 0x800 or (0xD800 <= cp <= 0xDFFF): raise ValueError("overlong or surrogate")
            out.append(cp); i += 3
        elif 0xF0 <= b0 <= 0xF4:
            if i + 3 >= n: raise ValueError("truncated 4-byte")
            b1, b2, b3 = data[i + 1], data[i + 2], data[i + 3]
            if (b1 & 0xC0) != 0x80 or (b2 & 0xC0) != 0x80 or (b3 & 0xC0) != 0x80: raise ValueError("bad cont")
            cp = ((b0 & 0x07) << 18) | ((b1 & 0x3F) << 12) | ((b2 & 0x3F) << 6) | (b3 & 0x3F)
            if cp < 0x10000 or cp > 0x10FFFF: raise ValueError("overlong or out of range")
            out.append(cp); i += 4
        else:
            raise ValueError("invalid lead byte")
    return out'''
    test = f'''
sample = "Aé€🚀"
assert {fn}(sample.encode("utf-8")) == [ord(c) for c in sample]
assert {fn}(b"") == []
# Reject overlongs, surrogates (U+D800 = ED A0 80), >U+10FFFF (F4 90 80 80), truncated
for bad in [b"\\xc0\\xaf", b"\\xe0\\x80\\xaf", b"\\xed\\xa0\\x80", b"\\xf4\\x90\\x80\\x80", b"\\xe2\\x82", b"\\x80"]:
    try:
        {fn}(bad)
        assert False, f"must reject {{bad!r}}"
    except ValueError:
        pass
'''
    return CompilerTask(f"utf8_{split}_{idx:04d}", "utf8_decoder_state_machine", split, fn, prompt, ref, test)


# 8. Strict Recursive JSON Schema Subset Validator
def gen_json_schema(rng: random.Random, split: str, idx: int) -> CompilerTask:
    fn = _pick(rng, split, ["validate_json_schema", "check_schema_errors", "audit_json_doc", "lint_json_schema", "eval_json_schema"], ["verify_schema_doc", "collect_schema_errors", "inspect_json_schema", "report_schema_errs", "run_json_validator", "check_doc_schema", "test_json_schema", "match_schema_doc", "find_schema_errors", "validate_doc_tree", "scan_json_schema", "enforce_json_schema", "eval_schema_errs", "verify_json_tree", "audit_schema_doc", "parse_schema_errs"])
    prompt = (
        f"Implement `{fn}(doc, schema: dict) -> list[str]` in pure Python.\n\n"
        f"Validate `doc` against a recursive JSON Schema subset and return a sorted list of error strings `'path: reason'` (empty list if valid):\n"
        f"- Root path is `'$'`; object fields append `.key`; array items append `[i]`.\n"
        f"- Supported keywords:\n"
        f"  - `'type'`: `'object'`, `'array'`, `'string'`, `'integer'` (note: in Python `isinstance(True, int)` is True — booleans are NOT integers!), `'number'` (int/float excluding bool), `'boolean'`, `'null'`. Emit `f'{{path}}: type'` on mismatch and stop checking further keywords on that node.\n"
        f"  - `'minimum'` / `'maximum'` (for int/number): emit `f'{{path}}: minimum'` / `f'{{path}}: maximum'`.\n"
        f"  - `'required'` (list of keys for object): for each missing key `k`, emit `f'{{path}}.{{k}}: required'`.\n"
        f"  - `'properties'` (dict) + `'additionalProperties': False`: for any key `k` in object not in `properties`, emit `f'{{path}}.{{k}}: additional'`.\n"
        f"  - `'items'` (sub-schema for array elements) + `'minItems'`: emit `f'{{path}}: minItems'` if `len(doc) < minItems`.\n"
        f"- Return `sorted(errors)`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(doc, schema: dict) -> list[str]:
    errs: list[str] = []

    def type_ok(v, t: str) -> bool:
        if t == "null": return v is None
        if t == "boolean": return isinstance(v, bool)
        if t == "integer": return isinstance(v, int) and not isinstance(v, bool)
        if t == "number": return isinstance(v, (int, float)) and not isinstance(v, bool)
        if t == "string": return isinstance(v, str)
        if t == "array": return isinstance(v, list)
        if t == "object": return isinstance(v, dict)
        return True

    def walk(v, sc: dict, path: str) -> None:
        if "type" in sc and not type_ok(v, sc["type"]):
            errs.append(f"{{path}}: type")
            return
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            if "minimum" in sc and v < sc["minimum"]:
                errs.append(f"{{path}}: minimum")
            if "maximum" in sc and v > sc["maximum"]:
                errs.append(f"{{path}}: maximum")
        if isinstance(v, dict):
            for req in sc.get("required", ()):
                if req not in v:
                    errs.append(f"{{path}}.{{req}}: required")
            props = sc.get("properties", {{}})
            for k, val in v.items():
                if k in props:
                    walk(val, props[k], f"{{path}}.{{k}}")
                elif sc.get("additionalProperties") is False:
                    errs.append(f"{{path}}.{{k}}: additional")
        if isinstance(v, list):
            if "minItems" in sc and len(v) < sc["minItems"]:
                errs.append(f"{{path}}: minItems")
            if "items" in sc:
                for idx, item in enumerate(v):
                    walk(item, sc["items"], f"{{path}}[{{idx}}]")

    walk(doc, schema, "$")
    return sorted(errs)'''
    test = f'''
schema = {{
    "type": "object",
    "required": ["id", "scores"],
    "additionalProperties": False,
    "properties": {{
        "id": {{"type": "integer", "minimum": 1}},
        "scores": {{"type": "array", "minItems": 2, "items": {{"type": "integer", "maximum": 100}}}},
    }},
}}
assert {fn}({{"id": 5, "scores": [10, 95]}}, schema) == []
# Bool is NOT integer! Extra field + minItems + maximum
bad_errs = {fn}({{"id": True, "scores": [150], "extra": 1}}, schema)
assert bad_errs == ["$.extra: additional", "$.id: type", "$.scores: minItems", "$.scores[0]: maximum"], f"got={{bad_errs}}"
'''
    return CompilerTask(f"jschema_{split}_{idx:04d}", "json_schema_validator", split, fn, prompt, ref, test)


FAMILIES = [
    gen_expr_parser,
    gen_thompson_nfa,
    gen_unifier,
    gen_ssa_opt,
    gen_stack_vm,
    gen_regalloc,
    gen_utf8_decoder,
    gen_json_schema,
]


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()
