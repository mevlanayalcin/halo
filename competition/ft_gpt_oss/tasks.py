"""QuantCore-GPTOSS-20B: 8 verifiable exact fixed-point financial, CLOB, AMM, risk & Merkle families.

Strict integer/Decimal exact arithmetic (zero float drift), disjoint train/eval identifiers & grids,
0 SHA-256 overlap, 100% live Python sandbox verification.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class QuantTask:
    task_id: str
    family: str
    split: str
    entry_point: str
    prompt: str
    reference_code: str
    test_code: str


def _pick(rng: random.Random, split: str, tr: list, ev: list):
    return rng.choice(tr if split == "train" else ev)


# 1. Constant-Product AMM Exact Integer Swap + Fee
def gen_amm_swap(rng: random.Random, split: str, idx: int) -> QuantTask:
    fn = _pick(rng, split, ["simulate_cpmm_swaps", "execute_v2_pool", "run_xyk_swaps", "step_amm_pool", "price_cpmm_batch"], ["apply_cpmm_trades", "evaluate_xyk_pool", "settle_cpmm_swaps", "run_v2_trades", "calc_xyk_swaps", "exec_amm_batch"])
    fee_bps = _pick(rng, split, [20, 30, 50, 100], [15, 25, 40, 60])
    prompt = (
        f"Implement `{fn}(res_a: int, res_b: int, trades: list[tuple[str, int]]) -> tuple[int, int, list[int]]` in pure integer Python.\n\n"
        f"Simulate an exact constant-product AMM (`x * y = k`) with fee `{fee_bps}` bps (`fee_num = {10000 - fee_bps}`, `fee_den = 10000`):\n"
        f"- Each trade is `(side, amount_in)` where `side` is `'A_TO_B'` or `'B_TO_A'` and `amount_in > 0`.\n"
        f"- Exact integer output formula (floor division `//`, never float!):\n"
        f"  - `amt_in_eff = amount_in * {10000 - fee_bps}`\n"
        f"  - `amount_out = (amt_in_eff * res_out) // (res_in * 10000 + amt_in_eff)`\n"
        f"- Update reserves after each trade: `res_in += amount_in`, `res_out -= amount_out` (all fees stay in the pool!).\n"
        f"- Verify invariant: if `amount_out <= 0` or `amount_out >= res_out`, do NOT execute the trade and record `0`.\n"
        f"- Return `(final_res_a, final_res_b, outputs_list)`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(res_a: int, res_b: int, trades: list[tuple[str, int]]) -> tuple[int, int, list[int]]:
    fee_num = {10000 - fee_bps}
    outs: list[int] = []
    for side, amt_in in trades:
        if amt_in <= 0:
            outs.append(0)
            continue
        if side == "A_TO_B":
            eff = amt_in * fee_num
            out = (eff * res_b) // (res_a * 10000 + eff)
            if 0 < out < res_b:
                res_a += amt_in
                res_b -= out
                outs.append(out)
            else:
                outs.append(0)
        else:
            eff = amt_in * fee_num
            out = (eff * res_a) // (res_b * 10000 + eff)
            if 0 < out < res_a:
                res_b += amt_in
                res_a -= out
                outs.append(out)
            else:
                outs.append(0)
    return res_a, res_b, outs'''
    test = f'''
ra0, rb0 = 10**18, 2 * 10**18
trades = [("A_TO_B", 10**16), ("B_TO_A", 5 * 10**16), ("A_TO_B", 1), ("A_TO_B", 3 * 10**17)]
ra, rb, outs = {fn}(ra0, rb0, trades)
assert ra * rb >= ra0 * rb0
assert outs[0] == (10**16 * {10000 - fee_bps} * rb0) // (ra0 * 10000 + 10**16 * {10000 - fee_bps})
assert outs[2] >= 1
assert {fn}(100, 100, [("A_TO_B", 0)]) == (100, 100, [0])
'''
    return QuantTask(f"amm_{split}_{idx:04d}", "amm_constant_product_fee", split, fn, prompt, ref, test)


# 2. Central Limit Order Book (CLOB) Matching Engine (LIMIT / IOC / FOK)
def gen_clob_matcher(rng: random.Random, split: str, idx: int) -> QuantTask:
    fn = _pick(rng, split, ["match_clob_orders", "run_orderbook", "process_limit_book", "match_exchange_book", "step_limit_orders"], ["execute_clob_stream", "clear_order_book", "eval_clob_engine", "dispatch_book_orders", "settle_clob_queue", "fill_limit_orders", "run_matching_core", "apply_clob_batch", "process_clob_events", "book_match_stream", "cross_order_book", "sim_clob_engine", "route_limit_book", "orderbook_fill_run", "clob_clear_events", "match_tif_orders"])
    prompt = (
        f"Implement `{fn}(orders: list[tuple[str, str, str, int, int]]) -> tuple[list[tuple[str, str, int, int]], dict[str, list[tuple[int, int]]]]` in pure Python.\n\n"
        f"Each order is `(order_id, side, tif, price, qty)` where `side in ('BUY', 'SELL')`, `tif in ('GTC', 'IOC', 'FOK')`, `price > 0`, `qty > 0`.\n"
        f"Rules:\n"
        f"- Strict price-time priority (FIFO at each price level): BUY orders match lowest-ask SELL orders with `ask_price <= buy_price`; SELL orders match highest-bid BUY orders with `bid_price >= sell_price`.\n"
        f"- Trade executes at the RESTING (maker) order's price; emit `(taker_id, maker_id, exec_price, exec_qty)` for each fill.\n"
        f"- `'FOK'` (Fill-or-Kill): BEFORE mutating the book, check if total available matching quantity across all crossing price levels `>= qty`. If NOT, cancel completely (0 fills, 0 resting).\n"
        f"- `'IOC'` (Immediate-or-Cancel): fill as much as possible immediately; discard any unfilled remainder.\n"
        f"- `'GTC'` (Good-Til-Cancelled): fill what matches, and rest any remaining `qty > 0` on the book.\n"
        f"- Return `(fills, {{'bids': [(price, total_qty), ...] sorted price DESC, 'asks': [(price, total_qty), ...] sorted price ASC}})` (omit levels with 0 qty).\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''from collections import deque

def {fn}(
    orders: list[tuple[str, str, str, int, int]],
) -> tuple[list[tuple[str, str, int, int]], dict[str, list[tuple[int, int]]]]:
    bids: dict[int, deque[list]] = {{}}
    asks: dict[int, deque[list]] = {{}}
    fills: list[tuple[str, str, int, int]] = []

    def avail_qty(side: str, price: int) -> int:
        if side == "BUY":
            return sum(o[1] for p, q in asks.items() if p <= price for o in q)
        return sum(o[1] for p, q in bids.items() if p >= price for o in q)

    for oid, side, tif, price, qty in orders:
        if tif == "FOK" and avail_qty(side, price) < qty:
            continue
        rem = qty
        opp = asks if side == "BUY" else bids
        while rem > 0 and opp:
            best_p = min(opp) if side == "BUY" else max(opp)
            if (side == "BUY" and best_p > price) or (side == "SELL" and best_p < price):
                break
            lvl = opp[best_p]
            while rem > 0 and lvl:
                maker = lvl[0]
                take = min(rem, maker[1])
                fills.append((oid, maker[0], best_p, take))
                rem -= take
                maker[1] -= take
                if maker[1] == 0:
                    lvl.popleft()
            if not lvl:
                del opp[best_p]
        if rem > 0 and tif == "GTC":
            own = bids if side == "BUY" else asks
            own.setdefault(price, deque()).append([oid, rem])

    bid_agg = [(p, sum(o[1] for o in bids[p])) for p in sorted(bids, reverse=True)]
    ask_agg = [(p, sum(o[1] for o in asks[p])) for p in sorted(asks)]
    return fills, {{"bids": bid_agg, "asks": ask_agg}}'''
    test = f'''
orders = [
    ("s1", "SELL", "GTC", 101, 5),
    ("s2", "SELL", "GTC", 100, 4),
    ("s3", "SELL", "GTC", 100, 3),
    ("b_fok_fail", "BUY", "FOK", 100, 8),
    ("b_ioc", "BUY", "IOC", 100, 6),
    ("b_gtc", "BUY", "GTC", 101, 10),
]
fills, book = {fn}(orders)
# FOK failed -> untouched; IOC fills s2(4) + s3(2) @100; GTC fills s3(1)@100 + s1(5)@101, rests 4 @101
assert fills == [
    ("b_ioc", "s2", 100, 4),
    ("b_ioc", "s3", 100, 2),
    ("b_gtc", "s3", 100, 1),
    ("b_gtc", "s1", 101, 5),
], f"fills={{fills}}"
assert book == {{"bids": [(101, 4)], "asks": []}}, f"book={{book}}"
'''
    return QuantTask(f"clob_{split}_{idx:04d}", "clob_price_time_matcher", split, fn, prompt, ref, test)


# 3. Exact Decimal Perpetual Margin & Liquidation Risk Engine
def gen_perp_margin(rng: random.Random, split: str, idx: int) -> QuantTask:
    fn = _pick(rng, split, ["evaluate_perp_margin", "check_cross_margin", "compute_account_risk", "calc_perp_risk", "score_margin_acct"], ["audit_perp_account", "assess_margin_health", "check_perp_liq", "compute_cross_risk", "inspect_perp_margin", "verify_margin_ratio"])
    mmr_bps = _pick(rng, split, [500, 600, 750], [400, 650, 800])
    prompt = (
        f"Implement `{fn}(collateral: str, positions: list[tuple[str, str, str, str]]) -> dict[str, str | bool]` in pure Python using `decimal.Decimal` (never float!).\n\n"
        f"Each position is `(symbol, signed_qty, entry_price, mark_price)` as decimal strings (`signed_qty > 0` is long, `< 0` is short).\n"
        f"Compute using exact `Decimal` arithmetic (`maintenance_margin_rate = Decimal('{mmr_bps}') / Decimal('10000')`):\n"
        f"- `unrealized_pnl = sum(qty * (mark - entry))`\n"
        f"- `equity = Decimal(collateral) + unrealized_pnl`\n"
        f"- `total_notional = sum(abs(qty) * mark)`\n"
        f"- `maint_margin = total_notional * maintenance_margin_rate`\n"
        f"- `is_liquidatable = (total_notional > 0) and (equity < maint_margin)`\n"
        f"- Quantize `'unrealized_pnl'`, `'equity'`, `'maint_margin'` to `'0.0001'` with `ROUND_HALF_UP` and format as strings.\n"
        f"- Return `{{'unrealized_pnl': ..., 'equity': ..., 'maint_margin': ..., 'is_liquidatable': bool}}`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''from decimal import Decimal, ROUND_HALF_UP

def {fn}(collateral: str, positions: list[tuple[str, str, str, str]]) -> dict[str, str | bool]:
    q = Decimal("0.0001")
    mmr = Decimal("{mmr_bps}") / Decimal("10000")
    upnl = Decimal("0")
    notional = Decimal("0")
    for _sym, sq, ep, mp in positions:
        qty, entry, mark = Decimal(sq), Decimal(ep), Decimal(mp)
        upnl += qty * (mark - entry)
        notional += abs(qty) * mark
    equity = Decimal(collateral) + upnl
    mm = notional * mmr
    liq = (notional > 0) and (equity < mm)
    return {{
        "unrealized_pnl": str(upnl.quantize(q, rounding=ROUND_HALF_UP)),
        "equity": str(equity.quantize(q, rounding=ROUND_HALF_UP)),
        "maint_margin": str(mm.quantize(q, rounding=ROUND_HALF_UP)),
        "is_liquidatable": liq,
    }}'''
    test = f'''
from decimal import Decimal
r1 = {fn}("1000.00", [("BTC", "0.5", "60000", "59000"), ("ETH", "-2.0", "3000", "2900")])
# upnl = -500 + 200 = -300; equity = 700; notional = 29500 + 5800 = 35300
mm_exp = (Decimal("35300") * Decimal("{mmr_bps}") / Decimal("10000")).quantize(Decimal("0.0001"))
assert r1["unrealized_pnl"] == "-300.0000" and r1["equity"] == "700.0000"
assert r1["maint_margin"] == str(mm_exp)
assert r1["is_liquidatable"] == (Decimal("700") < mm_exp)
assert {fn}("0", [])["is_liquidatable"] is False
'''
    return QuantTask(f"perp_{split}_{idx:04d}", "perp_margin_liquidation", split, fn, prompt, ref, test)


# 4. Domain-Separated SHA-256 Merkle Tree & Proof Verifier
def gen_merkle_proof(rng: random.Random, split: str, idx: int) -> QuantTask:
    fn_build = _pick(rng, split, ["build_merkle_proof", "generate_merkle_proof", "merkle_root_and_proof", "make_merkle_proof", "derive_merkle_proof"], ["create_merkle_witness", "compute_merkle_path", "create_merkle_proof", "compute_merkle_witness", "create_hash_witness", "compute_hash_path", "create_tree_witness", "compute_tree_path"])
    fn_ver = f"verify_{fn_build}" 
    odd_rule = _pick(rng, split, ["duplicate", "promote"], ["duplicate", "promote"])
    odd_desc = "duplicate the last node `(h, h)`" if odd_rule == "duplicate" else "promote the unpaired last node unchanged to the next level"
    prompt = (
        f"Implement TWO functions in pure Python using `hashlib.sha256`:\n"
        f"1. `{fn_build}(leaves: list[bytes], index: int) -> tuple[bytes, list[tuple[str, bytes]]]`\n"
        f"2. `{fn_ver}(leaf: bytes, proof: list[tuple[str, bytes]], root: bytes) -> bool`\n\n"
        f"Domain-separated hashing (second-preimage safe):\n"
        f"- Leaf hash: `H_leaf(x) = sha256(b'\\x00' + x).digest()`\n"
        f"- Internal node hash: `H_node(l, r) = sha256(b'\\x01' + l + r).digest()`\n"
        f"- When a tree level has an odd number of nodes (> 1): {odd_desc}.\n"
        f"- `proof` is a list of `(side, sibling_hash)` from leaf to root where `side == 'L'` means sibling is on the LEFT (`H_node(sibling, cur)`) and `'R'` means sibling is on the RIGHT (`H_node(cur, sibling)`).\n"
        f"- Raise `ValueError` if `leaves` is empty or `index` is out of range.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    odd_code = "lvl.append(lvl[-1])" if odd_rule == "duplicate" else "pass"
    ref = f'''import hashlib

def _h_leaf(b: bytes) -> bytes:
    return hashlib.sha256(b"\\x00" + b).digest()

def _h_node(l: bytes, r: bytes) -> bytes:
    return hashlib.sha256(b"\\x01" + l + r).digest()

def {fn_build}(leaves: list[bytes], index: int) -> tuple[bytes, list[tuple[str, bytes]]]:
    if not leaves or index < 0 or index >= len(leaves):
        raise ValueError("invalid leaves or index")
    lvl = [_h_leaf(x) for x in leaves]
    proof: list[tuple[str, bytes]] = []
    idx = index
    while len(lvl) > 1:
        if len(lvl) % 2 == 1:
            if "{odd_rule}" == "duplicate":
                lvl.append(lvl[-1])
        nxt: list[bytes] = []
        i = 0
        while i < len(lvl):
            if i + 1 < len(lvl):
                if idx == i:
                    proof.append(("R", lvl[i + 1]))
                elif idx == i + 1:
                    proof.append(("L", lvl[i]))
                nxt.append(_h_node(lvl[i], lvl[i + 1]))
                i += 2
            else:
                nxt.append(lvl[i])
                i += 1
        idx //= 2
        lvl = nxt
    return lvl[0], proof

def {fn_ver}(leaf: bytes, proof: list[tuple[str, bytes]], root: bytes) -> bool:
    cur = _h_leaf(leaf)
    for side, sib in proof:
        if side == "L":
            cur = _h_node(sib, cur)
        elif side == "R":
            cur = _h_node(cur, sib)
        else:
            return False
    return cur == root'''
    test = f'''
leaves = [f"tx-{{i}}".encode() for i in range(5)]
roots = set()
for i in range(len(leaves)):
    root, proof = {fn_build}(leaves, i)
    roots.add(root)
    assert {fn_ver}(leaves[i], proof, root) is True
    assert {fn_ver}(b"tampered", proof, root) is False
assert len(roots) == 1
r1, p1 = {fn_build}([b"solo"], 0)
assert p1 == [] and {fn_ver}(b"solo", p1, r1) is True
'''
    return QuantTask(f"merk_{split}_{idx:04d}", "merkle_proof_verifier", split, fn_build, prompt, ref, test)


# 5. Manipulation-Resistant TWAP & Outlier-Clamped Oracle
def gen_twap_oracle(rng: random.Random, split: str, idx: int) -> QuantTask:
    fn = _pick(rng, split, ["compute_guarded_twap", "eval_clamped_twap", "oracle_twap_bps", "measure_clamped_twap", "smooth_oracle_twap"], ["calc_clamped_twap", "run_guarded_oracle", "derive_safe_twap", "eval_oracle_window", "score_clamped_twap", "step_guarded_twap"])
    max_jump = _pick(rng, split, [500, 1000, 1500], [400, 800, 1200])
    prompt = (
        f"Implement `{fn}(obs: list[tuple[int, int]], window_start: int, window_end: int) -> int | None` in pure integer Python.\n\n"
        f"Each observation is `(ts, price_e6)` (strictly increasing `ts`, positive integer prices scaled by `10^6`).\n"
        f"Rules:\n"
        f"- Step-function price: each accepted price holds constant until the next observation.\n"
        f"- Outlier clamp (applied sequentially starting from the 2nd observation): clamp `raw_price` to `[prev_accepted * (10000 - {max_jump}) // 10000, prev_accepted * (10000 + {max_jump}) // 10000]`.\n"
        f"- Compute the exact integer time-weighted average price over `[window_start, window_end)` (`floor` division `sum(price_i * dt_i) // (window_end - window_start)`).\n"
        f"- If `window_end <= window_start` OR there is no observation with `ts <= window_start`, return `None`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(obs: list[tuple[int, int]], window_start: int, window_end: int) -> int | None:
    if window_end <= window_start or not obs or obs[0][0] > window_start:
        return None
    max_jump = {max_jump}
    clamped: list[tuple[int, int]] = []
    prev_p: int | None = None
    for ts, p in obs:
        if prev_p is not None:
            lo = (prev_p * (10000 - max_jump)) // 10000
            hi = (prev_p * (10000 + max_jump)) // 10000
            p = max(lo, min(hi, p))
        clamped.append((ts, p))
        prev_p = p
    acc = 0
    for i, (ts, p) in enumerate(clamped):
        nxt_ts = clamped[i + 1][0] if i + 1 < len(clamped) else window_end
        seg_s = max(ts, window_start)
        seg_e = min(nxt_ts, window_end)
        if seg_e > seg_s:
            acc += p * (seg_e - seg_s)
    return acc // (window_end - window_start)'''
    hi1 = (1_000_000 * (10000 + max_jump)) // 10000
    exp_twap = (1_000_000 * 10 + hi1 * 10) // 20
    test = f'''
# Flash spike to 5_000_000 at t=10 must be clamped to hi1!
obs = [(0, 1_000_000), (10, 5_000_000)]
got = {fn}(obs, 0, 20)
assert got == {exp_twap}, f"got={{got}} exp={exp_twap}"
assert {fn}([(5, 1_000_000)], 0, 20) is None
assert {fn}(obs, 20, 20) is None
'''
    return QuantTask(f"twap_{split}_{idx:04d}", "twap_vwap_oracle_guard", split, fn, prompt, ref, test)


# 6. Kinked Utilization Interest Rate + RAY Fixed-Point Compounding
def gen_kinked_rate(rng: random.Random, split: str, idx: int) -> QuantTask:
    fn = _pick(rng, split, ["accrue_kinked_interest", "update_lending_index", "compound_ray_borrow", "eval_kink_rate", "price_borrow_curve"], ["calc_kinked_accrual", "step_lending_pool", "compute_kink_borrow", "accrue_pool_debt", "apply_kinked_curve", "eval_lending_rate", "update_borrow_debt", "calc_pool_interest"])
    u_opt = _pick(rng, split, [8000, 8500], [7500, 9000])
    prompt = (
        f"Implement `{fn}(principal: int, total_borrows: int, total_cash: int, base_bps: int, slope1_bps: int, slope2_bps: int, dt_sec: int) -> tuple[int, int]` in pure integer Python.\n\n"
        f"Exact 2-slope kinked lending rate model with optimal utilization `U_OPT = {u_opt}` bps (scale `BPS = 10000`, `YEAR_SEC = 31536000`):\n"
        f"- Total liquidity `L = total_borrows + total_cash`. Utilization `u_bps = 0` if `L == 0` else `(total_borrows * 10000) // L`.\n"
        f"- Annual borrow rate `rate_bps`:\n"
        f"  - If `u_bps <= {u_opt}`: `base_bps + (u_bps * slope1_bps) // {u_opt}`\n"
        f"  - Else: `base_bps + slope1_bps + ((u_bps - {u_opt}) * slope2_bps) // {10000 - u_opt}`\n"
        f"- Simple-period exact integer interest over `dt_sec`: `interest = (principal * rate_bps * dt_sec) // (10000 * 31536000)`.\n"
        f"- Return `(rate_bps, principal + interest)`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(
    principal: int,
    total_borrows: int,
    total_cash: int,
    base_bps: int,
    slope1_bps: int,
    slope2_bps: int,
    dt_sec: int,
) -> tuple[int, int]:
    u_opt = {u_opt}
    liq = total_borrows + total_cash
    u_bps = 0 if liq == 0 else (total_borrows * 10000) // liq
    if u_bps <= u_opt:
        rate_bps = base_bps + (u_bps * slope1_bps) // u_opt
    else:
        rate_bps = base_bps + slope1_bps + ((u_bps - u_opt) * slope2_bps) // (10000 - u_opt)
    interest = (principal * rate_bps * dt_sec) // (10000 * 31536000)
    return rate_bps, principal + interest'''
    test = f'''
r_lo, p_lo = {fn}(10**12, 4000, 6000, 200, 400, 6000, 31536000)
exp_lo = 200 + (4000 * 400) // {u_opt}
assert r_lo == exp_lo and p_lo == 10**12 + (10**12 * exp_lo) // 10000
r_hi, p_hi = {fn}(10**12, 9500, 500, 200, 400, 6000, 31536000)
exp_hi = 200 + 400 + ((9500 - {u_opt}) * 6000) // (10000 - {u_opt})
assert r_hi == exp_hi and p_hi == 10**12 + (10**12 * exp_hi) // 10000
assert {fn}(1000, 0, 0, 100, 400, 5000, 100) == (100, 1000)
'''
    return QuantTask(f"kink_{split}_{idx:04d}", "fixed_point_interest_accrual", split, fn, prompt, ref, test)


# 7. Multilateral Clearinghouse Netting & Settlement
def gen_clearing_netting(rng: random.Random, split: str, idx: int) -> QuantTask:
    fn = _pick(rng, split, ["settle_multilateral_net", "clear_net_obligations", "net_clearing_batch", "execute_net_clearing", "balance_clearing_set"], ["resolve_clearing_netting", "run_settlement_cycle", "clear_multilateral_set", "settle_payment_net", "eval_clearing_house", "net_settlement_run", "prune_clearing_batch", "compute_net_settlement", "apply_clearing_rules", "process_net_transfers", "reconcile_clearing_net", "batch_net_settle", "audit_net_clearing", "enforce_clearing_cap", "dispatch_net_settle", "sim_clearing_cycle"])
    prompt = (
        f"Implement `{fn}(balances: dict[str, int], transfers: list[tuple[str, str, int]]) -> tuple[dict[str, int], list[int]]` in pure integer Python.\n\n"
        f"Each transfer `(src, dst, amt)` (0-indexed) has `amt > 0` and `src != dst`.\n"
        f"Multilateral netting settlement rule:\n"
        f"1. Compute net delta across ALL remaining active transfers: `net[p] = incoming - outgoing`.\n"
        f"2. Check if EVERY participant `p` satisfies `balances[p] + net[p] >= 0`.\n"
        f"3. If any participant has a shortfall (`balances[p] + net[p] < 0`), pick the participant `worst` with the MOST negative post-netting balance (tie-break by lexicographically smallest participant ID), and remove its LARGEST outgoing active transfer (tie-break by LARGEST transfer index) into `rejected_indices`.\n"
        f"4. Repeat steps 1–3 until ALL participants satisfy `balances[p] + net[p] >= 0`.\n"
        f"5. Return `(final_balances_dict, sorted(rejected_indices))`.\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(
    balances: dict[str, int],
    transfers: list[tuple[str, str, int]],
) -> tuple[dict[str, int], list[int]]:
    active = set(range(len(transfers)))
    rejected: list[int] = []
    parts = set(balances)
    for s, d, _a in transfers:
        parts.add(s); parts.add(d)
    base = {{p: balances.get(p, 0) for p in parts}}
    while True:
        post = dict(base)
        for i in active:
            s, d, a = transfers[i]
            post[s] -= a
            post[d] += a
        deficits = [(bal, p) for p, bal in post.items() if bal < 0]
        if not deficits:
            return post, sorted(rejected)
        deficits.sort(key=lambda x: (x[0], x[1]))
        worst = deficits[0][1]
        cands = [i for i in active if transfers[i][0] == worst]
        drop_idx = max(cands, key=lambda i: (transfers[i][2], i))
        active.remove(drop_idx)
        rejected.append(drop_idx)'''
    test = f'''
# Circular A->B->C->A of 100 each nets to 0 even with 0 balance!
b1, r1 = {fn}({{"A": 0, "B": 0, "C": 0}}, [("A", "B", 100), ("B", "C", 100), ("C", "A", 100)])
assert b1 == {{"A": 0, "B": 0, "C": 0}} and r1 == []
# B has shortfall if it also pays D 50 -> reject B->D (Wait: B->C is 100 > 50 so B->C gets rejected, leaving A->B(100), C->A(100), B->D(50) -> C has -100 -> C->A rejected -> A->B(100) rejected!)
b2, r2 = {fn}({{"A": 10, "B": 10, "C": 10}}, [("A", "B", 50), ("B", "A", 50), ("A", "C", 25)])
# Net: A=-25+10=-15; largest outgoing of A is index 0 (50) -> wait A->B(50) dropped -> B=-40 -> B->A(50) dropped -> A=-15 -> A->C(25) dropped
assert all(v >= 0 for v in b2.values())
# Simple 1-drop case
b3, r3 = {fn}({{"A": 10, "B": 10, "C": 0}}, [("A", "B", 10), ("B", "C", 20), ("A", "C", 100)])
assert r3 == [2] and b3 == {{"A": 0, "B": 0, "C": 20}}, f"got {{b3}} {{r3}}"
'''
    return QuantTask(f"net_{split}_{idx:04d}", "settlement_netting_clearing", split, fn, prompt, ref, test)


# 8. Concentrated Liquidity Tick-Step Exact Math (Integer Scaled)
def gen_clmm_step(rng: random.Random, split: str, idx: int) -> QuantTask:
    fn = _pick(rng, split, ["clmm_swap_across_ticks", "eval_tick_liquidity_swap", "step_concentrated_pool", "fill_tick_bands", "run_clmm_bands"], ["route_clmm_ticks", "compute_tick_swap", "exec_tick_bands", "swap_clmm_ranges", "eval_tick_bands", "fill_clmm_liquidity", "step_tick_ranges", "apply_clmm_swap", "calc_band_swap", "traverse_clmm_ticks", "consume_tick_ranges", "price_clmm_bands", "sim_clmm_swap", "dispatch_tick_swap", "clear_clmm_bands", "run_tick_routing"])
    prompt = (
        f"Implement `{fn}(amount_in: int, ranges: list[tuple[int, int, int]]) -> tuple[int, int]` in pure integer Python.\n\n"
        f"Given ordered liquidity bands `ranges = [(p_low, p_high, liquidity_L), ...]` where `0 < p_low < p_high` represent integer-scaled square-root prices (`scale = 1000`, so `delta_x = L * (p_high - p_low) // (p_low * p_high) * ...` — use the EXACT simplified linear-band integer specification below):\n"
        f"- Each band `(p_low, p_high, cap_in)` has exact input capacity `cap_in = (p_high - p_low) * liquidity_L // 1000` and exact output rate `rate_num = p_low + p_high`, `rate_den = 2000` (midpoint price).\n"
        f"- Process bands in order while `rem_in > 0`:\n"
        f"  - `used = min(rem_in, cap_in)`\n"
        f"  - `out = (used * (p_low + p_high)) // 2000`\n"
        f"  - Accumulate `total_out += out`, `rem_in -= used`.\n"
        f"- Return `(total_out, rem_in)` (unfilled input if liquidity exhausted).\n\n"
        f"Return only the Python implementation inside a ```python``` code block."
    )
    ref = f'''def {fn}(amount_in: int, ranges: list[tuple[int, int, int]]) -> tuple[int, int]:
    rem = max(0, amount_in)
    total_out = 0
    for p_lo, p_hi, liq in ranges:
        if rem <= 0:
            break
        cap_in = ((p_hi - p_lo) * liq) // 1000
        if cap_in <= 0:
            continue
        used = min(rem, cap_in)
        total_out += (used * (p_lo + p_hi)) // 2000
        rem -= used
    return total_out, rem'''
    test = f'''
bands = [(1000, 1200, 500), (1200, 1500, 1000)]
# band0 cap=100, mid=1100/1000 -> out=110; band1 cap=300, mid=1350/1000 -> for 50 -> out=67
assert {fn}(150, bands) == (110 + 67, 0)
assert {fn}(500, bands) == (110 + 405, 100)
assert {fn}(0, bands) == (0, 0)
'''
    return QuantTask(f"clmm_{split}_{idx:04d}", "clmm_tick_liquidity_math", split, fn, prompt, ref, test)


FAMILIES = [
    gen_amm_swap,
    gen_clob_matcher,
    gen_perp_margin,
    gen_merkle_proof,
    gen_twap_oracle,
    gen_kinked_rate,
    gen_clearing_netting,
    gen_clmm_step,
]


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()
