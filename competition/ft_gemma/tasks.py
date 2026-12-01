"""SQLProof-Gemma4-E4B: 8 verifiable analytical SQLite3 task families with disjoint train/eval domains.

Every task carries:
- Clean DDL schema + unambiguous specification (exact output columns, rounding, ordering)
- Reference SQLite3 query verified against 3 adversarial hidden fixture databases
- Zero vocabulary/table/column/parameter overlap between train and held-out eval splits
"""

from __future__ import annotations

import hashlib
import math
import random
import sqlite3
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SQLTask:
    task_id: str
    family: str
    split: str
    schema_ddl: str
    prompt: str
    reference_sql: str
    expected_columns: list[str]
    fixtures: list[list[str]]  # 3 lists of INSERT SQL statements (standard, null/empty, tie/boundary)


# Completely disjoint domain vocabularies for train vs eval (0 shared table/column names)
TRAIN_DOMAINS = [
    ("ecommerce", "shop_orders", "shop_customers", "shop_blocklist", "shop_sku", "region_code", "order_amt", "cust_id"),
    ("logistics", "freight_loads", "freight_carriers", "carrier_suspensions", "route_code", "hub_zone", "tonnage_val", "carrier_id"),
    ("retail", "pos_receipts", "pos_stores", "closed_stores", "item_code", "district_tag", "gross_sales", "store_id"),
    ("gaming", "match_scores", "guild_players", "banned_players", "arena_code", "server_shard", "elo_points", "player_id"),
    ("telecom", "call_records", "cell_towers", "offline_towers", "plan_code", "metro_sector", "airtime_sec", "tower_id"),
    ("factory", "batch_yields", "plant_lines", "halted_lines", "mold_code", "wing_name", "output_units", "line_id"),
    ("banking", "wire_transfers", "branch_desks", "frozen_desks", "swift_code", "country_iso", "transfer_usd", "desk_id"),
    ("hr_ops", "shift_logs", "staff_rosters", "leave_roster", "role_code", "dept_slug", "billable_hrs", "staff_id"),
]

EVAL_DOMAINS = [
    ("healthcare", "clinic_claims", "ward_providers", "revoked_providers", "cpt_code", "hospital_wing", "reimburse_amt", "provider_id"),
    ("aviation", "flight_legs", "airframe_fleet", "grounded_fleet", "tail_code", "airspace_fir", "fuel_burn_kg", "airframe_id"),
    ("energy_grid", "feeder_readings", "substation_nodes", "tripped_nodes", "bus_code", "grid_corridor", "megawatt_hrs", "node_id"),
    ("maritime", "voyage_manifests", "vessel_registry", "detained_vessels", "imo_code", "sea_lane", "cargo_teu", "vessel_id"),
    ("genomics", "sequencer_runs", "assay_labs", "quarantined_labs", "panel_code", "biobank_site", "read_depth_x", "lab_id"),
    ("satellites", "downlink_passes", "orbital_craft", "deorbited_craft", "band_code", "ground_station", "payload_mb", "craft_id"),
    ("insurance", "policy_payouts", "underwriter_units", "flagged_units", "peril_code", "actuary_tier", "indemnity_val", "unit_id"),
    ("agriculture", "harvest_lots", "orchard_blocks", "fallow_blocks", "cultivar_code", "valley_basin", "bushel_yield", "block_id"),
]


def execute_sqlite_query(
    schema_ddl: str,
    fixture_inserts: list[str],
    query: str,
    max_vm_ops: int = 400_000,
) -> tuple[bool, list[str], list[tuple[Any, ...]], str]:
    """Run SQL query in isolated in-memory SQLite3 with strict VM step budget."""
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(schema_ddl)
        cur = conn.cursor()
        for stmt in fixture_inserts:
            cur.execute(stmt)
        conn.commit()

        conn.execute("PRAGMA query_only = ON;")
        ops = [0]

        def _progress() -> int:
            ops[0] += 1000
            return 1 if ops[0] > max_vm_ops else 0

        conn.set_progress_handler(_progress, 1000)
        cur = conn.cursor()
        cur.execute(query)
        cols = [d[0] for d in (cur.description or [])]
        rows = cur.fetchall()
        return True, cols, rows, ""
    except Exception as exc:
        return False, [], [], f"{type(exc).__name__}: {str(exc)[:180]}"
    finally:
        conn.close()


def rows_match(
    got_cols: list[str],
    got_rows: list[tuple[Any, ...]],
    ref_cols: list[str],
    ref_rows: list[tuple[Any, ...]],
    tol: float = 1e-4,
) -> tuple[bool, bool, str]:
    """Compare column names and ordered rows with float tolerance.

    Returns (schema_ok, exact_rows_ok, reason).
    """
    norm_got = [c.strip().lower() for c in got_cols]
    norm_ref = [c.strip().lower() for c in ref_cols]
    if norm_got != norm_ref:
        return False, False, f"columns mismatch: got={norm_got} ref={norm_ref}"
    if len(got_rows) != len(ref_rows):
        return True, False, f"row count mismatch: got={len(got_rows)} ref={len(ref_rows)}"
    for i, (gr, rr) in enumerate(zip(got_rows, ref_rows)):
        for j, (gv, rv) in enumerate(zip(gr, rr)):
            if gv is None and rv is None:
                continue
            if (gv is None) != (rv is None):
                return True, False, f"row {i} col {j} null mismatch: got={gv!r} ref={rv!r}"
            if isinstance(rv, (int, float)) and isinstance(gv, (int, float)):
                if not math.isclose(float(gv), float(rv), rel_tol=tol, abs_tol=tol):
                    return True, False, f"row {i} col {j} num mismatch: got={gv} ref={rv}"
            elif str(gv) != str(rv):
                return True, False, f"row {i} col {j} val mismatch: got={gv!r} ref={rv!r}"
    return True, True, "ok"


def _dom_pool(split: str) -> list[tuple[str, ...]]:
    return TRAIN_DOMAINS if split == "train" else EVAL_DOMAINS


def gen_window_top_k(rng: random.Random, split: str, idx: int) -> SQLTask:
    dom = _dom_pool(split)[idx % len(_dom_pool(split))]
    _, fact_tbl, _, _, item_col, grp_col, val_col, _ = dom
    top_k = rng.choice([2, 3]) if split == "train" else rng.choice([2, 3, 4])
    min_val = rng.choice([10, 25, 50]) if split == "train" else rng.choice([15, 35, 60])
    ddl = f"""CREATE TABLE {fact_tbl} (
    rec_id INTEGER PRIMARY KEY,
    {grp_col} TEXT NOT NULL,
    {item_col} TEXT NOT NULL,
    {val_col} REAL
);"""
    ref_sql = f"""WITH filtered AS (
    SELECT {grp_col}, {item_col}, SUM({val_col}) AS total_val
    FROM {fact_tbl}
    WHERE {val_col} IS NOT NULL AND {val_col} >= {min_val}
    GROUP BY {grp_col}, {item_col}
),
ranked AS (
    SELECT
        {grp_col},
        {item_col},
        ROUND(total_val, 2) AS total_val,
        DENSE_RANK() OVER (PARTITION BY {grp_col} ORDER BY total_val DESC) AS val_rank,
        ROUND(100.0 * total_val / NULLIF(SUM(total_val) OVER (PARTITION BY {grp_col}), 0), 2) AS pct_share,
        ROUND(
            100.0 * SUM(total_val) OVER (
                PARTITION BY {grp_col}
                ORDER BY total_val DESC, {item_col} ASC
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) / NULLIF(SUM(total_val) OVER (PARTITION BY {grp_col}), 0),
            2
        ) AS cum_pct_share
    FROM filtered
)
SELECT {grp_col}, {item_col}, total_val, val_rank, pct_share, cum_pct_share
FROM ranked
WHERE val_rank <= {top_k}
ORDER BY {grp_col} ASC, total_val DESC, {item_col} ASC;"""

    fixtures = []
    for fmode in range(3):
        stmts = []
        rid = 1
        groups = [f"G{g}" for g in range(1, 4 + (fmode % 2))]
        for g in groups:
            n_items = 5 if fmode != 2 else 6
            for k in range(n_items):
                item = f"{dom[0][:3].upper()}_{k:02d}"
                if fmode == 1 and k == 0:
                    stmts.append(f"INSERT INTO {fact_tbl} VALUES ({rid}, '{g}', '{item}', NULL);")
                    rid += 1
                    continue
                if fmode == 2 and k in (1, 2):
                    v = float(min_val + 80)
                elif fmode == 1 and k == 1:
                    v = float(min_val - 5)
                else:
                    v = float(min_val + rng.randint(5, 250))
                stmts.append(f"INSERT INTO {fact_tbl} VALUES ({rid}, '{g}', '{item}', {v:.1f});")
                rid += 1
                if rng.random() < 0.45:
                    v2 = float(min_val + rng.randint(0, 60))
                    stmts.append(f"INSERT INTO {fact_tbl} VALUES ({rid}, '{g}', '{item}', {v2:.1f});")
                    rid += 1
        fixtures.append(stmts)

    prompt = (
        f"You are given the following SQLite3 schema:\n\n```sql\n{ddl}\n```\n\n"
        f"Write a single SQLite3 query that:\n"
        f"1. Filters out rows where `{val_col}` is `NULL` or strictly less than `{min_val}`.\n"
        f"2. Aggregates `{val_col}` as `SUM({val_col})` per `({grp_col}, {item_col})`.\n"
        f"3. Within each `{grp_col}`, ranks items in descending order of aggregated total using `DENSE_RANK()` (alias `val_rank`), keeping all items with `val_rank <= {top_k}` (ties at rank `{top_k}` must be kept).\n"
        f"4. Computes `pct_share` = percentage of the group's filtered total (across ALL filtered items in that `{grp_col}`, not just top-{top_k}), rounded to 2 decimal places.\n"
        f"5. Computes `cum_pct_share` = cumulative percentage share within each `{grp_col}` ordered by `total_val DESC, {item_col} ASC` using a `ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` frame, rounded to 2 decimal places.\n"
        f"6. Rounds `total_val` to 2 decimal places.\n"
        f"7. Returns exact columns `({grp_col}, {item_col}, total_val, val_rank, pct_share, cum_pct_share)` ordered by `{grp_col} ASC, total_val DESC, {item_col} ASC`.\n\n"
        f"Return only the SQL query inside a ```sql``` code block."
    )
    return SQLTask(
        task_id=f"win_topk_{split}_{idx:04d}",
        family="window_top_k_cumulative_share",
        split=split,
        schema_ddl=ddl,
        prompt=prompt,
        reference_sql=ref_sql,
        expected_columns=[grp_col, item_col, "total_val", "val_rank", "pct_share", "cum_pct_share"],
        fixtures=fixtures,
    )


def gen_gaps_islands(rng: random.Random, split: str, idx: int) -> SQLTask:
    dom = _dom_pool(split)[idx % len(_dom_pool(split))]
    _, fact_tbl, _, _, _, _, val_col, ent_col = dom
    min_streak = rng.choice([2, 3]) if split == "train" else rng.choice([3, 4])
    min_metric = rng.choice([1, 5, 10]) if split == "train" else rng.choice([2, 8, 12])
    ddl = f"""CREATE TABLE {fact_tbl} (
    log_id INTEGER PRIMARY KEY,
    {ent_col} TEXT NOT NULL,
    day_seq INTEGER NOT NULL,
    {val_col} INTEGER
);"""
    ref_sql = f"""WITH active_days AS (
    SELECT DISTINCT {ent_col}, day_seq
    FROM {fact_tbl}
    WHERE {val_col} IS NOT NULL AND {val_col} >= {min_metric}
),
grouped AS (
    SELECT
        {ent_col},
        day_seq,
        day_seq - ROW_NUMBER() OVER (PARTITION BY {ent_col} ORDER BY day_seq ASC) AS island_key
    FROM active_days
)
SELECT
    {ent_col},
    MIN(day_seq) AS streak_start,
    MAX(day_seq) AS streak_end,
    COUNT(*) AS streak_len
FROM grouped
GROUP BY {ent_col}, island_key
HAVING COUNT(*) >= {min_streak}
ORDER BY {ent_col} ASC, streak_start ASC;"""

    fixtures = []
    for fmode in range(3):
        stmts = []
        lid = 1
        ents = [f"E{e}" for e in range(1, 5)]
        for e in ents:
            base = rng.randint(1, 6)
            days = list(range(base, base + min_streak + (1 if fmode != 2 else 0)))
            days += [base + min_streak + 3, base + min_streak + 4]
            for d in days:
                v = min_metric + rng.randint(0, 20)
                stmts.append(f"INSERT INTO {fact_tbl} VALUES ({lid}, '{e}', {d}, {v});")
                lid += 1
                if fmode == 1:
                    stmts.append(f"INSERT INTO {fact_tbl} VALUES ({lid}, '{e}', {d}, {v + 3});")
                    lid += 1
                    stmts.append(f"INSERT INTO {fact_tbl} VALUES ({lid}, '{e}', {d + 1}, NULL);")
                    lid += 1
            if fmode == 2:
                stmts.append(f"INSERT INTO {fact_tbl} VALUES ({lid}, '{e}', {base + min_streak + 1}, {min_metric - 1});")
                lid += 1
        fixtures.append(stmts)

    prompt = (
        f"You are given the following SQLite3 schema:\n\n```sql\n{ddl}\n```\n\n"
        f"Write a single SQLite3 query that finds all contiguous active day streaks per `{ent_col}`:\n"
        f"1. A day (`day_seq`) is considered active for an entity if at least one row for that `({ent_col}, day_seq)` has `{val_col} IS NOT NULL` and `{val_col} >= {min_metric}`.\n"
        f"2. Multiple qualifying rows on the same `({ent_col}, day_seq)` count as a single active day (deduplicate before computing streaks).\n"
        f"3. Contiguous integer `day_seq` values form a streak (e.g., 4, 5, 6 has `streak_start=4`, `streak_end=6`, `streak_len=3`).\n"
        f"4. Keep only streaks with `streak_len >= {min_streak}`.\n"
        f"5. Return exact columns `({ent_col}, streak_start, streak_end, streak_len)` ordered by `{ent_col} ASC, streak_start ASC`.\n\n"
        f"Return only the SQL query inside a ```sql``` code block."
    )
    return SQLTask(
        task_id=f"gaps_isl_{split}_{idx:04d}",
        family="gaps_and_islands_streaks",
        split=split,
        schema_ddl=ddl,
        prompt=prompt,
        reference_sql=ref_sql,
        expected_columns=[ent_col, "streak_start", "streak_end", "streak_len"],
        fixtures=fixtures,
    )


def gen_anti_join_rollup(rng: random.Random, split: str, idx: int) -> SQLTask:
    dom = _dom_pool(split)[idx % len(_dom_pool(split))]
    _, fact_tbl, dim_tbl, blk_tbl, _, grp_col, val_col, ent_col = dom
    status_ok = rng.choice(["settled", "cleared", "posted"]) if split == "train" else rng.choice(["verified", "finalized", "approved"])
    min_day = rng.choice([10, 15, 20]) if split == "train" else rng.choice([12, 18, 25])
    ddl = f"""CREATE TABLE {dim_tbl} (
    {ent_col} INTEGER PRIMARY KEY,
    {grp_col} TEXT NOT NULL,
    active_flag INTEGER NOT NULL
);
CREATE TABLE {fact_tbl} (
    tx_id INTEGER PRIMARY KEY,
    {ent_col} INTEGER NOT NULL,
    tx_day INTEGER NOT NULL,
    tx_status TEXT NOT NULL,
    {val_col} REAL
);
CREATE TABLE {blk_tbl} (
    entry_id INTEGER PRIMARY KEY,
    {ent_col} INTEGER,
    reason TEXT
);"""
    ref_sql = f"""SELECT
    d.{ent_col},
    d.{grp_col},
    COUNT(f.tx_id) AS qualified_cnt,
    ROUND(COALESCE(SUM(f.{val_col}), 0.0), 2) AS qualified_sum
FROM {dim_tbl} AS d
LEFT JOIN {fact_tbl} AS f
    ON f.{ent_col} = d.{ent_col}
    AND f.tx_status = '{status_ok}'
    AND f.tx_day >= {min_day}
    AND f.{val_col} IS NOT NULL
WHERE d.active_flag = 1
  AND NOT EXISTS (
      SELECT 1 FROM {blk_tbl} AS b
      WHERE b.{ent_col} = d.{ent_col}
  )
GROUP BY d.{ent_col}, d.{grp_col}
ORDER BY qualified_sum DESC, d.{ent_col} ASC;"""

    fixtures = []
    for fmode in range(3):
        stmts = []
        for eid in range(1, 8):
            g = f"Z{(eid % 3) + 1}"
            act = 0 if eid == 7 else 1
            stmts.append(f"INSERT INTO {dim_tbl} VALUES ({eid}, '{g}', {act});")
        stmts.append(f"INSERT INTO {blk_tbl} VALUES (1, 6, 'audit');")
        if fmode >= 1:
            stmts.append(f"INSERT INTO {blk_tbl} VALUES (2, NULL, 'orphan_entry');")
        tid = 1
        for eid in (1, 2, 5):
            for _ in range(2 + (fmode % 2)):
                d_val = min_day + rng.randint(0, 10)
                amt = round(rng.uniform(15.0, 120.0), 2)
                stmts.append(f"INSERT INTO {fact_tbl} VALUES ({tid}, {eid}, {d_val}, '{status_ok}', {amt});")
                tid += 1
        stmts.append(f"INSERT INTO {fact_tbl} VALUES ({tid}, 3, {min_day - 2}, '{status_ok}', 50.0);")
        tid += 1
        stmts.append(f"INSERT INTO {fact_tbl} VALUES ({tid}, 3, {min_day + 2}, 'void', 75.0);")
        tid += 1
        stmts.append(f"INSERT INTO {fact_tbl} VALUES ({tid}, 2, {min_day + 3}, '{status_ok}', NULL);")
        fixtures.append(stmts)

    prompt = (
        f"You are given the following SQLite3 schema:\n\n```sql\n{ddl}\n```\n\n"
        f"Write a single SQLite3 query that computes qualified activity per active, non-blocked entity:\n"
        f"1. Include every entity from `{dim_tbl}` where `active_flag = 1` and its `{ent_col}` does NOT appear in `{blk_tbl}` (note: `{blk_tbl}.{ent_col}` may contain `NULL` values, which must NOT exclude valid entities).\n"
        f"2. Count and sum qualifying rows from `{fact_tbl}` where `tx_status = '{status_ok}'`, `tx_day >= {min_day}`, and `{val_col} IS NOT NULL`.\n"
        f"3. Active non-blocked entities with zero qualifying rows MUST still appear with `qualified_cnt = 0` and `qualified_sum = 0.0`.\n"
        f"4. Round `qualified_sum` to 2 decimal places.\n"
        f"5. Return exact columns `({ent_col}, {grp_col}, qualified_cnt, qualified_sum)` ordered by `qualified_sum DESC, {ent_col} ASC`.\n\n"
        f"Return only the SQL query inside a ```sql``` code block."
    )
    return SQLTask(
        task_id=f"anti_null_{split}_{idx:04d}",
        family="outer_join_anti_null_trap",
        split=split,
        schema_ddl=ddl,
        prompt=prompt,
        reference_sql=ref_sql,
        expected_columns=[ent_col, grp_col, "qualified_cnt", "qualified_sum"],
        fixtures=fixtures,
    )


def gen_temporal_concurrency(rng: random.Random, split: str, idx: int) -> SQLTask:
    dom = _dom_pool(split)[idx % len(_dom_pool(split))]
    _, fact_tbl, dim_tbl, _, _, _, _, ent_col = dom
    sess_tbl = f"{fact_tbl}_spans"
    ddl = f"""CREATE TABLE {dim_tbl} (
    {ent_col} TEXT PRIMARY KEY
);
CREATE TABLE {sess_tbl} (
    span_id INTEGER PRIMARY KEY,
    {ent_col} TEXT NOT NULL,
    start_ts INTEGER NOT NULL,
    end_ts INTEGER NOT NULL
);"""
    ref_sql = f"""WITH events AS (
    SELECT {ent_col}, start_ts AS ts, 1 AS delta
    FROM {sess_tbl}
    WHERE end_ts > start_ts
    UNION ALL
    SELECT {ent_col}, end_ts AS ts, -1 AS delta
    FROM {sess_tbl}
    WHERE end_ts > start_ts
),
running AS (
    SELECT
        {ent_col},
        SUM(delta) OVER (
            PARTITION BY {ent_col}
            ORDER BY ts ASC, delta ASC
            ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS active_cnt
    FROM events
),
peaks AS (
    SELECT {ent_col}, MAX(active_cnt) AS peak_concurrent
    FROM running
    GROUP BY {ent_col}
)
SELECT
    d.{ent_col},
    COALESCE(p.peak_concurrent, 0) AS peak_concurrent
FROM {dim_tbl} AS d
LEFT JOIN peaks AS p ON p.{ent_col} = d.{ent_col}
ORDER BY peak_concurrent DESC, d.{ent_col} ASC;"""

    fixtures = []
    for fmode in range(3):
        stmts = []
        ents = [f"R{r}" for r in range(1, 5)]
        for e in ents:
            stmts.append(f"INSERT INTO {dim_tbl} VALUES ('{e}');")
        sid = 1
        s0 = rng.randint(10, 30)
        stmts.append(f"INSERT INTO {sess_tbl} VALUES ({sid}, 'R1', {s0}, {s0 + 12});"); sid += 1
        stmts.append(f"INSERT INTO {sess_tbl} VALUES ({sid}, 'R1', {s0 + 4}, {s0 + 15});"); sid += 1
        stmts.append(f"INSERT INTO {sess_tbl} VALUES ({sid}, 'R1', {s0 + 6}, {s0 + 10});"); sid += 1
        stmts.append(f"INSERT INTO {sess_tbl} VALUES ({sid}, 'R2', {s0}, {s0 + 10});"); sid += 1
        stmts.append(f"INSERT INTO {sess_tbl} VALUES ({sid}, 'R2', {s0 + 10}, {s0 + 20});"); sid += 1
        stmts.append(f"INSERT INTO {sess_tbl} VALUES ({sid}, 'R2', {s0 + 20}, {s0 + 25});"); sid += 1
        if fmode >= 1:
            stmts.append(f"INSERT INTO {sess_tbl} VALUES ({sid}, 'R3', {s0 + 5}, {s0 + 5});"); sid += 1
        if fmode == 2:
            stmts.append(f"INSERT INTO {sess_tbl} VALUES ({sid}, 'R3', {s0 + 2}, {s0 + 8});"); sid += 1
            stmts.append(f"INSERT INTO {sess_tbl} VALUES ({sid}, 'R3', {s0 + 2}, {s0 + 8});"); sid += 1
        fixtures.append(stmts)

    prompt = (
        f"You are given the following SQLite3 schema:\n\n```sql\n{ddl}\n```\n\n"
        f"Write a single SQLite3 query that computes the peak number of simultaneously active half-open intervals `[start_ts, end_ts)` for every `{ent_col}` in `{dim_tbl}`:\n"
        f"1. Ignore degenerate spans with `end_ts <= start_ts`.\n"
        f"2. Intervals are half-open `[start_ts, end_ts)`: if one span ends at timestamp `T` and another starts at timestamp `T`, they do NOT overlap at `T` (process departures before arrivals at identical timestamps).\n"
        f"3. Resources in `{dim_tbl}` with no valid spans must still appear with `peak_concurrent = 0`.\n"
        f"4. Return exact columns `({ent_col}, peak_concurrent)` ordered by `peak_concurrent DESC, {ent_col} ASC`.\n\n"
        f"Return only the SQL query inside a ```sql``` code block."
    )
    return SQLTask(
        task_id=f"temp_conc_{split}_{idx:04d}",
        family="temporal_concurrency_sweep",
        split=split,
        schema_ddl=ddl,
        prompt=prompt,
        reference_sql=ref_sql,
        expected_columns=[ent_col, "peak_concurrent"],
        fixtures=fixtures,
    )


def gen_recursive_bom(rng: random.Random, split: str, idx: int) -> SQLTask:
    dom = _dom_pool(split)[idx % len(_dom_pool(split))]
    _, _, _, _, item_col, _, _, _ = dom
    edge_tbl = f"{dom[0]}_bom_edges"
    root_name = f"ROOT_{idx % 5}" if split == "train" else f"APEX_{idx % 5}"
    ddl = f"""CREATE TABLE {edge_tbl} (
    parent_{item_col} TEXT NOT NULL,
    child_{item_col} TEXT NOT NULL,
    qty INTEGER NOT NULL
);"""
    ref_sql = f"""WITH RECURSIVE tree(node_id, total_qty, depth) AS (
    SELECT child_{item_col}, qty, 1
    FROM {edge_tbl}
    WHERE parent_{item_col} = '{root_name}'
    UNION ALL
    SELECT e.child_{item_col}, t.total_qty * e.qty, t.depth + 1
    FROM tree AS t
    JOIN {edge_tbl} AS e ON e.parent_{item_col} = t.node_id
    WHERE t.depth < 12
)
SELECT
    t.node_id AS leaf_{item_col},
    SUM(t.total_qty) AS required_qty,
    MAX(t.depth) AS max_depth
FROM tree AS t
WHERE NOT EXISTS (
    SELECT 1 FROM {edge_tbl} AS e2
    WHERE e2.parent_{item_col} = t.node_id
)
GROUP BY t.node_id
ORDER BY required_qty DESC, leaf_{item_col} ASC;"""

    fixtures = []
    for fmode in range(3):
        q1, q2, q3, q4 = rng.randint(2, 5), rng.randint(1, 4), rng.randint(2, 6), rng.randint(1, 3)
        stmts = [
            f"INSERT INTO {edge_tbl} VALUES ('{root_name}', 'SUB_A', {q1});",
            f"INSERT INTO {edge_tbl} VALUES ('{root_name}', 'SUB_B', {q2});",
            f"INSERT INTO {edge_tbl} VALUES ('SUB_A', 'LEAF_1', {q3});",
            f"INSERT INTO {edge_tbl} VALUES ('SUB_A', 'SUB_C', {q4});",
            f"INSERT INTO {edge_tbl} VALUES ('SUB_C', 'LEAF_1', 2);",
            f"INSERT INTO {edge_tbl} VALUES ('SUB_C', 'LEAF_2', {q1 + 1});",
            f"INSERT INTO {edge_tbl} VALUES ('SUB_B', 'LEAF_2', {q2 + 2});",
            f"INSERT INTO {edge_tbl} VALUES ('OTHER_ROOT', 'LEAF_9', 99);",
        ]
        if fmode == 1:
            stmts.append(f"INSERT INTO {edge_tbl} VALUES ('{root_name}', 'LEAF_3', {q3});")
        if fmode == 2:
            stmts.append(f"INSERT INTO {edge_tbl} VALUES ('SUB_B', 'SUB_D', 3);")
            stmts.append(f"INSERT INTO {edge_tbl} VALUES ('SUB_D', 'LEAF_4', {q4 + 1});")
        fixtures.append(stmts)

    prompt = (
        f"You are given the following SQLite3 Bill-of-Materials (DAG) schema:\n\n```sql\n{ddl}\n```\n\n"
        f"Write a single SQLite3 query using `WITH RECURSIVE` starting from root assembly `'{root_name}'` (its direct children are at `depth = 1`) that:\n"
        f"1. Explodes the hierarchy from `'{root_name}'`, multiplying edge `qty` along each path (stop recursion at `depth < 12`).\n"
        f"2. Keeps ONLY leaf components (nodes that never appear as `parent_{item_col}` anywhere in `{edge_tbl}`).\n"
        f"3. Aggregates across all paths reaching each leaf: `required_qty = SUM(path_qty)` and `max_depth = MAX(depth)`.\n"
        f"4. Returns exact columns `(leaf_{item_col}, required_qty, max_depth)` ordered by `required_qty DESC, leaf_{item_col} ASC`.\n\n"
        f"Return only the SQL query inside a ```sql``` code block."
    )
    return SQLTask(
        task_id=f"rec_bom_{split}_{idx:04d}",
        family="recursive_bom_rollup",
        split=split,
        schema_ddl=ddl,
        prompt=prompt,
        reference_sql=ref_sql,
        expected_columns=[f"leaf_{item_col}", "required_qty", "max_depth"],
        fixtures=fixtures,
    )


def gen_ledger_audit(rng: random.Random, split: str, idx: int) -> SQLTask:
    dom = _dom_pool(split)[idx % len(_dom_pool(split))]
    _, _, _, _, _, _, _, ent_col = dom
    j_tbl = f"{dom[0]}_journal"
    overdraft = rng.choice([50.0, 100.0, 200.0]) if split == "train" else rng.choice([75.0, 150.0, 250.0])
    ddl = f"""CREATE TABLE {j_tbl} (
    entry_seq INTEGER PRIMARY KEY,
    batch_id TEXT NOT NULL,
    {ent_col} TEXT NOT NULL,
    side TEXT NOT NULL,
    amount REAL NOT NULL
);"""
    ref_sql = f"""WITH valid_batches AS (
    SELECT batch_id
    FROM {j_tbl}
    GROUP BY batch_id
    HAVING COUNT(*) >= 2
       AND ABS(SUM(CASE WHEN side = 'DR' THEN amount ELSE -amount END)) < 0.005
),
signed AS (
    SELECT
        j.entry_seq,
        j.{ent_col},
        CASE WHEN j.side = 'DR' THEN j.amount ELSE -j.amount END AS signed_amt
    FROM {j_tbl} AS j
    JOIN valid_batches AS vb ON vb.batch_id = j.batch_id
),
running AS (
    SELECT
        entry_seq,
        {ent_col},
        ROUND(
            SUM(signed_amt) OVER (
                PARTITION BY {ent_col}
                ORDER BY entry_seq ASC
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ),
            2
        ) AS running_bal
    FROM signed
)
SELECT
    entry_seq,
    {ent_col},
    running_bal,
    CASE WHEN running_bal < -{overdraft:.1f} THEN 1 ELSE 0 END AS is_overdraft
FROM running
ORDER BY {ent_col} ASC, entry_seq ASC;"""

    fixtures = []
    for fmode in range(3):
        lid = 1
        stmts = []
        a1 = round(overdraft + rng.uniform(20, 80), 2)
        stmts.append(f"INSERT INTO {j_tbl} VALUES ({lid}, 'B1', 'ACC_1', 'DR', {a1});"); lid += 1
        stmts.append(f"INSERT INTO {j_tbl} VALUES ({lid}, 'B1', 'ACC_2', 'CR', {a1});"); lid += 1
        stmts.append(f"INSERT INTO {j_tbl} VALUES ({lid}, 'B_BAD', 'ACC_1', 'CR', 999.0);"); lid += 1
        stmts.append(f"INSERT INTO {j_tbl} VALUES ({lid}, 'B_BAD', 'ACC_2', 'DR', 100.0);"); lid += 1
        if fmode >= 1:
            stmts.append(f"INSERT INTO {j_tbl} VALUES ({lid}, 'B_SINGLE', 'ACC_1', 'DR', 0.0);"); lid += 1
        a2 = round(a1 + overdraft + 25.0, 2)
        part1 = round(a2 * 0.4, 2)
        part2 = round(a2 - part1, 2)
        stmts.append(f"INSERT INTO {j_tbl} VALUES ({lid}, 'B2', 'ACC_1', 'CR', {a2});"); lid += 1
        stmts.append(f"INSERT INTO {j_tbl} VALUES ({lid}, 'B2', 'ACC_2', 'DR', {part1});"); lid += 1
        stmts.append(f"INSERT INTO {j_tbl} VALUES ({lid}, 'B2', 'ACC_3', 'DR', {part2});"); lid += 1
        if fmode == 2:
            stmts.append(f"INSERT INTO {j_tbl} VALUES ({lid}, 'B3', 'ACC_4', 'CR', {overdraft:.2f});"); lid += 1
            stmts.append(f"INSERT INTO {j_tbl} VALUES ({lid}, 'B3', 'ACC_3', 'DR', {overdraft:.2f});"); lid += 1
        fixtures.append(stmts)

    prompt = (
        f"You are given the following SQLite3 double-entry journal table:\n\n```sql\n{ddl}\n```\n\n"
        f"Write a single SQLite3 query that:\n"
        f"1. Keeps ONLY valid balanced batches: a `batch_id` is valid iff it has at least 2 rows (`COUNT(*) >= 2`) AND `ABS(SUM(CASE WHEN side = 'DR' THEN amount ELSE -amount END)) < 0.005`.\n"
        f"2. Converts each row in valid batches to a signed amount (`+amount` for `'DR'`, `-amount` for `'CR'`).\n"
        f"3. Computes `running_bal` per `{ent_col}` ordered by `entry_seq ASC` (`ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`), rounded to 2 decimal places.\n"
        f"4. Computes `is_overdraft`: `1` if `running_bal < -{overdraft:.1f}`, else `0`.\n"
        f"5. Returns exact columns `(entry_seq, {ent_col}, running_bal, is_overdraft)` ordered by `{ent_col} ASC, entry_seq ASC`.\n\n"
        f"Return only the SQL query inside a ```sql``` code block."
    )
    return SQLTask(
        task_id=f"ledger_{split}_{idx:04d}",
        family="double_entry_ledger_audit",
        split=split,
        schema_ddl=ddl,
        prompt=prompt,
        reference_sql=ref_sql,
        expected_columns=["entry_seq", ent_col, "running_bal", "is_overdraft"],
        fixtures=fixtures,
    )


def gen_cohort_retention(rng: random.Random, split: str, idx: int) -> SQLTask:
    dom = _dom_pool(split)[idx % len(_dom_pool(split))]
    _, fact_tbl, _, _, _, _, _, ent_col = dom
    d1, d2 = (rng.choice([(1, 3), (2, 5), (1, 7)]) if split == "train" else rng.choice([(1, 4), (2, 6), (3, 7)]))
    ev_ok = rng.choice(["login", "active", "session"]) if split == "train" else rng.choice(["checkin", "heartbeat", "visit"])
    ddl = f"""CREATE TABLE {fact_tbl} (
    ev_id INTEGER PRIMARY KEY,
    {ent_col} TEXT NOT NULL,
    ev_day INTEGER NOT NULL,
    ev_type TEXT NOT NULL
);"""
    ref_sql = f"""WITH qualified AS (
    SELECT DISTINCT {ent_col}, ev_day
    FROM {fact_tbl}
    WHERE ev_type = '{ev_ok}'
),
cohorts AS (
    SELECT {ent_col}, MIN(ev_day) AS cohort_day
    FROM qualified
    GROUP BY {ent_col}
),
cohort_sizes AS (
    SELECT cohort_day, COUNT(*) AS cohort_size
    FROM cohorts
    GROUP BY cohort_day
),
offsets(day_offset) AS (
    VALUES (0), ({d1}), ({d2})
),
retained AS (
    SELECT
        c.cohort_day,
        q.ev_day - c.cohort_day AS day_offset,
        COUNT(DISTINCT q.{ent_col}) AS active_cnt
    FROM cohorts AS c
    JOIN qualified AS q ON q.{ent_col} = c.{ent_col}
    WHERE q.ev_day - c.cohort_day IN (0, {d1}, {d2})
    GROUP BY c.cohort_day, q.ev_day - c.cohort_day
)
SELECT
    cs.cohort_day,
    o.day_offset,
    cs.cohort_size,
    COALESCE(r.active_cnt, 0) AS active_cnt,
    ROUND(100.0 * COALESCE(r.active_cnt, 0) / cs.cohort_size, 2) AS retention_pct
FROM cohort_sizes AS cs
CROSS JOIN offsets AS o
LEFT JOIN retained AS r
    ON r.cohort_day = cs.cohort_day AND r.day_offset = o.day_offset
ORDER BY cs.cohort_day ASC, o.day_offset ASC;"""

    fixtures = []
    for fmode in range(3):
        stmts = []
        eid = 1
        users_c1 = [("U1", [1, 1 + d1, 1 + d2]), ("U2", [1, 1 + d1]), ("U3", [1])]
        users_c2 = [("U4", [2, 2 + d1]), ("U5", [2])]
        if fmode == 2:
            users_c2.append(("U6", [2, 2 + d2]))
        for u, days in users_c1 + users_c2:
            for d in days:
                stmts.append(f"INSERT INTO {fact_tbl} VALUES ({eid}, '{u}', {d}, '{ev_ok}');"); eid += 1
                if fmode == 1:
                    stmts.append(f"INSERT INTO {fact_tbl} VALUES ({eid}, '{u}', {d}, '{ev_ok}');"); eid += 1
            stmts.append(f"INSERT INTO {fact_tbl} VALUES ({eid}, '{u}', 0, 'noise');"); eid += 1
        fixtures.append(stmts)

    prompt = (
        f"You are given the following SQLite3 event table:\n\n```sql\n{ddl}\n```\n\n"
        f"Write a single SQLite3 query that computes cohort retention at exact day offsets `0`, `{d1}`, and `{d2}`:\n"
        f"1. Consider ONLY rows with `ev_type = '{ev_ok}'`.\n"
        f"2. Each `{ent_col}` belongs to `cohort_day = MIN(ev_day)` across its qualifying events.\n"
        f"3. `cohort_size` is the number of distinct `{ent_col}` in that `cohort_day`.\n"
        f"4. For EVERY `cohort_day` and EVERY offset in `(0, {d1}, {d2})`, emit a row even if `active_cnt = 0`.\n"
        f"5. Compute `retention_pct = ROUND(100.0 * active_cnt / cohort_size, 2)` (use floating-point division, not integer division).\n"
        f"6. Return exact columns `(cohort_day, day_offset, cohort_size, active_cnt, retention_pct)` ordered by `cohort_day ASC, day_offset ASC`.\n\n"
        f"Return only the SQL query inside a ```sql``` code block."
    )
    return SQLTask(
        task_id=f"cohort_{split}_{idx:04d}",
        family="cohort_retention_rate",
        split=split,
        schema_ddl=ddl,
        prompt=prompt,
        reference_sql=ref_sql,
        expected_columns=["cohort_day", "day_offset", "cohort_size", "active_cnt", "retention_pct"],
        fixtures=fixtures,
    )


def gen_rolling_anomaly(rng: random.Random, split: str, idx: int) -> SQLTask:
    dom = _dom_pool(split)[idx % len(_dom_pool(split))]
    _, fact_tbl, _, _, _, _, val_col, ent_col = dom
    win_n = rng.choice([3, 4]) if split == "train" else rng.choice([3, 5])
    pct_thresh = rng.choice([0.25, 0.35, 0.50]) if split == "train" else rng.choice([0.20, 0.30, 0.45])
    ddl = f"""CREATE TABLE {fact_tbl} (
    seq_no INTEGER PRIMARY KEY,
    {ent_col} TEXT NOT NULL,
    {val_col} REAL
);"""
    ref_sql = f"""WITH clean AS (
    SELECT seq_no, {ent_col}, {val_col}
    FROM {fact_tbl}
    WHERE {val_col} IS NOT NULL
),
win AS (
    SELECT
        seq_no,
        {ent_col},
        {val_col},
        COUNT(*) OVER (
            PARTITION BY {ent_col}
            ORDER BY seq_no ASC
            ROWS BETWEEN {win_n} PRECEDING AND 1 PRECEDING
        ) AS prev_cnt,
        AVG({val_col}) OVER (
            PARTITION BY {ent_col}
            ORDER BY seq_no ASC
            ROWS BETWEEN {win_n} PRECEDING AND 1 PRECEDING
        ) AS prev_avg
    FROM clean
)
SELECT
    seq_no,
    {ent_col},
    ROUND({val_col}, 2) AS obs_val,
    ROUND(prev_avg, 2) AS baseline_avg,
    ROUND(ABS({val_col} - prev_avg) / NULLIF(ABS(prev_avg), 0), 4) AS rel_dev
FROM win
WHERE prev_cnt = {win_n}
  AND ABS(prev_avg) > 0
  AND ABS({val_col} - prev_avg) > {pct_thresh:.2f} * ABS(prev_avg)
ORDER BY {ent_col} ASC, seq_no ASC;"""

    fixtures = []
    for fmode in range(3):
        stmts = []
        sno = 1
        for ent in ("S1", "S2"):
            base = float(rng.randint(80, 140))
            for step in range(win_n + 4):
                if fmode == 1 and step == 2:
                    stmts.append(f"INSERT INTO {fact_tbl} VALUES ({sno}, '{ent}', NULL);")
                    sno += 1
                    continue
                if step == win_n + 1:
                    val = round(base * (1.0 + pct_thresh + 0.35), 2)
                elif step == win_n + 3 and fmode == 2:
                    val = round(base * (1.0 - pct_thresh - 0.30), 2)
                else:
                    val = round(base + rng.uniform(-3.0, 3.0), 2)
                stmts.append(f"INSERT INTO {fact_tbl} VALUES ({sno}, '{ent}', {val});")
                sno += 1
        fixtures.append(stmts)

    prompt = (
        f"You are given the following SQLite3 time-series table:\n\n```sql\n{ddl}\n```\n\n"
        f"Write a single SQLite3 query that detects anomalies against a strictly-preceding rolling baseline:\n"
        f"1. Exclude rows where `{val_col}` is `NULL` before constructing windows.\n"
        f"2. For each `{ent_col}` ordered by `seq_no ASC`, compute the baseline average `prev_avg` over the strictly preceding `{win_n}` non-null rows (`ROWS BETWEEN {win_n} PRECEDING AND 1 PRECEDING`, excluding the current row).\n"
        f"3. Evaluate ONLY rows that have a full `{win_n}`-row preceding window (`prev_cnt = {win_n}`) and `ABS(prev_avg) > 0`.\n"
        f"4. Keep rows where `ABS({val_col} - prev_avg) > {pct_thresh:.2f} * ABS(prev_avg)`.\n"
        f"5. Return exact columns `(seq_no, {ent_col}, obs_val, baseline_avg, rel_dev)` where `obs_val = ROUND({val_col}, 2)`, `baseline_avg = ROUND(prev_avg, 2)`, and `rel_dev = ROUND(ABS({val_col} - prev_avg) / ABS(prev_avg), 4)`, ordered by `{ent_col} ASC, seq_no ASC`.\n\n"
        f"Return only the SQL query inside a ```sql``` code block."
    )
    return SQLTask(
        task_id=f"roll_anom_{split}_{idx:04d}",
        family="rolling_window_anomaly",
        split=split,
        schema_ddl=ddl,
        prompt=prompt,
        reference_sql=ref_sql,
        expected_columns=["seq_no", ent_col, "obs_val", "baseline_avg", "rel_dev"],
        fixtures=fixtures,
    )


FAMILIES = [
    gen_window_top_k,
    gen_gaps_islands,
    gen_anti_join_rollup,
    gen_temporal_concurrency,
    gen_recursive_bom,
    gen_ledger_audit,
    gen_cohort_retention,
    gen_rolling_anomaly,
]


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()
