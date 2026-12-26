#!/usr/bin/env python3
"""
PoE2-CraftBench Polite Relational Data Collector (Zero External Dependencies)

Collects relational snapshots into SQLite (and exports CSV/Parquet for raw NVIDIA Kumo Engine):
  1. `--mode economy` : Hourly poe.ninja PoE2 Exchange + poe2scout currency/mat snapshots.
  2. `--mode trade`   : Polite, rate-limit-header-compliant PoE2 Trade API snapshots across
                        ALL 4 market segments per base:
                          - clean_base     (Normal, ilvl >= 82, uncorrupted)
                          - magic_base     (Magic, ilvl >= 82, uncorrupted)
                          - fractured_base (Fractured, ilvl >= 80, uncorrupted)
                          - finished_rare  (Rare, ilvl >= 80, uncorrupted)
                        Automatically tracks first_seen_ts / last_seen_ts / delisted_ts
                        (right-censored survival proxy for liquidity / time-to-sell) and strips PII.
  3. `--mode export`  : Loads Rust `dump-rollouts` JSONL + exports all relational tables to
                        CSV (always) and Parquet (if `duckdb` or `pyarrow` is installed).
"""

import argparse
import csv
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_LEAGUE = "Conquerors of Wraeclast"
DEFAULT_DB = Path("data/craftbench/craftbench.sqlite")
DEFAULT_ROLLOUTS_DIR = Path("data/craftbench/rollouts")
DEFAULT_EXPORT_DIR = Path("data/craftbench/exports")
SCHEMA_PATH = Path(__file__).parent / "schema.sql"

USER_AGENT = "PoE2-CraftBench-Research/0.1 (polite academic collector; contact: local)"

# Top 5 endgame PoE2 1.0.0 base types per item slot (verified against full upstream RePoE `base_items.json`).
# Format: slot -> [(base_name, min_ilvl_for_clean_magic), ...] in rank order 1..5.
BASE_CATALOG: Dict[str, List[Tuple[str, int]]] = {
    "body_armour": [
        ("Vile Robe", 84),
        ("Feathered Raiment", 84),
        ("Austere Garb", 84),
        ("Corsair Coat", 84),
        ("Seastorm Mantle", 84),
    ],
    "gloves": [
        ("Sirenscale Gloves", 81),
        ("Secured Wraps", 81),
        ("Polished Bracers", 81),
        ("Adherent Cuffs", 81),
        ("Massive Mitts", 81),
    ],
    "boots": [
        ("Sekhema Sandals", 82),
        ("Daggerfoot Shoes", 82),
        ("Drakeskin Boots", 82),
        ("Cryptic Leggings", 82),
        ("Tasalian Greaves", 82),
    ],
    "helmet": [
        ("Ancestral Tiara", 82),
        ("Grinning Mask", 82),
        ("Freebooter Cap", 82),
        ("Cryptic Crown", 82),
        ("Imperial Greathelm", 82),
    ],
    "bow": [
        ("Gemini Bow", 82),
        ("Fanatic Bow", 82),
        ("Obliterator Bow", 82),
        ("Warmonger Bow", 82),
        ("Guardian Bow", 82),
    ],
    "trap": [
        ("Heavy Trap", 82),
        ("Mechanised Trap", 82),
        ("Masterwork Trap", 82),
        ("Voltaic Trap", 82),
        ("Hook Trap", 82),
    ],
    "wand": [
        ("Siphoning Wand", 82),
        ("Runic Fork", 82),
        ("Twisted Wand", 82),
        ("Dueling Wand", 82),
        ("Critical Wand", 82),
    ],
    "amulet": [
        ("Solar Amulet", 82),
        ("Stellar Amulet", 82),
        ("Gold Amulet", 82),
        ("Veridical Chain", 82),
        ("Enriched Bloodstone Amulet", 82),
    ],
    "ring": [
        ("Breach Ring", 82),
        ("Prismatic Ring", 82),
        ("Amethyst Ring", 82),
        ("Gold Ring", 82),
        ("Biostatic Ring", 82),
    ],
}

POENINJA_CATEGORIES = [
    "Currency",
    "Essences",
    "Ritual",
    "Abyss",
    "ForgemarksAndBloodmarks",
    "Alloys",
    "Runes",
    "SoulCores",
]


def http_json(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    min_delay: float = 0.4,
    cookie: Optional[str] = None,
) -> Tuple[Any, Dict[str, str]]:
    headers = {
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
    }
    if cookie:
        headers["Cookie"] = f"POESESSID={cookie}"
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                raw = resp.read().decode("utf-8")
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                respect_rate_limit_headers(hdrs, min_delay)
                return json.loads(raw), hdrs
        except urllib.error.HTTPError as e:
            hdrs = {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
            if e.code == 429:
                retry = float(hdrs.get("retry-after", "10")) + 1.0
                print(f"  [rate-limit 429] sleeping {retry:.1f}s before retry...", file=sys.stderr)
                time.sleep(retry)
                continue
            raise
        except urllib.error.URLError:
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Failed request after retries: {url}")


def respect_rate_limit_headers(hdrs: Dict[str, str], min_delay: float) -> None:
    """Dynamically parse GGG `X-Rate-Limit-Ip` / `X-Rate-Limit-Ip-State` headers and sleep politely."""
    sleep_s = min_delay
    for prefix in ("x-rate-limit-ip", "x-rate-limit-account"):
        lim_str = hdrs.get(prefix)
        st_str = hdrs.get(f"{prefix}-state")
        if not lim_str or not st_str:
            continue
        for lim_part, st_part in zip(lim_str.split(","), st_str.split(",")):
            try:
                max_hits, period, _ = [float(x) for x in lim_part.split(":")]
                cur_hits, _, active_penalty = [float(x) for x in st_part.split(":")]
                if active_penalty > 0:
                    sleep_s = max(sleep_s, active_penalty + 0.5)
                elif cur_hits >= max_hits - 1:
                    sleep_s = max(sleep_s, (period / max(max_hits, 1.0)) + 0.5)
            except ValueError:
                continue
    if sleep_s > 0:
        time.sleep(sleep_s)


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()
    return conn


def slugify(name: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")


def collect_economy(conn: sqlite3.Connection, league: str) -> Dict[str, float]:
    """Pull live poe.ninja PoE2 Exchange + optional poe2scout rates into `currency_prices`."""
    ts = int(time.time())
    raw_by_name: Dict[str, float] = {}
    q_league = urllib.parse.quote(league)

    for cat in POENINJA_CATEGORIES:
        url = f"https://poe.ninja/poe2/api/economy/exchange/current/overview?league={q_league}&type={cat}"
        try:
            data, _ = http_json(url, min_delay=0.25)
        except Exception as e:
            print(f"  [poe.ninja] skipped {cat}: {e}", file=sys.stderr)
            continue
        id_to_name = {it["id"]: it["name"] for it in data.get("items", []) if "id" in it and "name" in it}
        for line in data.get("lines", []):
            name = line.get("name") or id_to_name.get(line.get("id", ""))
            val = line.get("primaryValue") or line.get("divineValue") or line.get("exaltedValue")
            if name and isinstance(val, (int, float)) and val > 0:
                raw_by_name[name] = float(val)

    div_val = raw_by_name.get("Divine Orb", 1.0)
    if div_val <= 0:
        div_val = 1.0
    chaos_div = raw_by_name.get("Chaos Orb", 0.0) / div_val if "Chaos Orb" in raw_by_name else None
    exalt_div = raw_by_name.get("Exalted Orb", 0.0) / div_val if "Exalted Orb" in raw_by_name else None
    chaos_per_div = (1.0 / chaos_div) if (chaos_div and chaos_div > 0) else None
    exalt_per_div = (1.0 / exalt_div) if (exalt_div and exalt_div > 0) else None

    rows = []
    div_rates: Dict[str, float] = {"divine": 1.0, "div": 1.0}
    if chaos_div:
        div_rates["chaos"] = chaos_div
    if exalt_div:
        div_rates["exalted"] = exalt_div
        div_rates["exalt"] = exalt_div

    for display_name, val in raw_by_name.items():
        p_div = val / div_val
        key = slugify(display_name)
        rows.append((ts, league, key, display_name, "poe.ninja", p_div, chaos_per_div, exalt_per_div))

    # Also query poe2scout (documented public API) as an independent cross-source signal.
    try:
        scout_url = f"https://api.poe2scout.com/items/currency/currency?league={q_league}&page=1&perPage=100"
        scout_data, _ = http_json(scout_url, min_delay=0.3)
        items = scout_data.get("items", scout_data) if isinstance(scout_data, dict) else scout_data
        if isinstance(items, list):
            scout_raw: Dict[str, float] = {}
            for it in items:
                n = it.get("text") or it.get("name")
                v = it.get("currentPrice")
                if n and isinstance(v, (int, float)) and v > 0:
                    scout_raw[n] = float(v)
            s_div = scout_raw.get("Divine Orb", 1.0) or 1.0
            for n, v in scout_raw.items():
                rows.append((ts, league, slugify(n), n, "poe2scout", v / s_div, chaos_per_div, exalt_per_div))
    except Exception as e:
        print(f"  [poe2scout] optional fetch skipped: {e}", file=sys.stderr)

    conn.executemany(
        """
        INSERT OR REPLACE INTO currency_prices
        (ts_unix, league, item_key, display_name, source, price_div, chaos_per_div, exalt_per_div)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    conn.commit()
    print(
        f"[economy] stored {len(rows)} price rows at ts={ts} "
        f"(1 div = {chaos_per_div:.1f}c | {exalt_per_div:.1f}ex)"
        if chaos_per_div and exalt_per_div
        else f"[economy] stored {len(rows)} price rows at ts={ts}"
    )
    return div_rates


def load_latest_currency_rates(conn: sqlite3.Connection, league: str) -> Dict[str, float]:
    rates = {"divine": 1.0, "div": 1.0, "chaos": 0.04, "exalted": 0.0027, "exalt": 0.0027}
    cur = conn.execute(
        """
        SELECT chaos_per_div, exalt_per_div
        FROM currency_prices
        WHERE league = ? AND chaos_per_div IS NOT NULL AND exalt_per_div IS NOT NULL
        ORDER BY ts_unix DESC LIMIT 1
        """,
        (league,),
    )
    row = cur.fetchone()
    if row and row[0] and row[1]:
        rates["chaos"] = 1.0 / float(row[0])
        rates["exalted"] = 1.0 / float(row[1])
        rates["exalt"] = 1.0 / float(row[1])
    return rates


def build_trade_query(base_item: str, min_ilvl: int, segment: str) -> Dict[str, Any]:
    """Construct GGG PoE2 Trade API query for one of the 4 crafting market segments."""
    misc_filters: Dict[str, Any] = {
        "ilvl": {"min": min_ilvl},
        "corrupted": {"option": "false"},
    }
    type_filters: Dict[str, Any] = {}

    if segment == "clean_base":
        type_filters["rarity"] = {"option": "normal"}
    elif segment == "magic_base":
        type_filters["rarity"] = {"option": "magic"}
    elif segment == "fractured_base":
        misc_filters["fractured_item"] = {"option": "true"}
    elif segment == "finished_rare":
        type_filters["rarity"] = {"option": "rare"}
    else:
        raise ValueError(f"unknown segment: {segment}")

    return {
        "query": {
            "status": {"option": "online"},
            "type": base_item,
            "filters": {
                "type_filters": {"filters": type_filters},
                "misc_filters": {"filters": misc_filters},
                "trade_filters": {"filters": {"price": {"min": 1}}},
            },
        },
        "sort": {"indexed": "desc"} if segment == "finished_rare" else {"price": "asc"},
    }


def collect_trade_segment(
    conn: sqlite3.Connection,
    league: str,
    item_slot: str,
    base_item: str,
    base_rank: int,
    min_ilvl: int,
    segment: str,
    max_items: int,
    rates: Dict[str, float],
    min_delay: float,
    cookie: Optional[str],
) -> Tuple[int, int]:
    """Poll one `(base_item, segment)` cleanly, upsert active listings, and mark vanished ones delisted."""
    ts = int(time.time())
    q_league = urllib.parse.quote(league)
    search_url = f"https://www.pathofexile.com/api/trade2/search/poe2/{q_league}"
    query = build_trade_query(base_item, min_ilvl, segment)
    search_resp, _ = http_json(search_url, method="POST", payload=query, min_delay=min_delay, cookie=cookie)

    query_id = search_resp.get("id")
    result_ids: List[str] = search_resp.get("result", [])[:max_items]
    if not query_id or not result_ids:
        return 0, 0

    seen_ids = set()
    upserted = 0
    for i in range(0, len(result_ids), 10):
        batch = result_ids[i : i + 10]
        fetch_url = (
            f"https://www.pathofexile.com/api/trade2/fetch/{','.join(batch)}"
            f"?query={urllib.parse.quote(query_id)}&realm=poe2"
        )
        fetch_resp, _ = http_json(fetch_url, method="GET", min_delay=min_delay, cookie=cookie)
        for entry in fetch_resp.get("result", []):
            lid = entry.get("id")
            listing = entry.get("listing", {})
            item = entry.get("item", {})
            price = listing.get("price") or {}
            amt = price.get("amount")
            cur = str(price.get("currency", "")).lower()
            if not lid or not isinstance(amt, (int, float)) or amt <= 0 or cur not in rates:
                continue

            seen_ids.add(lid)
            price_div = float(amt) * rates[cur]
            frame = item.get("frameType", 2)
            rarity = {0: "normal", 1: "magic", 2: "rare"}.get(frame, "rare")
            ilvl = int(item.get("ilvl", min_ilvl))
            corrupted = 1 if item.get("corrupted") else 0
            fractured_mods = item.get("fracturedMods", []) or []
            explicit_mods = item.get("explicitMods", []) or []
            crafted_mods = item.get("craftedMods", []) or []
            desecrated_mods = item.get("desecratedMods", []) or []
            implicit_mods = item.get("implicitMods", []) or []
            mod_count = len(fractured_mods) + len(explicit_mods) + len(crafted_mods) + len(desecrated_mods)

            conn.execute(
                """
                INSERT INTO listings (
                    listing_id, league, item_slot, base_item, base_rank, item_class, ilvl, rarity, segment,
                    corrupted, has_fractured, has_desecrated, has_crafted, mod_count,
                    price_amount, price_currency, price_div, first_seen_ts, last_seen_ts, delisted_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                ON CONFLICT(listing_id) DO UPDATE SET
                    price_amount = excluded.price_amount,
                    price_currency = excluded.price_currency,
                    price_div = excluded.price_div,
                    last_seen_ts = excluded.last_seen_ts,
                    delisted_ts = NULL
                """,
                (
                    lid,
                    league,
                    item_slot,
                    base_item,
                    base_rank,
                    item.get("baseType", base_item),
                    ilvl,
                    rarity,
                    segment,
                    corrupted,
                    1 if fractured_mods else 0,
                    1 if desecrated_mods else 0,
                    1 if crafted_mods else 0,
                    mod_count,
                    float(amt),
                    cur,
                    price_div,
                    ts,
                    ts,
                ),
            )

            # Store normalized modifier rows
            conn.execute("DELETE FROM item_mods WHERE listing_id = ?", (lid,))
            mod_rows = []
            idx = 0
            for kind, mlist in (
                ("fractured", fractured_mods),
                ("desecrated", desecrated_mods),
                ("crafted", crafted_mods),
                ("explicit", explicit_mods),
                ("implicit", implicit_mods),
            ):
                for mtxt in mlist:
                    mod_rows.append((lid, idx, kind, str(mtxt), None, None, None, None))
                    idx += 1
            if mod_rows:
                conn.executemany(
                    """
                    INSERT INTO item_mods (
                        listing_id, mod_idx, mod_kind, raw_text, parsed_group, side, tier, required_level
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    mod_rows,
                )
            upserted += 1

    # Mark previously active listings in this (base, segment) that were NOT seen as delisted
    delisted = 0
    if seen_ids:
        placeholders = ",".join("?" for _ in seen_ids)
        cur_del = conn.execute(
            f"""
            UPDATE listings
            SET delisted_ts = ?
            WHERE league = ? AND base_item = ? AND segment = ?
              AND delisted_ts IS NULL
              AND last_seen_ts < ?
              AND listing_id NOT IN ({placeholders})
            """,
            [ts, league, base_item, segment, ts, *seen_ids],
        )
        delisted = cur_del.rowcount
    conn.commit()
    return upserted, delisted


def ingest_rollouts(conn: sqlite3.Connection, rollouts_dir: Path) -> Tuple[int, int]:
    """Ingest Rust `exile-craft-mdp dump-rollouts` JSONL files into SQLite relational tables."""
    if not rollouts_dir.is_dir():
        return 0, 0
    step_cnt = 0
    mod_cnt = 0
    for p in sorted(rollouts_dir.glob("*_mdp_rollouts.jsonl")):
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                rows.append((
                    d["episode_id"], d["step"], d["spec_id"], d["base_item"], d["ilvl"],
                    d["rarity"], d["open_p"], d["open_s"], d["mod_count"],
                    d["action_taken"], d["action_cost"], d["mdp_v_abs"],
                    d["realized_rem_cost"], d["residual_dv"],
                    1 if d["reached_goal"] else 0, d["abstract_state_label"],
                ))
        conn.executemany(
            """
            INSERT OR REPLACE INTO mdp_rollouts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            rows,
        )
        step_cnt += len(rows)

    for p in sorted(rollouts_dir.glob("*_rollout_mods.jsonl")):
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                rows.append((
                    d["episode_id"], d["step"], d["mod_idx"], d["mod_id"], d["primary_group"],
                    d["side"], d["tier"], d["required_level"],
                    1 if d["fractured"] else 0,
                    1 if d["desecrated"] else 0,
                    1 if d["crafted"] else 0,
                ))
        conn.executemany(
            """
            INSERT OR REPLACE INTO rollout_mods VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """,
            rows,
        )
        mod_cnt += len(rows)
    conn.commit()
    return step_cnt, mod_cnt


def export_tables(conn: sqlite3.Connection, export_dir: Path) -> None:
    """Export all 5 relational tables to CSV (always) and Parquet (if duckdb is installed)."""
    export_dir.mkdir(parents=True, exist_ok=True)
    tables = ["currency_prices", "listings", "item_mods", "mdp_rollouts", "rollout_mods"]

    for t in tables:
        cur = conn.execute(f"SELECT * FROM {t}")
        cols = [d[0] for d in cur.description]
        out_csv = export_dir / f"{t}.csv"
        row_count = 0
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for row in cur:
                w.writerow(row)
                row_count += 1
        print(f"  [csv] {out_csv} ({row_count} rows)")

    try:
        import duckdb  # type: ignore

        pq_dir = export_dir / "parquet"
        pq_dir.mkdir(parents=True, exist_ok=True)
        dcon = duckdb.connect()
        for t in tables:
            csv_p = export_dir / f"{t}.csv"
            pq_p = pq_dir / f"{t}.parquet"
            dcon.execute(f"COPY (SELECT * FROM read_csv_auto('{csv_p}')) TO '{pq_p}' (FORMAT PARQUET)")
            print(f"  [parquet] {pq_p}")
    except ImportError:
        print("  [note] `duckdb` not installed; CSV tables exported cleanly. Install `duckdb` to auto-emit Parquet for Kumo Engine.")


def main() -> None:
    ap = argparse.ArgumentParser(description="PoE2-CraftBench Polite Relational Data Collector")
    ap.add_argument("--mode", choices=["economy", "trade", "export", "all"], default="economy")
    ap.add_argument("--league", default=DEFAULT_LEAGUE)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--rollouts-dir", type=Path, default=DEFAULT_ROLLOUTS_DIR)
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    ap.add_argument("--slots", default="all", help="Comma-separated item slots (e.g. body_armour,gloves,trap,bow,ring) or 'all'")
    ap.add_argument("--top-k", type=int, default=5, help="Top K base types per slot to poll (default: 5)")
    ap.add_argument("--max-items", type=int, default=40, help="Listings per (base, segment) per poll")
    ap.add_argument("--min-delay", type=float, default=1.2, help="Polite minimum delay between trade requests (sec)")
    ap.add_argument("--poesessid", default=os.environ.get("POESESSID"), help="Optional POESESSID for authenticated trade rate bucket")
    ap.add_argument("--interval-min", type=int, default=0, help="If >0, loop every N minutes")
    args = ap.parse_args()

    selected_slots = (
        list(BASE_CATALOG.keys())
        if args.slots.strip().lower() == "all"
        else [s.strip().lower() for s in args.slots.split(",") if s.strip().lower() in BASE_CATALOG]
    )
    if not selected_slots:
        raise SystemExit(f"No valid slots in --slots='{args.slots}'. Valid: {', '.join(BASE_CATALOG.keys())}")

    conn = init_db(args.db)

    def run_once() -> None:
        rates = load_latest_currency_rates(conn, args.league)
        if args.mode in ("economy", "all"):
            rates = collect_economy(conn, args.league)

        if args.mode in ("trade", "all"):
            total_bases = sum(min(args.top_k, len(BASE_CATALOG[s])) for s in selected_slots)
            print(f"[trade] polling {total_bases} bases across {len(selected_slots)} slot(s) (top-{args.top_k}/slot × 4 segments)")
            for slot in selected_slots:
                for rank, (base_item, min_ilvl) in enumerate(BASE_CATALOG[slot][: args.top_k], start=1):
                    for seg in ("clean_base", "magic_base", "fractured_base", "finished_rare"):
                        try:
                            seg_ilvl = min_ilvl if seg in ("clean_base", "magic_base") else max(80, min_ilvl - 2)
                            up, dl = collect_trade_segment(
                                conn, args.league, slot, base_item, rank, seg_ilvl, seg,
                                args.max_items, rates, args.min_delay, args.poesessid,
                            )
                            print(f"  [trade] {slot:<11} #{rank} {base_item:<26} | {seg:<14} | upserted={up:3d} delisted={dl:3d}")
                        except Exception as e:
                            print(f"  [trade] {slot} #{rank} {base_item} ({seg}) skipped: {e}", file=sys.stderr)

        if args.mode in ("export", "all"):
            st, md = ingest_rollouts(conn, args.rollouts_dir)
            if st > 0:
                print(f"[rollouts] ingested {st} step rows and {md} mod rows from {args.rollouts_dir}")
            export_tables(conn, args.export_dir)

    if args.interval_min > 0:
        while True:
            run_once()
            print(f"[sleep] waiting {args.interval_min} minutes until next poll...")
            time.sleep(args.interval_min * 60)
    else:
        run_once()


if __name__ == "__main__":
    main()
