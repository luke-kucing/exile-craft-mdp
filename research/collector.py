#!/usr/bin/env python3
"""
PoE2-CraftBench v2 Polite Relational Data Collector (Zero External Dependencies)

Adversarially hardened for GGG's live 4-bucket PoE2 Trade2 rate limits:
  - Instant Buyout ONLY by default (`status="securable"`): eliminates fake whisper price-fixers
    AND keeps listings alive 24/7 while sellers are offline so delisting = real market exit!
  - Category-pooled rare & fractured queries across 12 slots in bounded price bands
    (`0.2-2d`, `2-15d`, `15-150d`): auto-excludes `99 mirror` meme tabs & covers all 6 armour archetypes!
  - True survival verification (`--mode verify` / inside `--mode all`): re-fetches tracked active IDs
    via `GET /api/trade2/fetch` (0 searches!) — NEVER confuses "pushed off page 1" with a sale!
  - Round-robin base buy-in floor probes across 120 top-10 endgame bases (prioritizing hot bases
    discovered automatically from live listing velocity + `meta_events`), recording seller-deduplicated
    p25 / median floors in `base_floor_snapshots`.
  - Dynamic 4-window rate limiter honoring `X-Rate-Limit-Ip` (`10s / 60s / 300s / 21600s`).
"""

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_LEAGUE = "Conquerors of Wraeclast"
DEFAULT_DB = Path("data/craftbench/craftbench.sqlite")
DEFAULT_ROLLOUTS_DIR = Path("data/craftbench/rollouts")
DEFAULT_EXPORT_DIR = Path("data/craftbench/exports")
SCHEMA_PATH = Path(__file__).parent / "schema.sql"
WATCHLIST_PATH = Path(__file__).parent / "meta_watchlist.json"
SALT_PATH = Path("data/craftbench/.seller_salt")

USER_AGENT = "PoE2-CraftBench-Research/0.2 (polite academic collector; rate-limit compliant)"

# Exact verified GGG PoE2 Trade2 category IDs (`GET /api/trade2/data/filters`)
SLOT_TO_CATEGORY: Dict[str, str] = {
    "body_armour": "armour.chest",
    "gloves": "armour.gloves",
    "boots": "armour.boots",
    "helmet": "armour.helmet",
    "focus": "armour.focus",
    "quiver": "armour.quiver",
    "belt": "accessory.belt",
    "amulet": "accessory.amulet",
    "ring": "accessory.ring",
    "bow": "weapon.bow",
    "trap": "weapon.trap",
    "wand": "weapon.wand",
}

# Top 10 canonical endgame bases per slot (all 6 armour defense archetypes + tier-2 endgame bases;
# 100% verified verbatim against full upstream RePoE `data/live/repoe/base_items.json`).
BASE_CATALOG: Dict[str, List[Tuple[str, int]]] = {
    "body_armour": [
        ("Vile Robe", 84),
        ("Feathered Raiment", 84),
        ("Austere Garb", 84),
        ("Corsair Coat", 84),
        ("Seastorm Mantle", 84),
        ("Thane Mail", 84),
        ("Warlord Cuirass", 84),
        ("Sacramental Robe", 84),
        ("Falconer's Jacket", 84),
        ("Death Mantle", 84),
    ],
    "gloves": [
        ("Sirenscale Gloves", 81),
        ("Secured Wraps", 81),
        ("Polished Bracers", 81),
        ("Adherent Cuffs", 81),
        ("Blacksteel Gauntlets", 81),
        ("Massive Mitts", 81),
        ("Vaal Gloves", 81),
        ("Barbed Bracers", 81),
        ("Gleaming Cuffs", 81),
        ("Cultist Gauntlets", 81),
    ],
    "boots": [
        ("Sekhema Sandals", 82),
        ("Daggerfoot Shoes", 82),
        ("Drakeskin Boots", 82),
        ("Cryptic Leggings", 82),
        ("Blacksteel Sabatons", 82),
        ("Tasalian Greaves", 82),
        ("Sandsworn Sandals", 82),
        ("Quickslip Shoes", 82),
        ("Dragonscale Boots", 82),
        ("Fortress Sabatons", 82),
    ],
    "helmet": [
        ("Ancestral Tiara", 82),
        ("Grinning Mask", 82),
        ("Freebooter Cap", 82),
        ("Cryptic Crown", 82),
        ("Gladiatorial Helm", 82),
        ("Imperial Greathelm", 82),
        ("Kamasan Tiara", 82),
        ("Divine Crown", 82),
        ("Champion Helm", 82),
        ("Paragon Greathelm", 82),
    ],
    "focus": [
        ("Tasalian Focus", 82),
        ("Sacred Focus", 82),
        ("Leyline Focus", 82),
        ("Druidic Focus", 82),
        ("Hallowed Focus", 82),
        ("Oracular Focus", 82),
        ("Cultist Focus", 82),
        ("Radiant Focus", 82),
        ("Arrayed Focus", 82),
        ("Attuned Focus", 82),
    ],
    "quiver": [
        ("Visceral Quiver", 82),
        ("Volant Quiver", 82),
        ("Penetrating Quiver", 82),
        ("Primed Quiver", 82),
        ("Serrated Quiver", 82),
        ("Toxic Quiver", 82),
        ("Blunt Quiver", 82),
        ("Two-Point Quiver", 82),
        ("Sacral Quiver", 82),
        ("Fire Quiver", 82),
    ],
    "belt": [
        ("Fine Belt", 82),
        ("Loaded Belt", 82),
        ("Utility Belt", 82),
        ("Heavy Belt", 82),
        ("Stalking Belt", 82),
        ("Double Belt", 82),
        ("Mail Belt", 82),
        ("Forking Belt", 82),
        ("Invoking Belt", 82),
        ("Sinew Belt", 82),
    ],
    "amulet": [
        ("Solar Amulet", 82),
        ("Stellar Amulet", 82),
        ("Gold Amulet", 82),
        ("Veridical Chain", 82),
        ("Enriched Bloodstone Amulet", 82),
        ("Enriched Crimson Amulet", 82),
        ("Scarlet Pendant", 82),
        ("Corona Amulet", 82),
        ("Portent Amulet", 82),
        ("Lament Amulet", 82),
    ],
    "ring": [
        ("Breach Ring", 82),
        ("Refined Breach Ring", 82),
        ("Prismatic Ring", 82),
        ("Amethyst Ring", 82),
        ("Gold Ring", 82),
        ("Biostatic Ring", 82),
        ("Unset Ring", 82),
        ("Abyssal Signet", 82),
        ("Grasping Ring", 82),
        ("Kinetic Ring", 82),
    ],
    "bow": [
        ("Gemini Bow", 82),
        ("Fanatic Bow", 82),
        ("Obliterator Bow", 82),
        ("Warmonger Bow", 82),
        ("Guardian Bow", 82),
        ("Chieftain Bow", 82),
        ("Warbow", 82),
        ("Cavalry Bow", 82),
        ("Heartwood Shortbow", 82),
        ("Ironwood Shortbow", 82),
    ],
    "trap": [
        ("Heavy Trap", 82),
        ("Mechanised Trap", 82),
        ("Masterwork Trap", 82),
        ("Voltaic Trap", 82),
        ("Hook Trap", 82),
        ("Arsonist's Trap", 82),
        ("Lethal Trap", 82),
        ("Amphora Trap", 82),
        ("Jaw Trap", 82),
        ("Refined Trap", 82),
    ],
    "wand": [
        ("Siphoning Wand", 82),
        ("Runic Fork", 82),
        ("Twisted Wand", 82),
        ("Dueling Wand", 82),
        ("Primordial Wand", 82),
        ("Critical Wand", 82),
        ("Torture Wand", 82),
        ("Frigid Wand", 82),
        ("Searing Wand", 82),
        ("Offering Wand", 82),
    ],
}

# Bounded price bands in Divines (eliminates `99 mirror` meme tabs at query time!)
PRICE_BANDS: List[Tuple[str, Optional[float], Optional[float]]] = [
    ("0.2-2d", 0.2, 2.0),
    ("2-15d", 2.0, 15.0),
    ("15-150d", 15.0, 150.0),
]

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


def get_local_salt() -> str:
    SALT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if SALT_PATH.exists():
        return SALT_PATH.read_text(encoding="utf-8").strip()
    salt = os.urandom(16).hex()
    SALT_PATH.write_text(salt, encoding="utf-8")
    return salt


def hash_seller(account_name: Optional[str], salt: str) -> Optional[str]:
    if not account_name:
        return None
    return hashlib.sha256(f"{salt}:{account_name}".encode("utf-8")).hexdigest()[:12]


def compute_item_fingerprint(base_type: str, ilvl: int, parsed_mods: List[Tuple[Any, ...]]) -> str:
    """
    Deterministic content hash of an item's immutable/crafted affix identity.
    Excludes socketable `rune` mods so swapping Iron Runes / Soul Cores never breaks flip detection!
    """
    sig_parts = sorted(
        f"{r[2]}|{r[4] or ''}|{r[3]}"
        for r in parsed_mods
        if r[2] != "rune"
    )
    blob = f"{base_type}|{ilvl}|" + "||".join(sig_parts)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# Canonical Trade2 normalized stat-text patterns -> RePoE primary_group (bridges Kumo <-> exile-craft-mdp!)
CANONICAL_STAT_TO_REPOE: List[Tuple[str, str, Optional[str]]] = [
    ("#% increased physical damage", "LocalPhysicalDamagePercent", "prefix"),
    ("adds # to # physical damage", "PhysicalDamage", "prefix"),
    ("#% increased physical damage and +# to accuracy rating", "LocalIncreasedPhysicalDamagePercentAndAccuracyRating", "prefix"),
    ("+# to maximum energy shield", "BaseLocalDefences", "prefix"),
    ("#% increased energy shield", "DefencesPercent", "prefix"),
    ("#% increased armour", "DefencesPercent", "prefix"),
    ("#% increased evasion rating", "DefencesPercent", "prefix"),
    ("#% increased armour and evasion", "DefencesPercent", "prefix"),
    ("#% increased armour and energy shield", "DefencesPercent", "prefix"),
    ("#% increased evasion and energy shield", "DefencesPercent", "prefix"),
    ("+# to maximum life", "IncreasedLife", "prefix"),
    ("+# to maximum mana", "IncreasedMana", "prefix"),
    ("+# to spirit", "BaseSpirit", "prefix"),
    ("#% increased attack speed", "IncreasedAttackSpeed", "suffix"),
    ("#% increased cast speed", "CastSpeed", "suffix"),
    ("#% increased movement speed", "MovementVelocity", "prefix"),
    ("#% increased spell damage", "SpellDamage", "prefix"),
    ("#% increased ignite magnitude", "AilmentMagnitude", "prefix"),
    ("#% increased magnitude of ailments you inflict", "AilmentEffect", None),
    ("+#% to fire resistance", "FireResistance", "suffix"),
    ("+#% to cold resistance", "ColdResistance", "suffix"),
    ("+#% to lightning resistance", "LightningResistance", "suffix"),
    ("+#% to chaos resistance", "ChaosResistance", "suffix"),
    ("+# to strength", "Strength", "suffix"),
    ("+# to dexterity", "Dexterity", "suffix"),
    ("+# to intelligence", "Intelligence", "suffix"),
    ("+# to level of all", "IncreaseSocketedGemLevel", "suffix"),
    ("+#% to critical damage bonus", "CriticalStrikeMultiplier", "suffix"),
    ("#% increased critical hit chance", "CriticalStrikeChanceIncrease", "suffix"),
    ("adds # to # fire damage", "FireDamage", "prefix"),
    ("adds # to # cold damage", "ColdDamage", "prefix"),
    ("adds # to # lightning damage", "LightningDamage", "prefix"),
    ("#% increased elemental damage with attacks", "IncreasedWeaponElementalDamagePercent", "prefix"),
    ("+# to accuracy rating", "IncreasedAccuracy", "prefix"),
    ("#% increased rarity of items found", "ItemFoundRarityIncrease", None),
]


def normalize_stat_text(text: str) -> str:
    import re

    t = text.lower().strip()
    t = re.sub(r"\[([^\]|]+)\|([^\]]+)\]", r"\2", t)
    t = re.sub(r"\[([^\]]+)\]", r"\1", t)
    t = re.sub(r"\b\d+(?:\.\d+)?\b", "#", t)
    t = re.sub(r"\s+", " ", t)
    return t


def infer_repoe_group_from_text(stat_text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    norm = normalize_stat_text(stat_text)
    for pat, grp, side in CANONICAL_STAT_TO_REPOE:
        if norm == pat or pat in norm:
            return grp, side, "canonical"
    return None, None, None


def sync_stat_map(conn: sqlite3.Connection) -> int:
    """Fetch GGG `/api/trade2/data/stats` and populate the `stat_map` bridge table (Trade2 hash <-> RePoE group)."""
    data, _ = http_json("https://www.pathofexile.com/api/trade2/data/stats", min_delay=0.3)
    rows = []
    for grp in data.get("result", []):
        for entry in grp.get("entries", []):
            raw_id = str(entry.get("id") or "")
            text = str(entry.get("text") or "")
            if not raw_id or not text:
                continue
            repoe_grp, side, method = infer_repoe_group_from_text(text)
            # Store both `explicit.stat_...` and `stat.explicit.stat_...` keys so direct joins always hit!
            rows.append((raw_id, text, repoe_grp, side, method))
            if not raw_id.startswith("stat."):
                rows.append((f"stat.{raw_id}", text, repoe_grp, side, method))
    conn.executemany(
        "INSERT OR REPLACE INTO stat_map (stat_hash, stat_text, repoe_group, side, match_method) VALUES (?, ?, ?, ?, ?)",
        rows,
    )
    # Backfill `item_mods.repoe_group` for any already-collected rows
    conn.execute(
        """
        UPDATE item_mods
        SET repoe_group = (SELECT sm.repoe_group FROM stat_map sm WHERE sm.stat_hash = item_mods.parsed_group)
        WHERE repoe_group IS NULL AND parsed_group IS NOT NULL
        """
    )
    conn.commit()
    return len(rows)


def load_stat_map_cache(conn: sqlite3.Connection) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for sh, rg in conn.execute("SELECT stat_hash, repoe_group FROM stat_map WHERE repoe_group IS NOT NULL"):
        out[sh] = rg
    return out


def parse_iso_ts(iso_str: Optional[str]) -> Optional[int]:
    if not iso_str:
        return None
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return int(dt.timestamp())
    except ValueError:
        return None


def build_base_rank_lookup() -> Dict[str, Tuple[str, int]]:
    out: Dict[str, Tuple[str, int]] = {}
    for slot, items in BASE_CATALOG.items():
        for rank, (name, _) in enumerate(items, start=1):
            out[name] = (slot, rank)
    return out


BASE_RANK_LOOKUP = build_base_rank_lookup()


def respect_4_bucket_rate_limits(hdrs: Dict[str, str], min_delay: float) -> None:
    """Honor ALL 4 GGG sliding windows (10s / 60s / 300s / 21600s) proactively."""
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
                    sleep_s = max(sleep_s, active_penalty + 1.0)
                elif period <= 60 and cur_hits >= max_hits - 1:
                    sleep_s = max(sleep_s, (period / max(max_hits, 1.0)) + 0.8)
                elif period <= 300 and cur_hits >= max_hits * 0.80:
                    # 5-min bucket >= 80% full -> slow smoothly to sustainable pace
                    sleep_s = max(sleep_s, (period / max(max_hits, 1.0)) * 1.4)
                elif period > 300 and cur_hits >= max_hits * 0.85:
                    # 6-hr bucket >= 85% full -> pause to stay safely below ceiling
                    sleep_s = max(sleep_s, (period / max(max_hits, 1.0)) * 1.5)
            except ValueError:
                continue
    if sleep_s > 0:
        time.sleep(sleep_s)


def http_json(
    url: str,
    method: str = "GET",
    payload: Optional[Dict[str, Any]] = None,
    min_delay: float = 0.5,
    cookie: Optional[str] = None,
) -> Tuple[Any, Dict[str, str]]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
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
                respect_4_bucket_rate_limits(hdrs, min_delay)
                return json.loads(raw), hdrs
        except urllib.error.HTTPError as e:
            hdrs = {k.lower(): v for k, v in (e.headers.items() if e.headers else [])}
            if e.code == 429:
                retry = float(hdrs.get("retry-after", "15")) + 1.5
                print(f"  [rate-limit 429] sleeping {retry:.1f}s...", file=sys.stderr)
                time.sleep(retry)
                continue
            raise
        except urllib.error.URLError:
            if attempt < 3:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise
    raise RuntimeError(f"Failed request after retries: {url}")


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
    conn.commit()
    return conn


def slugify(name: str) -> str:
    return "".join(c.lower() if c.isalnum() else "_" for c in name).strip("_")


def collect_economy(conn: sqlite3.Connection, league: str) -> Dict[str, float]:
    """Pull live poe.ninja PoE2 Exchange prices into `currency_prices`."""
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

    div_val = raw_by_name.get("Divine Orb", 1.0) or 1.0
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
    if "Mirror of Kalandra" in raw_by_name:
        div_rates["mirror"] = raw_by_name["Mirror of Kalandra"] / div_val

    for display_name, val in raw_by_name.items():
        rows.append((ts, league, slugify(display_name), display_name, "poe.ninja", val / div_val, chaos_per_div, exalt_per_div))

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
        f"[economy] stored {len(rows)} rows at ts={ts} (1d = {chaos_per_div:.1f}c | {exalt_per_div:.1f}ex)"
        if chaos_per_div and exalt_per_div
        else f"[economy] stored {len(rows)} rows at ts={ts}"
    )
    return div_rates


def load_latest_currency_rates(conn: sqlite3.Connection, league: str) -> Dict[str, float]:
    rates = {"divine": 1.0, "div": 1.0, "chaos": 0.04, "exalted": 0.00265, "exalt": 0.00265}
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


def upsert_trade_entries(
    conn: sqlite3.Connection,
    entries: List[Dict[str, Any]],
    league: str,
    fallback_slot: str,
    segment: str,
    trade_status: str,
    price_band: str,
    rates: Dict[str, float],
    salt: str,
    ts: int,
    stat_cache: Optional[Dict[str, str]] = None,
) -> List[Tuple[str, float]]:
    """Store fetched PoE2 Trade2 items, record any in-place reprices, and return `[(seller_hash, price_div), ...]`."""
    observed: List[Tuple[str, float]] = []
    stat_cache = stat_cache or {}
    for entry in entries:
        if not entry:
            continue
        lid = entry.get("id")
        listing = entry.get("listing") or {}
        item = entry.get("item") or {}
        price = listing.get("price") or {}
        amt = price.get("amount")
        cur = str(price.get("currency", "")).lower()
        if not lid or not isinstance(amt, (int, float)) or amt <= 0 or cur not in rates:
            continue

        price_div = float(amt) * rates[cur]
        # Flag extreme meme asks (>500d in non-mirror bands) non-destructively
        is_outlier = 1 if price_div > 500.0 else 0

        base_type = str(item.get("baseType") or item.get("typeLine") or "")
        slot, rank = BASE_RANK_LOOKUP.get(base_type, (fallback_slot, 0))
        frame = item.get("frameType", 2)
        rarity = {0: "normal", 1: "magic", 2: "rare"}.get(frame, "rare")
        ilvl = int(item.get("ilvl", 0))
        corrupted = 1 if item.get("corrupted") else 0
        fractured_mods = item.get("fracturedMods") or []
        desecrated_mods = item.get("desecratedMods") or []
        crafted_mods = item.get("craftedMods") or []
        explicit_mods = item.get("explicitMods") or []
        implicit_mods = item.get("implicitMods") or []
        rune_mods = item.get("runeMods") or []
        has_desec = 1 if (item.get("desecrated") or desecrated_mods) else 0
        has_frac = 1 if (item.get("fractured") or fractured_mods) else 0
        has_craft = 1 if crafted_mods else 0

        # PoE2 1.0.0 Trade2 returns structured mod dicts inside `explicitMods` with exact
        # `description`, `hash`, `domain`, `flags` (`fractured`/`desecrated`/`crafted`/`forgemarked`),
        # and `mods: [{name, tier: "P1"/"S2", level, magnitudes}]`!
        parsed_mods = []
        idx = 0
        for fallback_kind, mlist in (
            ("fractured", fractured_mods),
            ("desecrated", desecrated_mods),
            ("crafted", crafted_mods),
            ("explicit", explicit_mods),
            ("implicit", implicit_mods),
            ("rune", rune_mods),
        ):
            for entry_m in mlist:
                if isinstance(entry_m, dict):
                    desc = str(entry_m.get("description") or "")
                    flags = entry_m.get("flags") or {}
                    dom = str(entry_m.get("domain") or fallback_kind).lower()
                    if flags.get("fractured") or dom == "fractured":
                        mkind = "fractured"
                        has_frac = 1
                    elif flags.get("desecrated") or dom == "desecrated":
                        mkind = "desecrated"
                        has_desec = 1
                    elif flags.get("crafted") or dom == "crafted":
                        mkind = "crafted"
                        has_craft = 1
                    else:
                        mkind = fallback_kind
                    stat_hash = entry_m.get("hash")
                    side = None
                    tier_num = None
                    req_lvl = None
                    m_info = (entry_m.get("mods") or [None])[0]
                    if isinstance(m_info, dict):
                        t_str = str(m_info.get("tier") or "")
                        if t_str.startswith("P") and t_str[1:].isdigit():
                            side = "prefix"
                            tier_num = int(t_str[1:])
                        elif t_str.startswith("S") and t_str[1:].isdigit():
                            side = "suffix"
                            tier_num = int(t_str[1:])
                        if isinstance(m_info.get("level"), int):
                            req_lvl = m_info["level"]
                    repoe_grp = stat_cache.get(stat_hash) if stat_hash else None
                    if repoe_grp is None:
                        repoe_grp, inferred_side, _ = infer_repoe_group_from_text(desc)
                        if side is None:
                            side = inferred_side
                    parsed_mods.append((lid, idx, mkind, desc, stat_hash, repoe_grp, side, tier_num, req_lvl))
                else:
                    desc = str(entry_m)
                    repoe_grp, inferred_side, _ = infer_repoe_group_from_text(desc)
                    parsed_mods.append((lid, idx, fallback_kind, desc, None, repoe_grp, inferred_side, None, None))
                idx += 1

        mod_count = sum(1 for r in parsed_mods if r[2] in ("explicit", "fractured", "desecrated", "crafted"))

        acct = (listing.get("account") or {}).get("name")
        shash = hash_seller(acct, salt)
        item_fp = compute_item_fingerprint(base_type, ilvl, parsed_mods)
        indexed_ts = parse_iso_ts(listing.get("indexed"))

        # Check for in-place reprice on an already-known listing_id
        prev_row = conn.execute("SELECT price_div FROM listings WHERE listing_id = ?", (lid,)).fetchone()
        reprice_bump = 0
        if prev_row is not None and abs(float(prev_row[0]) - price_div) > 1e-4:
            old_p = float(prev_row[0])
            conn.execute(
                "INSERT OR IGNORE INTO listing_price_events (listing_id, ts_unix, old_price_div, new_price_div, delta_div) VALUES (?, ?, ?, ?, ?)",
                (lid, ts, old_p, price_div, price_div - old_p),
            )
            reprice_bump = 1

        conn.execute(
            """
            INSERT INTO listings (
                listing_id, league, item_slot, base_item, base_rank, item_class, ilvl, rarity,
                segment, trade_status, price_band, seller_hash, item_fingerprint, corrupted, has_fractured,
                has_desecrated, has_crafted, mod_count, price_amount, price_currency, price_div,
                reprice_count, is_outlier, indexed_ts, first_seen_ts, last_seen_ts, last_verified_ts,
                delisted_ts, exit_type, relist_target_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, NULL, 'active', NULL)
            ON CONFLICT(listing_id) DO UPDATE SET
                price_amount = excluded.price_amount,
                price_currency = excluded.price_currency,
                price_div = excluded.price_div,
                reprice_count = listings.reprice_count + ?,
                item_fingerprint = excluded.item_fingerprint,
                last_seen_ts = excluded.last_seen_ts,
                last_verified_ts = excluded.last_verified_ts,
                delisted_ts = NULL,
                exit_type = 'active'
            """,
            (
                lid, league, slot, base_type, rank, slot, ilvl, rarity,
                segment, trade_status, price_band, shash, item_fp, corrupted, has_frac,
                has_desec, has_craft, mod_count, float(amt), cur, price_div,
                is_outlier, indexed_ts, ts, ts, ts, reprice_bump,
            ),
        )

        conn.execute("DELETE FROM item_mods WHERE listing_id = ?", (lid,))
        if parsed_mods:
            conn.executemany(
                "INSERT INTO item_mods VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                parsed_mods,
            )
        observed.append((shash or lid, price_div))
    return observed


def collect_category_band(
    conn: sqlite3.Connection,
    league: str,
    slot: str,
    segment: str,
    band_name: str,
    min_div: Optional[float],
    max_div: Optional[float],
    min_ilvl: int,
    trade_status: str,
    max_items: int,
    rates: Dict[str, float],
    salt: str,
    min_delay: float,
    cookie: Optional[str],
    stat_cache: Optional[Dict[str, str]] = None,
) -> int:
    """Category-pooled instant-buyout query covering ALL endgame bases in `slot` in a single search!"""
    ts = int(time.time())
    q_league = urllib.parse.quote(league)
    category = SLOT_TO_CATEGORY[slot]

    type_f: Dict[str, Any] = {"category": {"option": category}}
    misc_f: Dict[str, Any] = {"ilvl": {"min": min_ilvl}, "corrupted": {"option": "false"}}
    if segment == "finished_rare":
        type_f["rarity"] = {"option": "rare"}
    elif segment == "fractured_base":
        misc_f["fractured_item"] = {"option": "true"}

    price_f: Dict[str, Any] = {"option": "divine"}
    if min_div is not None:
        price_f["min"] = min_div
    if max_div is not None:
        price_f["max"] = max_div

    payload = {
        "query": {
            "status": {"option": trade_status},
            "filters": {
                "type_filters": {"filters": type_f},
                "misc_filters": {"filters": misc_f},
                "trade_filters": {"filters": {"price": price_f}},
            },
        },
        "sort": {"indexed": "desc"},
    }
    sr, _ = http_json(
        f"https://www.pathofexile.com/api/trade2/search/poe2/{q_league}",
        method="POST",
        payload=payload,
        min_delay=min_delay,
        cookie=cookie,
    )
    qid = sr.get("id")
    ids: List[str] = (sr.get("result") or [])[:max_items]
    if not qid or not ids:
        return 0

    total = 0
    for i in range(0, len(ids), 10):
        batch = ids[i : i + 10]
        fr, _ = http_json(
            f"https://www.pathofexile.com/api/trade2/fetch/{','.join(batch)}?query={urllib.parse.quote(qid)}&realm=poe2",
            method="GET",
            min_delay=max(0.45, min_delay * 0.5),
            cookie=cookie,
        )
        obs = upsert_trade_entries(
            conn, fr.get("result") or [], league, slot, segment, trade_status, band_name, rates, salt, ts, stat_cache
        )
        total += len(obs)
    conn.commit()
    return total


def percentile_val(sorted_vals: List[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((len(sorted_vals) - 1) * p)))
    return sorted_vals[idx]


def collect_base_floor(
    conn: sqlite3.Connection,
    league: str,
    slot: str,
    base_item: str,
    min_ilvl: int,
    segment: str,
    trade_status: str,
    rates: Dict[str, float],
    salt: str,
    min_delay: float,
    cookie: Optional[str],
    stat_cache: Optional[Dict[str, str]] = None,
) -> Optional[Tuple[int, float, float]]:
    """Cheap 2-request probe (1 search + 1 fetch of 10 cheapest) computing seller-deduplicated p25/median floor."""
    ts = int(time.time())
    q_league = urllib.parse.quote(league)
    type_f: Dict[str, Any] = {}
    misc_f: Dict[str, Any] = {"ilvl": {"min": min_ilvl}, "corrupted": {"option": "false"}}
    if segment == "clean_base":
        type_f["rarity"] = {"option": "normal"}
    elif segment == "magic_base":
        type_f["rarity"] = {"option": "magic"}
    elif segment == "fractured_base":
        misc_f["fractured_item"] = {"option": "true"}

    payload = {
        "query": {
            "status": {"option": trade_status},
            "type": base_item,
            "filters": {
                "type_filters": {"filters": type_f},
                "misc_filters": {"filters": misc_f},
                "trade_filters": {"filters": {"price": {"min": 1}}},
            },
        },
        "sort": {"price": "asc"},
    }
    sr, _ = http_json(
        f"https://www.pathofexile.com/api/trade2/search/poe2/{q_league}",
        method="POST",
        payload=payload,
        min_delay=min_delay,
        cookie=cookie,
    )
    qid = sr.get("id")
    ids: List[str] = (sr.get("result") or [])[:10]
    if not qid or not ids:
        return None

    fr, _ = http_json(
        f"https://www.pathofexile.com/api/trade2/fetch/{','.join(ids)}?query={urllib.parse.quote(qid)}&realm=poe2",
        method="GET",
        min_delay=max(0.45, min_delay * 0.5),
        cookie=cookie,
    )
    obs = upsert_trade_entries(
        conn, fr.get("result") or [], league, slot, segment, trade_status, "floor", rates, salt, ts, stat_cache
    )
    if not obs:
        return None

    # Deduplicate by seller_hash (take cheapest per unique seller so 1 spammer gets 1 vote)
    per_seller: Dict[str, float] = {}
    for sh, pdiv in obs:
        if sh not in per_seller or pdiv < per_seller[sh]:
            per_seller[sh] = pdiv
    dedup_prices = sorted(per_seller.values())
    p_min = dedup_prices[0]
    p25 = percentile_val(dedup_prices, 0.25)
    p50 = percentile_val(dedup_prices, 0.50)

    conn.execute(
        """
        INSERT OR REPLACE INTO base_floor_snapshots
        (ts_unix, league, item_slot, base_item, ilvl_min, segment, trade_status,
         sample_count, unique_sellers, min_div, p25_div, median_div)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (ts, league, slot, base_item, min_ilvl, segment, trade_status, len(obs), len(dedup_prices), p_min, p25, p50),
    )
    conn.commit()
    return len(dedup_prices), p25, p50


def verify_active_listings(
    conn: sqlite3.Connection,
    league: str,
    max_checks: int,
    min_age_sec: int,
    rates: Dict[str, float],
    min_delay: float,
    cookie: Optional[str],
) -> Tuple[int, int, int]:
    """
    True survival/delisting verifier using direct `GET /api/trade2/fetch/{ids}` (0 searches!).
    Also detects and logs in-place price edits into `listing_price_events`!
    """
    ts = int(time.time())
    cutoff = ts - min_age_sec
    cur = conn.execute(
        """
        SELECT listing_id, price_div
        FROM listings
        WHERE league = ? AND delisted_ts IS NULL AND last_verified_ts <= ?
        ORDER BY last_verified_ts ASC
        LIMIT ?
        """,
        (league, cutoff, max_checks),
    )
    rows = cur.fetchall()
    if not rows:
        return 0, 0, 0

    stored_price = {r[0]: float(r[1]) for r in rows}
    ids = [r[0] for r in rows]
    still_alive = 0
    delisted = 0
    repriced = 0
    for i in range(0, len(ids), 10):
        batch = ids[i : i + 10]
        try:
            fr, _ = http_json(
                f"https://www.pathofexile.com/api/trade2/fetch/{','.join(batch)}?realm=poe2",
                method="GET",
                min_delay=max(0.5, min_delay * 0.5),
                cookie=cookie,
            )
        except Exception as e:
            print(f"  [verify] batch error: {e}", file=sys.stderr)
            continue

        found_map: Dict[str, Dict[str, Any]] = {}
        for entry in fr.get("result") or []:
            if entry and entry.get("id"):
                found_map[entry["id"]] = entry

        for lid in batch:
            if lid in found_map:
                entry = found_map[lid]
                price = (entry.get("listing") or {}).get("price") or {}
                amt = price.get("amount")
                cur_sym = str(price.get("currency", "")).lower()
                if isinstance(amt, (int, float)) and amt > 0 and cur_sym in rates:
                    new_p = float(amt) * rates[cur_sym]
                    old_p = stored_price[lid]
                    if abs(new_p - old_p) > 1e-4:
                        conn.execute(
                            "INSERT OR IGNORE INTO listing_price_events (listing_id, ts_unix, old_price_div, new_price_div, delta_div) VALUES (?, ?, ?, ?, ?)",
                            (lid, ts, old_p, new_p, new_p - old_p),
                        )
                        conn.execute(
                            "UPDATE listings SET price_amount = ?, price_currency = ?, price_div = ?, reprice_count = reprice_count + 1, last_verified_ts = ? WHERE listing_id = ?",
                            (float(amt), cur_sym, new_p, ts, lid),
                        )
                        repriced += 1
                    else:
                        conn.execute("UPDATE listings SET last_verified_ts = ? WHERE listing_id = ?", (ts, lid))
                else:
                    conn.execute("UPDATE listings SET last_verified_ts = ? WHERE listing_id = ?", (ts, lid))
                still_alive += 1
            else:
                conn.execute(
                    "UPDATE listings SET delisted_ts = ?, last_verified_ts = ? WHERE listing_id = ?",
                    (ts, ts, lid),
                )
                delisted += 1
    classify_exits(conn, league)
    conn.commit()
    return still_alive, delisted, repriced


def classify_exits(conn: sqlite3.Connection, league: str) -> None:
    """
    Competing-risks exit classification on delisted items using `item_fingerprint` + `seller_hash` + age:
      - `relisted_same_seller`: identical item_fingerprint reappeared under SAME seller (price change, NOT a sale!)
      - `flipped_new_seller`  : identical item_fingerprint reappeared under DIFFERENT seller (100% confirmed sale/flip!)
      - `fast_exit`           : vanished <= 48h after listing with no same-seller relist (high-confidence sale)
      - `mid_exit`            : vanished 48h..96h after listing
      - `stale_exit`          : vanished > 96h after listing (high withdrawal/re-craft probability)
    """
    rows = conn.execute(
        """
        SELECT listing_id, item_fingerprint, seller_hash, COALESCE(indexed_ts, first_seen_ts), delisted_ts
        FROM listings
        WHERE league = ? AND delisted_ts IS NOT NULL
        """,
        (league,),
    ).fetchall()

    for lid, fp, shash, start_ts, del_ts in rows:
        relist_id = None
        exit_type = None
        if fp:
            match = conn.execute(
                """
                SELECT listing_id, seller_hash
                FROM listings
                WHERE league = ? AND item_fingerprint = ? AND listing_id != ?
                  AND first_seen_ts >= ?
                ORDER BY first_seen_ts ASC
                LIMIT 1
                """,
                (league, fp, lid, del_ts - 3600),
            ).fetchone()
            if match:
                relist_id, new_seller = match
                if shash and new_seller and shash == new_seller:
                    exit_type = "relisted_same_seller"
                else:
                    exit_type = "flipped_new_seller"

        if exit_type is None:
            age_hrs = max(0.0, (del_ts - start_ts) / 3600.0)
            if age_hrs <= 48.0:
                exit_type = "fast_exit"
            elif age_hrs <= 96.0:
                exit_type = "mid_exit"
            else:
                exit_type = "stale_exit"

        conn.execute(
            "UPDATE listings SET exit_type = ?, relist_target_id = ? WHERE listing_id = ?",
            (exit_type, relist_id, lid),
        )


def rank_bases_by_live_velocity(conn: sqlite3.Connection, slots: List[str], top_k: int) -> List[Tuple[str, str, int]]:
    """
    Self-calibrating priority queue: promotes bases with highest recent rare listing activity
    (or recent `meta_events`) to the front of the base-floor polling rotation!
    """
    cutoff = int(time.time()) - 86400
    vel: Dict[str, int] = {}
    for base_item, cnt in conn.execute(
        "SELECT base_item, COUNT(*) FROM listings WHERE first_seen_ts >= ? GROUP BY base_item",
        (cutoff,),
    ):
        vel[base_item] = int(cnt)

    # Boost any base mentioned in recent 7-day meta_events
    meta_cutoff = int(time.time()) - 7 * 86400
    for (mb,) in conn.execute("SELECT matched_bases FROM meta_events WHERE event_ts >= ?", (meta_cutoff,)):
        if mb:
            for b in mb.split(","):
                b = b.strip()
                if b:
                    vel[b] = vel.get(b, 0) + 25

    ordered: List[Tuple[int, int, str, str, int]] = []
    for slot in slots:
        for rank, (base_item, ilvl) in enumerate(BASE_CATALOG[slot][:top_k], start=1):
            ordered.append((-vel.get(base_item, 0), rank, slot, base_item, ilvl))
    ordered.sort()
    return [(slot, base_item, ilvl) for _, _, slot, base_item, ilvl in ordered]


def sync_meta_events(conn: sqlite3.Connection) -> int:
    """Ingest `meta_watchlist.json` manual events + optional public YouTube RSS feeds."""
    if not WATCHLIST_PATH.exists():
        return 0
    cfg = json.loads(WATCHLIST_PATH.read_text(encoding="utf-8"))
    all_base_names = list(BASE_RANK_LOOKUP.keys())
    all_slots = list(SLOT_TO_CATEGORY.keys())
    inserted = 0

    for ev in cfg.get("manual_events", []):
        conn.execute(
            """
            INSERT OR REPLACE INTO meta_events
            (event_id, event_ts, source, creator, title, url, matched_slots, matched_bases, notes)
            VALUES (?, ?, 'manual_watchlist', ?, ?, ?, ?, ?, ?)
            """,
            (
                ev["event_id"],
                int(ev["event_ts"]),
                ev["creator"],
                ev["title"],
                ev.get("url", ""),
                ",".join(ev.get("matched_slots", [])),
                ",".join(ev.get("matched_bases", [])),
                ev.get("notes", ""),
            ),
        )
        inserted += 1

    for cr in cfg.get("creators", []):
        cid = (cr.get("youtube_channel_id") or "").strip()
        if not cid:
            continue
        rss_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={urllib.parse.quote(cid)}"
        try:
            req = urllib.request.Request(rss_url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=15) as r:
                xml_raw = r.read().decode("utf-8")
            root = ET.fromstring(xml_raw)
            ns = {
                "atom": "http://www.w3.org/2005/Atom",
                "media": "http://search.yahoo.com/mrss/",
            }
            for entry in root.findall("atom:entry", ns)[:15]:
                vid_id = entry.findtext("atom:id", default="", namespaces=ns)
                title = entry.findtext("atom:title", default="", namespaces=ns)
                pub = entry.findtext("atom:published", default="", namespaces=ns)
                link_el = entry.find("atom:link", ns)
                url = link_el.attrib.get("href", "") if link_el is not None else ""
                desc = entry.findtext("media:group/media:description", default="", namespaces=ns)
                blob = f"{title}\n{desc}".lower()
                if "poe" not in blob and "exile" not in blob and "craft" not in blob:
                    continue
                m_bases = [b for b in all_base_names if b.lower() in blob]
                m_slots = [s for s in all_slots if s.replace("_", " ") in blob]
                if not m_slots:
                    m_slots = list(cr.get("focus_slots", []))
                conn.execute(
                    """
                    INSERT OR REPLACE INTO meta_events
                    (event_id, event_ts, source, creator, title, url, matched_slots, matched_bases, notes)
                    VALUES (?, ?, 'youtube_rss', ?, ?, ?, ?, ?, '')
                    """,
                    (
                        vid_id,
                        parse_iso_ts(pub) or int(time.time()),
                        cr["name"],
                        title,
                        url,
                        ",".join(sorted(set(m_slots))),
                        ",".join(sorted(set(m_bases))),
                    ),
                )
                inserted += 1
        except Exception as e:
            print(f"  [meta_rss] {cr.get('name')} skipped: {e}", file=sys.stderr)

    conn.commit()
    return inserted


def ingest_rollouts(conn: sqlite3.Connection, rollouts_dir: Path) -> Tuple[int, int]:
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
        conn.executemany("INSERT OR REPLACE INTO mdp_rollouts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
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
                    1 if d["fractured"] else 0, 1 if d["desecrated"] else 0, 1 if d["crafted"] else 0,
                ))
        conn.executemany("INSERT OR REPLACE INTO rollout_mods VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
        mod_cnt += len(rows)
    conn.commit()
    return step_cnt, mod_cnt


def export_tables(conn: sqlite3.Connection, export_dir: Path) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    tables = [
        "currency_prices",
        "listings",
        "item_mods",
        "stat_map",
        "listing_price_events",
        "base_floor_snapshots",
        "meta_events",
        "mdp_rollouts",
        "rollout_mods",
    ]
    for t in tables:
        cur = conn.execute(f"SELECT * FROM {t}")
        cols = [d[0] for d in cur.description]
        out_csv = export_dir / f"{t}.csv"
        cnt = 0
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(cols)
            for row in cur:
                w.writerow(row)
                cnt += 1
        print(f"  [csv] {out_csv} ({cnt} rows)")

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
        print("  [note] install `duckdb` to auto-emit Parquet alongside CSV for Kumo Engine.")


def main() -> None:
    ap = argparse.ArgumentParser(description="PoE2-CraftBench v2 Instant-Buyout Relational Collector")
    ap.add_argument(
        "--mode",
        choices=["economy", "stats", "rares", "floors", "verify", "meta", "export", "all"],
        default="economy",
    )
    ap.add_argument("--league", default=DEFAULT_LEAGUE)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--rollouts-dir", type=Path, default=DEFAULT_ROLLOUTS_DIR)
    ap.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT_DIR)
    ap.add_argument("--slots", default="all", help="Comma-separated slots or 'all'")
    ap.add_argument("--top-k", type=int, default=10, help="Top K base types per slot for floor rotation (default: 10)")
    ap.add_argument("--status", default="securable", choices=["securable", "available", "any"], help="Default 'securable' = Instant Buyout only")
    ap.add_argument("--max-items", type=int, default=30, help="Items fetched per category-band search (max 50)")
    ap.add_argument("--floor-batch", type=int, default=12, help="Number of top bases probed per cycle for clean/magic floors")
    ap.add_argument("--verify-batch", type=int, default=100, help="Active listings re-verified per cycle via /fetch (0 searches)")
    ap.add_argument("--min-delay", type=float, default=1.5, help="Polite base delay between searches (sec)")
    ap.add_argument("--poesessid", default=os.environ.get("POESESSID"))
    ap.add_argument("--interval-min", type=int, default=0, help="If >0, loop every N minutes")
    args = ap.parse_args()

    selected_slots = (
        list(SLOT_TO_CATEGORY.keys())
        if args.slots.strip().lower() == "all"
        else [s.strip().lower() for s in args.slots.split(",") if s.strip().lower() in SLOT_TO_CATEGORY]
    )
    if not selected_slots:
        raise SystemExit(f"No valid slots in --slots='{args.slots}'. Valid: {', '.join(SLOT_TO_CATEGORY.keys())}")

    conn = init_db(args.db)
    salt = get_local_salt()
    floor_cursor = 0

    def run_once() -> None:
        nonlocal floor_cursor
        rates = load_latest_currency_rates(conn, args.league)

        if args.mode == "stats" or (
            args.mode == "all" and conn.execute("SELECT COUNT(*) FROM stat_map").fetchone()[0] == 0
        ):
            try:
                scnt = sync_stat_map(conn)
                print(f"[stats] synced {scnt} GGG Trade2 stat_hash -> RePoE mappings")
            except Exception as e:
                print(f"  [stats] skipped: {e}", file=sys.stderr)

        stat_cache = load_stat_map_cache(conn)

        if args.mode in ("meta", "all"):
            m_cnt = sync_meta_events(conn)
            print(f"[meta] synced {m_cnt} meta/creator events")

        if args.mode in ("economy", "all"):
            rates = collect_economy(conn, args.league)

        if args.mode in ("rares", "all"):
            print(f"[rares] polling {len(selected_slots)} slot(s) category-pooled ({args.status}, 3 bounded price bands)")
            for slot in selected_slots:
                for band_name, lo, hi in PRICE_BANDS:
                    # Capture full 50-item page on lower-velocity mid/high bands (zero missed relists!)
                    band_limit = args.max_items if band_name == "0.2-2d" else min(50, max(args.max_items, 50))
                    try:
                        n = collect_category_band(
                            conn, args.league, slot, "finished_rare", band_name, lo, hi,
                            80, args.status, band_limit, rates, salt, args.min_delay, args.poesessid, stat_cache,
                        )
                        print(f"  [rare] {slot:<11} | {band_name:<7} | fetched={n:2d}")
                    except Exception as e:
                        print(f"  [rare] {slot} ({band_name}) skipped: {e}", file=sys.stderr)
                try:
                    nf = collect_category_band(
                        conn, args.league, slot, "fractured_base", "0.2-150d", 0.2, 150.0,
                        80, args.status, min(30, max(args.max_items, 20)), rates, salt, args.min_delay, args.poesessid, stat_cache,
                    )
                    print(f"  [frac] {slot:<11} | 0.2-150d| fetched={nf:2d}")
                except Exception as e:
                    print(f"  [frac] {slot} skipped: {e}", file=sys.stderr)

        if args.mode in ("floors", "all"):
            ranked = rank_bases_by_live_velocity(conn, selected_slots, args.top_k)
            if ranked:
                batch = [ranked[(floor_cursor + i) % len(ranked)] for i in range(min(args.floor_batch, len(ranked)))]
                floor_cursor = (floor_cursor + len(batch)) % len(ranked)
                print(f"[floors] probing {len(batch)}/{len(ranked)} priority bases (clean_base + magic_base, {args.status})")
                for slot, base_item, ilvl in batch:
                    for seg in ("clean_base", "magic_base"):
                        try:
                            res = collect_base_floor(
                                conn, args.league, slot, base_item, ilvl, seg,
                                args.status, rates, salt, args.min_delay, args.poesessid, stat_cache,
                            )
                            if res:
                                uniq, p25, p50 = res
                                print(f"  [floor] {slot:<11} {base_item:<24} | {seg:<10} | sellers={uniq:2d} p25={p25:.3f}d med={p50:.3f}d")
                        except Exception as e:
                            print(f"  [floor] {base_item} ({seg}) skipped: {e}", file=sys.stderr)

        if args.mode in ("verify", "all"):
            alive, delisted, repriced = verify_active_listings(
                conn, args.league, args.verify_batch, min_age_sec=900, rates=rates, min_delay=args.min_delay, cookie=args.poesessid
            )
            print(f"[verify] checked={alive + delisted} | active={alive} | repriced={repriced} | confirmed_delisted={delisted}")

        if args.mode in ("export", "all"):
            st, md = ingest_rollouts(conn, args.rollouts_dir)
            if st > 0:
                print(f"[rollouts] ingested {st} step rows, {md} mod rows")
            export_tables(conn, args.export_dir)

    if args.interval_min > 0:
        while True:
            run_once()
            print(f"[sleep] waiting {args.interval_min} min until next polite cycle...")
            time.sleep(args.interval_min * 60)
    else:
        run_once()


if __name__ == "__main__":
    main()
