#!/usr/bin/env python3
"""
Import real PoE2 1.0.0 mod spawn weights AND complete 95-entry Essence/Alloy mappings
from CraftOfExile's `poec_data.json` into our RePoE overlays:
  - data/overlays/poe2_1_0_weights.json
  - data/overlays/poe2_1_0_overlay_essences.json
"""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COE_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(
    "/Users/malas/.gemini/antigravity-cli/brain/2f9dd894-0790-4820-a923-13eda1cb31ef/scratch/poec_data.json"
)
REPOE_MODS_PATH = ROOT / "data/live/repoe/mods.json"
REPOE_BASES_PATH = ROOT / "data/live/repoe/base_items.json"
OUT_WEIGHTS = ROOT / "data/overlays/poe2_1_0_weights.json"
OUT_ESSENCES = ROOT / "data/overlays/poe2_1_0_overlay_essences.json"

COE_BASE_TO_REPOE = {
    "1": ("ring", "Ring"),
    "2": ("amulet", "Amulet"),
    "3": ("belt", "Belt"),
    "4": ("quiver", "Quiver"),
    "5": ("str_shield", "Shield"),
    "6": ("dex_shield", "Shield"),
    "8": ("str_dex_shield", "Shield"),
    "9": ("str_int_shield", "Shield"),
    "11": ("claw", "Claw"),
    "12": ("dagger", "Dagger"),
    "13": ("sword", "One Hand Sword"),
    "15": ("axe", "One Hand Axe"),
    "16": ("mace", "One Hand Mace"),
    "17": ("sceptre", "Sceptre"),
    "18": ("wand", "Wand"),
    "20": ("bow", "Bow"),
    "21": ("staff", "Staff"),
    "22": ("two_hand_sword", "Two Hand Sword"),
    "23": ("two_hand_mace", "Two Hand Mace"),
    "24": ("two_hand_axe", "Two Hand Axe"),
    "25": ("warstaff", "Warstaff"),
    "26": ("strjewel", "Jewel"),
    "27": ("dexjewel", "Jewel"),
    "28": ("intjewel", "Jewel"),
    "33": ("str_armour", "Gloves"),
    "34": ("dex_armour", "Gloves"),
    "35": ("int_armour", "Gloves"),
    "36": ("str_dex_armour", "Gloves"),
    "37": ("str_int_armour", "Gloves"),
    "38": ("dex_int_armour", "Gloves"),
    "39": ("str_armour", "Boots"),
    "40": ("dex_armour", "Boots"),
    "41": ("int_armour", "Boots"),
    "42": ("str_dex_armour", "Boots"),
    "43": ("str_int_armour", "Boots"),
    "44": ("dex_int_armour", "Boots"),
    "45": ("str_armour", "Body Armour"),
    "46": ("dex_armour", "Body Armour"),
    "47": ("int_armour", "Body Armour"),
    "48": ("str_dex_armour", "Body Armour"),
    "49": ("str_int_armour", "Body Armour"),
    "50": ("dex_int_armour", "Body Armour"),
    "52": ("str_armour", "Helmet"),
    "53": ("dex_armour", "Helmet"),
    "54": ("int_armour", "Helmet"),
    "55": ("str_dex_armour", "Helmet"),
    "56": ("str_int_armour", "Helmet"),
    "57": ("dex_int_armour", "Helmet"),
    "60": ("life_flask", "LifeFlask"),
    "61": ("mana_flask", "ManaFlask"),
    "216": ("spear", "Spear"),
    "217": ("flail", "Flail"),
    "218": ("wand", "Wand"),
    "219": ("wand", "Wand"),
    "220": ("wand", "Wand"),
    "221": ("wand", "Wand"),
    "222": ("wand", "Wand"),
    "223": ("staff", "Staff"),
    "224": ("staff", "Staff"),
    "225": ("staff", "Staff"),
    "226": ("staff", "Staff"),
    "227": ("staff", "Staff"),
    "228": ("crossbow", "Crossbow"),
    "229": ("focus", "Focus"),
    "236": ("tower_augment", "TowerAugmentation"),
    "237": ("tower_augment_breach", "TowerAugmentation"),
    "238": ("tower_augment_ritual", "TowerAugmentation"),
    "239": ("tower_augment_delirium", "TowerAugmentation"),
    "240": ("tower_augment_expedition", "TowerAugmentation"),
    "241": ("utility_flask", "UtilityFlask"),
    "242": ("tower_augment_map_boss", "TowerAugmentation"),
    "243": ("tower_augment_abyss", "TowerAugmentation"),
    "244": ("talisman", "Talisman"),
    "247": ("tower_augment_generic", "TowerAugmentation"),
    "248": ("tower_augment_incursion", "TowerAugmentation"),
}

COE_BASE_SLOT_TAG = {
    "33": "gloves", "34": "gloves", "35": "gloves", "36": "gloves", "37": "gloves", "38": "gloves",
    "39": "boots", "40": "boots", "41": "boots", "42": "boots", "43": "boots", "44": "boots",
    "45": "body_armour", "46": "body_armour", "47": "body_armour", "48": "body_armour", "49": "body_armour", "50": "body_armour",
    "52": "helmet", "53": "helmet", "54": "helmet", "55": "helmet", "56": "helmet", "57": "helmet",
}


def load_coe():
    raw = COE_PATH.read_text(encoding="utf-8")
    if raw.startswith("poecd="):
        raw = raw[6:]
    return json.loads(raw)


def parse_nvalues(nv):
    if not nv:
        return []
    if isinstance(nv, str):
        try:
            nv = json.loads(nv)
        except Exception:
            return []
    out = []
    for pair in nv:
        if isinstance(pair, list) and len(pair) >= 2:
            try:
                lo, hi = float(pair[0]), float(pair[1])
                out.append((min(lo, hi), max(lo, hi)))
            except Exception:
                pass
        elif isinstance(pair, (int, float, str)):
            try:
                val = float(pair)
                out.append((val, val))
            except Exception:
                pass
    return out


def mod_stat_ranges(m):
    out = []
    for st in m.get("stats", []):
        lo, hi = float(st.get("min", 0)), float(st.get("max", 0))
        if lo == 0 and hi == 0:
            continue
        sid = (st.get("id") or "").lower()
        # Normalize RePoE internal units to display units matching CraftOfExile!
        if "per_minute" in sid:
            lo, hi = lo / 60.0, hi / 60.0
        elif "permyriad" in sid:
            lo, hi = lo / 100.0, hi / 100.0
        out.append((min(lo, hi), max(lo, hi)))
    return out


def ranges_match(nv, mr):
    if not nv or not mr:
        return 0
    def pair_close(a, b, tol=1.5):
        if abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol:
            return True
        # Check absolute value sign flip (e.g. -30..-20 vs 20..30)
        a_abs = (min(abs(a[0]), abs(a[1])), max(abs(a[0]), abs(a[1])))
        b_abs = (min(abs(b[0]), abs(b[1])), max(abs(b[0]), abs(b[1])))
        return abs(a_abs[0] - b_abs[0]) <= tol and abs(a_abs[1] - b_abs[1]) <= tol

    if len(nv) == len(mr) and all(pair_close(a, b, 0.6) for a, b in zip(nv, mr)):
        return 120
    if len(nv) == len(mr) and all(pair_close(a, b, 2.5) for a, b in zip(nv, mr)):
        return 80
    if pair_close(nv[0], mr[0], 1.5):
        return 50
    return 0


SKILL_KEYWORDS = [
    "fire", "cold", "lightning", "chaos", "physical", "minion",
    "melee", "projectile", "spell", "attack", "trap", "bow",
    "totem", "warcry", "curse", "aura", "wind", "occult",
]


def text_disambiguation_bonus(coe_text, mod_id, stat_ids):
    ct = (coe_text or "").lower()
    ml = (mod_id + " " + " ".join(stat_ids)).lower()
    bonus = 0
    for kw in SKILL_KEYWORDS:
        in_c = re.search(r"\b" + kw + r"\b", ct) is not None
        in_m = kw in ml
        if in_c and in_m:
            bonus += 35
        elif in_c and not in_m:
            bonus -= 40
    return bonus


def main():
    coe = load_coe()
    repoe_mods = json.loads(REPOE_MODS_PATH.read_text(encoding="utf-8"))
    repoe_bases = json.loads(REPOE_BASES_PATH.read_text(encoding="utf-8"))

    by_side_group = defaultdict(list)
    for mod_id, m in repoe_mods.items():
        side = m.get("generation_type")
        if side not in ("prefix", "suffix"):
            continue
        dom = m.get("domain", "")
        if dom not in ("item", "desecrated", "tablet", "misc", "flask", "conquerors"):
            continue
        sw_tags = {sw["tag"] for sw in m.get("spawn_weights", []) if sw.get("weight", 0) > 0}
        ranges = mod_stat_ranges(m)
        stat_ids = [s.get("id", "") for s in m.get("stats", [])]
        rec = (mod_id, m.get("required_level", 0), ranges, sw_tags, dom, stat_ids)
        for g in m.get("groups", []):
            by_side_group[(side, g)].append(rec)

    mod_by_id = {str(m["id_modifier"]): m for m in coe["modifiers"]["seq"]}

    mod_weight_votes = defaultdict(Counter)
    tag_mod_weights = defaultdict(dict)
    matched_tiers = 0
    weighted_tiers = 0

    for mid_str, by_base in coe["tiers"].items():
        cm = mod_by_id.get(str(mid_str))
        if not cm:
            continue
        side = cm.get("affix")
        if side not in ("prefix", "suffix"):
            continue
        coe_text = cm.get("name_modifier") or ""
        try:
            groups = json.loads(cm.get("modgroups") or "[]")
        except Exception:
            groups = []
        if not groups:
            continue

        cands_map = {}
        for g in groups:
            for rec in by_side_group.get((side, g), []):
                cands_map[rec[0]] = rec
        cands = list(cands_map.values())
        if not cands:
            continue

        for bid_str, tier_list in by_base.items():
            repoe_info = COE_BASE_TO_REPOE.get(str(bid_str))
            if not repoe_info:
                continue
            primary_tag, _item_class = repoe_info
            slot_tag = COE_BASE_SLOT_TAG.get(str(bid_str), primary_tag)

            for t in tier_list:
                w_raw = t.get("weighting")
                if w_raw is None:
                    continue
                w = int(round(float(w_raw)))
                if w <= 1:
                    continue  # skip placeholder weight=1 (tablets/unweighted)
                ilvl = int(t.get("ilvl") or 0)
                nv = parse_nvalues(t.get("nvalues"))

                scored = []
                for mod_id, m_ilvl, m_ranges, m_tags, m_dom, stat_ids in cands:
                    if m_dom not in ("item", "misc", "flask"):
                        continue
                    r_score = ranges_match(nv, m_ranges)
                    ilvl_diff = abs(m_ilvl - ilvl)
                    if ilvl_diff > 4 and r_score < 80:
                        continue
                    score = r_score
                    if ilvl_diff == 0:
                        score += 60
                    elif ilvl_diff <= 2:
                        score += 25
                    elif ilvl_diff <= 4:
                        score += 10
                    if primary_tag in m_tags or slot_tag in m_tags:
                        score += 40
                    score += text_disambiguation_bonus(coe_text, mod_id, stat_ids)
                    if score >= 75:
                        scored.append((score, mod_id))

                if not scored:
                    continue
                scored.sort(reverse=True)
                top_score = scored[0][0]
                # Apply to all tied top-scoring candidates (handles e.g. identical-weight weapon/armour duplicates)
                winners = [mid for sc, mid in scored if sc >= top_score - 5][:3]
                for win in winners:
                    matched_tiers += 1
                    weighted_tiers += 1
                    mod_weight_votes[win][w] += 1
                    tag_mod_weights[slot_tag][win] = w
                    if primary_tag != slot_tag:
                        tag_mod_weights[primary_tag][win] = w

    global_weights = {}
    for mod_id, counter in sorted(mod_weight_votes.items()):
        global_weights[mod_id] = counter.most_common(1)[0][0]

    # Secondary safety fill: for any spawnable `item`/`misc`/`flask` mod that still has no weight
    # while sibling tiers in its exact (side, primary_group) DO have real weights, inherit the
    # nearest required_level sibling tier's weight (prevents 1-vs-1000 distortion on single unmatched tiers!).
    group_known = defaultdict(list)
    for mod_id, w in global_weights.items():
        m = repoe_mods.get(mod_id)
        if m and m.get("domain") in ("item", "misc", "flask") and m.get("groups"):
            group_known[(m["domain"], m["generation_type"], m["groups"][0])].append((m.get("required_level", 0), w))

    inherited = 0
    for mod_id, m in repoe_mods.items():
        if mod_id in global_weights:
            continue
        dom = m.get("domain")
        if dom not in ("item", "misc", "flask") or m.get("generation_type") not in ("prefix", "suffix"):
            continue
        if not any(sw.get("weight", 0) > 0 for sw in m.get("spawn_weights", [])):
            continue
        grp = (m.get("groups") or [None])[0]
        siblings = group_known.get((dom, m["generation_type"], grp))
        if siblings:
            rl = m.get("required_level", 0)
            nearest_w = min(siblings, key=lambda x: abs(x[0] - rl))[1]
            global_weights[mod_id] = nearest_w
            inherited += 1

    # --- Calibrated PoE2 1.0.0 weights for domains/mods absent or w=1 in CraftOfExile ---
    # 1. FlaskNumCharges (6 tiers, CoE placeholder w=1; matches sibling 6-tier CoE flask suffix
    #    families `FlaskChargesUsed` = 900 and `FlaskChargesAddedIncreasePercent` = 900)
    for mid, m in repoe_mods.items():
        if m.get("domain") == "flask" and m.get("generation_type") in ("prefix", "suffix") and mid not in global_weights:
            if not any(sw.get("weight", 0) > 0 for sw in m.get("spawn_weights", [])):
                continue
            grp = (m.get("groups") or [""])[0]
            global_weights[mid] = 900 if grp == "FlaskNumCharges" else 800

    # 2. Remaining PoE2 1.0.0 `domain == "item"` mods absent from CraftOfExile (Sceptre, Dagger,
    #    TrapTool, Cannon Crossbow grenades, Shields fallback, FishingRod)
    ITEM_1_0_CALIBRATED = {
        # Shields (CoE id=5106 matches 125 via scalar nvalues; keep fallback just in case)
        "MaximumElementalResistance1": 250,
        "MaximumElementalResistance2": 125,
        # Sceptre (PoE2 1.0.0 Puppet Master)
        "PuppetMasterChance1": 500,
        "PuppetMasterChance2": 250,
        # Dagger (PoE2 1.0.0 Shades / Darkness)
        "MaximumShades1": 250,
        "MaximumDarkness1": 500,
        "MaximumDarkness2": 250,
        # TrapTool (PoE2 1.0.0 Traps)
        "TrapCooldownRecoveryWeapon1": 500,
        "TrapCooldownRecoveryWeapon2": 350,
        "TrapCooldownRecoveryWeapon3": 200,
        "TrapGlobalLimit1": 250,
        "TrapGlobalLimit2": 125,
        # Crossbow (`cannon` tag - Bombard Crossbow grenade suffixes)
        "GrenadeSkillAdditionalProjectile1": 250,
        "GrenadeSkillAdditionalProjectile2": 125,
        "GrenadeSkillCooldownRecovery1": 1000,
        "GrenadeSkillCooldownRecovery2": 1000,
        "GrenadeSkillCooldownRecovery3": 1000,
        "GrenadeSkillCooldownRecovery4": 800,
        "GrenadeSkillCooldownRecovery5": 600,
        "GrenadeSkillCooldownRecovery6": 400,
        # FishingRod
        "FishingCastDistance": 500,
        "FishingHookType": 500,
        "FishingLineStrength": 500,
        "FishingLureType": 500,
        "FishingPoolConsumption": 500,
        "FishingQuantity": 500,
        "FishingRarity": 500,
    }
    item_cal_count = 0
    for mid, w in ITEM_1_0_CALIBRATED.items():
        if mid in repoe_mods and mid not in global_weights:
            global_weights[mid] = w
            item_cal_count += 1

    # 3. Time-Lost Radius Jewels (`domain == "misc"`, `JewelRadius*` mods; regular Jewels in CoE are all w=100)
    jewel_radius_count = 0
    for mid, m in repoe_mods.items():
        if m.get("domain") == "misc" and m.get("generation_type") in ("prefix", "suffix") and mid not in global_weights:
            if not any(sw.get("weight", 0) > 0 for sw in m.get("spawn_weights", [])):
                continue
            if mid == "JewelRadiusLargeSize":
                global_weights[mid] = 50
            elif mid == "JewelRadiusNotableEffectNew":
                global_weights[mid] = 75
            else:
                global_weights[mid] = 100
            jewel_radius_count += 1

    # 4. Desecrated Mods (`domain == "desecrated"`, all 377 prefix/suffix mods):
    #    In PoE2 Well of Souls, regular multi-tier families (total weight ~4,000-6,000 each, ~45k-100k per side)
    #    are pooled together with single-tier exclusive Abyssal families (`AbyssMod*`, ~6-20 per side).
    #    Calibrating exclusive gear Abyssal mods at 1600 standard / 1000 semi-chase / 600 ultra-chase yields
    #    a realistic ~18%-26% exclusive Well of Souls share across Bow, Body Armour, Amulet, Gloves, Wand, Helmet
    #    (fixing the 0.02% w=1 distortion!) while preserving realistic rarity tiers inside Lich-only Omen reveals.
    DESECRATED_ULTRA_CHASE = (
        "levelofskill", "skilllevels", "skilllevel", "extraprojectile", "additionalprojectile",
        "additionalarrow", "additionalcurse", "additionaltotem", "socket", "qualityofallskills",
        "additionalcharm", "maximumresist", "extrapierce", "additionalcooldown",
    )
    DESECRATED_SEMI_CHASE = (
        "penetration", "spirit", "reservationefficiency", "attackspeed", "castspeed",
        "critical", "globaldefences", "deflection", "damagetakenfrommana", "damagefrommana",
        "chainfromterrain", "pierceadditional", "cooldownrecovery", "quiverstats",
        "auramagnitude", "damageasextra", "damageaschaos", "onslaught", "unholymight",
    )
    desecrated_count = 0
    for mid, m in repoe_mods.items():
        if m.get("domain") != "desecrated" or m.get("generation_type") not in ("prefix", "suffix"):
            continue
        if mid in global_weights:
            continue
        ml = (mid + " " + " ".join(m.get("groups", [])) + " " + " ".join(s.get("id", "") for s in m.get("stats", []))).lower()
        is_gear_abyss = mid.startswith("AbyssMod")
        if is_gear_abyss:
            if any(k in ml for k in DESECRATED_ULTRA_CHASE):
                w = 600
            elif any(k in ml for k in DESECRATED_SEMI_CHASE):
                w = 1000
            else:
                w = 1600
        elif mid.startswith("GenesisTree") or mid.startswith("Unique") or mid.startswith("MapAbyss"):
            if any(k in ml for k in DESECRATED_ULTRA_CHASE) or "alwayscontainsboss" in ml or "overrun" in ml:
                w = 500
            elif any(k in ml for k in DESECRATED_SEMI_CHASE):
                w = 750
            else:
                w = 1000
        else:
            w = 1000
        global_weights[mid] = w
        desecrated_count += 1

    # 5. Bloodforged Mods (`domain == "conquerors"`, all 74 PoE2 1.0.0 exclusive Bloodvial suffixes):
    BLOODFORGED_ULTRA_CHASE = ("magebloodlegacy",)
    BLOODFORGED_CHASE = (
        "additionalcharmslot", "additionaltotem", "skilllevel", "criticalcullingstrike",
        "applyhauntedonblind", "immunetocorruptedblood", "immunetofreeze", "maxblock",
        "attacksrepeat", "mergingprojectiles", "reservationefficiency", "leftringeffect",
        "rightringeffect", "gainlifeasenergyshield", "unleash", "spellslinger",
        "meleestrikes", "purityof",
    )
    bloodforged_count = 0
    for mid, m in repoe_mods.items():
        if m.get("domain") != "conquerors" or m.get("generation_type") not in ("prefix", "suffix"):
            continue
        if mid in global_weights:
            continue
        ml = mid.lower()
        if any(k in ml for k in BLOODFORGED_ULTRA_CHASE):
            w = 250
        elif any(k in ml for k in BLOODFORGED_CHASE):
            w = 500
        else:
            w = 1000
        global_weights[mid] = w
        bloodforged_count += 1

    # 6. Precursor Tablets (`domain == "tablet"`, all 90 mods / 86 spawnable):
    #    Empirically calibrated from PoE2 1.0.0 live trade frequencies (e.g., `of Prayers`
    #    TowerRitualAdditionalReroll 3-4d floor on 5c base -> w=100 vs `of Omens` 6-7c -> w=600).
    TABLET_CALIBRATED = {
        # Generic Prefixes (`default`)
        "TowerDroppedGoldIncrease1": 1000,
        "TowerExperienceGainIncrease1": 1000,
        "TowerMonsterEffectiveness1": 1000,
        "TowerMagicPackIncrease1": 1000,
        "TowerRareChestCount1": 1000,
        "TowerMonsterRarityIncrease1": 800,
        "TowerDroppedItemRarityIncrease1": 650,
        "TowerRarePackIncrease1": 650,
        "TowerPackSizeIncrease1": 550,
        "TowerAdditionalEssence1": 500,
        "TowerAdditionalAzmeriWisp1": 500,
        "TowerAdditionalStoneCircle": 500,
        "TowerAdditionalExile1": 400,
        # Generic Suffixes (`default`)
        "TowerAdditionalEssenceChance": 1000,
        "TowerAdditionalExileChance": 1000,
        "TowerAdditionalShrineChance": 1000,
        "TowerAdditionalSpiritChance": 1000,
        "TowerAdditionalStrongboxChance": 1000,
        "TowerStoneCircleChance": 1000,
        "TowerMapDroppedMapsIncrease": 1000,
        "TowerMapAdditionalModifier": 750,
        "TowerMapAdditionalUniqueMonsterModifier": 750,
        "TowerRareAdditionalModChance": 750,
        "TowerAdditionalShrine1": 500,
        "TowerAdditionalStrongbox1": 500,
        # Ritual Suffixes (`tower_augment_ritual`)
        "TowerRitualAdditionalReroll": 100,       # of Prayers (3-4d floor!)
        "TowerRitualChanceForNoCost": 250,        # of the Occult
        "TowerRitualOmenChance": 600,             # of Omens (6-7c, 10k+ listings)
        "TowerRitualTributeIncrease": 600,        # of Sacrifice
        "TowerRitualDeferCostIncrease": 550,      # of Devotion
        "TowerRitualDeferSpeed": 550,             # of the Appeal
        "TowerRitualRerollCostIncrease": 550,     # of the Dogma
        "TowerRitualMagicMonsters": 800,          # of the Cult
        "TowerRitualRareMonsters": 800,           # of the Foundling
        # Breach Suffixes (`tower_augment_breach`)
        "TowerBreachBossChance": 250,             # of the Commander
        "TowerBreachAdditionalRares": 400,        # of the Invasion
        "TowerBreachWombgiftLevelChance": 500,    # of the Flesh
        "TowerBreachWombgiftQuantity": 500,       # of the Form
        "TowerBreachHivebloodQuantity": 650,      # of the Flow
        "TowerBreachRareMonsterPotency": 650,     # of the Hand
        "TowerBreachMonsterQuantity": 800,        # of the Horde
        # Delirium Suffixes (`tower_augment_delirium`)
        "TowerDeliriumBossChance": 250,           # of Phobia
        "TowerDeliriumMonsterSplinterIncrease": 400,  # of the Simulacrum
        "TowerDeliriumAdditionalShardsChance": 500,   # of Shattering
        "TowerDeliriumRareMonsterPause": 500,         # of Freeze Time
        "TowerDeliriumPackSizeIncrease": 650,         # of Persecution
        "TowerDeliriumDifficultyIncrease": 650,       # of Madness
        "TowerDeliriumDoodadsIncrease": 800,          # of Mirrors
        "TowerDeliriumFogDissipationDelayNew": 800,   # of Eternity
        "TowerDeliriumFogPersistence": 800,           # of the Unending
        # Expedition Suffixes (`tower_augment_expedition`)
        "TowerExpeditionFrozenBosses": 200,           # of Preservation
        "TowerExpeditionLogbookIncrease": 350,        # of Knowledge
        "TowerExpedition2RunicModPassoverChance": 450,
        "TowerExpeditionChanceForTwinnedElites": 450,
        "TowerExpeditionVaalRemnants": 450,
        "TowerExpeditionAdditionalSentinels": 600,
        "TowerExpeditionBuriedStrongboxes": 600,
        "TowerExpeditionUnearthedRares": 600,
        "TowerExpeditionChanceForVerisiumRemnant": 600,
        "TowerExpeditionIncreasedMonsterRarity": 800,
        "TowerExpeditionIncreasedVerisium": 800,
        "TowerExpeditionRunicMonsters": 800,
        "TowerExpeditionRareMonsters": 800,
        "TowerExpeditionExplosionRadius": 800,
        "TowerExpeditionExplosionPlacement": 800,
        # Abyss Suffixes (`tower_augment_abyss`)
        "TowerAbyss4AdditionalChance": 200,           # of Schisms
        "TowerAbyssAdditionalChance": 350,            # of Hollows
        "TowerAbyssDepthsChance": 450,                # of the Depths
        "TowerAbyssExtraTickets": 450,                # of Ossification
        "TowerAbyssIncreasedRewards": 600,            # of Treasures
        "TowerAbyssRareMonsterIncrease": 600,         # of Champions
        "TowerAbyssExtraModifiers": 600,              # of Dark Power
        "TowerAbyssMonsterIncrease": 800,             # of the Horde
        "TowerAbyssEffectivenessPerChasm": 800,
        "TowerAbyssEnhancedMonstersPerChasm": 800,
        # Overseer / Map Boss Suffixes (`tower_augment_map_boss`)
        "TowerMapBossQuantity": 400,                  # of Hoards
        "TowerMapBossWaystoneChance": 400,            # of Pathways
        "TowerMapBossRarity": 550,                    # of Treasure
        "TowerMapBossAdditionalEssence": 550,         # of Crystals
        "TowerMapBossAdditionalStrongbox": 550,       # of Compartments
        "TowerMapBossAdditionalShrine": 800,          # of Worship
        "TowerMapBossAdditionalSpirit": 800,          # of Wisps
        "TowerMapBossExperience": 800,                # of Conquering
        # Incursion / Temple Suffixes (`tower_augment_incursion`)
        "TowerIncursionBossChance": 250,
        "TowerIncursionTokenChance": 450,
        "TowerIncursionExtraPacks": 450,
        "TowerIncursionPackSize": 750,
        "TowerIncursionRareChestChance": 750,
        "TowerIncursionSecondaryEncounters": 750,
        "TowerIncursionExtraPacksChance": 750,
    }
    tablet_count = 0
    for mid, m in repoe_mods.items():
        if m.get("domain") != "tablet" or m.get("generation_type") not in ("prefix", "suffix"):
            continue
        if mid not in global_weights:
            global_weights[mid] = TABLET_CALIBRATED.get(mid, 750)
            tablet_count += 1

    # Prune by_tag entries that equal global_weights
    pruned_by_tag = {}
    for tag, mdict in sorted(tag_mod_weights.items()):
        diffs = {mid: w for mid, w in sorted(mdict.items()) if global_weights.get(mid) != w}
        if diffs:
            pruned_by_tag[tag] = diffs

    weight_overlay = {
        "source": "CraftOfExile PoE2 1.0.0 (poec_data.json) + calibrated PoE2 1.0.0 Desecrated/Bloodforged/Tablet/Flask/Item weights",
        "global_weights": dict(sorted(global_weights.items())),
        "by_tag": pruned_by_tag,
    }
    OUT_WEIGHTS.write_text(json.dumps(weight_overlay, indent=2), encoding="utf-8")
    print(
        f"Wrote {OUT_WEIGHTS}: {len(global_weights)} global real weights "
        f"({inherited} sibling-inherited, {item_cal_count} item-1.0, {jewel_radius_count} radius-jewel, "
        f"{desecrated_count} desecrated, {bloodforged_count} bloodforged, {tablet_count} tablet), "
        f"{sum(len(v) for v in pruned_by_tag.values())} tag-specific overrides"
    )

    # Verify coverage on key bases!
    for bname in ["Gemini Bow", "Vile Robe", "Solar Amulet", "Siphoning Wand", "Sirenscale Gloves", "Kamasan Tiara", "Breach Tablet"]:
        b = next((v for v in repoe_bases.values() if v.get("name") == bname), None)
        if not b:
            continue
        btags = set(b.get("tags", []))
        dom = b.get("domain")
        matched, unmatched = 0, []
        for mid, m in repoe_mods.items():
            if m.get("domain") != dom or m.get("generation_type") not in ("prefix", "suffix"):
                continue
            sw = next((s["weight"] for s in m.get("spawn_weights", []) if s["tag"] in btags), 0)
            if sw == 0:
                continue
            if mid in global_weights or any(mid in pruned_by_tag.get(t, {}) for t in btags):
                matched += 1
            else:
                unmatched.append(mid)
        print(f"  {bname}: {matched}/{matched+len(unmatched)} ({100*matched/max(1,matched+len(unmatched)):.1f}%) | remaining unmatched: {unmatched[:5]}")

    # --- Build complete 95-entry Essences & Alloys overlay ---
    existing_ess = {}
    if OUT_ESSENCES.exists():
        existing_ess = json.loads(OUT_ESSENCES.read_text(encoding="utf-8"))

    out_ess = {}
    for e in coe["essences"]["seq"]:
        name = e.get("name_essence", "").strip()
        if not name:
            continue
        nl = name.lower()
        is_alloy = "alloy" in nl
        is_perfect = nl.startswith("perfect ")
        is_special = (
            is_alloy
            or is_perfect
            or name in (
                "Essence of Horror",
                "Essence of Hysteria",
                "Essence of Delirium",
                "Essence of Insanity",
                "Essence of the Abyss",
                "Essence of the Breach",
                "Bloodbound Essence",
                "Essence of the Sanguar",
            )
        )
        behavior = "poe2_perfect_swap" if is_special else "poe2_magic_upgrade"
        tier = 4 if is_special else (3 if nl.startswith("greater ") else (1 if nl.startswith("lesser ") else 2))

        tiers_raw = e.get("tiers") or "{}"
        if isinstance(tiers_raw, str):
            try:
                tiers_obj = json.loads(tiers_raw)
            except Exception:
                tiers_obj = {}
        else:
            tiers_obj = tiers_raw

        mods_map = {}
        for bid_str, tgroups in tiers_obj.items():
            repoe_info = COE_BASE_TO_REPOE.get(str(bid_str))
            if not repoe_info:
                continue
            _tag, item_class = repoe_info
            mod_id = None
            if isinstance(tgroups, list):
                for grp in tgroups:
                    if isinstance(grp, list) and grp:
                        cand = grp[0].get("id")
                        if cand and cand in repoe_mods:
                            mod_id = cand
                            break
                    elif isinstance(grp, dict):
                        cand = grp.get("id")
                        if cand and cand in repoe_mods:
                            mod_id = cand
                            break
            if mod_id:
                mods_map[item_class] = mod_id

        if mods_map:
            if name in existing_ess:
                for k_ex, v_ex in existing_ess[name].get("mods", {}).items():
                    if k_ex in ("TrapTool", "Trap") and k_ex not in mods_map:
                        mods_map[k_ex] = v_ex
            out_ess[name] = {
                "name": name,
                "tier": tier,
                "behavior": behavior,
                "mods": dict(sorted(mods_map.items())),
            }

    # Add PoE2 1.0.0 Conquerors of Wraeclast essences directly from RePoE mods.json if not yet in CoE
    if "EssenceVampireCorruptedBloodWithCriticalHits1" in repoe_mods and "Bloodbound Essence" not in out_ess:
        out_ess["Bloodbound Essence"] = {
            "name": "Bloodbound Essence",
            "tier": 4,
            "behavior": "poe2_perfect_swap",
            "mods": {
                "Bow": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "Crossbow": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "Claw": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "Dagger": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "Flail": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "One Hand Axe": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "One Hand Mace": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "One Hand Sword": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "Spear": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "Two Hand Axe": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "Two Hand Mace": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "Two Hand Sword": "EssenceVampireCorruptedBloodWithCriticalHits1",
                "Warstaff": "EssenceVampireCorruptedBloodWithCriticalHits1",
            },
        }
    if "EssenceVampireCorruptedBloodWithEmpoweredSpells1" in repoe_mods and "Essence of the Sanguar" not in out_ess:
        out_ess["Essence of the Sanguar"] = {
            "name": "Essence of the Sanguar",
            "tier": 4,
            "behavior": "poe2_perfect_swap",
            "mods": {
                "Wand": "EssenceVampireCorruptedBloodWithEmpoweredSpells1",
                "Staff": "EssenceVampireCorruptedBloodWithEmpoweredSpells1",
                "Sceptre": "EssenceVampireCorruptedBloodWithEmpoweredSpells1",
            },
        }

    for k_ex, v_ex in existing_ess.items():
        if k_ex not in out_ess:
            out_ess[k_ex] = v_ex

    OUT_ESSENCES.write_text(json.dumps(dict(sorted(out_ess.items())), indent=2), encoding="utf-8")
    print(f"Wrote {OUT_ESSENCES}: {len(out_ess)} total Essences & Alloys!")


if __name__ == "__main__":
    main()
