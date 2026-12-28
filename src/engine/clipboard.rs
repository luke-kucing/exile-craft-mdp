use std::collections::HashSet;

use anyhow::{Result, anyhow};
use serde::Serialize;

use crate::data::repoe::{AffixSide, ModDef};
use crate::data::spec::{CraftingMethod, ItemRarity};
use crate::engine::actions::{ActionEngine, TransitionKind};
use crate::engine::mod_pool::{GREATER_ORB_ILVL_FLOOR, ModPool, PERFECT_ORB_ILVL_FLOOR};
use crate::engine::state::{ConcreteItem, ConcreteMod, CraftState, CraftedSlot, DesecratedSlot};
use crate::solver::graph::MdpGraph;

/// Result of exact 1-step lookahead on a concrete pasted item.
#[derive(Debug, Clone, Serialize)]
pub struct NextActionAdvice {
    pub action_name: String,
    pub immediate_cost: f64,
    pub expected_total_remaining_cost: f64,
    pub notes: String,
}

/// Extract the clean core base name (e.g. `"Sirenscale Gloves (Katla's Gloom)"` -> `"Sirenscale Gloves"`).
fn base_name_core(name: &str) -> &str {
    name.split('(').next().unwrap_or(name).trim()
}

/// Extract all signed/unsigned integers appearing in a PoE mod stat line (e.g. `"+45% to Fire Resistance"` -> `[45]`).
fn extract_numbers(s: &str) -> Vec<i64> {
    let mut nums = Vec::new();
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if let Ok(v) = s[start..i].parse::<i64>() {
                nums.push(v);
            }
        } else {
            i += 1;
        }
    }
    nums
}

/// Score how well a real PoE stat line (lowercased, tags stripped) matches a `ModDef`.
/// Returns `Some(score)` if it semantically matches the mod's stat IDs or group, higher is better.
fn semantic_stat_score(clean_lower: &str, m: &ModDef, nums: &[i64]) -> Option<i32> {
    // Table of canonical PoE1/PoE2 stat-id / group -> required phrase keywords on real Ctrl+C lines.
    // Note: prevent false positives on hybrid/penetration/companion/minion mods via `forbid_group_pats`!
    let checks: &[(&[&str], &[&str], &[&str], &[&str])] = &[
        // (stat_id_or_group_substrings, forbid_group_substrings, all_required_phrases, forbidden_phrases)
        (&["ignite_magnitude", "ignitemagnitude"], &[], &["ignite magnitude"], &[]),
        (&["ailment_magnitude", "ailmentmagnitude", "ailmenteffect"], &["companion", "minion"], &["magnitude of ailments"], &["bleed", "poison", "ignite"]),
        (&["bleed_magnitude", "bleedmagnitude"], &[], &["magnitude of bleeding"], &[]),
        (&["poison_magnitude", "poisonmagnitude"], &[], &["magnitude of poison"], &[]),
        (&["damaging_ailments_faster", "fasterailments"], &[], &["damaging ailments", "faster"], &[]),
        (&["apply_haunted", "haunted"], &[], &["haunted"], &[]),
        (&["local_physical_damage_+%", "localphysicaldamagepercent"], &["accuracy", "hybrid"], &["increased physical damage"], &["accuracy"]),
        (&["hybrid_phys", "localincreasedphysicaldamagepercentandaccuracy"], &[], &["increased physical damage", "accuracy"], &[]),
        (&["local_added_phys", "localaddedphysicaldamage", "physicaldamage"], &["percent", "extra", "accuracy", "leech", "thorns", "reflect", "reduction", "overtime", "taken", "convert", "minion", "companion", "totem", "bleed", "poison"], &["adds", "physical damage"], &["to attacks"]),
        (&["attack_added_phys", "addedphysicaldamagetoattacks"], &[], &["adds", "physical damage to attacks"], &[]),
        (&["attack_added_fire", "addedfiredamagetoattacks"], &[], &["adds", "fire damage to attacks"], &[]),
        (&["attack_added_cold", "addedcolddamagetoattacks"], &[], &["adds", "cold damage to attacks"], &[]),
        (&["attack_added_light", "addedlightningdamagetoattacks"], &[], &["adds", "lightning damage to attacks"], &[]),
        (&["extra_phys", "gainextraphys", "to_gain_as_physical"], &[], &["as extra physical damage"], &[]),
        (&["extra_lightning", "gainextralightning", "to_gain_as_lightning"], &[], &["as extra lightning damage"], &[]),
        (&["trap_skills", "trapskilllevel", "trap_skill_gem_level"], &[], &["level of all", "trap skills"], &[]),
        (&["attack_skills", "attackskilllevel", "attack_skill_gem_level"], &[], &["level of all", "attack skills"], &[]),
        (&["melee_skills", "meleeskilllevel", "melee_skill_gem_level"], &[], &["level of all", "melee skills"], &[]),
        (&["lightning_spell_skills", "lightningspelllevel", "lightning_spell_skill_gem_level"], &[], &["level of all", "lightning spell skills"], &[]),
        (&["spell_skills", "spellskilllevel", "spell_skill_gem_level"], &["lightning", "fire", "cold", "chaos", "physical"], &["level of all", "spell skills"], &["lightning", "fire", "cold", "chaos"]),
        (&["base_maximum_life", "increasedlife"], &["defences", "hybrid", "regen", "leech"], &["maximum life"], &["energy shield", "armour", "evasion", "%"]),
        (&["base_maximum_mana", "increasedmana"], &["regen", "cost", "leech"], &["maximum mana"], &["%"]),
        (&["local_energy_shield_+%", "defencespercent", "maximum_energy_shield_+%", "globalenergyshieldpercent"], &["andlife", "anddefencepercent"], &["increased", "energy shield"], &["life", "stun"]),
        (&["local_energy_shield", "baselocaldefences"], &["percent", "andlife"], &["to maximum energy shield"], &["%"]),
        (&["hybrid_es_life", "hybriddefenceslife", "hybridenergyshield", "baselocaldefencesanddefencepercent"], &[], &["energy shield", "stun"], &[]),
        (&["hybrid_es_life", "hybriddefenceslife", "baselocaldefencesandlife"], &[], &["energy shield", "life"], &[]),
        (&["fire_res", "fireresistance"], &["penetration", "chaos", "minion", "companion"], &["fire resistance"], &["chaos", "penetrate"]),
        (&["cold_res", "coldresistance"], &["penetration", "chaos", "minion", "companion"], &["cold resistance"], &["chaos", "penetrate"]),
        (&["light_res", "lightningresistance"], &["penetration", "chaos", "minion", "companion"], &["lightning resistance"], &["chaos", "penetrate"]),
        (&["chaos_res", "chaosresistance"], &["penetration", "fire", "cold", "lightning", "minion"], &["chaos resistance"], &["fire", "cold", "lightning", "penetrate"]),
        (&["attack_speed", "increasedattackspeed"], &["companion", "minion", "totem", "onkill", "recently", "while"], &["increased attack speed"], &["companion", "minion", "on kill", "recently"]),
        (&["cast_speed", "castspeed"], &["companion", "minion"], &["increased cast speed"], &["companion", "minion"]),
        (&["crit_dmg", "criticaldamagebonus", "criticalstrikemultiplier"], &["companion", "minion"], &["critical damage bonus"], &[]),
        (&["crit_chance", "criticalstrikechance"], &["companion", "minion", "takecritical"], &["critical", "chance"], &["take"]),
        (&["accuracy", "increasedaccuracy"], &["physical", "lightradius"], &["to accuracy rating"], &["physical damage", "light radius"]),
        (&["rarity", "itemfoundrarity"], &[], &["rarity of items found"], &[]),
        (&["spirit", "increasedspirit", "basespirit"], &["reservation", "efficiency"], &["to spirit"], &["efficiency", "reservation"]),
        (&["spell_damage", "spelldamage"], &["companion", "minion"], &["increased spell damage"], &[]),
        (&["all_attributes", "allattributes"], &["requirements", "companion"], &["to all attributes"], &[]),
        (&["intelligence", "int"], &["requirements", "companion", "allattributes"], &["to intelligence"], &[]),
        (&["strength", "str"], &["requirements", "companion"], &["to strength"], &[]),
        (&["dexterity", "dex"], &["requirements", "companion"], &["to dexterity"], &[]),
        (&["impale", "bloodforgedimpaleextract"], &[], &["impale"], &[]),
        (&["essenceabyss", "essence_abyss_guaranteed_pick"], &[], &["mark of the abyssal lord"], &[]),
        (&["localmaximumquality", "local_maximum_quality"], &[], &["maximum quality"], &[]),
        // --- PoE2 Precursor Tablet Prefixes ---
        (&["mapmonstereffectiveness", "map_monster_potency"], &["breach", "abyss"], &["monster effectiveness"], &["breach", "abyss"]),
        (&["mapdroppeditemrarityincrease", "map_item_drop_rarity"], &["boss", "monolith", "exile", "torment"], &["increased rarity of items found in your maps"], &["boss"]),
        (&["mappacksizeincrease", "map_pack_size"], &["delirium", "incursion", "beacon", "shrine", "strongbox"], &["increased pack size"], &["delirium", "beacon", "vaal"]),
        (&["mapmagicpackincrease", "map_number_of_magic_packs"], &["rare", "ritual"], &["increased number of magic monsters"], &["rare", "ritual"]),
        (&["maprarepackincrease", "map_number_of_rare_packs"], &["magic", "ritual", "abyss", "breach"], &["increased number of rare monsters"], &["magic", "ritual", "abyss", "breach"]),
        (&["mapmonsterrarityincrease"], &["expedition"], &["magic and rare"], &["expedition"]),
        (&["mapdroppedgoldincrease", "map_extra_gold"], &[], &["gold"], &[]),
        (&["mapexperiencegainincrease", "map_experience_gain"], &["boss"], &["increased experience gain"], &["boss"]),
        (&["mapadditionalchests", "rare_chest_amount"], &["incursion"], &["additional rare chest"], &["vaal"]),
        (&["mapadditionalessence", "extra_monoliths"], &["chance", "boss"], &["additional essence"], &["chance", "boss"]),
        (&["mapadditionalazmeriwisp", "extra_torment_spirits"], &["chance", "boss"], &["azmeri wisp"], &["chance", "boss"]),
        (&["mapadditionalexile", "extra_exiles"], &["chance"], &["rogue exile"], &["chance"]),
        (&["mapadditionalstonecircle", "extra_stone_circles"], &["chance"], &["stone circle"], &["chance"]),
        // --- PoE2 Precursor Tablet Generic Suffixes ---
        (&["mapdroppedmapsincrease", "map_item_drop_chance"], &["boss", "monolith", "exile", "torment"], &["waystones found"], &["boss"]),
        (&["mapadditionalshrine", "shrine_chance"], &["boss"], &["shrine"], &["boss"]),
        (&["mapadditionalstrongbox", "strongbox_chance"], &["boss", "expedition"], &["strongbox"], &["boss", "expedition"]),
        (&["mapadditionalmodifier", "number_of_additional_mods"], &["unique", "rare"], &["additional modifier"], &["unique", "rare"]),
        // --- Breach Tablet Suffixes ---
        (&["breachhivebloodquantity", "breach_hiveblood"], &[], &["breach", "hiveblood"], &[]),
        (&["breachwombgiftquantity", "breach_wombgift_quantity"], &[], &["wombgift", "quantity"], &[]),
        (&["breachwombgiftlevelchance", "breach_wombgift_additional_item_level"], &[], &["wombgift", "level"], &[]),
        (&["breachbosschance", "breaches_to_contain_boss"], &[], &["breach", "boss"], &[]),
        (&["breachadditionalrares", "breach_enrage_x_additional_rare"], &[], &["breach", "rare monster"], &[]),
        (&["breachraremonsterpotency", "breach_rare_monster_potency"], &[], &["breach", "effectiveness"], &[]),
        (&["breachmonsterquantity", "breach_monster_quantity"], &[], &["breach", "monster density"], &[]),
        (&["breachmonsterquantity", "breach_monster_quantity"], &[], &["breaches", "increased", "monsters"], &["rare", "boss"]),
        // --- Delirium Tablet Suffixes ---
        (&["deliriummonstersplinterincrease", "delirium_splinter_stack_size"], &[], &["simulacrum splinter"], &[]),
        (&["deliriumfogdissipationdelay", "secondary_wave_delay"], &[], &["delirium", "before dissipating"], &[]),
        (&["deliriumfogpersistence", "secondary_wave_acceleration"], &[], &["delirium", "dissipate", "slower"], &[]),
        (&["deliriumdifficultyincrease", "encounter_monster_depth"], &[], &["delirium", "faster with distance"], &[]),
        (&["deliriumpacksizeincrease", "affliction_pack_size"], &[], &["delirium", "pack size"], &[]),
        (&["deliriumdoodadsincrease", "delirium_doodads"], &[], &["delirium", "fracturing mirror"], &[]),
        (&["deliriumraremonsterpause", "pauses_delirium_mirror_timer"], &[], &["pauses", "delirium"], &[]),
        (&["deliriumbosschance", "encounter_boss_chance"], &[], &["delirium", "unique boss"], &[]),
        (&["deliriumadditionalshardschance", "delirium_special_event"], &[], &["delirium", "additional", "reward"], &[]),
        // --- Ritual Tablet Suffixes ---
        (&["ritualtributeincrease", "ritual_tribute"], &["cost", "defer"], &["tribute"], &["cost", "defer"]),
        (&["ritualrerollcostincrease", "reroll_cost"], &[], &["rerolling favours", "less tribute"], &[]),
        (&["ritualdefercostincrease", "defer_reward_tribute_cost"], &[], &["deferring favours", "less tribute"], &[]),
        (&["ritualdeferspeed", "offered_again"], &[], &["deferred favours", "sooner"], &[]),
        (&["ritualadditionalreroll", "additional_reward_rerolls"], &[], &["reroll favours", "additional time"], &[]),
        (&["ritualchancefornocost", "cost_no_tribute"], &[], &["cost no tribute"], &[]),
        (&["ritualomenchance", "ritual_omen_chance"], &[], &["favours", "omens"], &[]),
        (&["ritualraremonsters", "ritual_magic_monsters"], &[], &["ritual", "magic monster"], &[]),
        (&["ritualmagicmonsters", "ritual_rare_monsters"], &[], &["ritual", "rare monster"], &[]),
        // --- Abyss Tablet Suffixes ---
        (&["abyssmonsterincrease", "abyss_monster_spawn_amount"], &[], &["abyss", "more monsters"], &[]),
        (&["abyssraremonsterincrease", "abyss_num_additional_rare"], &[], &["abyss", "additional rare"], &[]),
        (&["abyssenhancedmonstersperchasm", "potency_+%_per_chasm"], &[], &["abyss", "effectiveness"], &[]),
        (&["abyssdepthschance", "abyss_depths_chance"], &[], &["abyssal depths"], &[]),
        (&["abyssadditionalchance", "num_extra_abysses"], &["4"], &["additional abyss"], &["4"]),
        (&["abyss4additionalchance", "chance_for_4_additional_abysses"], &[], &["4 additional abyss"], &[]),
        (&["abyssincreasedrewards", "abyss_no_reward_chance"], &[], &["abyss", "reward"], &[]),
        (&["abyssextramodifiers", "abyssal_modifier_chance"], &[], &["abyssal modifier"], &[]),
        (&["abyssextratickets", "abyss_ticket_chance"], &[], &["abyss", "omen"], &[]),
        // --- Expedition / Overseer / Temple Tablet Suffixes ---
        (&["expeditionlogbookincrease", "logbook_chance"], &[], &["logbook"], &[]),
        (&["expeditionrunicmonsters", "elite_marker_count"], &[], &["runic monster"], &[]),
        (&["expeditionexplosionradius", "explosion_area"], &[], &["explosive radius"], &[]),
        (&["mapbossquantity", "boss_dropped_item_quantity"], &[], &["map boss", "quantity"], &[]),
        (&["mapbossrarity", "boss_item_rarity"], &[], &["map boss", "rarity"], &[]),
        (&["mapbossexperience", "boss_experience"], &[], &["map boss", "experience"], &[]),
        (&["mapbosswaystonechance", "boss_bonus_map_drop_chance"], &[], &["map boss", "waystone"], &[]),
        (&["incursionpacksize", "vaal_beacon_pack_size"], &[], &["beacon", "pack size"], &[]),
        (&["incursiontokenchance", "incursion_token_chance"], &[], &["temple", "chance"], &[]),
    ];

    let stat_ids: Vec<String> = m.stats.iter().map(|s| s.id.to_ascii_lowercase()).collect();
    let pg = m.primary_group.to_ascii_lowercase();
    let all_groups: Vec<String> = m.groups.iter().map(|g| g.to_ascii_lowercase()).collect();
    let id_lower = m.id.to_ascii_lowercase();

    let mut matched_semantic = false;
    for &(id_pats, forbid_group_pats, req_phrases, forbid_phrases) in checks {
        let forbidden_mod = forbid_group_pats.iter().any(|fp| {
            pg.contains(fp)
                || id_lower.contains(fp)
                || all_groups.iter().any(|g| g.contains(fp))
                || stat_ids.iter().any(|sid| sid.contains(fp))
        });
        if forbidden_mod {
            continue;
        }
        let mod_matches_rule = id_pats.iter().any(|p| {
            pg == *p
                || pg.contains(p)
                || all_groups.iter().any(|g| g == *p || g.contains(p))
                || stat_ids.iter().any(|sid| sid == *p || sid.contains(p))
        });
        if !mod_matches_rule {
            continue;
        }
        if req_phrases.iter().all(|ph| clean_lower.contains(ph))
            && !forbid_phrases.iter().any(|fb| clean_lower.contains(fb))
        {
            matched_semantic = true;
            break;
        }
    }

    if !matched_semantic {
        return None;
    }

    // Rank candidate tiers by how accurately the numeric values fall inside `m.stats[i].min..=max`!
    let mut score = 100i32;
    for (val, st) in nums.iter().copied().zip(m.stats.iter()) {
        let lo = st.min.min(st.max);
        let hi = st.min.max(st.max);
        if val >= lo && val <= hi {
            score += 100;
            // Prefer tighter range when two tiers overlap slightly.
            score -= ((hi - lo).min(50)) as i32 / 10;
        } else {
            let dist = if val < lo { lo - val } else { val - hi };
            score -= (dist.min(90)) as i32;
        }
    }
    Some(score)
}

/// Detect whether a line is a standard PoE metadata / property line (NOT an explicit affix).
fn is_metadata_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    let prefixes = [
        "item class:",
        "rarity:",
        "item level:",
        "quality:",
        "energy shield:",
        "armour:",
        "evasion rating:",
        "evasion:",
        "physical damage:",
        "elemental damage:",
        "chaos damage:",
        "critical hit chance:",
        "critical strike chance:",
        "attacks per second:",
        "weapon range:",
        "block chance:",
        "requirements:",
        "level:",
        "str:",
        "dex:",
        "int:",
        "sockets:",
        "note:",
        "stack size:",
        "requires level",
        "area level:",
        "waystone tier:",
        "uses remaining:",
        "can be used in",
        "right click",
        "cannot use this item",
        "place into",
    ];
    if prefixes.iter().any(|p| lower.starts_with(p)) {
        return true;
    }
    if lower.ends_with("(implicit)")
        || lower.ends_with("(enchant)")
        || lower.ends_with("(rune)")
        || lower.ends_with("(augmented)")
        || lower.starts_with("grants skill:")
    {
        return true;
    }
    matches!(
        lower.as_str(),
        "corrupted" | "mirrored" | "unidentified" | "split" | "synthesised" | "sanctified"
    )
}

/// Strip modifier annotation tags (`(fractured)`, `(crafted)`, `(desecrated)`, etc.) and return flags.
fn strip_mod_tags(line: &str) -> (String, bool, bool, bool) {
    let lower = line.to_ascii_lowercase();
    let fractured = lower.contains("(fractured)") || lower.contains("[fractured]");
    let crafted = lower.contains("(crafted)") || lower.contains("[crafted]");
    let desecrated = lower.contains("(desecrated)")
        || lower.contains("[desecrated]")
        || lower.contains("(veiled)")
        || lower.contains("[veiled]");

    let mut clean = line.to_string();
    for tag in [
        "(fractured)",
        "[fractured]",
        "(Fractured)",
        "[Fractured]",
        "(crafted)",
        "[crafted]",
        "(Crafted)",
        "[Crafted]",
        "(desecrated)",
        "[desecrated]",
        "(Desecrated)",
        "[Desecrated]",
        "(veiled)",
        "[veiled]",
        "(Veiled)",
        "[Veiled]",
    ] {
        clean = clean.replace(tag, "");
    }
    (clean.trim().to_string(), fractured, crafted, desecrated)
}

/// Match a single explicit mod line against `pool.all_mods`, prioritizing:
/// 1. Exact `mod_id` match
/// 2. Semantic stat-text + numeric value range match (resolves exact tier!)
/// 3. Exact affix display `name` or `primary_group` match (disambiguated by `desecrated`/`crafted` flag)
fn match_mod_line<'a>(
    clean: &str,
    pool: &'a ModPool,
    is_desecrated_tag: bool,
    is_crafted_tag: bool,
) -> Option<&'a ModDef> {
    // 1. Exact mod_id match (e.g. `PhysPctT2`, `GlovesIntT1`, `KatlaIgniteMagT1`)
    if let Some(m) = pool.all_mods.iter().find(|m| m.id.eq_ignore_ascii_case(clean)) {
        return Some(m);
    }

    let clean_lower = clean.to_ascii_lowercase();
    let nums = extract_numbers(clean);

    // 2. Semantic stat-text + numeric value range match (best score wins!)
    let mut best_sem: Option<(i32, &ModDef)> = None;
    for m in &pool.all_mods {
        if let Some(mut score) = semantic_stat_score(&clean_lower, m, &nums) {
            if is_desecrated_tag && m.is_desecrated {
                score += 40;
            } else if !is_desecrated_tag && m.is_desecrated {
                score -= 25;
            }
            if is_crafted_tag && m.is_essence_only {
                score += 40;
            } else if !is_crafted_tag && m.is_essence_only {
                score -= 25;
            }
            if m.is_bloodforged && !clean_lower.contains("bloodforged") && !clean_lower.contains("impale") {
                score -= 25;
            }
            if best_sem.is_none_or(|(bs, _)| score > bs) {
                best_sem = Some((score, m));
            }
        }
    }
    if let Some((_, m)) = best_sem {
        return Some(m);
    }

    // 3. Exact primary_group match (case-insensitive) or group substring (when user passes shorthand like `IncreasedLife`)
    let mut group_matches: Vec<&ModDef> = pool
        .all_mods
        .iter()
        .filter(|m| {
            m.primary_group.eq_ignore_ascii_case(clean)
                || (!m.name.is_empty() && m.name.eq_ignore_ascii_case(clean))
        })
        .collect();
    if group_matches.is_empty() {
        group_matches = pool
            .all_mods
            .iter()
            .filter(|m| {
                clean_lower.contains(&m.primary_group.to_ascii_lowercase())
                    || (!m.name.is_empty()
                        && m.name.len() >= 4
                        && clean_lower.contains(&m.name.to_ascii_lowercase()))
            })
            .collect();
    }
    if !group_matches.is_empty() {
        // Recognize shorthand tier suffix like `FireResistanceT2` -> requested tier 2.
        let requested_tier: Option<u32> = clean_lower
            .rfind('t')
            .and_then(|idx| {
                let tail = &clean_lower[idx + 1..];
                if !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()) {
                    tail.parse::<u32>().ok()
                } else {
                    None
                }
            });
        // Prefer exact shorthand tier or numeric range match if present, else deterministic T1-first sort.
        group_matches.sort_by(|a, b| {
            let bonus = |m: &ModDef| -> i32 {
                let mut s = 0;
                if is_desecrated_tag && m.is_desecrated {
                    s += 50;
                }
                if is_crafted_tag && m.is_essence_only {
                    s += 50;
                }
                if let Some(rt) = requested_tier
                    && m.tier == rt
                {
                    s += 150;
                }
                if let (Some(v), Some(st)) = (nums.first().copied(), m.stats.first()) {
                    let lo = st.min.min(st.max);
                    let hi = st.min.max(st.max);
                    if v >= lo && v <= hi {
                        s += 100;
                    }
                }
                s
            };
            bonus(b)
                .cmp(&bonus(a))
                .then_with(|| a.tier.cmp(&b.tier))
                .then_with(|| a.id.cmp(&b.id))
        });
        return group_matches.first().copied();
    }

    None
}

/// Parse a real or simplified PoE1/PoE2 `Ctrl+C` item dump into a `ConcreteItem`.
///
/// Section-aware (`--------` blocks):
/// - Parses `Rarity: Normal|Magic|Rare`, `Item Level: N`, `Corrupted`, `Mirrored`.
/// - Never matches affix names/groups against Header block lines (prevents Rare name false positives!).
/// - Supports exact `mod_id`, real PoE stat text with numeric tier resolution, `(fractured)`, `(crafted)`, `(desecrated)`.
/// - Records any unrecognized explicit lines in `item.unrecognized_lines` instead of silently dropping them.
pub fn parse_clipboard_item(text: &str, pool: &ModPool) -> Result<ConcreteItem> {
    let mut ilvl = pool.ilvl;
    let mut rarity = ItemRarity::Rare;
    let mut explicit_rarity = false;
    let mut corrupted = false;
    let mut mirrored = false;
    let mut mods: Vec<ConcreteMod> = Vec::new();
    let mut seen_groups: HashSet<String> = HashSet::new();
    let mut unrecognized_lines: Vec<String> = Vec::new();

    let full_base_lower = pool.base.name.to_ascii_lowercase();
    let core_base_lower = base_name_core(&pool.base.name).to_ascii_lowercase();
    let mut recognized_base = false;
    let mut header_base_candidate: Option<String> = None;
    let mut header_item_class: Option<String> = None;

    let has_separators = text.lines().any(|l| l.trim().starts_with("--------"));
    let sections: Vec<Vec<&str>> = if has_separators {
        let mut secs: Vec<Vec<&str>> = Vec::new();
        let mut cur: Vec<&str> = Vec::new();
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.starts_with("--------") {
                if !cur.is_empty() {
                    secs.push(std::mem::take(&mut cur));
                }
            } else if !line.is_empty() {
                cur.push(line);
            }
        }
        if !cur.is_empty() {
            secs.push(cur);
        }
        secs
    } else {
        let lines: Vec<&str> = text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if lines.is_empty() {
            Vec::new()
        } else {
            vec![lines]
        }
    };

    for (sec_idx, sec) in sections.iter().enumerate() {
        let is_header_section = has_separators
            && sec_idx == 0
            && sec.iter().any(|l| {
                let lo = l.to_ascii_lowercase();
                lo.starts_with("rarity:") || lo.starts_with("item class:")
            });
        if is_header_section {
            for &hline in sec {
                if let Some(cls) = hline.strip_prefix("Item Class:") {
                    header_item_class = Some(cls.trim().to_string());
                } else if !hline.to_ascii_lowercase().starts_with("rarity:") {
                    header_base_candidate = Some(hline.to_string());
                }
            }
        }

        for &line in sec {
            let lower = line.to_ascii_lowercase();
            if let Some(rest) = line.strip_prefix("Item Level:") {
                if let Ok(parsed) = rest.trim().parse::<u32>() {
                    ilvl = parsed;
                }
                continue;
            }
            if let Some(rest) = line.strip_prefix("Rarity:") {
                explicit_rarity = true;
                match rest.trim().to_ascii_lowercase().as_str() {
                    "normal" => rarity = ItemRarity::Normal,
                    "magic" => rarity = ItemRarity::Magic,
                    "rare" => rarity = ItemRarity::Rare,
                    _ => {}
                }
                continue;
            }
            if lower == "corrupted" {
                corrupted = true;
                continue;
            }
            if lower == "mirrored" {
                mirrored = true;
                continue;
            }
            if lower.contains(&full_base_lower) || (!core_base_lower.is_empty() && lower.contains(&core_base_lower)) {
                recognized_base = true;
                continue;
            }
            if is_header_section || is_metadata_line(line) {
                continue;
            }

            let (clean, fractured, crafted, desecrated) = strip_mod_tags(line);
            if clean.is_empty() {
                continue;
            }

            if let Some(m) = match_mod_line(&clean, pool, desecrated, crafted) {
                let mut all_groups = m.groups.clone();
                if !all_groups.iter().any(|g| g == &m.primary_group) {
                    all_groups.push(m.primary_group.clone());
                }
                let conflict = all_groups.iter().any(|g| seen_groups.contains(g));
                if !conflict {
                    for g in &all_groups {
                        seen_groups.insert(g.clone());
                    }
                    mods.push(ConcreteMod {
                        mod_id: m.id.clone(),
                        side: m.side,
                        primary_group: m.primary_group.clone(),
                        groups: all_groups,
                        required_level: m.required_level,
                        tier: m.tier,
                        tags: m.tags.clone(),
                        fractured,
                        crafted: crafted || m.is_essence_only,
                        desecrated: desecrated || m.is_desecrated,
                    });
                }
            } else {
                unrecognized_lines.push(line.to_string());
            }
        }
    }

    if !recognized_base && let Some(ref pasted_base) = header_base_candidate {
        let cls_info = header_item_class
            .as_deref()
            .map(|c| format!(" (Item Class: {c})"))
            .unwrap_or_default();
        return Err(anyhow!(
            "base item mismatch: pasted item is '{pasted_base}'{cls_info}, but selected craft profile targets '{}' ({}). Switch the Target Craft Profile to match your item!",
            pool.base.name,
            pool.base.item_class
        ));
    }

    if mods.is_empty() && !recognized_base {
        return Err(anyhow!(
            "could not recognize base '{}' or any known mods from clipboard text",
            pool.base.name
        ));
    }

    // If rarity wasn't explicitly specified and there are 0 mods on a recognized base, keep Rare
    // (preserves existing shorthand tests that start from an empty Rare item), otherwise honor `Rarity:`.
    if !explicit_rarity {
        rarity = ItemRarity::Rare;
    }

    Ok(ConcreteItem {
        base_name: pool.base.name.clone(),
        rarity,
        ilvl,
        corrupted,
        mirrored,
        mods,
        unrecognized_lines,
    })
}

/// Project a `ConcreteItem` into the MDP's feature-abstracted `CraftState`.
pub fn abstract_concrete_item(
    item: &ConcreteItem,
    pool: &ModPool,
    track_whittling: bool,
    track_homogenising: bool,
) -> CraftState {
    let mut s = match item.rarity {
        ItemRarity::Normal => CraftState::empty_normal(),
        ItemRarity::Magic => {
            let mut m = CraftState::empty_normal();
            m.rarity = ItemRarity::Magic;
            m
        }
        ItemRarity::Rare => CraftState::empty_rare(),
    };

    for cm in &item.mods {
        match cm.side {
            AffixSide::Prefix => s.open_p = s.open_p.saturating_sub(1),
            AffixSide::Suffix => s.open_s = s.open_s.saturating_sub(1),
        }

        let matched_target = pool.goal.targets.iter().position(|t| {
            (t.group == cm.primary_group || cm.groups.iter().any(|g| g == &t.group))
                && t.side == cm.side
                && cm.tier <= t.tier_max
                && cm.required_level >= t.min_required_level
        });

        let is_unrevealed_bone =
            cm.mod_id == "UnrevealedDesecratedBone" || cm.mod_id == "UnrevealedAncientBone";
        let is_low_ilvl = !is_unrevealed_bone
            && track_whittling
            && cm.required_level < pool.goal.whittle_threshold_ilvl;

        if let Some(t_idx) = matched_target {
            s.target_mask |= 1 << t_idx;
            if cm.fractured {
                s.fractured.mark_target(t_idx as u8);
            }
            if cm.crafted && s.crafted == CraftedSlot::None {
                s.crafted = CraftedSlot::Target(t_idx as u8);
            }
            if cm.desecrated && s.desecrated == DesecratedSlot::None {
                s.desecrated = DesecratedSlot::Target(t_idx as u8);
            }
        } else {
            // Check if this mod is a wrong (sub-target) tier of a target mod family -> blocks that target!
            let blocked_target = pool.goal.targets.iter().position(|t| {
                (t.group == cm.primary_group || cm.groups.iter().any(|g| g == &t.group))
                    && t.side == cm.side
            });
            if let Some(b_idx) = blocked_target {
                s.blocked_target_mask |= 1 << b_idx;
                if cm.fractured {
                    s.fractured.mark_blocked_target(b_idx as u8, cm.side);
                }
                if cm.crafted && s.crafted == CraftedSlot::None {
                    s.crafted = CraftedSlot::BlockedTarget {
                        idx: b_idx as u8,
                        is_low_ilvl,
                    };
                }
                if cm.desecrated && s.desecrated == DesecratedSlot::None {
                    s.desecrated = DesecratedSlot::BlockedTarget {
                        idx: b_idx as u8,
                        is_low_ilvl,
                    };
                }
            } else {
                if cm.fractured {
                    match cm.side {
                        AffixSide::Prefix => {
                            s.fractured.junk_p = s.fractured.junk_p.saturating_add(1)
                        }
                        AffixSide::Suffix => {
                            s.fractured.junk_s = s.fractured.junk_s.saturating_add(1)
                        }
                    }
                }
                if cm.crafted && s.crafted == CraftedSlot::None {
                    s.crafted = match cm.side {
                        AffixSide::Prefix => CraftedSlot::JunkPrefix { is_low_ilvl },
                        AffixSide::Suffix => CraftedSlot::JunkSuffix { is_low_ilvl },
                    };
                }
                if cm.desecrated && is_unrevealed_bone && s.abyss_mark == 0 {
                    let is_anc = cm.mod_id == "UnrevealedAncientBone";
                    s.abyss_mark = match (cm.side, is_anc) {
                        (AffixSide::Prefix, false) => 3,
                        (AffixSide::Suffix, false) => 4,
                        (AffixSide::Prefix, true) => 5,
                        (AffixSide::Suffix, true) => 6,
                    };
                } else if cm.desecrated && s.desecrated == DesecratedSlot::None {
                    s.desecrated = match cm.side {
                        AffixSide::Prefix => DesecratedSlot::JunkPrefix { is_low_ilvl },
                        AffixSide::Suffix => DesecratedSlot::JunkSuffix { is_low_ilvl },
                    };
                }
            }
            if is_low_ilvl {
                match cm.side {
                    AffixSide::Prefix => s.junk_p_low += 1,
                    AffixSide::Suffix => s.junk_s_low += 1,
                }
            }
            if track_homogenising {
                s.junk_tags |= pool.tag_bitmask(&cm.tags);
            }
        }
    }

    s.canonicalize(
        pool.goal.prefix_target_mask,
        pool.goal.suffix_target_mask,
        track_whittling,
        track_homogenising,
    )
}

fn concrete_groups(item: &ConcreteItem) -> HashSet<String> {
    let mut set = HashSet::new();
    for m in &item.mods {
        set.insert(m.primary_group.clone());
        for g in &m.groups {
            set.insert(g.clone());
        }
    }
    set
}

fn mod_def_to_concrete(m: &ModDef) -> ConcreteMod {
    let mut groups = m.groups.clone();
    if !groups.iter().any(|g| g == &m.primary_group) {
        groups.push(m.primary_group.clone());
    }
    ConcreteMod {
        mod_id: m.id.clone(),
        side: m.side,
        primary_group: m.primary_group.clone(),
        groups,
        required_level: m.required_level,
        tier: m.tier,
        tags: m.tags.clone(),
        fractured: false,
        crafted: false,
        desecrated: false,
    }
}

/// Evaluate exact 1-step lookahead on a concrete item using exact mod groups, exact Whittling `req_ilvl`,
/// exact Homogenising tags, AND full coverage of all legal MDP actions backed by `v_star`.
pub fn advise_exact_next_action(
    item: &ConcreteItem,
    pool: &ModPool,
    engine: &ActionEngine,
    graph: &MdpGraph,
    v_star: &[f64],
) -> Vec<NextActionAdvice> {
    let lookup_v = |st: &CraftState| -> f64 {
        if pool.goal.is_goal(st) {
            return 0.0;
        }
        if let Some(&id) = graph.state_to_id.get(st) {
            v_star[id]
        } else {
            let start_v = graph
                .state_to_id
                .get(&engine.restart_state)
                .map(|&id| v_star[id])
                .unwrap_or(1e6);
            engine.restart_cost + start_v
        }
    };

    let current_abs = abstract_concrete_item(
        item,
        pool,
        engine.track_whittling,
        engine.track_homogenising,
    );
    if pool.goal.is_goal(&current_abs) {
        return vec![NextActionAdvice {
            action_name: "DONE — Goal already satisfied!".to_string(),
            immediate_cost: 0.0,
            expected_total_remaining_cost: 0.0,
            notes: "All goal clauses met.".to_string(),
        }];
    }

    // Hard legality guard: Corrupted / Mirrored items CANNOT be modified by crafting currency!
    if item.corrupted || item.mirrored {
        let reason = if item.corrupted {
            "Corrupted"
        } else {
            "Mirrored"
        };
        let mut out = vec![NextActionAdvice {
            action_name: format!("BLOCKED — Item is {reason} (cannot craft)"),
            immediate_cost: 0.0,
            expected_total_remaining_cost: f64::INFINITY,
            notes: format!("{reason} items cannot be modified by orbs, omens, essences, or bones."),
        }];
        if engine.spec.has_method(CraftingMethod::RestartFromBase) {
            let start_v = lookup_v(&engine.restart_state);
            out.push(NextActionAdvice {
                action_name: "Abandon & Buy Fresh Base".to_string(),
                immediate_cost: engine.restart_cost,
                expected_total_remaining_cost: engine.restart_cost + start_v,
                notes: format!("Must start on a fresh non-{reason} base."),
            });
        }
        return out;
    }

    let mut ranked: Vec<NextActionAdvice> = Vec::new();
    let mut exact_names: HashSet<String> = HashSet::new();

    // Only run Rare concrete lookahead when the item is Rare and within valid prefix/suffix bounds
    // (2P/2S for Precursor Tablets & Jewels, 3P/3S for standard equipment).
    let max_p = pool.max_prefixes;
    let max_s = pool.max_suffixes;
    let filled_p = item.mods.iter().filter(|m| m.side == AffixSide::Prefix).count();
    let filled_s = item.mods.iter().filter(|m| m.side == AffixSide::Suffix).count();
    let valid_rare_bounds = item.rarity == ItemRarity::Rare
        && filled_p <= (max_p as usize)
        && filled_s <= (max_s as usize);

    if valid_rare_bounds {
        let existing_groups = concrete_groups(item);
        let existing_tags: HashSet<String> = item
            .mods
            .iter()
            .flat_map(|m| m.tags.iter().cloned())
            .collect();
        let open_p = max_p.saturating_sub(filled_p as u8);
        let open_s = max_s.saturating_sub(filled_s as u8);
        let has_omens = engine.spec.has_method(CraftingMethod::SinistralDextralOmens);

        // 1. Exact Exalt options (Normal / Greater / Perfect, +/- Sinistral/Dextral, +/- Homogenising)
        let exalt_tiers = [
            (CraftingMethod::NormalExalt, "Exalted Orb", "exalted_orb", 0),
            (
                CraftingMethod::GreaterExalt,
                "Greater Exalted Orb",
                "greater_exalted_orb",
                GREATER_ORB_ILVL_FLOOR,
            ),
            (
                CraftingMethod::PerfectExalt,
                "Perfect Exalted Orb",
                "perfect_exalted_orb",
                PERFECT_ORB_ILVL_FLOOR,
            ),
        ];

        for (method, label, key, floor) in exalt_tiers {
            if !engine.spec.has_method(method) {
                continue;
            }
            let cost = engine.prices.get_or(key, 0.0);
            if cost <= 0.0 || (open_p == 0 && open_s == 0) {
                continue;
            }

            let mut side_variants: Vec<(Option<AffixSide>, String, f64)> =
                vec![(None, label.to_string(), cost)];
            if has_omens && open_p > 0 && open_s > 0 {
                let se = engine.prices.get_or("omen_sinistral_exaltation", 0.0);
                let de = engine.prices.get_or("omen_dextral_exaltation", 0.0);
                if se > 0.0 {
                    side_variants.push((
                        Some(AffixSide::Prefix),
                        format!("{label} + Sinistral"),
                        cost + se,
                    ));
                }
                if de > 0.0 {
                    side_variants.push((
                        Some(AffixSide::Suffix),
                        format!("{label} + Dextral"),
                        cost + de,
                    ));
                }
            }

            for (side, name, total_cost) in side_variants {
                let dist = pool.roll_distribution_exact(
                    &existing_groups,
                    side,
                    open_p,
                    open_s,
                    floor,
                    None,
                );
                if !dist.is_empty() {
                    let mut ev = 0.0;
                    for (m, p) in &dist {
                        let mut next_item = item.clone();
                        next_item.mods.push(mod_def_to_concrete(m));
                        let ns = abstract_concrete_item(
                            &next_item,
                            pool,
                            engine.track_whittling,
                            engine.track_homogenising,
                        );
                        ev += p * lookup_v(&ns);
                    }
                    exact_names.insert(name.clone());
                    ranked.push(NextActionAdvice {
                        action_name: name,
                        immediate_cost: total_cost,
                        expected_total_remaining_cost: total_cost + ev,
                        notes: format!(
                            "Exact pool: {} eligible mods (groups blocked: {})",
                            dist.len(),
                            existing_groups.len()
                        ),
                    });
                }
            }

            // Exact Homogenising Exalt
            if engine.track_homogenising && !existing_tags.is_empty() {
                let h_cost = engine.prices.get_or("omen_homogenising_exaltation", 0.0);
                if h_cost > 0.0 {
                    let dist = pool.roll_distribution_exact(
                        &existing_groups,
                        None,
                        open_p,
                        open_s,
                        floor,
                        Some(&existing_tags),
                    );
                    if !dist.is_empty() {
                        let mut ev = 0.0;
                        for (m, p) in &dist {
                            let mut next_item = item.clone();
                            next_item.mods.push(mod_def_to_concrete(m));
                            let ns = abstract_concrete_item(
                                &next_item,
                                pool,
                                engine.track_whittling,
                                engine.track_homogenising,
                            );
                            ev += p * lookup_v(&ns);
                        }
                        let name = format!("{label} + Homogenising");
                        exact_names.insert(name.clone());
                        ranked.push(NextActionAdvice {
                            action_name: name,
                            immediate_cost: cost + h_cost,
                            expected_total_remaining_cost: cost + h_cost + ev,
                            notes: format!("Tag-matched exact pool: {} eligible mods", dist.len()),
                        });
                    }
                }
            }
        }

        // 2. Exact PoE2 Chaos Orbs (Normal / Greater / Perfect) — bare, + Whittling, + Sinistral/Dextral Erasure!
        let removable: Vec<(usize, &ConcreteMod)> = item
            .mods
            .iter()
            .enumerate()
            .filter(|(_, m)| !m.fractured)
            .collect();
        if !removable.is_empty() {
            let chaos_tiers = [
                (CraftingMethod::NormalChaos, "Chaos Orb", "chaos_orb", 0),
                (
                    CraftingMethod::GreaterChaos,
                    "Greater Chaos Orb",
                    "greater_chaos_orb",
                    GREATER_ORB_ILVL_FLOOR,
                ),
                (
                    CraftingMethod::PerfectChaos,
                    "Perfect Chaos Orb",
                    "perfect_chaos_orb",
                    PERFECT_ORB_ILVL_FLOOR,
                ),
            ];
            let w_cost = if engine.track_whittling {
                engine.prices.get_or("omen_of_whittling", 0.0)
            } else {
                0.0
            };
            let se_cost = if has_omens {
                engine.prices.get_or("omen_sinistral_erasure", 0.0)
            } else {
                0.0
            };
            let de_cost = if has_omens {
                engine.prices.get_or("omen_dextral_erasure", 0.0)
            } else {
                0.0
            };

            let eval_concrete_chaos =
                |targets: &[(usize, &ConcreteMod)], floor: u32| -> Option<f64> {
                    if targets.is_empty() {
                        return None;
                    }
                    let mut ev = 0.0;
                    let p_each = 1.0 / (targets.len() as f64);
                    for &(idx, _) in targets {
                        let mut stripped = item.clone();
                        stripped.mods.remove(idx);
                        let s_groups = concrete_groups(&stripped);
                        let sp = max_p.saturating_sub(
                            stripped
                                .mods
                                .iter()
                                .filter(|m| m.side == AffixSide::Prefix)
                                .count() as u8,
                        );
                        let ss = max_s.saturating_sub(
                            stripped
                                .mods
                                .iter()
                                .filter(|m| m.side == AffixSide::Suffix)
                                .count() as u8,
                        );
                        let add_dist =
                            pool.roll_distribution_exact(&s_groups, None, sp, ss, floor, None);
                        if add_dist.is_empty() {
                            return None;
                        }
                        for (m, p_add) in add_dist {
                            let mut final_item = stripped.clone();
                            final_item.mods.push(mod_def_to_concrete(m));
                            let ns = abstract_concrete_item(
                                &final_item,
                                pool,
                                engine.track_whittling,
                                engine.track_homogenising,
                            );
                            ev += p_each * p_add * lookup_v(&ns);
                        }
                    }
                    Some(ev)
                };

            let min_ilvl = removable.iter().map(|(_, m)| m.required_level).min().unwrap();
            let doomed_whittle: Vec<(usize, &ConcreteMod)> = removable
                .iter()
                .copied()
                .filter(|(_, m)| m.required_level == min_ilvl)
                .collect();
            let rem_p: Vec<(usize, &ConcreteMod)> = removable
                .iter()
                .copied()
                .filter(|(_, m)| m.side == AffixSide::Prefix)
                .collect();
            let rem_s: Vec<(usize, &ConcreteMod)> = removable
                .iter()
                .copied()
                .filter(|(_, m)| m.side == AffixSide::Suffix)
                .collect();

            for (method, label, key, floor) in chaos_tiers {
                if !engine.spec.has_method(method) {
                    continue;
                }
                let c_cost = engine.prices.get_or(key, 0.0);
                if c_cost <= 0.0 {
                    continue;
                }

                // 2a. Bare Chaos (PoE2 single-mod swap only; PoE1 Chaos rerolls whole item via MDP fallback)
                if engine.game == crate::data::spec::GameMode::Poe2
                    && let Some(ev) = eval_concrete_chaos(&removable, floor)
                {
                    let name = label.to_string();
                    exact_names.insert(name.clone());
                    ranked.push(NextActionAdvice {
                        action_name: name,
                        immediate_cost: c_cost,
                        expected_total_remaining_cost: c_cost + ev,
                        notes: format!(
                            "Swaps 1 of {} non-fractured mods (floor lvl {floor})",
                            removable.len()
                        ),
                    });
                }

                // 2b. Chaos + Omen of Whittling (all 3 tiers!)
                if w_cost > 0.0
                    && let Some(ev) = eval_concrete_chaos(&doomed_whittle, floor)
                {
                    let doomed_names: Vec<String> = doomed_whittle
                        .iter()
                        .map(|(_, m)| format!("{} (req_ilvl={})", m.mod_id, m.required_level))
                        .collect();
                    let name = format!("{label} + Omen of Whittling");
                    exact_names.insert(name.clone());
                    exact_names.insert(format!("{label} + Whittling"));
                    ranked.push(NextActionAdvice {
                        action_name: name,
                        immediate_cost: w_cost + c_cost,
                        expected_total_remaining_cost: w_cost + c_cost + ev,
                        notes: format!(
                            "Exact orange-highlighted target(s): {}",
                            doomed_names.join(", ")
                        ),
                    });
                }

                // 2c. Standalone Sinistral / Dextral Erasure
                if se_cost > 0.0
                    && !rem_p.is_empty()
                    && let Some(ev) = eval_concrete_chaos(&rem_p, floor)
                {
                    let name = format!("{label} + Sinistral Erasure");
                    exact_names.insert(name.clone());
                    ranked.push(NextActionAdvice {
                        action_name: name,
                        immediate_cost: se_cost + c_cost,
                        expected_total_remaining_cost: se_cost + c_cost + ev,
                        notes: format!("Removes 1 of {} unfractured Prefixes", rem_p.len()),
                    });
                }
                if de_cost > 0.0
                    && !rem_s.is_empty()
                    && let Some(ev) = eval_concrete_chaos(&rem_s, floor)
                {
                    let name = format!("{label} + Dextral Erasure");
                    exact_names.insert(name.clone());
                    ranked.push(NextActionAdvice {
                        action_name: name,
                        immediate_cost: de_cost + c_cost,
                        expected_total_remaining_cost: de_cost + c_cost + ev,
                        notes: format!("Removes 1 of {} unfractured Suffixes", rem_s.len()),
                    });
                }
            }
        }

        // 3. Exact Annulments (bare, + Sinistral/Dextral Annulment, + Omen of Light)
        if engine.spec.has_method(CraftingMethod::Annul) && !removable.is_empty() {
            let annul_cost = engine.prices.get_or("orb_of_annulment", 0.0);
            if annul_cost > 0.0 {
                let eval_annul = |indices: &[usize]| -> f64 {
                    let p = 1.0 / (indices.len() as f64);
                    let mut ev = 0.0;
                    for &idx in indices {
                        let mut next_item = item.clone();
                        next_item.mods.remove(idx);
                        let ns = abstract_concrete_item(
                            &next_item,
                            pool,
                            engine.track_whittling,
                            engine.track_homogenising,
                        );
                        ev += p * lookup_v(&ns);
                    }
                    ev
                };

                let all_idx: Vec<usize> = removable.iter().map(|(i, _)| *i).collect();
                let ev = eval_annul(&all_idx);
                exact_names.insert("Orb of Annulment".to_string());
                ranked.push(NextActionAdvice {
                    action_name: "Orb of Annulment".to_string(),
                    immediate_cost: annul_cost,
                    expected_total_remaining_cost: annul_cost + ev,
                    notes: format!("Removes 1 of {} non-fractured mods uniformly", all_idx.len()),
                });

                if has_omens {
                    let p_idx: Vec<usize> = removable
                        .iter()
                        .filter(|(_, m)| m.side == AffixSide::Prefix)
                        .map(|(i, _)| *i)
                        .collect();
                    let s_idx: Vec<usize> = removable
                        .iter()
                        .filter(|(_, m)| m.side == AffixSide::Suffix)
                        .map(|(i, _)| *i)
                        .collect();
                    let sa = engine.prices.get_or("omen_sinistral_annulment", 0.0);
                    let da = engine.prices.get_or("omen_dextral_annulment", 0.0);
                    if sa > 0.0 && !p_idx.is_empty() {
                        let name = "Orb of Annulment + Sinistral".to_string();
                        exact_names.insert(name.clone());
                        ranked.push(NextActionAdvice {
                            action_name: name,
                            immediate_cost: annul_cost + sa,
                            expected_total_remaining_cost: annul_cost + sa + eval_annul(&p_idx),
                            notes: format!("Removes 1 of {} unfractured Prefixes", p_idx.len()),
                        });
                    }
                    if da > 0.0 && !s_idx.is_empty() {
                        let name = "Orb of Annulment + Dextral".to_string();
                        exact_names.insert(name.clone());
                        ranked.push(NextActionAdvice {
                            action_name: name,
                            immediate_cost: annul_cost + da,
                            expected_total_remaining_cost: annul_cost + da + eval_annul(&s_idx),
                            notes: format!("Removes 1 of {} unfractured Suffixes", s_idx.len()),
                        });
                    }
                }

                // Omen of Light + Annul (targets ONLY the Desecrated mod!)
                if engine.spec.has_method(CraftingMethod::OmenOfLight) {
                    let light_cost = engine.prices.get_or("omen_of_light", 0.0);
                    let desec_idx: Vec<usize> = removable
                        .iter()
                        .filter(|(_, m)| m.desecrated)
                        .map(|(i, _)| *i)
                        .collect();
                    if light_cost > 0.0 && !desec_idx.is_empty() {
                        let name = "Orb of Annulment + Omen of Light".to_string();
                        exact_names.insert(name.clone());
                        ranked.push(NextActionAdvice {
                            action_name: name,
                            immediate_cost: annul_cost + light_cost,
                            expected_total_remaining_cost: annul_cost
                                + light_cost
                                + eval_annul(&desec_idx),
                            notes: "Deterministically removes ONLY the Desecrated modifier."
                                .to_string(),
                        });
                    }
                }
            }
        }
    }

    // 4. Merge ALL remaining legal actions from the MDP `ActionEngine` (Desecration, Ancient Bones,
    //    Essences w/ 1-Crafted-Mod cap, Fracturing Orb, Forgemarks, Bloodvials, Fluxes, Normal/Magic
    //    Transmute/Augment/Regal/Alchemy, PoE1 Metamods/Scour/Veiled Orb, and Abandon/Restart!)
    for act in engine.actions_from(pool, current_abs) {
        if exact_names.contains(&act.name) {
            continue;
        }
        let exp_next = match &act.kind {
            TransitionKind::Standard(edges) => {
                edges.iter().map(|(ns, p)| p * lookup_v(ns)).sum::<f64>()
            }
            TransitionKind::ChoiceReveal(draws) => draws
                .iter()
                .map(|(p, opts)| {
                    let best = opts
                        .iter()
                        .map(&lookup_v)
                        .fold(f64::INFINITY, f64::min);
                    p * best
                })
                .sum::<f64>(),
            TransitionKind::ChoiceRevealWithReroll(draws) => {
                let d1: Vec<(f64, f64)> = draws
                    .iter()
                    .map(|(p, opts)| {
                        let best = opts
                            .iter()
                            .map(&lookup_v)
                            .fold(f64::INFINITY, f64::min);
                        (*p, best)
                    })
                    .collect();
                let v_reroll: f64 = d1.iter().map(|(p, b)| p * b).sum();
                d1.iter().map(|(p, b)| p * b.min(v_reroll)).sum::<f64>()
            }
        };
        if !exp_next.is_finite() {
            continue;
        }
        let note = match &act.kind {
            TransitionKind::ChoiceReveal(_) => "MDP 3-choice reveal (pick min EV)".to_string(),
            TransitionKind::ChoiceRevealWithReroll(_) => {
                "MDP 3-choice reveal + 1 optional reroll".to_string()
            }
            TransitionKind::Standard(_) if act.is_reset => {
                "Abandon current base if rescuing costs more than starting fresh.".to_string()
            }
            TransitionKind::Standard(_) => "MDP policy action (exact state-space EV)".to_string(),
        };
        ranked.push(NextActionAdvice {
            action_name: act.name,
            immediate_cost: act.cost,
            expected_total_remaining_cost: act.cost + exp_next,
            notes: note,
        });
    }

    ranked.sort_by(|a, b| {
        a.expected_total_remaining_cost
            .total_cmp(&b.expected_total_remaining_cost)
    });
    ranked
}
