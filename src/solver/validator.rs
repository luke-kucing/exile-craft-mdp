use std::collections::{HashMap, HashSet};

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::Serialize;

use crate::data::repoe::{AffixSide, ModDef, RepoeDataset};
use crate::data::spec::{BuyInBase, CraftSpec, CraftingMethod, GameMode, ItemRarity};
use crate::engine::actions::ActionEngine;
use crate::engine::clipboard::abstract_concrete_item;
use crate::engine::mod_pool::{
    ANCIENT_BONE_ILVL_FLOOR, BLOODVIAL_ILVL_FLOOR, GREATER_ORB_ILVL_FLOOR,
    GREATER_TRANSMUTE_ILVL_FLOOR, ModFamily, ModPool, PERFECT_ORB_ILVL_FLOOR,
    PERFECT_TRANSMUTE_ILVL_FLOOR,
};
use crate::engine::state::{ConcreteItem, ConcreteMod, CraftState};
use crate::solver::graph::MdpGraph;
use crate::solver::policy_iteration::PolicySolution;

/// Independent ground-truth comparison between the abstract MDP solver (`V*`) and
/// real item-level Monte Carlo simulation (rolling concrete RePoE `ModDef` IDs with
/// exact mod-group exclusion, real tiers, and real fractured/desecrated/crafted slots).
#[derive(Debug, Clone, Serialize)]
pub struct ConcreteValidationReport {
    pub rollouts: usize,
    pub completed: usize,
    pub mdp_expected_cost: f64,
    pub concrete_mean_cost: f64,
    pub concrete_std_dev: f64,
    pub concrete_std_err: f64,
    pub concrete_p50: f64,
    pub concrete_p90: f64,
    pub abs_diff: f64,
    pub rel_diff_pct: f64,
    pub avg_steps: f64,
    pub avg_resets: f64,
    pub unsupported_action_fallbacks: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn validate_policy_concrete(
    dataset: &RepoeDataset,
    pool: &ModPool,
    spec: &CraftSpec,
    engine: &ActionEngine,
    graph: &MdpGraph,
    sol: &PolicySolution,
    start_base: &BuyInBase,
    rollouts: usize,
    seed: u64,
) -> ConcreteValidationReport {
    let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
    let track_h = spec.game == GameMode::Poe2
        && (spec.has_method(CraftingMethod::HomogenisingExalt)
            || spec.has_method(CraftingMethod::HomogenisingCoronation));

    let state_to_id: HashMap<CraftState, usize> = graph
        .states
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i))
        .collect();

    let template = build_concrete_base_item(pool, spec, start_base);

    let trials: Vec<(f64, usize, usize, bool, usize)> = (0..rollouts)
        .into_par_iter()
        .map(|trial| {
            let mut rng = SmallRng::seed_from_u64(seed.wrapping_add(trial as u64 * 0x9E37_79B9));
            let mut item = template.clone();
            let mut total_cost = 0.0;
            let mut steps = 0usize;
            let mut resets = 0usize;
            let mut fallbacks = 0usize;
            let max_steps = 25_000;

            while steps < max_steps {
                let abs = abstract_concrete_item(&item, pool, track_w, track_h);
                if pool.goal.is_goal(&abs) {
                    return (total_cost, steps, resets, true, fallbacks);
                }
                let Some(&sid) = state_to_id.get(&abs) else {
                    break;
                };
                let Some(ai) = sol.policy[sid] else {
                    break;
                };
                let act = &graph.actions[sid][ai];
                total_cost += act.cost;
                steps += 1;

                if act.is_reset {
                    item = template.clone();
                    resets += 1;
                    continue;
                }

                let ok = apply_concrete_action(
                    &mut item,
                    &act.name,
                    dataset,
                    pool,
                    spec,
                    engine,
                    &state_to_id,
                    &sol.values,
                    track_w,
                    track_h,
                    &mut rng,
                );
                if !ok {
                    fallbacks += 1;
                    break;
                }
            }
            (total_cost, steps, resets, false, fallbacks)
        })
        .collect();

    let mut costs = Vec::with_capacity(rollouts);
    let mut sum_cost = 0.0;
    let mut sum_steps = 0usize;
    let mut sum_resets = 0usize;
    let mut completed = 0usize;
    let mut unsupported_action_fallbacks = 0usize;

    for (c, st, rs, ok, fb) in trials {
        unsupported_action_fallbacks += fb;
        if ok {
            completed += 1;
            costs.push(c);
            sum_cost += c;
            sum_steps += st;
            sum_resets += rs;
        }
    }

    let mdp_expected_cost = sol.start_cost(graph);
    let n = costs.len().max(1) as f64;
    let mean = sum_cost / n;
    let var = costs
        .iter()
        .map(|&x| {
            let d = x - mean;
            d * d
        })
        .sum::<f64>()
        / n;
    let std_dev = var.sqrt();
    let std_err = std_dev / n.sqrt();

    costs.sort_by(|a, b| a.total_cmp(b));
    let p50 = percentile(&costs, 0.50);
    let p90 = percentile(&costs, 0.90);
    let abs_diff = mean - mdp_expected_cost;
    let rel_diff_pct = if mdp_expected_cost > 1e-9 {
        100.0 * abs_diff / mdp_expected_cost
    } else {
        0.0
    };

    ConcreteValidationReport {
        rollouts,
        completed,
        mdp_expected_cost,
        concrete_mean_cost: mean,
        concrete_std_dev: std_dev,
        concrete_std_err: std_err,
        concrete_p50: p50,
        concrete_p90: p90,
        abs_diff,
        rel_diff_pct,
        avg_steps: sum_steps as f64 / n,
        avg_resets: sum_resets as f64 / n,
        unsupported_action_fallbacks,
    }
}

/// Relational row for Paper 2 (`mdp_rollouts` table: exact concrete state vs. abstract MDP V*).
#[derive(Debug, Clone, Serialize)]
pub struct RolloutStepRecord {
    pub episode_id: u64,
    pub step: u32,
    pub spec_id: String,
    pub base_item: String,
    pub ilvl: u32,
    pub rarity: ItemRarity,
    pub open_p: u8,
    pub open_s: u8,
    pub mod_count: usize,
    pub action_taken: String,
    pub action_cost: f64,
    pub mdp_v_abs: f64,
    pub realized_rem_cost: f64,
    pub residual_dv: f64,
    pub reached_goal: bool,
    pub abstract_state_label: String,
}

/// Relational row for Paper 2 (`rollout_mods` table: concrete RePoE mods per rollout step).
#[derive(Debug, Clone, Serialize)]
pub struct RolloutModRecord {
    pub episode_id: u64,
    pub step: u32,
    pub mod_idx: u8,
    pub mod_id: String,
    pub primary_group: String,
    pub side: AffixSide,
    pub tier: u32,
    pub required_level: u32,
    pub fractured: bool,
    pub desecrated: bool,
    pub crafted: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct RolloutDumpSummary {
    pub spec_id: String,
    pub rollouts: usize,
    pub completed_episodes: usize,
    pub step_rows: usize,
    pub mod_rows: usize,
    pub mdp_expected_cost: f64,
    pub concrete_mean_cost: f64,
    pub mean_residual_dv: f64,
}

/// Generate relational concrete-item rollout tables (`mdp_rollouts.jsonl` + `rollout_mods.jsonl`)
/// directly from full RePoE pools for Kumo Relational residual value learning (Paper 2).
#[allow(clippy::too_many_arguments)]
pub fn dump_concrete_rollouts(
    dataset: &RepoeDataset,
    pool: &ModPool,
    spec: &CraftSpec,
    spec_id: &str,
    engine: &ActionEngine,
    graph: &MdpGraph,
    sol: &PolicySolution,
    start_base: &BuyInBase,
    rollouts: usize,
    seed: u64,
    out_dir: &std::path::Path,
) -> anyhow::Result<RolloutDumpSummary> {
    use std::fs::{self, File};
    use std::io::{BufWriter, Write};

    fs::create_dir_all(out_dir)?;
    let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
    let track_h = spec.game == GameMode::Poe2
        && (spec.has_method(CraftingMethod::HomogenisingExalt)
            || spec.has_method(CraftingMethod::HomogenisingCoronation));

    let state_to_id: HashMap<CraftState, usize> = graph
        .states
        .iter()
        .enumerate()
        .map(|(i, &s)| (s, i))
        .collect();

    let template = build_concrete_base_item(pool, spec, start_base);

    struct EpOut {
        reached: bool,
        total_cost: f64,
        steps: Vec<RolloutStepRecord>,
        mods: Vec<RolloutModRecord>,
    }

    let episodes: Vec<EpOut> = (0..rollouts)
        .into_par_iter()
        .map(|trial| {
            let episode_id = seed.wrapping_mul(1_000_000) + trial as u64;
            let mut rng = SmallRng::seed_from_u64(seed.wrapping_add(trial as u64 * 0x9E37_79B9));
            let mut item = template.clone();
            let mut cost_so_far = 0.0f64;
            let mut raw_steps: Vec<(RolloutStepRecord, f64)> = Vec::new();
            let mut ep_mods: Vec<RolloutModRecord> = Vec::new();
            let mut reached = false;
            let max_steps = 4_000;

            for step in 0..max_steps {
                let abs = abstract_concrete_item(&item, pool, track_w, track_h);
                if pool.goal.is_goal(&abs) {
                    reached = true;
                    break;
                }
                let Some(&sid) = state_to_id.get(&abs) else {
                    break;
                };
                let Some(ai) = sol.policy[sid] else {
                    break;
                };
                let act = &graph.actions[sid][ai];
                let mdp_v_abs = sol.values[sid];

                for (mi, cm) in item.mods.iter().enumerate() {
                    ep_mods.push(RolloutModRecord {
                        episode_id,
                        step: step as u32,
                        mod_idx: mi as u8,
                        mod_id: cm.mod_id.clone(),
                        primary_group: cm.primary_group.clone(),
                        side: cm.side,
                        tier: cm.tier,
                        required_level: cm.required_level,
                        fractured: cm.fractured,
                        desecrated: cm.desecrated,
                        crafted: cm.crafted,
                    });
                }

                raw_steps.push((
                    RolloutStepRecord {
                        episode_id,
                        step: step as u32,
                        spec_id: spec_id.to_string(),
                        base_item: item.base_name.clone(),
                        ilvl: item.ilvl,
                        rarity: item.rarity,
                        open_p: abs.open_p,
                        open_s: abs.open_s,
                        mod_count: item.mods.len(),
                        action_taken: act.name.clone(),
                        action_cost: act.cost,
                        mdp_v_abs,
                        realized_rem_cost: 0.0,
                        residual_dv: 0.0,
                        reached_goal: false,
                        abstract_state_label: abs.describe(&pool.goal.targets),
                    },
                    cost_so_far,
                ));

                cost_so_far += act.cost;
                if act.is_reset {
                    item = template.clone();
                    continue;
                }
                let ok = apply_concrete_action(
                    &mut item,
                    &act.name,
                    dataset,
                    pool,
                    spec,
                    engine,
                    &state_to_id,
                    &sol.values,
                    track_w,
                    track_h,
                    &mut rng,
                );
                if !ok {
                    break;
                }
            }

            let mut steps = Vec::with_capacity(raw_steps.len());
            for (mut rec, c_before) in raw_steps {
                let rem = (cost_so_far - c_before).max(0.0);
                rec.realized_rem_cost = rem;
                rec.residual_dv = rem - rec.mdp_v_abs;
                rec.reached_goal = reached;
                steps.push(rec);
            }

            EpOut {
                reached,
                total_cost: cost_so_far,
                steps,
                mods: ep_mods,
            }
        })
        .collect();

    let steps_path = out_dir.join(format!("{spec_id}_mdp_rollouts.jsonl"));
    let mods_path = out_dir.join(format!("{spec_id}_rollout_mods.jsonl"));
    let mut sw = BufWriter::new(File::create(&steps_path)?);
    let mut mw = BufWriter::new(File::create(&mods_path)?);

    let mut completed_episodes = 0usize;
    let mut step_rows = 0usize;
    let mut mod_rows = 0usize;
    let mut sum_cost = 0.0f64;
    let mut sum_dv = 0.0f64;

    for ep in &episodes {
        if !ep.reached {
            continue;
        }
        completed_episodes += 1;
        sum_cost += ep.total_cost;
        for st in &ep.steps {
            serde_json::to_writer(&mut sw, st)?;
            sw.write_all(b"\n")?;
            step_rows += 1;
            sum_dv += st.residual_dv;
        }
        for md in &ep.mods {
            serde_json::to_writer(&mut mw, md)?;
            mw.write_all(b"\n")?;
            mod_rows += 1;
        }
    }
    sw.flush()?;
    mw.flush()?;

    let denom_ep = completed_episodes.max(1) as f64;
    let denom_st = step_rows.max(1) as f64;

    Ok(RolloutDumpSummary {
        spec_id: spec_id.to_string(),
        rollouts,
        completed_episodes,
        step_rows,
        mod_rows,
        mdp_expected_cost: sol.start_cost(graph),
        concrete_mean_cost: sum_cost / denom_ep,
        mean_residual_dv: sum_dv / denom_st,
    })
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

pub(crate) fn build_concrete_base_item(pool: &ModPool, spec: &CraftSpec, base: &BuyInBase) -> ConcreteItem {
    let has_magic_pipeline = spec.has_method(CraftingMethod::TransmuteAugment)
        || spec.has_method(CraftingMethod::GreaterTransmuteAugment)
        || spec.has_method(CraftingMethod::PerfectTransmuteAugment)
        || spec.has_method(CraftingMethod::Alchemy);
    let rarity = base.rarity.unwrap_or_else(|| {
        if base.initial_mods.is_empty() && has_magic_pipeline {
            ItemRarity::Normal
        } else {
            ItemRarity::Rare
        }
    });
    let mut mods = Vec::new();
    for im in &base.initial_mods {
        // Match the exact requested buy-in tier (`tier == im.tier_max`) first so a T2 buy-in
        // does not silently upgrade to T1; otherwise pick the worst legal tier (`<= tier_max`).
        let candidates = || {
            pool.all_mods.iter().filter(|m| {
                (m.primary_group == im.group || m.groups.iter().any(|g| g == &im.group))
                    && im.side.is_none_or(|sd| sd == m.side)
                    && m.tier <= im.tier_max
            })
        };
        let found = candidates()
            .filter(|m| m.tier == im.tier_max)
            .min_by_key(|m| m.required_level)
            .or_else(|| {
                candidates().max_by_key(|m| (m.tier, std::cmp::Reverse(m.required_level)))
            })
            .or_else(|| {
                pool.all_mods
                    .iter()
                    .find(|m| m.primary_group == im.group && im.side.is_none_or(|sd| sd == m.side))
            });
        if let Some(m) = found {
            mods.push(ConcreteMod {
                mod_id: m.id.clone(),
                side: m.side,
                primary_group: m.primary_group.clone(),
                groups: m.groups.clone(),
                tier: m.tier,
                required_level: m.required_level,
                tags: m.tags.clone(),
                fractured: im.fractured,
                crafted: im.crafted,
                desecrated: im.desecrated,
            });
        }
    }
    ConcreteItem {
        base_name: pool.base.name.clone(),
        ilvl: spec.ilvl,
        rarity,
        corrupted: false,
        mirrored: false,
        mods,
        unrecognized_lines: Vec::new(),
    }
}

fn item_groups(item: &ConcreteItem) -> HashSet<String> {
    let mut set = HashSet::new();
    for m in &item.mods {
        set.insert(m.primary_group.clone());
        for g in &m.groups {
            set.insert(g.clone());
        }
    }
    set
}

fn count_side(item: &ConcreteItem, side: AffixSide) -> usize {
    item.mods.iter().filter(|m| m.side == side).count()
}

fn mod_def_to_concrete(m: &ModDef, fractured: bool, crafted: bool, desecrated: bool) -> ConcreteMod {
    ConcreteMod {
        mod_id: m.id.clone(),
        side: m.side,
        primary_group: m.primary_group.clone(),
        groups: m.groups.clone(),
        tier: m.tier,
        required_level: m.required_level,
        tags: m.tags.clone(),
        fractured,
        crafted,
        desecrated,
    }
}

fn roll_one_concrete_mod<R: Rng>(
    item: &ConcreteItem,
    pool: &ModPool,
    allowed_side: Option<AffixSide>,
    orb_floor: u32,
    homogenise: bool,
    rng: &mut R,
) -> Option<ConcreteMod> {
    let max_p = match item.rarity {
        ItemRarity::Normal | ItemRarity::Magic => 1,
        ItemRarity::Rare => pool.max_prefixes as usize,
    };
    let max_s = match item.rarity {
        ItemRarity::Normal | ItemRarity::Magic => 1,
        ItemRarity::Rare => pool.max_suffixes as usize,
    };
    let can_p = count_side(item, AffixSide::Prefix) < max_p
        && allowed_side != Some(AffixSide::Suffix);
    let can_s = count_side(item, AffixSide::Suffix) < max_s
        && allowed_side != Some(AffixSide::Prefix);
    if !can_p && !can_s {
        return None;
    }

    let occupied = item_groups(item);
    let item_tag_set: HashSet<&str> = item
        .mods
        .iter()
        .flat_map(|m| m.tags.iter().map(String::as_str))
        .collect();

    let mut weighted: Vec<(&ModDef, f64)> = Vec::new();
    let mut total_w = 0.0;

    for fam in &pool.regular_families {
        if fam.side == AffixSide::Prefix && !can_p {
            continue;
        }
        if fam.side == AffixSide::Suffix && !can_s {
            continue;
        }
        if occupied.contains(&fam.group) || fam.groups.iter().any(|g| occupied.contains(g)) {
            continue;
        }
        for m in pool.eligible_family_mods(fam, orb_floor) {
            if homogenise
                && !item_tag_set.is_empty()
                && !m.tags.iter().any(|t| item_tag_set.contains(t.as_str()))
            {
                continue;
            }
            let w = m.weight as f64;
            if w > 0.0 {
                weighted.push((m, w));
                total_w += w;
            }
        }
    }

    if total_w <= 0.0 || weighted.is_empty() {
        return None;
    }
    let mut r = rng.gen_range(0.0..total_w);
    for (m, w) in &weighted {
        r -= *w;
        if r <= 0.0 {
            return Some(mod_def_to_concrete(m, false, false, false));
        }
    }
    Some(mod_def_to_concrete(weighted.last().unwrap().0, false, false, false))
}

pub(crate) fn remove_one_concrete_mod<R: Rng>(
    item: &mut ConcreteItem,
    side_filter: Option<AffixSide>,
    whittle_lowest: bool,
    rng: &mut R,
) -> Option<ConcreteMod> {
    let mut idxs: Vec<usize> = item
        .mods
        .iter()
        .enumerate()
        .filter(|(_, m)| !m.fractured && side_filter.is_none_or(|sd| m.side == sd))
        .map(|(i, _)| i)
        .collect();
    if idxs.is_empty() {
        return None;
    }
    if whittle_lowest {
        let min_lvl = idxs
            .iter()
            .map(|&i| item.mods[i].required_level)
            .min()
            .unwrap();
        idxs.retain(|&i| item.mods[i].required_level == min_lvl);
    }
    let pick = idxs[rng.gen_range(0..idxs.len())];
    Some(item.mods.remove(pick))
}

pub(crate) fn sample_reveal_3_concrete<R: Rng>(
    item: &ConcreteItem,
    pool: &ModPool,
    side: AffixSide,
    orb_floor: u32,
    rng: &mut R,
) -> Vec<ConcreteMod> {
    let occupied = item_groups(item);
    let mut seen: HashSet<&str> = HashSet::new();
    let mut fams: Vec<(&ModFamily, f64, Vec<&ModDef>)> = Vec::new();

    for fam in pool.regular_families.iter().chain(pool.desecrated_families.iter()) {
        if fam.side != side || !seen.insert(fam.group.as_str()) {
            continue;
        }
        if occupied.contains(&fam.group) || fam.groups.iter().any(|g| occupied.contains(g)) {
            continue;
        }
        let elig = pool.eligible_family_mods(fam, orb_floor);
        let tw: f64 = elig.iter().map(|m| m.weight as f64).sum();
        if tw > 0.0 {
            fams.push((fam, tw, elig));
        }
    }

    let mut chosen = Vec::new();
    let k = 3.min(fams.len());
    for _ in 0..k {
        let sum_w: f64 = fams.iter().map(|(_, w, _)| *w).sum();
        if sum_w <= 0.0 {
            break;
        }
        let mut r = rng.gen_range(0.0..sum_w);
        let mut pick_idx = fams.len() - 1;
        for (i, (_, w, _)) in fams.iter().enumerate() {
            r -= *w;
            if r <= 0.0 {
                pick_idx = i;
                break;
            }
        }
        let (_, _, elig) = fams.remove(pick_idx);
        let tw: f64 = elig.iter().map(|m| m.weight as f64).sum();
        let mut rm = rng.gen_range(0.0..tw);
        let mut picked_m = *elig.last().unwrap();
        for m in &elig {
            rm -= m.weight as f64;
            if rm <= 0.0 {
                picked_m = *m;
                break;
            }
        }
        chosen.push(mod_def_to_concrete(picked_m, false, false, true));
    }
    chosen
}

fn pick_best_reveal_option<S: std::hash::BuildHasher>(
    item: &ConcreteItem,
    options: &[ConcreteMod],
    pool: &ModPool,
    state_to_id: &HashMap<CraftState, usize, S>,
    values: &[f64],
    track_w: bool,
    track_h: bool,
) -> Option<(ConcreteMod, f64)> {
    let mut best: Option<(ConcreteMod, f64)> = None;
    for opt in options {
        let mut cand = item.clone();
        cand.mods.push(opt.clone());
        let abs = abstract_concrete_item(&cand, pool, track_w, track_h);
        let val = if pool.goal.is_goal(&abs) {
            0.0
        } else {
            state_to_id
                .get(&abs)
                .map(|&id| values[id])
                .unwrap_or(f64::INFINITY)
        };
        if best.as_ref().is_none_or(|(_, bv)| val < *bv) {
            best = Some((opt.clone(), val));
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_concrete_action<R: Rng, S: std::hash::BuildHasher>(
    item: &mut ConcreteItem,
    act_name: &str,
    dataset: &RepoeDataset,
    pool: &ModPool,
    spec: &CraftSpec,
    _engine: &ActionEngine,
    state_to_id: &HashMap<CraftState, usize, S>,
    values: &[f64],
    track_w: bool,
    track_h: bool,
    rng: &mut R,
) -> bool {
    let name = act_name;

    // 1. Transmutation (Normal -> Magic +1 mod)
    if name.contains("Transmutation") {
        let floor = if name.contains("Perfect") {
            PERFECT_TRANSMUTE_ILVL_FLOOR
        } else if name.contains("Greater") {
            GREATER_TRANSMUTE_ILVL_FLOOR
        } else {
            0
        };
        item.rarity = ItemRarity::Magic;
        if let Some(m) = roll_one_concrete_mod(item, pool, None, floor, false, rng) {
            item.mods.push(m);
        }
        return true;
    }

    // 2. Augmentation (Magic +1 mod)
    if name.contains("Augmentation") {
        let floor = if name.contains("Perfect") {
            PERFECT_TRANSMUTE_ILVL_FLOOR
        } else if name.contains("Greater") {
            GREATER_TRANSMUTE_ILVL_FLOOR
        } else {
            0
        };
        if let Some(m) = roll_one_concrete_mod(item, pool, None, floor, false, rng) {
            item.mods.push(m);
        }
        return true;
    }

    // 3. Regal (Magic -> Rare +1 mod)
    if name.contains("Regal") {
        let floor = if name.contains("Perfect") {
            PERFECT_ORB_ILVL_FLOOR
        } else if name.contains("Greater") {
            GREATER_ORB_ILVL_FLOOR
        } else {
            0
        };
        let homog = name.contains("Homogenising");
        item.rarity = ItemRarity::Rare;
        if let Some(m) = roll_one_concrete_mod(item, pool, None, floor, homog, rng) {
            item.mods.push(m);
        }
        return true;
    }

    // 4. Alchemy (Normal/Magic -> Rare 4 mods)
    if name.contains("Alchemy") {
        item.rarity = ItemRarity::Rare;
        item.mods.retain(|m| m.fractured);
        while item.mods.len() < 4 {
            let Some(m) = roll_one_concrete_mod(item, pool, None, 0, false, rng) else {
                break;
            };
            item.mods.push(m);
        }
        return true;
    }

    // 5. Annul (+ Omen of Light / Sinistral / Dextral)
    if name.contains("Annul") {
        if name.contains("Omen of Light") {
            if let Some(pos) = item.mods.iter().position(|m| m.desecrated && !m.fractured) {
                item.mods.remove(pos);
            }
            return true;
        }
        let side = if name.contains("Sinistral") {
            Some(AffixSide::Prefix)
        } else if name.contains("Dextral") {
            Some(AffixSide::Suffix)
        } else {
            None
        };
        remove_one_concrete_mod(item, side, false, rng);
        return true;
    }

    // 6. Exalted Orb (+/- Greater Exaltation +2 mods / Sinistral / Dextral / Homogenising)
    if name.contains("Exalt") {
        let floor = if name.contains("Perfect") {
            PERFECT_ORB_ILVL_FLOOR
        } else if name.contains("Greater Exalt") {
            GREATER_ORB_ILVL_FLOOR
        } else {
            0
        };
        let side = if name.contains("Sinistral") {
            Some(AffixSide::Prefix)
        } else if name.contains("Dextral") {
            Some(AffixSide::Suffix)
        } else {
            None
        };
        let homog = name.contains("Homogenising");
        let rolls = if name.contains("Greater Exaltation") { 2 } else { 1 };
        for _ in 0..rolls {
            if let Some(m) = roll_one_concrete_mod(item, pool, side, floor, homog, rng) {
                item.mods.push(m);
            }
        }
        return true;
    }

    // 7. Chaos Orb (PoE2 1-mod swap +/- Whittling / Erasure, or PoE1 full reroll)
    if name.contains("Chaos") {
        if spec.game == GameMode::Poe1 {
            item.mods.retain(|m| m.fractured);
            let target_cnt = 4usize.max(item.mods.len());
            while item.mods.len() < target_cnt {
                let Some(m) = roll_one_concrete_mod(item, pool, None, 0, false, rng) else {
                    break;
                };
                item.mods.push(m);
            }
            return true;
        }
        let floor = if name.contains("Perfect") {
            PERFECT_ORB_ILVL_FLOOR
        } else if name.contains("Greater") {
            GREATER_ORB_ILVL_FLOOR
        } else {
            0
        };
        let whittle = name.contains("Whittling");
        let side = if name.contains("Sinistral") {
            Some(AffixSide::Prefix)
        } else if name.contains("Dextral") {
            Some(AffixSide::Suffix)
        } else {
            None
        };
        remove_one_concrete_mod(item, side, whittle, rng);
        if let Some(m) = roll_one_concrete_mod(item, pool, None, floor, false, rng) {
            item.mods.push(m);
        }
        return true;
    }

    // 8. Fracturing Orb (PoE2 1.0.0 requires >= 4 FRACTURABLE modifiers — Desecrated mods do not count!)
    if name == "Fracturing Orb" {
        if !item.mods.iter().any(|m| m.fractured) {
            let elig: Vec<usize> = item
                .mods
                .iter()
                .enumerate()
                .filter(|(_, m)| spec.game == GameMode::Poe1 || !m.desecrated)
                .map(|(i, _)| i)
                .collect();
            let min_req = if spec.game == GameMode::Poe2 { 4 } else { 4 };
            if elig.len() >= min_req {
                let pick = elig[rng.gen_range(0..elig.len())];
                item.mods[pick].fractured = true;
            }
        }
        return true;
    }

    // 8b. Hold Unrevealed Desecration Bone (occupies 1 open slot until revealed at Well of Souls)
    if name.starts_with("Hold Unrevealed") {
        let side = if name.contains("Prefix") {
            AffixSide::Prefix
        } else if name.contains("Suffix") {
            AffixSide::Suffix
        } else if count_side(item, AffixSide::Prefix) < pool.max_prefixes as usize {
            AffixSide::Prefix
        } else {
            AffixSide::Suffix
        };
        let side_cap = if side == AffixSide::Prefix {
            pool.max_prefixes as usize
        } else {
            pool.max_suffixes as usize
        };
        if count_side(item, side) < side_cap {
            let is_anc = name.contains("Ancient");
            let bone_id = if is_anc {
                "UnrevealedAncientBone"
            } else {
                "UnrevealedDesecratedBone"
            };
            item.mods.push(ConcreteMod {
                mod_id: bone_id.to_string(),
                side,
                primary_group: bone_id.to_string(),
                groups: vec![bone_id.to_string()],
                tier: 1,
                required_level: 100,
                tags: Vec::new(),
                fractured: false,
                crafted: false,
                desecrated: true,
            });
            return true;
        }
        return false;
    }

    // 9. Desecration / Ancient Desecration / Veiled Orb / Reveal Unrevealed Bone
    if name.contains("Desecrate")
        || name.contains("Ancient")
        || name.contains("Veiled")
        || name.starts_with("Reveal Unrevealed")
    {
        if name.starts_with("Reveal Unrevealed") {
            item.mods.retain(|m| {
                m.mod_id != "UnrevealedDesecratedBone" && m.mod_id != "UnrevealedAncientBone"
            });
        }
        let floor = if name.contains("Ancient") {
            ANCIENT_BONE_ILVL_FLOOR
        } else {
            0
        };
        let echo = name.contains("Abyssal Echoes");

        let reveal_side = if name.contains("6-mod Swap") {
            let rem_side = if name.contains("Sinistral") {
                Some(AffixSide::Prefix)
            } else if name.contains("Dextral") {
                Some(AffixSide::Suffix)
            } else {
                None
            };
            let removed = remove_one_concrete_mod(item, rem_side, false, rng);
            removed.map(|m| m.side).unwrap_or(AffixSide::Prefix)
        } else if name.contains("Prefix") {
            AffixSide::Prefix
        } else if name.contains("Suffix") {
            AffixSide::Suffix
        } else if count_side(item, AffixSide::Prefix) < pool.max_prefixes as usize {
            AffixSide::Prefix
        } else {
            AffixSide::Suffix
        };

        let opts1 = sample_reveal_3_concrete(item, pool, reveal_side, floor, rng);
        if let Some((best1, v1)) =
            pick_best_reveal_option(item, &opts1, pool, state_to_id, values, track_w, track_h)
        {
            if echo {
                // Compare Draw 1 against a fresh Draw 2 if Draw 1 isn't already goal/better than current V.
                let cur_abs = abstract_concrete_item(item, pool, track_w, track_h);
                let cur_v = state_to_id
                    .get(&cur_abs)
                    .map(|&id| values[id])
                    .unwrap_or(f64::INFINITY);
                if v1 > cur_v * 0.92 && v1 > 0.0 {
                    let opts2 = sample_reveal_3_concrete(item, pool, reveal_side, floor, rng);
                    if let Some((best2, _)) = pick_best_reveal_option(
                        item,
                        &opts2,
                        pool,
                        state_to_id,
                        values,
                        track_w,
                        track_h,
                    ) {
                        item.mods.push(best2);
                        return true;
                    }
                }
            }
            item.mods.push(best1);
        }
        return true;
    }

    // 10. Essences (Magic->Rare upgrade or Perfect Essence swap +/- Crystallisation)
    if let Some(ess) = dataset
        .essences
        .values()
        .find(|e| name.starts_with(&e.name))
    {
        let mod_id = ess
            .mods
            .get(&pool.base.item_class)
            .or_else(|| ess.mods.get("default"));
        let Some(mid) = mod_id else {
            return false;
        };
        let Some(mdef) = pool.all_mods.iter().find(|m| &m.id == mid) else {
            return false;
        };
        if item.rarity == ItemRarity::Magic {
            item.rarity = ItemRarity::Rare;
            item.mods.push(mod_def_to_concrete(mdef, false, true, false));
            return true;
        }
        if spec.game == GameMode::Poe2 {
            let side_cap = if mdef.side == AffixSide::Prefix {
                pool.max_prefixes as usize
            } else {
                pool.max_suffixes as usize
            };
            let side_open = count_side(item, mdef.side) < side_cap;
            let rem_side = if name.contains("Sinistral") {
                Some(AffixSide::Prefix)
            } else if name.contains("Dextral") {
                Some(AffixSide::Suffix)
            } else if side_open {
                None
            } else {
                Some(mdef.side)
            };
            remove_one_concrete_mod(item, rem_side, false, rng);
            item.mods.push(mod_def_to_concrete(mdef, false, true, false));
            return true;
        }
        // PoE1 Essence: reforges Rare with guaranteed essence mod (+ up to 3 random mods)
        item.rarity = ItemRarity::Rare;
        item.mods.retain(|m| m.fractured);
        item.mods.push(mod_def_to_concrete(mdef, false, true, false));
        while item.mods.len() < 4 {
            let Some(m) = roll_one_concrete_mod(item, pool, None, 0, false, rng) else {
                break;
            };
            item.mods.push(m);
        }
        return true;
    }

    // 10b. PoE1 Orb of Scouring (respects fractured / metamod locks)
    if name.contains("Scouring") {
        let keep_p = item.mods.iter().any(|m| m.crafted && m.primary_group == "MetamodPrefixesLocked");
        let keep_s = item.mods.iter().any(|m| m.crafted && m.primary_group == "MetamodSuffixesLocked");
        item.mods.retain(|m| {
            m.fractured
                || (keep_p && m.side == AffixSide::Prefix)
                || (keep_s && m.side == AffixSide::Suffix)
        });
        if item.mods.is_empty() {
            item.rarity = ItemRarity::Normal;
        }
        return true;
    }

    // 10c. PoE1 Bench Metamods (Prefixes / Suffixes Cannot Be Changed)
    if name.starts_with("Bench: Prefixes Cannot Be Changed") {
        if !item.mods.iter().any(|m| m.crafted) && count_side(item, AffixSide::Suffix) < pool.max_suffixes as usize {
            item.mods.push(ConcreteMod {
                mod_id: "MetamodPrefixesCannotBeChanged".to_string(),
                side: AffixSide::Suffix,
                primary_group: "MetamodPrefixesLocked".to_string(),
                groups: vec!["MetamodPrefixesLocked".to_string()],
                tier: 1,
                required_level: 1,
                tags: Vec::new(),
                fractured: false,
                crafted: true,
                desecrated: false,
            });
            return true;
        }
    }
    if name.starts_with("Bench: Suffixes Cannot Be Changed") {
        if !item.mods.iter().any(|m| m.crafted) && count_side(item, AffixSide::Prefix) < pool.max_prefixes as usize {
            item.mods.push(ConcreteMod {
                mod_id: "MetamodSuffixesCannotBeChanged".to_string(),
                side: AffixSide::Prefix,
                primary_group: "MetamodSuffixesLocked".to_string(),
                groups: vec!["MetamodSuffixesLocked".to_string()],
                tier: 1,
                required_level: 1,
                tags: Vec::new(),
                fractured: false,
                crafted: true,
                desecrated: false,
            });
            return true;
        }
    }

    // 11. Bloodvial / Bloodforged Reforge (direct single-step approximation if triggered)
    if name.contains("Reforging Bench") && !pool.bloodforged_families.is_empty() {
        let mut weighted: Vec<(&ModDef, f64)> = Vec::new();
        let mut total = 0.0;
        for fam in &pool.bloodforged_families {
            for m in pool.eligible_family_mods(fam, BLOODVIAL_ILVL_FLOOR) {
                let w = m.weight as f64;
                if w > 0.0 {
                    weighted.push((m, w));
                    total += w;
                }
            }
        }
        if total > 0.0 {
            remove_one_concrete_mod(item, Some(AffixSide::Suffix), false, rng);
            let mut r = rng.gen_range(0.0..total);
            let mut picked = weighted.last().unwrap().0;
            for (m, w) in &weighted {
                r -= *w;
                if r <= 0.0 {
                    picked = *m;
                    break;
                }
            }
            item.mods.push(mod_def_to_concrete(picked, true, false, false));
            return true;
        }
    }

    false
}
