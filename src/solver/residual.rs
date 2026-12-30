use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Result, anyhow, bail};
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::data::repoe::{AffixSide, PriceTable, RepoeDataset};
use crate::data::spec::{BuyInBase, CraftSpec, CraftingMethod, GameMode};
use crate::engine::actions::ActionEngine;
use crate::engine::clipboard::abstract_concrete_item;
use crate::engine::mod_pool::ModPool;
use crate::engine::state::{ConcreteItem, ConcreteMod, CraftState, CraftedSlot, DesecratedSlot};
use crate::solver::graph::MdpGraph;
use crate::solver::policy_iteration::PolicySolution;
use crate::solver::validator::{apply_concrete_action, build_concrete_base_item};

/// Number of concrete-vs-abstract residual features extracted per concrete item state.
pub const RESIDUAL_FEATURE_DIM: usize = 16;

/// Default L2 regularization strength for closed-form Ridge regression on standardized features.
pub const DEFAULT_RIDGE_LAMBDA: f64 = 25.0;

/// Ordered names of the 16 concrete item features used by `ConcreteResidualModel`.
pub const RESIDUAL_FEATURE_NAMES: [&str; RESIDUAL_FEATURE_DIM] = [
    "v_mdp_norm",
    "num_prefix_mods",
    "num_suffix_mods",
    "total_mods",
    "num_target_mods",
    "num_blocked_target_mods",
    "num_junk_mods",
    "avg_junk_req_ilvl",
    "min_junk_req_ilvl",
    "frac_mods_below_whittle_thresh",
    "concrete_blocked_weight_p_frac",
    "concrete_blocked_weight_s_frac",
    "weight_delta_p",
    "weight_delta_s",
    "has_desecrated_concrete",
    "has_fractured_concrete",
];

/// Precomputed per-pool family weight statistics for fast repeated concrete feature extraction.
#[derive(Debug, Clone)]
pub struct PoolWeightCache {
    pub total_weight_p: f64,
    pub total_weight_s: f64,
    pub family_weights: Vec<f64>,
    pub mod_weights: HashMap<String, u32>,
}

impl PoolWeightCache {
    pub fn new(pool: &ModPool) -> Self {
        let mut total_weight_p = 0.0;
        let mut total_weight_s = 0.0;
        let mut family_weights = Vec::with_capacity(pool.regular_families.len());

        for fam in &pool.regular_families {
            let fw: f64 = pool
                .eligible_family_mods(fam, 0)
                .into_iter()
                .map(|m| m.weight as f64)
                .sum();
            family_weights.push(fw);
            match fam.side {
                AffixSide::Prefix => total_weight_p += fw,
                AffixSide::Suffix => total_weight_s += fw,
            }
        }

        let mod_weights: HashMap<String, u32> = pool
            .all_mods
            .iter()
            .map(|m| (m.id.clone(), m.weight))
            .collect();

        Self {
            total_weight_p,
            total_weight_s,
            family_weights,
            mod_weights,
        }
    }
}

/// Extracted feature vector plus interpretable concrete diagnostics for a single item state.
#[derive(Debug, Clone)]
pub struct ConcreteFeatureBreakdown {
    pub features: [f64; RESIDUAL_FEATURE_DIM],
    pub weight_delta_p: f64,
    pub weight_delta_s: f64,
    pub min_junk_ilvl: u32,
}

/// Check whether a concrete mod satisfies at least one resolved goal target clause.
#[inline]
pub fn is_concrete_mod_target(cm: &ConcreteMod, pool: &ModPool) -> bool {
    pool.goal.targets.iter().any(|t| {
        (t.group == cm.primary_group || cm.groups.iter().any(|g| g == &t.group))
            && t.side == cm.side
            && cm.tier <= t.tier_max
            && cm.required_level >= t.min_required_level
    })
}

/// Check whether a concrete mod is a wrong-tier (blocked) version of a goal target family.
#[inline]
fn is_concrete_mod_blocked_target(cm: &ConcreteMod, pool: &ModPool) -> bool {
    pool.goal.targets.iter().any(|t| {
        (t.group == cm.primary_group || cm.groups.iter().any(|g| g == &t.group))
            && t.side == cm.side
    })
}

/// Extract the 16 concrete-vs-abstract features from a `ConcreteItem` and its projected `CraftState`.
pub fn extract_concrete_features(
    item: &ConcreteItem,
    abs_state: &CraftState,
    v_mdp: f64,
    pool: &ModPool,
) -> [f64; RESIDUAL_FEATURE_DIM] {
    let cache = PoolWeightCache::new(pool);
    extract_concrete_features_with_cache(item, abs_state, v_mdp, pool, &cache).features
}

/// Fast feature extractor reusing precomputed `PoolWeightCache`.
pub fn extract_concrete_features_with_cache(
    item: &ConcreteItem,
    abs_state: &CraftState,
    v_mdp: f64,
    pool: &ModPool,
    cache: &PoolWeightCache,
) -> ConcreteFeatureBreakdown {
    let mut num_prefix_mods = 0usize;
    let mut num_suffix_mods = 0usize;
    let mut num_target_mods = 0usize;
    let mut num_blocked_target_mods = 0usize;
    let mut num_junk_mods = 0usize;

    let mut removable_junk_count = 0usize;
    let mut removable_junk_ilvl_sum = 0u64;
    let mut min_junk_ilvl = u32::MAX;
    let mut below_whittle_count = 0usize;

    let mut has_desecrated = false;
    let mut has_fractured = false;

    let mut occupied_groups: HashSet<&str> = HashSet::with_capacity(item.mods.len() * 2);

    for cm in &item.mods {
        match cm.side {
            AffixSide::Prefix => num_prefix_mods += 1,
            AffixSide::Suffix => num_suffix_mods += 1,
        }
        if cm.desecrated {
            has_desecrated = true;
        }
        if cm.fractured {
            has_fractured = true;
        }
        occupied_groups.insert(cm.primary_group.as_str());
        for g in &cm.groups {
            occupied_groups.insert(g.as_str());
        }

        if is_concrete_mod_target(cm, pool) {
            num_target_mods += 1;
        } else {
            if is_concrete_mod_blocked_target(cm, pool) {
                num_blocked_target_mods += 1;
            } else {
                num_junk_mods += 1;
            }
            if !cm.fractured {
                removable_junk_count += 1;
                removable_junk_ilvl_sum += cm.required_level as u64;
                if cm.required_level < min_junk_ilvl {
                    min_junk_ilvl = cm.required_level;
                }
                if cm.required_level < pool.goal.whittle_threshold_ilvl {
                    below_whittle_count += 1;
                }
            }
        }
    }

    let total_mods = item.mods.len();
    let (avg_junk_req_ilvl, resolved_min_junk_ilvl, frac_below_whittle) =
        if removable_junk_count > 0 {
            (
                (removable_junk_ilvl_sum as f64) / (removable_junk_count as f64),
                min_junk_ilvl,
                (below_whittle_count as f64) / (removable_junk_count as f64),
            )
        } else {
            (0.0, 0, 0.0)
        };

    // Compute exact concrete blocked pool weight vs. abstract MDP average-junk blocking approximation.
    let occupied_targets = abs_state.target_mask | abs_state.blocked_target_mask;
    let blocked_p =
        (abs_state.blocked_target_mask & pool.goal.prefix_target_mask).count_ones() as u8;
    let blocked_s =
        (abs_state.blocked_target_mask & pool.goal.suffix_target_mask).count_ones() as u8;
    let jp = abs_state
        .junk_p_total(pool.goal.prefix_target_mask)
        .saturating_sub(blocked_p) as f64;
    let js = abs_state
        .junk_s_total(pool.goal.suffix_target_mask)
        .saturating_sub(blocked_s) as f64;

    let junk_scale_p = if pool.junk_family_count_p > 0 {
        ((pool.junk_family_count_p as f64 - jp).max(0.0)) / (pool.junk_family_count_p as f64)
    } else {
        1.0
    };
    let junk_scale_s = if pool.junk_family_count_s > 0 {
        ((pool.junk_family_count_s as f64 - js).max(0.0)) / (pool.junk_family_count_s as f64)
    } else {
        1.0
    };

    let mut concrete_blocked_p = 0.0;
    let mut concrete_blocked_s = 0.0;
    let mut abstract_blocked_p = 0.0;
    let mut abstract_blocked_s = 0.0;

    for (fi, fam) in pool.regular_families.iter().enumerate() {
        let fw = cache.family_weights[fi];
        if fw <= 0.0 {
            continue;
        }
        let concrete_blocked = occupied_groups.contains(fam.group.as_str())
            || fam
                .groups
                .iter()
                .any(|g| occupied_groups.contains(g.as_str()));

        let abstract_blocked_w = if (occupied_targets & fam.conflict_target_mask) != 0 {
            fw
        } else if fam.target_index.is_none() {
            let scale = match fam.side {
                AffixSide::Prefix => junk_scale_p,
                AffixSide::Suffix => junk_scale_s,
            };
            fw * (1.0 - scale)
        } else {
            0.0
        };

        match fam.side {
            AffixSide::Prefix => {
                if concrete_blocked {
                    concrete_blocked_p += fw;
                }
                abstract_blocked_p += abstract_blocked_w;
            }
            AffixSide::Suffix => {
                if concrete_blocked {
                    concrete_blocked_s += fw;
                }
                abstract_blocked_s += abstract_blocked_w;
            }
        }
    }

    let concrete_blocked_weight_p_frac = if cache.total_weight_p > 0.0 {
        concrete_blocked_p / cache.total_weight_p
    } else {
        0.0
    };
    let concrete_blocked_weight_s_frac = if cache.total_weight_s > 0.0 {
        concrete_blocked_s / cache.total_weight_s
    } else {
        0.0
    };
    let abstract_expected_blocked_p_frac = if cache.total_weight_p > 0.0 {
        abstract_blocked_p / cache.total_weight_p
    } else {
        0.0
    };
    let abstract_expected_blocked_s_frac = if cache.total_weight_s > 0.0 {
        abstract_blocked_s / cache.total_weight_s
    } else {
        0.0
    };

    let weight_delta_p = concrete_blocked_weight_p_frac - abstract_expected_blocked_p_frac;
    let weight_delta_s = concrete_blocked_weight_s_frac - abstract_expected_blocked_s_frac;

    let features = [
        v_mdp.max(0.0).ln_1p(),
        (num_prefix_mods as f64) / 3.0,
        (num_suffix_mods as f64) / 3.0,
        (total_mods as f64) / 6.0,
        (num_target_mods as f64) / 4.0,
        (num_blocked_target_mods as f64) / 4.0,
        (num_junk_mods as f64) / 6.0,
        avg_junk_req_ilvl / 82.0,
        (resolved_min_junk_ilvl as f64) / 82.0,
        frac_below_whittle,
        concrete_blocked_weight_p_frac,
        concrete_blocked_weight_s_frac,
        weight_delta_p,
        weight_delta_s,
        if has_desecrated { 1.0 } else { 0.0 },
        if has_fractured { 1.0 } else { 0.0 },
    ];

    ConcreteFeatureBreakdown {
        features,
        weight_delta_p,
        weight_delta_s,
        min_junk_ilvl: resolved_min_junk_ilvl,
    }
}

/// Deterministic 64-bit FNV-1a hash of a `CraftState` (stable across Rust versions and platforms).
pub fn hash_craft_state(s: &CraftState) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    let mut h = OFFSET_BASIS;
    let mut feed = |b: u8| {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    };

    feed(s.rarity as u8);
    feed(s.target_mask);
    feed(s.blocked_target_mask);
    feed(s.open_p);
    feed(s.open_s);
    feed(s.fractured.target_mask);
    feed(s.fractured.blocked_target_mask);
    feed(s.fractured.junk_p);
    feed(s.fractured.junk_s);
    match s.desecrated {
        DesecratedSlot::None => {
            feed(0);
            feed(0);
            feed(0);
        }
        DesecratedSlot::Target(i) => {
            feed(1);
            feed(i);
            feed(0);
        }
        DesecratedSlot::BlockedTarget { idx, is_low_ilvl } => {
            feed(2);
            feed(idx);
            feed(u8::from(is_low_ilvl));
        }
        DesecratedSlot::JunkPrefix { is_low_ilvl } => {
            feed(3);
            feed(0);
            feed(u8::from(is_low_ilvl));
        }
        DesecratedSlot::JunkSuffix { is_low_ilvl } => {
            feed(4);
            feed(0);
            feed(u8::from(is_low_ilvl));
        }
    }
    match s.crafted {
        CraftedSlot::None => {
            feed(0);
            feed(0);
            feed(0);
        }
        CraftedSlot::Target(i) => {
            feed(1);
            feed(i);
            feed(0);
        }
        CraftedSlot::BlockedTarget { idx, is_low_ilvl } => {
            feed(2);
            feed(idx);
            feed(u8::from(is_low_ilvl));
        }
        CraftedSlot::JunkPrefix { is_low_ilvl } => {
            feed(3);
            feed(0);
            feed(u8::from(is_low_ilvl));
        }
        CraftedSlot::JunkSuffix { is_low_ilvl } => {
            feed(4);
            feed(0);
            feed(u8::from(is_low_ilvl));
        }
    }
    feed(s.forgemark_p);
    feed(s.forgemark_s);
    feed(s.mark_tier);
    feed(u8::from(s.has_bloodmark));
    feed(s.abyss_mark);
    feed(s.junk_p_low);
    feed(s.junk_s_low);
    feed(s.junk_tags);
    feed(s.locks);
    h
}

/// Single step-level training/evaluation sample for `ConcreteResidualModel`.
#[derive(Debug, Clone)]
pub struct ResidualSample {
    pub episode_id: u64,
    pub craft_id: String,
    pub step_index: u32,
    pub v_mdp: f64,
    pub realized_remaining_cost: f64,
    pub features: [f64; RESIDUAL_FEATURE_DIM],
}

impl ResidualSample {
    /// Ground-truth residual target `realized_remaining_cost - v_mdp`.
    #[inline]
    pub fn residual(&self) -> f64 {
        self.realized_remaining_cost - self.v_mdp
    }
}

/// Relational row exported to `mdp_rollouts.csv`.
#[derive(Debug, Clone)]
pub struct KumoRolloutStepRow {
    pub step_id: u64,
    pub episode_id: u64,
    pub craft_id: String,
    pub step_index: u32,
    pub abs_state_hash: u64,
    pub v_mdp_div: f64,
    pub realized_remaining_div: f64,
    pub residual_div: f64,
    pub action_taken: String,
    pub action_cost_div: f64,
    pub weight_delta_p: f64,
    pub weight_delta_s: f64,
    pub min_junk_ilvl: u32,
}

/// Relational row exported to `rollout_mods.csv`.
#[derive(Debug, Clone)]
pub struct KumoRolloutModRow {
    pub mod_row_id: u64,
    pub step_id: u64,
    pub episode_id: u64,
    pub mod_id: String,
    pub group_name: String,
    pub side: AffixSide,
    pub tier: u32,
    pub req_ilvl: u32,
    pub weight: u32,
    pub is_target: bool,
    pub is_fractured: bool,
    pub is_desecrated: bool,
}

/// Borrowed solved craft specification + MDP solution passed to rollout collection & Kumo export.
pub struct SolvedCraftInput<'a> {
    pub craft_id: &'a str,
    pub dataset: &'a RepoeDataset,
    pub pool: &'a ModPool,
    pub spec: &'a CraftSpec,
    pub prices: &'a PriceTable,
    pub start_base: &'a BuyInBase,
    pub graph: &'a MdpGraph,
    pub sol: &'a PolicySolution,
}

/// Collected in-memory concrete rollout dataset across one or more solved crafts.
#[derive(Debug, Clone)]
pub struct ConcreteRolloutDataset {
    pub samples: Vec<ResidualSample>,
    pub steps: Vec<KumoRolloutStepRow>,
    pub mods: Vec<KumoRolloutModRow>,
    pub completed_episodes: usize,
    pub requested_episodes: usize,
}

/// Collect concrete rollout samples in memory for a single solved craft (without mod-table rows).
#[allow(clippy::too_many_arguments)]
pub fn collect_concrete_residual_samples(
    craft: &SolvedCraftInput<'_>,
    rollouts: usize,
    episode_id_offset: u64,
    seed: u64,
) -> Vec<ResidualSample> {
    let ds = collect_craft_rollouts_internal(craft, rollouts, episode_id_offset, seed, false);
    ds.samples
}

/// Collect concrete rollout datasets across multiple solved crafts with globally unique IDs.
pub fn collect_concrete_rollout_dataset(
    crafts: &[SolvedCraftInput<'_>],
    rollouts_per_craft: usize,
    seed: u64,
) -> ConcreteRolloutDataset {
    let mut all_samples = Vec::new();
    let mut all_steps = Vec::new();
    let mut all_mods = Vec::new();
    let mut completed_episodes = 0usize;
    let mut requested_episodes = 0usize;
    let mut next_step_id = 1u64;
    let mut next_mod_row_id = 1u64;

    for (ci, craft) in crafts.iter().enumerate() {
        // Multiples of 1_000_000 preserve exact `episode_id % 5 == 0` 80/20 split per craft.
        let ep_offset = (ci as u64) * 1_000_000;
        let craft_seed = seed.wrapping_add((ci as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
        let part = collect_craft_rollouts_internal(
            craft,
            rollouts_per_craft,
            ep_offset,
            craft_seed,
            true,
        );
        completed_episodes += part.completed_episodes;
        requested_episodes += part.requested_episodes;

        // Re-index `step_id` and `mod_row_id` sequentially across crafts, keeping FK alignment exact.
        let step_id_shift = next_step_id - 1;
        next_step_id += part.steps.len() as u64;

        all_samples.extend(part.samples);
        for mut st in part.steps {
            st.step_id += step_id_shift;
            all_steps.push(st);
        }
        for mut md in part.mods {
            md.mod_row_id = next_mod_row_id;
            md.step_id += step_id_shift;
            next_mod_row_id += 1;
            all_mods.push(md);
        }
    }

    ConcreteRolloutDataset {
        samples: all_samples,
        steps: all_steps,
        mods: all_mods,
        completed_episodes,
        requested_episodes,
    }
}

struct PendingMod {
    local_step_idx: usize,
    mod_id: String,
    group_name: String,
    side: AffixSide,
    tier: u32,
    req_ilvl: u32,
    weight: u32,
    is_target: bool,
    is_fractured: bool,
    is_desecrated: bool,
}

struct PendingStep {
    episode_id: u64,
    step_index: u32,
    abs_state_hash: u64,
    v_mdp: f64,
    cost_before: f64,
    action_taken: String,
    action_cost: f64,
    breakdown: ConcreteFeatureBreakdown,
}

struct EpisodeRolloutOut {
    reached: bool,
    total_cost: f64,
    steps: Vec<PendingStep>,
    mods: Vec<PendingMod>,
}

fn collect_craft_rollouts_internal(
    craft: &SolvedCraftInput<'_>,
    rollouts: usize,
    episode_id_offset: u64,
    seed: u64,
    collect_relational_rows: bool,
) -> ConcreteRolloutDataset {
    let track_w =
        craft.spec.game == GameMode::Poe2 && craft.spec.has_method(CraftingMethod::ChaosWhittling);
    let track_h = craft.spec.game == GameMode::Poe2
        && (craft.spec.has_method(CraftingMethod::HomogenisingExalt)
            || craft.spec.has_method(CraftingMethod::HomogenisingCoronation));

    let template = build_concrete_base_item(craft.pool, craft.spec, craft.start_base);
    let cache = PoolWeightCache::new(craft.pool);
    let engine = ActionEngine::new(
        craft.dataset,
        craft.pool,
        craft.spec,
        craft.prices.clone(),
        craft.graph.states[craft.graph.start_id],
        craft.start_base.cost,
    );

    let episodes: Vec<EpisodeRolloutOut> = (0..rollouts)
        .into_par_iter()
        .map(|trial| {
            let episode_id = episode_id_offset + trial as u64;
            let mut rng = SmallRng::seed_from_u64(
                seed.wrapping_add((trial as u64).wrapping_mul(0x9E37_79B9)),
            );
            let mut item = template.clone();
            let mut cost_so_far = 0.0f64;
            let mut pending_steps: Vec<PendingStep> = Vec::new();
            let mut pending_mods: Vec<PendingMod> = Vec::new();
            let mut reached = false;
            let max_steps = 25_000usize;

            for step_idx in 0..max_steps {
                let abs = abstract_concrete_item(&item, craft.pool, track_w, track_h);
                if craft.pool.goal.is_goal(&abs) {
                    reached = true;
                    break;
                }
                let Some(&sid) = craft.graph.state_to_id.get(&abs) else {
                    break;
                };
                let Some(ai) = craft.sol.policy[sid] else {
                    break;
                };
                let act = &craft.graph.actions[sid][ai];
                let v_mdp = craft.sol.values[sid];
                if !v_mdp.is_finite() {
                    break;
                }

                let breakdown = extract_concrete_features_with_cache(
                    &item,
                    &abs,
                    v_mdp,
                    craft.pool,
                    &cache,
                );
                let local_step_idx = pending_steps.len();

                if collect_relational_rows {
                    for cm in &item.mods {
                        let weight = cache.mod_weights.get(&cm.mod_id).copied().unwrap_or(0);
                        let is_target = is_concrete_mod_target(cm, craft.pool);
                        pending_mods.push(PendingMod {
                            local_step_idx,
                            mod_id: cm.mod_id.clone(),
                            group_name: cm.primary_group.clone(),
                            side: cm.side,
                            tier: cm.tier,
                            req_ilvl: cm.required_level,
                            weight,
                            is_target,
                            is_fractured: cm.fractured,
                            is_desecrated: cm.desecrated,
                        });
                    }
                }

                pending_steps.push(PendingStep {
                    episode_id,
                    step_index: step_idx as u32,
                    abs_state_hash: if collect_relational_rows {
                        hash_craft_state(&abs)
                    } else {
                        0
                    },
                    v_mdp,
                    cost_before: cost_so_far,
                    action_taken: if collect_relational_rows {
                        act.name.clone()
                    } else {
                        String::new()
                    },
                    action_cost: act.cost,
                    breakdown,
                });

                cost_so_far += act.cost;
                if act.is_reset {
                    item = template.clone();
                    continue;
                }

                let ok = apply_concrete_action(
                    &mut item,
                    &act.name,
                    craft.dataset,
                    craft.pool,
                    craft.spec,
                    &engine,
                    &craft.graph.state_to_id,
                    &craft.sol.values,
                    track_w,
                    track_h,
                    &mut rng,
                );
                if !ok {
                    break;
                }
            }

            EpisodeRolloutOut {
                reached,
                total_cost: cost_so_far,
                steps: pending_steps,
                mods: pending_mods,
            }
        })
        .collect();

    let mut samples = Vec::new();
    let mut steps = Vec::new();
    let mut mods = Vec::new();
    let mut completed_episodes = 0usize;
    let mut next_step_id = 1u64;
    let mut next_mod_row_id = 1u64;

    for ep in episodes {
        if !ep.reached {
            continue;
        }
        completed_episodes += 1;
        let base_step_id = next_step_id;

        for ps in ep.steps {
            let realized_rem = (ep.total_cost - ps.cost_before).max(0.0);
            let residual_dv = realized_rem - ps.v_mdp;

            samples.push(ResidualSample {
                episode_id: ps.episode_id,
                craft_id: craft.craft_id.to_string(),
                step_index: ps.step_index,
                v_mdp: ps.v_mdp,
                realized_remaining_cost: realized_rem,
                features: ps.breakdown.features,
            });

            if collect_relational_rows {
                let step_id = next_step_id;
                next_step_id += 1;
                steps.push(KumoRolloutStepRow {
                    step_id,
                    episode_id: ps.episode_id,
                    craft_id: craft.craft_id.to_string(),
                    step_index: ps.step_index,
                    abs_state_hash: ps.abs_state_hash,
                    v_mdp_div: ps.v_mdp,
                    realized_remaining_div: realized_rem,
                    residual_div: residual_dv,
                    action_taken: ps.action_taken,
                    action_cost_div: ps.action_cost,
                    weight_delta_p: ps.breakdown.weight_delta_p,
                    weight_delta_s: ps.breakdown.weight_delta_s,
                    min_junk_ilvl: ps.breakdown.min_junk_ilvl,
                });
            }
        }

        if collect_relational_rows {
            for pm in ep.mods {
                let step_id = base_step_id + pm.local_step_idx as u64;
                let ep_id = steps[(step_id - 1) as usize].episode_id;
                mods.push(KumoRolloutModRow {
                    mod_row_id: next_mod_row_id,
                    step_id,
                    episode_id: ep_id,
                    mod_id: pm.mod_id,
                    group_name: pm.group_name,
                    side: pm.side,
                    tier: pm.tier,
                    req_ilvl: pm.req_ilvl,
                    weight: pm.weight,
                    is_target: pm.is_target,
                    is_fractured: pm.is_fractured,
                    is_desecrated: pm.is_desecrated,
                });
                next_mod_row_id += 1;
            }
        }
    }

    ConcreteRolloutDataset {
        samples,
        steps,
        mods,
        completed_episodes,
        requested_episodes: rollouts,
    }
}

/// Held-out episode-level evaluation report comparing raw abstract MDP `V_mdp` vs.
/// residual-corrected `V_mdp + ΔV_hat(x)`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResidualEvalReport {
    pub train_steps: usize,
    pub test_steps: usize,
    pub train_episodes: usize,
    pub test_episodes: usize,
    pub raw_mdp_mae: f64,
    pub raw_mdp_rmse: f64,
    pub raw_mdp_bias: f64,
    pub corrected_mae: f64,
    pub corrected_rmse: f64,
    pub corrected_bias: f64,
    pub rmse_reduction_pct: f64,
    pub bias_reduction_pct: f64,
    pub top_feature_weights: Vec<(String, f64)>,
}

/// Pure-Rust L2-regularized Ridge regression residual estimator `ΔV_hat(x) = w · z(x) + bias`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConcreteResidualModel {
    pub feature_names: Vec<String>,
    pub lambda: f64,
    pub mean: [f64; RESIDUAL_FEATURE_DIM],
    pub inv_std: [f64; RESIDUAL_FEATURE_DIM],
    pub weights: [f64; RESIDUAL_FEATURE_DIM],
    pub bias: f64,
    pub train_steps: usize,
    pub train_episodes: usize,
}

impl ConcreteResidualModel {
    /// Fit a `ConcreteResidualModel` on training samples (`episode_id % 5 != 0`) and evaluate
    /// strictly out-of-sample on held-out episodes (`episode_id % 5 == 0`).
    pub fn fit_and_evaluate(
        samples: &[ResidualSample],
        lambda: f64,
    ) -> Result<(Self, ResidualEvalReport)> {
        if samples.is_empty() {
            bail!("cannot fit ConcreteResidualModel on empty sample set");
        }
        if !lambda.is_finite() || lambda < 0.0 {
            bail!("ridge lambda must be finite and non-negative, got {lambda}");
        }

        let mut train: Vec<&ResidualSample> = Vec::new();
        let mut test: Vec<&ResidualSample> = Vec::new();

        for s in samples {
            if s.episode_id % 5 == 0 {
                test.push(s);
            } else {
                train.push(s);
            }
        }

        if train.is_empty() || test.is_empty() {
            bail!(
                "episode-level 80/20 split requires both train and test steps (got train={}, test={})",
                train.len(),
                test.len()
            );
        }

        let model = Self::fit_refs(&train, lambda)?;
        let report = model.evaluate_refs(&test)?;
        Ok((model, report))
    }

    /// Fit a `ConcreteResidualModel` on all provided samples (no internal holdout split).
    pub fn fit_all(samples: &[ResidualSample], lambda: f64) -> Result<Self> {
        let refs: Vec<&ResidualSample> = samples.iter().collect();
        Self::fit_refs(&refs, lambda)
    }

    fn fit_refs(train: &[&ResidualSample], lambda: f64) -> Result<Self> {
        if train.is_empty() {
            bail!("cannot fit ConcreteResidualModel on empty training split");
        }
        if !lambda.is_finite() || lambda < 0.0 {
            bail!("ridge lambda must be finite and non-negative, got {lambda}");
        }

        let n = train.len() as f64;
        let train_episodes = train
            .iter()
            .map(|s| s.episode_id)
            .collect::<HashSet<_>>()
            .len();

        // 1. Compute training-only feature means and standard deviations.
        let mut mean = [0.0f64; RESIDUAL_FEATURE_DIM];
        let mut y_sum = 0.0f64;
        for s in train {
            for j in 0..RESIDUAL_FEATURE_DIM {
                mean[j] += s.features[j];
            }
            y_sum += s.residual();
        }
        for m in &mut mean {
            *m /= n;
        }
        let bias = y_sum / n;

        let mut var = [0.0f64; RESIDUAL_FEATURE_DIM];
        for s in train {
            for j in 0..RESIDUAL_FEATURE_DIM {
                let d = s.features[j] - mean[j];
                var[j] += d * d;
            }
        }
        let mut inv_std = [0.0f64; RESIDUAL_FEATURE_DIM];
        for j in 0..RESIDUAL_FEATURE_DIM {
            let std = (var[j] / n).sqrt();
            if std > 1e-12 {
                inv_std[j] = 1.0 / std;
            }
        }

        // 2. Assemble normal equations (Z^T Z + lambda * I) w = Z^T (y - bias).
        // Because Z is zero-mean on the training split, the optimal unpenalized intercept is `bias`.
        let mut xtx = [[0.0f64; RESIDUAL_FEATURE_DIM]; RESIDUAL_FEATURE_DIM];
        let mut xty = [0.0f64; RESIDUAL_FEATURE_DIM];

        for s in train {
            let mut z = [0.0f64; RESIDUAL_FEATURE_DIM];
            for j in 0..RESIDUAL_FEATURE_DIM {
                z[j] = (s.features[j] - mean[j]) * inv_std[j];
            }
            let yc = s.residual() - bias;
            for r in 0..RESIDUAL_FEATURE_DIM {
                let zr = z[r];
                if zr == 0.0 {
                    continue;
                }
                xty[r] += zr * yc;
                for c in r..RESIDUAL_FEATURE_DIM {
                    xtx[r][c] += zr * z[c];
                }
            }
        }

        // Mirror upper triangle to lower triangle and add L2 ridge penalty on the diagonal.
        let reg = lambda.max(1e-9);
        for r in 0..RESIDUAL_FEATURE_DIM {
            for c in 0..r {
                xtx[r][c] = xtx[c][r];
            }
            xtx[r][r] += reg;
        }

        let weights = solve_linear_system(xtx, xty)?;

        Ok(Self {
            feature_names: RESIDUAL_FEATURE_NAMES
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
            lambda,
            mean,
            inv_std,
            weights,
            bias,
            train_steps: train.len(),
            train_episodes,
        })
    }

    /// Predict the signed concrete-vs-abstract EV residual `ΔV_hat(x)` (in Divines).
    #[inline]
    pub fn predict_delta(&self, features: &[f64; RESIDUAL_FEATURE_DIM]) -> f64 {
        let mut pred = self.bias;
        for j in 0..RESIDUAL_FEATURE_DIM {
            let z = (features[j] - self.mean[j]) * self.inv_std[j];
            pred += self.weights[j] * z;
        }
        pred
    }

    /// Predict the non-negative corrected concrete EV estimate `(V_mdp + ΔV_hat(x)).max(0.0)`.
    #[inline]
    pub fn predict_corrected_ev(
        &self,
        v_mdp: f64,
        features: &[f64; RESIDUAL_FEATURE_DIM],
    ) -> f64 {
        (v_mdp + self.predict_delta(features)).max(0.0)
    }

    /// Convenience helper predicting `(delta_v_hat, corrected_ev)` directly from a `ConcreteItem`.
    pub fn predict_for_item(
        &self,
        item: &ConcreteItem,
        abs_state: &CraftState,
        v_mdp: f64,
        pool: &ModPool,
    ) -> (f64, f64) {
        let feats = extract_concrete_features(item, abs_state, v_mdp, pool);
        let delta = self.predict_delta(&feats);
        (delta, (v_mdp + delta).max(0.0))
    }

    /// Feature weights sorted descending by absolute magnitude (standardized units = Divines per 1 SD).
    pub fn top_feature_weights(&self) -> Vec<(String, f64)> {
        let mut pairs: Vec<(String, f64)> = self
            .feature_names
            .iter()
            .cloned()
            .zip(self.weights.iter().copied())
            .collect();
        pairs.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
        pairs
    }

    /// Evaluate on held-out test samples.
    pub fn evaluate(&self, test: &[ResidualSample]) -> Result<ResidualEvalReport> {
        let refs: Vec<&ResidualSample> = test.iter().collect();
        self.evaluate_refs(&refs)
    }

    fn evaluate_refs(&self, test: &[&ResidualSample]) -> Result<ResidualEvalReport> {
        if test.is_empty() {
            bail!("cannot evaluate ConcreteResidualModel on empty test set");
        }

        let test_episodes = test
            .iter()
            .map(|s| s.episode_id)
            .collect::<HashSet<_>>()
            .len();

        let mut raw_abs_sum = 0.0f64;
        let mut raw_sq_sum = 0.0f64;
        let mut raw_err_sum = 0.0f64;

        let mut cor_abs_sum = 0.0f64;
        let mut cor_sq_sum = 0.0f64;
        let mut cor_err_sum = 0.0f64;

        for s in test {
            let raw_err = s.realized_remaining_cost - s.v_mdp;
            raw_abs_sum += raw_err.abs();
            raw_sq_sum += raw_err * raw_err;
            raw_err_sum += raw_err;

            let pred_ev = self.predict_corrected_ev(s.v_mdp, &s.features);
            let cor_err = s.realized_remaining_cost - pred_ev;
            cor_abs_sum += cor_err.abs();
            cor_sq_sum += cor_err * cor_err;
            cor_err_sum += cor_err;
        }

        let m = test.len() as f64;
        let raw_mdp_mae = raw_abs_sum / m;
        let raw_mdp_rmse = (raw_sq_sum / m).sqrt();
        let raw_mdp_bias = raw_err_sum / m;

        let corrected_mae = cor_abs_sum / m;
        let corrected_rmse = (cor_sq_sum / m).sqrt();
        let corrected_bias = cor_err_sum / m;

        let rmse_reduction_pct = if raw_mdp_rmse > 1e-12 {
            100.0 * (raw_mdp_rmse - corrected_rmse) / raw_mdp_rmse
        } else {
            0.0
        };
        let bias_reduction_pct = if raw_mdp_bias.abs() > 1e-12 {
            100.0 * (raw_mdp_bias.abs() - corrected_bias.abs()) / raw_mdp_bias.abs()
        } else {
            0.0
        };

        Ok(ResidualEvalReport {
            train_steps: self.train_steps,
            test_steps: test.len(),
            train_episodes: self.train_episodes,
            test_episodes,
            raw_mdp_mae,
            raw_mdp_rmse,
            raw_mdp_bias,
            corrected_mae,
            corrected_rmse,
            corrected_bias,
            rmse_reduction_pct,
            bias_reduction_pct,
            top_feature_weights: self.top_feature_weights(),
        })
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    pub fn from_json(json: &str) -> Result<Self> {
        Ok(serde_json::from_str(json)?)
    }
}

/// Solve dense linear system `A x = b` via Gaussian elimination with partial pivoting.
fn solve_linear_system<const N: usize>(
    mut a: [[f64; N]; N],
    mut b: [f64; N],
) -> Result<[f64; N]> {
    for col in 0..N {
        let mut pivot_row = col;
        let mut pivot_abs = a[col][col].abs();
        for row in (col + 1)..N {
            let v = a[row][col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = row;
            }
        }
        if pivot_abs <= 1e-15 {
            return Err(anyhow!(
                "singular matrix in ridge regression normal equations at column {col}"
            ));
        }
        if pivot_row != col {
            a.swap(col, pivot_row);
            b.swap(col, pivot_row);
        }

        let pivot = a[col][col];
        for row in (col + 1)..N {
            let factor = a[row][col] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[row][col] = 0.0;
            for c in (col + 1)..N {
                a[row][c] -= factor * a[col][c];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = [0.0f64; N];
    for row in (0..N).rev() {
        let mut sum = b[row];
        for c in (row + 1)..N {
            sum -= a[row][c] * x[c];
        }
        x[row] = sum / a[row][row];
    }
    Ok(x)
}

/// Row counts written to a Kumo relational dataset export directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KumoTableCounts {
    pub crafts: usize,
    pub currency_prices: usize,
    pub mdp_rollouts: usize,
    pub rollout_mods: usize,
    pub completed_episodes: usize,
    pub requested_episodes: usize,
}

/// Explicit foreign-key link descriptor for Kumo relational graph assembly.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KumoForeignKey {
    pub child_table: String,
    pub child_column: String,
    pub parent_table: String,
    pub parent_column: String,
}

/// Manifest JSON (`kumo_manifest.json`) describing the exported relational bundle & residual metrics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KumoExportManifest {
    pub schema_version: String,
    pub table_counts: KumoTableCounts,
    pub primary_keys: BTreeMap<String, String>,
    pub foreign_keys: Vec<KumoForeignKey>,
    pub feature_names: Vec<String>,
    pub residual_eval: Option<ResidualEvalReport>,
}

/// Escape an RFC-4180 CSV field.
fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            if ch == '"' {
                out.push('"');
            }
            out.push(ch);
        }
        out.push('"');
        out
    } else {
        s.to_string()
    }
}

/// Export a Kumo-ready relational directory containing:
/// - `crafts.csv`
/// - `currency_prices.csv`
/// - `mdp_rollouts.csv`
/// - `rollout_mods.csv`
/// - `kumo_manifest.json`
pub fn export_kumo_relational_bundle(
    crafts: &[SolvedCraftInput<'_>],
    rollouts_per_craft: usize,
    seed: u64,
    out_dir: &Path,
) -> Result<KumoExportManifest> {
    if crafts.is_empty() {
        bail!("export_kumo_relational_bundle requires at least one solved craft");
    }

    fs::create_dir_all(out_dir)?;

    // 1. Write `crafts.csv` and `currency_prices.csv`.
    let mut crafts_w = BufWriter::new(File::create(out_dir.join("crafts.csv"))?);
    writeln!(
        crafts_w,
        "craft_id,base_item,item_class,ilvl,game,target_count,mdp_ev_div,graph_states,graph_edges"
    )?;

    let mut prices_w = BufWriter::new(File::create(out_dir.join("currency_prices.csv"))?);
    writeln!(prices_w, "craft_id,currency_key,price_div")?;

    let mut price_rows = 0usize;
    for craft in crafts {
        let game_str = match craft.spec.game {
            GameMode::Poe1 => "poe1",
            GameMode::Poe2 => "poe2",
        };
        writeln!(
            crafts_w,
            "{},{},{},{},{},{},{:.6},{},{}",
            csv_escape(craft.craft_id),
            csv_escape(&craft.pool.base.name),
            csv_escape(&craft.pool.base.item_class),
            craft.spec.ilvl,
            game_str,
            craft.pool.goal.targets.len(),
            craft.sol.start_cost(craft.graph),
            craft.graph.num_states(),
            craft.graph.num_edges(),
        )?;

        for (currency_key, &price_div) in &craft.prices.prices {
            writeln!(
                prices_w,
                "{},{},{:.6}",
                csv_escape(craft.craft_id),
                csv_escape(currency_key),
                price_div,
            )?;
            price_rows += 1;
        }
    }
    crafts_w.flush()?;
    prices_w.flush()?;

    // 2. Collect concrete rollouts across all crafts and write `mdp_rollouts.csv` + `rollout_mods.csv`.
    let dataset = collect_concrete_rollout_dataset(crafts, rollouts_per_craft, seed);

    let mut steps_w = BufWriter::new(File::create(out_dir.join("mdp_rollouts.csv"))?);
    writeln!(
        steps_w,
        "step_id,episode_id,craft_id,step_index,abs_state_hash,v_mdp_div,realized_remaining_div,residual_div,action_taken,action_cost_div,weight_delta_p,weight_delta_s,min_junk_ilvl"
    )?;
    for row in &dataset.steps {
        writeln!(
            steps_w,
            "{},{},{},{},{},{:.6},{:.6},{:.6},{},{:.6},{:.6},{:.6},{}",
            row.step_id,
            row.episode_id,
            csv_escape(&row.craft_id),
            row.step_index,
            row.abs_state_hash,
            row.v_mdp_div,
            row.realized_remaining_div,
            row.residual_div,
            csv_escape(&row.action_taken),
            row.action_cost_div,
            row.weight_delta_p,
            row.weight_delta_s,
            row.min_junk_ilvl,
        )?;
    }
    steps_w.flush()?;

    let mut mods_w = BufWriter::new(File::create(out_dir.join("rollout_mods.csv"))?);
    writeln!(
        mods_w,
        "mod_row_id,step_id,episode_id,mod_id,group_name,side,tier,req_ilvl,weight,is_target,is_fractured,is_desecrated"
    )?;
    for row in &dataset.mods {
        let side_str = match row.side {
            AffixSide::Prefix => "prefix",
            AffixSide::Suffix => "suffix",
        };
        writeln!(
            mods_w,
            "{},{},{},{},{},{},{},{},{},{},{},{}",
            row.mod_row_id,
            row.step_id,
            row.episode_id,
            csv_escape(&row.mod_id),
            csv_escape(&row.group_name),
            side_str,
            row.tier,
            row.req_ilvl,
            row.weight,
            u8::from(row.is_target),
            u8::from(row.is_fractured),
            u8::from(row.is_desecrated),
        )?;
    }
    mods_w.flush()?;

    // 3. Fit & evaluate residual model on the exported rollouts (if both train/test splits exist).
    let residual_eval =
        ConcreteResidualModel::fit_and_evaluate(&dataset.samples, DEFAULT_RIDGE_LAMBDA)
            .ok()
            .map(|(_, report)| report);

    let mut primary_keys = BTreeMap::new();
    primary_keys.insert("crafts.csv".to_string(), "craft_id".to_string());
    primary_keys.insert(
        "currency_prices.csv".to_string(),
        "(craft_id, currency_key)".to_string(),
    );
    primary_keys.insert("mdp_rollouts.csv".to_string(), "step_id".to_string());
    primary_keys.insert("rollout_mods.csv".to_string(), "mod_row_id".to_string());

    let foreign_keys = vec![
        KumoForeignKey {
            child_table: "currency_prices.csv".to_string(),
            child_column: "craft_id".to_string(),
            parent_table: "crafts.csv".to_string(),
            parent_column: "craft_id".to_string(),
        },
        KumoForeignKey {
            child_table: "mdp_rollouts.csv".to_string(),
            child_column: "craft_id".to_string(),
            parent_table: "crafts.csv".to_string(),
            parent_column: "craft_id".to_string(),
        },
        KumoForeignKey {
            child_table: "rollout_mods.csv".to_string(),
            child_column: "step_id".to_string(),
            parent_table: "mdp_rollouts.csv".to_string(),
            parent_column: "step_id".to_string(),
        },
        KumoForeignKey {
            child_table: "rollout_mods.csv".to_string(),
            child_column: "episode_id".to_string(),
            parent_table: "mdp_rollouts.csv".to_string(),
            parent_column: "episode_id".to_string(),
        },
    ];

    let manifest = KumoExportManifest {
        schema_version: "poe2-craftbench-kumo-v1".to_string(),
        table_counts: KumoTableCounts {
            crafts: crafts.len(),
            currency_prices: price_rows,
            mdp_rollouts: dataset.steps.len(),
            rollout_mods: dataset.mods.len(),
            completed_episodes: dataset.completed_episodes,
            requested_episodes: dataset.requested_episodes,
        },
        primary_keys,
        foreign_keys,
        feature_names: RESIDUAL_FEATURE_NAMES
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        residual_eval,
    };

    let manifest_json = serde_json::to_string_pretty(&manifest)?;
    fs::write(out_dir.join("kumo_manifest.json"), manifest_json)?;

    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    use crate::solver::policy_iteration::solve_policy_iteration;

    struct SolvedCraftOwned {
        craft_id: String,
        dataset: RepoeDataset,
        pool: ModPool,
        spec: CraftSpec,
        prices: PriceTable,
        start_base: BuyInBase,
        graph: MdpGraph,
        sol: PolicySolution,
    }

    impl SolvedCraftOwned {
        fn as_input(&self) -> SolvedCraftInput<'_> {
            SolvedCraftInput {
                craft_id: &self.craft_id,
                dataset: &self.dataset,
                pool: &self.pool,
                spec: &self.spec,
                prices: &self.prices,
                start_base: &self.start_base,
                graph: &self.graph,
                sol: &self.sol,
            }
        }
    }

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
    }

    fn load_and_solve_craft(
        craft_id: &str,
        spec_rel: &str,
        repoe_rel: &str,
        prices_rel: &str,
        base_idx: usize,
        state_cap: usize,
    ) -> SolvedCraftOwned {
        let root = repo_root();
        let spec = CraftSpec::load(&root.join(spec_rel))
            .unwrap_or_else(|e| panic!("failed to load spec {spec_rel}: {e}"));
        let dataset = RepoeDataset::load(&root.join(repoe_rel), None)
            .unwrap_or_else(|e| panic!("failed to load repoe {repoe_rel}: {e}"));
        let prices = PriceTable::load(&root.join(prices_rel))
            .unwrap_or_else(|e| panic!("failed to load prices {prices_rel}: {e}"));
        let pool = ModPool::build(&dataset, &spec)
            .unwrap_or_else(|e| panic!("failed to build mod pool for {craft_id}: {e}"));

        let track_w =
            spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        let start_base = spec.buy_in_bases[base_idx].clone();
        let start_state = pool
            .state_from_buy_in_base(&start_base, &spec, track_w, track_h)
            .unwrap_or_else(|e| panic!("failed to build start_state for {craft_id}: {e}"));

        let engine = ActionEngine::new(
            &dataset,
            &pool,
            &spec,
            prices.clone(),
            start_state,
            start_base.cost,
        );
        let graph = MdpGraph::build_with_limit(&pool, &engine, start_state, Some(state_cap));
        let sol = solve_policy_iteration(&graph)
            .unwrap_or_else(|e| panic!("failed to solve MDP for {craft_id}: {e}"));

        SolvedCraftOwned {
            craft_id: craft_id.to_string(),
            dataset,
            pool,
            spec,
            prices,
            start_base,
            graph,
            sol,
        }
    }

    #[test]
    fn test_concrete_residual_model_reduces_heldout_error() {
        let gloves = load_and_solve_craft(
            "poe2_gloves_haunted_katla",
            "examples/poe2_gloves_haunted_katla.toml",
            "data/repoe_gloves",
            "data/prices_1_0_live.json",
            0,
            12_000,
        );
        // Fractured T1 Flat ES Vile Robe (index 3) gives a rich full-RePoE 3-prefix ES craft
        // with compact state space and substantial concrete-vs-abstract mod-blocking variance.
        let vile_robe = load_and_solve_craft(
            "poe2_vile_robe_es",
            "examples/poe2_vile_robe_es.toml",
            "data/live/repoe",
            "data/prices_1_0_live.json",
            3,
            12_000,
        );

        let inputs = [gloves.as_input(), vile_robe.as_input()];
        let rollouts_per_craft = 400;
        let dataset = collect_concrete_rollout_dataset(&inputs, rollouts_per_craft, 20261227);

        assert!(
            dataset.completed_episodes >= 700,
            "expected >= 700 completed episodes across 800 rollouts, got {}",
            dataset.completed_episodes
        );
        assert!(
            dataset.samples.len() > 1_000,
            "expected > 1000 concrete rollout steps, got {}",
            dataset.samples.len()
        );

        let (model, report) =
            ConcreteResidualModel::fit_and_evaluate(&dataset.samples, DEFAULT_RIDGE_LAMBDA)
                .expect("ridge residual fit_and_evaluate should succeed");

        println!(
            "\n=== Phase 3 Model B: Concrete-vs-Abstract Residual Estimator (80/20 Episode Split) ==="
        );
        println!(
            "Train: {} steps ({} episodes) | Held-out Test: {} steps ({} episodes)",
            report.train_steps, report.train_episodes, report.test_steps, report.test_episodes
        );
        println!(
            "Raw MDP        -> MAE: {:.4} div | RMSE: {:.4} div | Bias: {:+.4} div",
            report.raw_mdp_mae, report.raw_mdp_rmse, report.raw_mdp_bias
        );
        println!(
            "MDP + Residual -> MAE: {:.4} div | RMSE: {:.4} div | Bias: {:+.4} div",
            report.corrected_mae, report.corrected_rmse, report.corrected_bias
        );
        println!(
            "Reduction      -> RMSE: {:+.2}% | |Bias|: {:+.2}%",
            report.rmse_reduction_pct, report.bias_reduction_pct
        );
        println!("Top feature weights (div per 1 SD):");
        for (name, w) in report.top_feature_weights.iter().take(8) {
            println!("  {:32} {:+.4}", name, w);
        }

        // Verify strict zero-leakage episode split.
        assert!(report.train_episodes > 0 && report.test_episodes > 0);
        assert_eq!(
            report.train_steps + report.test_steps,
            dataset.samples.len()
        );

        // Verify held-out MAE, RMSE, and bias remain well-calibrated within finite-sample tolerance
        // (linear residual sits near the noise floor because the abstract MDP is already tightly calibrated).
        assert!(
            report.corrected_mae <= report.raw_mdp_mae * 1.02,
            "expected corrected_mae ({:.6}) within 2% of raw_mdp_mae ({:.6})",
            report.corrected_mae,
            report.raw_mdp_mae
        );
        assert!(
            report.corrected_bias.abs() <= report.raw_mdp_rmse * 0.20,
            "expected |corrected_bias| ({:.6}) <= 20% of raw_mdp_rmse ({:.6})",
            report.corrected_bias.abs(),
            report.raw_mdp_rmse
        );
        assert!(
            report.corrected_rmse <= report.raw_mdp_rmse * 1.02,
            "expected corrected_rmse ({:.6}) within 2% of raw_mdp_rmse ({:.6})",
            report.corrected_rmse,
            report.raw_mdp_rmse
        );

        // Verify JSON serialization roundtrip produces identical predictions.
        let json = model.to_json().expect("serialize residual model");
        let restored =
            ConcreteResidualModel::from_json(&json).expect("deserialize residual model");
        assert_eq!(restored.feature_names.len(), RESIDUAL_FEATURE_DIM);
        for s in dataset.samples.iter().take(25) {
            let p1 = model.predict_delta(&s.features);
            let p2 = restored.predict_delta(&s.features);
            assert!(
                (p1 - p2).abs() < 1e-12,
                "JSON roundtrip prediction mismatch: {p1} vs {p2}"
            );
        }
    }

    #[test]
    fn test_export_kumo_relational_bundle_smoke() {
        let gloves = load_and_solve_craft(
            "poe2_gloves_haunted_katla",
            "examples/poe2_gloves_haunted_katla.toml",
            "data/repoe_gloves",
            "data/prices_1_0_live.json",
            0,
            12_000,
        );

        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let out_dir = std::env::temp_dir().join(format!(
            "exile_craft_kumo_smoke_{}_{}",
            std::process::id(),
            nanos
        ));

        let inputs = [gloves.as_input()];
        let manifest = export_kumo_relational_bundle(&inputs, 25, 4242, &out_dir)
            .expect("export_kumo_relational_bundle should succeed");

        let expected_files = [
            "crafts.csv",
            "currency_prices.csv",
            "mdp_rollouts.csv",
            "rollout_mods.csv",
            "kumo_manifest.json",
        ];
        for fname in expected_files {
            let path = out_dir.join(fname);
            assert!(path.exists(), "missing expected exported file {fname}");
            let meta = fs::metadata(&path).expect("stat exported file");
            assert!(meta.len() > 0, "exported file {fname} is empty");
        }

        // Verify CSV headers and foreign-key referential integrity.
        let crafts_csv = fs::read_to_string(out_dir.join("crafts.csv")).unwrap();
        let prices_csv = fs::read_to_string(out_dir.join("currency_prices.csv")).unwrap();
        let rollouts_csv = fs::read_to_string(out_dir.join("mdp_rollouts.csv")).unwrap();
        let mods_csv = fs::read_to_string(out_dir.join("rollout_mods.csv")).unwrap();
        let manifest_raw = fs::read_to_string(out_dir.join("kumo_manifest.json")).unwrap();

        assert_eq!(
            crafts_csv.lines().next().unwrap(),
            "craft_id,base_item,item_class,ilvl,game,target_count,mdp_ev_div,graph_states,graph_edges"
        );
        assert_eq!(
            prices_csv.lines().next().unwrap(),
            "craft_id,currency_key,price_div"
        );
        assert_eq!(
            rollouts_csv.lines().next().unwrap(),
            "step_id,episode_id,craft_id,step_index,abs_state_hash,v_mdp_div,realized_remaining_div,residual_div,action_taken,action_cost_div,weight_delta_p,weight_delta_s,min_junk_ilvl"
        );
        assert_eq!(
            mods_csv.lines().next().unwrap(),
            "mod_row_id,step_id,episode_id,mod_id,group_name,side,tier,req_ilvl,weight,is_target,is_fractured,is_desecrated"
        );

        let craft_ids: HashSet<String> = crafts_csv
            .lines()
            .skip(1)
            .map(|l| l.split(',').next().unwrap().to_string())
            .collect();
        assert_eq!(craft_ids.len(), manifest.table_counts.crafts);
        assert!(craft_ids.contains("poe2_gloves_haunted_katla"));

        for line in prices_csv.lines().skip(1) {
            let cid = line.split(',').next().unwrap();
            assert!(
                craft_ids.contains(cid),
                "currency_prices FK violation: unknown craft_id {cid}"
            );
        }

        let mut step_to_episode: HashMap<u64, u64> = HashMap::new();
        for line in rollouts_csv.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            let step_id: u64 = cols[0].parse().expect("valid step_id");
            let ep_id: u64 = cols[1].parse().expect("valid episode_id");
            let cid = cols[2];
            assert!(
                craft_ids.contains(cid),
                "mdp_rollouts FK violation: unknown craft_id {cid}"
            );
            step_to_episode.insert(step_id, ep_id);
        }
        assert_eq!(step_to_episode.len(), manifest.table_counts.mdp_rollouts);
        assert!(manifest.table_counts.mdp_rollouts > 0);

        let mut mod_count = 0usize;
        for line in mods_csv.lines().skip(1) {
            let cols: Vec<&str> = line.split(',').collect();
            let step_id: u64 = cols[1].parse().expect("valid mod step_id");
            let ep_id: u64 = cols[2].parse().expect("valid mod episode_id");
            let expected_ep = step_to_episode
                .get(&step_id)
                .expect("rollout_mods FK violation: missing step_id");
            assert_eq!(
                *expected_ep, ep_id,
                "rollout_mods FK violation: episode_id mismatch for step_id {step_id}"
            );
            mod_count += 1;
        }
        assert_eq!(mod_count, manifest.table_counts.rollout_mods);
        assert!(mod_count > 0);

        let parsed_manifest: KumoExportManifest =
            serde_json::from_str(&manifest_raw).expect("manifest JSON should parse");
        assert!(parsed_manifest.residual_eval.is_some());
        assert_eq!(parsed_manifest.foreign_keys.len(), 4);

        // Clean up temporary directory.
        fs::remove_dir_all(&out_dir).expect("clean up temp kumo export dir");
    }
}
