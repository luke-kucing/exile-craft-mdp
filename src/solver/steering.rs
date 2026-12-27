//! Phase 3 (#13) Model A: Learned Price-Conditioned Action-Steering Prior `π_θ(a | s, w, p_t)`
//! and Certified Top-K Steered LAO*.
//!
//! Extracts 36 base-agnostic, price-conditioned `(state, action)` features including exact 1-step
//! transition physics, trains a compact pure-Rust 2-layer MLP (`36 -> 48 -> 24 -> 1`) via listwise
//! softmax cross-entropy with AdamW against exact `Q*(s, a)` targets, and prunes fringe action
//! branches inside LAO* with a certified safety floor (`V_steered >= V_exact` guaranteed).

use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use rand::rngs::SmallRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

use crate::data::spec::ItemRarity;
use crate::engine::actions::{ActionEngine, CraftAction, TransitionKind};
use crate::engine::mod_pool::ModPool;
use crate::engine::state::CraftState;
use crate::solver::graph::MdpGraph;
use crate::solver::lao_star::{AdmissibleHeuristic, LaoStarResult, solve_lao_star_steered};
use crate::solver::policy_iteration::{PolicySolution, evaluate_q, linearize_action};

/// Base-agnostic, price-conditioned `(state, action)` feature dimensionality.
pub const STEERING_FEATURE_DIM: usize = 36;
/// First hidden layer width of the steering MLP.
pub const STEERING_HIDDEN_1: usize = 48;
/// Second hidden layer width of the steering MLP.
pub const STEERING_HIDDEN_2: usize = 24;

/// Exact 1-step transition physics summary for a `(state, action)` pair.
#[derive(Debug, Clone, Copy, Default)]
struct TransitionStats {
    p_gain_target: f64,
    p_lose_target: f64,
    p_hit_goal: f64,
    p_unblock_target: f64,
    p_fracture_target: f64,
    exp_open_slot_change: f64,
}

/// Minimum remaining target clauses needed to satisfy `pool.goal` from `state`.
#[inline]
fn remaining_targets(state: &CraftState, pool: &ModPool) -> usize {
    let required_missing = (pool.goal.required_mask & !state.target_mask).count_ones() as usize;
    if pool.goal.at_least_masks.is_empty() {
        return required_missing;
    }
    let mut seen_mask = pool.goal.required_mask;
    let mut disjoint = true;
    let mut sum_deficits = 0usize;
    let mut max_deficit = 0usize;
    for &(k, mask) in &pool.goal.at_least_masks {
        if (seen_mask & mask) != 0 {
            disjoint = false;
        }
        seen_mask |= mask;
        let hits = (state.target_mask & mask).count_ones() as usize;
        let deficit = k.saturating_sub(hits);
        sum_deficits += deficit;
        if deficit > max_deficit {
            max_deficit = deficit;
        }
    }
    if disjoint {
        required_missing + sum_deficits
    } else {
        required_missing.max(max_deficit)
    }
}

/// Compute exact 1-step transition physics directly from `act.kind`.
///
/// For `ChoiceReveal` and `ChoiceRevealWithReroll`, takes the best-case option per 3-choice draw
/// (optimistic progress indicator since the player chooses the best revealed option), and accounts
/// for the independent reroll probability boost on `ChoiceRevealWithReroll`.
fn compute_transition_stats(state: CraftState, act: &CraftAction, pool: &ModPool) -> TransitionStats {
    let hits_cur = pool.goal.target_hits(&state);
    let blocked_cur = state.blocked_target_mask.count_ones();
    let frac_cur = state.fractured.target_mask.count_ones();
    let open_cur = (state.open_p_for_rare_cap(pool.max_prefixes)
        + state.open_s_for_rare_cap(pool.max_suffixes)) as f64;

    let mut stats = TransitionStats::default();
    let mut total_p = 0.0f64;

    match &act.kind {
        TransitionKind::Standard(edges) => {
            for &(ns, p) in edges {
                if p <= 0.0 {
                    continue;
                }
                total_p += p;
                let hits_next = pool.goal.target_hits(&ns);
                if hits_next > hits_cur {
                    stats.p_gain_target += p;
                } else if hits_next < hits_cur {
                    stats.p_lose_target += p;
                }
                if pool.goal.is_goal(&ns) {
                    stats.p_hit_goal += p;
                }
                if ns.blocked_target_mask.count_ones() < blocked_cur {
                    stats.p_unblock_target += p;
                }
                if ns.fractured.target_mask.count_ones() > frac_cur {
                    stats.p_fracture_target += p;
                }
                let open_next = (ns.open_p_for_rare_cap(pool.max_prefixes)
                    + ns.open_s_for_rare_cap(pool.max_suffixes)) as f64;
                stats.exp_open_slot_change += p * (open_next - open_cur);
            }
        }
        TransitionKind::ChoiceReveal(draws) | TransitionKind::ChoiceRevealWithReroll(draws) => {
            for (p_ref, opts) in draws {
                let p = *p_ref;
                if p <= 0.0 || opts.is_empty() {
                    continue;
                }
                total_p += p;
                let mut any_goal = false;
                let mut any_gain = false;
                let mut all_lose = true;
                let mut any_unblock = false;
                let mut any_frac = false;
                let mut best_opt = opts[0];
                let mut best_key: (u8, usize, i32, u8) = (0, 0, i32::MIN, 0);

                for &ns in opts {
                    let is_g = pool.goal.is_goal(&ns);
                    let hits_next = pool.goal.target_hits(&ns);
                    let blk_next = ns.blocked_target_mask.count_ones();
                    let frac_next = ns.fractured.target_mask.count_ones();
                    let open_next = ns.open_p_for_rare_cap(pool.max_prefixes)
                        + ns.open_s_for_rare_cap(pool.max_suffixes);

                    if is_g {
                        any_goal = true;
                    }
                    if hits_next > hits_cur {
                        any_gain = true;
                    }
                    if hits_next >= hits_cur {
                        all_lose = false;
                    }
                    if blk_next < blocked_cur {
                        any_unblock = true;
                    }
                    if frac_next > frac_cur {
                        any_frac = true;
                    }
                    let key = (u8::from(is_g), hits_next, -(blk_next as i32), open_next);
                    if key > best_key {
                        best_key = key;
                        best_opt = ns;
                    }
                }

                if any_goal {
                    stats.p_hit_goal += p;
                }
                if any_gain {
                    stats.p_gain_target += p;
                }
                if all_lose {
                    stats.p_lose_target += p;
                }
                if any_unblock {
                    stats.p_unblock_target += p;
                }
                if any_frac {
                    stats.p_fracture_target += p;
                }
                let open_best = (best_opt.open_p_for_rare_cap(pool.max_prefixes)
                    + best_opt.open_s_for_rare_cap(pool.max_suffixes))
                    as f64;
                stats.exp_open_slot_change += p * (open_best - open_cur);
            }

            if total_p > 0.0 && (total_p - 1.0).abs() > 1e-6 {
                let inv = 1.0 / total_p;
                stats.p_gain_target *= inv;
                stats.p_lose_target *= inv;
                stats.p_hit_goal *= inv;
                stats.p_unblock_target *= inv;
                stats.p_fracture_target *= inv;
                stats.exp_open_slot_change *= inv;
            }

            if matches!(act.kind, TransitionKind::ChoiceRevealWithReroll(_)) {
                // One independent reroll amplifies hit/gain odds and squares unavoidable-loss odds.
                let pg = stats.p_gain_target.clamp(0.0, 1.0);
                let ph = stats.p_hit_goal.clamp(0.0, 1.0);
                let pl = stats.p_lose_target.clamp(0.0, 1.0);
                let pu = stats.p_unblock_target.clamp(0.0, 1.0);
                let pf = stats.p_fracture_target.clamp(0.0, 1.0);
                stats.p_gain_target = 1.0 - (1.0 - pg) * (1.0 - pg);
                stats.p_hit_goal = 1.0 - (1.0 - ph) * (1.0 - ph);
                stats.p_lose_target = pl * pl;
                stats.p_unblock_target = 1.0 - (1.0 - pu) * (1.0 - pu);
                stats.p_fracture_target = 1.0 - (1.0 - pf) * (1.0 - pf);
            }
            return stats;
        }
    }

    if total_p > 0.0 && (total_p - 1.0).abs() > 1e-6 {
        let inv = 1.0 / total_p;
        stats.p_gain_target *= inv;
        stats.p_lose_target *= inv;
        stats.p_hit_goal *= inv;
        stats.p_unblock_target *= inv;
        stats.p_fracture_target *= inv;
        stats.exp_open_slot_change *= inv;
    }

    stats
}

/// Extract 36 base-agnostic, price-conditioned features for a `(state, act)` pair.
///
/// Layout:
/// - `[0..12]`: State features (rarity one-hot, target progress, open slots, fracture/block/desec/crafted)
/// - `[12..26]`: Action category flags (reset, transmute/aug, regal, alchemy, exalt, sinistral/dextral,
///   annul, chaos, whittling, fracture, essence, desecration, omen echoes/light/homog, special mark/blood/cat)
/// - `[26..36]`: Exact 1-step transition physics + price-ratio features (enabling zero-shot transfer
///   across bases and league economies).
pub fn extract_action_features(
    state: CraftState,
    act: &CraftAction,
    pool: &ModPool,
    restart_cost: f64,
    v_coarse_opt: Option<f64>,
    h_state: f64,
) -> [f32; STEERING_FEATURE_DIM] {
    let stats = compute_transition_stats(state, act, pool);
    extract_action_features_with_stats(state, act, pool, restart_cost, v_coarse_opt, h_state, stats)
}

#[inline]
fn extract_action_features_with_stats(
    state: CraftState,
    act: &CraftAction,
    pool: &ModPool,
    restart_cost: f64,
    v_coarse_opt: Option<f64>,
    h_state: f64,
    stats: TransitionStats,
) -> [f32; STEERING_FEATURE_DIM] {
    let mut f = [0.0f32; STEERING_FEATURE_DIM];

    // --- 1. State features (12) ---
    f[0] = if state.rarity == ItemRarity::Normal { 1.0 } else { 0.0 };
    f[1] = if state.rarity == ItemRarity::Magic { 1.0 } else { 0.0 };
    f[2] = if state.rarity == ItemRarity::Rare { 1.0 } else { 0.0 };

    let total_targets = pool.goal.targets.len().max(1);
    let hits = pool.goal.target_hits(&state);
    let missing = remaining_targets(&state, pool);
    f[3] = (hits as f32 / total_targets as f32).clamp(0.0, 1.0);
    f[4] = (missing as f32 / 4.0).clamp(0.0, 2.0);
    f[5] = state.open_p_for_cap(pool.max_prefixes) as f32 / pool.max_prefixes.max(1) as f32;
    f[6] = state.open_s_for_cap(pool.max_suffixes) as f32 / pool.max_suffixes.max(1) as f32;
    f[7] = if state.fractured.target_mask != 0 { 1.0 } else { 0.0 };
    f[8] = if state.fractured.junk_p > 0 || state.fractured.junk_s > 0 {
        1.0
    } else {
        0.0
    };
    f[9] = if state.blocked_target_mask != 0 { 1.0 } else { 0.0 };
    f[10] = if state.has_desecrated() { 1.0 } else { 0.0 };
    f[11] = if state.has_crafted() { 1.0 } else { 0.0 };

    // --- 2. Action category features (14) ---
    let name_lc = act.name.to_ascii_lowercase();
    let b = |cond: bool| -> f32 { if cond { 1.0 } else { 0.0 } };

    f[12] = b(act.is_reset);
    f[13] = b(name_lc.contains("transmut") || name_lc.contains("augment"));
    f[14] = b(name_lc.contains("regal"));
    f[15] = b(name_lc.contains("alchemy"));
    f[16] = b(name_lc.contains("exalt"));
    f[17] = b(name_lc.contains("sinistral") || name_lc.contains("dextral"));
    f[18] = b(name_lc.contains("annul") || name_lc.contains("scour"));
    f[19] = b(name_lc.contains("chaos"));
    f[20] = b(name_lc.contains("whittl"));
    f[21] = b(name_lc.contains("fractur") || name_lc.contains("reforging bench"));
    f[22] = b(name_lc.contains("essence"));
    f[23] = b(name_lc.contains("desecrat") || name_lc.contains("veiled"));
    f[24] = b(name_lc.contains("abyssal echoes")
        || name_lc.contains("omen of light")
        || name_lc.contains("homogenis")
        || name_lc.contains("greater exaltation"));
    f[25] = b(name_lc.contains("apply ")
        || name_lc.contains("bloodmark")
        || name_lc.contains("catalys")
        || name_lc.contains("reforge upgrade")
        || name_lc.contains("flux")
        || name_lc.contains("recombine")
        || name_lc.contains("bench:"));

    // --- 3. Exact 1-step Transition Physics + Price features (10) ---
    let cost = act.cost.max(0.0);
    let log1p_cost = (cost.ln_1p() / 5.0) as f32;
    let log_cost_over_restart = ((cost / restart_cost.max(1e-3)).max(0.0).ln_1p() / 5.0) as f32;
    let v_scale_opt = v_coarse_opt
        .filter(|v| v.is_finite() && *v > 1e-3)
        .or_else(|| (h_state.is_finite() && h_state > 1e-3).then_some(h_state));
    let cost_over_v_coarse = v_scale_opt
        .map(|vc| (cost / vc.max(1e-3)).clamp(0.0, 2.0))
        .unwrap_or(0.5) as f32;

    let p_progress = stats.p_gain_target.max(stats.p_hit_goal);
    let log_cost_per_gain = if p_progress > 1e-6 {
        ((cost / p_progress).ln_1p() / 8.0) as f32
    } else {
        1.5
    };

    f[26] = log1p_cost;
    f[27] = log_cost_over_restart;
    f[28] = cost_over_v_coarse;
    f[29] = stats.p_gain_target.clamp(0.0, 1.0) as f32;
    f[30] = stats.p_lose_target.clamp(0.0, 1.0) as f32;
    f[31] = stats.p_hit_goal.clamp(0.0, 1.0) as f32;
    f[32] = stats.p_unblock_target.clamp(0.0, 1.0) as f32;
    f[33] = stats.p_fracture_target.clamp(0.0, 1.0) as f32;
    f[34] = log_cost_per_gain;
    f[35] = stats.exp_open_slot_change as f32;

    for v in &mut f {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    f
}

/// A single solved state's legal actions and exact Bellman `Q*(s, a)` values for listwise training.
#[derive(Debug, Clone)]
pub struct StateActionGroup {
    pub craft_id: String,
    pub features: Vec<[f32; STEERING_FEATURE_DIM]>,
    pub q_values: Vec<f64>,
}

/// Hyperparameters for listwise AdamW training of `SteeringModel`.
#[derive(Debug, Clone)]
pub struct SteeringTrainConfig {
    pub lr: f32,
    pub weight_decay: f32,
    pub epochs: usize,
    pub batch_size: usize,
    pub seed: u64,
}

impl Default for SteeringTrainConfig {
    fn default() -> Self {
        Self {
            lr: 3e-3,
            weight_decay: 1e-4,
            epochs: 40,
            batch_size: 32,
            seed: 0x5EED_57EE_21A6_0001,
        }
    }
}

/// Training & validation ranking recall metrics for a trained `SteeringModel`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SteeringTrainMetrics {
    pub train_groups: usize,
    pub val_groups: usize,
    pub top1_recall: f64,
    pub top3_recall: f64,
    pub top6_recall: f64,
    pub top8_recall: f64,
    pub mean_opt_rank: f64,
    pub train_ms: f64,
}

/// Compact pure-Rust 2-layer MLP (`36 -> 48 (ReLU) -> 24 (ReLU) -> 1 (logit)`) with embedded
/// feature standardization (`mean`, `inv_std`) for self-contained sub-microsecond inference.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SteeringModel {
    pub feature_dim: usize,
    pub hidden_1: usize,
    pub hidden_2: usize,
    pub mean: Vec<f32>,
    pub inv_std: Vec<f32>,
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: Vec<f32>,
    pub w3: Vec<f32>,
    pub b3: f32,
}

impl SteeringModel {
    /// Deterministic He/Xavier initialization for the `36 -> 48 -> 24 -> 1` MLP.
    pub fn new_seeded(seed: u64) -> Self {
        let mut rng = SmallRng::seed_from_u64(seed);

        let bound1 = (6.0f32 / STEERING_FEATURE_DIM as f32).sqrt();
        let bound2 = (6.0f32 / STEERING_HIDDEN_1 as f32).sqrt();
        let bound3 = (3.0f32 / STEERING_HIDDEN_2 as f32).sqrt();

        let w1 = (0..STEERING_HIDDEN_1 * STEERING_FEATURE_DIM)
            .map(|_| rng.gen_range(-bound1..=bound1))
            .collect();
        let b1 = vec![0.0f32; STEERING_HIDDEN_1];
        let w2 = (0..STEERING_HIDDEN_2 * STEERING_HIDDEN_1)
            .map(|_| rng.gen_range(-bound2..=bound2))
            .collect();
        let b2 = vec![0.0f32; STEERING_HIDDEN_2];
        let w3 = (0..STEERING_HIDDEN_2)
            .map(|_| rng.gen_range(-bound3..=bound3))
            .collect();

        Self {
            feature_dim: STEERING_FEATURE_DIM,
            hidden_1: STEERING_HIDDEN_1,
            hidden_2: STEERING_HIDDEN_2,
            mean: vec![0.0f32; STEERING_FEATURE_DIM],
            inv_std: vec![1.0f32; STEERING_FEATURE_DIM],
            w1,
            b1,
            w2,
            b2,
            w3,
            b3: 0.0,
        }
    }

    /// Score a single 36-dim `(state, action)` feature vector into an unnormalized preference logit.
    /// Zero heap allocations on the inference hot path.
    #[inline]
    pub fn score(&self, feat: &[f32; STEERING_FEATURE_DIM]) -> f32 {
        let mut x = [0.0f32; STEERING_FEATURE_DIM];
        for i in 0..STEERING_FEATURE_DIM {
            let v = (feat[i] - self.mean[i]) * self.inv_std[i];
            x[i] = if v.is_finite() {
                v.clamp(-10.0, 10.0)
            } else {
                0.0
            };
        }

        let mut h1 = [0.0f32; STEERING_HIDDEN_1];
        for j in 0..STEERING_HIDDEN_1 {
            let row = j * STEERING_FEATURE_DIM;
            let mut acc = self.b1[j];
            for i in 0..STEERING_FEATURE_DIM {
                acc += self.w1[row + i] * x[i];
            }
            h1[j] = acc.max(0.0);
        }

        let mut h2 = [0.0f32; STEERING_HIDDEN_2];
        for k in 0..STEERING_HIDDEN_2 {
            let row = k * STEERING_HIDDEN_1;
            let mut acc = self.b2[k];
            for j in 0..STEERING_HIDDEN_1 {
                acc += self.w2[row + j] * h1[j];
            }
            h2[k] = acc.max(0.0);
        }

        let mut out = self.b3;
        for k in 0..STEERING_HIDDEN_2 {
            out += self.w3[k] * h2[k];
        }
        if out.is_finite() { out } else { 0.0 }
    }

    /// Forward pass returning intermediate activations `(x, h1, h2, logit)` for exact backprop.
    #[inline]
    fn forward_with_cache(
        &self,
        feat: &[f32; STEERING_FEATURE_DIM],
    ) -> (
        [f32; STEERING_FEATURE_DIM],
        [f32; STEERING_HIDDEN_1],
        [f32; STEERING_HIDDEN_2],
        f32,
    ) {
        let mut x = [0.0f32; STEERING_FEATURE_DIM];
        for i in 0..STEERING_FEATURE_DIM {
            let v = (feat[i] - self.mean[i]) * self.inv_std[i];
            x[i] = if v.is_finite() {
                v.clamp(-10.0, 10.0)
            } else {
                0.0
            };
        }

        let mut h1 = [0.0f32; STEERING_HIDDEN_1];
        for j in 0..STEERING_HIDDEN_1 {
            let row = j * STEERING_FEATURE_DIM;
            let mut acc = self.b1[j];
            for i in 0..STEERING_FEATURE_DIM {
                acc += self.w1[row + i] * x[i];
            }
            h1[j] = acc.max(0.0);
        }

        let mut h2 = [0.0f32; STEERING_HIDDEN_2];
        for k in 0..STEERING_HIDDEN_2 {
            let row = k * STEERING_HIDDEN_1;
            let mut acc = self.b2[k];
            for j in 0..STEERING_HIDDEN_1 {
                acc += self.w2[row + j] * h1[j];
            }
            h2[k] = acc.max(0.0);
        }

        let mut out = self.b3;
        for k in 0..STEERING_HIDDEN_2 {
            out += self.w3[k] * h2[k];
        }
        (x, h1, h2, out)
    }

    /// Serialize model to compact JSON on disk.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent)
                .with_context(|| format!("failed to create directory {}", parent.display()))?;
        }
        let json = serde_json::to_string(self).context("failed to serialize SteeringModel")?;
        fs::write(path, json)
            .with_context(|| format!("failed to write SteeringModel to {}", path.display()))?;
        Ok(())
    }

    /// Load a serialized `SteeringModel` from JSON on disk.
    pub fn load(path: &Path) -> Result<Self> {
        let data = fs::read_to_string(path)
            .with_context(|| format!("failed to read SteeringModel from {}", path.display()))?;
        let model: Self =
            serde_json::from_str(&data).context("failed to deserialize SteeringModel JSON")?;
        model.validate()?;
        Ok(model)
    }

    fn validate(&self) -> Result<()> {
        if self.feature_dim != STEERING_FEATURE_DIM
            || self.hidden_1 != STEERING_HIDDEN_1
            || self.hidden_2 != STEERING_HIDDEN_2
        {
            return Err(anyhow!(
                "SteeringModel shape mismatch: got {}->{}->{}, expected {}->{}->{}",
                self.feature_dim,
                self.hidden_1,
                self.hidden_2,
                STEERING_FEATURE_DIM,
                STEERING_HIDDEN_1,
                STEERING_HIDDEN_2
            ));
        }
        if self.mean.len() != STEERING_FEATURE_DIM
            || self.inv_std.len() != STEERING_FEATURE_DIM
            || self.w1.len() != STEERING_HIDDEN_1 * STEERING_FEATURE_DIM
            || self.b1.len() != STEERING_HIDDEN_1
            || self.w2.len() != STEERING_HIDDEN_2 * STEERING_HIDDEN_1
            || self.b2.len() != STEERING_HIDDEN_2
            || self.w3.len() != STEERING_HIDDEN_2
        {
            return Err(anyhow!("SteeringModel parameter vector length mismatch"));
        }
        Ok(())
    }
}

/// Compute soft Boltzmann target distribution over legal actions centered on `q_min = min_a Q*(s, a)`
/// with adaptive temperature `tau = 0.02 * (1.0 + |q_min|)`.
fn boltzmann_targets(q_values: &[f64]) -> Option<Vec<f32>> {
    let q_min = q_values
        .iter()
        .copied()
        .filter(|q| q.is_finite())
        .fold(f64::INFINITY, f64::min);
    if !q_min.is_finite() {
        return None;
    }
    let tau = 0.02 * (1.0 + q_min.abs());
    let mut unnorm = Vec::with_capacity(q_values.len());
    let mut sum = 0.0f64;
    for &q in q_values {
        let w = if q.is_finite() {
            let z = (-(q - q_min) / tau).max(-60.0);
            z.exp()
        } else {
            0.0
        };
        unnorm.push(w);
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return None;
    }
    let inv = 1.0 / sum;
    Some(unnorm.into_iter().map(|w| (w * inv) as f32).collect())
}

/// Evaluate Top-1 / Top-3 / Top-6 / Top-8 optimal-action recall and mean optimal rank on `groups`.
pub fn evaluate_steering_groups(
    model: &SteeringModel,
    groups: &[StateActionGroup],
) -> (f64, f64, f64, f64, f64) {
    if groups.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut top1 = 0usize;
    let mut top3 = 0usize;
    let mut top6 = 0usize;
    let mut top8 = 0usize;
    let mut sum_rank = 0.0f64;
    let mut counted = 0usize;

    for g in groups {
        if g.features.len() < 2 || g.features.len() != g.q_values.len() {
            continue;
        }
        let q_min = g
            .q_values
            .iter()
            .copied()
            .filter(|q| q.is_finite())
            .fold(f64::INFINITY, f64::min);
        if !q_min.is_finite() {
            continue;
        }
        let tol = 1e-6 * (1.0 + q_min.abs());
        let mut scored: Vec<(usize, f32)> = g
            .features
            .iter()
            .enumerate()
            .map(|(i, feat)| (i, model.score(feat)))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut best_opt_rank = scored.len();
        for (rank0, &(idx, _)) in scored.iter().enumerate() {
            if g.q_values[idx] <= q_min + tol {
                best_opt_rank = rank0 + 1;
                break;
            }
        }
        if best_opt_rank <= 1 {
            top1 += 1;
        }
        if best_opt_rank <= 3 {
            top3 += 1;
        }
        if best_opt_rank <= 6 {
            top6 += 1;
        }
        if best_opt_rank <= 8 {
            top8 += 1;
        }
        sum_rank += best_opt_rank as f64;
        counted += 1;
    }

    if counted == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let denom = counted as f64;
    (
        top1 as f64 / denom,
        top3 as f64 / denom,
        top6 as f64 / denom,
        top8 as f64 / denom,
        sum_rank / denom,
    )
}

/// Apply exact SSP price-scale invariance augmentation (`cost' = scale * cost`) to a 36-dim
/// feature vector. All ratios (`cost / restart_cost`, `cost / V_coarse`) and transition physics
/// are mathematically invariant; only `f[26]` (`log1p_cost`) and `f[34]` (`log_cost_per_gain`)
/// rescale cleanly, preventing craft-fingerprinting by raw currency magnitude.
#[inline]
fn rescale_feature_prices(mut feat: [f32; STEERING_FEATURE_DIM], scale: f32) -> [f32; STEERING_FEATURE_DIM] {
    let raw_cost = (feat[26] * 5.0).exp_m1().max(0.0);
    feat[26] = (raw_cost * scale).ln_1p() / 5.0;
    let p_prog = feat[29].max(feat[31]);
    if p_prog > 1e-6 {
        let raw_cpg = (feat[34] * 8.0).exp_m1().max(0.0);
        feat[34] = (raw_cpg * scale).ln_1p() / 8.0;
    }
    feat
}

/// Train a `SteeringModel` via listwise softmax cross-entropy and AdamW.
///
/// Computes per-feature standardization statistics strictly on `train_groups` (no leakage from
/// `val_groups`), balances multi-craft contributions via inverse-sqrt group weighting, and reports
/// ranking recall on `val_groups` (or `train_groups` if `val_groups` is empty).
pub fn train_steering_model(
    train_groups: &[StateActionGroup],
    val_groups: &[StateActionGroup],
    cfg: &SteeringTrainConfig,
) -> Result<(SteeringModel, SteeringTrainMetrics)> {
    let t0 = Instant::now();

    // Filter valid groups and precompute Boltzmann targets.
    let mut prepared: Vec<(&StateActionGroup, Vec<f32>)> = Vec::with_capacity(train_groups.len());
    for g in train_groups {
        if g.features.len() < 2 || g.features.len() != g.q_values.len() {
            continue;
        }
        if let Some(targets) = boltzmann_targets(&g.q_values) {
            prepared.push((g, targets));
        }
    }
    if prepared.is_empty() {
        return Err(anyhow!(
            "cannot train SteeringModel: no valid training groups with >= 2 actions"
        ));
    }

    // Balance craft weights (inverse-sqrt of craft group count, normalized to mean 1.0) so no
    // single large graph dominates smaller crafts.
    let mut craft_counts: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    for (g, _) in &prepared {
        *craft_counts.entry(g.craft_id.as_str()).or_insert(0) += 1;
    }
    let raw_weights: Vec<f32> = prepared
        .iter()
        .map(|(g, _)| 1.0 / (craft_counts[g.craft_id.as_str()] as f32).sqrt())
        .collect();
    let mean_w = raw_weights.iter().sum::<f32>() / raw_weights.len() as f32;
    let group_weights: Vec<f32> = raw_weights.into_iter().map(|w| w / mean_w.max(1e-6)).collect();

    // Compute per-feature standardization on training actions only.
    let mut sum = [0.0f64; STEERING_FEATURE_DIM];
    let mut sum_sq = [0.0f64; STEERING_FEATURE_DIM];
    let mut total_rows = 0usize;
    for (g, _) in &prepared {
        for feat in &g.features {
            total_rows += 1;
            for i in 0..STEERING_FEATURE_DIM {
                let v = feat[i] as f64;
                sum[i] += v;
                sum_sq[i] += v * v;
            }
        }
    }

    let mut model = SteeringModel::new_seeded(cfg.seed);
    let n_rows = total_rows.max(1) as f64;
    for i in 0..STEERING_FEATURE_DIM {
        let mu = sum[i] / n_rows;
        let var = (sum_sq[i] / n_rows - mu * mu).max(0.0);
        let std = var.sqrt();
        model.mean[i] = mu as f32;
        model.inv_std[i] = if std > 1e-4 { (1.0 / std) as f32 } else { 0.0 };
    }

    // AdamW state buffers.
    let mut m_w1 = vec![0.0f32; model.w1.len()];
    let mut v_w1 = vec![0.0f32; model.w1.len()];
    let mut m_b1 = vec![0.0f32; model.b1.len()];
    let mut v_b1 = vec![0.0f32; model.b1.len()];
    let mut m_w2 = vec![0.0f32; model.w2.len()];
    let mut v_w2 = vec![0.0f32; model.w2.len()];
    let mut m_b2 = vec![0.0f32; model.b2.len()];
    let mut v_b2 = vec![0.0f32; model.b2.len()];
    let mut m_w3 = vec![0.0f32; model.w3.len()];
    let mut v_w3 = vec![0.0f32; model.w3.len()];
    let mut m_b3 = 0.0f32;
    let mut v_b3 = 0.0f32;

    let mut g_w1 = vec![0.0f32; model.w1.len()];
    let mut g_b1 = vec![0.0f32; model.b1.len()];
    let mut g_w2 = vec![0.0f32; model.w2.len()];
    let mut g_b2 = vec![0.0f32; model.b2.len()];
    let mut g_w3 = vec![0.0f32; model.w3.len()];

    let mut order: Vec<usize> = (0..prepared.len()).collect();
    let mut rng = SmallRng::seed_from_u64(cfg.seed ^ 0xA5A5_5A5A_1234_5678);
    let batch_size = cfg.batch_size.max(1);
    let epochs = cfg.epochs.max(1);
    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let mut step = 0u32;

    let mut caches: Vec<(
        [f32; STEERING_FEATURE_DIM],
        [f32; STEERING_HIDDEN_1],
        [f32; STEERING_HIDDEN_2],
        f32,
    )> = Vec::new();
    let mut probs: Vec<f32> = Vec::new();

    for epoch in 0..epochs {
        order.shuffle(&mut rng);
        // Smooth cosine LR schedule from `cfg.lr` down to `0.1 * cfg.lr`.
        let progress = epoch as f32 / epochs as f32;
        let lr = cfg.lr * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos()));

        for chunk in order.chunks(batch_size) {
            g_w1.fill(0.0);
            g_b1.fill(0.0);
            g_w2.fill(0.0);
            g_b2.fill(0.0);
            g_w3.fill(0.0);
            let mut g_b3 = 0.0f32;
            let mut batch_w_sum = 0.0f32;

            for &gi in chunk {
                let (group, ref targets) = prepared[gi];
                let gw = group_weights[gi];
                batch_w_sum += gw;

                let n_act = group.features.len();
                // Exact SSP price-scale invariance augmentation: scale all prices in this group
                // uniformly by `λ ∈ [0.25, 4.0]` so the network cannot fingerprint crafts by raw
                // currency scale and must rely on price ratios + transition physics.
                let scale = 2.0f32.powf(rng.gen_range(-2.0f32..=2.0f32));
                caches.clear();
                caches.reserve(n_act);
                let mut max_logit = f32::NEG_INFINITY;
                for feat in &group.features {
                    let aug = rescale_feature_prices(*feat, scale);
                    let c = model.forward_with_cache(&aug);
                    if c.3 > max_logit {
                        max_logit = c.3;
                    }
                    caches.push(c);
                }

                probs.clear();
                probs.reserve(n_act);
                let mut denom = 0.0f32;
                for c in &caches {
                    let e = (c.3 - max_logit).clamp(-50.0, 0.0).exp();
                    probs.push(e);
                    denom += e;
                }
                let inv_denom = 1.0 / denom.max(1e-12);

                for a in 0..n_act {
                    let p_a = probs[a] * inv_denom;
                    let d_logit = gw * (p_a - targets[a]);
                    if d_logit.abs() < 1e-12 {
                        continue;
                    }
                    let (ref x, ref h1, ref h2, _) = caches[a];

                    // Output layer backward
                    g_b3 += d_logit;
                    let mut d_h2 = [0.0f32; STEERING_HIDDEN_2];
                    for k in 0..STEERING_HIDDEN_2 {
                        g_w3[k] += d_logit * h2[k];
                        if h2[k] > 0.0 {
                            d_h2[k] = d_logit * model.w3[k];
                        }
                    }

                    // Layer 2 backward
                    let mut d_h1 = [0.0f32; STEERING_HIDDEN_1];
                    for k in 0..STEERING_HIDDEN_2 {
                        let dk = d_h2[k];
                        if dk == 0.0 {
                            continue;
                        }
                        g_b2[k] += dk;
                        let row = k * STEERING_HIDDEN_1;
                        for j in 0..STEERING_HIDDEN_1 {
                            g_w2[row + j] += dk * h1[j];
                            if h1[j] > 0.0 {
                                d_h1[j] += dk * model.w2[row + j];
                            }
                        }
                    }

                    // Layer 1 backward
                    for j in 0..STEERING_HIDDEN_1 {
                        let dj = d_h1[j];
                        if dj == 0.0 {
                            continue;
                        }
                        g_b1[j] += dj;
                        let row = j * STEERING_FEATURE_DIM;
                        for i in 0..STEERING_FEATURE_DIM {
                            g_w1[row + i] += dj * x[i];
                        }
                    }
                }
            }

            if batch_w_sum <= 0.0 {
                continue;
            }
            let inv_bw = 1.0 / batch_w_sum;
            step = step.saturating_add(1);
            let bc1 = 1.0 - beta1.powi(step as i32);
            let bc2 = 1.0 - beta2.powi(step as i32);

            let adamw_update = |params: &mut [f32],
                                grads: &[f32],
                                m: &mut [f32],
                                v: &mut [f32],
                                wd: f32| {
                for idx in 0..params.len() {
                    let g = (grads[idx] * inv_bw).clamp(-5.0, 5.0);
                    m[idx] = beta1 * m[idx] + (1.0 - beta1) * g;
                    v[idx] = beta2 * v[idx] + (1.0 - beta2) * g * g;
                    let m_hat = m[idx] / bc1;
                    let v_hat = v[idx] / bc2;
                    if wd > 0.0 {
                        params[idx] *= 1.0 - lr * wd;
                    }
                    params[idx] -= lr * m_hat / (v_hat.sqrt() + eps);
                }
            };

            adamw_update(&mut model.w1, &g_w1, &mut m_w1, &mut v_w1, cfg.weight_decay);
            adamw_update(&mut model.b1, &g_b1, &mut m_b1, &mut v_b1, 0.0);
            adamw_update(&mut model.w2, &g_w2, &mut m_w2, &mut v_w2, cfg.weight_decay);
            adamw_update(&mut model.b2, &g_b2, &mut m_b2, &mut v_b2, 0.0);
            adamw_update(&mut model.w3, &g_w3, &mut m_w3, &mut v_w3, cfg.weight_decay);

            let gb3 = (g_b3 * inv_bw).clamp(-5.0, 5.0);
            m_b3 = beta1 * m_b3 + (1.0 - beta1) * gb3;
            v_b3 = beta2 * v_b3 + (1.0 - beta2) * gb3 * gb3;
            model.b3 -= lr * (m_b3 / bc1) / ((v_b3 / bc2).sqrt() + eps);
        }
    }

    let eval_slice = if val_groups.is_empty() {
        train_groups
    } else {
        val_groups
    };
    let (top1_recall, top3_recall, top6_recall, top8_recall, mean_opt_rank) =
        evaluate_steering_groups(&model, eval_slice);

    let metrics = SteeringTrainMetrics {
        train_groups: prepared.len(),
        val_groups: val_groups.len(),
        top1_recall,
        top3_recall,
        top6_recall,
        top8_recall,
        mean_opt_rank,
        train_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };

    Ok((model, metrics))
}

/// Certified Top-K steered action pruner for LAO* fringe expansion.
///
/// Always retains a certified safety floor:
/// 1. Any reset action (`act.is_reset` / `RestartFromBase`)
/// 2. If `state.has_unrevealed_marks()`, any Varric's Reforging Bench reveal action
/// 3. The single highest-efficiency goal-hitting action (`argmax p_hit_goal / max(cost, 1e-6)`)
/// 4. The single cheapest non-reset progression action (`argmin cost`)
///
/// Plus the top `top_k` highest-scoring actions from `model` (deduplicated), so
/// `kept.len() <= top_k + 3` (or `+ 4` when unrevealed marks exist) and mathematically
/// `A_steered(s) ⊆ A_exact(s)`, guaranteeing `V_steered >= V_exact` ALWAYS.
pub fn rank_and_prune_top_k(
    state: CraftState,
    raw_actions: Vec<CraftAction>,
    top_k: usize,
    model: &SteeringModel,
    pool: &ModPool,
    restart_cost: f64,
    v_coarse_opt: Option<f64>,
    h_state: f64,
) -> Vec<CraftAction> {
    let n = raw_actions.len();
    if n <= top_k || top_k == 0 {
        return raw_actions;
    }

    let has_marks = state.has_unrevealed_marks();
    let mut keep = vec![false; n];
    let mut scored: Vec<(usize, f32)> = Vec::with_capacity(n);

    let mut best_goal_idx: Option<usize> = None;
    let mut best_goal_eff = -1.0f64;
    let mut cheapest_non_reset_idx: Option<usize> = None;
    let mut cheapest_non_reset_cost = f64::INFINITY;

    for (i, act) in raw_actions.iter().enumerate() {
        let stats = compute_transition_stats(state, act, pool);
        let feat = extract_action_features_with_stats(
            state,
            act,
            pool,
            restart_cost,
            v_coarse_opt,
            h_state,
            stats,
        );
        let score = model.score(&feat);
        scored.push((i, score));

        // Certified Safety Floor #1: RestartFromBase / reset actions
        if act.is_reset {
            keep[i] = true;
        }
        // Certified Safety Floor #2: Varric's Reforging Bench reveal when marks are unrevealed
        if has_marks && act.name.to_ascii_lowercase().contains("reforging bench") {
            keep[i] = true;
        }
        // Certified Safety Floor #3: Top-1 goal hitter by `p_hit_goal / cost`
        if stats.p_hit_goal > 0.0 {
            let eff = stats.p_hit_goal / act.cost.max(1e-6);
            if eff > best_goal_eff {
                best_goal_eff = eff;
                best_goal_idx = Some(i);
            }
        }
        // Certified Safety Floor #4: Single cheapest non-reset progression action
        if !act.is_reset && act.cost < cheapest_non_reset_cost {
            cheapest_non_reset_cost = act.cost;
            cheapest_non_reset_idx = Some(i);
        }
    }

    if let Some(gi) = best_goal_idx {
        keep[gi] = true;
    }
    if let Some(ci) = cheapest_non_reset_idx {
        keep[ci] = true;
    }

    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    for &(idx, _) in scored.iter().take(top_k) {
        keep[idx] = true;
    }

    raw_actions
        .into_iter()
        .enumerate()
        .filter_map(|(i, act)| keep[i].then_some(act))
        .collect()
}

/// Solve an SSP crafting MDP via Certified Top-K Steered LAO*.
///
/// Uses `model` to rank and prune fringe state actions via `rank_and_prune_top_k` while preserving
/// the certified safety floor so `V_steered >= V_exact` is mathematically guaranteed.
pub fn solve_steered_lao_star(
    pool: &ModPool,
    engine: &ActionEngine,
    start_state: CraftState,
    max_states: Option<usize>,
    model: &SteeringModel,
    top_k: usize,
) -> Result<LaoStarResult> {
    let h_eval = AdmissibleHeuristic::new(pool, engine);
    let restart_cost = engine.restart_cost;
    let transform = |state: CraftState, raw_actions: Vec<CraftAction>| -> Vec<CraftAction> {
        let h_s = h_eval.evaluate(state, pool, &engine.spec);
        rank_and_prune_top_k(
            state,
            raw_actions,
            top_k,
            model,
            pool,
            restart_cost,
            None,
            h_s,
        )
    };
    solve_lao_star_steered(pool, engine, start_state, max_states, None, Some(&transform))
}

/// Collect exact `(state, legal_actions, Q*(s, a))` training groups from a solved `MdpGraph`.
///
/// Prioritizes solvable non-goal states on the optimal policy envelope (so critical decision points
/// are always represented), then evenly strides across the remaining solvable states up to
/// `max_groups`.
pub fn collect_training_groups_from_solution(
    craft_id: &str,
    pool: &ModPool,
    engine: &ActionEngine,
    graph: &MdpGraph,
    sol: &PolicySolution,
    max_groups: usize,
) -> Vec<StateActionGroup> {
    if max_groups == 0 || graph.num_states() == 0 {
        return Vec::new();
    }

    // Trace states reachable under the optimal policy so high-value trunk states are prioritized.
    let n = graph.num_states();
    let mut in_envelope = vec![false; n];
    let mut queue = VecDeque::new();
    if graph.start_id < n {
        in_envelope[graph.start_id] = true;
        queue.push_back(graph.start_id);
    }
    while let Some(s) = queue.pop_front() {
        if graph.is_goal[s] {
            continue;
        }
        if let Some(ai) = sol.policy[s] {
            let edges = linearize_action(&graph.actions[s][ai], &sol.values);
            for (nid, p) in edges {
                if p > 0.0 && nid < n && !in_envelope[nid] {
                    in_envelope[nid] = true;
                    queue.push_back(nid);
                }
            }
        }
    }

    let mut env_candidates: Vec<usize> = Vec::new();
    let mut other_candidates: Vec<usize> = Vec::new();
    for sid in 0..n {
        if graph.is_goal[sid] || !sol.values[sid].is_finite() || graph.actions[sid].len() < 2 {
            continue;
        }
        if in_envelope[sid] {
            env_candidates.push(sid);
        } else {
            other_candidates.push(sid);
        }
    }

    let mut selected: Vec<usize> = Vec::with_capacity(max_groups.min(env_candidates.len() + other_candidates.len()));
    let env_cap = if other_candidates.is_empty() {
        max_groups
    } else {
        (max_groups / 2).max(1)
    };
    push_strided(&env_candidates, env_cap, &mut selected);
    let rem = max_groups.saturating_sub(selected.len());
    push_strided(&other_candidates, rem, &mut selected);

    let h_eval = AdmissibleHeuristic::new(pool, engine);
    let mut groups = Vec::with_capacity(selected.len());

    for sid in selected {
        let state = graph.states[sid];
        let raw_actions = engine.actions_from(pool, state);
        if raw_actions.len() < 2 {
            continue;
        }
        let h_s = h_eval.evaluate(state, pool, &engine.spec);
        let indexed_acts = &graph.actions[sid];

        let mut features = Vec::with_capacity(raw_actions.len());
        let mut q_values = Vec::with_capacity(raw_actions.len());
        let mut has_finite = false;

        for (i, act) in raw_actions.iter().enumerate() {
            let indexed_opt = if i < indexed_acts.len() && indexed_acts[i].name == act.name {
                Some(&indexed_acts[i])
            } else {
                indexed_acts.iter().find(|ia| ia.name == act.name)
            };
            let Some(ia) = indexed_opt else {
                continue;
            };
            let q = evaluate_q(ia, &sol.values);
            if q.is_finite() {
                has_finite = true;
            }
            let feat = extract_action_features(state, act, pool, engine.restart_cost, None, h_s);
            features.push(feat);
            q_values.push(q);
        }

        if has_finite && features.len() >= 2 {
            groups.push(StateActionGroup {
                craft_id: craft_id.to_string(),
                features,
                q_values,
            });
        }
    }

    groups
}

/// Deterministically select up to `limit` evenly spaced elements from `src`.
fn push_strided(src: &[usize], limit: usize, out: &mut Vec<usize>) {
    if limit == 0 || src.is_empty() {
        return;
    }
    if src.len() <= limit {
        out.extend_from_slice(src);
        return;
    }
    let step = src.len() as f64 / limit as f64;
    for k in 0..limit {
        let idx = ((k as f64) * step).floor() as usize;
        out.push(src[idx.min(src.len() - 1)]);
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Instant;

    use super::*;
    use crate::data::repoe::{PriceTable, RepoeDataset};
    use crate::data::spec::{CraftSpec, CraftingMethod, GameMode};
    use crate::solver::lao_star::solve_lao_star;
    use crate::solver::policy_iteration::solve_policy_iteration;

    fn load_fixture(
        spec_rel: &str,
        repoe_rel: &str,
        prices_rel: &str,
    ) -> (RepoeDataset, CraftSpec, PriceTable, ModPool) {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let spec = CraftSpec::load(&root.join(spec_rel)).expect("load spec");
        let dataset = RepoeDataset::load(&root.join(repoe_rel), None).expect("load repoe");
        let prices = PriceTable::load(&root.join(prices_rel)).expect("load prices");
        let pool = ModPool::build(&dataset, &spec).expect("build ModPool");
        (dataset, spec, prices, pool)
    }

    fn collect_craft_groups(
        craft_id: &str,
        spec_rel: &str,
        repoe_rel: &str,
        prices_rel: &str,
        base_indices: &[usize],
        prune_irrelevant: bool,
        max_groups_per_base: usize,
    ) -> Vec<StateActionGroup> {
        let (dataset, mut spec, prices, pool) = load_fixture(spec_rel, repoe_rel, prices_rel);
        if prune_irrelevant {
            let _ = crate::service::prune_irrelevant_methods(&mut spec, &pool, &dataset);
        }
        let track_w =
            spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        let mut all = Vec::new();
        for &bi in base_indices {
            let base = &spec.buy_in_bases[bi];
            let start_state = pool
                .state_from_buy_in_base(base, &spec, track_w, track_h)
                .expect("start state");
            let engine = ActionEngine::new(
                &dataset,
                &pool,
                &spec,
                prices.clone(),
                start_state,
                base.cost,
            );
            let graph = MdpGraph::build_with_limit(&pool, &engine, start_state, None);
            let sol = solve_policy_iteration(&graph).expect("exact PI");
            let groups = collect_training_groups_from_solution(
                craft_id,
                &pool,
                &engine,
                &graph,
                &sol,
                max_groups_per_base,
            );
            all.extend(groups);
        }
        all
    }

    #[test]
    fn test_steering_zero_shot_leave_one_craft_out() {
        // 1. Collect exact solved (state, actions, Q*) groups from 3 distinct training crafts:
        //    Haunted Katla Gloves, Ritual Tablet, and Vile Robe ES (Fractured bases).
        let mut train_groups = Vec::new();
        train_groups.extend(collect_craft_groups(
            "haunted_katla_gloves",
            "examples/poe2_gloves_haunted_katla.toml",
            "data/repoe_gloves",
            "data/prices_1_0_live.json",
            &[0, 1],
            false,
            600,
        ));
        train_groups.extend(collect_craft_groups(
            "ritual_tablet",
            "examples/poe2_ritual_tablet_rerolls.toml",
            "data/live/repoe",
            "data/prices_1_0_live.json",
            &[0, 1],
            false,
            600,
        ));
        train_groups.extend(collect_craft_groups(
            "vile_robe_es",
            "examples/poe2_vile_robe_es.toml",
            "data/live/repoe",
            "data/prices_1_0_live.json",
            &[1, 2, 3, 4],
            false,
            500,
        ));

        // 2. Held-out 4th craft for STRICT ZERO-SHOT evaluation: Gemini Bow Magic T1 %Phys!
        let (dataset, mut spec, prices, pool) = load_fixture(
            "examples/poe2_gemini_bow_phys_full_repoe.toml",
            "data/live/repoe",
            "data/prices_1_0_live.json",
        );
        let _ = crate::service::prune_irrelevant_methods(&mut spec, &pool, &dataset);
        let track_w =
            spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        let bow_base = &spec.buy_in_bases[1];
        let bow_start = pool
            .state_from_buy_in_base(bow_base, &spec, track_w, track_h)
            .expect("bow start state");
        let bow_engine = ActionEngine::new(
            &dataset,
            &pool,
            &spec,
            prices.clone(),
            bow_start,
            bow_base.cost,
        );

        let exact_graph = MdpGraph::build_with_limit(&pool, &bow_engine, bow_start, None);
        let exact_sol = solve_policy_iteration(&exact_graph).expect("exact bow PI");
        let v_exact = exact_sol.start_cost(&exact_graph);
        let val_groups = collect_training_groups_from_solution(
            "gemini_bow_magic",
            &pool,
            &bow_engine,
            &exact_graph,
            &exact_sol,
            usize::MAX,
        );

        // 3. Train steering prior strictly on the 3 training crafts; evaluate zero-shot on Gemini Bow.
        let cfg = SteeringTrainConfig::default();
        let (model, metrics) =
            train_steering_model(&train_groups, &val_groups, &cfg).expect("train steering model");

        let (tr1, tr3, tr6, tr8, tr_rank) = evaluate_steering_groups(&model, &train_groups);
        println!(
            "[Steering Train Fit] train_groups={} | Top-1={:.1}%, Top-3={:.1}%, Top-6={:.1}%, Top-8={:.1}%, mean_opt_rank={:.2}",
            train_groups.len(),
            tr1 * 100.0,
            tr3 * 100.0,
            tr6 * 100.0,
            tr8 * 100.0,
            tr_rank,
        );
        println!(
            "[Steering Zero-Shot on Held-Out Gemini Bow] train_groups={}, val_groups={}, train_ms={:.1}ms | Top-1={:.1}%, Top-3={:.1}%, Top-6={:.1}%, Top-8={:.1}%, mean_opt_rank={:.2}",
            metrics.train_groups,
            metrics.val_groups,
            metrics.train_ms,
            metrics.top1_recall * 100.0,
            metrics.top3_recall * 100.0,
            metrics.top6_recall * 100.0,
            metrics.top8_recall * 100.0,
            metrics.mean_opt_rank,
        );

        assert!(
            metrics.top8_recall >= 0.75,
            "Zero-shot Top-8 recall {:.1}% fell below 75% floor!",
            metrics.top8_recall * 100.0
        );

        // 4. Compare Certified Top-K Steered LAO* (top_k = 8) vs unsteered LAO* & exact BFS on Gemini Bow.
        let t_unsteered = Instant::now();
        let unsteered =
            solve_lao_star(&pool, &bow_engine, bow_start, None).expect("unsteered LAO*");
        let unsteered_ms = t_unsteered.elapsed().as_secs_f64() * 1000.0;
        let v_unsteered = unsteered.solution.start_cost(&unsteered.graph);
        let unsteered_edges = unsteered.graph.num_edges();

        let t_steered = Instant::now();
        let steered = solve_steered_lao_star(&pool, &bow_engine, bow_start, None, &model, 8)
            .expect("steered LAO*");
        let steered_ms = t_steered.elapsed().as_secs_f64() * 1000.0;
        let v_steered = steered.solution.start_cost(&steered.graph);
        let steered_edges = steered.graph.num_edges();

        let ev_gap_pct = if v_exact > 0.0 {
            100.0 * (v_steered - v_exact) / v_exact
        } else {
            0.0
        };
        let edge_reduction_pct = if unsteered_edges > 0 {
            100.0 * (1.0 - steered_edges as f64 / unsteered_edges as f64)
        } else {
            0.0
        };

        println!(
            "[Gemini Bow LAO* Comparison] V_exact={v_exact:.6} | Unsteered LAO*: V={v_unsteered:.6}, states={}, edges={}, {unsteered_ms:.2}ms | Steered LAO*(K=8): V={v_steered:.6}, states={}, edges={}, {steered_ms:.2}ms | EV_gap={ev_gap_pct:+.3}%, edge_reduction={edge_reduction_pct:.1}%",
            unsteered.graph.num_states(),
            unsteered_edges,
            steered.graph.num_states(),
            steered_edges,
        );

        // Certified safety: steered policy is a restriction of legal actions => V_steered >= V_exact.
        assert!(
            v_steered >= v_exact - 1e-5,
            "Certified safety violated! V_steered={v_steered:.6} < V_exact={v_exact:.6}"
        );
        assert!(
            v_steered.is_finite(),
            "Steered LAO* returned non-finite EV!"
        );
        assert!(
            steered.solution.bellman_residual < 1e-5,
            "Steered LAO* Bellman residual too high: {:.3e}",
            steered.solution.bellman_residual
        );
        assert!(
            steered_edges < unsteered_edges,
            "Expected steered edge reduction: steered_edges={steered_edges} vs unsteered_edges={unsteered_edges}"
        );
        assert!(
            ev_gap_pct < 5.0,
            "Zero-shot steered EV gap {ev_gap_pct:.3}% exceeded 5% tolerance!"
        );
    }

    #[test]
    fn test_steering_model_json_roundtrip() {
        let mut model = SteeringModel::new_seeded(42);
        for i in 0..STEERING_FEATURE_DIM {
            model.mean[i] = (i as f32) * 0.05;
            model.inv_std[i] = 1.0 + (i as f32) * 0.02;
        }
        let tmp_path = std::env::temp_dir().join("exile_craft_steering_model_roundtrip_test.json");
        model.save(&tmp_path).expect("save steering model");

        let meta = fs::metadata(&tmp_path).expect("stat saved model");
        println!(
            "[SteeringModel JSON Roundtrip] file size = {} bytes ({:.1} KB)",
            meta.len(),
            meta.len() as f64 / 1024.0
        );

        let loaded = SteeringModel::load(&tmp_path).expect("load steering model");
        let _ = fs::remove_file(&tmp_path);

        let mut rng = SmallRng::seed_from_u64(1337);
        for _ in 0..64 {
            let mut feat = [0.0f32; STEERING_FEATURE_DIM];
            for v in &mut feat {
                *v = rng.gen_range(-2.0..=2.0);
            }
            let s1 = model.score(&feat);
            let s2 = loaded.score(&feat);
            assert!(
                (s1 - s2).abs() < 1e-6,
                "JSON roundtrip score mismatch: orig={s1}, loaded={s2}"
            );
        }
    }
}
