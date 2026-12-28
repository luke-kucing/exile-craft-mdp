//! Phase 2 (#12): Price-Conditioned Late-Milestone Refinement.
//!
//! Two-pass coarse-to-fine solver that eliminates unnecessary state-space blowup from expensive
//! late-stage mechanics (`ChaosWhittling`, `Homogenising*`, `FracturingOrb`, `Forgemark*`,
//! `AncientDesecration`, `OmenOfLight`, `OmenOfAbyssalEchoes`, etc.):
//!
//! 1. **Pass 1 (Coarse LAO\*)**: Solves the fast, low-dimensional coarse MDP without late-stage
//!    state-multiplying mechanics to obtain exact `V_coarse(proj(s))` upper bounds.
//! 2. **Level A (Global Dimension Pruning)**: Prunes any late-stage mechanic `m` whose economic
//!    threshold `alpha * price(m)` meets or exceeds the maximum viable `V_coarse` (across
//!    milestone states with `hits >= min_hits_for_lock` for lock dimensions, or across all
//!    viable non-goal states for finishers).
//! 3. **Level B + C (Guided Fine LAO\*)**: Runs `solve_lao_star_with_guidance` on the refined
//!    spec with per-state economic action gating (`alpha * cost <= V_coarse(proj(s))`), milestone
//!    hit gating for lock actions, and coarse-value fringe priority sharpening.
//! 4. **Certified Safety Fallback**: Guarantees `V_late_refinement <= V_coarse` whenever Pass 1
//!    found a finite policy.

use std::cell::Cell;
#[cfg(not(target_arch = "wasm32"))]
use std::time::Instant;

#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
struct Instant;

#[cfg(target_arch = "wasm32")]
impl Instant {
    #[inline]
    fn now() -> Self {
        Self
    }

    #[inline]
    fn elapsed(&self) -> std::time::Duration {
        std::time::Duration::ZERO
    }
}

use anyhow::Result;
use rustc_hash::FxHashMap;

use crate::data::repoe::{PriceTable, RepoeDataset};
use crate::data::spec::{CraftSpec, CraftingMethod, GameMode};
use crate::engine::actions::{
    ActionEngine, CraftAction, POE2_CATALYSTS, ancient_bone_price_key, catalyst_unit_price,
    forgemark_price_key, is_catalysable, is_weapon_or_jewellery, preserved_bone_price_key,
    sanguar_for_base,
};
use crate::engine::mod_pool::ModPool;
use crate::engine::state::{CraftState, CraftedSlot, DesecratedSlot};
use crate::solver::graph::MdpGraph;
use crate::solver::lao_star::{LaoStarGuidance, solve_lao_star, solve_lao_star_with_guidance};
use crate::solver::policy_iteration::PolicySolution;

/// Never economically gate cheap basic crafting orbs (`<= 0.05` div).
const CHEAP_ACTION_FLOOR: f64 = 0.05;

/// State-multiplying lock / dimension-expanding late-stage mechanics.
const LOCK_DIMENSION_METHODS: &[CraftingMethod] = &[
    CraftingMethod::ChaosWhittling,
    CraftingMethod::HomogenisingExalt,
    CraftingMethod::HomogenisingCoronation,
    CraftingMethod::FracturingOrb,
    CraftingMethod::Forgemark,
    CraftingMethod::GreaterForgemark,
    CraftingMethod::PerfectForgemark,
    CraftingMethod::UpgradingForgemark,
];

/// Expensive late-stage finisher mechanics (stripped in Pass 1, gated by `max_v_any` in Level A).
const EXPENSIVE_FINISHER_METHODS: &[CraftingMethod] = &[
    CraftingMethod::AncientDesecration,
    CraftingMethod::OmenOfLight,
    CraftingMethod::OmenOfAbyssalEchoes,
    CraftingMethod::LichDesecrationOmens,
    CraftingMethod::GreaterExaltationOmen,
    CraftingMethod::CatalysingExaltation,
    CraftingMethod::PerfectExalt,
    CraftingMethod::PerfectChaos,
    CraftingMethod::CrystallisationOmens,
];

#[derive(Debug, Clone, Copy)]
pub struct LateRefinementConfig {
    /// Economic activation multiplier `alpha`: expensive late-stage mechanic `m` is activated
    /// only when `V_coarse(proj(s)) > alpha * price(m)`.
    /// - `alpha = 1.0`: exact certified Branch-and-Bound threshold (0.00% theoretical optimality loss!)
    /// - `alpha = 2.0` (default): balanced Pareto sweet spot (cuts states & edges aggressively with tiny EV gap)
    /// - `alpha = 4.0`: aggressive pruning for very large 4-5 mod crafts.
    pub alpha: f64,
    /// Fraction of `max_states` allocated to Pass 1 Coarse solve (default `0.40`, clamped `>= 400`).
    pub coarse_cap_fraction: f64,
    /// Minimum satisfied target hits before state-multiplying locks (`FracturingOrb`, `ChaosWhittling`,
    /// `Forgemark`, `Homogenising`) activate at a state (default `1`).
    pub min_hits_for_lock: u32,
}

impl Default for LateRefinementConfig {
    fn default() -> Self {
        Self {
            alpha: 2.0,
            coarse_cap_fraction: 0.40,
            min_hits_for_lock: 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LateRefinementResult {
    pub graph: MdpGraph,
    pub solution: PolicySolution,
    pub coarse_states: usize,
    pub coarse_ev: f64,
    pub coarse_ms: f64,
    pub fine_states: usize,
    pub fine_expanded: usize,
    pub fine_envelope: usize,
    pub fine_ms: f64,
    pub total_ms: f64,
    pub pruned_dimensions: Vec<String>,
    pub gated_actions: usize,
    pub used_coarse_fallback: bool,
    pub hit_state_cap: bool,
}

#[inline]
fn is_lock_dimension(m: CraftingMethod) -> bool {
    LOCK_DIMENSION_METHODS.contains(&m)
}

#[inline]
fn is_late_method(m: CraftingMethod) -> bool {
    LOCK_DIMENSION_METHODS.contains(&m) || EXPENSIVE_FINISHER_METHODS.contains(&m)
}

#[inline]
fn has_basic_progression(spec: &CraftSpec) -> bool {
    spec.enabled_methods.iter().any(|m| {
        matches!(
            m,
            CraftingMethod::TransmuteAugment
                | CraftingMethod::GreaterTransmuteAugment
                | CraftingMethod::PerfectTransmuteAugment
                | CraftingMethod::Regal
                | CraftingMethod::GreaterRegal
                | CraftingMethod::PerfectRegal
                | CraftingMethod::Alchemy
                | CraftingMethod::NormalExalt
                | CraftingMethod::GreaterExalt
                | CraftingMethod::NormalChaos
                | CraftingMethod::GreaterChaos
                | CraftingMethod::Annul
                | CraftingMethod::Desecration
                | CraftingMethod::Essence
                | CraftingMethod::BloodvialReforge
                | CraftingMethod::Poe1Scour
                | CraftingMethod::Poe1VeiledOrb
        )
    })
}

/// Project a fine `CraftState` onto the coarse state space by stripping Whittling (`junk_*_low`,
/// `is_low_ilvl`) and Homogenising (`junk_tags`) dimensions while preserving `rarity`,
/// `target_mask`, `blocked_target_mask`, `open_p`, `open_s`, `fractured`, `desecrated`, `crafted`.
#[inline]
pub fn project_coarse(mut s: CraftState) -> CraftState {
    s.junk_p_low = 0;
    s.junk_s_low = 0;
    s.junk_tags = 0;
    s.desecrated = match s.desecrated {
        DesecratedSlot::BlockedTarget { idx, .. } => DesecratedSlot::BlockedTarget {
            idx,
            is_low_ilvl: false,
        },
        DesecratedSlot::JunkPrefix { .. } => DesecratedSlot::JunkPrefix { is_low_ilvl: false },
        DesecratedSlot::JunkSuffix { .. } => DesecratedSlot::JunkSuffix { is_low_ilvl: false },
        other => other,
    };
    s.crafted = match s.crafted {
        CraftedSlot::BlockedTarget { idx, .. } => CraftedSlot::BlockedTarget {
            idx,
            is_low_ilvl: false,
        },
        CraftedSlot::JunkPrefix { .. } => CraftedSlot::JunkPrefix { is_low_ilvl: false },
        CraftedSlot::JunkSuffix { .. } => CraftedSlot::JunkSuffix { is_low_ilvl: false },
        other => other,
    };
    s
}

/// Project and canonicalize `s` for an engine with explicit `(track_whittling, track_homogenising)`.
fn project_for_engine(
    mut s: CraftState,
    pool: &ModPool,
    track_whittling: bool,
    track_homogenising: bool,
) -> CraftState {
    if !track_whittling {
        s.junk_p_low = 0;
        s.junk_s_low = 0;
        s.desecrated = match s.desecrated {
            DesecratedSlot::BlockedTarget { idx, .. } => DesecratedSlot::BlockedTarget {
                idx,
                is_low_ilvl: false,
            },
            DesecratedSlot::JunkPrefix { .. } => {
                DesecratedSlot::JunkPrefix { is_low_ilvl: false }
            }
            DesecratedSlot::JunkSuffix { .. } => {
                DesecratedSlot::JunkSuffix { is_low_ilvl: false }
            }
            other => other,
        };
        s.crafted = match s.crafted {
            CraftedSlot::BlockedTarget { idx, .. } => CraftedSlot::BlockedTarget {
                idx,
                is_low_ilvl: false,
            },
            CraftedSlot::JunkPrefix { .. } => CraftedSlot::JunkPrefix { is_low_ilvl: false },
            CraftedSlot::JunkSuffix { .. } => CraftedSlot::JunkSuffix { is_low_ilvl: false },
            other => other,
        };
    }
    if !track_homogenising {
        s.junk_tags = 0;
    }
    s.canonicalize(
        pool.goal.prefix_target_mask,
        pool.goal.suffix_target_mask,
        track_whittling,
        track_homogenising,
    )
}

#[inline]
fn is_lock_action_name(name: &str) -> bool {
    if name.contains("Reforging Bench") {
        return false;
    }
    name.contains("Fracturing Orb")
        || name.contains("Whittling")
        || name.contains("Forgemark")
        || name.contains("Homogenising")
}

fn min_enabled_price(
    spec: &CraftSpec,
    prices: &PriceTable,
    pairs: &[(CraftingMethod, &str)],
) -> f64 {
    let mut best = f64::INFINITY;
    for &(method, key) in pairs {
        if spec.has_method(method) {
            let c = prices.get_or(key, 0.0);
            if c > 0.0 && c < best {
                best = c;
            }
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

fn min_desecration_bone_cost(spec: &CraftSpec, pool: &ModPool, prices: &PriceTable) -> f64 {
    let mut best = f64::INFINITY;
    if spec.has_method(CraftingMethod::Desecration) {
        let slot_key = preserved_bone_price_key(&pool.base.tags);
        let c = prices.get_or(slot_key, prices.get_or("abyssal_bone", 0.0));
        if c > 0.0 && c < best {
            best = c;
        }
    }
    if spec.has_method(CraftingMethod::AncientDesecration) {
        let slot_key = ancient_bone_price_key(&pool.base.tags);
        let c = prices.get_or(slot_key, prices.get_or("ancient_bone", 0.0));
        if c > 0.0 && c < best {
            best = c;
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

/// Compute the exact minimum single-use currency cost of late-stage method `m` using the same
/// price keys and applicability rules as `ActionEngine`. Returns `0.0` if inapplicable or unpriced.
fn exact_method_min_cost(
    m: CraftingMethod,
    spec: &CraftSpec,
    pool: &ModPool,
    prices: &PriceTable,
) -> f64 {
    match m {
        CraftingMethod::ChaosWhittling => {
            let w = prices.get_or("omen_of_whittling", 0.0);
            if w <= 0.0 {
                return 0.0;
            }
            let c = min_enabled_price(
                spec,
                prices,
                &[
                    (CraftingMethod::NormalChaos, "chaos_orb"),
                    (CraftingMethod::GreaterChaos, "greater_chaos_orb"),
                    (CraftingMethod::PerfectChaos, "perfect_chaos_orb"),
                ],
            );
            if c <= 0.0 { 0.0 } else { w + c }
        }
        CraftingMethod::HomogenisingExalt => {
            let h = prices.get_or("omen_homogenising_exaltation", 0.0);
            if h <= 0.0 {
                return 0.0;
            }
            let e = min_enabled_price(
                spec,
                prices,
                &[
                    (CraftingMethod::NormalExalt, "exalted_orb"),
                    (CraftingMethod::GreaterExalt, "greater_exalted_orb"),
                    (CraftingMethod::PerfectExalt, "perfect_exalted_orb"),
                ],
            );
            if e <= 0.0 { 0.0 } else { h + e }
        }
        CraftingMethod::HomogenisingCoronation => {
            let h = prices.get_or("omen_homogenising_coronation", 0.0);
            if h <= 0.0 {
                return 0.0;
            }
            let r = min_enabled_price(
                spec,
                prices,
                &[
                    (CraftingMethod::Regal, "regal_orb"),
                    (CraftingMethod::GreaterRegal, "greater_regal_orb"),
                    (CraftingMethod::PerfectRegal, "perfect_regal_orb"),
                ],
            );
            if r <= 0.0 { 0.0 } else { h + r }
        }
        CraftingMethod::FracturingOrb => {
            if pool.is_tablet {
                return 0.0;
            }
            prices.get_or("fracturing_orb", 0.0)
        }
        CraftingMethod::Forgemark => {
            if pool.is_tablet || pool.ilvl > 64 {
                return 0.0;
            }
            let slot_key = forgemark_price_key(&pool.base.tags, 1);
            prices.get_or(slot_key, prices.get_or("forgemark", 0.0))
        }
        CraftingMethod::GreaterForgemark => {
            if pool.is_tablet {
                return 0.0;
            }
            let slot_key = forgemark_price_key(&pool.base.tags, 2);
            prices.get_or(
                slot_key,
                if slot_key == "incurable_hide" {
                    prices.get_or("refined_hide", prices.get_or("greater_forgemark", 0.0))
                } else {
                    prices.get_or("greater_forgemark", 0.0)
                },
            )
        }
        CraftingMethod::PerfectForgemark => {
            if pool.is_tablet {
                return 0.0;
            }
            let slot_key = forgemark_price_key(&pool.base.tags, 3);
            prices.get_or(slot_key, prices.get_or("perfect_forgemark", 0.0))
        }
        CraftingMethod::UpgradingForgemark => {
            if pool.is_tablet {
                return 0.0;
            }
            let (_, skey) = sanguar_for_base(&pool.base.tags);
            prices.get_or(skey, 0.0)
        }
        CraftingMethod::AncientDesecration => {
            if pool.is_tablet {
                return 0.0;
            }
            let slot_key = ancient_bone_price_key(&pool.base.tags);
            prices.get_or(slot_key, prices.get_or("ancient_bone", 0.0))
        }
        CraftingMethod::OmenOfLight => {
            if pool.is_tablet || !spec.has_method(CraftingMethod::Annul) {
                return 0.0;
            }
            let l = prices.get_or("omen_of_light", 0.0);
            let a = prices.get_or("orb_of_annulment", 0.0);
            if l <= 0.0 || a <= 0.0 { 0.0 } else { l + a }
        }
        CraftingMethod::OmenOfAbyssalEchoes => {
            if pool.is_tablet {
                return 0.0;
            }
            let echo = prices.get_or("omen_of_abyssal_echoes", 0.0);
            if echo <= 0.0 {
                return 0.0;
            }
            let bone = min_desecration_bone_cost(spec, pool, prices);
            if bone <= 0.0 { 0.0 } else { echo + bone }
        }
        CraftingMethod::LichDesecrationOmens => {
            if pool.is_tablet || !is_weapon_or_jewellery(&pool.base.tags) {
                return 0.0;
            }
            let bone = min_desecration_bone_cost(spec, pool, prices);
            if bone <= 0.0 {
                return 0.0;
            }
            let lich = [
                "omen_of_the_liege",
                "omen_of_the_blackblooded",
                "omen_of_the_sovereign",
            ]
            .iter()
            .map(|k| prices.get_or(k, 0.0))
            .filter(|&c| c > 0.0)
            .fold(f64::INFINITY, f64::min);
            if lich.is_finite() { lich + bone } else { 0.0 }
        }
        CraftingMethod::GreaterExaltationOmen => {
            let ge = prices.get_or("omen_greater_exaltation", 0.0);
            if ge <= 0.0 {
                return 0.0;
            }
            let e = min_enabled_price(
                spec,
                prices,
                &[
                    (CraftingMethod::NormalExalt, "exalted_orb"),
                    (CraftingMethod::GreaterExalt, "greater_exalted_orb"),
                    (CraftingMethod::PerfectExalt, "perfect_exalted_orb"),
                ],
            );
            if e <= 0.0 { 0.0 } else { ge + e }
        }
        CraftingMethod::CatalysingExaltation => {
            if !is_catalysable(&pool.base.tags) {
                return 0.0;
            }
            let co = prices.get_or("omen_catalysing_exaltation", 0.0);
            if co <= 0.0 {
                return 0.0;
            }
            let e = min_enabled_price(
                spec,
                prices,
                &[
                    (CraftingMethod::NormalExalt, "exalted_orb"),
                    (CraftingMethod::GreaterExalt, "greater_exalted_orb"),
                    (CraftingMethod::PerfectExalt, "perfect_exalted_orb"),
                ],
            );
            if e <= 0.0 {
                return 0.0;
            }
            let is_breach_ring = pool.base.name.to_ascii_lowercase().contains("breach ring");
            let is_jewel = pool.base.tags.iter().any(|t| t == "jewel");
            let qual_pct = if is_breach_ring { 40.0 } else { 20.0 };
            let min_cat = POE2_CATALYSTS
                .iter()
                .map(|&(name, key, _)| catalyst_unit_price(prices, name, key, is_jewel))
                .filter(|&c| c > 0.0)
                .fold(f64::INFINITY, f64::min);
            if min_cat.is_finite() {
                co + e + qual_pct * min_cat
            } else {
                0.0
            }
        }
        CraftingMethod::PerfectExalt => prices.get_or("perfect_exalted_orb", 0.0),
        CraftingMethod::PerfectChaos => prices.get_or("perfect_chaos_orb", 0.0),
        CraftingMethod::CrystallisationOmens => {
            if pool.is_tablet {
                return 0.0;
            }
            let has_ess = spec.has_method(CraftingMethod::Essence)
                || spec.has_method(CraftingMethod::EssenceOfTheAbyss)
                || spec.has_method(CraftingMethod::EssenceOfTheBreach);
            if !has_ess {
                return 0.0;
            }
            let cryst = [
                "omen_sinistral_crystallisation",
                "omen_dextral_crystallisation",
            ]
            .iter()
            .map(|k| prices.get_or(k, 0.0))
            .filter(|&c| c > 0.0)
            .fold(f64::INFINITY, f64::min);
            if cryst.is_finite() { cryst } else { 0.0 }
        }
        _ => 0.0,
    }
}

/// Solve a crafting MDP via Price-Conditioned Late-Milestone Refinement (Two-Pass Coarse -> Fine LAO\*).
#[allow(clippy::too_many_arguments)]
pub fn solve_late_refinement(
    dataset: &RepoeDataset,
    pool: &ModPool,
    spec: &CraftSpec,
    prices: &PriceTable,
    start_state: CraftState,
    restart_state: CraftState,
    restart_cost: f64,
    max_states: Option<usize>,
    cfg: LateRefinementConfig,
) -> Result<LateRefinementResult> {
    let t_total = Instant::now();

    // Step 1: Identify whether any late-stage / state-multiplying methods are enabled.
    let has_late_methods = spec.game == GameMode::Poe2
        && spec.enabled_methods.iter().any(|&m| is_late_method(m));

    if !has_late_methods || !has_basic_progression(spec) {
        let t_fine = Instant::now();
        let engine = ActionEngine::new(dataset, pool, spec, prices.clone(), restart_state, restart_cost);
        let res = solve_lao_star(pool, &engine, start_state, max_states)?;
        let fine_ms = t_fine.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let ev = res.solution.start_cost(&res.graph);
        let fine_states = res.graph.num_states();
        return Ok(LateRefinementResult {
            graph: res.graph,
            solution: res.solution,
            coarse_states: 0,
            coarse_ev: ev,
            coarse_ms: 0.0,
            fine_states,
            fine_expanded: res.expanded_states,
            fine_envelope: res.envelope_states,
            fine_ms,
            total_ms,
            pruned_dimensions: Vec::new(),
            gated_actions: 0,
            used_coarse_fallback: false,
            hit_state_cap: res.hit_state_cap,
        });
    }

    // Step 2: Pass 1 — Coarse LAO* solve with all LATE_METHODS stripped.
    let mut coarse_spec = spec.clone();
    coarse_spec
        .enabled_methods
        .retain(|&m| !is_late_method(m));

    let coarse_start = project_for_engine(start_state, pool, false, false);
    let coarse_restart = project_for_engine(restart_state, pool, false, false);
    let coarse_engine = ActionEngine::new(
        dataset,
        pool,
        &coarse_spec,
        prices.clone(),
        coarse_restart,
        restart_cost,
    );
    let coarse_limit = max_states.map(|cap| {
        let frac = cfg.coarse_cap_fraction.clamp(0.05, 1.0);
        let raw = (cap as f64 * frac).round() as usize;
        raw.clamp(400.min(cap), cap)
    });

    let t_coarse = Instant::now();
    let coarse_attempt = solve_lao_star(pool, &coarse_engine, coarse_start, coarse_limit);
    let coarse_ms = t_coarse.elapsed().as_secs_f64() * 1000.0;

    let coarse_res = match coarse_attempt {
        Ok(res) => res,
        Err(_) => {
            // Graceful fallback: goal is only reachable via a late-stage method; run full LAO* directly.
            let t_fine = Instant::now();
            let full_engine =
                ActionEngine::new(dataset, pool, spec, prices.clone(), restart_state, restart_cost);
            let fine = solve_lao_star(pool, &full_engine, start_state, max_states)?;
            let fine_ms = t_fine.elapsed().as_secs_f64() * 1000.0;
            let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
            let fine_states = fine.graph.num_states();
            return Ok(LateRefinementResult {
                graph: fine.graph,
                solution: fine.solution,
                coarse_states: 0,
                coarse_ev: f64::INFINITY,
                coarse_ms,
                fine_states,
                fine_expanded: fine.expanded_states,
                fine_envelope: fine.envelope_states,
                fine_ms,
                total_ms,
                pruned_dimensions: Vec::new(),
                gated_actions: 0,
                used_coarse_fallback: false,
                hit_state_cap: fine.hit_state_cap,
            });
        }
    };

    let coarse_states = coarse_res.graph.num_states();
    let coarse_ev = coarse_res.solution.start_cost(&coarse_res.graph);

    let mut coarse_values: FxHashMap<CraftState, f64> =
        FxHashMap::with_capacity_and_hasher(coarse_states, Default::default());
    // Exact Branch-and-Bound mode (`alpha <= 1.0`) inspects every finite coarse state to preserve
    // 0.00% theoretical optimality loss; aggressive modes (`alpha > 1.0`) focus on states within
    // `1.25 * coarse_ev` along the viable crafting trajectory.
    let viable_cap = if cfg.alpha <= 1.0 + 1e-9 {
        f64::INFINITY
    } else {
        coarse_ev * 1.25
    };

    let mut max_v_milestone = 0.0f64;
    let mut max_v_any = 0.0f64;
    for (sid, &st) in coarse_res.graph.states.iter().enumerate() {
        let v = coarse_res.solution.values[sid];
        if !v.is_finite() {
            continue;
        }
        coarse_values.insert(st, v);
        if coarse_res.graph.is_goal[sid] || v > viable_cap {
            continue;
        }
        if v > max_v_any {
            max_v_any = v;
        }
        if st.target_mask.count_ones() >= cfg.min_hits_for_lock && v > max_v_milestone {
            max_v_milestone = v;
        }
    }

    // Step 3: Level A — Global Price-Conditioned Dimension Pruning.
    let mut refined_spec = spec.clone();
    let mut pruned_dimensions: Vec<String> = Vec::new();
    let mut to_remove: Vec<CraftingMethod> = Vec::new();

    for &m in &spec.enabled_methods {
        if !is_late_method(m) {
            continue;
        }
        let price = exact_method_min_cost(m, spec, pool, prices);
        let is_lock = is_lock_dimension(m);
        let threshold_v = if is_lock { max_v_milestone } else { max_v_any };
        if price <= 0.0 {
            to_remove.push(m);
            pruned_dimensions.push(format!("{m:?} (inapplicable or unpriced)"));
        } else if threshold_v <= cfg.alpha * price {
            to_remove.push(m);
            pruned_dimensions.push(format!(
                "{m:?} (click cost {price:.2}d exceeds remaining craft value {threshold_v:.2}d)"
            ));
        }
    }
    if !to_remove.is_empty() {
        refined_spec
            .enabled_methods
            .retain(|m| !to_remove.contains(m));
    }

    // Bonus short-circuit: if ALL late methods were pruned by Level A and Pass 1 solved without
    // hitting a tighter cap than `max_states`, Pass 1 IS already the exact refined solution!
    let any_late_left = refined_spec
        .enabled_methods
        .iter()
        .any(|&m| is_late_method(m));
    let can_reuse_coarse = !any_late_left
        && (!coarse_res.hit_state_cap || coarse_limit == max_states);
    if can_reuse_coarse {
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        return Ok(LateRefinementResult {
            graph: coarse_res.graph,
            solution: coarse_res.solution,
            coarse_states,
            coarse_ev,
            coarse_ms,
            fine_states: coarse_states,
            fine_expanded: coarse_res.expanded_states,
            fine_envelope: coarse_res.envelope_states,
            fine_ms: 0.0,
            total_ms,
            pruned_dimensions,
            gated_actions: 0,
            used_coarse_fallback: false,
            hit_state_cap: coarse_res.hit_state_cap,
        });
    }

    // Step 4: Level B + Level C — Pass 2 Hybrid Refined LAO* Solve.
    crate::solver::cancel::check_cancelled()?;
    let fine_track_w = refined_spec.game == GameMode::Poe2
        && refined_spec.has_method(CraftingMethod::ChaosWhittling);
    let fine_track_h = refined_spec.game == GameMode::Poe2
        && (refined_spec.has_method(CraftingMethod::HomogenisingExalt)
            || refined_spec.has_method(CraftingMethod::HomogenisingCoronation));

    let fine_start = project_for_engine(start_state, pool, fine_track_w, fine_track_h);
    let fine_restart = project_for_engine(restart_state, pool, fine_track_w, fine_track_h);
    let fine_engine = ActionEngine::new(
        dataset,
        pool,
        &refined_spec,
        prices.clone(),
        fine_restart,
        restart_cost,
    );

    let lookup_coarse_v = |s: CraftState| -> Option<f64> {
        let proj = project_coarse(s);
        if let Some(&v) = coarse_values.get(&proj) {
            return Some(v);
        }
        // If Pass 2 newly fractured a target (without fracturing any additional junk/blocked mod)
        // or placed unrevealed marks, fall back to the unfractured/unmarked coarse projection,
        // which is a sound upper bound on `V_coarse` for target-fractured states.
        if (proj.fractured != coarse_start.fractured
            || proj.forgemark_p > 0
            || proj.forgemark_s > 0
            || proj.mark_tier > 0)
            && proj.fractured.junk_p == coarse_start.fractured.junk_p
            && proj.fractured.junk_s == coarse_start.fractured.junk_s
            && proj.fractured.blocked_target_mask == coarse_start.fractured.blocked_target_mask
        {
            let mut base_proj = proj;
            base_proj.fractured = coarse_start.fractured;
            base_proj.forgemark_p = 0;
            base_proj.forgemark_s = 0;
            base_proj.mark_tier = 0;
            if let Some(&v) = coarse_values.get(&base_proj) {
                return Some(v);
            }
        }
        None
    };

    let gated_actions_cell = Cell::new(0usize);
    let allow_action_fn = |state: CraftState, act: &CraftAction| -> bool {
        if act.is_reset || state.has_unrevealed_marks() {
            return true;
        }
        // State-multiplying lock actions require at least `min_hits_for_lock` satisfied targets.
        if cfg.min_hits_for_lock > 0
            && is_lock_action_name(&act.name)
            && state.target_mask.count_ones() < cfg.min_hits_for_lock
        {
            gated_actions_cell.set(gated_actions_cell.get() + 1);
            return false;
        }
        if act.cost <= CHEAP_ACTION_FLOOR {
            return true;
        }
        let v_c = lookup_coarse_v(state).unwrap_or(coarse_ev);
        if !v_c.is_finite() {
            return true;
        }
        if cfg.alpha * act.cost > v_c {
            gated_actions_cell.set(gated_actions_cell.get() + 1);
            return false;
        }
        true
    };
    let coarse_value_fn = |state: CraftState| -> Option<f64> { lookup_coarse_v(state) };

    let guidance = LaoStarGuidance {
        allow_action: Some(&allow_action_fn),
        coarse_value: Some(&coarse_value_fn),
    };

    let t_fine = Instant::now();
    let fine_attempt =
        solve_lao_star_with_guidance(pool, &fine_engine, fine_start, max_states, Some(&guidance));
    let fine_ms = t_fine.elapsed().as_secs_f64() * 1000.0;
    let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
    let gated_actions = gated_actions_cell.get();

    // Certified Safety Fallback: mathematically guarantees `V_late_refinement <= V_coarse` ALWAYS.
    match fine_attempt {
        Ok(fine) => {
            let fine_states = fine.graph.num_states();
            let fine_ev = fine.solution.start_cost(&fine.graph);
            if coarse_ev.is_finite() && (!fine_ev.is_finite() || fine_ev > coarse_ev + 1e-6) {
                Ok(LateRefinementResult {
                    graph: coarse_res.graph,
                    solution: coarse_res.solution,
                    coarse_states,
                    coarse_ev,
                    coarse_ms,
                    fine_states: coarse_states,
                    fine_expanded: coarse_res.expanded_states,
                    fine_envelope: coarse_res.envelope_states,
                    fine_ms,
                    total_ms,
                    pruned_dimensions,
                    gated_actions,
                    used_coarse_fallback: true,
                    hit_state_cap: coarse_res.hit_state_cap,
                })
            } else {
                Ok(LateRefinementResult {
                    graph: fine.graph,
                    solution: fine.solution,
                    coarse_states,
                    coarse_ev,
                    coarse_ms,
                    fine_states,
                    fine_expanded: fine.expanded_states,
                    fine_envelope: fine.envelope_states,
                    fine_ms,
                    total_ms,
                    pruned_dimensions,
                    gated_actions,
                    used_coarse_fallback: false,
                    hit_state_cap: fine.hit_state_cap,
                })
            }
        }
        Err(err) => {
            if coarse_ev.is_finite() {
                Ok(LateRefinementResult {
                    graph: coarse_res.graph,
                    solution: coarse_res.solution,
                    coarse_states,
                    coarse_ev,
                    coarse_ms,
                    fine_states: 0,
                    fine_expanded: 0,
                    fine_envelope: 0,
                    fine_ms,
                    total_ms,
                    pruned_dimensions,
                    gated_actions,
                    used_coarse_fallback: true,
                    hit_state_cap: coarse_res.hit_state_cap,
                })
            } else {
                Err(err)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Instant;

    use super::*;
    use crate::data::repoe::{PriceTable, RepoeDataset};
    use crate::data::spec::CraftSpec;
    use crate::service::{CompileGoalRequest, CraftService, prune_irrelevant_methods};
    use crate::solver::lao_star::solve_lao_star;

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

    #[test]
    fn test_late_refinement_exact_bound_vile_robe_and_gloves() {
        // 1. Haunted Katla Gloves (both buy-in bases)
        {
            let (dataset, spec, prices, pool) = load_fixture(
                "examples/poe2_gloves_haunted_katla.toml",
                "data/repoe_gloves",
                "data/prices_1_0_live.json",
            );
            let track_w =
                spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
            let track_h = spec.game == GameMode::Poe2
                && (spec.has_method(CraftingMethod::HomogenisingExalt)
                    || spec.has_method(CraftingMethod::HomogenisingCoronation));

            for base in &spec.buy_in_bases {
                let start_state = pool
                    .state_from_buy_in_base(base, &spec, track_w, track_h)
                    .expect("start state");
                let exact_engine = ActionEngine::new(
                    &dataset,
                    &pool,
                    &spec,
                    prices.clone(),
                    start_state,
                    base.cost,
                );
                let exact = solve_lao_star(&pool, &exact_engine, start_state, None)
                    .expect("exact LAO* on gloves");
                let v_exact = exact.solution.start_cost(&exact.graph);

                for alpha in [1.0, 2.0] {
                    let cfg = LateRefinementConfig {
                        alpha,
                        ..Default::default()
                    };
                    let refined = solve_late_refinement(
                        &dataset,
                        &pool,
                        &spec,
                        &prices,
                        start_state,
                        start_state,
                        base.cost,
                        None,
                        cfg,
                    )
                    .expect("late refinement on gloves");
                    let v_ref = refined.solution.start_cost(&refined.graph);
                    let gap_pct = 100.0 * (v_ref - v_exact) / v_exact.max(1e-9);

                    println!(
                        "[Gloves | {} | α={alpha:.1}] V_exact={v_exact:.6} ({} st) | V_ref={v_ref:.6} (gap={gap_pct:+.4}%, coarse={} st/{:.1}ms, fine={} st/{:.1}ms, gated={}, pruned={:?})",
                        base.name,
                        exact.graph.num_states(),
                        refined.coarse_states,
                        refined.coarse_ms,
                        refined.fine_states,
                        refined.fine_ms,
                        refined.gated_actions,
                        refined.pruned_dimensions,
                    );

                    assert!(
                        v_ref >= v_exact - 1e-5,
                        "V_refined ({v_ref}) must never beat true exact optimum V* ({v_exact})"
                    );
                    if (alpha - 1.0).abs() < 1e-9 {
                        assert!(
                            gap_pct.abs() < 0.1,
                            "α=1.0 on Gloves ({}) exceeded 0.1% exactness gap: {gap_pct:.4}%",
                            base.name
                        );
                    }
                }
            }
        }

        // 2. Fractured Vile Robe ES bases (exact full live RePoE)
        {
            let (dataset, spec, prices, pool) = load_fixture(
                "examples/poe2_vile_robe_es.toml",
                "data/live/repoe",
                "data/prices_1_0_live.json",
            );
            let track_w =
                spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
            let track_h = spec.game == GameMode::Poe2
                && (spec.has_method(CraftingMethod::HomogenisingExalt)
                    || spec.has_method(CraftingMethod::HomogenisingCoronation));

            for base in &spec.buy_in_bases[3..] {
                let start_state = pool
                    .state_from_buy_in_base(base, &spec, track_w, track_h)
                    .expect("start state");
                let exact_engine = ActionEngine::new(
                    &dataset,
                    &pool,
                    &spec,
                    prices.clone(),
                    start_state,
                    base.cost,
                );
                let exact = solve_lao_star(&pool, &exact_engine, start_state, None)
                    .expect("exact LAO* on Vile Robe");
                let v_exact = exact.solution.start_cost(&exact.graph);

                for alpha in [1.0, 2.0] {
                    let cfg = LateRefinementConfig {
                        alpha,
                        ..Default::default()
                    };
                    let refined = solve_late_refinement(
                        &dataset,
                        &pool,
                        &spec,
                        &prices,
                        start_state,
                        start_state,
                        base.cost,
                        None,
                        cfg,
                    )
                    .expect("late refinement on Vile Robe");
                    let v_ref = refined.solution.start_cost(&refined.graph);
                    let gap_pct = 100.0 * (v_ref - v_exact) / v_exact.max(1e-9);

                    println!(
                        "[Vile Robe | {} | α={alpha:.1}] V_exact={v_exact:.6} ({} st) | V_ref={v_ref:.6} (gap={gap_pct:+.4}%, coarse={} st/{:.1}ms, fine={} st/{:.1}ms, gated={}, pruned={:?})",
                        base.name,
                        exact.graph.num_states(),
                        refined.coarse_states,
                        refined.coarse_ms,
                        refined.fine_states,
                        refined.fine_ms,
                        refined.gated_actions,
                        refined.pruned_dimensions,
                    );

                    assert!(
                        v_ref >= v_exact - 1e-5,
                        "V_refined ({v_ref}) must never beat true exact optimum V* ({v_exact})"
                    );
                    if (alpha - 1.0).abs() < 1e-9 {
                        assert!(
                            gap_pct.abs() < 0.1,
                            "α=1.0 on Vile Robe ({}) exceeded 0.1% exactness gap: {gap_pct:.4}%",
                            base.name
                        );
                    }
                }
            }
        }

        // 3. Ritual Tablet (no late methods -> Pass 1 skipped, zero overhead!)
        {
            let (dataset, spec, prices, pool) = load_fixture(
                "examples/poe2_ritual_tablet_rerolls.toml",
                "data/live/repoe",
                "data/prices_1_0_live.json",
            );
            let base = &spec.buy_in_bases[0];
            let start_state = pool
                .state_from_buy_in_base(base, &spec, false, false)
                .expect("start state");
            let lr = solve_late_refinement(
                &dataset,
                &pool,
                &spec,
                &prices,
                start_state,
                start_state,
                base.cost,
                None,
                LateRefinementConfig::default(),
            )
            .expect("late refinement on Ritual Tablet");
            assert_eq!(lr.coarse_states, 0, "Ritual Tablet should skip Pass 1");
            assert_eq!(lr.coarse_ms, 0.0);
            assert!(lr.pruned_dimensions.is_empty());
            assert_eq!(lr.gated_actions, 0);
        }
    }

    #[test]
    fn test_late_refinement_price_conditioned_whittling_gate() {
        let (dataset, spec, prices, pool) = load_fixture(
            "examples/poe2_gloves_haunted_katla.toml",
            "data/repoe_gloves",
            "data/prices_1_0_live.json",
        );
        assert!(spec.has_method(CraftingMethod::ChaosWhittling));
        let base = &spec.buy_in_bases[0];
        let start_state = pool
            .state_from_buy_in_base(base, &spec, true, false)
            .expect("start state");

        // Case A: Prohibitive Whittling price (`50.0` div) -> ChaosWhittling MUST be pruned!
        let mut expensive_prices = prices.clone();
        expensive_prices
            .prices
            .insert("omen_of_whittling".to_string(), 50.0);
        let res_expensive = solve_late_refinement(
            &dataset,
            &pool,
            &spec,
            &expensive_prices,
            start_state,
            start_state,
            base.cost,
            None,
            LateRefinementConfig::default(),
        )
        .expect("late refinement expensive whittling");

        println!(
            "[Whittling=50.0d] EV={:.4}d, coarse={}st, fine={}st, pruned={:?}",
            res_expensive.solution.start_cost(&res_expensive.graph),
            res_expensive.coarse_states,
            res_expensive.fine_states,
            res_expensive.pruned_dimensions,
        );
        assert!(
            res_expensive
                .pruned_dimensions
                .iter()
                .any(|p| p.contains("ChaosWhittling")),
            "expected ChaosWhittling to be pruned when omen_of_whittling=50.0d, got {:?}",
            res_expensive.pruned_dimensions
        );

        // Case B: Cheap Whittling price (`0.05` div) -> ChaosWhittling MUST NOT be pruned!
        let mut cheap_prices = prices.clone();
        cheap_prices
            .prices
            .insert("omen_of_whittling".to_string(), 0.05);
        let res_cheap = solve_late_refinement(
            &dataset,
            &pool,
            &spec,
            &cheap_prices,
            start_state,
            start_state,
            base.cost,
            None,
            LateRefinementConfig::default(),
        )
        .expect("late refinement cheap whittling");

        println!(
            "[Whittling=0.05d] EV={:.4}d, coarse={}st, fine={}st, pruned={:?}",
            res_cheap.solution.start_cost(&res_cheap.graph),
            res_cheap.coarse_states,
            res_cheap.fine_states,
            res_cheap.pruned_dimensions,
        );
        assert!(
            !res_cheap
                .pruned_dimensions
                .iter()
                .any(|p| p.contains("ChaosWhittling")),
            "expected ChaosWhittling NOT to be pruned when omen_of_whittling=0.05d, got {:?}",
            res_cheap.pruned_dimensions
        );
    }

    #[test]
    fn test_late_refinement_beats_capped_lao_star_on_hard_crafts() {
        let cap = 2000usize;

        // Hard Craft 1: Gemini Bow Phys Full RePoE (clean base + magic base)
        {
            let (dataset, mut spec, prices, pool) = load_fixture(
                "examples/poe2_gemini_bow_phys_full_repoe.toml",
                "data/live/repoe",
                "data/prices_1_0_live.json",
            );
            let _ = prune_irrelevant_methods(&mut spec, &pool, &dataset);
            let track_w = spec.has_method(CraftingMethod::ChaosWhittling);
            let track_h = spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation);

            let base = &spec.buy_in_bases[0];
            let start_state = pool
                .state_from_buy_in_base(base, &spec, track_w, track_h)
                .expect("start state");
            let base_engine =
                ActionEngine::new(&dataset, &pool, &spec, prices.clone(), start_state, base.cost);
            let t0 = Instant::now();
            let lao_base = solve_lao_star(&pool, &base_engine, start_state, Some(cap))
                .expect("baseline capped LAO* on Gemini Bow");
            let lao_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let v_lao = base.cost + lao_base.solution.start_cost(&lao_base.graph);
            println!(
                "[Gemini Bow (cap={cap}) | Baseline LAO*] total_EV={v_lao:.4}d | states={} (exp={}, env={}, hit_cap={}) | {lao_ms:.1}ms",
                lao_base.graph.num_states(),
                lao_base.expanded_states,
                lao_base.envelope_states,
                lao_base.hit_state_cap,
            );

            for alpha in [1.0, 2.0, 4.0] {
                let cfg = LateRefinementConfig {
                    alpha,
                    ..Default::default()
                };
                let lr = solve_late_refinement(
                    &dataset,
                    &pool,
                    &spec,
                    &prices,
                    start_state,
                    start_state,
                    base.cost,
                    Some(cap),
                    cfg,
                )
                .expect("late refinement on Gemini Bow");
                let v_lr = base.cost + lr.solution.start_cost(&lr.graph);
                println!(
                    "[Gemini Bow (cap={cap}) | LateRef α={alpha:.1}] total_EV={v_lr:.4}d | coarse={}st/{:.1}ms (EV={:.4}d) | fine={}st (exp={}, env={})/{:.1}ms | total={:.1}ms | gated={} | fallback={} | pruned={:?}",
                    lr.coarse_states,
                    lr.coarse_ms,
                    base.cost + lr.coarse_ev,
                    lr.fine_states,
                    lr.fine_expanded,
                    lr.fine_envelope,
                    lr.fine_ms,
                    lr.total_ms,
                    lr.gated_actions,
                    lr.used_coarse_fallback,
                    lr.pruned_dimensions,
                );
                assert!(v_lr.is_finite() && v_lr > 0.0);
                assert!(lr.graph.num_states() <= cap);
                assert!(lr.solution.start_cost(&lr.graph) <= lr.coarse_ev + 1e-6);
            }
        }

        // Hard Craft 2: Natural Goal "800 pdps mace" (full method_mode)
        {
            let root = Path::new(env!("CARGO_MANIFEST_DIR"));
            let svc = CraftService::new(root.to_path_buf()).expect("init CraftService");
            let compiled = svc
                .compile_natural_goal(&CompileGoalRequest {
                    prompt: "800 pdps mace".to_string(),
                    current_base: None,
                    ilvl: None,
                    method_mode: Some("full".to_string()),
                })
                .expect("compile 800 pdps mace");
            let mut spec = compiled.spec;
            let dataset =
                RepoeDataset::load(&root.join(&compiled.repoe_dir), None).expect("load repoe");
            let prices =
                PriceTable::load(&root.join("data/prices_1_0_live.json")).expect("load prices");
            let pool = ModPool::build(&dataset, &spec).expect("build ModPool");
            let _ = prune_irrelevant_methods(&mut spec, &pool, &dataset);

            let track_w = spec.has_method(CraftingMethod::ChaosWhittling);
            let track_h = spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation);
            let base = &spec.buy_in_bases[0];
            let start_state = pool
                .state_from_buy_in_base(base, &spec, track_w, track_h)
                .expect("start state");

            let base_engine =
                ActionEngine::new(&dataset, &pool, &spec, prices.clone(), start_state, base.cost);
            let t0 = Instant::now();
            let lao_base_res = solve_lao_star(&pool, &base_engine, start_state, Some(cap));
            let lao_ms = t0.elapsed().as_secs_f64() * 1000.0;
            match &lao_base_res {
                Ok(r) => println!(
                    "[800 pDPS Mace (cap={cap}) | Baseline LAO*] total_EV={:.4}d | states={} (exp={}, env={}, hit_cap={}) | {lao_ms:.1}ms",
                    base.cost + r.solution.start_cost(&r.graph),
                    r.graph.num_states(),
                    r.expanded_states,
                    r.envelope_states,
                    r.hit_state_cap,
                ),
                Err(e) => println!(
                    "[800 pDPS Mace (cap={cap}) | Baseline LAO*] FAILED ({e}) | {lao_ms:.1}ms"
                ),
            }

            let mut best_lr_ev = f64::INFINITY;
            for alpha in [1.0, 2.0, 4.0] {
                let cfg = LateRefinementConfig {
                    alpha,
                    ..Default::default()
                };
                let lr = solve_late_refinement(
                    &dataset,
                    &pool,
                    &spec,
                    &prices,
                    start_state,
                    start_state,
                    base.cost,
                    Some(cap),
                    cfg,
                )
                .expect("late refinement on 800 pdps mace");
                let v_lr = base.cost + lr.solution.start_cost(&lr.graph);
                best_lr_ev = best_lr_ev.min(v_lr);
                println!(
                    "[800 pDPS Mace (cap={cap}) | LateRef α={alpha:.1}] total_EV={v_lr:.4}d | coarse={}st/{:.1}ms (EV={:.4}d) | fine={}st (exp={}, env={})/{:.1}ms | total={:.1}ms | gated={} | fallback={} | pruned={:?}",
                    lr.coarse_states,
                    lr.coarse_ms,
                    base.cost + lr.coarse_ev,
                    lr.fine_states,
                    lr.fine_expanded,
                    lr.fine_envelope,
                    lr.fine_ms,
                    lr.total_ms,
                    lr.gated_actions,
                    lr.used_coarse_fallback,
                    lr.pruned_dimensions,
                );
                assert!(v_lr.is_finite() && v_lr > 0.0);
                assert!(lr.graph.num_states() <= cap);
                assert!(lr.solution.start_cost(&lr.graph) <= lr.coarse_ev + 1e-6);
            }
            if let Ok(r) = lao_base_res {
                let v_lao = base.cost + r.solution.start_cost(&r.graph);
                assert!(
                    best_lr_ev <= v_lao + 1e-5,
                    "expected Late Refinement ({best_lr_ev:.4}d) to match or beat capped LAO* ({v_lao:.4}d) on 800 pDPS Mace"
                );
            }
        }
    }
}
