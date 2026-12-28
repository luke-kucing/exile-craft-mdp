use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet, VecDeque};
use std::fmt;

use anyhow::{Result, anyhow};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::data::repoe::{AffixSide, EssenceBehavior};
use crate::data::spec::{CraftSpec, CraftingMethod, GameMode, ItemRarity};
use crate::engine::actions::{
    ActionEngine, CraftAction, POE2_CATALYSTS, TransitionKind, ancient_bone_price_key,
    bloodvial_for_base, catalyst_unit_price, forgemark_price_key, is_catalysable,
    is_weapon_or_jewellery, preserved_bone_price_key, sanguar_for_base,
};
use crate::engine::mod_pool::{
    ANCIENT_BONE_ILVL_FLOOR, BLOODVIAL_ILVL_FLOOR, GREATER_ORB_ILVL_FLOOR,
    GREATER_TRANSMUTE_ILVL_FLOOR, ModFamily, ModPool, PERFECT_ORB_ILVL_FLOOR,
    PERFECT_TRANSMUTE_ILVL_FLOOR, mod_matches_clause,
};
use crate::engine::state::{CraftState, MAX_TARGETS};
use crate::solver::graph::{IndexedAction, IndexedTransition, MdpGraph};
use crate::solver::policy_iteration::{
    PolicySolution, evaluate_q, linearize_action, solve_policy_iteration,
};

/// Result of solving a Stochastic Shortest Path crafting MDP with Heuristic-Steered LAO*.
#[derive(Debug, Clone)]
pub struct LaoStarResult {
    pub graph: MdpGraph,
    pub solution: PolicySolution,
    pub expanded_states: usize,
    pub discovered_states: usize,
    pub envelope_states: usize,
    pub outer_iterations: usize,
    pub hit_state_cap: bool,
}

/// Optional per-solve guidance hooks for LAO* (economic action filtering + coarse value priority).
pub struct LaoStarGuidance<'a> {
    /// Optional per-state action filter: return `true` to keep `act` at `state`.
    /// Safety rule: if the filter rejects EVERY action from `state` (or drops every non-reset
    /// action when `raw_actions` had non-reset actions), LAO* falls back to keeping all raw
    /// actions so a solvable state never becomes an artificial dead end.
    pub allow_action: Option<&'a dyn Fn(CraftState, &CraftAction) -> bool>,
    /// Optional coarse value oracle `V_coarse(proj(state))` used strictly to sharpen
    /// `expansion_priority` (NEVER assigned as `V[s]`, preserving strict admissibility of `h(s)`).
    pub coarse_value: Option<&'a dyn Fn(CraftState) -> Option<f64>>,
}

/// Conservative action envelope `(c_min, p_max[t])` for Lyapunov supermartingale bounds.
#[derive(Debug, Clone, Copy)]
struct ActionBound {
    cost: f64,
    p_max: [f64; MAX_TARGETS],
}

/// Precomputed per-solve lower-bound tables for O(1) strictly admissible heuristic evaluation.
///
/// Combines:
/// 1. Click-floor bound (`min_remaining_clicks * min_action_cost`)
/// 2. Single-target & `at_least_group` probability bounds (`h_single_max`)
/// 3. Multi-target additive Lyapunov supermartingale bound (`h_lyapunov`)
/// 4. Magic-cap same-side excess bound (`h_side_excess`) for `>= 2` same-side required targets
#[derive(Debug, Clone)]
struct HeuristicContext {
    min_all_action_cost: f64,
    min_rare_action_cost: f64,
    restart_enabled: bool,
    restart_state: CraftState,
    restart_cost: f64,
    restart_direct_click_h: f64,
    restart_h: f64,
    num_targets: usize,
    /// Single-target supermartingale weights `(v_nm, v_rare)` for required targets.
    single_nm: [f64; MAX_TARGETS],
    single_rare: [f64; MAX_TARGETS],
    /// Multi-target additive Lyapunov weights `(w_nm, w_rare)` over `required_mask`.
    lyap_nm: [f64; MAX_TARGETS],
    lyap_rare: [f64; MAX_TARGETS],
    /// Per `at_least_group` `(k, mask, u_nm, u_rare)` supermartingale step weights.
    group_bounds: Vec<(usize, u8, f64, f64)>,
    /// Magic-cap bypass for `>= 2` same-side required targets: `(k_side, req_side_mask, u_side)`.
    side_excess_p: Option<(usize, u8, f64)>,
    side_excess_s: Option<(usize, u8, f64)>,
    /// Slot-occupancy credit Lyapunov bounds on Rare items (`open_p`/`open_s` consumed by Exalt!).
    /// `(req_side_mask, w_slot_rare, slot_credit, nm_offset_base)`.
    slot_lyap_p: Option<(u8, [f64; MAX_TARGETS], f64, f64)>,
    slot_lyap_s: Option<(u8, [f64; MAX_TARGETS], f64, f64)>,
}

impl HeuristicContext {
    fn new(pool: &ModPool, engine: &ActionEngine) -> Self {
        let spec = &engine.spec;
        let prices = &engine.prices;
        let num_targets = pool.goal.targets.len().min(MAX_TARGETS);

        let mut min_rare: Option<f64> = None;
        let mut saw_nonpositive_rare = false;

        let mut consider_rare = |c: f64| {
            if c > 0.0 {
                min_rare = Some(match min_rare {
                    Some(cur) => cur.min(c),
                    None => c,
                });
            }
        };

        // Rare-applicable methods (matching `ActionEngine::rare_actions` and helpers)
        let rare_price_keys = [
            (CraftingMethod::NormalExalt, "exalted_orb"),
            (CraftingMethod::GreaterExalt, "greater_exalted_orb"),
            (CraftingMethod::PerfectExalt, "perfect_exalted_orb"),
            (CraftingMethod::Annul, "orb_of_annulment"),
            (CraftingMethod::NormalChaos, "chaos_orb"),
            (CraftingMethod::GreaterChaos, "greater_chaos_orb"),
            (CraftingMethod::PerfectChaos, "perfect_chaos_orb"),
            (CraftingMethod::FracturingOrb, "fracturing_orb"),
        ];
        for (method, key) in rare_price_keys {
            if spec.has_method(method) {
                consider_rare(prices.get_or(key, 0.0));
            }
        }

        if engine.game == GameMode::Poe2 && !pool.is_tablet {
            if spec.has_method(CraftingMethod::Forgemark) && pool.ilvl <= 64 {
                let slot_key = forgemark_price_key(&pool.base.tags, 1);
                consider_rare(prices.get_or(slot_key, prices.get_or("forgemark", 0.0)));
            }
            if spec.has_method(CraftingMethod::GreaterForgemark) {
                let slot_key = forgemark_price_key(&pool.base.tags, 2);
                let c = prices.get_or(
                    slot_key,
                    if slot_key == "incurable_hide" {
                        prices.get_or("refined_hide", prices.get_or("greater_forgemark", 0.0))
                    } else {
                        prices.get_or("greater_forgemark", 0.0)
                    },
                );
                consider_rare(c);
            }
            if spec.has_method(CraftingMethod::PerfectForgemark) {
                let slot_key = forgemark_price_key(&pool.base.tags, 3);
                consider_rare(prices.get_or(slot_key, prices.get_or("perfect_forgemark", 0.0)));
            }
            if spec.has_method(CraftingMethod::BloodvialReforge) {
                let (_, vkey) = bloodvial_for_base(&pool.base.tags);
                consider_rare(prices.get_or(vkey, prices.get_or("bloodvial", 0.0)));
            }
            if spec.has_method(CraftingMethod::UpgradingForgemark) {
                let (_, skey) = sanguar_for_base(&pool.base.tags);
                consider_rare(prices.get_or(skey, 0.0));
            }
            if spec.has_method(CraftingMethod::ResistanceFlux) {
                for key in ["blazing_flux", "chilling_flux", "crackling_flux", "void_flux"] {
                    consider_rare(prices.get_or(key, 0.0));
                }
            }
            if spec.has_method(CraftingMethod::Desecration) {
                let slot_key = preserved_bone_price_key(&pool.base.tags);
                consider_rare(prices.get_or(slot_key, prices.get_or("abyssal_bone", 0.0)));
            }
            if spec.has_method(CraftingMethod::AncientDesecration) {
                let slot_key = ancient_bone_price_key(&pool.base.tags);
                consider_rare(prices.get_or(slot_key, prices.get_or("ancient_bone", 0.0)));
            }
            if spec.has_method(CraftingMethod::EssenceOfTheAbyss) {
                let c = prices.get_or(
                    "essence_of_the_abyss",
                    prices.get_or("Essence of the Abyss", 0.0),
                );
                consider_rare(c);
            }
            if spec.has_method(CraftingMethod::EssenceOfTheBreach) {
                let c = prices.get_or(
                    "essence_of_the_breach",
                    prices.get_or("Essence of the Breach", 0.0),
                );
                consider_rare(c);
            }
            if spec.has_method(CraftingMethod::Recombinator) {
                let fee = prices.get_or("recombinator_fee", 0.05);
                for donor in &engine.donors {
                    let c = donor.cost + fee;
                    if c <= 0.0 {
                        saw_nonpositive_rare = true;
                    } else {
                        consider_rare(c);
                    }
                }
            }
        }

        if !pool.is_tablet && spec.has_method(CraftingMethod::Essence) {
            for ess in &engine.essences {
                consider_rare(prices.get_or(&ess.price_key, 0.0));
            }
        }

        if engine.game == GameMode::Poe1 {
            if spec.has_method(CraftingMethod::Poe1Metamods) {
                let c = prices.get_or("metamod_lock", 2.0);
                if c <= 0.0 {
                    saw_nonpositive_rare = true;
                } else {
                    consider_rare(c);
                }
            }
            if spec.has_method(CraftingMethod::Poe1Scour) {
                let c = prices.get_or("orb_of_scouring", 0.005);
                if c <= 0.0 {
                    saw_nonpositive_rare = true;
                } else {
                    consider_rare(c);
                }
            }
            if spec.has_method(CraftingMethod::Poe1VeiledOrb) {
                consider_rare(prices.get_or("veiled_orb", 0.0));
            }
        }

        // Now include Normal/Magic methods + RestartFromBase for `min_all_action_cost`.
        let mut min_all = min_rare;
        let saw_nonpositive_all = saw_nonpositive_rare;
        let mut consider_all = |c: f64| {
            if c > 0.0 {
                min_all = Some(match min_all {
                    Some(cur) => cur.min(c),
                    None => c,
                });
            }
        };

        let nm_price_keys = [
            (CraftingMethod::TransmuteAugment, "orb_of_transmutation"),
            (CraftingMethod::TransmuteAugment, "orb_of_augmentation"),
            (
                CraftingMethod::GreaterTransmuteAugment,
                "greater_transmutation_orb",
            ),
            (
                CraftingMethod::GreaterTransmuteAugment,
                "greater_augmentation_orb",
            ),
            (
                CraftingMethod::PerfectTransmuteAugment,
                "perfect_transmutation_orb",
            ),
            (
                CraftingMethod::PerfectTransmuteAugment,
                "perfect_augmentation_orb",
            ),
            (CraftingMethod::Regal, "regal_orb"),
            (CraftingMethod::GreaterRegal, "greater_regal_orb"),
            (CraftingMethod::PerfectRegal, "perfect_regal_orb"),
            (CraftingMethod::Alchemy, "orb_of_alchemy"),
        ];
        for (method, key) in nm_price_keys {
            if spec.has_method(method) {
                consider_all(prices.get_or(key, 0.0));
            }
        }

        let restart_enabled = spec.has_method(CraftingMethod::RestartFromBase);
        let restart_cost = engine.restart_cost.max(1e-6);
        if restart_enabled {
            consider_all(restart_cost);
        }

        let min_all_action_cost = if saw_nonpositive_all {
            0.0
        } else {
            min_all.unwrap_or(0.0)
        };
        let min_rare_action_cost = if saw_nonpositive_rare {
            0.0
        } else if engine.game == GameMode::Poe1 {
            min_all_action_cost
        } else {
            min_rare.unwrap_or(0.0)
        };

        let mut single_nm = [0.0f64; MAX_TARGETS];
        let mut single_rare = [0.0f64; MAX_TARGETS];
        let mut lyap_nm = [0.0f64; MAX_TARGETS];
        let mut lyap_rare = [0.0f64; MAX_TARGETS];
        let mut group_bounds: Vec<(usize, u8, f64, f64)> = Vec::new();
        let mut side_excess_p = None;
        let mut side_excess_s = None;
        let mut slot_lyap_p = None;
        let mut slot_lyap_s = None;

        // Build strictly admissible PoE2 probability-aware Lyapunov tables.
        if engine.game == GameMode::Poe2 && num_targets > 0 {
            let (rare_actions_raw, no_tm_actions_raw, all_actions_raw) =
                build_poe2_action_bounds(pool, engine, num_targets);

            let restart_action = if restart_enabled && engine.restart_state.target_mask != 0 {
                let mut p_max = [0.0f64; MAX_TARGETS];
                for t in 0..num_targets {
                    if (engine.restart_state.target_mask & (1 << t)) != 0 {
                        p_max[t] = 1.0;
                    }
                }
                Some(ActionBound {
                    cost: restart_cost,
                    p_max,
                })
            } else {
                None
            };

            let mut all_actions = all_actions_raw;
            let mut rare_actions = rare_actions_raw;
            if let Some(ra) = restart_action {
                all_actions.push(ra);
                if engine.restart_state.rarity == ItemRarity::Rare {
                    rare_actions.push(ra);
                }
            }

            let rare_closed = !restart_enabled || engine.restart_state.rarity == ItemRarity::Rare;

            // 1. Single-target supermartingale weights `(single_nm[t], single_rare[t])`.
            for t in 0..num_targets {
                let alpha_all = single_target_alpha(&all_actions, t);
                let alpha_rare = single_target_alpha(&rare_actions, t);
                single_nm[t] = alpha_all;
                single_rare[t] = if rare_closed {
                    alpha_rare
                } else if (engine.restart_state.target_mask & (1 << t)) != 0 {
                    alpha_rare.min(restart_cost).max(alpha_all)
                } else {
                    alpha_rare.min(alpha_all + restart_cost).max(alpha_all)
                };
            }

            // 2. Multi-target additive Lyapunov weights over `required_mask`.
            let req = pool.goal.required_mask;
            if req != 0 {
                lyap_nm = compute_lyapunov_weights(&all_actions, &single_nm, req, num_targets);
                let raw_lyap_rare =
                    compute_lyapunov_weights(&rare_actions, &single_rare, req, num_targets);

                if rare_closed {
                    lyap_rare = raw_lyap_rare;
                } else {
                    // Enforce `Phi_rare(s) - Phi_nm(restart_state) <= restart_cost` across all Rare `s`
                    // while keeping `lyap_rare[t] >= lyap_nm[t]` (2-tier supermartingale theorem).
                    let mut restart_gain_nm = 0.0f64;
                    let mut excess = 0.0f64;
                    for t in 0..num_targets {
                        if (req & (1 << t)) == 0 {
                            continue;
                        }
                        if (engine.restart_state.target_mask & (1 << t)) != 0 {
                            restart_gain_nm += lyap_nm[t];
                        }
                        excess += (raw_lyap_rare[t] - lyap_nm[t]).max(0.0);
                    }
                    let headroom = (restart_cost - restart_gain_nm).max(0.0);
                    let scale = if excess > 0.0 {
                        (headroom / excess).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    for t in 0..num_targets {
                        if (req & (1 << t)) != 0 {
                            let diff = (raw_lyap_rare[t] - lyap_nm[t]).max(0.0);
                            lyap_rare[t] = lyap_nm[t] + scale * diff;
                        }
                    }
                }
            }

            // 3. Per-`at_least_group` supermartingale step weights `(k, mask, u_nm, u_rare)`.
            for &(k, mask) in &pool.goal.at_least_masks {
                if k == 0 || mask == 0 {
                    continue;
                }
                let u_nm = group_step_alpha(&all_actions, k, mask, num_targets);
                let u_rare_raw = group_step_alpha(&rare_actions, k, mask, num_targets);
                let u_rare = if rare_closed {
                    u_rare_raw
                } else {
                    // For any Rare state `s`: `d(s)*u_rare - d(restart)*u_nm <= restart_cost`.
                    // Since `d(s) <= k` and `d(restart) = k - h_r`:
                    // `k * u_rare <= (k - h_r) * u_nm + restart_cost`.
                    let h_r = ((engine.restart_state.target_mask & mask).count_ones() as usize)
                        .min(k);
                    let max_rare =
                        (((k - h_r) as f64) * u_nm + restart_cost) / (k as f64);
                    u_rare_raw.min(max_rare).max(u_nm)
                };
                group_bounds.push((k, mask, u_nm, u_rare));
            }

            // 4. Magic-cap bypass (`h_side_excess`) for `>= 2` same-side required targets.
            // On Normal/Magic items, `Transmute`/`Augment` can never exceed 1P+1S, so a constant
            // `(K - 1) * u_side` potential on Normal/Magic paired with `missing * u_side` on Rare
            // is a valid supermartingale over `no_tm_actions` (ignoring cheap Transmute/Augment!).
            let req_p = req & pool.goal.prefix_target_mask;
            let k_p = req_p.count_ones() as usize;
            if k_p >= 2 {
                let mut u_p = side_excess_alpha(&no_tm_actions_raw, req_p, num_targets);
                if restart_enabled {
                    if engine.restart_state.rarity != ItemRarity::Rare {
                        u_p = u_p.min(restart_cost);
                    } else {
                        let h0 = (engine.restart_state.target_mask & req_p).count_ones() as usize;
                        if h0 > 0 {
                            u_p = u_p.min(restart_cost / (h0 as f64));
                        }
                    }
                }
                if u_p > 0.0 {
                    side_excess_p = Some((k_p, req_p, u_p));
                }
            }
            let req_s = req & pool.goal.suffix_target_mask;
            let k_s = req_s.count_ones() as usize;
            if k_s >= 2 {
                let mut u_s = side_excess_alpha(&no_tm_actions_raw, req_s, num_targets);
                if restart_enabled {
                    if engine.restart_state.rarity != ItemRarity::Rare {
                        u_s = u_s.min(restart_cost);
                    } else {
                        let h0 = (engine.restart_state.target_mask & req_s).count_ones() as usize;
                        if h0 > 0 {
                            u_s = u_s.min(restart_cost / (h0 as f64));
                        }
                    }
                }
                if u_s > 0.0 {
                    side_excess_s = Some((k_s, req_s, u_s));
                }
            }

            // 5. Slot-occupancy credit Lyapunov potential (`slot_lyap_p`, `slot_lyap_s`):
            // Consuming an open Prefix/Suffix slot via Exalt increases `Phi` by `+slot_credit`,
            // lifting Exalt's effective cost from `c_exalt` to `c_exalt + slot_credit` (e.g. +10x)!
            if req_p != 0 {
                slot_lyap_p = compute_slot_credit_lyapunov(
                    pool,
                    engine,
                    AffixSide::Prefix,
                    req_p,
                    num_targets,
                    &lyap_nm,
                    restart_enabled,
                    restart_cost,
                );
            }
            if req_s != 0 {
                slot_lyap_s = compute_slot_credit_lyapunov(
                    pool,
                    engine,
                    AffixSide::Suffix,
                    req_s,
                    num_targets,
                    &lyap_nm,
                    restart_enabled,
                    restart_cost,
                );
            }
        }

        let mut ctx = Self {
            min_all_action_cost,
            min_rare_action_cost,
            restart_enabled,
            restart_state: engine.restart_state,
            restart_cost,
            restart_direct_click_h: 0.0,
            restart_h: 0.0,
            num_targets,
            single_nm,
            single_rare,
            lyap_nm,
            lyap_rare,
            group_bounds,
            side_excess_p,
            side_excess_s,
            slot_lyap_p,
            slot_lyap_s,
        };
        ctx.restart_direct_click_h = ctx.h_click_floor(engine.restart_state, pool, spec);
        ctx.restart_h = ctx.h_direct(engine.restart_state, pool, spec);
        ctx
    }

    #[inline]
    fn h_click_floor(&self, state: CraftState, pool: &ModPool, spec: &CraftSpec) -> f64 {
        if pool.goal.is_goal(&state) {
            return 0.0;
        }
        if state.has_unrevealed_marks() {
            return 1e-5;
        }
        let clicks = min_remaining_clicks(state, pool, spec);
        let unit_cost = if state.rarity == ItemRarity::Rare && spec.game == GameMode::Poe2 {
            self.min_rare_action_cost
        } else {
            self.min_all_action_cost
        };
        clicks as f64 * unit_cost
    }

    #[inline]
    fn h_direct(&self, state: CraftState, pool: &ModPool, spec: &CraftSpec) -> f64 {
        if pool.goal.is_goal(&state) {
            return 0.0;
        }
        // Varric's Reforging Bench costs `1e-5` and can reveal all unrevealed marks simultaneously.
        if state.has_unrevealed_marks() {
            return 1e-5;
        }

        let mut h_click = self.h_click_floor(state, pool, spec);
        if self.restart_enabled && state != self.restart_state {
            h_click = h_click.min(self.restart_cost + self.restart_direct_click_h);
        }

        if spec.game != GameMode::Poe2 || self.num_targets == 0 {
            return h_click.max(0.0);
        }

        let is_rare = state.rarity == ItemRarity::Rare;
        let single = if is_rare {
            &self.single_rare
        } else {
            &self.single_nm
        };
        let lyap = if is_rare {
            &self.lyap_rare
        } else {
            &self.lyap_nm
        };

        let missing_req = pool.goal.required_mask & !state.target_mask;
        let mut h_single_max = 0.0f64;
        let mut h_lyapunov = 0.0f64;

        for t in 0..self.num_targets {
            if (missing_req & (1 << t)) != 0 {
                if single[t] > h_single_max {
                    h_single_max = single[t];
                }
                h_lyapunov += lyap[t];
            }
        }

        for &(k, mask, u_nm, u_rare) in &self.group_bounds {
            let hits = (state.target_mask & mask).count_ones() as usize;
            let deficit = k.saturating_sub(hits);
            if deficit > 0 {
                let u = if is_rare { u_rare } else { u_nm };
                let val = (deficit as f64) * u;
                if val > h_single_max {
                    h_single_max = val;
                }
            }
        }

        let mut h_side_excess = 0.0f64;
        if let Some((k_p, req_p, u_p)) = self.side_excess_p {
            let val = if is_rare {
                let miss_p = (req_p & !state.target_mask).count_ones() as usize;
                (miss_p as f64) * u_p
            } else {
                ((k_p - 1) as f64) * u_p
            };
            if val > h_side_excess {
                h_side_excess = val;
            }
        }
        if let Some((k_s, req_s, u_s)) = self.side_excess_s {
            let val = if is_rare {
                let miss_s = (req_s & !state.target_mask).count_ones() as usize;
                (miss_s as f64) * u_s
            } else {
                ((k_s - 1) as f64) * u_s
            };
            if val > h_side_excess {
                h_side_excess = val;
            }
        }

        let mut h_slot = 0.0f64;
        if let Some((req_p, ref w_p, sc_p, nm_off_p)) = self.slot_lyap_p {
            let val = if is_rare {
                let mut sum = 0.0f64;
                let miss = req_p & !state.target_mask;
                for t in 0..self.num_targets {
                    if (miss & (1 << t)) != 0 {
                        sum += w_p[t];
                    }
                }
                (sum - (state.open_p_for_rare_cap(pool.max_prefixes) as f64) * sc_p).max(0.0)
            } else {
                let mut sum = 0.0f64;
                let miss = req_p & !state.target_mask;
                for t in 0..self.num_targets {
                    if (miss & (1 << t)) != 0 {
                        sum += self.lyap_nm[t];
                    }
                }
                (sum - nm_off_p).max(0.0)
            };
            if val > h_slot {
                h_slot = val;
            }
        }
        if let Some((req_s, ref w_s, sc_s, nm_off_s)) = self.slot_lyap_s {
            let val = if is_rare {
                let mut sum = 0.0f64;
                let miss = req_s & !state.target_mask;
                for t in 0..self.num_targets {
                    if (miss & (1 << t)) != 0 {
                        sum += w_s[t];
                    }
                }
                (sum - (state.open_s_for_rare_cap(pool.max_suffixes) as f64) * sc_s).max(0.0)
            } else {
                let mut sum = 0.0f64;
                let miss = req_s & !state.target_mask;
                for t in 0..self.num_targets {
                    if (miss & (1 << t)) != 0 {
                        sum += self.lyap_nm[t];
                    }
                }
                (sum - nm_off_s).max(0.0)
            };
            if val > h_slot {
                h_slot = val;
            }
        }

        h_click
            .max(h_single_max)
            .max(h_lyapunov)
            .max(h_side_excess)
            .max(h_slot)
            .max(0.0)
    }

    #[inline]
    fn evaluate(&self, state: CraftState, pool: &ModPool, spec: &CraftSpec) -> f64 {
        if pool.goal.is_goal(&state) {
            return 0.0;
        }
        if pool.is_permanently_bricked(&state) {
            if self.restart_enabled && state != self.restart_state {
                return (self.restart_cost + self.restart_h).max(0.0);
            }
            return 0.0;
        }
        if state.has_unrevealed_bone() {
            // Unrevealed bone was already paid for, so revealing at Well of Souls has cost 0
            // and can satisfy at most 1 target on its side. Bound conservatively by crediting
            // the single highest-value missing target on that side as free.
            let side_mask = match state.unrevealed_bone_side() {
                Some(AffixSide::Prefix) => pool.goal.prefix_target_mask,
                Some(AffixSide::Suffix) => pool.goal.suffix_target_mask,
                None => 0,
            };
            let missing_side = side_mask & !state.target_mask;
            let mut best_h = self.h_direct(state, pool, spec);
            for t in 0..pool.goal.targets.len() {
                if (missing_side & (1 << t)) != 0 {
                    let mut credited = state;
                    credited.target_mask |= 1 << t;
                    credited.abyss_mark = 0;
                    let ch = if pool.goal.is_goal(&credited) {
                        0.0
                    } else {
                        self.h_direct(credited, pool, spec)
                    };
                    if ch < best_h {
                        best_h = ch;
                    }
                }
            }
            let mut h = best_h;
            if self.restart_enabled && state != self.restart_state {
                h = h.min(self.restart_cost + self.restart_h);
            }
            return h.max(0.0);
        }
        let mut h = self.h_direct(state, pool, spec);
        if self.restart_enabled && state != self.restart_state {
            h = h.min(self.restart_cost + self.restart_h);
        }
        h.max(0.0)
    }
}

/// Compute `alpha(t) = min_{a: p_max(a,t) > 0} (c_min(a) / p_max(a,t))` (0.0 if no positive action).
fn single_target_alpha(actions: &[ActionBound], t: usize) -> f64 {
    let mut best = f64::INFINITY;
    for a in actions {
        let p = a.p_max[t];
        if p > 0.0 {
            if a.cost <= 0.0 {
                return 0.0;
            }
            let ratio = a.cost / p;
            if ratio < best {
                best = ratio;
            }
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

/// Compute additive Lyapunov weights `w_tilde[t] = gamma * base_w[t]` over `req_mask`
/// so that `sum_{t in req_mask} w_tilde[t] * p_max(a, t) <= c_min(a)` for EVERY action `a`.
fn compute_lyapunov_weights(
    actions: &[ActionBound],
    base_w: &[f64; MAX_TARGETS],
    req_mask: u8,
    num_targets: usize,
) -> [f64; MAX_TARGETS] {
    let mut gamma = 1.0f64;
    for a in actions {
        let mut exp_drop = 0.0f64;
        for t in 0..num_targets {
            if (req_mask & (1 << t)) != 0 {
                exp_drop += base_w[t] * a.p_max[t];
            }
        }
        if exp_drop > 0.0 {
            if a.cost <= 0.0 {
                return [0.0; MAX_TARGETS];
            }
            let ratio = a.cost / exp_drop;
            if ratio < gamma {
                gamma = ratio;
            }
        }
    }
    gamma = gamma.clamp(0.0, 1.0);
    let mut out = [0.0f64; MAX_TARGETS];
    for t in 0..num_targets {
        if (req_mask & (1 << t)) != 0 {
            out[t] = gamma * base_w[t];
        }
    }
    out
}

/// Compute per-deficit step weight `u` for an `at_least_group(k, mask)`:
/// `u = min_{a: denom(a) > 0} (c_min(a) / min(k, sum_{t in mask} p_max(a, t)))`.
fn group_step_alpha(actions: &[ActionBound], k: usize, mask: u8, num_targets: usize) -> f64 {
    let mut best = f64::INFINITY;
    let k_f = k as f64;
    for a in actions {
        let mut sum_p = 0.0f64;
        for t in 0..num_targets {
            if (mask & (1 << t)) != 0 {
                sum_p += a.p_max[t];
            }
        }
        let denom = sum_p.min(k_f);
        if denom > 0.0 {
            if a.cost <= 0.0 {
                return 0.0;
            }
            let ratio = a.cost / denom;
            if ratio < best {
                best = ratio;
            }
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

/// Uniform per-target weight `u_side = min_a (c_min(a) / sum_{t in req_side} p_max(a, t))`
/// over all Rare-producing actions (excluding `Transmute` / `Augment`).
fn side_excess_alpha(actions: &[ActionBound], req_side_mask: u8, num_targets: usize) -> f64 {
    let mut best = f64::INFINITY;
    for a in actions {
        let mut sum_p = 0.0f64;
        for t in 0..num_targets {
            if (req_side_mask & (1 << t)) != 0 {
                sum_p += a.p_max[t];
            }
        }
        if sum_p > 0.0 {
            if a.cost <= 0.0 {
                return 0.0;
            }
            let ratio = a.cost / sum_p;
            if ratio < best {
                best = ratio;
            }
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

/// Conservative single-roll upper-bound hit probability `p1(floor, t)` from `pool.regular_families`
/// matching `ModPool::roll_distribution_with_slots` in ANY reachable state where `t` can roll.
fn regular_pool_p1(pool: &ModPool, orb_floor: u32, num_targets: usize) -> [f64; MAX_TARGETS] {
    let mut p_out = [0.0f64; MAX_TARGETS];
    let min_scale_p = if pool.junk_family_count_p > 0 {
        (pool
            .junk_family_count_p
            .saturating_sub(pool.max_prefixes.saturating_sub(1) as usize) as f64)
            / (pool.junk_family_count_p as f64)
    } else {
        0.0
    };
    let min_scale_s = if pool.junk_family_count_s > 0 {
        (pool
            .junk_family_count_s
            .saturating_sub(pool.max_suffixes.saturating_sub(1) as usize) as f64)
            / (pool.junk_family_count_s as f64)
    } else {
        0.0
    };

    // Total clean non-target, non-conflicting junk weight per side (never blocked by any target!).
    let mut clean_junk_p = 0.0f64;
    let mut clean_junk_s = 0.0f64;
    let mut hit_w = [0.0f64; MAX_TARGETS];
    let mut fam_w = [0.0f64; MAX_TARGETS];

    for fam in &pool.regular_families {
        let eligible = pool.eligible_family_mods(fam, orb_floor);
        if eligible.is_empty() {
            continue;
        }
        if let Some(t_idx) = fam.target_index {
            if t_idx < num_targets {
                let clause = &pool.goal.targets[t_idx].clause;
                for m in eligible {
                    let w = m.weight as f64;
                    fam_w[t_idx] += w;
                    if mod_matches_clause(m, clause) {
                        hit_w[t_idx] += w;
                    }
                }
            }
        } else if fam.conflict_target_mask == 0 {
            let sum_w: f64 = eligible.iter().map(|m| m.weight as f64).sum();
            match fam.side {
                AffixSide::Prefix => clean_junk_p += sum_w,
                AffixSide::Suffix => clean_junk_s += sum_w,
            }
        }
    }

    let min_other_p = clean_junk_p * min_scale_p;
    let min_other_s = clean_junk_s * min_scale_s;

    for t in 0..num_targets {
        if hit_w[t] <= 0.0 {
            continue;
        }
        let min_other = match pool.goal.targets[t].side {
            AffixSide::Prefix => min_other_p,
            AffixSide::Suffix => min_other_s,
        };
        let denom = fam_w[t] + min_other;
        if denom > 0.0 {
            p_out[t] = (hit_w[t] / denom).clamp(0.0, 1.0);
        }
    }
    p_out
}

/// Conservative single-roll upper-bound hit probability for PoE2 `Omen of Catalysing Exaltation`
/// matching `ModPool::roll_distribution_catalysed`.
fn catalysed_pool_p1(
    pool: &ModPool,
    orb_floor: u32,
    catalyst_tags: &[&str],
    weight_mult: f64,
    num_targets: usize,
) -> [f64; MAX_TARGETS] {
    let mut p_out = [0.0f64; MAX_TARGETS];
    let min_scale_p = if pool.junk_family_count_p > 0 {
        (pool
            .junk_family_count_p
            .saturating_sub(pool.max_prefixes.saturating_sub(1) as usize) as f64)
            / (pool.junk_family_count_p as f64)
    } else {
        0.0
    };
    let min_scale_s = if pool.junk_family_count_s > 0 {
        (pool
            .junk_family_count_s
            .saturating_sub(pool.max_suffixes.saturating_sub(1) as usize) as f64)
            / (pool.junk_family_count_s as f64)
    } else {
        0.0
    };

    let mut clean_junk_p = 0.0f64;
    let mut clean_junk_s = 0.0f64;
    let mut hit_w = [0.0f64; MAX_TARGETS];
    let mut fam_w = [0.0f64; MAX_TARGETS];

    for fam in &pool.regular_families {
        let eligible = pool.eligible_family_mods(fam, orb_floor);
        if eligible.is_empty() {
            continue;
        }
        if let Some(t_idx) = fam.target_index {
            if t_idx < num_targets {
                let clause = &pool.goal.targets[t_idx].clause;
                for m in eligible {
                    let matches_cat = m
                        .tags
                        .iter()
                        .any(|tg| catalyst_tags.iter().any(|ct| ct.eq_ignore_ascii_case(tg)));
                    let mult = if matches_cat { weight_mult } else { 1.0 };
                    let w = (m.weight as f64) * mult;
                    fam_w[t_idx] += w;
                    if mod_matches_clause(m, clause) {
                        hit_w[t_idx] += w;
                    }
                }
            }
        } else if fam.conflict_target_mask == 0 {
            let mut sum_w = 0.0f64;
            for m in eligible {
                let matches_cat = m
                    .tags
                    .iter()
                    .any(|tg| catalyst_tags.iter().any(|ct| ct.eq_ignore_ascii_case(tg)));
                let mult = if matches_cat { weight_mult } else { 1.0 };
                sum_w += (m.weight as f64) * mult;
            }
            match fam.side {
                AffixSide::Prefix => clean_junk_p += sum_w,
                AffixSide::Suffix => clean_junk_s += sum_w,
            }
        }
    }

    let min_other_p = clean_junk_p * min_scale_p;
    let min_other_s = clean_junk_s * min_scale_s;

    for t in 0..num_targets {
        if hit_w[t] <= 0.0 {
            continue;
        }
        let min_other = match pool.goal.targets[t].side {
            AffixSide::Prefix => min_other_p,
            AffixSide::Suffix => min_other_s,
        };
        let denom = fam_w[t] + min_other;
        if denom > 0.0 {
            p_out[t] = (hit_w[t] / denom).clamp(0.0, 1.0);
        }
    }
    p_out
}

/// Conservative upper-bound hit probability `p_desec_3(t)` for 3-choice without-replacement
/// PoE2 Well of Souls reveals (`ModPool::reveal_3_distribution_filtered`), accounting for BOTH
/// raw family removal AND the `> 16` family 3-bucket junk collapse.
fn desecration_pool_p3(
    pool: &ModPool,
    orb_floor: u32,
    lich_filter: Option<&str>,
    num_targets: usize,
) -> [f64; MAX_TARGETS] {
    let mut p_out = [0.0f64; MAX_TARGETS];

    for side in [AffixSide::Prefix, AffixSide::Suffix] {
        let mut seen_groups: HashSet<&str> = HashSet::new();
        let mut source_fams: Vec<&ModFamily> = Vec::new();
        if let Some(lich) = lich_filter {
            for f in &pool.desecrated_families {
                if f.side == side
                    && f.mods
                        .iter()
                        .any(|m| m.id.to_ascii_lowercase().contains(lich))
                    && seen_groups.insert(f.group.as_str())
                {
                    source_fams.push(f);
                }
            }
        } else {
            for f in &pool.regular_families {
                if f.side == side {
                    seen_groups.insert(f.group.as_str());
                    source_fams.push(f);
                }
            }
            for f in &pool.desecrated_families {
                if f.side == side && seen_groups.insert(f.group.as_str()) {
                    source_fams.push(f);
                }
            }
        }

        let mut clean_junk_weights: Vec<f64> = Vec::new();
        let mut target_fams: Vec<(usize, f64, f64)> = Vec::new();

        for fam in source_fams {
            let eligible = pool.eligible_family_mods(fam, orb_floor);
            if eligible.is_empty() {
                continue;
            }
            let total_w: f64 = eligible.iter().map(|m| m.weight as f64).sum();
            if total_w <= 0.0 {
                continue;
            }
            if let Some(t_idx) = fam.target_index {
                if t_idx < num_targets {
                    let clause = &pool.goal.targets[t_idx].clause;
                    let hit_w: f64 = eligible
                        .iter()
                        .filter(|m| mod_matches_clause(m, clause))
                        .map(|m| m.weight as f64)
                        .sum();
                    if hit_w > 0.0 {
                        target_fams.push((t_idx, total_w, hit_w));
                    }
                }
            } else if fam.conflict_target_mask == 0 {
                clean_junk_weights.push(total_w);
            }
        }

        clean_junk_weights.sort_by(|a, b| b.total_cmp(a));
        let w_junk: f64 = clean_junk_weights.iter().sum();
        let w_max1 = clean_junk_weights.first().copied().unwrap_or(0.0);
        let w_max2 = clean_junk_weights.get(1).copied().unwrap_or(0.0);

        // Lower bounds on remaining non-target weight after 1 and 2 draws without replacement,
        // holding under both uncollapsed families AND the `> 16`-family 3-bucket junk collapse.
        let rem1 = (w_junk - w_max1).min(w_junk * (2.0 / 3.0)).max(0.0);
        let rem2 = (w_junk - w_max1 - w_max2)
            .min(w_junk / 3.0)
            .min((w_junk - w_max1) * (2.0 / 3.0))
            .max(0.0);

        for (t_idx, w_t, w_hit) in target_fams {
            let tier_hit_prob = (w_hit / w_t).clamp(0.0, 1.0);
            let p_fam_3 = if clean_junk_weights.len() < 3 {
                1.0
            } else {
                let p1 = (w_t / (w_t + w_junk)).clamp(0.0, 1.0);
                let p2 = (w_t / (w_t + rem1)).clamp(0.0, 1.0);
                let p3 = (w_t / (w_t + rem2)).clamp(0.0, 1.0);
                (1.0 - (1.0 - p1) * (1.0 - p2) * (1.0 - p3)).clamp(0.0, 1.0)
            };
            let p_total = (p_fam_3 * tier_hit_prob).clamp(0.0, 1.0);
            if p_total > p_out[t_idx] {
                p_out[t_idx] = p_total;
            }
        }
    }

    p_out
}

/// Conservative upper-bound hit probability for PoE2 1.0.0 Bloodvial Reforging
/// (`ModPool::bloodforged_suffix_distribution`).
fn bloodforged_pool_p1(pool: &ModPool, num_targets: usize) -> [f64; MAX_TARGETS] {
    let mut p_out = [0.0f64; MAX_TARGETS];
    if pool.bloodforged_families.is_empty() {
        return p_out;
    }

    let mut clean_junk = 0.0f64;
    let mut hit_w = [0.0f64; MAX_TARGETS];
    let mut fam_w = [0.0f64; MAX_TARGETS];

    for fam in &pool.bloodforged_families {
        if fam.side != AffixSide::Suffix {
            continue;
        }
        let eligible = pool.eligible_family_mods(fam, BLOODVIAL_ILVL_FLOOR);
        if eligible.is_empty() {
            continue;
        }
        if let Some(t_idx) = fam.target_index {
            if t_idx < num_targets {
                let clause = &pool.goal.targets[t_idx].clause;
                for m in eligible {
                    let w = m.weight as f64;
                    fam_w[t_idx] += w;
                    if mod_matches_clause(m, clause) {
                        hit_w[t_idx] += w;
                    }
                }
            }
        } else if fam.conflict_target_mask == 0 {
            clean_junk += eligible.iter().map(|m| m.weight as f64).sum::<f64>();
        }
    }

    for t in 0..num_targets {
        if hit_w[t] > 0.0 {
            let denom = fam_w[t] + clean_junk;
            if denom > 0.0 {
                p_out[t] = (hit_w[t] / denom).clamp(0.0, 1.0);
            }
        }
    }
    p_out
}

/// Compute a strictly admissible slot-occupancy credit Lyapunov potential for `side`:
/// - Rare states: `Phi(s) = max(0, sum_{t in req_side \ s} w_slot[t] - open_side * sc)`
/// - Normal/Magic states (if reachable via Restart): `Phi(s) = max(0, sum_{t in req_side \ s} lyap_nm[t] - max_side * sc)`
///
/// Consuming an open slot on `side` via Exalt increases `Phi` by `+sc`, lifting Exalt's effective
/// cost from `c_exalt` to `c_exalt + sc` while every slot-opening action (`Annul`, `Chaos`,
/// cross-side `Essence`, `Restart`) enforces `sc <= c_open`.
#[allow(clippy::too_many_arguments)]
fn compute_slot_credit_lyapunov(
    pool: &ModPool,
    engine: &ActionEngine,
    side: AffixSide,
    req_side: u8,
    num_targets: usize,
    lyap_nm: &[f64; MAX_TARGETS],
    restart_enabled: bool,
    restart_cost: f64,
) -> Option<(u8, [f64; MAX_TARGETS], f64, f64)> {
    let spec = &engine.spec;
    let prices = &engine.prices;
    let max_side = match side {
        AffixSide::Prefix => pool.max_prefixes,
        AffixSide::Suffix => pool.max_suffixes,
    } as f64;

    // 1. Maximum admissible open-slot credit `sc` across ALL actions that can increase `open_side` by +1.
    let mut sc = f64::INFINITY;
    let mut cap_sc = |c: f64| {
        if c > 0.0 && c < sc {
            sc = c;
        }
    };
    if spec.has_method(CraftingMethod::Annul) {
        cap_sc(prices.get_or("orb_of_annulment", 0.0));
    }
    for (m, key) in [
        (CraftingMethod::NormalChaos, "chaos_orb"),
        (CraftingMethod::GreaterChaos, "greater_chaos_orb"),
        (CraftingMethod::PerfectChaos, "perfect_chaos_orb"),
    ] {
        if spec.has_method(m) {
            cap_sc(prices.get_or(key, 0.0));
        }
    }
    if !pool.is_tablet && spec.has_method(CraftingMethod::Essence) {
        for ess in &engine.essences {
            if ess.behavior == EssenceBehavior::Poe2PerfectSwap && ess.side != side {
                cap_sc(prices.get_or(&ess.price_key, 0.0));
            }
        }
    }
    if !pool.is_tablet && spec.has_method(CraftingMethod::EssenceOfTheAbyss) {
        let c = prices.get_or(
            "essence_of_the_abyss",
            prices.get_or("Essence of the Abyss", 0.0),
        );
        cap_sc(c);
    }
    if !pool.is_tablet
        && side == AffixSide::Suffix
        && spec.has_method(CraftingMethod::EssenceOfTheBreach)
    {
        let c = prices.get_or(
            "essence_of_the_breach",
            prices.get_or("Essence of the Breach", 0.0),
        );
        cap_sc(c);
    }
    if !pool.is_tablet && spec.has_method(CraftingMethod::Recombinator) {
        let fee = prices.get_or("recombinator_fee", 0.05);
        for d in &engine.donors {
            let c = (d.cost + fee).max(0.0) / max_side.max(1.0);
            if c <= 0.0 {
                return None;
            }
            cap_sc(c);
        }
    }

    let rare_closed = !restart_enabled || engine.restart_state.rarity == ItemRarity::Rare;
    if restart_enabled {
        let r_open = match side {
            AffixSide::Prefix => engine.restart_state.open_p_for_rare_cap(pool.max_prefixes),
            AffixSide::Suffix => engine.restart_state.open_s_for_rare_cap(pool.max_suffixes),
        } as f64;
        if rare_closed && r_open > 0.0 {
            cap_sc(restart_cost / r_open);
        } else if !rare_closed && max_side > 0.0 {
            cap_sc(restart_cost / max_side);
        }
    }

    if !sc.is_finite() || sc <= 0.0 {
        return None;
    }

    // 2. Build Rare action list with Exalt effective costs lifted by `+sc`!
    let (mut rare_actions, _, _) = build_poe2_action_bounds(pool, engine, num_targets);

    // Replace/adjust Exalt effective costs: single Exalt earns `+sc`, GreaterExaltation earns `+sc` per roll!
    // Rebuild cleanly: separate non-Exalt Rare actions, then add Exalt actions with lifted costs.
    let p1_floor0 = regular_pool_p1(pool, 0, num_targets);
    let p1_greater = regular_pool_p1(pool, GREATER_ORB_ILVL_FLOOR, num_targets);
    let p1_perfect = regular_pool_p1(pool, PERFECT_ORB_ILVL_FLOOR, num_targets);
    let ge_enabled = spec.has_method(CraftingMethod::GreaterExaltationOmen);
    let ge_cost = prices.get_or("omen_greater_exaltation", 0.0);
    let homog_enabled = spec.has_method(CraftingMethod::HomogenisingExalt);
    let homog_cost = prices.get_or("omen_homogenising_exaltation", 0.0);
    let cat_enabled =
        spec.has_method(CraftingMethod::CatalysingExaltation) && is_catalysable(&pool.base.tags);
    let cat_omen_cost = prices.get_or("omen_catalysing_exaltation", 0.0);

    // Filter out the raw unlifted Exalt entries by building a dedicated lifted list for `side`.
    rare_actions.clear();
    let exalt_tiers = [
        (CraftingMethod::NormalExalt, "exalted_orb", &p1_floor0, 0u32),
        (
            CraftingMethod::GreaterExalt,
            "greater_exalted_orb",
            &p1_greater,
            GREATER_ORB_ILVL_FLOOR,
        ),
        (
            CraftingMethod::PerfectExalt,
            "perfect_exalted_orb",
            &p1_perfect,
            PERFECT_ORB_ILVL_FLOOR,
        ),
    ];
    for &(method, key, p1, floor) in &exalt_tiers {
        if !spec.has_method(method) {
            continue;
        }
        let base_cost = prices.get_or(key, 0.0);
        if base_cost <= 0.0 {
            continue;
        }
        // Plain Exalt on `side`: consumes 1 open slot -> effective cost `base_cost + sc`.
        rare_actions.push(ActionBound {
            cost: base_cost + sc,
            p_max: *p1,
        });
        if ge_enabled && ge_cost > 0.0 {
            // Double Exalt: each roll landing on `side` consumes 1 slot -> `sum w*p1 <= (base+ge)/2 + sc`.
            rare_actions.push(ActionBound {
                cost: 0.5 * (base_cost + ge_cost) + sc,
                p_max: *p1,
            });
        }
        if homog_enabled && homog_cost > 0.0 {
            let mut ph = [0.0f64; MAX_TARGETS];
            for t in 0..num_targets {
                if p1[t] > 0.0 {
                    ph[t] = 1.0;
                }
            }
            rare_actions.push(ActionBound {
                cost: base_cost + homog_cost + sc,
                p_max: ph,
            });
        }
        if cat_enabled && cat_omen_cost > 0.0 {
            let is_breach_ring = pool.base.name.to_ascii_lowercase().contains("breach ring");
            let is_jewel = pool.base.tags.iter().any(|t| t == "jewel");
            let qual_pct = if is_breach_ring { 40.0 } else { 20.0 };
            let weight_mult = 1.0 + 0.15 * qual_pct;
            for &(cat_name, cat_key, cat_tags) in POE2_CATALYSTS {
                let unit_cat = catalyst_unit_price(prices, cat_name, cat_key, is_jewel);
                if unit_cat <= 0.0 {
                    continue;
                }
                let p_cat = catalysed_pool_p1(pool, floor, cat_tags, weight_mult, num_targets);
                rare_actions.push(ActionBound {
                    cost: base_cost + cat_omen_cost + qual_pct * unit_cat + sc,
                    p_max: p_cat,
                });
                if ge_enabled && ge_cost > 0.0 {
                    rare_actions.push(ActionBound {
                        cost: 0.5 * (base_cost + cat_omen_cost + ge_cost + qual_pct * unit_cat) + sc,
                        p_max: p_cat,
                    });
                }
            }
        }
    }

    // Add all non-Exalt Rare actions (no `+sc` credit because they don't necessarily decrease `open_side`).
    let (all_rare_raw, _, _) = build_poe2_action_bounds(pool, engine, num_targets);
    // Re-add non-Exalt actions cleanly: Chaos, Forgemarks, Bloodvials, Sanguar, Flux, Desecration, Perfect Essence, Breach, Recomb
    // (Skip Exalt entries by building directly via helper, or simply push non-Exalt actions below.)
    let _ = all_rare_raw;
    for &(method, key, p1) in &[
        (CraftingMethod::NormalChaos, "chaos_orb", &p1_floor0),
        (
            CraftingMethod::GreaterChaos,
            "greater_chaos_orb",
            &p1_greater,
        ),
        (
            CraftingMethod::PerfectChaos,
            "perfect_chaos_orb",
            &p1_perfect,
        ),
    ] {
        if spec.has_method(method) {
            let c = prices.get_or(key, 0.0);
            if c > 0.0 {
                rare_actions.push(ActionBound {
                    cost: c,
                    p_max: *p1,
                });
            }
        }
    }
    push_non_exalt_non_chaos_rare_bounds(pool, engine, num_targets, &p1_floor0, &p1_greater, &p1_perfect, &mut rare_actions);

    let mut base_w = [0.0f64; MAX_TARGETS];
    for t in 0..num_targets {
        if (req_side & (1 << t)) != 0 {
            base_w[t] = single_target_alpha(&rare_actions, t);
        }
    }
    let mut w_slot = compute_lyapunov_weights(&rare_actions, &base_w, req_side, num_targets);

    // 3. Enforce `RestartFromBase` supermartingale condition:
    //    `Phi(s) - Phi(restart_state) <= restart_cost` for ALL Rare states `s`.
    let nm_off = max_side * sc;
    if restart_enabled {
        if rare_closed {
            // `restart_state` is Rare: max drop is `sum_{t in req_side & restart} w_slot[t] + r_open * sc <= restart_cost`.
            let r_open = match side {
                AffixSide::Prefix => engine.restart_state.open_p_for_rare_cap(pool.max_prefixes),
                AffixSide::Suffix => engine.restart_state.open_s_for_rare_cap(pool.max_suffixes),
            } as f64;
            let restart_hit_mask = req_side & engine.restart_state.target_mask;
            let mut hit_sum = 0.0f64;
            for t in 0..num_targets {
                if (restart_hit_mask & (1 << t)) != 0 {
                    hit_sum += w_slot[t];
                }
            }
            let budget_for_hits = (restart_cost - r_open * sc).max(0.0);
            if hit_sum > budget_for_hits && hit_sum > 0.0 {
                let scale = budget_for_hits / hit_sum;
                for t in 0..num_targets {
                    if (restart_hit_mask & (1 << t)) != 0 {
                        w_slot[t] *= scale;
                    }
                }
            }
        } else {
            // `restart_state` is Normal/Magic with `Phi_nm(restart) = (sum_{t in req_side \ restart} lyap_nm[t] - nm_off).max(0)`.
            // Keep `w_slot[t] >= lyap_nm[t]` (so Normal/Magic -> Rare never drops extra potential)
            // AND `sum_{t in req_side} w_slot[t] - Phi_nm(restart) <= restart_cost`.
            let mut phi_nm_restart = 0.0f64;
            let miss_r = req_side & !engine.restart_state.target_mask;
            for t in 0..num_targets {
                if (miss_r & (1 << t)) != 0 {
                    phi_nm_restart += lyap_nm[t];
                }
            }
            phi_nm_restart = (phi_nm_restart - nm_off).max(0.0);

            let mut sum_nm_all = 0.0f64;
            let mut excess = 0.0f64;
            for t in 0..num_targets {
                if (req_side & (1 << t)) != 0 {
                    sum_nm_all += lyap_nm[t];
                    excess += (w_slot[t] - lyap_nm[t]).max(0.0);
                }
            }
            let max_rare_sum = phi_nm_restart + restart_cost;
            if sum_nm_all > max_rare_sum {
                return None;
            }
            let headroom = (max_rare_sum - sum_nm_all).max(0.0);
            let scale = if excess > 0.0 {
                (headroom / excess).clamp(0.0, 1.0)
            } else {
                0.0
            };
            for t in 0..num_targets {
                if (req_side & (1 << t)) != 0 {
                    let diff = (w_slot[t] - lyap_nm[t]).max(0.0);
                    w_slot[t] = lyap_nm[t] + scale * diff;
                }
            }
        }
    }

    Some((req_side, w_slot, sc, nm_off))
}

/// Push all PoE2 Rare action bounds EXCEPT Exalt and Chaos (shared by `build_poe2_action_bounds`
/// and `compute_slot_credit_lyapunov`).
fn push_non_exalt_non_chaos_rare_bounds(
    pool: &ModPool,
    engine: &ActionEngine,
    num_targets: usize,
    p1_floor0: &[f64; MAX_TARGETS],
    p1_greater: &[f64; MAX_TARGETS],
    p1_perfect: &[f64; MAX_TARGETS],
    rare_actions: &mut Vec<ActionBound>,
) {
    let spec = &engine.spec;
    let prices = &engine.prices;
    if pool.is_tablet {
        return;
    }

    // Forgemarks
    if spec.has_method(CraftingMethod::Forgemark) && pool.ilvl <= 64 {
        let slot_key = forgemark_price_key(&pool.base.tags, 1);
        let c = prices.get_or(slot_key, prices.get_or("forgemark", 0.0));
        if c > 0.0 {
            rare_actions.push(ActionBound {
                cost: c,
                p_max: *p1_floor0,
            });
        }
    }
    if spec.has_method(CraftingMethod::GreaterForgemark) {
        let slot_key = forgemark_price_key(&pool.base.tags, 2);
        let c = prices.get_or(
            slot_key,
            if slot_key == "incurable_hide" {
                prices.get_or("refined_hide", prices.get_or("greater_forgemark", 0.0))
            } else {
                prices.get_or("greater_forgemark", 0.0)
            },
        );
        if c > 0.0 {
            rare_actions.push(ActionBound {
                cost: c,
                p_max: *p1_greater,
            });
        }
    }
    if spec.has_method(CraftingMethod::PerfectForgemark) {
        let slot_key = forgemark_price_key(&pool.base.tags, 3);
        let c = prices.get_or(slot_key, prices.get_or("perfect_forgemark", 0.0));
        if c > 0.0 {
            rare_actions.push(ActionBound {
                cost: c,
                p_max: *p1_perfect,
            });
        }
    }

    // BloodvialReforge
    if spec.has_method(CraftingMethod::BloodvialReforge) {
        let (_, vkey) = bloodvial_for_base(&pool.base.tags);
        let c = prices.get_or(vkey, prices.get_or("bloodvial", 0.0));
        if c > 0.0 {
            let p_bf = bloodforged_pool_p1(pool, num_targets);
            rare_actions.push(ActionBound {
                cost: c,
                p_max: p_bf,
            });
        }
    }

    // UpgradingForgemark (Sanguar)
    if spec.has_method(CraftingMethod::UpgradingForgemark) {
        let (_, skey) = sanguar_for_base(&pool.base.tags);
        let scost = prices.get_or(skey, 0.0);
        if scost > 0.0 {
            for t in 0..num_targets {
                let target = &pool.goal.targets[t];
                if pool.ilvl < target.lowest_satisfying_ilvl {
                    continue;
                }
                let mut one_below_w = 0.0f64;
                let mut all_sub_w = 0.0f64;
                for fam in &pool.regular_families {
                    if fam.target_index == Some(t) {
                        for m in &fam.mods {
                            if m.weight > 0
                                && !m.is_essence_only
                                && m.required_level <= pool.ilvl
                                && m.tier > target.tier_max
                            {
                                all_sub_w += m.weight as f64;
                                if m.tier == target.tier_max + 1 {
                                    one_below_w += m.weight as f64;
                                }
                            }
                        }
                    }
                }
                if one_below_w > 0.0 && all_sub_w > 0.0 {
                    let mut pm = [0.0f64; MAX_TARGETS];
                    pm[t] = (one_below_w / all_sub_w).clamp(0.0, 1.0);
                    rare_actions.push(ActionBound {
                        cost: scost,
                        p_max: pm,
                    });
                }
            }
        }
    }

    // ResistanceFlux
    if spec.has_method(CraftingMethod::ResistanceFlux) {
        let flux_specs = [
            ("FireResistance", "blazing_flux"),
            ("ColdResistance", "chilling_flux"),
            ("LightningResistance", "crackling_flux"),
            ("ChaosResistance", "void_flux"),
        ];
        for &(dest_group, price_key) in &flux_specs {
            let c = prices.get_or(price_key, 0.0);
            if c <= 0.0 {
                continue;
            }
            if let Some((t_idx, _)) = pool
                .goal
                .targets
                .iter()
                .enumerate()
                .find(|(_, tg)| tg.group == dest_group && tg.side == AffixSide::Suffix)
                && t_idx < num_targets
            {
                let mut pm = [0.0f64; MAX_TARGETS];
                pm[t_idx] = 1.0;
                rare_actions.push(ActionBound {
                    cost: c,
                    p_max: pm,
                });
            }
        }
    }

    // Desecration & AncientDesecration (+ Abyssal Echoes, Lich Omens, Abyss Mark floor)
    let echo_enabled = spec.has_method(CraftingMethod::OmenOfAbyssalEchoes);
    let echo_cost = prices.get_or("omen_of_abyssal_echoes", 0.0);
    let lich_enabled = spec.has_method(CraftingMethod::LichDesecrationOmens)
        && is_weapon_or_jewellery(&pool.base.tags);
    let abyss_mark_enabled = spec.has_method(CraftingMethod::EssenceOfTheAbyss);

    let mut bone_tiers: Vec<(f64, u32)> = Vec::new();
    if spec.has_method(CraftingMethod::Desecration) {
        let slot_key = preserved_bone_price_key(&pool.base.tags);
        let c = prices.get_or(slot_key, prices.get_or("abyssal_bone", 0.0));
        if c > 0.0 {
            bone_tiers.push((c, 0));
            if abyss_mark_enabled {
                bone_tiers.push((c, ANCIENT_BONE_ILVL_FLOOR));
            }
        }
    }
    if spec.has_method(CraftingMethod::AncientDesecration) {
        let slot_key = ancient_bone_price_key(&pool.base.tags);
        let c = prices.get_or(slot_key, prices.get_or("ancient_bone", 0.0));
        if c > 0.0 {
            bone_tiers.push((c, ANCIENT_BONE_ILVL_FLOOR));
        }
    }

    for (bone_cost, bone_floor) in bone_tiers {
        let p3 = desecration_pool_p3(pool, bone_floor, None, num_targets);
        rare_actions.push(ActionBound {
            cost: bone_cost,
            p_max: p3,
        });
        if echo_enabled && echo_cost > 0.0 {
            let mut p6 = [0.0f64; MAX_TARGETS];
            for t in 0..num_targets {
                p6[t] = (1.0 - (1.0 - p3[t]).powi(2)).clamp(0.0, 1.0);
            }
            rare_actions.push(ActionBound {
                cost: bone_cost + echo_cost,
                p_max: p6,
            });
        }
        if lich_enabled {
            for (lich_tag, omen_key) in [
                ("amanamu", "omen_of_the_liege"),
                ("kurgal", "omen_of_the_blackblooded"),
                ("ulaman", "omen_of_the_sovereign"),
            ] {
                let l_cost = prices.get_or(omen_key, 0.0);
                if l_cost <= 0.0 {
                    continue;
                }
                let pl3 = desecration_pool_p3(pool, bone_floor, Some(lich_tag), num_targets);
                rare_actions.push(ActionBound {
                    cost: bone_cost + l_cost,
                    p_max: pl3,
                });
                if echo_enabled && echo_cost > 0.0 {
                    let mut pl6 = [0.0f64; MAX_TARGETS];
                    for t in 0..num_targets {
                        pl6[t] = (1.0 - (1.0 - pl3[t]).powi(2)).clamp(0.0, 1.0);
                    }
                    rare_actions.push(ActionBound {
                        cost: bone_cost + l_cost + echo_cost,
                        p_max: pl6,
                    });
                }
            }
        }
    }

    // PoE2 Perfect/Corrupted Essences
    if spec.has_method(CraftingMethod::Essence) {
        for ess in &engine.essences {
            if ess.behavior != EssenceBehavior::Poe2PerfectSwap {
                continue;
            }
            let c = prices.get_or(&ess.price_key, 0.0);
            if c <= 0.0 {
                continue;
            }
            if let Some(t_idx) = ess.target_index
                && (t_idx as usize) < num_targets
            {
                let mut pm = [0.0f64; MAX_TARGETS];
                pm[t_idx as usize] = 1.0;
                rare_actions.push(ActionBound {
                    cost: c,
                    p_max: pm,
                });
            }
        }
    }

    // Essence of the Breach (`LocalMaximumQuality`)
    if spec.has_method(CraftingMethod::EssenceOfTheBreach) {
        let br_cost = prices.get_or(
            "essence_of_the_breach",
            prices.get_or("Essence of the Breach", 0.0),
        );
        if br_cost > 0.0
            && let Some(t_idx) = pool
                .goal
                .targets
                .iter()
                .position(|t| t.group == "LocalMaximumQuality")
            && t_idx < num_targets
        {
            let mut pm = [0.0f64; MAX_TARGETS];
            pm[t_idx] = 1.0;
            rare_actions.push(ActionBound {
                cost: br_cost,
                p_max: pm,
            });
        }
    }

    // Legacy Recombinator
    if spec.has_method(CraftingMethod::Recombinator) {
        let fee = prices.get_or("recombinator_fee", 0.05);
        for donor in &engine.donors {
            if donor.target_index < num_targets {
                let mut pm = [0.0f64; MAX_TARGETS];
                pm[donor.target_index] = 1.0;
                rare_actions.push(ActionBound {
                    cost: (donor.cost + fee).max(0.0),
                    p_max: pm,
                });
            }
        }
    }
}

/// Build conservative `(rare_actions, no_tm_actions, all_actions)` bound lists for PoE2.
fn build_poe2_action_bounds(
    pool: &ModPool,
    engine: &ActionEngine,
    num_targets: usize,
) -> (Vec<ActionBound>, Vec<ActionBound>, Vec<ActionBound>) {
    let spec = &engine.spec;
    let prices = &engine.prices;

    let p1_floor0 = regular_pool_p1(pool, 0, num_targets);
    let p1_greater = regular_pool_p1(pool, GREATER_ORB_ILVL_FLOOR, num_targets);
    let p1_perfect = regular_pool_p1(pool, PERFECT_ORB_ILVL_FLOOR, num_targets);

    let mut rare_actions: Vec<ActionBound> = Vec::new();

    // 1. Exalt tiers (+ GreaterExaltationOmen, HomogenisingExalt, CatalysingExaltation)
    let exalt_tiers = [
        (CraftingMethod::NormalExalt, "exalted_orb", &p1_floor0, 0u32),
        (
            CraftingMethod::GreaterExalt,
            "greater_exalted_orb",
            &p1_greater,
            GREATER_ORB_ILVL_FLOOR,
        ),
        (
            CraftingMethod::PerfectExalt,
            "perfect_exalted_orb",
            &p1_perfect,
            PERFECT_ORB_ILVL_FLOOR,
        ),
    ];
    let ge_enabled = spec.has_method(CraftingMethod::GreaterExaltationOmen);
    let ge_cost = prices.get_or("omen_greater_exaltation", 0.0);
    let homog_enabled = spec.has_method(CraftingMethod::HomogenisingExalt);
    let homog_cost = prices.get_or("omen_homogenising_exaltation", 0.0);
    let cat_enabled =
        spec.has_method(CraftingMethod::CatalysingExaltation) && is_catalysable(&pool.base.tags);
    let cat_omen_cost = prices.get_or("omen_catalysing_exaltation", 0.0);

    for &(method, key, p1, floor) in &exalt_tiers {
        if !spec.has_method(method) {
            continue;
        }
        let base_cost = prices.get_or(key, 0.0);
        if base_cost <= 0.0 {
            continue;
        }
        rare_actions.push(ActionBound {
            cost: base_cost,
            p_max: *p1,
        });
        if ge_enabled && ge_cost > 0.0 {
            let mut p2 = [0.0f64; MAX_TARGETS];
            for t in 0..num_targets {
                p2[t] = (1.0 - (1.0 - p1[t]).powi(2)).clamp(0.0, 1.0);
            }
            rare_actions.push(ActionBound {
                cost: base_cost + ge_cost,
                p_max: p2,
            });
        }
        if homog_enabled && homog_cost > 0.0 {
            let mut ph = [0.0f64; MAX_TARGETS];
            for t in 0..num_targets {
                if p1[t] > 0.0 {
                    ph[t] = 1.0;
                }
            }
            rare_actions.push(ActionBound {
                cost: base_cost + homog_cost,
                p_max: ph,
            });
        }
        if cat_enabled && cat_omen_cost > 0.0 {
            let is_breach_ring = pool.base.name.to_ascii_lowercase().contains("breach ring");
            let is_jewel = pool.base.tags.iter().any(|t| t == "jewel");
            let qual_pct = if is_breach_ring { 40.0 } else { 20.0 };
            let weight_mult = 1.0 + 0.15 * qual_pct;
            for &(cat_name, cat_key, cat_tags) in POE2_CATALYSTS {
                let unit_cat = catalyst_unit_price(prices, cat_name, cat_key, is_jewel);
                if unit_cat <= 0.0 {
                    continue;
                }
                let p_cat = catalysed_pool_p1(pool, floor, cat_tags, weight_mult, num_targets);
                rare_actions.push(ActionBound {
                    cost: base_cost + cat_omen_cost + qual_pct * unit_cat,
                    p_max: p_cat,
                });
                if ge_enabled && ge_cost > 0.0 {
                    let mut p2_cat = [0.0f64; MAX_TARGETS];
                    for t in 0..num_targets {
                        p2_cat[t] = (1.0 - (1.0 - p_cat[t]).powi(2)).clamp(0.0, 1.0);
                    }
                    rare_actions.push(ActionBound {
                        cost: base_cost + cat_omen_cost + ge_cost + qual_pct * unit_cat,
                        p_max: p2_cat,
                    });
                }
            }
        }
    }

    // 2. Chaos tiers (Whittling / Erasure only increase cost, never exceed single-roll `p1`)
    let chaos_tiers = [
        (CraftingMethod::NormalChaos, "chaos_orb", &p1_floor0),
        (
            CraftingMethod::GreaterChaos,
            "greater_chaos_orb",
            &p1_greater,
        ),
        (
            CraftingMethod::PerfectChaos,
            "perfect_chaos_orb",
            &p1_perfect,
        ),
    ];
    for &(method, key, p1) in &chaos_tiers {
        if !spec.has_method(method) {
            continue;
        }
        let base_cost = prices.get_or(key, 0.0);
        if base_cost > 0.0 {
            rare_actions.push(ActionBound {
                cost: base_cost,
                p_max: *p1,
            });
        }
    }

    // 3. PoE2 1.0.0 Forgemarks, Bloodvials, Sanguar Upgrades, Resistance Fluxes, Desecration, etc.
    push_non_exalt_non_chaos_rare_bounds(
        pool,
        engine,
        num_targets,
        &p1_floor0,
        &p1_greater,
        &p1_perfect,
        &mut rare_actions,
    );

    // 4. `no_tm_actions` = `rare_actions` + Rare-producing Normal/Magic actions (Regal, Alchemy, Magic Essence)
    let mut no_tm_actions = rare_actions.clone();

    let regal_tiers = [
        (CraftingMethod::Regal, "regal_orb", &p1_floor0),
        (
            CraftingMethod::GreaterRegal,
            "greater_regal_orb",
            &p1_greater,
        ),
        (
            CraftingMethod::PerfectRegal,
            "perfect_regal_orb",
            &p1_perfect,
        ),
    ];
    let homog_coro = spec.has_method(CraftingMethod::HomogenisingCoronation);
    let homog_coro_cost = prices.get_or("omen_homogenising_coronation", 0.0);

    for &(method, key, p1) in &regal_tiers {
        if !spec.has_method(method) {
            continue;
        }
        let c = prices.get_or(key, 0.0);
        if c <= 0.0 {
            continue;
        }
        no_tm_actions.push(ActionBound {
            cost: c,
            p_max: *p1,
        });
        if homog_coro && homog_coro_cost > 0.0 {
            let mut ph = [0.0f64; MAX_TARGETS];
            for t in 0..num_targets {
                if p1[t] > 0.0 {
                    ph[t] = 1.0;
                }
            }
            no_tm_actions.push(ActionBound {
                cost: c + homog_coro_cost,
                p_max: ph,
            });
        }
    }

    if spec.has_method(CraftingMethod::Alchemy) {
        let c = prices.get_or("orb_of_alchemy", 0.0);
        if c > 0.0 {
            let mut p_alch = [0.0f64; MAX_TARGETS];
            for t in 0..num_targets {
                let max_rolls = match pool.goal.targets[t].side {
                    AffixSide::Prefix => pool.max_prefixes.min(4) as i32,
                    AffixSide::Suffix => pool.max_suffixes.min(4) as i32,
                };
                p_alch[t] = (1.0 - (1.0 - p1_floor0[t]).powi(max_rolls)).clamp(0.0, 1.0);
            }
            no_tm_actions.push(ActionBound {
                cost: c,
                p_max: p_alch,
            });
        }
    }

    if !pool.is_tablet && spec.has_method(CraftingMethod::Essence) {
        for ess in &engine.essences {
            if ess.behavior != EssenceBehavior::Poe2MagicUpgrade {
                continue;
            }
            let c = prices.get_or(&ess.price_key, 0.0);
            if c <= 0.0 {
                continue;
            }
            if let Some(t_idx) = ess.target_index
                && (t_idx as usize) < num_targets
            {
                let mut pm = [0.0f64; MAX_TARGETS];
                pm[t_idx as usize] = 1.0;
                no_tm_actions.push(ActionBound {
                    cost: c,
                    p_max: pm,
                });
            }
        }
    }

    // 5. `all_actions` = `no_tm_actions` + Transmute / Augment tiers
    let mut all_actions = no_tm_actions.clone();
    let trans_tiers = [
        (
            CraftingMethod::TransmuteAugment,
            "orb_of_transmutation",
            "orb_of_augmentation",
            0u32,
        ),
        (
            CraftingMethod::GreaterTransmuteAugment,
            "greater_transmutation_orb",
            "greater_augmentation_orb",
            GREATER_TRANSMUTE_ILVL_FLOOR,
        ),
        (
            CraftingMethod::PerfectTransmuteAugment,
            "perfect_transmutation_orb",
            "perfect_augmentation_orb",
            PERFECT_TRANSMUTE_ILVL_FLOOR,
        ),
    ];
    for (method, t_key, a_key, floor) in trans_tiers {
        if !spec.has_method(method) {
            continue;
        }
        let tc = prices.get_or(t_key, 0.0);
        let ac = prices.get_or(a_key, 0.0);
        let c = match (tc > 0.0, ac > 0.0) {
            (true, true) => tc.min(ac),
            (true, false) => tc,
            (false, true) => ac,
            (false, false) => 0.0,
        };
        if c <= 0.0 {
            continue;
        }
        let p_tm = if floor == 0 {
            p1_floor0
        } else {
            regular_pool_p1(pool, floor, num_targets)
        };
        all_actions.push(ActionBound {
            cost: c,
            p_max: p_tm,
        });
    }

    (rare_actions, no_tm_actions, all_actions)
}

/// Minimum number of distinct target modifiers still required to satisfy `pool.goal` from `state`.
#[inline]
fn remaining_target_mods(state: &CraftState, pool: &ModPool) -> usize {
    let required_missing = (pool.goal.required_mask & !state.target_mask).count_ones() as usize;
    if pool.goal.at_least_masks.is_empty() {
        return required_missing;
    }

    // Check whether `required_mask` and all `at_least_masks` are pairwise disjoint.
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

/// Strictly admissible lower bound on the number of crafting clicks required to reach a goal
/// from `state` (ignoring `RestartFromBase`, which is bounded separately in `admissible_heuristic`).
pub fn min_remaining_clicks(state: CraftState, pool: &ModPool, spec: &CraftSpec) -> usize {
    if pool.goal.is_goal(&state) {
        return 0;
    }
    if spec.game == GameMode::Poe1 || state.has_unrevealed_marks() {
        return 1;
    }
    let needed_mods = remaining_target_mods(&state, pool);
    if needed_mods == 0 {
        return 1;
    }
    let max_mods_per_click =
        if state.rarity != ItemRarity::Rare && spec.has_method(CraftingMethod::Alchemy) {
            4
        } else if spec.has_method(CraftingMethod::GreaterExaltationOmen) {
            2
        } else {
            1
        };
    needed_mods.div_ceil(max_mods_per_click).max(1)
}

/// Reusable precomputed strictly admissible heuristic evaluator (`0.0 <= h(s) <= V*(s)`).
///
/// Construct once per `(ModPool, ActionEngine)` solve for O(1) heuristic lookups across states.
#[derive(Debug, Clone)]
pub struct AdmissibleHeuristic(HeuristicContext);

impl AdmissibleHeuristic {
    pub fn new(pool: &ModPool, engine: &ActionEngine) -> Self {
        Self(HeuristicContext::new(pool, engine))
    }

    #[inline]
    pub fn evaluate(&self, state: CraftState, pool: &ModPool, spec: &CraftSpec) -> f64 {
        self.0.evaluate(state, pool, spec)
    }
}

/// Strict admissible lower-bound heuristic `0.0 <= h(s) <= V*(s)`.
///
/// Combines the click-floor bound with a probability-aware Lyapunov supermartingale lower bound
/// for PoE2 (safe click-floor for PoE1), never overestimating optimal expected cost `V*(s)`.
pub fn admissible_heuristic(state: CraftState, pool: &ModPool, engine: &ActionEngine) -> f64 {
    if pool.goal.is_goal(&state) {
        return 0.0;
    }
    let ctx = HeuristicContext::new(pool, engine);
    ctx.evaluate(state, pool, &engine.spec)
}

/// Expansion ordering priority for unexpanded fringe states inside the current greedy envelope.
///
/// Strictly for choosing WHICH fringe state to expand next (higher reach probability and closer
/// to goal first); NEVER assigned as `V[s]`.
#[inline]
pub fn expansion_priority(state: CraftState, reach_prob: f64, pool: &ModPool) -> f64 {
    let missing = remaining_target_mods(&state, pool);
    // Balance near-goal progress against reach probability: strongly favor high-progress
    // finishing trunks (missing=1, p~1e-3) without starving the main craft trunk for ultra-rare
    // 1e-6 side branches.
    let progress_tier = 10.0_f64.powi(-(missing as i32));
    let frac_bonus = 1.0 + 0.25 * (state.fractured.target_mask.count_ones() as f64);
    progress_tier * reach_prob.max(1e-12).powf(0.45) * frac_bonus
}

/// Safely apply `guidance.allow_action`, preserving all raw actions if filtering would drop
/// every action (or drop every non-reset action when non-reset actions existed).
fn filter_guided_actions(
    state: CraftState,
    raw_actions: Vec<CraftAction>,
    guidance: Option<&LaoStarGuidance<'_>>,
) -> Vec<CraftAction> {
    let Some(pred) = guidance.and_then(|g| g.allow_action) else {
        return raw_actions;
    };
    let had_non_reset = raw_actions.iter().any(|a| !a.is_reset);
    let mut flags: SmallVec<[bool; 32]> = SmallVec::with_capacity(raw_actions.len());
    let mut kept_any = false;
    let mut kept_non_reset = false;
    for act in &raw_actions {
        let ok = pred(state, act);
        flags.push(ok);
        if ok {
            kept_any = true;
            if !act.is_reset {
                kept_non_reset = true;
            }
        }
    }
    if !kept_any || (had_non_reset && !kept_non_reset) {
        return raw_actions;
    }
    raw_actions
        .into_iter()
        .zip(flags)
        .filter_map(|(act, ok)| ok.then_some(act))
        .collect()
}

/// Expand legal actions from `state`, applying optional `transform_actions` (with non-empty and
/// non-reset safety fallback) followed by optional `guidance.allow_action`.
fn expand_guided_actions(
    pool: &ModPool,
    engine: &ActionEngine,
    state: CraftState,
    guidance: Option<&LaoStarGuidance<'_>>,
    transform_actions: Option<&dyn Fn(CraftState, Vec<CraftAction>) -> Vec<CraftAction>>,
) -> Vec<CraftAction> {
    let mut raw_actions = engine.actions_from(pool, state);
    if let Some(tf) = transform_actions
        && !raw_actions.is_empty()
    {
        let had_non_reset = raw_actions.iter().any(|a| !a.is_reset);
        let transformed = tf(state, raw_actions);
        let has_non_reset = transformed.iter().any(|a| !a.is_reset);
        if transformed.is_empty() || (had_non_reset && !has_non_reset) {
            raw_actions = engine.actions_from(pool, state);
        } else {
            raw_actions = transformed;
        }
    }
    filter_guided_actions(state, raw_actions, guidance)
}

/// Solve the Stochastic Shortest Path crafting MDP via Heuristic-Steered LAO*.
///
/// Expands only states reachable under promising greedy policies while maintaining exact
/// admissible Lyapunov lower bounds on all unexpanded fringe states. Uses Tarjan-SCC Policy
/// Iteration for fast cyclic backups, adaptive batching, and strict budget-respecting boundary
/// closure (`result.graph.num_states() <= max_states` whenever capped), verifying the final
/// closed `MdpGraph` with `solve_policy_iteration`.
pub fn solve_lao_star(
    pool: &ModPool,
    engine: &ActionEngine,
    start_state: CraftState,
    max_states: Option<usize>,
) -> Result<LaoStarResult> {
    solve_lao_star_with_guidance(pool, engine, start_state, max_states, None)
}

/// Solve the Stochastic Shortest Path crafting MDP via Heuristic-Steered LAO* with optional
/// action-filtering and coarse-value priority guidance.
pub fn solve_lao_star_with_guidance(
    pool: &ModPool,
    engine: &ActionEngine,
    start_state: CraftState,
    max_states: Option<usize>,
    guidance: Option<&LaoStarGuidance<'_>>,
) -> Result<LaoStarResult> {
    solve_lao_star_steered(pool, engine, start_state, max_states, guidance, None)
}

/// Solve the Stochastic Shortest Path crafting MDP via Heuristic-Steered LAO* with optional
/// guidance AND an optional per-state action ranking/pruning transform (`transform_actions`).
pub fn solve_lao_star_steered(
    pool: &ModPool,
    engine: &ActionEngine,
    start_state: CraftState,
    max_states: Option<usize>,
    guidance: Option<&LaoStarGuidance<'_>>,
    transform_actions: Option<&dyn Fn(CraftState, Vec<CraftAction>) -> Vec<CraftAction>>,
) -> Result<LaoStarResult> {
    let h_ctx = HeuristicContext::new(pool, engine);
    let limit = max_states.unwrap_or(usize::MAX);
    if limit == 0 {
        return Err(anyhow!("max_states must be at least 1"));
    }

    // Reserve small headroom inside `limit` for boundary closure when capped so `G_pi`'s
    // optimal actions are never silently dropped AND `closed_graph.num_states() <= limit` ALWAYS.
    let boundary_reserve = if limit < usize::MAX && limit >= 500 {
        (limit / 10).min(200)
    } else if limit < usize::MAX && limit >= 20 {
        (limit / 10).max(1)
    } else {
        0
    };
    let expand_budget = limit.saturating_sub(boundary_reserve);

    let mut states: Vec<CraftState> = Vec::new();
    let mut state_to_id: FxHashMap<CraftState, usize> = FxHashMap::default();
    let mut is_goal: Vec<bool> = Vec::new();
    let mut actions: Vec<Vec<IndexedAction>> = Vec::new();
    let mut expanded: Vec<bool> = Vec::new();
    let mut values: Vec<f64> = Vec::new();
    let mut policy: Vec<Option<usize>> = Vec::new();
    let mut canonical_goal_id: Option<usize> = None;
    let mut goal_count = 0usize;
    let mut expanded_non_goal_count = 0usize;

    let intern = |s: CraftState,
                  states: &mut Vec<CraftState>,
                  state_to_id: &mut FxHashMap<CraftState, usize>,
                  is_goal: &mut Vec<bool>,
                  actions: &mut Vec<Vec<IndexedAction>>,
                  expanded: &mut Vec<bool>,
                  values: &mut Vec<f64>,
                  policy: &mut Vec<Option<usize>>,
                  canonical_goal_id: &mut Option<usize>,
                  goal_count: &mut usize|
     -> usize {
        if let Some(&id) = state_to_id.get(&s) {
            return id;
        }
        let g = pool.goal.is_goal(&s);
        if g {
            if let Some(gid) = *canonical_goal_id {
                state_to_id.insert(s, gid);
                return gid;
            }
            let id = states.len();
            states.push(s);
            state_to_id.insert(s, id);
            is_goal.push(true);
            actions.push(Vec::new());
            expanded.push(false);
            values.push(0.0);
            policy.push(None);
            *canonical_goal_id = Some(id);
            *goal_count = 1;
            return id;
        }
        let id = states.len();
        states.push(s);
        state_to_id.insert(s, id);
        is_goal.push(false);
        actions.push(Vec::new());
        expanded.push(false);
        values.push(h_ctx.evaluate(s, pool, &engine.spec));
        policy.push(None);
        id
    };

    let start_id = intern(
        start_state,
        &mut states,
        &mut state_to_id,
        &mut is_goal,
        &mut actions,
        &mut expanded,
        &mut values,
        &mut policy,
        &mut canonical_goal_id,
        &mut goal_count,
    );
    let _restart_id = intern(
        engine.restart_state,
        &mut states,
        &mut state_to_id,
        &mut is_goal,
        &mut actions,
        &mut expanded,
        &mut values,
        &mut policy,
        &mut canonical_goal_id,
        &mut goal_count,
    );

    if is_goal[start_id] {
        let closed_graph = build_closed_graph(
            start_id,
            &states,
            &state_to_id,
            &is_goal,
            &actions,
            &vec![true; states.len()],
        );
        let solution = solve_policy_iteration(&closed_graph)?;
        return Ok(LaoStarResult {
            graph: closed_graph,
            solution,
            expanded_states: 0,
            discovered_states: states.len(),
            envelope_states: 1,
            outer_iterations: 0,
            hit_state_cap: false,
        });
    }

    let mut outer_iterations = 0usize;
    let mut hit_state_cap = false;

    loop {
        crate::solver::cancel::check_cancelled()?;
        outer_iterations += 1;

        let (envelope, mut fringe) =
            trace_envelope(start_id, &expanded, &is_goal, &actions, &policy, &values);

        if !fringe.is_empty() {
            let current_closed = expanded_non_goal_count + goal_count;
            // Only dip into `boundary_reserve` when the remaining fringe is genuinely tiny (`<= 32`)
            // and fits inside `limit`, so wide-fringe capped runs preserve their full reserve!
            let effective_cap =
                if fringe.len() <= 32 && current_closed.saturating_add(fringe.len()) <= limit {
                    limit
                } else {
                    expand_budget
                };
            let remaining_budget = effective_cap.saturating_sub(current_closed);
            if remaining_budget == 0 {
                hit_state_cap = true;
                break;
            }

            // Order fringe by expansion priority (highest reach_prob + closest to goal first),
            // optionally sharpened by a smooth, bounded coarse value factor around the fringe median.
            if let Some(vc_fn) = guidance.and_then(|g| g.coarse_value) {
                let mut vc_vals: Vec<Option<f64>> = Vec::with_capacity(fringe.len());
                let mut finite_vcs: Vec<f64> = Vec::with_capacity(fringe.len());
                for &(sid, _) in &fringe {
                    let v = vc_fn(states[sid]).filter(|v| v.is_finite() && *v >= 0.0);
                    if let Some(val) = v {
                        finite_vcs.push(val);
                    }
                    vc_vals.push(v);
                }
                let v_ref = if finite_vcs.is_empty() {
                    0.0
                } else {
                    finite_vcs.sort_by(f64::total_cmp);
                    let mid = finite_vcs.len() / 2;
                    if finite_vcs.len() % 2 == 1 {
                        finite_vcs[mid]
                    } else {
                        0.5 * (finite_vcs[mid - 1] + finite_vcs[mid])
                    }
                };
                let mut scored: Vec<(usize, f64, f64)> = fringe
                    .iter()
                    .zip(vc_vals)
                    .map(|(&(sid, prob), vc)| {
                        let base = expansion_priority(states[sid], prob, pool);
                        let factor = match vc {
                            Some(v_c) => ((1.0 + v_ref) / (1.0 + v_c)).sqrt().clamp(0.5, 4.0),
                            None => 1.0,
                        };
                        (sid, prob, base * factor)
                    })
                    .collect();
                scored.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
                for (dst, (sid, prob, _)) in fringe.iter_mut().zip(scored) {
                    *dst = (sid, prob);
                }
            } else {
                fringe.sort_by(|&(id_a, prob_a), &(id_b, prob_b)| {
                    let pa = expansion_priority(states[id_a], prob_a, pool);
                    let pb = expansion_priority(states[id_b], prob_b, pool);
                    pb.total_cmp(&pa).then_with(|| id_a.cmp(&id_b))
                });
            }

            // Adaptive batch sizing: surgical early (`32`), fast on large graphs (`up to 256`).
            let batch_size = (expanded_non_goal_count / 6).clamp(32, 256);
            let take_n = batch_size.min(remaining_budget).min(fringe.len());
            let mut newly_expanded: Vec<usize> = Vec::with_capacity(take_n);

            for (step_idx, &(sid, _)) in fringe.iter().take(take_n).enumerate() {
                if (step_idx & 15) == 0 {
                    crate::solver::cancel::check_cancelled()?;
                }
                if expanded[sid] || is_goal[sid] {
                    continue;
                }
                if expanded_non_goal_count + goal_count >= effective_cap {
                    break;
                }
                let raw_actions = expand_guided_actions(
                    pool,
                    engine,
                    states[sid],
                    guidance,
                    transform_actions,
                );
                let mut indexed = Vec::with_capacity(raw_actions.len());
                for act in raw_actions {
                    let transition = match act.kind {
                        TransitionKind::Standard(vec) => {
                            let mut mapped: Vec<(usize, f64)> = Vec::with_capacity(vec.len());
                            for (ns, p) in vec {
                                let nid = intern(
                                    ns,
                                    &mut states,
                                    &mut state_to_id,
                                    &mut is_goal,
                                    &mut actions,
                                    &mut expanded,
                                    &mut values,
                                    &mut policy,
                                    &mut canonical_goal_id,
                                    &mut goal_count,
                                );
                                if let Some(entry) = mapped.iter_mut().find(|(id, _)| *id == nid) {
                                    entry.1 += p;
                                } else {
                                    mapped.push((nid, p));
                                }
                            }
                            IndexedTransition::Standard(mapped)
                        }
                        TransitionKind::ChoiceReveal(draws) => {
                            let mut mapped = Vec::with_capacity(draws.len());
                            for (p, opts) in draws {
                                let mut ids: SmallVec<[usize; 3]> = SmallVec::new();
                                for ns in opts {
                                    let nid = intern(
                                        ns,
                                        &mut states,
                                        &mut state_to_id,
                                        &mut is_goal,
                                        &mut actions,
                                        &mut expanded,
                                        &mut values,
                                        &mut policy,
                                        &mut canonical_goal_id,
                                        &mut goal_count,
                                    );
                                    if !ids.contains(&nid) {
                                        ids.push(nid);
                                    }
                                }
                                if !ids.is_empty() {
                                    mapped.push((p, ids));
                                }
                            }
                            IndexedTransition::ChoiceReveal(mapped)
                        }
                        TransitionKind::ChoiceRevealWithReroll(draws) => {
                            let mut mapped = Vec::with_capacity(draws.len());
                            for (p, opts) in draws {
                                let mut ids: SmallVec<[usize; 3]> = SmallVec::new();
                                for ns in opts {
                                    let nid = intern(
                                        ns,
                                        &mut states,
                                        &mut state_to_id,
                                        &mut is_goal,
                                        &mut actions,
                                        &mut expanded,
                                        &mut values,
                                        &mut policy,
                                        &mut canonical_goal_id,
                                        &mut goal_count,
                                    );
                                    if !ids.contains(&nid) {
                                        ids.push(nid);
                                    }
                                }
                                if !ids.is_empty() {
                                    mapped.push((p, ids));
                                }
                            }
                            IndexedTransition::ChoiceRevealWithReroll(mapped)
                        }
                    };
                    indexed.push(IndexedAction {
                        name: act.name,
                        cost: act.cost,
                        transition,
                        is_reset: act.is_reset,
                    });
                }
                actions[sid] = indexed;
                expanded[sid] = true;
                expanded_non_goal_count += 1;
                newly_expanded.push(sid);
            }

            if newly_expanded.is_empty() {
                hit_state_cap = true;
                break;
            }

            // Build `Z = envelope U newly_expanded` and solve `M_Z` to exact optimality,
            // preserving the global admissibility invariant `values[u] <= V*(u)` for every `u`.
            let mut subset: Vec<usize> = Vec::with_capacity(envelope.len() + newly_expanded.len());
            let mut seen = vec![false; states.len()];
            for &s in envelope.iter().chain(newly_expanded.iter()) {
                if !seen[s] && expanded[s] && !is_goal[s] {
                    seen[s] = true;
                    subset.push(s);
                }
            }
            solve_pi_on_subset(&subset, &actions, &mut values, &mut policy)?;

            if expanded[start_id] && policy[start_id].is_none() {
                return Err(anyhow!(
                    "goal is unreachable from the starting state under the enabled crafting methods"
                ));
            }
        } else {
            // Greedy envelope `G_pi` currently has NO unexpanded fringe states!
            let res_env = solve_pi_on_subset(&envelope, &actions, &mut values, &mut policy)?;

            let (post_env, post_fringe) =
                trace_envelope(start_id, &expanded, &is_goal, &actions, &policy, &values);

            let mut in_prev = vec![false; states.len()];
            for &s in &envelope {
                in_prev[s] = true;
            }
            let stayed_within_env = post_env.iter().all(|&s| in_prev[s]);

            if post_fringe.is_empty() && stayed_within_env && res_env <= 1e-7 {
                // Proved exact optimality on the closed envelope `G_pi`!
                break;
            }
            if !post_fringe.is_empty() {
                continue;
            }

            // `post_fringe` is empty, but `G_pi` wandered into previously-expanded states `E \ envelope`.
            // Solve exact Policy Iteration over ALL expanded states `E` in one shot!
            let all_expanded: Vec<usize> = (0..states.len())
                .filter(|&s| expanded[s] && !is_goal[s])
                .collect();
            let res_all = solve_pi_on_subset(&all_expanded, &actions, &mut values, &mut policy)?;

            let (_, final_fringe) =
                trace_envelope(start_id, &expanded, &is_goal, &actions, &policy, &values);
            if final_fringe.is_empty() {
                if res_all <= 1e-5 {
                    break;
                }
                return Err(anyhow!(
                    "LAO* failed to reach Bellman optimality on closed envelope (residual = {res_all:.3e})"
                ));
            }
        }
    }

    // Finalize: build clean closed `MdpGraph` strictly respecting `closed_graph.num_states() <= limit`.
    let mut keep: Vec<bool> = (0..states.len())
        .map(|s| expanded[s] || is_goal[s])
        .collect();

    // Ensure `keep` itself never exceeds `limit` (e.g., if a final batch discovered extra goals).
    let mut kept_count = keep.iter().filter(|&&k| k).count();
    if kept_count > limit {
        // Prefer keeping expanded states and goals referenced by expanded states; trim unreferenced
        // goals first if needed to strictly respect `limit`.
        let mut ref_goal = vec![false; states.len()];
        for s in 0..states.len() {
            if !expanded[s] {
                continue;
            }
            for act in &actions[s] {
                match &act.transition {
                    IndexedTransition::Standard(edges) => {
                        for &(nid, p) in edges {
                            if p > 0.0 && is_goal[nid] {
                                ref_goal[nid] = true;
                            }
                        }
                    }
                    IndexedTransition::ChoiceReveal(draws)
                    | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                        for (p, opts) in draws {
                            if *p > 0.0 {
                                for &nid in opts {
                                    if is_goal[nid] {
                                        ref_goal[nid] = true;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        for s in (0..states.len()).rev() {
            if kept_count <= limit {
                break;
            }
            if keep[s] && is_goal[s] && !ref_goal[s] && s != start_id {
                keep[s] = false;
                kept_count -= 1;
            }
        }
        for s in (0..states.len()).rev() {
            if kept_count <= limit {
                break;
            }
            if keep[s] && !is_goal[s] && s != start_id && states[s] != engine.restart_state {
                keep[s] = false;
                kept_count -= 1;
            }
        }
    }

    // Proactive budget-respecting boundary closure whenever `hit_state_cap == true`:
    // Close the highest-reach-probability greedy actions of `G_pi` (starting from `start_id`!)
    // within `remaining_slots = limit - kept_count`, giving each added boundary state ONLY its
    // already-in-set actions (such as `RestartFromBase` or goal-hitting actions).
    if hit_state_cap && kept_count < limit {
        let mut remaining_slots = limit - kept_count;
        let (env_ordered, mut boundary_fringe) =
            trace_envelope(start_id, &expanded, &is_goal, &actions, &policy, &values);

        let mut added_boundary: Vec<usize> = Vec::new();

        // Pass 1: Complete entire greedy actions of `G_pi` states in descending reach_prob order
        // (so `start_id` and the high-probability trunk never silently drop their optimal action!).
        for &s in &env_ordered {
            if remaining_slots == 0 {
                break;
            }
            let Some(ai) = policy[s] else {
                continue;
            };
            let missing = missing_children_for_action(&actions[s][ai], &keep);
            if missing.is_empty() {
                continue;
            }
            if missing.len() <= remaining_slots {
                for fid in missing {
                    if !keep[fid] {
                        keep[fid] = true;
                        remaining_slots -= 1;
                        added_boundary.push(fid);
                    }
                }
            }
        }

        // Pass 2: Use any remaining slots for the highest-reach-prob fringe states.
        if remaining_slots > 0 && !boundary_fringe.is_empty() {
            boundary_fringe.sort_by(|&(id_a, pa), &(id_b, pb)| {
                pb.total_cmp(&pa).then_with(|| id_a.cmp(&id_b))
            });
            for &(fid, _) in &boundary_fringe {
                if remaining_slots == 0 {
                    break;
                }
                if !keep[fid] {
                    keep[fid] = true;
                    remaining_slots -= 1;
                    added_boundary.push(fid);
                }
            }
        }

        // Populate ONLY already-in-set transitions (e.g. `RestartFromBase`, goal hits) for added boundary states.
        let lookup_kept = |ns: &CraftState,
                           state_to_id: &FxHashMap<CraftState, usize>,
                           canonical_goal_id: Option<usize>,
                           keep: &[bool]|
         -> Option<usize> {
            if let Some(&nid) = state_to_id.get(ns)
                && keep[nid]
            {
                return Some(nid);
            }
            if pool.goal.is_goal(ns)
                && let Some(gid) = canonical_goal_id
                && keep[gid]
            {
                return Some(gid);
            }
            None
        };
        for fid in added_boundary {
            let raw_actions = expand_guided_actions(
                pool,
                engine,
                states[fid],
                guidance,
                transform_actions,
            );
            let mut indexed = Vec::new();
            for act in raw_actions {
                let transition = match act.kind {
                    TransitionKind::Standard(vec) => {
                        let mut mapped: Vec<(usize, f64)> = Vec::with_capacity(vec.len());
                        let mut ok = true;
                        for (ns, p) in vec {
                            if let Some(nid) = lookup_kept(&ns, &state_to_id, canonical_goal_id, &keep)
                            {
                                if let Some(entry) = mapped.iter_mut().find(|(id, _)| *id == nid) {
                                    entry.1 += p;
                                } else {
                                    mapped.push((nid, p));
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if !ok {
                            continue;
                        }
                        IndexedTransition::Standard(mapped)
                    }
                    TransitionKind::ChoiceReveal(draws) => {
                        let mut mapped = Vec::with_capacity(draws.len());
                        let mut ok = true;
                        for (p, opts) in draws {
                            if p <= 0.0 {
                                continue;
                            }
                            let mut ids: SmallVec<[usize; 3]> = SmallVec::new();
                            for ns in opts {
                                if let Some(nid) =
                                    lookup_kept(&ns, &state_to_id, canonical_goal_id, &keep)
                                    && !ids.contains(&nid)
                                {
                                    ids.push(nid);
                                }
                            }
                            if ids.is_empty() {
                                ok = false;
                                break;
                            }
                            mapped.push((p, ids));
                        }
                        if !ok {
                            continue;
                        }
                        IndexedTransition::ChoiceReveal(mapped)
                    }
                    TransitionKind::ChoiceRevealWithReroll(draws) => {
                        let mut mapped = Vec::with_capacity(draws.len());
                        let mut ok = true;
                        for (p, opts) in draws {
                            if p <= 0.0 {
                                continue;
                            }
                            let mut ids: SmallVec<[usize; 3]> = SmallVec::new();
                            for ns in opts {
                                if let Some(nid) =
                                    lookup_kept(&ns, &state_to_id, canonical_goal_id, &keep)
                                    && !ids.contains(&nid)
                                {
                                    ids.push(nid);
                                }
                            }
                            if ids.is_empty() {
                                ok = false;
                                break;
                            }
                            mapped.push((p, ids));
                        }
                        if !ok {
                            continue;
                        }
                        IndexedTransition::ChoiceRevealWithReroll(mapped)
                    }
                };
                indexed.push(IndexedAction {
                    name: act.name,
                    cost: act.cost,
                    transition,
                    is_reset: act.is_reset,
                });
            }
            actions[fid] = indexed;
        }
    }

    let closed_graph =
        build_closed_graph(start_id, &states, &state_to_id, &is_goal, &actions, &keep);
    let solution = solve_policy_iteration(&closed_graph)?;
    let envelope_states = count_closed_envelope(&closed_graph, &solution);

    Ok(LaoStarResult {
        graph: closed_graph,
        solution,
        expanded_states: expanded_non_goal_count,
        discovered_states: states.len(),
        envelope_states,
        outer_iterations,
        hit_state_cap,
    })
}

/// Return the distinct unkept (`!keep[nid]`) child IDs required to keep `act` intact in `closed_graph`.
fn missing_children_for_action(act: &IndexedAction, keep: &[bool]) -> Vec<usize> {
    let mut missing = Vec::new();
    match &act.transition {
        IndexedTransition::Standard(edges) => {
            for &(nid, p) in edges {
                if p > 0.0 && !keep[nid] && !missing.contains(&nid) {
                    missing.push(nid);
                }
            }
        }
        IndexedTransition::ChoiceReveal(draws)
        | IndexedTransition::ChoiceRevealWithReroll(draws) => {
            for (p, opts) in draws {
                if *p <= 0.0 {
                    continue;
                }
                // Only need at least 1 kept option per draw!
                if !opts.iter().any(|&nid| keep[nid])
                    && let Some(&first) = opts.first()
                    && !missing.contains(&first)
                {
                    missing.push(first);
                }
            }
        }
    }
    missing
}

/// Build a dense, closed `MdpGraph` restricted to states with `keep[s] == true`.
///
/// For `Standard` actions, requires every successor to be in `keep`.
/// For `ChoiceReveal` / `ChoiceRevealWithReroll`, retains the remapped options in `keep`
/// and keeps the action iff every draw retains at least one valid option (so optimal choices
/// are never dropped even if worse unchosen alternatives were never expanded).
fn build_closed_graph(
    orig_start_id: usize,
    states: &[CraftState],
    orig_state_to_id: &FxHashMap<CraftState, usize>,
    is_goal: &[bool],
    actions: &[Vec<IndexedAction>],
    keep: &[bool],
) -> MdpGraph {
    let n = states.len();
    let mut remap: Vec<Option<usize>> = vec![None; n];
    let mut out_states: Vec<CraftState> = Vec::new();
    let mut out_state_to_id: FxHashMap<CraftState, usize> = FxHashMap::default();
    let mut out_is_goal: Vec<bool> = Vec::new();

    for s in 0..n {
        if keep[s] {
            let nid = out_states.len();
            remap[s] = Some(nid);
            out_states.push(states[s]);
            out_state_to_id.insert(states[s], nid);
            out_is_goal.push(is_goal[s]);
        }
    }
    // Preserve lookup aliases for any collapsed goal states in `out_state_to_id`.
    for (&st, &old_id) in orig_state_to_id {
        if let Some(new_id) = remap[old_id] {
            out_state_to_id.entry(st).or_insert(new_id);
        }
    }

    let mut out_actions: Vec<Vec<IndexedAction>> = vec![Vec::new(); out_states.len()];
    for s in 0..n {
        let Some(new_s) = remap[s] else {
            continue;
        };
        if is_goal[s] {
            continue;
        }
        let mut filtered = Vec::with_capacity(actions[s].len());
        for act in &actions[s] {
            let transition = match &act.transition {
                IndexedTransition::Standard(edges) => {
                    let mut mapped = Vec::with_capacity(edges.len());
                    let mut complete = true;
                    for &(tgt, p) in edges {
                        if let Some(new_tgt) = remap[tgt] {
                            mapped.push((new_tgt, p));
                        } else {
                            complete = false;
                            break;
                        }
                    }
                    if !complete {
                        continue;
                    }
                    IndexedTransition::Standard(mapped)
                }
                IndexedTransition::ChoiceReveal(draws) => {
                    let mut mapped = Vec::with_capacity(draws.len());
                    let mut complete = true;
                    for (p, opts) in draws {
                        if *p <= 0.0 {
                            continue;
                        }
                        let mut ids: SmallVec<[usize; 3]> = SmallVec::new();
                        for &tgt in opts {
                            if let Some(new_tgt) = remap[tgt]
                                && !ids.contains(&new_tgt)
                            {
                                ids.push(new_tgt);
                            }
                        }
                        if ids.is_empty() {
                            complete = false;
                            break;
                        }
                        mapped.push((*p, ids));
                    }
                    if !complete {
                        continue;
                    }
                    IndexedTransition::ChoiceReveal(mapped)
                }
                IndexedTransition::ChoiceRevealWithReroll(draws) => {
                    let mut mapped = Vec::with_capacity(draws.len());
                    let mut complete = true;
                    for (p, opts) in draws {
                        if *p <= 0.0 {
                            continue;
                        }
                        let mut ids: SmallVec<[usize; 3]> = SmallVec::new();
                        for &tgt in opts {
                            if let Some(new_tgt) = remap[tgt]
                                && !ids.contains(&new_tgt)
                            {
                                ids.push(new_tgt);
                            }
                        }
                        if ids.is_empty() {
                            complete = false;
                            break;
                        }
                        mapped.push((*p, ids));
                    }
                    if !complete {
                        continue;
                    }
                    IndexedTransition::ChoiceRevealWithReroll(mapped)
                }
            };
            filtered.push(IndexedAction {
                name: act.name.clone(),
                cost: act.cost,
                transition,
                is_reset: act.is_reset,
            });
        }
        out_actions[new_s] = filtered;
    }

    MdpGraph {
        states: out_states,
        state_to_id: out_state_to_id,
        is_goal: out_is_goal,
        actions: out_actions,
        start_id: remap[orig_start_id].expect("start_id must be kept in closed graph"),
    }
}

/// Count states reachable from `graph.start_id` under the final optimal policy.
fn count_closed_envelope(graph: &MdpGraph, sol: &PolicySolution) -> usize {
    let n = graph.num_states();
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();
    visited[graph.start_id] = true;
    queue.push_back(graph.start_id);
    let mut count = 0usize;

    while let Some(s) = queue.pop_front() {
        count += 1;
        if graph.is_goal[s] {
            continue;
        }
        if let Some(ai) = sol.policy[s] {
            let edges = linearize_action(&graph.actions[s][ai], &sol.values);
            for (nid, p) in edges {
                if p > 0.0 && !visited[nid] {
                    visited[nid] = true;
                    queue.push_back(nid);
                }
            }
        }
    }
    count
}

#[derive(Debug, Clone, Copy)]
struct HeapItem {
    prob: f64,
    id: usize,
}

impl PartialEq for HeapItem {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id && self.prob.to_bits() == other.prob.to_bits()
    }
}

impl Eq for HeapItem {}

impl PartialOrd for HeapItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapItem {
    fn cmp(&self, other: &Self) -> Ordering {
        self.prob
            .total_cmp(&other.prob)
            .then_with(|| other.id.cmp(&self.id))
    }
}

/// Trace the current greedy policy envelope `G_pi` reachable from `start_id` in descending
/// approximate reach-probability order.
///
/// Returns `(envelope, fringe)` where:
/// - `envelope` contains all expanded non-goal states reachable under `policy` (highest prob first)
/// - `fringe` contains `(state_id, approx_reach_prob)` for all unexpanded non-goal states
///   reachable under `policy`.
fn trace_envelope(
    start_id: usize,
    expanded: &[bool],
    is_goal: &[bool],
    actions: &[Vec<IndexedAction>],
    policy: &[Option<usize>],
    values: &[f64],
) -> (Vec<usize>, Vec<(usize, f64)>) {
    if is_goal[start_id] {
        return (Vec::new(), Vec::new());
    }
    if !expanded[start_id] {
        return (Vec::new(), vec![(start_id, 1.0)]);
    }

    let n = expanded.len();
    let mut mass = vec![0.0f64; n];
    let mut popped = vec![false; n];
    let mut heap = BinaryHeap::new();

    mass[start_id] = 1.0;
    heap.push(HeapItem {
        prob: 1.0,
        id: start_id,
    });

    let mut envelope = Vec::new();
    let mut fringe_ids = Vec::new();
    let mut in_fringe = vec![false; n];

    while let Some(HeapItem { id: s, .. }) = heap.pop() {
        if popped[s] {
            continue;
        }
        popped[s] = true;

        if is_goal[s] {
            continue;
        }
        if !expanded[s] {
            if !in_fringe[s] {
                in_fringe[s] = true;
                fringe_ids.push(s);
            }
            continue;
        }

        envelope.push(s);
        let Some(ai) = policy[s] else {
            continue;
        };
        let edges = linearize_action(&actions[s][ai], values);
        let mut p_self = 0.0f64;
        for &(nid, p) in &edges {
            if nid == s {
                p_self += p;
            }
        }
        let scale = (1.0 - p_self).max(1e-9);
        let cur_m = mass[s];

        for &(nid, p) in &edges {
            if p <= 0.0 || nid == s || is_goal[nid] {
                continue;
            }
            let contrib = cur_m * (p / scale);
            let new_m = (mass[nid] + contrib).min(1.0);
            let first_visit = mass[nid] == 0.0;
            mass[nid] = new_m;
            if !expanded[nid] {
                if !in_fringe[nid] {
                    in_fringe[nid] = true;
                    fringe_ids.push(nid);
                }
            } else if !popped[nid] && (first_visit || contrib > 1e-12) {
                heap.push(HeapItem {
                    prob: new_m,
                    id: nid,
                });
            }
        }
    }

    let fringe: Vec<(usize, f64)> = fringe_ids.into_iter().map(|id| (id, mass[id])).collect();
    (envelope, fringe)
}

/// Exact Howard Policy Iteration over an expanded subset `subset`, treating all states outside
/// `subset` with finite `values[u]` (goals, unexpanded fringe states pinned at `h`, and
/// already-expanded states outside `subset`) as fixed terminal boundary sinks.
///
/// Preserves the global admissibility invariant `values[s] <= V*(s)` for all `s`.
fn solve_pi_on_subset(
    subset: &[usize],
    actions: &[Vec<IndexedAction>],
    values: &mut [f64],
    policy: &mut [Option<usize>],
) -> Result<f64> {
    let m = subset.len();
    if m == 0 {
        return Ok(0.0);
    }

    let mut local_id: FxHashMap<usize, usize> =
        FxHashMap::with_capacity_and_hasher(m, Default::default());
    for (i, &g) in subset.iter().enumerate() {
        local_id.insert(g, i);
    }

    // Step 1: Identify which states in `subset` can safely reach a finite external sink.
    let mut rev_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); m];
    let mut can_reach_sink = vec![false; m];
    let mut q = VecDeque::new();

    for (i, &s) in subset.iter().enumerate() {
        let mut touches_ext_sink = false;
        for (ai, act) in actions[s].iter().enumerate() {
            match &act.transition {
                IndexedTransition::Standard(edges) => {
                    for &(nid, p) in edges {
                        if p <= 0.0 {
                            continue;
                        }
                        if let Some(&j) = local_id.get(&nid) {
                            rev_adj[j].push((i, ai));
                        } else if values[nid].is_finite() {
                            touches_ext_sink = true;
                        }
                    }
                }
                IndexedTransition::ChoiceReveal(draws)
                | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                    for (p, opts) in draws {
                        if *p <= 0.0 {
                            continue;
                        }
                        for &nid in opts {
                            if let Some(&j) = local_id.get(&nid) {
                                rev_adj[j].push((i, ai));
                            } else if values[nid].is_finite() {
                                touches_ext_sink = true;
                            }
                        }
                    }
                }
            }
        }
        if touches_ext_sink {
            can_reach_sink[i] = true;
            q.push_back(i);
        }
    }

    while let Some(u) = q.pop_front() {
        for &(pred, _) in &rev_adj[u] {
            if !can_reach_sink[pred] {
                can_reach_sink[pred] = true;
                q.push_back(pred);
            }
        }
    }

    let node_can_reach = |nid: usize, can_reach: &[bool], vals: &[f64]| -> bool {
        if let Some(&j) = local_id.get(&nid) {
            can_reach[j]
        } else {
            vals[nid].is_finite()
        }
    };
    loop {
        let mut changed = false;
        for i in 0..m {
            if !can_reach_sink[i] {
                continue;
            }
            let s = subset[i];
            let has_safe = actions[s].iter().any(|act| match &act.transition {
                IndexedTransition::Standard(edges) => edges
                    .iter()
                    .all(|&(nid, p)| p <= 0.0 || node_can_reach(nid, &can_reach_sink, values)),
                IndexedTransition::ChoiceReveal(draws)
                | IndexedTransition::ChoiceRevealWithReroll(draws) => draws.iter().all(|(p, opts)| {
                    *p <= 0.0
                        || opts
                            .iter()
                            .any(|&nid| node_can_reach(nid, &can_reach_sink, values))
                }),
            });
            if !has_safe {
                can_reach_sink[i] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let mut solvable_count = 0usize;
    for i in 0..m {
        if !can_reach_sink[i] {
            values[subset[i]] = f64::INFINITY;
            policy[subset[i]] = None;
        } else {
            solvable_count += 1;
            if !values[subset[i]].is_finite() {
                values[subset[i]] = 0.0;
            }
        }
    }
    if solvable_count == 0 {
        return Ok(0.0);
    }

    // Step 2: Build a guaranteed-PROPER initial policy on `subset` (warm-starting from `policy`).
    let mut proper = vec![false; m];
    let mut pol_rev_adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    q.clear();

    for i in 0..m {
        if !can_reach_sink[i] {
            continue;
        }
        let s = subset[i];
        let Some(ai) = policy[s] else {
            continue;
        };
        if ai >= actions[s].len() {
            policy[s] = None;
            continue;
        }
        let edges = linearize_action(&actions[s][ai], values);
        let mut all_safe = true;
        let mut hits_ext_sink = false;
        for &(nid, p) in &edges {
            if p <= 0.0 {
                continue;
            }
            if let Some(&j) = local_id.get(&nid) {
                if !can_reach_sink[j] {
                    all_safe = false;
                    break;
                }
            } else if values[nid].is_finite() {
                hits_ext_sink = true;
            } else {
                all_safe = false;
                break;
            }
        }
        if !all_safe {
            policy[s] = None;
            continue;
        }
        if hits_ext_sink {
            proper[i] = true;
            q.push_back(i);
        } else {
            for &(nid, p) in &edges {
                if p > 0.0
                    && let Some(&j) = local_id.get(&nid)
                    && j != i
                {
                    pol_rev_adj[j].push(i);
                }
            }
        }
    }

    while let Some(u) = q.pop_front() {
        for &pred in &pol_rev_adj[u] {
            if !proper[pred] {
                proper[pred] = true;
                q.push_back(pred);
            }
        }
    }

    // Phase 2: Repair any remaining solvable states via backward BFS over all safe actions.
    let mut bfs_dist = vec![usize::MAX; m];
    q.clear();
    for i in 0..m {
        if proper[i] {
            bfs_dist[i] = 0;
            q.push_back(i);
        }
    }

    for i in 0..m {
        if !can_reach_sink[i] || proper[i] {
            continue;
        }
        let s = subset[i];
        let mut best_ai = None;
        let mut best_q = f64::INFINITY;
        for (ai, act) in actions[s].iter().enumerate() {
            let (all_safe, hits_ext) = match &act.transition {
                IndexedTransition::Standard(edges) => {
                    let safe = edges
                        .iter()
                        .all(|&(nid, p)| p <= 0.0 || node_can_reach(nid, &can_reach_sink, values));
                    let ext = edges.iter().any(|&(nid, p)| {
                        p > 0.0 && !local_id.contains_key(&nid) && values[nid].is_finite()
                    });
                    (safe, ext)
                }
                IndexedTransition::ChoiceReveal(draws)
                | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                    let safe = draws.iter().all(|(p, opts)| {
                        *p <= 0.0
                            || opts
                                .iter()
                                .any(|&nid| node_can_reach(nid, &can_reach_sink, values))
                    });
                    let ext = draws.iter().any(|(p, opts)| {
                        *p > 0.0
                            && opts.iter().any(|&nid| {
                                !local_id.contains_key(&nid) && values[nid].is_finite()
                            })
                    });
                    (safe, ext)
                }
            };
            if all_safe && hits_ext {
                let qv = evaluate_q(act, values);
                if best_ai.is_none() || qv < best_q {
                    best_q = qv;
                    best_ai = Some(ai);
                }
            }
        }
        if let Some(ai) = best_ai {
            proper[i] = true;
            bfs_dist[i] = 1;
            policy[s] = Some(ai);
            q.push_back(i);
        }
    }

    while let Some(u) = q.pop_front() {
        let next_d = bfs_dist[u].saturating_add(1);
        for &(pred, ai) in &rev_adj[u] {
            if proper[pred] || !can_reach_sink[pred] {
                continue;
            }
            let act = &actions[subset[pred]][ai];
            let all_safe = match &act.transition {
                IndexedTransition::Standard(edges) => edges
                    .iter()
                    .all(|&(nid, p)| p <= 0.0 || node_can_reach(nid, &can_reach_sink, values)),
                IndexedTransition::ChoiceReveal(draws)
                | IndexedTransition::ChoiceRevealWithReroll(draws) => draws.iter().all(|(p, opts)| {
                    *p <= 0.0
                        || opts
                            .iter()
                            .any(|&nid| node_can_reach(nid, &can_reach_sink, values))
                }),
            };
            if all_safe {
                proper[pred] = true;
                bfs_dist[pred] = next_d;
                policy[subset[pred]] = Some(ai);
                q.push_back(pred);
            }
        }
    }

    // Step 3: Howard's Policy Iteration on `subset` until exact Bellman convergence.
    let max_iters = 200;
    let mut last_residual = f64::INFINITY;
    let mut did_dist_reset = false;

    for _ in 1..=max_iters {
        match evaluate_policy_scc_subset(subset, &local_id, actions, policy, &can_reach_sink, values)
        {
            Ok(()) => {}
            Err(EvalErr::ImproperCycle) if !did_dist_reset => {
                did_dist_reset = true;
                reset_subset_proper_by_bfs(
                    subset,
                    &local_id,
                    &rev_adj,
                    actions,
                    &can_reach_sink,
                    values,
                    policy,
                );
                evaluate_policy_scc_subset(
                    subset,
                    &local_id,
                    actions,
                    policy,
                    &can_reach_sink,
                    values,
                )
                .map_err(|e| anyhow!("subset policy evaluation failed after BFS reset: {e}"))?;
            }
            Err(e) => {
                return Err(anyhow!("subset policy evaluation failed: {e}"));
            }
        }

        let mut improved = false;
        let mut max_rel_residual = 0.0f64;

        for i in 0..m {
            if !can_reach_sink[i] {
                continue;
            }
            let s = subset[i];
            let cur_ai = policy[s].unwrap();
            let cur_q = evaluate_q(&actions[s][cur_ai], values);
            let mut best_ai = cur_ai;
            let mut best_q = cur_q;

            for (ai, act) in actions[s].iter().enumerate() {
                let q_val = evaluate_q(act, values);
                if q_val + 1e-11 * (1.0 + best_q.abs()) < best_q {
                    best_q = q_val;
                    best_ai = ai;
                }
            }
            if best_ai != cur_ai {
                policy[s] = Some(best_ai);
                improved = true;
            }
            let scale = 1.0 + values[s].abs().max(best_q.abs());
            let rel_err = (values[s] - best_q).abs() / scale;
            if rel_err > max_rel_residual {
                max_rel_residual = rel_err;
            }
        }
        last_residual = max_rel_residual;

        if !improved && max_rel_residual <= 1e-9 {
            return Ok(max_rel_residual);
        }
    }

    if last_residual <= 1e-5 {
        Ok(last_residual)
    } else {
        Err(anyhow!(
            "subset policy iteration did not converge within {max_iters} iterations (residual = {last_residual:.3e})"
        ))
    }
}

/// Deterministic distance-ordered proper policy reset for rare `ChoiceReveal` cycle recovery.
fn reset_subset_proper_by_bfs(
    subset: &[usize],
    local_id: &FxHashMap<usize, usize>,
    rev_adj: &[Vec<(usize, usize)>],
    actions: &[Vec<IndexedAction>],
    can_reach_sink: &[bool],
    values: &mut [f64],
    policy: &mut [Option<usize>],
) {
    let m = subset.len();
    let mut visited = vec![false; m];
    let mut dist = vec![0usize; m];
    let mut q = VecDeque::new();

    let node_can_reach = |nid: usize| -> bool {
        if let Some(&j) = local_id.get(&nid) {
            can_reach_sink[j]
        } else {
            values[nid].is_finite()
        }
    };

    let mut max_ext = 1.0f64;
    for i in 0..m {
        if !can_reach_sink[i] {
            continue;
        }
        for act in &actions[subset[i]] {
            match &act.transition {
                IndexedTransition::Standard(edges) => {
                    for &(nid, _) in edges {
                        if !local_id.contains_key(&nid) && values[nid].is_finite() {
                            max_ext = max_ext.max(values[nid]);
                        }
                    }
                }
                IndexedTransition::ChoiceReveal(draws)
                | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                    for (_, opts) in draws {
                        for &nid in opts {
                            if !local_id.contains_key(&nid) && values[nid].is_finite() {
                                max_ext = max_ext.max(values[nid]);
                            }
                        }
                    }
                }
            }
        }
    }

    for i in 0..m {
        if !can_reach_sink[i] {
            continue;
        }
        let s = subset[i];
        for (ai, act) in actions[s].iter().enumerate() {
            let (safe, ext) = match &act.transition {
                IndexedTransition::Standard(edges) => {
                    let s_ok = edges.iter().all(|&(nid, p)| p <= 0.0 || node_can_reach(nid));
                    let e_ok = edges.iter().any(|&(nid, p)| {
                        p > 0.0 && !local_id.contains_key(&nid) && values[nid].is_finite()
                    });
                    (s_ok, e_ok)
                }
                IndexedTransition::ChoiceReveal(draws)
                | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                    let s_ok = draws.iter().all(|(p, opts)| {
                        *p <= 0.0 || opts.iter().any(|&nid| node_can_reach(nid))
                    });
                    let e_ok = draws.iter().any(|(p, opts)| {
                        *p > 0.0
                            && opts.iter().any(|&nid| {
                                !local_id.contains_key(&nid) && values[nid].is_finite()
                            })
                    });
                    (s_ok, e_ok)
                }
            };
            if safe && ext {
                visited[i] = true;
                dist[i] = 1;
                policy[s] = Some(ai);
                q.push_back(i);
                break;
            }
        }
    }

    while let Some(u) = q.pop_front() {
        for &(pred, ai) in &rev_adj[u] {
            if visited[pred] || !can_reach_sink[pred] {
                continue;
            }
            let act = &actions[subset[pred]][ai];
            let safe = match &act.transition {
                IndexedTransition::Standard(edges) => {
                    edges.iter().all(|&(nid, p)| p <= 0.0 || node_can_reach(nid))
                }
                IndexedTransition::ChoiceReveal(draws)
                | IndexedTransition::ChoiceRevealWithReroll(draws) => draws
                    .iter()
                    .all(|(p, opts)| *p <= 0.0 || opts.iter().any(|&nid| node_can_reach(nid))),
            };
            if safe {
                visited[pred] = true;
                dist[pred] = dist[u] + 1;
                policy[subset[pred]] = Some(ai);
                q.push_back(pred);
            }
        }
    }

    for i in 0..m {
        if can_reach_sink[i] {
            values[subset[i]] = max_ext + (dist[i] as f64) * 100.0;
        }
    }
}

#[derive(Debug)]
enum EvalErr {
    ImproperCycle,
    Numerical(String),
}

impl fmt::Display for EvalErr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EvalErr::ImproperCycle => write!(f, "improper zero-exit cycle detected"),
            EvalErr::Numerical(msg) => write!(f, "{msg}"),
        }
    }
}

/// Evaluate `(I - P_pi) V = c_pi` on `subset` via Tarjan SCC decomposition.
fn evaluate_policy_scc_subset(
    subset: &[usize],
    local_id: &FxHashMap<usize, usize>,
    actions: &[Vec<IndexedAction>],
    policy: &[Option<usize>],
    can_reach_sink: &[bool],
    values: &mut [f64],
) -> std::result::Result<(), EvalErr> {
    let m = subset.len();
    let mut row_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    let mut row_cost: Vec<f64> = vec![0.0; m];

    for i in 0..m {
        if !can_reach_sink[i] {
            continue;
        }
        let s = subset[i];
        let ai = policy[s]
            .ok_or_else(|| EvalErr::Numerical(format!("missing policy action for state {s}")))?;
        let act = &actions[s][ai];
        row_cost[i] = act.cost;
        row_edges[i] = linearize_action(act, values);
    }

    let sccs = tarjan_sccs_subset(m, &row_edges, local_id, can_reach_sink);

    for scc in sccs {
        if scc.len() == 1 {
            let i = scc[0];
            if !can_reach_sink[i] {
                continue;
            }
            let s = subset[i];
            let mut p_self = 0.0;
            let mut exit_sum = 0.0;
            for &(nid, p) in &row_edges[i] {
                if nid == s {
                    p_self += p;
                } else {
                    let vn = values[nid];
                    if !vn.is_finite() {
                        return Err(EvalErr::ImproperCycle);
                    }
                    exit_sum += p * vn;
                }
            }
            let denom = 1.0 - p_self;
            if denom <= 1e-14 {
                return Err(EvalErr::ImproperCycle);
            }
            values[s] = (row_cost[i] + exit_sum) / denom;
        } else {
            solve_scc_linear_system_subset(&scc, subset, local_id, &row_edges, &row_cost, values)?;
        }
    }

    Ok(())
}

/// Iterative Tarjan's SCC algorithm over local indices `0..m` of `subset`.
/// Yields SCCs in reverse topological order (downstream dependencies first).
fn tarjan_sccs_subset(
    m: usize,
    row_edges: &[Vec<(usize, f64)>],
    local_id: &FxHashMap<usize, usize>,
    can_reach_sink: &[bool],
) -> Vec<Vec<usize>> {
    let mut index_counter = 0usize;
    let mut indices = vec![usize::MAX; m];
    let mut lowlink = vec![0usize; m];
    let mut on_stack = vec![false; m];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();
    let mut call_stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..m {
        if !can_reach_sink[start] || indices[start] != usize::MAX {
            continue;
        }
        indices[start] = index_counter;
        lowlink[start] = index_counter;
        index_counter += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, edge_idx)) = call_stack.last_mut() {
            let v_val = *v;
            if *edge_idx < row_edges[v_val].len() {
                let (nid, p) = row_edges[v_val][*edge_idx];
                *edge_idx += 1;
                if p <= 0.0 {
                    continue;
                }
                let Some(&w) = local_id.get(&nid) else {
                    continue;
                };
                if !can_reach_sink[w] {
                    continue;
                }
                if indices[w] == usize::MAX {
                    indices[w] = index_counter;
                    lowlink[w] = index_counter;
                    index_counter += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v_val] = lowlink[v_val].min(indices[w]);
                }
            } else {
                call_stack.pop();
                if let Some(&(parent, _)) = call_stack.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v_val]);
                }
                if lowlink[v_val] == indices[v_val] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v_val {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }

    sccs
}

/// Solve `(I - P_scc) x = b` inside a multi-state SCC of `subset`.
fn solve_scc_linear_system_subset(
    scc: &[usize],
    subset: &[usize],
    local_id: &FxHashMap<usize, usize>,
    row_edges: &[Vec<(usize, f64)>],
    row_cost: &[f64],
    values: &mut [f64],
) -> std::result::Result<(), EvalErr> {
    let k = scc.len();
    let mut scc_idx: FxHashMap<usize, usize> =
        FxHashMap::with_capacity_and_hasher(k, Default::default());
    for (pos, &li) in scc.iter().enumerate() {
        scc_idx.insert(li, pos);
    }

    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); k];
    let mut rhs: Vec<f64> = vec![0.0; k];
    let mut has_exit = false;

    for (pos, &li) in scc.iter().enumerate() {
        let g = subset[li];
        let mut p_self = 0.0;
        let mut ext_sum = 0.0;
        for &(nid, p) in &row_edges[li] {
            if p <= 0.0 {
                continue;
            }
            if nid == g {
                p_self += p;
            } else if let Some(&other_li) = local_id.get(&nid)
                && let Some(&j) = scc_idx.get(&other_li)
            {
                rows[pos].push((j, -p));
            } else {
                let vn = values[nid];
                if !vn.is_finite() {
                    return Err(EvalErr::ImproperCycle);
                }
                has_exit = true;
                ext_sum += p * vn;
            }
        }
        let denom = 1.0 - p_self;
        if denom <= 1e-14 {
            return Err(EvalErr::ImproperCycle);
        }
        for (_, coeff) in &mut rows[pos] {
            *coeff /= denom;
        }
        rhs[pos] = (row_cost[li] + ext_sum) / denom;
    }

    if !has_exit {
        return Err(EvalErr::ImproperCycle);
    }

    let sol = if k <= 96 {
        solve_dense_gaussian(k, &rows, &rhs)?
    } else {
        let init: Vec<f64> = scc
            .iter()
            .map(|&li| {
                let v = values[subset[li]];
                if v.is_finite() { v } else { 0.0 }
            })
            .collect();
        match solve_sparse_bicgstab(k, &rows, &rhs, &init) {
            Some(v) => v,
            None if k <= 1024 => solve_dense_gaussian(k, &rows, &rhs)?,
            None => solve_sparse_gauss_seidel(k, &rows, &rhs, &init)?,
        }
    };

    for (pos, &li) in scc.iter().enumerate() {
        let val = sol[pos];
        if !val.is_finite() || val < -1e-5 || val > 1e12 {
            return Err(EvalErr::ImproperCycle);
        }
        values[subset[li]] = val.max(0.0);
    }
    Ok(())
}

fn solve_dense_gaussian(
    m: usize,
    rows: &[Vec<(usize, f64)>],
    rhs: &[f64],
) -> std::result::Result<Vec<f64>, EvalErr> {
    let mut a = vec![0.0f64; m * m];
    let mut b = rhs.to_vec();
    for i in 0..m {
        a[i * m + i] = 1.0;
        for &(j, val) in &rows[i] {
            a[i * m + j] += val;
        }
    }

    for k in 0..m {
        let mut pivot_row = k;
        let mut max_abs = a[k * m + k].abs();
        for i in (k + 1)..m {
            let v = a[i * m + k].abs();
            if v > max_abs {
                max_abs = v;
                pivot_row = i;
            }
        }
        if max_abs < 1e-15 {
            return Err(EvalErr::ImproperCycle);
        }
        if pivot_row != k {
            for j in k..m {
                a.swap(k * m + j, pivot_row * m + j);
            }
            b.swap(k, pivot_row);
        }

        let pivot = a[k * m + k];
        for i in (k + 1)..m {
            let factor = a[i * m + k] / pivot;
            if factor == 0.0 {
                continue;
            }
            a[i * m + k] = 0.0;
            for j in (k + 1)..m {
                a[i * m + j] -= factor * a[k * m + j];
            }
            b[i] -= factor * b[k];
        }
    }

    let mut x = vec![0.0f64; m];
    for i in (0..m).rev() {
        let mut sum = b[i];
        for j in (i + 1)..m {
            sum -= a[i * m + j] * x[j];
        }
        x[i] = sum / a[i * m + i];
    }
    Ok(x)
}

fn solve_sparse_bicgstab(
    m: usize,
    rows: &[Vec<(usize, f64)>],
    rhs: &[f64],
    init: &[f64],
) -> Option<Vec<f64>> {
    let matvec = |v: &[f64], out: &mut [f64]| {
        for i in 0..m {
            let mut sum = v[i];
            for &(j, c) in &rows[i] {
                sum += c * v[j];
            }
            out[i] = sum;
        }
    };
    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let norm = |a: &[f64]| -> f64 { dot(a, a).sqrt() };

    let mut x = init.to_vec();
    let mut ax = vec![0.0; m];
    matvec(&x, &mut ax);

    let mut r = vec![0.0; m];
    for i in 0..m {
        r[i] = rhs[i] - ax[i];
    }
    let b_norm = norm(rhs).max(1.0);
    if norm(&r) / b_norm < 1e-11 {
        return Some(x);
    }

    let r_hat = r.clone();
    let mut p = vec![0.0; m];
    let mut v = vec![0.0; m];
    let mut s = vec![0.0; m];
    let mut t = vec![0.0; m];

    let mut rho = 1.0f64;
    let mut alpha = 1.0f64;
    let mut omega = 1.0f64;
    let mut best_rel = norm(&r) / b_norm;
    let mut stagnant_iters = 0usize;

    for _ in 0..2_000 {
        let rho_new = dot(&r_hat, &r);
        if rho_new.abs() < 1e-30 || !rho_new.is_finite() {
            return None;
        }
        let beta = (rho_new / rho) * (alpha / omega);
        if !beta.is_finite() {
            return None;
        }
        for i in 0..m {
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        }
        matvec(&p, &mut v);
        let denom = dot(&r_hat, &v);
        if denom.abs() < 1e-30 || !denom.is_finite() {
            return None;
        }
        alpha = rho_new / denom;
        for i in 0..m {
            s[i] = r[i] - alpha * v[i];
        }
        if norm(&s) / b_norm < 1e-11 {
            for i in 0..m {
                x[i] += alpha * p[i];
            }
            if x.iter().all(|&xi| xi.is_finite() && xi >= -1e-5 && xi <= 1e12) {
                return Some(x);
            }
            return None;
        }
        matvec(&s, &mut t);
        let tt = dot(&t, &t);
        if tt.abs() < 1e-30 || !tt.is_finite() {
            return None;
        }
        omega = dot(&t, &s) / tt;
        if omega.abs() < 1e-30 || !omega.is_finite() {
            return None;
        }
        for i in 0..m {
            x[i] += alpha * p[i] + omega * s[i];
            r[i] = s[i] - omega * t[i];
        }
        let rel = norm(&r) / b_norm;
        if !rel.is_finite() || rel > 1e12 {
            return None;
        }
        if rel < 1e-11 {
            if x.iter().all(|&xi| xi.is_finite() && xi >= -1e-5 && xi <= 1e12) {
                return Some(x);
            }
            return None;
        }
        if rel < best_rel * 0.999 {
            best_rel = rel;
            stagnant_iters = 0;
        } else {
            stagnant_iters += 1;
            if stagnant_iters >= 250 {
                return None;
            }
        }
        rho = rho_new;
    }
    None
}

fn solve_sparse_gauss_seidel(
    m: usize,
    rows: &[Vec<(usize, f64)>],
    rhs: &[f64],
    init: &[f64],
) -> std::result::Result<Vec<f64>, EvalErr> {
    let mut x = init.to_vec();
    let mut last_diff = f64::INFINITY;
    let mut non_decreasing_streak = 0usize;
    let mut prev_checkpoint_diff = f64::INFINITY;

    for iter in 0..20_000 {
        let mut max_diff = 0.0f64;
        let mut max_val = 0.0f64;
        for i in 0..m {
            let mut sum = rhs[i];
            for &(j, c) in &rows[i] {
                sum -= c * x[j];
            }
            if !sum.is_finite() {
                return Err(EvalErr::ImproperCycle);
            }
            let diff = (sum - x[i]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            if sum.abs() > max_val {
                max_val = sum.abs();
            }
            x[i] = sum;
        }
        last_diff = max_diff;
        if max_val > 1e12 {
            return Err(EvalErr::ImproperCycle);
        }
        if max_diff < 1e-11 {
            return Ok(x);
        }
        if iter > 0 && iter % 200 == 0 {
            if max_diff >= prev_checkpoint_diff * (1.0 - 1e-6) {
                non_decreasing_streak += 1;
                if non_decreasing_streak >= 10 {
                    return Err(EvalErr::ImproperCycle);
                }
            } else {
                non_decreasing_streak = 0;
            }
            prev_checkpoint_diff = max_diff;
        }
    }
    if last_diff < 1e-6 {
        Ok(x)
    } else {
        Err(EvalErr::ImproperCycle)
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;
    use std::time::Instant;

    use super::*;
    use crate::data::repoe::{PriceTable, RepoeDataset};
    use crate::data::spec::CraftSpec;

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

    fn verify_exact_and_admissible(
        tag: &str,
        base_name: &str,
        pool: &ModPool,
        engine: &ActionEngine,
        start_state: CraftState,
    ) {
        let t_bfs = Instant::now();
        let bfs_graph = MdpGraph::build_with_limit(pool, engine, start_state, None);
        let bfs_sol = solve_policy_iteration(&bfs_graph).expect("BFS PI");
        let bfs_ms = t_bfs.elapsed().as_secs_f64() * 1000.0;
        let v_bfs = bfs_sol.start_cost(&bfs_graph);

        let h_ctx = HeuristicContext::new(pool, engine);
        let mut max_h = 0.0f64;
        let mut sum_h = 0.0f64;
        let mut sum_v = 0.0f64;
        let mut non_goal_cnt = 0usize;
        for (sid, &s) in bfs_graph.states.iter().enumerate() {
            let h = h_ctx.evaluate(s, pool, &engine.spec);
            let v_star = bfs_sol.values[sid];
            assert!(
                h >= 0.0 && h <= v_star + 1e-9,
                "[{tag}: {base_name}] INADMISSIBLE heuristic at state {sid} ({}): h={h:.8} > V*={v_star:.8}",
                s.describe(&pool.goal.targets)
            );
            if !bfs_graph.is_goal[sid] && v_star.is_finite() {
                max_h = max_h.max(h);
                sum_h += h;
                sum_v += v_star;
                non_goal_cnt += 1;
            }
        }
        let h_ratio_pct = if sum_v > 0.0 {
            100.0 * (sum_h / sum_v)
        } else {
            0.0
        };

        let t_lao = Instant::now();
        let lao = solve_lao_star(pool, engine, start_state, None).expect("LAO*");
        let lao_ms = t_lao.elapsed().as_secs_f64() * 1000.0;
        let v_lao = lao.solution.start_cost(&lao.graph);

        println!(
            "[{tag}: {base_name}] V_bfs={v_bfs:.6} ({} states, {bfs_ms:.2}ms) | V_lao={v_lao:.6} (exp={}, disc={}, closed={}, env={}, iters={}, {lao_ms:.2}ms) | max_h={max_h:.3} avg_h/V*={h_ratio_pct:.1}% (n={non_goal_cnt}) | diff={:.2e}",
            bfs_graph.num_states(),
            lao.expanded_states,
            lao.discovered_states,
            lao.graph.num_states(),
            lao.envelope_states,
            lao.outer_iterations,
            (v_lao - v_bfs).abs()
        );

        assert!(!lao.hit_state_cap);
        assert!(
            (v_lao - v_bfs).abs() < 1e-5,
            "LAO* EV mismatch on {tag} ({base_name}): v_lao={v_lao}, v_bfs={v_bfs}"
        );
        assert!(lao.solution.bellman_residual < 1e-5);
    }

    #[test]
    fn test_lao_star_exactness_haunted_katla_gloves() {
        let (dataset, spec, prices, pool) = load_fixture(
            "examples/poe2_gloves_haunted_katla.toml",
            "data/repoe_gloves",
            "data/prices_1_0_live.json",
        );
        let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        for base in &spec.buy_in_bases {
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
            verify_exact_and_admissible("Gloves", &base.name, &pool, &engine, start_state);
        }
    }

    #[test]
    fn test_lao_star_exactness_ritual_tablet_rerolls() {
        let (dataset, spec, prices, pool) = load_fixture(
            "examples/poe2_ritual_tablet_rerolls.toml",
            "data/live/repoe",
            "data/prices_1_0_live.json",
        );
        let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        for base in &spec.buy_in_bases {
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
            verify_exact_and_admissible("Ritual Tablet", &base.name, &pool, &engine, start_state);
        }
    }

    #[test]
    fn test_lao_star_exactness_vile_robe_es_fractured_live_repoe() {
        let (dataset, spec, prices, pool) = load_fixture(
            "examples/poe2_vile_robe_es.toml",
            "data/live/repoe",
            "data/prices_1_0_live.json",
        );
        let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        // Bases 3 & 4: Fractured T1 Flat ES / Fractured T1 %ES Vile Robe (~824 reachable states on live RePoE).
        for base in &spec.buy_in_bases[3..] {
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
            verify_exact_and_admissible("Vile Robe ES", &base.name, &pool, &engine, start_state);
        }
    }

    #[test]
    fn test_lao_star_exactness_gemini_bow_magic_full_repoe() {
        let (dataset, mut spec, prices, pool) = load_fixture(
            "examples/poe2_gemini_bow_phys_full_repoe.toml",
            "data/live/repoe",
            "data/prices_1_0_live.json",
        );
        // Prune irrelevant methods (matching benchmark `LaoStarPruned` / `BfsOracle`) so Magic T1 %Phys
        // Gemini Bow has a fast exact full graph (~3.3k states) for 100% admissibility verification.
        let _ = crate::service::prune_irrelevant_methods(&mut spec, &pool, &dataset);
        let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        let base = &spec.buy_in_bases[1];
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
        verify_exact_and_admissible("Gemini Bow", &base.name, &pool, &engine, start_state);
    }

    #[test]
    fn test_lao_star_cap_resilience_vile_robe_3mod() {
        let (dataset, spec, prices, pool) = load_fixture(
            "examples/poe2_vile_robe_es_full_repoe.toml",
            "data/live/repoe",
            "data/prices_1_0_live.json",
        );
        let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        let base = &spec.buy_in_bases[0];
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

        let cap = 2000;
        let t_lao = Instant::now();
        let lao = solve_lao_star(&pool, &engine, start_state, Some(cap)).expect("LAO* capped");
        let lao_ms = t_lao.elapsed().as_secs_f64() * 1000.0;
        let v_lao = lao.solution.start_cost(&lao.graph);

        println!(
            "[Vile Robe 3-Mod (cap={cap}): {}] V_lao={v_lao:.6} | expanded={}, discovered={}, closed_graph={}, envelope={}, iters={}, hit_cap={}, residual={:.2e}, {lao_ms:.2}ms",
            base.name,
            lao.expanded_states,
            lao.discovered_states,
            lao.graph.num_states(),
            lao.envelope_states,
            lao.outer_iterations,
            lao.hit_state_cap,
            lao.solution.bellman_residual,
        );

        assert!(
            v_lao.is_finite() && v_lao > 0.0,
            "expected finite positive EV, got {v_lao}"
        );
        assert!(
            lao.solution.bellman_residual < 1e-5,
            "expected low Bellman residual, got {}",
            lao.solution.bellman_residual
        );
        assert!(
            lao.graph.num_states() <= cap,
            "closed_graph.num_states() {} exceeded strict cap {cap}",
            lao.graph.num_states()
        );
    }
}
