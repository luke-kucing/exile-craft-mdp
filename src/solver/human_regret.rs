//! Phase 4 (#14 Part B + Closes #9): Human-vs-MDP Crafting Regret Audit.
//!
//! Quantifies the exact analytical Divine cost ("regret") of 6 authentic PoE2 1.0.0
//! community crafting heuristics relative to exact Stochastic Shortest Path MDP optimality:
//!
//! - **Mode 1 — Constrained-Action-Set Sub-MDP** (tight lower bound on human regret):
//!   - [`HumanStrategy::SunkCostNeverRestart`]: exact MDP optimality with all `is_reset` edges removed.
//!   - [`HumanStrategy::BudgetBasicOrbsOnly`]: exact MDP optimality restricted to basic currencies only.
//!   - [`HumanStrategy::GreedyFractureRush`]: forces `Fracturing Orb` at `>= 1` target mod (unfractured),
//!     with exact optimal continuation elsewhere.
//!
//! - **Mode 2 — Fixed Deterministic Rule Policy** (exact analytical policy evaluation on the same `MdpGraph`):
//!   - [`HumanStrategy::PureChaosSpam`]: Reddit fractured-base Chaos spammer.
//!   - [`HumanStrategy::RedditVolumeExaltDesecrate`]: `u/Single_Object_7218` Greater Exalt + Desecrate + restart.
//!   - [`HumanStrategy::OverSplurgeWhale`]: always clicks Perfect tier / Ancient + Abyssal Echoes early.
//!
//! Because every human strategy restricts `graph.actions[s]` to a subset of the exact same `MdpGraph`,
//! `V_human >= V_mdp_optimal - 1e-5` is mathematically guaranteed on every finite row (zero Monte Carlo noise),
//! and can optionally be cross-checked on concrete RePoE items via [`validate_policy_concrete`].

use std::collections::VecDeque;

use serde::Serialize;

use crate::data::repoe::RepoeDataset;
use crate::data::spec::{BuyInBase, CraftSpec, ItemRarity};
use crate::engine::actions::ActionEngine;
use crate::engine::mod_pool::ModPool;
use crate::engine::state::{CraftState, DesecratedSlot};
use crate::solver::graph::{IndexedAction, IndexedTransition, MdpGraph};
use crate::solver::policy_iteration::{PolicySolution, linearize_action, solve_policy_iteration};
use crate::solver::validator::validate_policy_concrete;

/// 6 authentic PoE2 1.0.0 human crafting strategies from `r/PathOfExile2crafting`,
/// YouTube guides, and real player failure modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HumanStrategy {
    /// Reddit Fractured-Base Chaos Spammer: basic Transmute/Aug/Regal (or Alchemy),
    /// Exalt open slots (no Omens), then spam plain Chaos Orb when full.
    PureChaosSpam,
    /// `u/Single_Object_7218` Reddit ES Volume Craft: Greater Exalt (+ Greater Exaltation omen)
    /// when >= 2 open slots, Preserved Bone Desecration on final open slot, restart on brick.
    RedditVolumeExaltDesecrate,
    /// Sunk-Cost Fallacy Crafter: plays exact MDP-optimal orbs EXCEPT refuses to `RestartFromBase`.
    SunkCostNeverRestart,
    /// Budget Basic Orbs Only: exact MDP-optimal play restricted strictly to basic currencies
    /// (Transmute/Aug/Regal/Alch/Exalt/Chaos/Annul/Restart; strips all Omens, Greater/Perfect tiers,
    /// Desecration, Fracturing, Forgemarks, Essences, Recombinator).
    BudgetBasicOrbsOnly,
    /// Over-Splurge Whale: always clicks Perfect-tier orbs and Ancient Desecration + Abyssal Echoes
    /// immediately on open/rolling states, even at 0-1 target hits.
    OverSplurgeWhale,
    /// YouTube Always-Self-Fracture at 4 Mods: immediately clicks `Fracturing Orb` whenever legal
    /// with `>= 1` target hit and no fractured target yet; optimal continuation elsewhere.
    GreedyFractureRush,
}

impl HumanStrategy {
    pub const ALL: &'static [HumanStrategy] = &[
        HumanStrategy::PureChaosSpam,
        HumanStrategy::RedditVolumeExaltDesecrate,
        HumanStrategy::SunkCostNeverRestart,
        HumanStrategy::BudgetBasicOrbsOnly,
        HumanStrategy::OverSplurgeWhale,
        HumanStrategy::GreedyFractureRush,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            HumanStrategy::PureChaosSpam => "pure_chaos_spam",
            HumanStrategy::RedditVolumeExaltDesecrate => "reddit_volume_exalt_desecrate",
            HumanStrategy::SunkCostNeverRestart => "sunk_cost_never_restart",
            HumanStrategy::BudgetBasicOrbsOnly => "budget_basic_orbs_only",
            HumanStrategy::OverSplurgeWhale => "over_splurge_whale",
            HumanStrategy::GreedyFractureRush => "greedy_fracture_rush",
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            HumanStrategy::PureChaosSpam => "Pure Chaos Spam",
            HumanStrategy::RedditVolumeExaltDesecrate => "Reddit Exalt+Desecrate",
            HumanStrategy::SunkCostNeverRestart => "Sunk-Cost (No Restart)",
            HumanStrategy::BudgetBasicOrbsOnly => "Budget Basic Orbs Only",
            HumanStrategy::OverSplurgeWhale => "Over-Splurge Whale",
            HumanStrategy::GreedyFractureRush => "Greedy Fracture Rush",
        }
    }

    pub fn description(&self) -> &'static str {
        match self {
            HumanStrategy::PureChaosSpam => {
                "Reddit Fractured-Base Chaos Spammer: basic Transmute/Aug/Regal, plain Exalt open slots, spam Chaos Orb when full (no Desecrate/Annul/Omens/Restart)"
            }
            HumanStrategy::RedditVolumeExaltDesecrate => {
                "u/Single_Object_7218 Reddit volume craft: Greater Exalt (+ Omen) at >=2 open slots, Preserved Desecrate final slot, restart on brick"
            }
            HumanStrategy::SunkCostNeverRestart => {
                "Sunk-Cost Fallacy Crafter: exact MDP-optimal play EXCEPT refuses to RestartFromBase / abandon a sunk base"
            }
            HumanStrategy::BudgetBasicOrbsOnly => {
                "Tooling Ignorance Baseline: exact MDP-optimal play restricted to basic currencies only (no Omens, Greater/Perfect tiers, Desecration, Fracturing, Forgemarks, Essences)"
            }
            HumanStrategy::OverSplurgeWhale => {
                "Over-Spending Whale: always clicks Perfect orbs and Ancient Desecration + Abyssal Echoes early (even at 0-1 target hits)"
            }
            HumanStrategy::GreedyFractureRush => {
                "YouTube Always-Self-Fracture at 4 Mods: immediately clicks Fracturing Orb at >=1 target mod (unfractured), exact optimal continuation elsewhere"
            }
        }
    }

    pub fn mode_label(&self) -> &'static str {
        match self {
            HumanStrategy::SunkCostNeverRestart
            | HumanStrategy::BudgetBasicOrbsOnly
            | HumanStrategy::GreedyFractureRush => "Constrained Sub-MDP",
            HumanStrategy::PureChaosSpam
            | HumanStrategy::RedditVolumeExaltDesecrate
            | HumanStrategy::OverSplurgeWhale => "Fixed Rule Policy",
        }
    }
}

/// Single `(craft, buy_in, human_strategy)` audit result comparing exact human EV vs. MDP optimal EV.
#[derive(Debug, Clone, Serialize)]
pub struct HumanRegretRow {
    pub craft_id: String,
    pub buy_in_name: String,
    pub strategy: HumanStrategy,
    pub strategy_description: String,
    pub applicable: bool,
    pub mdp_optimal_ev_div: f64,
    pub human_ev_div: f64,
    pub regret_div: f64,
    pub regret_pct: f64,
    pub concrete_mdp_ev_div: Option<f64>,
    pub concrete_human_ev_div: Option<f64>,
    pub rule_coverage_pct: f64,
}

struct EvaluatedHumanStrategy {
    row: HumanRegretRow,
    solved_graph_and_policy: Option<(MdpGraph, PolicySolution)>,
}

/// Evaluate any set of [`HumanStrategy`] policies analytically on an already-solved `MdpGraph`.
///
/// Fast, deterministic, and mathematically guaranteed to satisfy
/// `human_ev_div >= mdp_optimal_ev_div - 1e-5` on every finite row.
pub fn evaluate_human_regret_on_graph(
    craft_id: &str,
    buy_in_name: &str,
    pool: &ModPool,
    graph: &MdpGraph,
    opt_sol: &PolicySolution,
    strategies: &[HumanStrategy],
) -> Vec<HumanRegretRow> {
    strategies
        .iter()
        .map(|&strategy| {
            evaluate_single_strategy(craft_id, buy_in_name, pool, graph, opt_sol, strategy).row
        })
        .collect()
}

/// Evaluate [`HumanStrategy`] policies analytically AND optionally cross-check `V_human` and `V_mdp`
/// against real item-level concrete RePoE Monte Carlo rollouts (`validate_policy_concrete`).
///
/// Pass `concrete_rollouts = 0` for instant analytical-only evaluation, or e.g. `200` to cross-check
/// concrete simulator regret against exact analytical MDP regret.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_human_regret_with_concrete(
    craft_id: &str,
    dataset: &RepoeDataset,
    pool: &ModPool,
    spec: &CraftSpec,
    engine: &ActionEngine,
    start_base: &BuyInBase,
    graph: &MdpGraph,
    opt_sol: &PolicySolution,
    strategies: &[HumanStrategy],
    concrete_rollouts: usize,
    seed: u64,
) -> Vec<HumanRegretRow> {
    let mut evaluated: Vec<EvaluatedHumanStrategy> = strategies
        .iter()
        .map(|&strategy| {
            evaluate_single_strategy(
                craft_id,
                &start_base.name,
                pool,
                graph,
                opt_sol,
                strategy,
            )
        })
        .collect();

    if concrete_rollouts > 0 {
        let has_eligible = evaluated.iter().any(|e| {
            e.row.applicable
                && e.row.human_ev_div.is_finite()
                && e.solved_graph_and_policy.is_some()
        });
        if has_eligible {
            let mdp_report = validate_policy_concrete(
                dataset,
                pool,
                spec,
                engine,
                graph,
                opt_sol,
                start_base,
                concrete_rollouts,
                seed,
            );
            let mdp_concrete = (mdp_report.completed > 0).then_some(mdp_report.concrete_mean_cost);

            for (idx, item) in evaluated.iter_mut().enumerate() {
                if !item.row.applicable || !item.row.human_ev_div.is_finite() {
                    continue;
                }
                if let Some((ref r_graph, ref h_sol)) = item.solved_graph_and_policy {
                    let strat_seed = seed.wrapping_add((idx as u64 + 1).wrapping_mul(0x517C_C1B7));
                    let hum_report = validate_policy_concrete(
                        dataset,
                        pool,
                        spec,
                        engine,
                        r_graph,
                        h_sol,
                        start_base,
                        concrete_rollouts,
                        strat_seed,
                    );
                    item.row.concrete_mdp_ev_div = mdp_concrete;
                    item.row.concrete_human_ev_div =
                        (hum_report.completed > 0).then_some(hum_report.concrete_mean_cost);
                }
            }
        }
    }

    evaluated.into_iter().map(|e| e.row).collect()
}

fn evaluate_single_strategy(
    craft_id: &str,
    buy_in_name: &str,
    pool: &ModPool,
    graph: &MdpGraph,
    opt_sol: &PolicySolution,
    strategy: HumanStrategy,
) -> EvaluatedHumanStrategy {
    let mdp_opt_ev = opt_sol.start_cost(graph);
    match strategy {
        HumanStrategy::SunkCostNeverRestart
        | HumanStrategy::BudgetBasicOrbsOnly
        | HumanStrategy::GreedyFractureRush => evaluate_constrained_sub_mdp(
            craft_id,
            buy_in_name,
            graph,
            mdp_opt_ev,
            strategy,
        ),
        HumanStrategy::PureChaosSpam
        | HumanStrategy::RedditVolumeExaltDesecrate
        | HumanStrategy::OverSplurgeWhale => evaluate_fixed_rule_policy(
            craft_id,
            buy_in_name,
            pool,
            graph,
            opt_sol,
            mdp_opt_ev,
            strategy,
        ),
    }
}

/// Mode 1: Restrict `graph.actions[s]` to the strategy's permitted action subset and solve
/// exact optimality via Howard's Policy Iteration.
fn evaluate_constrained_sub_mdp(
    craft_id: &str,
    buy_in_name: &str,
    graph: &MdpGraph,
    mdp_opt_ev: f64,
    strategy: HumanStrategy,
) -> EvaluatedHumanStrategy {
    let n = graph.num_states();
    let mut restricted_actions: Vec<Vec<IndexedAction>> = Vec::with_capacity(n);
    let mut constraint_triggered = false;

    for s in 0..n {
        if graph.is_goal[s] {
            restricted_actions.push(Vec::new());
            continue;
        }
        let state = graph.states[s];
        let acts = &graph.actions[s];

        let filtered: Vec<IndexedAction> = match strategy {
            HumanStrategy::SunkCostNeverRestart => {
                let mut out = Vec::with_capacity(acts.len());
                for a in acts {
                    if a.is_reset {
                        constraint_triggered = true;
                    } else {
                        out.push(a.clone());
                    }
                }
                out
            }
            HumanStrategy::BudgetBasicOrbsOnly => {
                let mut out = Vec::with_capacity(acts.len());
                for a in acts {
                    if is_basic_currency_action(a) {
                        out.push(a.clone());
                    } else {
                        constraint_triggered = true;
                    }
                }
                out
            }
            HumanStrategy::GreedyFractureRush => {
                if state.target_mask.count_ones() >= 1 && state.fractured.target_mask == 0 {
                    if let Some(frac) = acts.iter().find(|a| a.name == "Fracturing Orb") {
                        constraint_triggered = true;
                        vec![frac.clone()]
                    } else {
                        acts.clone()
                    }
                } else {
                    acts.clone()
                }
            }
            _ => unreachable!("Mode 1 only handles constrained sub-MDP strategies"),
        };
        restricted_actions.push(filtered);
    }

    if !constraint_triggered {
        return EvaluatedHumanStrategy {
            row: build_row(
                craft_id,
                buy_in_name,
                strategy,
                false,
                mdp_opt_ev,
                mdp_opt_ev,
                0.0,
            ),
            solved_graph_and_policy: None,
        };
    }

    let restricted_graph = MdpGraph {
        states: graph.states.clone(),
        state_to_id: graph.state_to_id.clone(),
        is_goal: graph.is_goal.clone(),
        actions: restricted_actions,
        start_id: graph.start_id,
    };

    match solve_policy_iteration(&restricted_graph) {
        Ok(h_sol) => {
            let human_ev = h_sol.start_cost(&restricted_graph);
            EvaluatedHumanStrategy {
                row: build_row(
                    craft_id,
                    buy_in_name,
                    strategy,
                    true,
                    mdp_opt_ev,
                    human_ev,
                    100.0,
                ),
                solved_graph_and_policy: Some((restricted_graph, h_sol)),
            }
        }
        Err(_) => EvaluatedHumanStrategy {
            row: build_row(
                craft_id,
                buy_in_name,
                strategy,
                true,
                mdp_opt_ev,
                f64::INFINITY,
                100.0,
            ),
            solved_graph_and_policy: None,
        },
    }
}

/// Mode 2: Pick a single deterministic human rule action at every non-goal state, verify proper
/// reachability to the goal, minimally relax ONLY unreachable/dead-end states to the safe optimal
/// action so the policy is 100% proper, and solve exact analytical EV via Policy Iteration.
fn evaluate_fixed_rule_policy(
    craft_id: &str,
    buy_in_name: &str,
    pool: &ModPool,
    graph: &MdpGraph,
    opt_sol: &PolicySolution,
    mdp_opt_ev: f64,
    strategy: HumanStrategy,
) -> EvaluatedHumanStrategy {
    let n = graph.num_states();

    // Check applicability precondition for OverSplurgeWhale: at least one Perfect orb or Ancient
    // Desecration action must exist in the graph so there is actually a whale tier to splurge on.
    if strategy == HumanStrategy::OverSplurgeWhale {
        let has_whale_orb = graph.actions.iter().any(|acts| {
            acts.iter().any(|a| {
                a.name.starts_with("Perfect ")
                    || a.name.starts_with("Ancient Desecrate")
                    || a.name.contains("Abyssal Echoes")
            })
        });
        if !has_whale_orb {
            return EvaluatedHumanStrategy {
                row: build_row(
                    craft_id,
                    buy_in_name,
                    strategy,
                    false,
                    mdp_opt_ev,
                    mdp_opt_ev,
                    0.0,
                ),
                solved_graph_and_policy: None,
            };
        }
    }

    // For RedditVolumeExaltDesecrate, check whether restarting to `start_state` actually provides
    // enough open prefix/suffix slots to fit the required targets via Exalt+Desecrate alone
    // (e.g. a 2-junk-prefix base needing 2 prefix targets cannot finish by restarting to itself,
    // so the player must Annul/Chaos on full Rare instead of looping Restart).
    let start_state = graph.states[graph.start_id];
    let restart_fits_targets = state_can_fit_required_targets_without_removal(pool, &start_state);

    let mut rule_choice: Vec<Option<usize>> = vec![None; n];
    let mut any_rule_matched = false;
    for s in 0..n {
        if graph.is_goal[s] {
            continue;
        }
        let st = graph.states[s];
        let acts = &graph.actions[s];
        let picked = match strategy {
            HumanStrategy::PureChaosSpam => select_pure_chaos_spam_action(pool, &st, acts),
            HumanStrategy::RedditVolumeExaltDesecrate => {
                select_reddit_exalt_desecrate_action(pool, &st, acts, restart_fits_targets)
            }
            HumanStrategy::OverSplurgeWhale => select_over_splurge_whale_action(pool, &st, acts),
            _ => unreachable!("Mode 2 only handles fixed-rule strategies"),
        };
        if picked.is_some() {
            any_rule_matched = true;
        }
        rule_choice[s] = picked;
    }

    if !any_rule_matched {
        return EvaluatedHumanStrategy {
            row: build_row(
                craft_id,
                buy_in_name,
                strategy,
                false,
                mdp_opt_ev,
                mdp_opt_ev,
                0.0,
            ),
            solved_graph_and_policy: None,
        };
    }

    // Verify proper reachability under the strict single-action rule policy and minimally relax
    // ONLY dead-end / unreachable states so `solve_policy_iteration` is 100% proper and never panics.
    let mut relaxed = vec![false; n];
    for s in 0..n {
        if !graph.is_goal[s] && rule_choice[s].is_none() {
            relaxed[s] = true;
        }
    }

    let build_effective = |relaxed: &[bool]| -> Vec<Option<usize>> {
        (0..n)
            .map(|s| {
                if graph.is_goal[s] {
                    None
                } else if relaxed[s] {
                    opt_sol.policy[s]
                } else {
                    rule_choice[s]
                }
            })
            .collect()
    };

    let mut effective = build_effective(&relaxed);
    let mut proper = compute_proper_mask(graph, &effective);

    if !proper[graph.start_id] {
        // Phase A: Relax immediate sinks reachable from start (states whose rule action has no edge
        // to any other non-goal state that can reach a goal under the optimal policy).
        let fwd = reachable_under_policy(graph, &effective);
        let mut changed_any = false;
        for s in 0..n {
            if fwd[s]
                && !graph.is_goal[s]
                && !proper[s]
                && !relaxed[s]
                && opt_sol.policy[s].is_some()
            {
                let is_self_sink = effective[s].is_none_or(|ai| {
                    let act = &graph.actions[s][ai];
                    action_all_targets_equal_or_unsolvable(act, s, opt_sol)
                });
                if is_self_sink {
                    relaxed[s] = true;
                    changed_any = true;
                }
            }
        }
        if changed_any {
            effective = build_effective(&relaxed);
            proper = compute_proper_mask(graph, &effective);
        }

        // Phase B: Iteratively relax the smallest-V* trapped states reachable from `start_id`
        // until `start_id` becomes proper (guarantees minimal relaxation!).
        for _ in 0..256 {
            if proper[graph.start_id] {
                break;
            }
            let fwd = reachable_under_policy(graph, &effective);
            let mut candidates: Vec<(usize, f64)> = (0..n)
                .filter(|&s| {
                    fwd[s]
                        && !graph.is_goal[s]
                        && !proper[s]
                        && !relaxed[s]
                        && opt_sol.policy[s].is_some()
                })
                .map(|s| (s, opt_sol.values[s]))
                .collect();
            if candidates.is_empty() {
                break;
            }
            candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
            let batch = (candidates.len() / 10).clamp(1, 64);
            for &(s, _) in candidates.iter().take(batch) {
                relaxed[s] = true;
            }
            effective = build_effective(&relaxed);
            proper = compute_proper_mask(graph, &effective);
        }
    }

    if !proper[graph.start_id] {
        return EvaluatedHumanStrategy {
            row: build_row(
                craft_id,
                buy_in_name,
                strategy,
                true,
                mdp_opt_ev,
                f64::INFINITY,
                0.0,
            ),
            solved_graph_and_policy: None,
        };
    }

    // Build restricted single-action MdpGraph over the verified proper policy.
    let mut restricted_actions: Vec<Vec<IndexedAction>> = Vec::with_capacity(n);
    for s in 0..n {
        if graph.is_goal[s] {
            restricted_actions.push(Vec::new());
        } else if let Some(ai) = effective[s] {
            restricted_actions.push(vec![graph.actions[s][ai].clone()]);
        } else {
            restricted_actions.push(Vec::new());
        }
    }

    let restricted_graph = MdpGraph {
        states: graph.states.clone(),
        state_to_id: graph.state_to_id.clone(),
        is_goal: graph.is_goal.clone(),
        actions: restricted_actions,
        start_id: graph.start_id,
    };

    match solve_policy_iteration(&restricted_graph) {
        Ok(h_sol) => {
            let human_ev = h_sol.start_cost(&restricted_graph);
            let coverage_pct = compute_envelope_rule_coverage_pct(
                &restricted_graph,
                &h_sol,
                &relaxed,
            );
            EvaluatedHumanStrategy {
                row: build_row(
                    craft_id,
                    buy_in_name,
                    strategy,
                    true,
                    mdp_opt_ev,
                    human_ev,
                    coverage_pct,
                ),
                solved_graph_and_policy: Some((restricted_graph, h_sol)),
            }
        }
        Err(_) => EvaluatedHumanStrategy {
            row: build_row(
                craft_id,
                buy_in_name,
                strategy,
                true,
                mdp_opt_ev,
                f64::INFINITY,
                0.0,
            ),
            solved_graph_and_policy: None,
        },
    }
}

fn build_row(
    craft_id: &str,
    buy_in_name: &str,
    strategy: HumanStrategy,
    applicable: bool,
    mdp_optimal_ev_div: f64,
    human_ev_div: f64,
    rule_coverage_pct: f64,
) -> HumanRegretRow {
    let (regret_div, regret_pct) = if !applicable {
        (0.0, 0.0)
    } else if human_ev_div.is_finite() && mdp_optimal_ev_div.is_finite() {
        let raw_diff = human_ev_div - mdp_optimal_ev_div;
        let diff = if raw_diff.abs() < 1e-9 { 0.0 } else { raw_diff };
        let pct = if mdp_optimal_ev_div > 1e-9 {
            100.0 * diff / mdp_optimal_ev_div
        } else {
            0.0
        };
        (diff, if pct.abs() < 1e-9 { 0.0 } else { pct })
    } else {
        (f64::INFINITY, f64::INFINITY)
    };

    HumanRegretRow {
        craft_id: craft_id.to_string(),
        buy_in_name: buy_in_name.to_string(),
        strategy,
        strategy_description: strategy.description().to_string(),
        applicable,
        mdp_optimal_ev_div,
        human_ev_div,
        regret_div,
        regret_pct,
        concrete_mdp_ev_div: None,
        concrete_human_ev_div: None,
        rule_coverage_pct,
    }
}

// ---------------------------------------------------------------------------
// Action Classifiers & Deterministic Rule Selectors
// ---------------------------------------------------------------------------

/// Basic currencies permitted under [`HumanStrategy::BudgetBasicOrbsOnly`]:
/// Transmute, Augment, Regal, Alchemy, plain Exalt, plain Chaos, plain Annul, RestartFromBase.
/// Strictly strips ALL Omens, Greater/Perfect tiers, Desecration, Fracturing, Forgemarks,
/// Bloodvials, Essences, Fluxes, and Recombinator actions.
fn is_basic_currency_action(act: &IndexedAction) -> bool {
    if act.is_reset {
        return true;
    }
    matches!(
        act.name.as_str(),
        "Orb of Transmutation"
            | "Orb of Augmentation"
            | "Regal Orb"
            | "Orb of Alchemy"
            | "Orb of Alchemy (Magic -> 4-mod Rare)"
            | "Exalted Orb"
            | "Chaos Orb"
            | "Chaos Orb (PoE1 Reroll)"
            | "Orb of Annulment"
            | "Orb of Annulment (Magic)"
    )
}

fn find_exact(acts: &[IndexedAction], candidates: &[&str]) -> Option<usize> {
    for &name in candidates {
        if let Some(idx) = acts.iter().position(|a| a.name == name) {
            return Some(idx);
        }
    }
    None
}

fn find_reset(acts: &[IndexedAction]) -> Option<usize> {
    acts.iter().position(|a| a.is_reset)
}

/// Bitmask of target clauses still needed (required targets not yet hit, plus any targets
/// inside unsatisfied `at_least_masks` groups).
fn missing_target_mask(pool: &ModPool, state: &CraftState) -> u8 {
    let mut mask = pool.goal.required_mask & !state.target_mask;
    for &(k, grp_mask) in &pool.goal.at_least_masks {
        if ((state.target_mask & grp_mask).count_ones() as usize) < k {
            mask |= grp_mask & !state.target_mask;
        }
    }
    mask
}

/// Determine whether the item still needs at least one prefix target and/or suffix target.
fn missing_target_sides(pool: &ModPool, state: &CraftState) -> (bool, bool) {
    let mask = missing_target_mask(pool, state);
    let need_p = (mask & pool.goal.prefix_target_mask) != 0;
    let need_s = (mask & pool.goal.suffix_target_mask) != 0;
    (need_p, need_s)
}

/// Check if `state` (such as a fresh buy-in base) has enough open slots on each affix side
/// to fit all missing required target mods purely via additive slams (Exalt/Desecrate).
fn state_can_fit_required_targets_without_removal(pool: &ModPool, state: &CraftState) -> bool {
    let missing_req = pool.goal.required_mask & !state.target_mask;
    let missing_req_p = (missing_req & pool.goal.prefix_target_mask).count_ones() as u8;
    let missing_req_s = (missing_req & pool.goal.suffix_target_mask).count_ones() as u8;
    let open_p = state.open_p_for_rare_cap(pool.max_prefixes);
    let open_s = state.open_s_for_rare_cap(pool.max_suffixes);
    open_p >= missing_req_p && open_s >= missing_req_s
}

/// Rule selector for [`HumanStrategy::PureChaosSpam`].
fn select_pure_chaos_spam_action(
    pool: &ModPool,
    state: &CraftState,
    acts: &[IndexedAction],
) -> Option<usize> {
    if pool.is_permanently_bricked(state) {
        return None;
    }

    match state.rarity {
        ItemRarity::Normal => find_exact(
            acts,
            &[
                "Orb of Transmutation",
                "Orb of Alchemy",
                "Greater Orb of Transmutation",
                "Perfect Orb of Transmutation",
            ],
        ),
        ItemRarity::Magic => {
            if state.open_p_for_rarity() > 0 || state.open_s_for_rarity() > 0 {
                find_exact(
                    acts,
                    &[
                        "Orb of Augmentation",
                        "Greater Orb of Augmentation",
                        "Perfect Orb of Augmentation",
                        "Regal Orb",
                        "Orb of Alchemy (Magic -> 4-mod Rare)",
                    ],
                )
            } else {
                find_exact(
                    acts,
                    &[
                        "Regal Orb",
                        "Greater Regal Orb",
                        "Perfect Regal Orb",
                        "Orb of Alchemy (Magic -> 4-mod Rare)",
                    ],
                )
            }
        }
        ItemRarity::Rare => {
            let open_p = state.open_p_for_rare_cap(pool.max_prefixes);
            let open_s = state.open_s_for_rare_cap(pool.max_suffixes);
            if open_p + open_s > 0 {
                // Exalt open slots (preferring basic/Greater Exalt with NO Omens).
                find_exact(
                    acts,
                    &[
                        "Exalted Orb",
                        "Greater Exalted Orb",
                        "Perfect Exalted Orb",
                    ],
                )
            } else {
                // Full Rare: spam plain Chaos Orb (never Desecrates, Annuls, or Restarts!).
                find_exact(
                    acts,
                    &[
                        "Chaos Orb",
                        "Chaos Orb (PoE1 Reroll)",
                        "Greater Chaos Orb",
                        "Perfect Chaos Orb",
                    ],
                )
            }
        }
    }
}

/// Rule selector for [`HumanStrategy::RedditVolumeExaltDesecrate`].
fn select_reddit_exalt_desecrate_action(
    pool: &ModPool,
    state: &CraftState,
    acts: &[IndexedAction],
    restart_fits_targets: bool,
) -> Option<usize> {
    if pool.is_permanently_bricked(state) {
        return find_reset(acts);
    }

    match state.rarity {
        ItemRarity::Normal => find_exact(
            acts,
            &[
                "Greater Orb of Transmutation",
                "Orb of Transmutation",
                "Orb of Alchemy",
                "Perfect Orb of Transmutation",
            ],
        ),
        ItemRarity::Magic => {
            if state.open_p_for_rarity() > 0 || state.open_s_for_rarity() > 0 {
                find_exact(
                    acts,
                    &[
                        "Greater Orb of Augmentation",
                        "Orb of Augmentation",
                        "Perfect Orb of Augmentation",
                        "Greater Regal Orb",
                        "Regal Orb",
                    ],
                )
            } else {
                find_exact(
                    acts,
                    &[
                        "Greater Regal Orb",
                        "Regal Orb",
                        "Perfect Regal Orb",
                        "Orb of Alchemy (Magic -> 4-mod Rare)",
                    ],
                )
            }
        }
        ItemRarity::Rare => {
            let open_p = state.open_p_for_rare_cap(pool.max_prefixes);
            let open_s = state.open_s_for_rare_cap(pool.max_suffixes);
            let open_total = open_p + open_s;
            let (need_p, need_s) = missing_target_sides(pool, state);

            if open_total >= 2 {
                find_exact(
                    acts,
                    &[
                        "Greater Exalted Orb + Greater Exaltation",
                        "Greater Exalted Orb",
                        "Exalted Orb + Greater Exaltation",
                        "Exalted Orb",
                        "Perfect Exalted Orb + Greater Exaltation",
                        "Perfect Exalted Orb",
                    ],
                )
            } else if open_total == 1 && !state.has_desecrated() {
                // Desecrate the final open slot using a Preserved Bone (no Ancient / Echoes / Lich).
                let preferred_side = if need_p && open_p > 0 {
                    Some("Prefix")
                } else if need_s && open_s > 0 {
                    Some("Suffix")
                } else {
                    None
                };
                if let Some(side_kw) = preferred_side {
                    if let Some(idx) = acts.iter().position(|a| {
                        a.name.starts_with("Desecrate ")
                            && a.name.contains(side_kw)
                            && !a.name.contains("6-mod")
                            && !a.name.contains("Abyssal Echoes")
                            && !a.name.contains("Omen of the")
                    }) {
                        return Some(idx);
                    }
                }
                if let Some(idx) = acts.iter().position(|a| {
                    a.name.starts_with("Desecrate ")
                        && !a.name.contains("6-mod")
                        && !a.name.contains("Abyssal Echoes")
                        && !a.name.contains("Omen of the")
                }) {
                    return Some(idx);
                }
                find_exact(
                    acts,
                    &["Greater Exalted Orb", "Exalted Orb", "Perfect Exalted Orb"],
                )
            } else if open_total == 1 {
                // Already has a desecrated mod with 1 open slot: slam Greater Exalt to finish/brick.
                find_exact(
                    acts,
                    &["Greater Exalted Orb", "Exalted Orb", "Perfect Exalted Orb"],
                )
                .or_else(|| find_reset(acts))
            } else {
                // Full bricked Rare (open_total == 0, missing targets):
                // Restart from fresh base if restarting can reach the goal; otherwise Annul/Chaos.
                if restart_fits_targets {
                    if let Some(r) = find_reset(acts) {
                        return Some(r);
                    }
                }
                find_exact(
                    acts,
                    &[
                        "Orb of Annulment",
                        "Greater Chaos Orb",
                        "Chaos Orb",
                        "Chaos Orb (PoE1 Reroll)",
                        "Perfect Chaos Orb",
                    ],
                )
                .or_else(|| find_reset(acts))
            }
        }
    }
}

/// Rule selector for [`HumanStrategy::OverSplurgeWhale`].
fn select_over_splurge_whale_action(
    pool: &ModPool,
    state: &CraftState,
    acts: &[IndexedAction],
) -> Option<usize> {
    if pool.is_permanently_bricked(state) {
        return find_reset(acts);
    }

    match state.rarity {
        ItemRarity::Normal => find_exact(
            acts,
            &[
                "Perfect Orb of Transmutation",
                "Greater Orb of Transmutation",
                "Orb of Transmutation",
                "Orb of Alchemy",
            ],
        ),
        ItemRarity::Magic => {
            if state.open_p_for_rarity() > 0 || state.open_s_for_rarity() > 0 {
                find_exact(
                    acts,
                    &[
                        "Perfect Orb of Augmentation",
                        "Greater Orb of Augmentation",
                        "Orb of Augmentation",
                        "Perfect Regal Orb",
                        "Greater Regal Orb",
                        "Regal Orb",
                    ],
                )
            } else {
                let (need_p, need_s) = missing_target_sides(pool, state);
                let mut prefs: Vec<&str> = Vec::new();
                prefs.push("Perfect Regal Orb + Homogenising Coronation");
                if need_p && !need_s {
                    prefs.push("Perfect Regal Orb + Sinistral Coronation");
                } else if need_s && !need_p {
                    prefs.push("Perfect Regal Orb + Dextral Coronation");
                }
                prefs.extend_from_slice(&[
                    "Perfect Regal Orb",
                    "Greater Regal Orb + Homogenising Coronation",
                    "Greater Regal Orb",
                    "Regal Orb",
                ]);
                find_exact(acts, &prefs)
            }
        }
        ItemRarity::Rare => {
            let open_p = state.open_p_for_rare_cap(pool.max_prefixes);
            let open_s = state.open_s_for_rare_cap(pool.max_suffixes);
            let open_total = open_p + open_s;
            let (need_p, need_s) = missing_target_sides(pool, state);
            let needed_side_open =
                (need_p && open_p > 0) || (need_s && open_s > 0) || (!need_p && !need_s && open_total > 0);

            // 1. Final open slot on a needed side with no Desecrated mod yet -> Ancient Bone + Abyssal Echoes!
            if open_total == 1 && !state.has_desecrated() && needed_side_open {
                let side_kw = if need_p && open_p > 0 {
                    Some("Prefix")
                } else if need_s && open_s > 0 {
                    Some("Suffix")
                } else {
                    None
                };
                if let Some(idx) = find_whale_desecrate(acts, side_kw) {
                    return Some(idx);
                }
            }

            // 2. Open slot(s) on a needed side -> Perfect Exalted Orb!
            if needed_side_open {
                let mut prefs: Vec<&str> = Vec::new();
                if need_p && !need_s && open_p > 0 && open_s > 0 {
                    prefs.extend_from_slice(&[
                        "Perfect Exalted Orb + Sinistral + Homogenising",
                        "Perfect Exalted Orb + Sinistral",
                        "Perfect Exalted Orb",
                        "Greater Exalted Orb + Sinistral",
                        "Greater Exalted Orb",
                        "Exalted Orb",
                    ]);
                } else if need_s && !need_p && open_s > 0 && open_p > 0 {
                    prefs.extend_from_slice(&[
                        "Perfect Exalted Orb + Dextral + Homogenising",
                        "Perfect Exalted Orb + Dextral",
                        "Perfect Exalted Orb",
                        "Greater Exalted Orb + Dextral",
                        "Greater Exalted Orb",
                        "Exalted Orb",
                    ]);
                } else {
                    if open_total >= 2 {
                        prefs.push("Perfect Exalted Orb + Greater Exaltation + Homogenising");
                        prefs.push("Perfect Exalted Orb + Greater Exaltation");
                    }
                    prefs.extend_from_slice(&[
                        "Perfect Exalted Orb + Homogenising",
                        "Perfect Exalted Orb",
                        "Greater Exalted Orb + Greater Exaltation",
                        "Greater Exalted Orb",
                        "Exalted Orb",
                    ]);
                }
                if let Some(idx) = find_exact(acts, &prefs) {
                    return Some(idx);
                }
            }

            // 3. Needed side is full: if holding a non-target Desecrated mod whose removal via
            //    Omen of Light actually frees a slot for an unblocked missing target (or clears
            //    a Desecrated BlockedTarget itself), whale burns Omen of Light to loop Ancient
            //    Desecrate + Abyssal Echoes.
            let missing_mask = missing_target_mask(pool, state);
            let unblocked_missing_p =
                (missing_mask & pool.goal.prefix_target_mask & !state.blocked_target_mask) != 0;
            let unblocked_missing_s =
                (missing_mask & pool.goal.suffix_target_mask & !state.blocked_target_mask) != 0;
            let useful_light_clear = match state.desecrated {
                DesecratedSlot::BlockedTarget { idx, .. } => (missing_mask & (1 << idx)) != 0,
                DesecratedSlot::JunkPrefix { .. } => unblocked_missing_p,
                DesecratedSlot::JunkSuffix { .. } => unblocked_missing_s,
                DesecratedSlot::None | DesecratedSlot::Target(_) => false,
            };
            if useful_light_clear {
                if let Some(idx) = find_exact(acts, &["Orb of Annulment + Omen of Light"]) {
                    return Some(idx);
                }
            }

            // 4. Rolling full/blocked Rare -> Perfect Chaos Orb (+ Whittling / Erasure when available)!
            let mut chaos_prefs: Vec<&str> = Vec::new();
            if need_p && !need_s {
                if state.junk_p_low > 0 {
                    chaos_prefs.push("Perfect Chaos Orb + Whittling + Sinistral Erasure");
                }
                chaos_prefs.push("Perfect Chaos Orb + Sinistral Erasure");
                if state.junk_p_low > 0 {
                    chaos_prefs.push("Perfect Chaos Orb + Whittling");
                }
                chaos_prefs.push("Perfect Chaos Orb");
                if state.junk_p_low > 0 {
                    chaos_prefs.push("Greater Chaos Orb + Whittling + Sinistral Erasure");
                }
                chaos_prefs.push("Greater Chaos Orb + Sinistral Erasure");
                if state.junk_p_low > 0 {
                    chaos_prefs.push("Greater Chaos Orb + Whittling");
                }
                chaos_prefs.push("Greater Chaos Orb");
                chaos_prefs.push("Chaos Orb");
            } else if need_s && !need_p {
                if state.junk_s_low > 0 {
                    chaos_prefs.push("Perfect Chaos Orb + Whittling + Dextral Erasure");
                }
                chaos_prefs.push("Perfect Chaos Orb + Dextral Erasure");
                if state.junk_s_low > 0 {
                    chaos_prefs.push("Perfect Chaos Orb + Whittling");
                }
                chaos_prefs.push("Perfect Chaos Orb");
                if state.junk_s_low > 0 {
                    chaos_prefs.push("Greater Chaos Orb + Whittling + Dextral Erasure");
                }
                chaos_prefs.push("Greater Chaos Orb + Dextral Erasure");
                if state.junk_s_low > 0 {
                    chaos_prefs.push("Greater Chaos Orb + Whittling");
                }
                chaos_prefs.push("Greater Chaos Orb");
                chaos_prefs.push("Chaos Orb");
            } else {
                if state.junk_p_low > 0 || state.junk_s_low > 0 {
                    chaos_prefs.push("Perfect Chaos Orb + Whittling");
                }
                chaos_prefs.push("Perfect Chaos Orb");
                if state.junk_p_low > 0 || state.junk_s_low > 0 {
                    chaos_prefs.push("Greater Chaos Orb + Whittling");
                }
                chaos_prefs.push("Greater Chaos Orb");
                chaos_prefs.push("Chaos Orb");
            }

            find_exact(acts, &chaos_prefs).or_else(|| {
                find_exact(
                    acts,
                    &[
                        "Perfect Exalted Orb",
                        "Greater Exalted Orb",
                        "Exalted Orb",
                        "Orb of Annulment",
                    ],
                )
            })
        }
    }
}

fn find_whale_desecrate(acts: &[IndexedAction], side_kw: Option<&str>) -> Option<usize> {
    let matches_side = |name: &str| side_kw.is_none_or(|kw| name.contains(kw));
    // Priority: Ancient + Echoes > Ancient > Preserved + Echoes > Preserved (never 6-mod swap here).
    let tiers: &[(bool, bool)] = &[(true, true), (true, false), (false, true), (false, false)];
    for &(want_ancient, want_echo) in tiers {
        if let Some(idx) = acts.iter().position(|a| {
            let is_ancient = a.name.starts_with("Ancient Desecrate ");
            let is_preserved = a.name.starts_with("Desecrate ");
            let is_echo = a.name.contains("Abyssal Echoes");
            let ok_tier = if want_ancient { is_ancient } else { is_preserved };
            ok_tier
                && is_echo == want_echo
                && !a.name.contains("6-mod")
                && !a.name.contains("Omen of the")
                && matches_side(&a.name)
        }) {
            return Some(idx);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Exact Proper-Policy Reachability & Envelope Coverage Helpers
// ---------------------------------------------------------------------------

/// Compute the exact boolean mask of states from which following the single-action policy
/// `chosen` reaches a goal with probability 1 (finite-chain properness fixed point).
fn compute_proper_mask(graph: &MdpGraph, chosen: &[Option<usize>]) -> Vec<bool> {
    let n = graph.num_states();
    let mut active = vec![true; n];

    // Precompute non-goal states missing an action.
    for s in 0..n {
        if !graph.is_goal[s] && chosen[s].is_none() {
            active[s] = false;
        }
    }

    loop {
        // 1. Backward BFS from goals restricted to `active` states along `chosen`.
        let mut rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for s in 0..n {
            if graph.is_goal[s] || !active[s] {
                continue;
            }
            let Some(ai) = chosen[s] else {
                continue;
            };
            match &graph.actions[s][ai].transition {
                IndexedTransition::Standard(edges) => {
                    for &(nid, p) in edges {
                        if p > 0.0 && active[nid] {
                            rev_adj[nid].push(s);
                        }
                    }
                }
                IndexedTransition::ChoiceReveal(draws)
                | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                    for (p, opts) in draws {
                        if *p > 0.0 {
                            for &nid in opts {
                                if active[nid] {
                                    rev_adj[nid].push(s);
                                }
                            }
                        }
                    }
                }
            }
        }

        let mut has_path = vec![false; n];
        let mut q = VecDeque::new();
        for s in 0..n {
            if graph.is_goal[s] {
                has_path[s] = true;
                q.push_back(s);
            }
        }
        while let Some(u) = q.pop_front() {
            for &pred in &rev_adj[u] {
                if !has_path[pred] && active[pred] {
                    has_path[pred] = true;
                    q.push_back(pred);
                }
            }
        }

        let mut changed = false;
        for s in 0..n {
            if active[s] && !has_path[s] {
                active[s] = false;
                changed = true;
            }
        }

        // 2. Prune any active non-goal state whose chosen action can leak outside `active`.
        for s in 0..n {
            if graph.is_goal[s] || !active[s] {
                continue;
            }
            let Some(ai) = chosen[s] else {
                active[s] = false;
                changed = true;
                continue;
            };
            let all_safe = match &graph.actions[s][ai].transition {
                IndexedTransition::Standard(edges) => {
                    edges.iter().all(|&(nid, p)| p <= 0.0 || active[nid])
                }
                IndexedTransition::ChoiceReveal(draws)
                | IndexedTransition::ChoiceRevealWithReroll(draws) => draws
                    .iter()
                    .all(|(p, opts)| *p <= 0.0 || opts.iter().any(|&nid| active[nid])),
            };
            if !all_safe {
                active[s] = false;
                changed = true;
            }
        }

        if !changed {
            break;
        }
    }

    active
}

/// Forward BFS of states reachable from `graph.start_id` under `chosen`.
fn reachable_under_policy(graph: &MdpGraph, chosen: &[Option<usize>]) -> Vec<bool> {
    let n = graph.num_states();
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    visited[graph.start_id] = true;
    q.push_back(graph.start_id);

    while let Some(s) = q.pop_front() {
        if graph.is_goal[s] {
            continue;
        }
        let Some(ai) = chosen[s] else {
            continue;
        };
        match &graph.actions[s][ai].transition {
            IndexedTransition::Standard(edges) => {
                for &(nid, p) in edges {
                    if p > 0.0 && !visited[nid] {
                        visited[nid] = true;
                        q.push_back(nid);
                    }
                }
            }
            IndexedTransition::ChoiceReveal(draws)
            | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                for (p, opts) in draws {
                    if *p > 0.0 {
                        for &nid in opts {
                            if !visited[nid] {
                                visited[nid] = true;
                                q.push_back(nid);
                            }
                        }
                    }
                }
            }
        }
    }
    visited
}

fn action_all_targets_equal_or_unsolvable(
    act: &IndexedAction,
    s: usize,
    opt_sol: &PolicySolution,
) -> bool {
    match &act.transition {
        IndexedTransition::Standard(edges) => edges
            .iter()
            .all(|&(nid, p)| p <= 0.0 || nid == s || !opt_sol.values[nid].is_finite()),
        IndexedTransition::ChoiceReveal(draws)
        | IndexedTransition::ChoiceRevealWithReroll(draws) => draws.iter().all(|(p, opts)| {
            *p <= 0.0
                || opts
                    .iter()
                    .all(|&nid| nid == s || !opt_sol.values[nid].is_finite())
        }),
    }
}

/// Fraction (0..=100) of non-goal states in the solved human policy's reachable envelope
/// where the strict human rule applied without fallback relaxation.
fn compute_envelope_rule_coverage_pct(
    graph: &MdpGraph,
    sol: &PolicySolution,
    relaxed: &[bool],
) -> f64 {
    let n = graph.num_states();
    let mut visited = vec![false; n];
    let mut q = VecDeque::new();
    visited[graph.start_id] = true;
    q.push_back(graph.start_id);

    let mut total_non_goal = 0usize;
    let mut strict_non_goal = 0usize;

    while let Some(s) = q.pop_front() {
        if graph.is_goal[s] {
            continue;
        }
        total_non_goal += 1;
        if !relaxed[s] {
            strict_non_goal += 1;
        }
        if let Some(ai) = sol.policy[s] {
            let edges = linearize_action(&graph.actions[s][ai], &sol.values);
            for (nid, p) in edges {
                if p > 0.0 && !visited[nid] {
                    visited[nid] = true;
                    q.push_back(nid);
                }
            }
        }
    }

    if total_non_goal == 0 {
        100.0
    } else {
        100.0 * strict_non_goal as f64 / total_non_goal as f64
    }
}

// ---------------------------------------------------------------------------
// GitHub-Flavored Markdown Report Formatter
// ---------------------------------------------------------------------------

fn escape_md(s: &str) -> String {
    s.replace('|', "\\|")
}

fn fmt_div(v: f64) -> String {
    if !v.is_finite() {
        "INF".to_string()
    } else if v.abs() >= 1000.0 {
        format!("{v:.1}")
    } else {
        format!("{v:.2}")
    }
}

fn fmt_pct(v: f64) -> String {
    if !v.is_finite() {
        "INF".to_string()
    } else if v.abs() >= 1000.0 {
        format!("{v:+.0}%")
    } else {
        format!("{v:+.1}%")
    }
}

fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

/// Format a slice of [`HumanRegretRow`]s as a GitHub-flavored Markdown audit report
/// sorted by `(craft_id, buy_in_name)` and descending Divine regret, plus median/max
/// summary statistics overall and per strategy.
pub fn format_human_regret_markdown(rows: &[HumanRegretRow]) -> String {
    let mut sorted: Vec<&HumanRegretRow> = rows.iter().collect();
    sorted.sort_by(|a, b| {
        a.craft_id
            .cmp(&b.craft_id)
            .then_with(|| a.buy_in_name.cmp(&b.buy_in_name))
            .then_with(|| b.applicable.cmp(&a.applicable))
            .then_with(|| b.regret_div.total_cmp(&a.regret_div))
            .then_with(|| a.strategy.as_str().cmp(b.strategy.as_str()))
    });

    let mut out = String::new();
    out.push_str("# Human-vs-MDP Crafting Regret Audit (PoE2 1.0.0)\n\n");
    out.push_str(
        "| Craft | Buy-In | Strategy | Mode | App | MDP EV (div) | Human EV (div) | Regret (div) | Regret % | Rule Cov % | Concrete MDP / Human (div) |\n",
    );
    out.push_str(
        "| --- | --- | --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );

    for r in &sorted {
        let app_str = if r.applicable { "yes" } else { "n/a" };
        let human_str = if !r.applicable {
            "-".to_string()
        } else {
            fmt_div(r.human_ev_div)
        };
        let regret_div_str = if !r.applicable {
            "-".to_string()
        } else if r.regret_div.is_finite() {
            format!("+{}", fmt_div(r.regret_div))
        } else {
            "INF (UNREACHABLE)".to_string()
        };
        let regret_pct_str = if !r.applicable {
            "-".to_string()
        } else {
            fmt_pct(r.regret_pct)
        };
        let cov_str = if !r.applicable {
            "-".to_string()
        } else {
            format!("{:.1}%", r.rule_coverage_pct)
        };
        let concrete_str = match (r.concrete_mdp_ev_div, r.concrete_human_ev_div) {
            (Some(cm), Some(ch)) => format!("{} / {}", fmt_div(cm), fmt_div(ch)),
            (Some(cm), None) => format!("{} / -", fmt_div(cm)),
            _ => "-".to_string(),
        };

        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |\n",
            escape_md(&r.craft_id),
            escape_md(&r.buy_in_name),
            escape_md(r.strategy.label()),
            escape_md(r.strategy.mode_label()),
            app_str,
            fmt_div(r.mdp_optimal_ev_div),
            human_str,
            regret_div_str,
            regret_pct_str,
            cov_str,
            concrete_str,
        ));
    }

    // Aggregate summary statistics over applicable finite rows.
    let finite_app: Vec<&HumanRegretRow> = sorted
        .iter()
        .copied()
        .filter(|r| r.applicable && r.regret_div.is_finite())
        .collect();
    let unreachable_app = sorted
        .iter()
        .filter(|r| r.applicable && !r.regret_div.is_finite())
        .count();
    let not_app = sorted.iter().filter(|r| !r.applicable).count();

    out.push_str("\n## Summary Statistics\n\n");
    out.push_str(&format!(
        "- **Evaluated Rows**: {} total ({} applicable finite, {} applicable unreachable/infinite, {} not applicable)\n",
        rows.len(),
        finite_app.len(),
        unreachable_app,
        not_app
    ));

    if !finite_app.is_empty() {
        let div_vals: Vec<f64> = finite_app.iter().map(|r| r.regret_div).collect();
        let pct_vals: Vec<f64> = finite_app.iter().map(|r| r.regret_pct).collect();
        let med_div = median(&div_vals);
        let med_pct = median(&pct_vals);

        let max_div_row = finite_app
            .iter()
            .max_by(|a, b| a.regret_div.total_cmp(&b.regret_div))
            .unwrap();
        let max_pct_row = finite_app
            .iter()
            .max_by(|a, b| a.regret_pct.total_cmp(&b.regret_pct))
            .unwrap();

        out.push_str(&format!(
            "- **Median Regret (Applicable Finite)**: **+{} div** (**{}**)\n",
            fmt_div(med_div),
            fmt_pct(med_pct)
        ));
        out.push_str(&format!(
            "- **Max Regret (Divines)**: **+{} div** (`{}` / `{}` — {})\n",
            fmt_div(max_div_row.regret_div),
            max_div_row.craft_id,
            max_div_row.buy_in_name,
            max_div_row.strategy.label()
        ));
        out.push_str(&format!(
            "- **Max Regret (%)**: **{}** (`{}` / `{}` — {})\n",
            fmt_pct(max_pct_row.regret_pct),
            max_pct_row.craft_id,
            max_pct_row.buy_in_name,
            max_pct_row.strategy.label()
        ));

        out.push_str("\n### Per-Strategy Regret Breakdown\n\n");
        out.push_str(
            "| Strategy | Mode | Applicable | Median Regret (div) | Median Regret % | Max Regret (div) |\n",
        );
        out.push_str("| --- | --- | ---: | ---: | ---: | ---: |\n");
        for &strat in HumanStrategy::ALL {
            let s_rows: Vec<&HumanRegretRow> = finite_app
                .iter()
                .copied()
                .filter(|r| r.strategy == strat)
                .collect();
            let s_inf = sorted
                .iter()
                .filter(|r| r.strategy == strat && r.applicable && !r.regret_div.is_finite())
                .count();
            if s_rows.is_empty() && s_inf == 0 {
                continue;
            }
            let app_total = s_rows.len() + s_inf;
            if s_rows.is_empty() {
                out.push_str(&format!(
                    "| {} | {} | {} | INF | INF | INF |\n",
                    strat.label(),
                    strat.mode_label(),
                    app_total
                ));
            } else {
                let s_divs: Vec<f64> = s_rows.iter().map(|r| r.regret_div).collect();
                let s_pcts: Vec<f64> = s_rows.iter().map(|r| r.regret_pct).collect();
                let s_max = s_divs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let max_str = if s_inf > 0 {
                    format!("INF (max finite +{})", fmt_div(s_max))
                } else {
                    format!("+{}", fmt_div(s_max))
                };
                out.push_str(&format!(
                    "| {} | {} | {} | +{} | {} | {} |\n",
                    strat.label(),
                    strat.mode_label(),
                    app_total,
                    fmt_div(median(&s_divs)),
                    fmt_pct(median(&s_pcts)),
                    max_str,
                ));
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::data::repoe::{PriceTable, RepoeDataset};
    use crate::data::spec::{CraftSpec, CraftingMethod, GameMode};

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
    fn test_human_regret_audit_core_poe2_crafts() {
        let mut all_rows: Vec<HumanRegretRow> = Vec::new();

        // 1. Haunted Katla Gloves — Fractured Haunted 4-mod (+ 200-rollout concrete cross-check on PureChaosSpam)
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
            let base = &spec.buy_in_bases[0];
            let start_state = pool
                .state_from_buy_in_base(base, &spec, track_w, track_h)
                .expect("gloves start state");
            let engine = ActionEngine::new(
                &dataset,
                &pool,
                &spec,
                prices.clone(),
                start_state,
                base.cost,
            );
            let graph = MdpGraph::build_with_limit(&pool, &engine, start_state, None);
            let opt_sol = solve_policy_iteration(&graph).expect("solve gloves MDP");

            let mut rows = evaluate_human_regret_on_graph(
                "poe2_gloves_haunted_katla",
                &base.name,
                &pool,
                &graph,
                &opt_sol,
                HumanStrategy::ALL,
            );

            // Cross-check PureChaosSpam vs MDP optimal on concrete items (200 rollouts).
            let concrete_rows = evaluate_human_regret_with_concrete(
                "poe2_gloves_haunted_katla",
                &dataset,
                &pool,
                &spec,
                &engine,
                base,
                &graph,
                &opt_sol,
                &[HumanStrategy::PureChaosSpam],
                200,
                42,
            );
            assert_eq!(concrete_rows.len(), 1);
            let c_row = &concrete_rows[0];
            assert!(
                c_row.concrete_mdp_ev_div.is_some() && c_row.concrete_human_ev_div.is_some(),
                "expected concrete simulator cross-check values for PureChaosSpam on Haunted Katla Gloves"
            );
            let c_mdp = c_row.concrete_mdp_ev_div.unwrap();
            let c_hum = c_row.concrete_human_ev_div.unwrap();
            assert!(
                c_hum > c_mdp,
                "concrete simulator should confirm PureChaosSpam ({c_hum:.2}d) costs more than MDP optimal ({c_mdp:.2}d)"
            );
            if let Some(target_row) = rows
                .iter_mut()
                .find(|r| r.strategy == HumanStrategy::PureChaosSpam)
            {
                target_row.concrete_mdp_ev_div = c_row.concrete_mdp_ev_div;
                target_row.concrete_human_ev_div = c_row.concrete_human_ev_div;
            }
            all_rows.extend(rows);
        }

        // 2 & 3. Vile Robe ES — Fractured T1 Flat ES (exact) & Clean Normal (cap 2000)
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

            for &(base_idx, limit) in &[(3usize, None), (0usize, Some(2_000usize))] {
                let base = &spec.buy_in_bases[base_idx];
                let start_state = pool
                    .state_from_buy_in_base(base, &spec, track_w, track_h)
                    .expect("vile robe start state");
                let engine = ActionEngine::new(
                    &dataset,
                    &pool,
                    &spec,
                    prices.clone(),
                    start_state,
                    base.cost,
                );
                let graph = MdpGraph::build_with_limit(&pool, &engine, start_state, limit);
                let opt_sol = solve_policy_iteration(&graph).expect("solve vile robe MDP");
                let rows = evaluate_human_regret_on_graph(
                    "poe2_vile_robe_es",
                    &base.name,
                    &pool,
                    &graph,
                    &opt_sol,
                    HumanStrategy::ALL,
                );
                all_rows.extend(rows);
            }
        }

        // 4. Gemini Bow Magic T1 %Phys (pruned exact 3,363 states)
        {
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
            let base = &spec.buy_in_bases[1];
            let start_state = pool
                .state_from_buy_in_base(base, &spec, track_w, track_h)
                .expect("gemini bow start state");
            let engine = ActionEngine::new(
                &dataset,
                &pool,
                &spec,
                prices.clone(),
                start_state,
                base.cost,
            );
            let graph = MdpGraph::build_with_limit(&pool, &engine, start_state, None);
            assert!(
                graph.num_states() >= 3_363 && graph.num_states() <= 8_000,
                "expected compact exact state space on Gemini Bow Magic T1 %Phys, got {}",
                graph.num_states()
            );
            let opt_sol = solve_policy_iteration(&graph).expect("solve gemini bow MDP");
            let rows = evaluate_human_regret_on_graph(
                "poe2_gemini_bow_phys_full_repoe",
                &base.name,
                &pool,
                &graph,
                &opt_sol,
                HumanStrategy::ALL,
            );
            all_rows.extend(rows);
        }

        assert_eq!(all_rows.len(), 4 * HumanStrategy::ALL.len());

        // Mathematical guarantee: EVERY finite row must satisfy human_ev_div >= mdp_optimal_ev_div - 1e-4!
        for row in &all_rows {
            if row.human_ev_div.is_finite() {
                assert!(
                    row.human_ev_div >= row.mdp_optimal_ev_div - 1e-4,
                    "regret lower-bound violation on {}/{}/{:?}: human={:.6} < mdp={:.6}",
                    row.craft_id,
                    row.buy_in_name,
                    row.strategy,
                    row.human_ev_div,
                    row.mdp_optimal_ev_div
                );
                assert!(
                    row.regret_div >= -1e-4,
                    "negative regret on {}/{}/{:?}: {:.6}",
                    row.craft_id,
                    row.buy_in_name,
                    row.strategy,
                    row.regret_div
                );
            }
        }

        // Verify GreedyFractureRush is inapplicable on already-fractured bases and applicable on unfractured bases.
        let frac_gloves = all_rows
            .iter()
            .find(|r| {
                r.craft_id == "poe2_gloves_haunted_katla"
                    && r.strategy == HumanStrategy::GreedyFractureRush
            })
            .unwrap();
        assert!(!frac_gloves.applicable);

        let bow_frac = all_rows
            .iter()
            .find(|r| {
                r.craft_id == "poe2_gemini_bow_phys_full_repoe"
                    && r.strategy == HumanStrategy::GreedyFractureRush
            })
            .unwrap();
        assert!(bow_frac.applicable);

        let md = format_human_regret_markdown(&all_rows);
        assert!(md.contains("Human-vs-MDP Crafting Regret Audit"));
        assert!(md.contains("Summary Statistics"));
        assert!(md.contains("Pure Chaos Spam"));
        assert!(md.contains("Greedy Fracture Rush"));
        println!("\n{md}");
    }
}
