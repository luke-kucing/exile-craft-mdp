use std::collections::BTreeMap;

use serde::Serialize;

use crate::data::repoe::{PriceTable, RepoeDataset};
use crate::data::spec::{BuyInBase, CraftSpec, CraftingMethod};
use crate::engine::actions::ActionEngine;
use crate::engine::mod_pool::ModPool;
use crate::engine::state::CraftState;
use crate::solver::graph::MdpGraph;
use crate::solver::policy_iteration::{PolicySolution, linearize_action, solve_policy_iteration};

/// Exact graph analytics computed from the solved policy's induced Markov chain `G_{pi*}`.
#[derive(Debug, Clone, Serialize)]
pub struct PolicyAnalytics {
    /// Expected number of visits `mu[s]` to every state before reaching a goal.
    pub visit_counts: Vec<f64>,
    /// Exact expected action uses and total spend per action name (the "shopping list").
    pub shopping_list: Vec<ActionUsage>,
    /// Cost attribution grouped by target hit milestone (`0 hits`, `1 hit`, ...).
    pub cost_by_milestone: Vec<(usize, f64, f64)>,
    /// Top cost-bottleneck states `(state_id, expected_visits, expected_spend, action_name)`.
    pub top_bottlenecks: Vec<(usize, f64, f64, String)>,
    /// Total expected steps before hitting the goal.
    pub total_expected_steps: f64,
    /// Cross-check sum of `mu[s] * cost[s]` (should match `V*(start)` closely).
    pub total_attributed_cost: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActionUsage {
    pub action_name: String,
    pub expected_uses: f64,
    pub expected_spend: f64,
    pub share_of_cost_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AblationEntry {
    pub method: CraftingMethod,
    pub ev_without: Option<f64>,
    /// Positive value = how many divines this mechanic SAVES.
    pub savings: Option<f64>,
}

/// Solve the adjoint occupancy system `(I - P_pi^T) * mu = e_start` for exact expected visit counts
/// and derive the exact currency shopping list, milestone breakdown, and bottleneck states.
pub fn analyze_policy(
    graph: &MdpGraph,
    sol: &PolicySolution,
    pool: &ModPool,
) -> PolicyAnalytics {
    let n = graph.num_states();
    let mut out_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut self_p = vec![0.0f64; n];
    let mut in_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];

    for s in 0..n {
        if graph.is_goal[s] {
            continue;
        }
        let Some(ai) = sol.policy[s] else {
            continue;
        };
        let row = linearize_action(&graph.actions[s][ai], &sol.values);
        for (nid, p) in row {
            if nid == s {
                self_p[s] += p;
            } else if !graph.is_goal[nid] {
                out_edges[s].push((nid, p));
                in_edges[nid].push((s, p));
            }
        }
    }

    // Gauss-Seidel on `(1 - self_p[s]) * mu[s] = (s == start) + sum_{u -> s} mu[u] * P(u, s)`
    let mut mu = vec![0.0f64; n];
    mu[graph.start_id] = 1.0 / (1.0 - self_p[graph.start_id]).max(1e-12);

    for _ in 0..10_000 {
        let mut max_diff = 0.0f64;
        for s in 0..n {
            if graph.is_goal[s] || sol.policy[s].is_none() {
                continue;
            }
            let mut inflow = if s == graph.start_id { 1.0 } else { 0.0 };
            for &(u, p) in &in_edges[s] {
                inflow += mu[u] * p;
            }
            let denom = (1.0 - self_p[s]).max(1e-12);
            let next_mu = inflow / denom;
            let diff = (next_mu - mu[s]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            mu[s] = next_mu;
        }
        if max_diff < 1e-10 {
            break;
        }
    }

    let mut action_map: BTreeMap<String, (f64, f64)> = BTreeMap::new();
    let mut milestone_map: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    let mut bottlenecks: Vec<(usize, f64, f64, String)> = Vec::new();
    let mut total_steps = 0.0;
    let mut total_cost = 0.0;

    for s in 0..n {
        if graph.is_goal[s] || mu[s] <= 1e-12 {
            continue;
        }
        let Some(ai) = sol.policy[s] else {
            continue;
        };
        let act = &graph.actions[s][ai];
        let spend = mu[s] * act.cost;
        total_steps += mu[s];
        total_cost += spend;

        let e = action_map.entry(act.name.clone()).or_insert((0.0, 0.0));
        e.0 += mu[s];
        e.1 += spend;

        let hits = pool.goal.goal_progress(&graph.states[s]);
        let me = milestone_map.entry(hits).or_insert((0.0, 0.0));
        me.0 += mu[s];
        me.1 += spend;

        bottlenecks.push((s, mu[s], spend, act.name.clone()));
    }

    let denom_cost = total_cost.max(1e-12);
    let mut shopping_list: Vec<ActionUsage> = action_map
        .into_iter()
        .map(|(name, (uses, spend))| ActionUsage {
            action_name: name,
            expected_uses: uses,
            expected_spend: spend,
            share_of_cost_pct: 100.0 * spend / denom_cost,
        })
        .collect();
    shopping_list.sort_by(|a, b| b.expected_spend.total_cmp(&a.expected_spend));

    let cost_by_milestone: Vec<(usize, f64, f64)> = milestone_map
        .into_iter()
        .map(|(hits, (visits, spend))| (hits, visits, spend))
        .collect();

    bottlenecks.sort_by(|a, b| b.2.total_cmp(&a.2));
    bottlenecks.truncate(10);

    PolicyAnalytics {
        visit_counts: mu,
        shopping_list,
        cost_by_milestone,
        top_bottlenecks: bottlenecks,
        total_expected_steps: total_steps,
        total_attributed_cost: total_cost,
    }
}

/// Measure the exact divine savings (`ΔEV`) contributed by each enabled crafting method
/// by disabling it one-by-one and re-solving the MDP.
pub fn run_mechanic_ablation(
    dataset: &RepoeDataset,
    pool: &ModPool,
    spec: &CraftSpec,
    prices: &PriceTable,
    base: &BuyInBase,
    baseline_ev: f64,
) -> Vec<AblationEntry> {
    let candidates = [
        CraftingMethod::OmenOfLight,
        CraftingMethod::OmenOfAbyssalEchoes,
        CraftingMethod::Desecration,
        CraftingMethod::Recombinator,
        CraftingMethod::OmenOfRecombination,
        CraftingMethod::HomogenisingExalt,
        CraftingMethod::HomogenisingCoronation,
        CraftingMethod::ChaosWhittling,
        CraftingMethod::FracturingOrb,
        CraftingMethod::BloodvialReforge,
        CraftingMethod::SinistralDextralOmens,
        CraftingMethod::CrystallisationOmens,
        CraftingMethod::Essence,
        CraftingMethod::PerfectTransmuteAugment,
        CraftingMethod::GreaterExalt,
        CraftingMethod::PerfectExalt,
    ];

    let mut out = Vec::new();
    for m in candidates {
        if !spec.has_method(m) {
            continue;
        }
        let mut ablated = spec.clone();
        ablated.enabled_methods.retain(|&x| x != m);

        let track_w = ablated.has_method(CraftingMethod::ChaosWhittling);
        let track_h = ablated.has_method(CraftingMethod::HomogenisingExalt)
            || ablated.has_method(CraftingMethod::HomogenisingCoronation);

        let Ok(start_state): anyhow::Result<CraftState> =
            pool.state_from_buy_in_base(base, &ablated, track_w, track_h)
        else {
            continue;
        };
        let engine = ActionEngine::new(dataset, pool, &ablated, prices.clone(), start_state, base.cost);
        let graph = MdpGraph::build(pool, &engine, start_state);
        match solve_policy_iteration(&graph) {
            Ok(sol) => {
                let ev = sol.start_cost(&graph);
                out.push(AblationEntry {
                    method: m,
                    ev_without: Some(ev),
                    savings: Some(ev - baseline_ev),
                });
            }
            Err(_) => out.push(AblationEntry {
                method: m,
                ev_without: None,
                savings: None,
            }),
        }
    }

    out.sort_by(|a, b| {
        b.savings
            .unwrap_or(f64::INFINITY)
            .total_cmp(&a.savings.unwrap_or(f64::INFINITY))
    });
    out
}
