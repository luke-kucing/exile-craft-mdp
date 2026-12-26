use anyhow::{Result, anyhow};
use serde::Serialize;

use crate::solver::graph::{IndexedAction, IndexedTransition, MdpGraph};

/// Decision at a state under the Profit-Maximization / Optimal Stopping Bellman equation:
/// `V*(s) = max(y(s), max_a [-c(a) + E[V*(s') | s, a]])`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StoppingAction {
    /// Stop crafting and sell the current item immediately for `y(s)`.
    SellNow,
    /// Continue crafting using action index `ai` in `graph.actions[s]`.
    Craft(usize),
}

/// Solution to the Profit-Maximization Optimal Stopping MDP (supports per-state resale/salvage
/// values `y(s)` from Kumo Relational or configured `SalvageRule`s).
#[derive(Debug, Clone, Serialize)]
pub struct OptimalStoppingSolution {
    /// Optimal expected terminal resale value minus future craft costs from each state (`V*(s) >= y(s)`).
    pub values: Vec<f64>,
    /// Optimal decision (`SellNow` vs. `Craft(ai)`) per state.
    pub policy: Vec<StoppingAction>,
    /// Number of Gauss-Seidel value sweeps until convergence.
    pub iterations: usize,
    /// Post-solve Bellman optimality residual `max_s |V[s] - T(V)[s]|`.
    pub bellman_residual: f64,
    /// Number of non-goal states choosing to stop and sell early.
    pub early_sell_states: usize,
}

impl OptimalStoppingSolution {
    /// Expected net profit from `graph.start_id` after paying `entry_buy_cost`.
    pub fn expected_net_profit(&self, graph: &MdpGraph, entry_buy_cost: f64) -> f64 {
        self.values[graph.start_id] - entry_buy_cost
    }
}

/// Evaluate profit-maximizing Q-value `Q(s, a) = -c(a) + E[V(s') | s, a]`.
/// For `ChoiceReveal` / `ChoiceRevealWithReroll`, picks the option MAXIMIZING `V[u]`!
#[inline]
pub fn evaluate_profit_q(act: &IndexedAction, v: &[f64]) -> f64 {
    let expected_next = match &act.transition {
        IndexedTransition::Standard(edges) => {
            let mut sum = 0.0;
            for &(nid, p) in edges {
                sum += p * v[nid];
            }
            sum
        }
        IndexedTransition::ChoiceReveal(draws) => {
            let mut sum = 0.0;
            for (p, opts) in draws {
                let best = opts
                    .iter()
                    .map(|&nid| v[nid])
                    .fold(f64::NEG_INFINITY, f64::max);
                sum += p * best;
            }
            sum
        }
        IndexedTransition::ChoiceRevealWithReroll(draws) => {
            let mut v_reroll = 0.0;
            for (p, opts) in draws {
                let best = opts
                    .iter()
                    .map(|&nid| v[nid])
                    .fold(f64::NEG_INFINITY, f64::max);
                v_reroll += p * best;
            }
            let mut sum = 0.0;
            for (p, opts) in draws {
                let best = opts
                    .iter()
                    .map(|&nid| v[nid])
                    .fold(f64::NEG_INFINITY, f64::max);
                sum += p * best.max(v_reroll);
            }
            sum
        }
    };
    expected_next - act.cost
}

/// Solve `V*(s) = max(salvage_values[s], max_a [-c(a) + E[V*(s') | s, a]])` via monotonic
/// Gauss-Seidel Value Iteration with mandatory post-solve Bellman residual verification.
///
/// Because `V_0(s) = salvage_values[s]` and `T` is monotone & bounded above by `max_s salvage_values[s]`
/// whenever actions have positive cost, convergence to the unique fixed point `V*` is guaranteed.
pub fn solve_optimal_stopping(
    graph: &MdpGraph,
    salvage_values: &[f64],
) -> Result<OptimalStoppingSolution> {
    let n = graph.num_states();
    if salvage_values.len() != n {
        return Err(anyhow!(
            "salvage_values length ({}) != graph states ({n})",
            salvage_values.len()
        ));
    }

    let mut v: Vec<f64> = salvage_values.iter().map(|&y| y.max(0.0)).collect();
    let mut policy: Vec<StoppingAction> = vec![StoppingAction::SellNow; n];

    let max_iters = 5_000;
    let tol = 1e-8;
    let mut iterations = 0usize;

    for iter in 1..=max_iters {
        iterations = iter;
        let mut max_diff = 0.0f64;

        for s in 0..n {
            let sell_v = salvage_values[s].max(0.0);
            if graph.is_goal[s] {
                v[s] = sell_v;
                policy[s] = StoppingAction::SellNow;
                continue;
            }

            let mut best_v = sell_v;
            let mut best_act = StoppingAction::SellNow;
            for (ai, act) in graph.actions[s].iter().enumerate() {
                // Skip pure restart actions if their reset cost is 0 (prevents zero-cost cycles).
                if act.is_reset && act.cost <= 0.0 {
                    continue;
                }
                let q = evaluate_profit_q(act, &v);
                if q > best_v + 1e-12 {
                    best_v = q;
                    best_act = StoppingAction::Craft(ai);
                }
            }
            let diff = (best_v - v[s]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            v[s] = best_v;
            policy[s] = best_act;
        }

        if max_diff <= tol {
            break;
        }
    }

    // Strict post-solve Bellman optimality verification
    let mut max_res = 0.0f64;
    let mut early_sell_states = 0usize;
    for s in 0..n {
        let sell_v = salvage_values[s].max(0.0);
        if graph.is_goal[s] {
            continue;
        }
        let mut best_v = sell_v;
        for act in &graph.actions[s] {
            if act.is_reset && act.cost <= 0.0 {
                continue;
            }
            let q = evaluate_profit_q(act, &v);
            if q > best_v {
                best_v = q;
            }
        }
        let err = (v[s] - best_v).abs();
        if err > max_res {
            max_res = err;
        }
        if policy[s] == StoppingAction::SellNow {
            early_sell_states += 1;
        }
    }

    if !max_res.is_finite() || max_res > 1e-4 * (1.0 + v[graph.start_id].abs()) {
        return Err(anyhow!(
            "optimal stopping failed Bellman verification after {iterations} sweeps (residual={max_res:.3e})"
        ));
    }

    Ok(OptimalStoppingSolution {
        values: v,
        policy,
        iterations,
        bellman_residual: max_res,
        early_sell_states,
    })
}

/// Evaluate a fixed stopping policy `sol` (optimized under *predicted* prices `y_hat`) against
/// *ground-truth* resale prices `true_salvage_values` to directly measure Decision Regret and
/// the Optimizer's Curse (Paper 1)!
pub fn evaluate_stopping_policy_under_true_values(
    graph: &MdpGraph,
    sol: &OptimalStoppingSolution,
    true_salvage_values: &[f64],
) -> Result<Vec<f64>> {
    let n = graph.num_states();
    if true_salvage_values.len() != n {
        return Err(anyhow!("true_salvage_values length mismatch"));
    }

    let mut v_true = true_salvage_values.to_vec();
    for _ in 0..5_000 {
        let mut max_diff = 0.0f64;
        for s in 0..n {
            let next_v = match sol.policy[s] {
                StoppingAction::SellNow => true_salvage_values[s].max(0.0),
                StoppingAction::Craft(ai) => {
                    let act = &graph.actions[s][ai];
                    // Choices inside `ChoiceReveal` follow the *predicted* `sol.values` ordering!
                    let exp_next = match &act.transition {
                        IndexedTransition::Standard(edges) => {
                            edges.iter().map(|&(nid, p)| p * v_true[nid]).sum::<f64>()
                        }
                        IndexedTransition::ChoiceReveal(draws) => draws
                            .iter()
                            .map(|(p, opts)| {
                                let chosen = *opts
                                    .iter()
                                    .max_by(|&&a, &&b| sol.values[a].total_cmp(&sol.values[b]))
                                    .unwrap();
                                p * v_true[chosen]
                            })
                            .sum(),
                        IndexedTransition::ChoiceRevealWithReroll(draws) => {
                            let pred_reroll: f64 = draws
                                .iter()
                                .map(|(p, opts)| {
                                    let b = opts
                                        .iter()
                                        .map(|&u| sol.values[u])
                                        .fold(f64::NEG_INFINITY, f64::max);
                                    p * b
                                })
                                .sum();
                            let true_reroll: f64 = draws
                                .iter()
                                .map(|(p, opts)| {
                                    let chosen = *opts
                                        .iter()
                                        .max_by(|&&a, &&b| sol.values[a].total_cmp(&sol.values[b]))
                                        .unwrap();
                                    p * v_true[chosen]
                                })
                                .sum();
                            draws
                                .iter()
                                .map(|(p, opts)| {
                                    let chosen = *opts
                                        .iter()
                                        .max_by(|&&a, &&b| sol.values[a].total_cmp(&sol.values[b]))
                                        .unwrap();
                                    if sol.values[chosen] >= pred_reroll {
                                        p * v_true[chosen]
                                    } else {
                                        p * true_reroll
                                    }
                                })
                                .sum()
                        }
                    };
                    exp_next - act.cost
                }
            };
            let diff = (next_v - v_true[s]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            v_true[s] = next_v;
        }
        if max_diff <= 1e-9 {
            break;
        }
    }
    Ok(v_true)
}
