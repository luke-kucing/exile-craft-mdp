use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use serde::Serialize;

use crate::solver::graph::{IndexedTransition, MdpGraph};
use crate::solver::risk::BudgetSurvivalSolution;

/// Empirical cost and risk distribution obtained from parallel Monte Carlo rollouts of a policy.
#[derive(Debug, Clone, Serialize)]
pub struct PolicyProfile {
    pub rollouts: usize,
    pub mean: f64,
    pub std_dev: f64,
    pub p50: f64,
    pub p90: f64,
    pub p99: f64,
    pub avg_steps: f64,
    pub avg_resets: f64,
    pub prob_within_budget: Option<f64>,
}

/// Run `rollouts` parallel Monte Carlo trajectories under a stationary policy `policy`
/// (with tie/reveal choices resolved by `values`).
pub fn profile_stationary_policy(
    graph: &MdpGraph,
    policy: &[Option<usize>],
    values: &[f64],
    rollouts: usize,
    budget: Option<f64>,
    seed: u64,
) -> PolicyProfile {
    let results: Vec<(f64, usize, usize)> = (0..rollouts)
        .into_par_iter()
        .map(|trial| {
            let mut rng = SmallRng::seed_from_u64(seed.wrapping_add(trial as u64 * 0x9E37_79B9));
            let mut s = graph.start_id;
            let mut total_cost = 0.0;
            let mut steps = 0usize;
            let mut resets = 0usize;
            let max_steps = 50_000;

            while !graph.is_goal[s] && steps < max_steps {
                let Some(ai) = policy[s] else {
                    break;
                };
                let act = &graph.actions[s][ai];
                total_cost += act.cost;
                steps += 1;
                if act.is_reset {
                    resets += 1;
                }

                s = match &act.transition {
                    IndexedTransition::Standard(edges) => sample_categorical(edges, &mut rng),
                    IndexedTransition::ChoiceReveal(draws) => {
                        let opts = sample_reveal(draws, &mut rng);
                        *opts
                            .iter()
                            .min_by(|&&a, &&b| values[a].total_cmp(&values[b]))
                            .unwrap()
                    }
                    IndexedTransition::ChoiceRevealWithReroll(draws) => {
                        let v_reroll: f64 = draws
                            .iter()
                            .map(|(p, opts)| {
                                let b = opts.iter().map(|&u| values[u]).fold(f64::INFINITY, f64::min);
                                p * b
                            })
                            .sum();
                        let opts1 = sample_reveal(draws, &mut rng);
                        let best1 = *opts1
                            .iter()
                            .min_by(|&&a, &&b| values[a].total_cmp(&values[b]))
                            .unwrap();
                        if values[best1] <= v_reroll {
                            best1
                        } else {
                            let opts2 = sample_reveal(draws, &mut rng);
                            *opts2
                                .iter()
                                .min_by(|&&a, &&b| values[a].total_cmp(&values[b]))
                                .unwrap()
                        }
                    }
                };
            }
            (total_cost, steps, resets)
        })
        .collect();

    summarize_rollouts(results, budget)
}

/// Run `rollouts` parallel Monte Carlo trajectories under a budget-dependent survival policy.
pub fn profile_budget_policy(
    graph: &MdpGraph,
    budget_sol: &BudgetSurvivalSolution,
    rollouts: usize,
    seed: u64,
) -> PolicyProfile {
    let budget = budget_sol.budget;
    let results: Vec<(f64, usize, usize, bool)> = (0..rollouts)
        .into_par_iter()
        .map(|trial| {
            let mut rng = SmallRng::seed_from_u64(seed.wrapping_add(trial as u64 * 0xBF58_476D));
            let mut s = graph.start_id;
            let mut total_cost = 0.0;
            let mut steps = 0usize;
            let mut resets = 0usize;
            let max_steps = 50_000;

            while !graph.is_goal[s] && steps < max_steps {
                let rem = budget - total_cost;
                let Some(ai) = budget_sol.action_at(s, rem) else {
                    break;
                };
                let act = &graph.actions[s][ai];
                if total_cost + act.cost > budget + 1e-9 {
                    break;
                }
                total_cost += act.cost;
                steps += 1;
                if act.is_reset {
                    resets += 1;
                }

                let next_rem = (budget - total_cost).max(0.0);
                let next_k = ((next_rem / budget_sol.step_cost).floor() as usize)
                    .min(budget_sol.buckets);
                let row = next_k * budget_sol.num_states;

                s = match &act.transition {
                    IndexedTransition::Standard(edges) => sample_categorical(edges, &mut rng),
                    IndexedTransition::ChoiceReveal(draws) => {
                        let opts = sample_reveal(draws, &mut rng);
                        *opts
                            .iter()
                            .max_by(|&&a, &&b| {
                                budget_sol.survival_prob[row + a]
                                    .total_cmp(&budget_sol.survival_prob[row + b])
                            })
                            .unwrap()
                    }
                    IndexedTransition::ChoiceRevealWithReroll(draws) => {
                        let p_reroll: f64 = draws
                            .iter()
                            .map(|(p, opts)| {
                                let b = opts
                                    .iter()
                                    .map(|&u| budget_sol.survival_prob[row + u])
                                    .fold(0.0f64, f64::max);
                                p * b
                            })
                            .sum();
                        let opts1 = sample_reveal(draws, &mut rng);
                        let best1 = *opts1
                            .iter()
                            .max_by(|&&a, &&b| {
                                budget_sol.survival_prob[row + a]
                                    .total_cmp(&budget_sol.survival_prob[row + b])
                            })
                            .unwrap();
                        if budget_sol.survival_prob[row + best1] >= p_reroll {
                            best1
                        } else {
                            let opts2 = sample_reveal(draws, &mut rng);
                            *opts2
                                .iter()
                                .max_by(|&&a, &&b| {
                                    budget_sol.survival_prob[row + a]
                                        .total_cmp(&budget_sol.survival_prob[row + b])
                                })
                                .unwrap()
                        }
                    }
                };
            }
            (total_cost, steps, resets, graph.is_goal[s])
        })
        .collect();

    let n = results.len().max(1) as f64;
    let successes = results.iter().filter(|r| r.3).count();
    let mut costs: Vec<f64> = results.iter().map(|r| r.0).collect();
    costs.sort_by(|a, b| a.total_cmp(b));
    let mean = costs.iter().sum::<f64>() / n;
    let var = costs.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / n;
    let avg_steps = results.iter().map(|r| r.1 as f64).sum::<f64>() / n;
    let avg_resets = results.iter().map(|r| r.2 as f64).sum::<f64>() / n;

    PolicyProfile {
        rollouts: results.len(),
        mean,
        std_dev: var.sqrt(),
        p50: quantile(&costs, 0.50),
        p90: quantile(&costs, 0.90),
        p99: quantile(&costs, 0.99),
        avg_steps,
        avg_resets,
        prob_within_budget: Some((successes as f64) / n),
    }
}

fn summarize_rollouts(results: Vec<(f64, usize, usize)>, budget: Option<f64>) -> PolicyProfile {
    let n = results.len().max(1) as f64;
    let mut costs: Vec<f64> = results.iter().map(|r| r.0).collect();
    costs.sort_by(|a, b| a.total_cmp(b));

    let mean = costs.iter().sum::<f64>() / n;
    let var = costs.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / n;
    let avg_steps = results.iter().map(|r| r.1 as f64).sum::<f64>() / n;
    let avg_resets = results.iter().map(|r| r.2 as f64).sum::<f64>() / n;
    let prob_within_budget = budget.map(|b| {
        let within = costs.iter().filter(|&&c| c <= b + 1e-9).count();
        (within as f64) / n
    });

    PolicyProfile {
        rollouts: results.len(),
        mean,
        std_dev: var.sqrt(),
        p50: quantile(&costs, 0.50),
        p90: quantile(&costs, 0.90),
        p99: quantile(&costs, 0.99),
        avg_steps,
        avg_resets,
        prob_within_budget,
    }
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * q).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[inline]
fn sample_categorical<R: Rng>(edges: &[(usize, f64)], rng: &mut R) -> usize {
    let u: f64 = rng.r#gen();
    let mut acc = 0.0;
    for &(nid, p) in edges {
        acc += p;
        if u <= acc {
            return nid;
        }
    }
    edges.last().map(|&(nid, _)| nid).unwrap_or(0)
}

#[inline]
fn sample_reveal<'a, R: Rng>(
    draws: &'a [(f64, smallvec::SmallVec<[usize; 3]>)],
    rng: &mut R,
) -> &'a [usize] {
    let u: f64 = rng.r#gen();
    let mut acc = 0.0;
    for (p, opts) in draws {
        acc += *p;
        if u <= acc {
            return opts.as_slice();
        }
    }
    draws.last().map(|(_, o)| o.as_slice()).unwrap_or(&[])
}
