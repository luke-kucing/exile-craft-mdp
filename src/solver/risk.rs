#[cfg(feature = "native")]
use rayon::prelude::*;

use crate::solver::graph::{IndexedAction, IndexedTransition, MdpGraph};

/// Result of solving the Risk-Averse Exponential Utility SSP:
/// `min_pi (1 / lambda) * ln E[exp(lambda * Cost_pi)]`
///
/// Computed in log-space (`W(s) = (1/lambda) * ln U(s)`) for overflow-free numerical stability.
#[derive(Debug, Clone)]
pub struct RiskAverseSolution {
    pub lambda: f64,
    pub certainty_equiv: Vec<f64>,
    pub policy: Vec<Option<usize>>,
    pub iterations: usize,
}

/// Result of Budget-Constrained Survival DP:
/// `max_pi P(Cost_pi <= budget)` using fractional linear interpolation for mixed-scale currencies.
#[derive(Debug, Clone)]
pub struct BudgetSurvivalSolution {
    pub budget: f64,
    pub buckets: usize,
    pub step_cost: f64,
    /// Flattened `P_surv[bucket * num_states + state]`.
    pub survival_prob: Vec<f64>,
    /// Optimal action at full budget `k = buckets` per state.
    pub policy_at_full_budget: Vec<Option<usize>>,
    /// Full budget-dependent policy `policy[bucket * num_states + state]`.
    pub policy_table: Vec<Option<usize>>,
    pub num_states: usize,
}

impl BudgetSurvivalSolution {
    pub fn start_survival_prob(&self, graph: &MdpGraph) -> f64 {
        self.survival_prob[self.buckets * self.num_states + graph.start_id]
    }

    pub fn start_action_name<'a>(&self, graph: &'a MdpGraph) -> Option<&'a str> {
        self.policy_at_full_budget[graph.start_id]
            .map(|ai| graph.actions[graph.start_id][ai].name.as_str())
    }

    /// Look up the optimal budget-aware action for `(state_id, remaining_budget)`.
    pub fn action_at(&self, state_id: usize, remaining_budget: f64) -> Option<usize> {
        if remaining_budget < 0.0 {
            return None;
        }
        let k = ((remaining_budget / self.step_cost).round() as usize).min(self.buckets);
        self.policy_table[k * self.num_states + state_id]
    }
}

#[inline]
fn log_exp_expectation(lambda: f64, terms: &[(f64, f64)]) -> f64 {
    let max_w = terms
        .iter()
        .map(|&(_, w)| w)
        .fold(f64::NEG_INFINITY, f64::max);
    if !max_w.is_finite() {
        return f64::INFINITY;
    }
    let mut sum = 0.0;
    for &(p, w) in terms {
        if p > 0.0 {
            sum += p * (lambda * (w - max_w)).exp();
        }
    }
    if sum <= 0.0 {
        f64::INFINITY
    } else {
        max_w + sum.ln() / lambda
    }
}

/// Solve the Risk-Averse Exponential Utility SSP in log-space via Gauss-Seidel Value Iteration.
pub fn solve_risk_averse(
    graph: &MdpGraph,
    lambda: f64,
    initial_values: &[f64],
) -> RiskAverseSolution {
    let n = graph.num_states();
    let lam = lambda.max(1e-6);

    let mut w: Vec<f64> = initial_values
        .iter()
        .enumerate()
        .map(|(s, &v)| if graph.is_goal[s] { 0.0 } else { v })
        .collect();
    let mut policy: Vec<Option<usize>> = vec![None; n];
    let mut scratch: Vec<(f64, f64)> = Vec::with_capacity(32);

    let mut iterations = 0;
    for iter in 1..=2000 {
        iterations = iter;
        let mut max_diff = 0.0f64;

        for s in 0..n {
            if graph.is_goal[s] || !w[s].is_finite() {
                continue;
            }
            let mut best_val = f64::INFINITY;
            let mut best_ai = None;

            for (ai, act) in graph.actions[s].iter().enumerate() {
                scratch.clear();
                let mut valid = true;
                match &act.transition {
                    IndexedTransition::Standard(edges) => {
                        for &(nid, p) in edges {
                            if !w[nid].is_finite() {
                                valid = false;
                                break;
                            }
                            scratch.push((p, w[nid]));
                        }
                    }
                    IndexedTransition::ChoiceReveal(draws) => {
                        for (p, opts) in draws {
                            let best_opt = opts
                                .iter()
                                .map(|&nid| w[nid])
                                .fold(f64::INFINITY, f64::min);
                            if !best_opt.is_finite() {
                                valid = false;
                                break;
                            }
                            scratch.push((*p, best_opt));
                        }
                    }
                    IndexedTransition::ChoiceRevealWithReroll(draws) => {
                        let mut d2_terms = Vec::with_capacity(draws.len());
                        for (p, opts) in draws {
                            let best_opt = opts
                                .iter()
                                .map(|&nid| w[nid])
                                .fold(f64::INFINITY, f64::min);
                            if !best_opt.is_finite() {
                                valid = false;
                                break;
                            }
                            d2_terms.push((*p, best_opt));
                        }
                        if valid {
                            let w_reroll = log_exp_expectation(lam, &d2_terms);
                            for &(p, best_opt) in &d2_terms {
                                scratch.push((p, best_opt.min(w_reroll)));
                            }
                        }
                    }
                }
                if !valid {
                    continue;
                }
                let val = act.cost + log_exp_expectation(lam, &scratch);
                if val < best_val {
                    best_val = val;
                    best_ai = Some(ai);
                }
            }

            if best_val.is_finite() {
                let diff = (best_val - w[s]).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
                w[s] = best_val;
                policy[s] = best_ai;
            }
        }

        if max_diff < 1e-8 {
            break;
        }
    }

    RiskAverseSolution {
        lambda: lam,
        certainty_equiv: w,
        policy,
        iterations,
    }
}

/// Solve the Budget-Constrained Survival MDP (`max P(cost <= budget)`) via backward DP
/// with **fractional linear interpolation** + intra-bucket Gauss-Seidel convergence!
///
/// Why fractional interpolation matters: real PoE crafts mix cheap orbs (`0.002d` Transmutes,
/// `0.012d` Exalts) with expensive omens (`1.4d` Whittling, `2.4d` Fracturing Orb). Rounding cheap
/// orbs UP to 1 whole bucket (`ceil`) wildly overprices them; interpolating linearly between
/// `floor(k - cost/step)` and `ceil(k - cost/step)` keeps all currency scales exact!
pub fn solve_budget_survival(
    graph: &MdpGraph,
    budget: f64,
    buckets: usize,
) -> BudgetSurvivalSolution {
    let n = graph.num_states();
    let k_max = buckets.max(20);
    let step = (budget / (k_max as f64)).max(1e-9);

    let mut dp = vec![0.0f64; (k_max + 1) * n];
    let mut tie_cost = vec![f64::INFINITY; (k_max + 1) * n];
    let mut pol = vec![None; (k_max + 1) * n];

    // Base case: goal states have survival probability 1.0 and 0 remaining cost at all budget levels.
    for k in 0..=k_max {
        let base = k * n;
        for s in 0..n {
            if graph.is_goal[s] {
                dp[base + s] = 1.0;
                tie_cost[base + s] = 0.0;
            }
        }
    }

    // Helper: linearly interpolated survival prob & tie-break cost at continuous budget index `rem_f`.
    #[inline]
    fn interp(arr: &[f64], n: usize, rem_f: f64, s: usize) -> f64 {
        let lo = rem_f.floor() as usize;
        let hi = rem_f.ceil() as usize;
        if lo == hi {
            arr[lo * n + s]
        } else {
            let frac = rem_f - (lo as f64);
            (1.0 - frac) * arr[lo * n + s] + frac * arr[hi * n + s]
        }
    }

    // Helper: evaluate a single action at continuous remaining budget index `rem_clamped`.
    #[inline]
    fn eval_budget_action(
        act: &IndexedAction,
        dp: &[f64],
        tie_cost: &[f64],
        n: usize,
        rem_clamped: f64,
        budget: f64,
    ) -> (f64, f64) {
        match &act.transition {
            IndexedTransition::Standard(edges) => {
                let mut p_sum = 0.0;
                let mut c_sum = 0.0;
                for &(nid, p) in edges {
                    p_sum += p * interp(dp, n, rem_clamped, nid);
                    let tc = interp(tie_cost, n, rem_clamped, nid);
                    c_sum += p * if tc.is_finite() { tc } else { budget };
                }
                (p_sum, act.cost + c_sum)
            }
            IndexedTransition::ChoiceReveal(draws) => {
                let mut p_sum = 0.0;
                let mut c_sum = 0.0;
                for (p, opts) in draws {
                    let best_nid = *opts
                        .iter()
                        .max_by(|&&a, &&b| {
                            interp(dp, n, rem_clamped, a)
                                .total_cmp(&interp(dp, n, rem_clamped, b))
                                .then_with(|| {
                                    interp(tie_cost, n, rem_clamped, b)
                                        .total_cmp(&interp(tie_cost, n, rem_clamped, a))
                                })
                        })
                        .unwrap();
                    p_sum += p * interp(dp, n, rem_clamped, best_nid);
                    let tc = interp(tie_cost, n, rem_clamped, best_nid);
                    c_sum += p * if tc.is_finite() { tc } else { budget };
                }
                (p_sum, act.cost + c_sum)
            }
            IndexedTransition::ChoiceRevealWithReroll(draws) => {
                let mut p_reroll = 0.0;
                let mut c_reroll = 0.0;
                for (p, opts) in draws {
                    let best_nid = *opts
                        .iter()
                        .max_by(|&&a, &&b| {
                            interp(dp, n, rem_clamped, a)
                                .total_cmp(&interp(dp, n, rem_clamped, b))
                        })
                        .unwrap();
                    p_reroll += p * interp(dp, n, rem_clamped, best_nid);
                    let tc = interp(tie_cost, n, rem_clamped, best_nid);
                    c_reroll += p * if tc.is_finite() { tc } else { budget };
                }
                let mut p_sum = 0.0;
                let mut c_sum = 0.0;
                for (p, opts) in draws {
                    let best_nid = *opts
                        .iter()
                        .max_by(|&&a, &&b| {
                            interp(dp, n, rem_clamped, a)
                                .total_cmp(&interp(dp, n, rem_clamped, b))
                        })
                        .unwrap();
                    let p1 = interp(dp, n, rem_clamped, best_nid);
                    if p1 >= p_reroll {
                        p_sum += p * p1;
                        let tc = interp(tie_cost, n, rem_clamped, best_nid);
                        c_sum += p * if tc.is_finite() { tc } else { budget };
                    } else {
                        p_sum += p * p_reroll;
                        c_sum += p * c_reroll;
                    }
                }
                (p_sum, act.cost + c_sum)
            }
        }
    }

    // Pre-index cheap actions (cost < step) per state so sweeps 1..31 skip expensive actions
    // whose values depend ONLY on immutable lower rows `<= k - 1`!
    let cheap_actions: Vec<Vec<usize>> = (0..n)
        .map(|s| {
            graph.actions[s]
                .iter()
                .enumerate()
                .filter(|(_, a)| a.cost < step)
                .map(|(ai, _)| ai)
                .collect()
        })
        .collect();
    let expensive_actions: Vec<Vec<usize>> = (0..n)
        .map(|s| {
            graph.actions[s]
                .iter()
                .enumerate()
                .filter(|(_, a)| a.cost >= step)
                .map(|(ai, _)| ai)
                .collect()
        })
        .collect();

    // Solve budget level `k = 1..=k_max` bottom-up.
    // 1. Evaluate all expensive actions (`cost >= step`, reading ONLY immutable rows `<= k - 1`)
    //    ONCE per bucket in parallel!
    // 2. Run intra-bucket sweeps ONLY over cheap actions (`cost < step`) until convergence.
    for k in 1..=k_max {
        let cur_row = k * n;
        let prev_row = (k - 1) * n;

        // Pass 0 (parallel on native, sequential on wasm): best strictly-lower-bucket action per state, warm-started from row k-1.
        let eval_lower = |s: usize| {
            if graph.is_goal[s] {
                return (1.0, 0.0, None);
            }
            let mut best_p = dp[prev_row + s];
            let mut best_c = tie_cost[prev_row + s];
            let mut best_ai = pol[prev_row + s];

            for &ai in &expensive_actions[s] {
                let act = &graph.actions[s][ai];
                let rem_f = (k as f64) - (act.cost / step);
                if rem_f < -1e-12 {
                    continue;
                }
                let (prob, exp_c) =
                    eval_budget_action(act, &dp, &tie_cost, n, rem_f.max(0.0), budget);
                if prob > best_p + 1e-6 || ((prob - best_p).abs() <= 1e-6 && exp_c < best_c) {
                    best_p = prob;
                    best_c = exp_c;
                    best_ai = Some(ai);
                }
            }
            (best_p, best_c, best_ai)
        };

        #[cfg(feature = "native")]
        let lower_best: Vec<(f64, f64, Option<usize>)> =
            (0..n).into_par_iter().map(eval_lower).collect();
        #[cfg(not(feature = "native"))]
        let lower_best: Vec<(f64, f64, Option<usize>)> = (0..n).map(eval_lower).collect();

        for s in 0..n {
            if !graph.is_goal[s] {
                dp[cur_row + s] = lower_best[s].0;
                tie_cost[cur_row + s] = lower_best[s].1;
                pol[cur_row + s] = lower_best[s].2;
            }
        }

        // Intra-bucket sweeps ONLY over cheap actions (`cost < step`), up to 32 sweeps.
        for _sweep in 0..32 {
            let mut max_delta = 0.0f64;

            for s in 0..n {
                if graph.is_goal[s] || cheap_actions[s].is_empty() {
                    continue;
                }
                let (mut best_p, mut best_c, mut best_ai) = lower_best[s];

                for &ai in &cheap_actions[s] {
                    let act = &graph.actions[s][ai];
                    let rem_f = (k as f64) - (act.cost / step);
                    if rem_f < -1e-12 {
                        continue;
                    }
                    let (prob, exp_c) =
                        eval_budget_action(act, &dp, &tie_cost, n, rem_f.max(0.0), budget);
                    if prob > best_p + 1e-6 || ((prob - best_p).abs() <= 1e-6 && exp_c < best_c) {
                        best_p = prob;
                        best_c = exp_c;
                        best_ai = Some(ai);
                    }
                }

                if best_p >= 0.0 {
                    let delta = (best_p - dp[cur_row + s]).abs();
                    if delta > max_delta {
                        max_delta = delta;
                    }
                    dp[cur_row + s] = best_p;
                    tie_cost[cur_row + s] = best_c;
                    pol[cur_row + s] = best_ai;
                }
            }

            if max_delta < 1e-6 {
                break;
            }
        }
    }

    let full_row = k_max * n;
    let policy_at_full_budget = pol[full_row..(full_row + n)].to_vec();

    BudgetSurvivalSolution {
        budget,
        buckets: k_max,
        step_cost: step,
        survival_prob: dp,
        policy_at_full_budget,
        policy_table: pol,
        num_states: n,
    }
}
