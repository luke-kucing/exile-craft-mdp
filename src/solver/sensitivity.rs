use rand::SeedableRng;
use rand::rngs::SmallRng;
use rayon::prelude::*;
use serde::Serialize;

use crate::engine::actions::ActionEngine;
use crate::engine::mod_pool::ModPool;
use crate::engine::state::CraftState;
use crate::solver::graph::MdpGraph;
use crate::solver::policy_iteration::solve_policy_iteration;

/// Report from perturbing mod weights by `±pct%` (critical for PoE2 empirical weight tables).
#[derive(Debug, Clone, Serialize)]
pub struct SensitivityReport {
    pub trials: usize,
    pub perturbation_pct: f64,
    pub nominal_start_action: String,
    pub policy_agreement_pct: f64,
    pub min_cost: f64,
    pub median_cost: f64,
    pub max_cost: f64,
}

/// Perturb every mod weight independently by `±pct%` across `trials` parallel solves,
/// checking whether the recommended start action flips and how much expected cost moves.
pub fn run_weight_sensitivity(
    pool: &ModPool,
    engine: &ActionEngine,
    start_state: CraftState,
    nominal_start_action: &str,
    pct: f64,
    trials: usize,
    seed: u64,
) -> SensitivityReport {
    let results: Vec<(f64, bool)> = (0..trials)
        .into_par_iter()
        .filter_map(|t| {
            let mut rng = SmallRng::seed_from_u64(seed.wrapping_add(t as u64 * 0x517C_C1B7));
            let perturbed_pool = pool.perturbed(pct, &mut rng);
            let graph = MdpGraph::build(&perturbed_pool, engine, start_state);
            let sol = solve_policy_iteration(&graph).ok()?;
            let cost = sol.start_cost(&graph);
            let same_action = sol
                .start_action_name(&graph)
                .is_some_and(|a| a == nominal_start_action);
            Some((cost, same_action))
        })
        .collect();

    if results.is_empty() {
        return SensitivityReport {
            trials: 0,
            perturbation_pct: pct,
            nominal_start_action: nominal_start_action.to_string(),
            policy_agreement_pct: 0.0,
            min_cost: 0.0,
            median_cost: 0.0,
            max_cost: 0.0,
        };
    }

    let mut costs: Vec<f64> = results.iter().map(|r| r.0).collect();
    costs.sort_by(|a, b| a.total_cmp(b));
    let agrees = results.iter().filter(|r| r.1).count();

    SensitivityReport {
        trials: results.len(),
        perturbation_pct: pct,
        nominal_start_action: nominal_start_action.to_string(),
        policy_agreement_pct: 100.0 * (agrees as f64) / (results.len() as f64),
        min_cost: costs[0],
        median_cost: costs[costs.len() / 2],
        max_cost: *costs.last().unwrap(),
    }
}
