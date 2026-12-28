use std::collections::VecDeque;

use anyhow::{Result, anyhow};
use serde::Serialize;

use crate::solver::graph::{IndexedAction, IndexedTransition, MdpGraph};

/// Result of solving the risk-neutral Stochastic Shortest Path MDP.
#[derive(Debug, Clone, Serialize)]
pub struct PolicySolution {
    /// Expected cost to reach a goal from every state (`0.0` for goals, `f64::INFINITY` if unreachable).
    pub values: Vec<f64>,
    /// Optimal action index per state (`None` for goal or unreachable states).
    pub policy: Vec<Option<usize>>,
    /// Number of Howard Policy Iteration sweeps until exact convergence.
    pub iterations: usize,
    /// Number of states that can reach a goal.
    pub solvable_states: usize,
    /// Verified post-solve Bellman optimality residual `max_s |V[s] - min_a Q(s, a)|`.
    pub bellman_residual: f64,
}

impl PolicySolution {
    pub fn start_cost(&self, graph: &MdpGraph) -> f64 {
        self.values[graph.start_id]
    }

    pub fn start_action_name<'a>(&self, graph: &'a MdpGraph) -> Option<&'a str> {
        self.policy[graph.start_id].map(|ai| graph.actions[graph.start_id][ai].name.as_str())
    }
}

/// Evaluate expected Q-value `Q(s, a)` given value vector `v`.
/// For `ChoiceReveal`, embeds `min_{u in options} v[u]` inside the expectation!
#[inline]
pub fn evaluate_q(act: &IndexedAction, v: &[f64]) -> f64 {
    let expected_next = match &act.transition {
        IndexedTransition::Standard(edges) => {
            let mut sum = 0.0;
            for &(nid, p) in edges {
                let vn = v[nid];
                if !vn.is_finite() {
                    return f64::INFINITY;
                }
                sum += p * vn;
            }
            sum
        }
        IndexedTransition::ChoiceReveal(draws) => {
            let mut sum = 0.0;
            for (p, opts) in draws {
                let best = opts
                    .iter()
                    .map(|&nid| v[nid])
                    .fold(f64::INFINITY, f64::min);
                if !best.is_finite() {
                    return f64::INFINITY;
                }
                sum += p * best;
            }
            sum
        }
        IndexedTransition::ChoiceRevealWithReroll(draws) => {
            // Exact optimal stopping over 2 independent 3-choice reveals (`Omen of Abyssal Echoes`):
            // First compute expected value of a fresh Draw 2: v_reroll = E[min_{u in D2} V[u]].
            let mut v_reroll = 0.0;
            for (p, opts) in draws {
                let best = opts
                    .iter()
                    .map(|&nid| v[nid])
                    .fold(f64::INFINITY, f64::min);
                if !best.is_finite() {
                    return f64::INFINITY;
                }
                v_reroll += p * best;
            }
            // On Draw 1, keep best(D1) if <= v_reroll, else reroll to get expected v_reroll.
            let mut sum = 0.0;
            for (p, opts) in draws {
                let best = opts
                    .iter()
                    .map(|&nid| v[nid])
                    .fold(f64::INFINITY, f64::min);
                sum += p * best.min(v_reroll);
            }
            sum
        }
    };
    act.cost + expected_next
}

/// Collapse an action into a concrete linear transition row `(next_id, prob)` given current `v`
/// (resolving `ChoiceReveal` and `ChoiceRevealWithReroll` to their exact optimal choices).
pub fn linearize_action(act: &IndexedAction, v: &[f64]) -> Vec<(usize, f64)> {
    match &act.transition {
        IndexedTransition::Standard(edges) => edges.clone(),
        IndexedTransition::ChoiceReveal(draws) => {
            let mut out: Vec<(usize, f64)> = Vec::new();
            for (p, opts) in draws {
                let best_nid = *opts
                    .iter()
                    .min_by(|&&a, &&b| v[a].total_cmp(&v[b]))
                    .unwrap();
                if let Some(entry) = out.iter_mut().find(|(id, _)| *id == best_nid) {
                    entry.1 += *p;
                } else {
                    out.push((best_nid, *p));
                }
            }
            out
        }
        IndexedTransition::ChoiceRevealWithReroll(draws) => {
            // Compute Draw 2 linearized distribution + v_reroll
            let mut d2_dist: Vec<(usize, f64)> = Vec::new();
            let mut v_reroll = 0.0;
            for (p, opts) in draws {
                let best_nid = *opts
                    .iter()
                    .min_by(|&&a, &&b| v[a].total_cmp(&v[b]))
                    .unwrap();
                v_reroll += p * v[best_nid];
                if let Some(entry) = d2_dist.iter_mut().find(|(id, _)| *id == best_nid) {
                    entry.1 += *p;
                } else {
                    d2_dist.push((best_nid, *p));
                }
            }
            // On Draw 1: keep best_nid if v[best_nid] <= v_reroll, otherwise accumulate p_reroll
            let mut out: Vec<(usize, f64)> = Vec::new();
            let mut p_reroll = 0.0;
            for (p, opts) in draws {
                let best_nid = *opts
                    .iter()
                    .min_by(|&&a, &&b| v[a].total_cmp(&v[b]))
                    .unwrap();
                if v[best_nid] <= v_reroll + 1e-12 {
                    if let Some(entry) = out.iter_mut().find(|(id, _)| *id == best_nid) {
                        entry.1 += *p;
                    } else {
                        out.push((best_nid, *p));
                    }
                } else {
                    p_reroll += *p;
                }
            }
            if p_reroll > 0.0 {
                for (nid, p2) in d2_dist {
                    let add = p_reroll * p2;
                    if let Some(entry) = out.iter_mut().find(|(id, _)| *id == nid) {
                        entry.1 += add;
                    } else {
                        out.push((nid, add));
                    }
                }
            }
            out
        }
    }
}

/// Returns `true` if `act` has no positive-probability outcome leaving `can_reach_goal`
/// (and for reveal actions, every draw has at least one option inside `can_reach_goal`).
#[inline]
fn action_is_safe(act: &IndexedAction, can_reach_goal: &[bool]) -> bool {
    match &act.transition {
        IndexedTransition::Standard(edges) => edges.iter().all(|&(nid, _)| can_reach_goal[nid]),
        IndexedTransition::ChoiceReveal(draws)
        | IndexedTransition::ChoiceRevealWithReroll(draws) => draws
            .iter()
            .all(|(_, opts)| opts.iter().any(|&nid| can_reach_goal[nid])),
    }
}

/// Compute the maximal solvable state mask (`can_reach_goal`) via backward BFS + fixed-point
/// dead-end pruning, returning `(can_reach_goal, rev_adj)`.
fn compute_solvable_mask(graph: &MdpGraph) -> Result<(Vec<bool>, Vec<Vec<(usize, usize)>>)> {
    let n = graph.num_states();
    let mut rev_adj: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    for s in 0..n {
        if graph.is_goal[s] {
            continue;
        }
        for (ai, act) in graph.actions[s].iter().enumerate() {
            match &act.transition {
                IndexedTransition::Standard(edges) => {
                    for &(nid, p) in edges {
                        if p > 0.0 {
                            rev_adj[nid].push((s, ai));
                        }
                    }
                }
                IndexedTransition::ChoiceReveal(draws)
                | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                    for (p, opts) in draws {
                        if *p > 0.0 {
                            for &nid in opts {
                                rev_adj[nid].push((s, ai));
                            }
                        }
                    }
                }
            }
        }
    }

    // First compute all states that have *some* path to goal (backward BFS), then iteratively prune
    // any action that can land in an unreachable state until fixed point.
    let mut can_reach_goal = vec![false; n];
    let mut q = VecDeque::new();
    for s in 0..n {
        if graph.is_goal[s] {
            can_reach_goal[s] = true;
            q.push_back(s);
        }
    }
    while let Some(u) = q.pop_front() {
        for &(pred, _) in &rev_adj[u] {
            if !can_reach_goal[pred] {
                can_reach_goal[pred] = true;
                q.push_back(pred);
            }
        }
    }

    // Fixed-point pruning of states that only have actions leading to dead ends.
    loop {
        let mut changed = false;
        for s in 0..n {
            if graph.is_goal[s] || !can_reach_goal[s] {
                continue;
            }
            let has_safe_action = graph.actions[s]
                .iter()
                .any(|act| action_is_safe(act, &can_reach_goal));
            if !has_safe_action {
                can_reach_goal[s] = false;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    if !can_reach_goal[graph.start_id] {
        return Err(anyhow!(
            "goal is unreachable from the starting state under the enabled crafting methods"
        ));
    }

    Ok((can_reach_goal, rev_adj))
}

/// Build a guaranteed-proper initial policy `pi_0` via cold backward BFS over safe actions.
fn build_cold_proper_policy(
    graph: &MdpGraph,
    can_reach_goal: &[bool],
    rev_adj: &[Vec<(usize, usize)>],
) -> (Vec<bool>, Vec<Option<usize>>, Vec<f64>) {
    let n = graph.num_states();
    let mut reachable = vec![false; n];
    let mut policy: Vec<Option<usize>> = vec![None; n];
    let mut q = VecDeque::new();

    for s in 0..n {
        if graph.is_goal[s] {
            reachable[s] = true;
            q.push_back(s);
        }
    }
    while let Some(u) = q.pop_front() {
        for &(pred, ai) in &rev_adj[u] {
            if reachable[pred] || !can_reach_goal[pred] {
                continue;
            }
            if action_is_safe(&graph.actions[pred][ai], can_reach_goal) {
                reachable[pred] = true;
                policy[pred] = Some(ai);
                q.push_back(pred);
            }
        }
    }

    let mut values = vec![f64::INFINITY; n];
    for s in 0..n {
        if graph.is_goal[s] {
            values[s] = 0.0;
        } else if reachable[s] {
            values[s] = 1e6; // finite placeholder for initial choice linearization
        }
    }

    (reachable, policy, values)
}

/// Build a guaranteed-proper warm-started initial policy from `seed_policy`:
/// 1. Keep every `seed_policy[s] = Some(ai)` that is valid, safe (all non-zero transitions stay
///    inside `can_reach_goal`), and can reach a goal along the seeded policy edges (verified via
///    backward BFS from goal states over seeded policy edges — eliminating any improper cycles).
/// 2. Repair ONLY the remaining `can_reach_goal` states via layered backward BFS over all safe
///    actions from the already-proper set.
/// 3. Seed `values` with exact shortest BFS hop distances (`0.0` at goals, `1.0, 2.0, ...` outward)
///    so `ChoiceReveal` / `ChoiceRevealWithReroll` linearizations strictly select proper exits on iter 1.
fn build_warm_proper_policy(
    graph: &MdpGraph,
    can_reach_goal: &[bool],
    rev_adj: &[Vec<(usize, usize)>],
    seed_policy: &[Option<usize>],
) -> (Vec<bool>, Vec<Option<usize>>, Vec<f64>) {
    let n = graph.num_states();
    let mut candidate_seed: Vec<Option<usize>> = vec![None; n];
    let mut seed_rev_adj: Vec<Vec<usize>> = vec![Vec::new(); n];

    for (s, &seed_opt) in seed_policy.iter().enumerate().take(n) {
        if graph.is_goal[s] || !can_reach_goal[s] {
            continue;
        }
        let Some(ai) = seed_opt else {
            continue;
        };
        if ai >= graph.actions[s].len() {
            continue;
        }
        let act = &graph.actions[s][ai];
        let all_nonzero_safe = match &act.transition {
            IndexedTransition::Standard(edges) => {
                edges.iter().all(|&(nid, p)| p <= 0.0 || can_reach_goal[nid])
            }
            IndexedTransition::ChoiceReveal(draws)
            | IndexedTransition::ChoiceRevealWithReroll(draws) => draws
                .iter()
                .all(|(p, opts)| *p <= 0.0 || opts.iter().any(|&nid| can_reach_goal[nid])),
        };
        if !all_nonzero_safe {
            continue;
        }
        candidate_seed[s] = Some(ai);
        match &act.transition {
            IndexedTransition::Standard(edges) => {
                for &(nid, p) in edges {
                    if p > 0.0 {
                        seed_rev_adj[nid].push(s);
                    }
                }
            }
            IndexedTransition::ChoiceReveal(draws)
            | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                for (p, opts) in draws {
                    if *p > 0.0 {
                        for &nid in opts {
                            if can_reach_goal[nid] {
                                seed_rev_adj[nid].push(s);
                            }
                        }
                    }
                }
            }
        }
    }

    // Phase A: Backward BFS from goals strictly along `candidate_seed` edges.
    // Every state reached here is guaranteed proper under its seeded action with zero improper cycles.
    let mut reachable = vec![false; n];
    let mut policy: Vec<Option<usize>> = vec![None; n];
    let mut dist = vec![usize::MAX; n];
    let mut phase_a_by_dist: Vec<Vec<usize>> = Vec::new();
    let mut q = VecDeque::new();

    for s in 0..n {
        if graph.is_goal[s] {
            reachable[s] = true;
            dist[s] = 0;
            if phase_a_by_dist.is_empty() {
                phase_a_by_dist.push(Vec::new());
            }
            phase_a_by_dist[0].push(s);
            q.push_back(s);
        }
    }
    while let Some(u) = q.pop_front() {
        let next_d = dist[u] + 1;
        for &pred in &seed_rev_adj[u] {
            if !reachable[pred] {
                reachable[pred] = true;
                policy[pred] = candidate_seed[pred];
                dist[pred] = next_d;
                if phase_a_by_dist.len() <= next_d {
                    phase_a_by_dist.resize_with(next_d + 1, Vec::new);
                }
                phase_a_by_dist[next_d].push(pred);
                q.push_back(pred);
            }
        }
    }

    // Phase B: Repair ONLY the remaining `can_reach_goal` states via layered backward BFS
    // over all safe actions from the already-proper set.
    let mut cur_wave: Vec<usize> = Vec::new();
    let mut next_wave: Vec<usize> = Vec::new();
    let mut d = 0usize;
    loop {
        if d < phase_a_by_dist.len() {
            cur_wave.extend_from_slice(&phase_a_by_dist[d]);
        }
        if cur_wave.is_empty() {
            if d >= phase_a_by_dist.len() {
                break;
            }
            d += 1;
            continue;
        }
        for u in cur_wave.drain(..) {
            for &(pred, ai) in &rev_adj[u] {
                if reachable[pred] || !can_reach_goal[pred] {
                    continue;
                }
                if action_is_safe(&graph.actions[pred][ai], can_reach_goal) {
                    reachable[pred] = true;
                    policy[pred] = Some(ai);
                    dist[pred] = d + 1;
                    next_wave.push(pred);
                }
            }
        }
        std::mem::swap(&mut cur_wave, &mut next_wave);
        d += 1;
    }

    // Distance-based finite seed for iter-1 ChoiceReveal linearization (`0.0` at goals, strictly increasing outward).
    let mut values = vec![f64::INFINITY; n];
    for s in 0..n {
        if graph.is_goal[s] {
            values[s] = 0.0;
        } else if reachable[s] {
            values[s] = dist[s] as f64;
        }
    }

    (reachable, policy, values)
}

/// Core Howard Policy Iteration loop + final post-solve Bellman optimality verification.
fn run_howard_pi(
    graph: &MdpGraph,
    mut reachable: Vec<bool>,
    mut policy: Vec<Option<usize>>,
    mut values: Vec<f64>,
    cold_fallback: Option<(&[bool], &[Vec<(usize, usize)>])>,
) -> Result<PolicySolution> {
    let n = graph.num_states();
    let mut solvable_states = reachable.iter().filter(|&&r| r).count();

    // Step 2: Howard's Policy Iteration (with exact ChoiceReveal fixed-point + Bellman residual check)
    let max_iters = 200;
    let mut iterations = 0;
    let mut converged = false;
    let mut last_residual = f64::INFINITY;
    let mut fallback_used = false;

    for iter in 1..=max_iters {
        crate::solver::cancel::check_cancelled()?;
        iterations = iter;

        // 2a. Policy Evaluation: solve (I - P_pi) V = c_pi via induced-policy Tarjan SCCs.
        if let Err(err) = evaluate_policy_scc(graph, &policy, &reachable, &mut values) {
            if iter == 1
                && !fallback_used
                && let Some((can_reach_goal, rev_adj)) = cold_fallback
            {
                fallback_used = true;
                let (cold_reach, cold_pol, cold_vals) =
                    build_cold_proper_policy(graph, can_reach_goal, rev_adj);
                reachable = cold_reach;
                policy = cold_pol;
                values = cold_vals;
                solvable_states = reachable.iter().filter(|&&r| r).count();
                evaluate_policy_scc(graph, &policy, &reachable, &mut values)?;
            } else {
                return Err(err);
            }
        }

        // 2b. Policy Improvement + Bellman Residual Check
        // Checking `|values[s] - best_q|` guarantees we NEVER stop early when an internal
        // `ChoiceReveal` / `ChoiceRevealWithReroll` choice changed even though `policy[s]` kept the same index!
        let mut improved = false;
        let mut max_rel_residual = 0.0f64;
        for s in 0..n {
            if graph.is_goal[s] || !reachable[s] {
                continue;
            }
            let cur_ai = policy[s].unwrap();
            let cur_q = evaluate_q(&graph.actions[s][cur_ai], &values);
            let mut best_ai = cur_ai;
            let mut best_q = cur_q;

            for (ai, act) in graph.actions[s].iter().enumerate() {
                let q_val = evaluate_q(act, &values);
                // Strict relative improvement threshold avoids floating-point cycling on ties.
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

        if !improved && max_rel_residual <= 1e-7 {
            converged = true;
            break;
        }
    }

    if !converged {
        return Err(anyhow!(
            "policy iteration did not converge within {max_iters} iterations (max relative Bellman residual = {last_residual:.3e})"
        ));
    }

    // Final clean evaluation + mandatory post-solve Bellman optimality verification!
    evaluate_policy_scc(graph, &policy, &reachable, &mut values)?;

    let mut max_abs_residual = 0.0f64;
    let mut max_rel_residual = 0.0f64;
    let mut worst_state = 0usize;
    for s in 0..n {
        if graph.is_goal[s] || !reachable[s] {
            continue;
        }
        let mut best_q = f64::INFINITY;
        for act in &graph.actions[s] {
            let q = evaluate_q(act, &values);
            if q < best_q {
                best_q = q;
            }
        }
        let abs_err = (values[s] - best_q).abs();
        let rel_err = abs_err / (1.0 + values[s].abs().max(best_q.abs()));
        if abs_err > max_abs_residual {
            max_abs_residual = abs_err;
        }
        if rel_err > max_rel_residual {
            max_rel_residual = rel_err;
            worst_state = s;
        }
    }
    if !max_rel_residual.is_finite() || max_rel_residual > 1e-5 {
        return Err(anyhow!(
            "Bellman optimality verification failed at state {worst_state}: rel_residual={max_rel_residual:.3e}, abs_residual={max_abs_residual:.3e}"
        ));
    }

    Ok(PolicySolution {
        values,
        policy,
        iterations,
        solvable_states,
        bellman_residual: max_abs_residual,
    })
}

/// Solve the Stochastic Shortest Path MDP via Howard's Policy Iteration
/// with induced-policy Tarjan SCC decomposition and exact sparse linear evaluation.
pub fn solve_policy_iteration(graph: &MdpGraph) -> Result<PolicySolution> {
    let (can_reach_goal, rev_adj) = compute_solvable_mask(graph)?;
    let (reachable, policy, values) = build_cold_proper_policy(graph, &can_reach_goal, &rev_adj);
    run_howard_pi(graph, reachable, policy, values, None)
}

/// Solve the Stochastic Shortest Path MDP via Warm-Started Howard's Policy Iteration.
///
/// Retains every valid, safe, goal-reaching action from `seed_policy` (eliminating improper cycles
/// via backward BFS from goal states over seeded edges), repairs only the remaining solvable states
/// via layered backward BFS, and automatically falls back to cold BFS initialization if a rare
/// `ChoiceReveal` linearization cycle occurs on iteration 1.
pub fn solve_policy_iteration_warm_started(
    graph: &MdpGraph,
    seed_policy: &[Option<usize>],
) -> Result<PolicySolution> {
    let (can_reach_goal, rev_adj) = compute_solvable_mask(graph)?;
    let (reachable, policy, values) =
        build_warm_proper_policy(graph, &can_reach_goal, &rev_adj, seed_policy);
    run_howard_pi(
        graph,
        reachable,
        policy,
        values,
        Some((&can_reach_goal, &rev_adj)),
    )
}

/// Solve `(I - P_pi) V = c_pi` by decomposing the induced policy graph `G_pi` into
/// Strongly Connected Components (Tarjan's algorithm) and solving each SCC in reverse topological order.
fn evaluate_policy_scc(
    graph: &MdpGraph,
    policy: &[Option<usize>],
    reachable: &[bool],
    values: &mut [f64],
) -> Result<()> {
    let n = graph.num_states();

    // Linearize the current policy into explicit rows `row_edges[s]` and `row_cost[s]`.
    let mut row_edges: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
    let mut row_cost: Vec<f64> = vec![0.0; n];

    for s in 0..n {
        if graph.is_goal[s] {
            values[s] = 0.0;
            continue;
        }
        if !reachable[s] {
            values[s] = f64::INFINITY;
            continue;
        }
        let ai = policy[s].ok_or_else(|| anyhow!("missing policy action for reachable state {s}"))?;
        let act = &graph.actions[s][ai];
        row_cost[s] = act.cost;
        row_edges[s] = linearize_action(act, values);
    }

    // Tarjan's SCC algorithm on `row_edges` returns SCCs in reverse topological order
    // (sinks/goals first, sources last) — the exact evaluation order we need!
    let sccs = tarjan_sccs(n, &row_edges, reachable, &graph.is_goal);

    for scc in sccs {
        if scc.len() == 1 {
            let s = scc[0];
            if graph.is_goal[s] || !reachable[s] {
                continue;
            }
            // Single-state SCC: exact O(1) self-loop elimination!
            let mut p_self = 0.0;
            let mut exit_sum = 0.0;
            for &(nid, p) in &row_edges[s] {
                if nid == s {
                    p_self += p;
                } else {
                    exit_sum += p * values[nid];
                }
            }
            let denom = 1.0 - p_self;
            if denom <= 1e-14 {
                return Err(anyhow!("improper self-loop detected at state {s}"));
            }
            values[s] = (row_cost[s] + exit_sum) / denom;
        } else {
            solve_scc_linear_system(&scc, &row_edges, &row_cost, values)?;
        }
    }

    Ok(())
}

/// Iterative Tarjan's SCC algorithm (no stack overflow on 100k+ states).
/// Yields SCCs in reverse topological order (downstream dependencies first).
fn tarjan_sccs(
    n: usize,
    adj: &[Vec<(usize, f64)>],
    reachable: &[bool],
    is_goal: &[bool],
) -> Vec<Vec<usize>> {
    let mut index_counter = 0usize;
    let mut indices = vec![usize::MAX; n];
    let mut lowlink = vec![0usize; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    // Explicit DFS call stack: (node, next_edge_idx)
    let mut call_stack: Vec<(usize, usize)> = Vec::new();

    for start in 0..n {
        if !reachable[start] || is_goal[start] || indices[start] != usize::MAX {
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
            if *edge_idx < adj[v_val].len() {
                let (w, p) = adj[v_val][*edge_idx];
                *edge_idx += 1;
                if p <= 0.0 || is_goal[w] || !reachable[w] {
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

/// Solve `(I - P_scc) x = b` inside a multi-state SCC.
///
/// - For `m <= 96`: exact dense Gaussian elimination with partial pivoting (`O(m^3)`, microseconds).
/// - For `m > 96`: Jacobi-preconditioned BiCGSTAB with automatic Gauss-Seidel fallback.
fn solve_scc_linear_system(
    scc: &[usize],
    row_edges: &[Vec<(usize, f64)>],
    row_cost: &[f64],
    values: &mut [f64],
) -> Result<()> {
    let m = scc.len();
    let mut local_idx: rustc_hash::FxHashMap<usize, usize> =
        rustc_hash::FxHashMap::with_capacity_and_hasher(m, Default::default());
    for (i, &g) in scc.iter().enumerate() {
        local_idx.insert(g, i);
    }

    // Build normalized rows (self-loops eliminated algebraically) so diagonal is strictly 1.0:
    // x_i - sum_{j != i} p_ij x_j = rhs_i
    let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
    let mut rhs: Vec<f64> = vec![0.0; m];

    for (i, &g) in scc.iter().enumerate() {
        let mut p_self = 0.0;
        let mut ext_sum = 0.0;
        for &(nid, p) in &row_edges[g] {
            if nid == g {
                p_self += p;
            } else if let Some(&j) = local_idx.get(&nid) {
                rows[i].push((j, -p));
            } else {
                ext_sum += p * values[nid];
            }
        }
        let denom = 1.0 - p_self;
        if denom <= 1e-14 {
            return Err(anyhow!("degenerate self-loop in SCC at state {g}"));
        }
        for (_, coeff) in &mut rows[i] {
            *coeff /= denom;
        }
        rhs[i] = (row_cost[g] + ext_sum) / denom;
    }

    let sol = if m <= 96 {
        solve_dense_gaussian(m, &rows, &rhs)?
    } else {
        let init: Vec<f64> = scc
            .iter()
            .map(|&g| if values[g].is_finite() { values[g] } else { 0.0 })
            .collect();
        match solve_sparse_bicgstab(m, &rows, &rhs, &init) {
            Some(v) => v,
            None => solve_sparse_gauss_seidel(m, &rows, &rhs, &init)?,
        }
    };

    for (i, &g) in scc.iter().enumerate() {
        let val = sol[i];
        if !val.is_finite() || val < -1e-5 {
            return Err(anyhow!(
                "invalid non-finite or negative policy value ({val:.6e}) at state {g} in SCC of size {m}"
            ));
        }
        values[g] = val.max(0.0);
    }
    Ok(())
}

/// Exact dense Gaussian elimination with partial pivoting for `A x = b` where diagonal is `1.0`
/// and off-diagonals are stored in `rows`.
fn solve_dense_gaussian(m: usize, rows: &[Vec<(usize, f64)>], rhs: &[f64]) -> Result<Vec<f64>> {
    let mut a = vec![0.0f64; m * m];
    let mut b = rhs.to_vec();
    for i in 0..m {
        a[i * m + i] = 1.0;
        for &(j, val) in &rows[i] {
            a[i * m + j] += val;
        }
    }

    for k in 0..m {
        // Partial pivoting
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
            return Err(anyhow!("singular policy evaluation matrix (improper policy)"));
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

/// Sparse BiCGSTAB solver for unit-diagonal M-matrix `A x = b` (`rows` holds off-diagonal terms).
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

    for iter in 0..500 {
        if (iter & 15) == 0 && crate::solver::cancel::is_cancelled() {
            return None;
        }
        let rho_new = dot(&r_hat, &r);
        if rho_new.abs() < 1e-30 || !rho_new.is_finite() {
            return None;
        }
        let beta = (rho_new / rho) * (alpha / omega);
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
            return Some(x);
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
        if norm(&r) / b_norm < 1e-11 {
            return Some(x);
        }
        rho = rho_new;
    }

    None
}

/// Guaranteed-convergent Gauss-Seidel fallback for M-matrices (errors if unconverged).
fn solve_sparse_gauss_seidel(
    m: usize,
    rows: &[Vec<(usize, f64)>],
    rhs: &[f64],
    init: &[f64],
) -> Result<Vec<f64>> {
    let mut x = init.to_vec();
    let mut last_diff = f64::INFINITY;
    for iter in 0..20_000 {
        if (iter & 63) == 0 {
            crate::solver::cancel::check_cancelled()?;
        }
        let mut max_diff = 0.0f64;
        for i in 0..m {
            let mut sum = rhs[i];
            for &(j, c) in &rows[i] {
                sum -= c * x[j];
            }
            let diff = (sum - x[i]).abs();
            if diff > max_diff {
                max_diff = diff;
            }
            x[i] = sum;
        }
        last_diff = max_diff;
        if max_diff < 1e-11 {
            return Ok(x);
        }
    }
    if last_diff < 1e-6 {
        Ok(x)
    } else {
        Err(anyhow!(
            "sparse Gauss-Seidel SCC solver did not converge (m={m}, max_diff={last_diff:.3e})"
        ))
    }
}
