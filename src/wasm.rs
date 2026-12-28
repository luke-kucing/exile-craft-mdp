//! Zero-dependency C-ABI WASM entrypoint for running the exact Rust MDP crafting solver
//! inside a browser Web Worker (`wasm32-unknown-unknown`).
//!
//! All data crosses linear memory as UTF-8 JSON buffers:
//! - Host allocates input bytes via `wasm_alloc(len)` and frees them via `wasm_dealloc(ptr, len)`.
//! - Exports return a packed `u64`: `((ptr as u64) << 32) | (len as u64)` pointing to a UTF-8
//!   JSON result buffer which the host decodes and releases via `wasm_dealloc(ptr, len)`.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::Mutex;

use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};

use crate::data::repoe::{AffixSide, ExchangeRates, PriceTable, RepoeDataset};
use crate::data::spec::{BuyInBase, CraftSpec, CraftingMethod, GameMode, ItemRarity};
use crate::engine::actions::ActionEngine;
use crate::engine::mod_pool::ModPool;
use crate::engine::state::{CraftState, CraftedSlot, DesecratedSlot, LOCK_PREFIXES, LOCK_SUFFIXES};
use crate::solver::analytics::{ActionUsage, analyze_policy};
use crate::solver::graph::{IndexedTransition, MdpGraph};
use crate::solver::lao_star::solve_lao_star;
use crate::solver::late_refinement::{LateRefinementConfig, solve_late_refinement};
use crate::solver::policy_iteration::{PolicySolution, solve_policy_iteration};
use crate::solver::profiler::{PolicyProfile, profile_budget_policy, profile_stationary_policy};
use crate::solver::risk::{solve_budget_survival, solve_risk_averse};

struct WasmState {
    dataset: RepoeDataset,
    prices: PriceTable,
}

static STATE: Mutex<Option<WasmState>> = Mutex::new(None);

#[unsafe(no_mangle)]
pub extern "C" fn wasm_alloc(len: usize) -> *mut u8 {
    if len == 0 {
        return std::ptr::null_mut();
    }
    let boxed: Box<[u8]> = vec![0u8; len].into_boxed_slice();
    Box::into_raw(boxed) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_dealloc(ptr: *mut u8, len: usize) {
    if ptr.is_null() || len == 0 {
        return;
    }
    // SAFETY: `ptr` and `len` originate from `wasm_alloc` or `pack_result`, both backed by `Box<[u8]>`.
    unsafe {
        let slice = std::ptr::slice_from_raw_parts_mut(ptr, len);
        drop(Box::from_raw(slice));
    }
}

fn pack_result(bytes: Vec<u8>) -> u64 {
    let boxed: Box<[u8]> = bytes.into_boxed_slice();
    let len = boxed.len() as u64;
    let ptr = Box::into_raw(boxed) as *mut u8 as usize as u64;
    (ptr << 32) | (len & 0xFFFF_FFFF)
}

fn pack_json<T: Serialize>(value: &T) -> u64 {
    match serde_json::to_vec(value) {
        Ok(bytes) => pack_result(bytes),
        Err(err) => pack_error(&format!("serialization failed: {err}")),
    }
}

fn pack_error(msg: &str) -> u64 {
    #[derive(Serialize)]
    struct ErrorPayload<'a> {
        error: &'a str,
    }
    let bytes = serde_json::to_vec(&ErrorPayload { error: msg })
        .unwrap_or_else(|_| b"{\"error\":\"unknown wasm error\"}".to_vec());
    pack_result(bytes)
}

fn read_input_str<'a>(ptr: *const u8, len: usize) -> Result<&'a str> {
    if ptr.is_null() || len == 0 {
        return Err(anyhow!("empty WASM input buffer"));
    }
    // SAFETY: Host allocated `[ptr..ptr+len]` in WASM linear memory and passes valid bounds.
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len) };
    std::str::from_utf8(bytes).map_err(|e| anyhow!("invalid UTF-8 input: {e}"))
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_version() -> u64 {
    #[derive(Serialize)]
    struct VersionInfo<'a> {
        engine: &'a str,
        version: &'a str,
        solvers: [&'a str; 3],
    }
    pack_json(&VersionInfo {
        engine: "exile-craft-mdp-wasm",
        version: env!("CARGO_PKG_VERSION"),
        solvers: ["late_refinement", "lao_star", "bfs"],
    })
}

#[derive(Deserialize)]
struct InitDatasetRequest {
    base_items_json: String,
    mods_json: String,
    #[serde(default)]
    essences_json: Option<String>,
    #[serde(default)]
    overlay_mods_json: Option<String>,
    #[serde(default)]
    overlay_essences_json: Option<String>,
    #[serde(default)]
    weights_json: Option<String>,
    prices_json: String,
}

#[derive(Serialize)]
struct InitDatasetResponse {
    ok: bool,
    base_items: usize,
    mods: usize,
    essences: usize,
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_init_dataset(ptr: *const u8, len: usize) -> u64 {
    match handle_init_dataset(ptr, len) {
        Ok(resp) => pack_json(&resp),
        Err(err) => pack_error(&format!("{err:#}")),
    }
}

fn handle_init_dataset(ptr: *const u8, len: usize) -> Result<InitDatasetResponse> {
    let raw = read_input_str(ptr, len)?;
    let req: InitDatasetRequest = serde_json::from_str(raw)?;

    let dataset = RepoeDataset::load_from_json_strs(
        &req.base_items_json,
        &req.mods_json,
        req.essences_json.as_deref(),
        req.overlay_mods_json.as_deref(),
        req.overlay_essences_json.as_deref(),
        req.weights_json.as_deref(),
    )?;
    let prices = PriceTable::from_json_str(&req.prices_json)?;

    let resp = InitDatasetResponse {
        ok: true,
        base_items: dataset.base_items.len(),
        mods: dataset.raw_mods.len(),
        essences: dataset.essences.len(),
    };

    let mut guard = STATE
        .lock()
        .map_err(|_| anyhow!("WASM state mutex poisoned"))?;
    *guard = Some(WasmState { dataset, prices });
    Ok(resp)
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct WasmSolveRequest {
    spec: CraftSpec,
    #[serde(default)]
    prices_override: Option<BTreeMap<String, f64>>,
    #[serde(default)]
    budget: Option<f64>,
    #[serde(default)]
    max_states_override: Option<usize>,
    #[serde(default)]
    solver_mode: Option<String>,
    #[serde(default, alias = "max_policy_rows")]
    top_playbook_rows: Option<usize>,
    #[serde(default = "default_true")]
    include_analytics: bool,
}

#[derive(Debug, Clone, Serialize)]
struct BuyInEntrySummary {
    name: String,
    buy_cost: f64,
    craft_ev: f64,
    total_ev: f64,
    total_ev_formatted: String,
    states: usize,
    edges: usize,
    state_capped: bool,
    solver_engine: String,
    expanded_states: usize,
    envelope_states: Option<usize>,
    first_action: String,
}

#[derive(Debug, Clone, Serialize)]
struct StateModTag {
    group: String,
    side: AffixSide,
    tier_max: u32,
    fractured: bool,
    desecrated: bool,
    crafted: bool,
    blocked: bool,
}

#[derive(Debug, Clone, Serialize)]
struct PlaybookRow {
    milestone_hits: usize,
    state_label: String,
    is_start: bool,
    rarity: String,
    filled_p: u8,
    max_p: u8,
    filled_s: u8,
    max_s: u8,
    mod_tags: Vec<StateModTag>,
    status_flags: Vec<String>,
    remaining_ev: f64,
    remaining_ev_formatted: String,
    action_name: String,
    action_cost: f64,
    note: String,
}

#[derive(Debug, Clone, Serialize)]
struct MilestoneSpendRow {
    hits: usize,
    total_targets: usize,
    expected_visits: f64,
    expected_spend: f64,
    share_pct: f64,
}

#[derive(Debug, Clone, Serialize)]
struct SideCompletionAnalysis {
    finish_prefixes_ev: f64,
    finish_suffixes_ev: f64,
    harder_side: String,
    difficulty_ratio: f64,
    recommended_buy_side: String,
    summary: String,
}

#[derive(Debug, Clone, Serialize)]
struct FlipOpportunityRow {
    state_label: String,
    hits: usize,
    total_targets: usize,
    category_badge: String,
    filled_p: u8,
    max_p: u8,
    filled_s: u8,
    max_s: u8,
    mod_tags: Vec<StateModTag>,
    status_flags: Vec<String>,
    has_fractured_target: bool,
    remaining_craft_ev: f64,
    remaining_craft_ev_formatted: String,
    max_buy_price_at_breakeven: f64,
    best_first_action: String,
}

#[derive(Debug, Clone, Serialize)]
struct WasmSolveResponse {
    game: GameMode,
    base_item: String,
    item_class: String,
    ilvl: u32,
    goal: String,
    unit: String,
    exchange_rates: Option<ExchangeRates>,
    solve_ms: f64,
    warnings: Vec<String>,
    entries: Vec<BuyInEntrySummary>,
    optimal_entry: String,
    optimal_buy_cost: f64,
    optimal_craft_ev: f64,
    optimal_total_ev: f64,
    optimal_total_ev_formatted: String,
    risk_neutral: PolicyProfile,
    risk_averse: PolicyProfile,
    budget: Option<f64>,
    budget_safe: Option<PolicyProfile>,
    budget_dp_survival_prob: Option<f64>,
    playbook: Vec<PlaybookRow>,
    shopping_list: Vec<ActionUsage>,
    cost_by_milestone: Vec<MilestoneSpendRow>,
    expected_steps: Option<f64>,
    side_analysis: Option<SideCompletionAnalysis>,
    flip_opportunities: Vec<FlipOpportunityRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pruned_methods: Vec<String>,
}

#[unsafe(no_mangle)]
pub extern "C" fn wasm_solve_craft(ptr: *const u8, len: usize) -> u64 {
    match handle_solve_craft(ptr, len) {
        Ok(resp) => pack_json(&resp),
        Err(err) => pack_error(&format!("{err:#}")),
    }
}

struct SolvedMdp {
    graph: MdpGraph,
    solution: PolicySolution,
    hit_state_cap: bool,
    solver_engine: &'static str,
    expanded_states: usize,
    envelope_states: Option<usize>,
    pruned_dimensions: Vec<String>,
}

fn solve_bfs(
    pool: &ModPool,
    engine: &ActionEngine,
    start_state: CraftState,
    max_states: Option<usize>,
) -> Result<SolvedMdp> {
    let graph = MdpGraph::build_with_limit(pool, engine, start_state, max_states);
    let solution = solve_policy_iteration(&graph)?;
    let expanded_states = graph.num_states();
    let hit_state_cap = max_states.is_some_and(|cap| expanded_states >= cap);
    Ok(SolvedMdp {
        graph,
        solution,
        hit_state_cap,
        solver_engine: "bfs",
        expanded_states,
        envelope_states: None,
        pruned_dimensions: Vec::new(),
    })
}

fn solve_lao(
    pool: &ModPool,
    engine: &ActionEngine,
    start_state: CraftState,
    max_states: Option<usize>,
) -> Result<SolvedMdp> {
    let res = solve_lao_star(pool, engine, start_state, max_states)?;
    Ok(SolvedMdp {
        graph: res.graph,
        solution: res.solution,
        hit_state_cap: res.hit_state_cap,
        solver_engine: "lao_star",
        expanded_states: res.expanded_states,
        envelope_states: Some(res.envelope_states),
        pruned_dimensions: Vec::new(),
    })
}

fn solve_late_ref(
    dataset: &RepoeDataset,
    pool: &ModPool,
    engine: &ActionEngine,
    start_state: CraftState,
    max_states: Option<usize>,
) -> Result<SolvedMdp> {
    let res = solve_late_refinement(
        dataset,
        pool,
        &engine.spec,
        &engine.prices,
        start_state,
        engine.restart_state,
        engine.restart_cost,
        max_states,
        LateRefinementConfig::default(),
    )?;
    let expanded_states = if res.fine_expanded > 0 {
        res.fine_expanded
    } else {
        res.graph.num_states()
    };
    let envelope_states = if res.fine_envelope > 0 {
        Some(res.fine_envelope)
    } else {
        None
    };
    Ok(SolvedMdp {
        graph: res.graph,
        solution: res.solution,
        hit_state_cap: res.hit_state_cap,
        solver_engine: "late_refinement",
        expanded_states,
        envelope_states,
        pruned_dimensions: res.pruned_dimensions,
    })
}

fn solve_mdp_with_mode(
    dataset: &RepoeDataset,
    pool: &ModPool,
    engine: &ActionEngine,
    start_state: CraftState,
    max_states: Option<usize>,
    mode: Option<&str>,
) -> Result<SolvedMdp> {
    let normalized = mode.unwrap_or("auto").trim().to_ascii_lowercase();
    match normalized.as_str() {
        "bfs" => solve_bfs(pool, engine, start_state, max_states),
        "lao_star" | "laostar" | "lao*" => solve_lao(pool, engine, start_state, max_states),
        "late_refinement" | "late_ref" | "lateref" | "phase2" => {
            solve_late_ref(dataset, pool, engine, start_state, max_states)
        }
        "auto" | "" => {
            let target_complexity =
                pool.goal.required_mask.count_ones() + pool.goal.at_least_masks.len() as u32;
            if target_complexity >= 3 {
                if engine.spec.game == GameMode::Poe2 {
                    match solve_late_ref(dataset, pool, engine, start_state, max_states) {
                        Ok(lr) => Ok(lr),
                        Err(_) => match solve_lao(pool, engine, start_state, max_states) {
                            Ok(lao) => Ok(lao),
                            Err(_) => solve_bfs(pool, engine, start_state, max_states),
                        },
                    }
                } else {
                    match solve_lao(pool, engine, start_state, max_states) {
                        Ok(lao) => Ok(lao),
                        Err(_) => solve_bfs(pool, engine, start_state, max_states),
                    }
                }
            } else {
                let bfs = solve_bfs(pool, engine, start_state, max_states)?;
                if bfs.hit_state_cap {
                    let alt = solve_late_ref(dataset, pool, engine, start_state, max_states)
                        .or_else(|_| solve_lao(pool, engine, start_state, max_states));
                    if let Ok(refined) = alt {
                        let bfs_cost = bfs.solution.start_cost(&bfs.graph);
                        let refined_cost = refined.solution.start_cost(&refined.graph);
                        if refined_cost.is_finite()
                            && (!bfs_cost.is_finite() || refined_cost < bfs_cost)
                        {
                            return Ok(refined);
                        }
                    }
                }
                Ok(bfs)
            }
        }
        other => anyhow::bail!(
            "invalid solver_mode '{other}': expected 'auto', 'late_refinement', 'lao_star', or 'bfs'"
        ),
    }
}

fn handle_solve_craft(ptr: *const u8, len: usize) -> Result<WasmSolveResponse> {
    let raw = read_input_str(ptr, len)?;
    let req: WasmSolveRequest = serde_json::from_str(raw)?;
    req.spec.validate()?;

    let guard = STATE
        .lock()
        .map_err(|_| anyhow!("WASM state mutex poisoned"))?;
    let state = guard
        .as_ref()
        .ok_or_else(|| anyhow!("WASM dataset not initialized; call wasm_init_dataset first"))?;

    let dataset = &state.dataset;
    let mut prices = state.prices.clone();
    if let Some(overrides) = &req.prices_override {
        for (k, &v) in overrides {
            if v.is_finite() && v >= 0.0 {
                prices.prices.insert(k.clone(), v);
            }
        }
    }

    let mut spec = req.spec.clone();
    if let Some(cap) = req.max_states_override {
        spec.risk.max_states = Some(cap);
    } else if spec.risk.max_states.is_none() {
        spec.risk.max_states = Some(25_000);
    }

    let pool = ModPool::build(dataset, &spec)?;
    let mut pruned_methods = prune_irrelevant_methods(&mut spec, &pool, dataset);
    let unit = prices.unit.clone();

    let bases: Vec<BuyInBase> = if spec.buy_in_bases.is_empty() {
        vec![BuyInBase {
            name: format!("Clean {}", pool.base.name),
            cost: 0.05,
            rarity: None,
            initial_mods: Vec::new(),
        }]
    } else {
        spec.buy_in_bases.clone()
    };

    let track_w =
        spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
    let track_h = spec.game == GameMode::Poe2
        && (spec.has_method(CraftingMethod::HomogenisingExalt)
            || spec.has_method(CraftingMethod::HomogenisingCoronation));

    struct BaseResult {
        base: BuyInBase,
        engine: ActionEngine,
        solved: SolvedMdp,
        total_expected: f64,
    }

    let solver_mode = req.solver_mode.as_deref();
    let mut evaluated: Vec<BaseResult> = Vec::with_capacity(bases.len());
    for b in bases {
        let start_state = pool.state_from_buy_in_base(&b, &spec, track_w, track_h)?;
        let engine =
            ActionEngine::new(dataset, &pool, &spec, prices.clone(), start_state, b.cost);
        let solved = solve_mdp_with_mode(
            dataset,
            &pool,
            &engine,
            start_state,
            spec.risk.max_states,
            solver_mode,
        )?;
        let total_expected = b.cost + solved.solution.start_cost(&solved.graph);
        evaluated.push(BaseResult {
            base: b,
            engine,
            solved,
            total_expected,
        });
    }
    evaluated.sort_by(|a, b| a.total_expected.total_cmp(&b.total_expected));

    let best = evaluated
        .first()
        .ok_or_else(|| anyhow!("no buy-in bases evaluated"))?;
    for dim in &best.solved.pruned_dimensions {
        if !pruned_methods.contains(dim) {
            pruned_methods.push(dim.clone());
        }
    }
    let warnings = best.engine.price_warnings(&pool);

    let budget = req.budget.or(spec.risk.budget);
    // Keep single-threaded WASM Monte Carlo snappy while accurate.
    let rollouts = spec.risk.monte_carlo_rollouts.clamp(500, 4_000);
    let rn_prof = profile_stationary_policy(
        &best.solved.graph,
        &best.solved.solution.policy,
        &best.solved.solution.values,
        rollouts,
        budget.map(|b| (b - best.base.cost).max(0.0)),
        42,
    );

    let ra_sol = solve_risk_averse(
        &best.solved.graph,
        spec.risk.risk_aversion_lambda,
        &best.solved.solution.values,
    );
    let ra_prof = profile_stationary_policy(
        &best.solved.graph,
        &ra_sol.policy,
        &ra_sol.certainty_equiv,
        rollouts,
        budget.map(|b| (b - best.base.cost).max(0.0)),
        43,
    );

    let mut budget_prof_opt = None;
    let mut budget_dp_prob_opt = None;
    if let Some(total_b) = budget {
        let craft_b = (total_b - best.base.cost).max(0.0);
        if craft_b > 0.0 {
            let b_sol =
                solve_budget_survival(&best.solved.graph, craft_b, spec.risk.budget_buckets);
            let b_prof = profile_budget_policy(&best.solved.graph, &b_sol, rollouts, 44);
            budget_dp_prob_opt = Some(b_sol.start_survival_prob(&best.solved.graph));
            budget_prof_opt = Some(b_prof);
        }
    }

    let max_playbook_rows = req.top_playbook_rows.unwrap_or(24);
    let playbook = extract_playbook(
        &best.solved.graph,
        &best.solved.solution.policy,
        &best.solved.solution.values,
        &pool,
        &prices,
        max_playbook_rows,
    );

    let (shopping_list, cost_by_milestone, expected_steps) = if req.include_analytics {
        let analytics = analyze_policy(&best.solved.graph, &best.solved.solution, &pool);
        let denom = analytics.total_attributed_cost.max(1e-12);
        let total_targets = pool.goal.goal_target_count();
        let milestones = analytics
            .cost_by_milestone
            .into_iter()
            .map(|(hits, visits, spend)| MilestoneSpendRow {
                hits,
                total_targets,
                expected_visits: visits,
                expected_spend: spend,
                share_pct: 100.0 * spend / denom,
            })
            .collect();
        (
            analytics.shopping_list,
            milestones,
            Some(analytics.total_expected_steps),
        )
    } else {
        (Vec::new(), Vec::new(), None)
    };

    let entries = evaluated
        .iter()
        .map(|r| BuyInEntrySummary {
            name: r.base.name.clone(),
            buy_cost: r.base.cost,
            craft_ev: r.solved.solution.start_cost(&r.solved.graph),
            total_ev: r.total_expected,
            total_ev_formatted: prices.format_multi_currency(r.total_expected),
            states: r.solved.graph.num_states(),
            edges: r.solved.graph.num_edges(),
            state_capped: r.solved.hit_state_cap,
            solver_engine: r.solved.solver_engine.to_string(),
            expanded_states: r.solved.expanded_states,
            envelope_states: r.solved.envelope_states,
            first_action: r
                .solved
                .solution
                .start_action_name(&r.solved.graph)
                .unwrap_or("GOAL")
                .to_string(),
        })
        .collect();

    let (side_analysis, flip_opportunities) = extract_flip_arbitrage(
        &best.solved.graph,
        &best.solved.solution.policy,
        &best.solved.solution.values,
        &pool,
        &prices,
        best.total_expected,
    );

    Ok(WasmSolveResponse {
        game: spec.game,
        base_item: pool.base.name.clone(),
        item_class: pool.base.item_class.clone(),
        ilvl: pool.ilvl,
        goal: pool.goal.describe_goal(&spec.goal),
        unit,
        exchange_rates: prices.exchange_rates.clone(),
        solve_ms: 0.0, // Populated by browser Web Worker via `performance.now()`.
        warnings,
        entries,
        optimal_entry: best.base.name.clone(),
        optimal_buy_cost: best.base.cost,
        optimal_craft_ev: best.solved.solution.start_cost(&best.solved.graph),
        optimal_total_ev: best.total_expected,
        optimal_total_ev_formatted: prices.format_multi_currency(best.total_expected),
        risk_neutral: rn_prof,
        risk_averse: ra_prof,
        budget,
        budget_safe: budget_prof_opt,
        budget_dp_survival_prob: budget_dp_prob_opt,
        playbook,
        shopping_list,
        cost_by_milestone,
        expected_steps,
        side_analysis,
        flip_opportunities,
        pruned_methods,
    })
}

fn prune_irrelevant_methods(
    spec: &mut CraftSpec,
    pool: &ModPool,
    dataset: &RepoeDataset,
) -> Vec<String> {
    let mut pruned = Vec::new();
    if spec.game != GameMode::Poe2 {
        return pruned;
    }

    let target_groups: HashSet<&str> = pool
        .goal
        .targets
        .iter()
        .map(|t| t.group.as_str())
        .collect();

    let is_jewellery = matches!(pool.base.item_class.as_str(), "Ring" | "Amulet" | "Belt");
    if spec.has_method(CraftingMethod::CatalysingExaltation) && !is_jewellery {
        spec.enabled_methods
            .retain(|m| *m != CraftingMethod::CatalysingExaltation);
        pruned.push("Catalysing (non-jewellery)".to_string());
    }

    if spec.has_method(CraftingMethod::LichDesecrationOmens) {
        let has_lich_target = pool.desecrated_families.iter().any(|fam| {
            (target_groups.contains(fam.group.as_str())
                || fam.groups.iter().any(|g| target_groups.contains(g.as_str())))
                && fam.mods.iter().any(|m| {
                    let lo = m.id.to_ascii_lowercase();
                    lo.contains("amanamu") || lo.contains("kurgal") || lo.contains("ulaman")
                })
        });
        if !has_lich_target {
            spec.enabled_methods
                .retain(|m| *m != CraftingMethod::LichDesecrationOmens);
            pruned.push("Lich Omens (no Lich target)".to_string());
        }
    }

    if spec.has_method(CraftingMethod::ResistanceFlux) {
        let has_specific_ele_res = spec.goal.all_of.iter().any(|c| {
            matches!(
                c.group.as_str(),
                "FireResistance" | "ColdResistance" | "LightningResistance"
            )
        });
        if !has_specific_ele_res {
            spec.enabled_methods
                .retain(|m| *m != CraftingMethod::ResistanceFlux);
            pruned.push("Resistance Flux (no specific ele res)".to_string());
        }
    }

    if spec.has_method(CraftingMethod::BloodvialReforge) {
        let has_bf_target = pool.bloodforged_families.iter().any(|fam| {
            target_groups.contains(fam.group.as_str())
                || fam.groups.iter().any(|g| target_groups.contains(g.as_str()))
        });
        if pool.bloodforged_families.is_empty() || !has_bf_target {
            spec.enabled_methods
                .retain(|m| *m != CraftingMethod::BloodvialReforge);
            pruned.push("Bloodvial (no Bloodforged target)".to_string());
        }
    }

    if spec.has_method(CraftingMethod::ChaosWhittling) && pool.goal.whittle_threshold_ilvl <= 42 {
        spec.enabled_methods
            .retain(|m| *m != CraftingMethod::ChaosWhittling);
        pruned.push(format!(
            "Whittling (target req {} ≤ 42)",
            pool.goal.whittle_threshold_ilvl
        ));
    }

    if spec.has_method(CraftingMethod::Forgemark)
        && !pool.goal.targets.is_empty()
        && pool
            .goal
            .targets
            .iter()
            .all(|t| t.lowest_satisfying_ilvl > 64)
    {
        spec.enabled_methods
            .retain(|m| *m != CraftingMethod::Forgemark);
        pruned.push("Std Forgemark (all targets > ilvl 64)".to_string());
    }

    if !spec.essences.is_empty() {
        let before = spec.essences.len();
        spec.essences.retain(|ename| {
            let lo = ename.to_ascii_lowercase();
            if lo.contains("abyss") || lo.contains("breach") {
                return true;
            }
            let Some(ess) = dataset.essences.values().find(|e| e.name == *ename) else {
                return false;
            };
            let Some(mid) = ess
                .mods
                .get(&pool.base.item_class)
                .or_else(|| ess.mods.get("default"))
            else {
                return false;
            };
            let Some(mdef) = pool.all_mods.iter().find(|m| &m.id == mid) else {
                return false;
            };
            target_groups.contains(mdef.primary_group.as_str())
                || mdef.groups.iter().any(|g| target_groups.contains(g.as_str()))
        });
        if spec.essences.len() < before {
            pruned.push(format!(
                "{} off-target essence(s)",
                before - spec.essences.len()
            ));
        }
    }

    pruned
}

fn describe_state_structured(
    st: &CraftState,
    pool: &ModPool,
) -> (String, u8, u8, u8, u8, Vec<StateModTag>, Vec<String>) {
    let rarity = match st.rarity {
        ItemRarity::Normal => "Normal",
        ItemRarity::Magic => "Magic",
        ItemRarity::Rare => "Rare",
    }
    .to_string();

    let mut mod_tags = Vec::new();
    for (i, t) in pool.goal.targets.iter().enumerate() {
        let bit = 1u8 << i;
        if (st.target_mask & bit) != 0 {
            mod_tags.push(StateModTag {
                group: t.group.clone(),
                side: t.side,
                tier_max: t.tier_max,
                fractured: st.fractured.has_target(i as u8),
                desecrated: matches!(st.desecrated, DesecratedSlot::Target(idx) if idx as usize == i),
                crafted: matches!(st.crafted, CraftedSlot::Target(idx) if idx as usize == i),
                blocked: false,
            });
        } else if (st.blocked_target_mask & bit) != 0 {
            mod_tags.push(StateModTag {
                group: t.group.clone(),
                side: t.side,
                tier_max: t.tier_max,
                fractured: st.fractured.has_blocked_target(i as u8),
                desecrated: matches!(st.desecrated, DesecratedSlot::BlockedTarget { idx, .. } if idx as usize == i),
                crafted: matches!(st.crafted, CraftedSlot::BlockedTarget { idx, .. } if idx as usize == i),
                blocked: true,
            });
        }
    }

    let mut status_flags = Vec::new();
    if st.fractured.junk_p > 0 {
        status_flags.push(if st.fractured.junk_p == 1 {
            "Fractured non-target Prefix".to_string()
        } else {
            format!("{} Fractured non-target Prefixes", st.fractured.junk_p)
        });
    }
    if st.fractured.junk_s > 0 {
        status_flags.push(if st.fractured.junk_s == 1 {
            "Fractured non-target Suffix".to_string()
        } else {
            format!("{} Fractured non-target Suffixes", st.fractured.junk_s)
        });
    }
    match st.desecrated {
        DesecratedSlot::JunkPrefix { .. } => {
            status_flags.push("Desecrated filler Prefix".to_string())
        }
        DesecratedSlot::JunkSuffix { .. } => {
            status_flags.push("Desecrated filler Suffix".to_string())
        }
        _ => {}
    }
    match st.crafted {
        CraftedSlot::JunkPrefix { .. } => status_flags.push("Crafted filler Prefix".to_string()),
        CraftedSlot::JunkSuffix { .. } => status_flags.push("Crafted filler Suffix".to_string()),
        _ => {}
    }
    if st.forgemark_p > 0 || st.forgemark_s > 0 {
        status_flags.push("Unrevealed Forgemark".to_string());
    }
    if st.has_bloodmark {
        status_flags.push("Unrevealed Bloodmark".to_string());
    }
    match st.abyss_mark {
        1 => status_flags.push("Abyssal Mark (Prefix)".to_string()),
        2 => status_flags.push("Abyssal Mark (Suffix)".to_string()),
        3 => status_flags.push("Unrevealed Desecrated Prefix".to_string()),
        4 => status_flags.push("Unrevealed Desecrated Suffix".to_string()),
        5 => status_flags.push("Unrevealed Ancient Prefix".to_string()),
        6 => status_flags.push("Unrevealed Ancient Suffix".to_string()),
        _ => {}
    }
    if st.locks & LOCK_PREFIXES != 0 {
        status_flags.push("Prefixes Locked".to_string());
    }
    if st.locks & LOCK_SUFFIXES != 0 {
        status_flags.push("Suffixes Locked".to_string());
    }

    (
        rarity,
        st.filled_p(),
        pool.max_prefixes,
        st.filled_s(),
        pool.max_suffixes,
        mod_tags,
        status_flags,
    )
}

fn visible_state_key(st: &CraftState) -> (u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8) {
    let rarity_code = match st.rarity {
        ItemRarity::Normal => 0,
        ItemRarity::Magic => 1,
        ItemRarity::Rare => 2,
    };
    let desec_code = match st.desecrated {
        DesecratedSlot::None => 0,
        DesecratedSlot::Target(i) => 10 + i,
        DesecratedSlot::BlockedTarget { idx, .. } => 30 + idx,
        DesecratedSlot::JunkPrefix { .. } => 1,
        DesecratedSlot::JunkSuffix { .. } => 2,
    };
    let craft_code = match st.crafted {
        CraftedSlot::None => 0,
        CraftedSlot::Target(i) => 10 + i,
        CraftedSlot::BlockedTarget { idx, .. } => 30 + idx,
        CraftedSlot::JunkPrefix { .. } => 1,
        CraftedSlot::JunkSuffix { .. } => 2,
    };
    (
        rarity_code,
        st.target_mask,
        st.blocked_target_mask,
        st.fractured.target_mask,
        st.fractured.junk_p * 4 + st.fractured.junk_s,
        st.filled_p(),
        st.filled_s(),
        desec_code,
        craft_code,
        st.abyss_mark * 8 + u8::from(st.has_bloodmark) * 4 + st.forgemark_p + st.forgemark_s,
        st.locks,
    )
}

fn extract_playbook(
    graph: &MdpGraph,
    policy: &[Option<usize>],
    values: &[f64],
    pool: &ModPool,
    prices: &PriceTable,
    max_rows: usize,
) -> Vec<PlaybookRow> {
    let mut visited = vec![false; graph.num_states()];
    let mut q = VecDeque::new();
    let mut reachable_order: Vec<usize> = Vec::new();
    q.push_back(graph.start_id);
    visited[graph.start_id] = true;

    while let Some(sid) = q.pop_front() {
        if graph.is_goal[sid] {
            continue;
        }
        let Some(ai) = policy[sid] else {
            continue;
        };
        reachable_order.push(sid);
        let act = &graph.actions[sid][ai];
        match &act.transition {
            IndexedTransition::Standard(edges) => {
                for &(nid, p) in edges {
                    if p > 0.0 && !visited[nid] && !graph.is_goal[nid] {
                        visited[nid] = true;
                        q.push_back(nid);
                    }
                }
            }
            IndexedTransition::ChoiceReveal(draws)
            | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                for (_, opts) in draws {
                    if let Some(&best_nid) = opts
                        .iter()
                        .min_by(|&&a, &&b| values[a].total_cmp(&values[b]))
                        && !visited[best_nid]
                        && !graph.is_goal[best_nid]
                    {
                        visited[best_nid] = true;
                        q.push_back(best_nid);
                    }
                }
            }
        }
    }

    let max_hits = pool.goal.goal_target_count();

    let opt_edges = |sid: usize| -> Vec<(usize, f64)> {
        let Some(ai) = policy[sid] else {
            return Vec::new();
        };
        let act = &graph.actions[sid][ai];
        let mut map: HashMap<usize, f64> = HashMap::new();
        match &act.transition {
            IndexedTransition::Standard(edges) => {
                for &(nid, p) in edges {
                    if p > 0.0 {
                        *map.entry(nid).or_insert(0.0) += p;
                    }
                }
            }
            IndexedTransition::ChoiceReveal(draws)
            | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                for (p, opts) in draws {
                    if let Some(&best_nid) = opts
                        .iter()
                        .min_by(|&&a, &&b| values[a].total_cmp(&values[b]))
                    {
                        *map.entry(best_nid).or_insert(0.0) += *p;
                    }
                }
            }
        }
        map.into_iter().collect()
    };

    let mut main_by_milestone: HashMap<usize, usize> = HashMap::new();
    let mut cur_sid = graph.start_id;
    let mut cur_m = pool.goal.goal_progress(&graph.states[cur_sid]);
    if cur_m < max_hits {
        main_by_milestone.insert(cur_m, cur_sid);
    }

    for _ in 0..max_hits {
        if cur_m >= max_hits {
            break;
        }
        let cur_mask = graph.states[cur_sid].target_mask;
        let cur_val = values[cur_sid];
        let mut plateau_visited: HashSet<usize> = HashSet::new();
        let mut plateau_q: VecDeque<(usize, usize, f64)> = VecDeque::new();
        let mut advancing: HashMap<usize, (usize, f64)> = HashMap::new();
        plateau_visited.insert(cur_sid);
        plateau_q.push_back((cur_sid, 0, 1.0));

        while let Some((sid, depth, mass)) = plateau_q.pop_front() {
            if depth >= 10 {
                continue;
            }
            for (nid, p) in opt_edges(sid) {
                if nid == sid || graph.is_goal[nid] {
                    continue;
                }
                let nm = pool.goal.goal_progress(&graph.states[nid]);
                if nm > cur_m && nm < max_hits {
                    let entry = advancing.entry(nid).or_insert((depth, 0.0));
                    if depth < entry.0 {
                        entry.0 = depth;
                    }
                    entry.1 += mass * p;
                } else if nm == cur_m
                    && (graph.states[nid].target_mask & cur_mask) == cur_mask
                    && plateau_visited.insert(nid)
                {
                    plateau_q.push_back((nid, depth + 1, mass * p));
                }
            }
        }
        if advancing.is_empty() {
            let mut pv2: HashSet<usize> = HashSet::new();
            let mut pq2: VecDeque<(usize, usize, f64)> = VecDeque::new();
            pv2.insert(cur_sid);
            pq2.push_back((cur_sid, 0, 1.0));
            while let Some((sid, depth, mass)) = pq2.pop_front() {
                if depth >= 8 {
                    continue;
                }
                for (nid, p) in opt_edges(sid) {
                    if nid == sid || graph.is_goal[nid] {
                        continue;
                    }
                    let nm = pool.goal.goal_progress(&graph.states[nid]);
                    if nm > cur_m && nm < max_hits {
                        let entry = advancing.entry(nid).or_insert((depth, 0.0));
                        if depth < entry.0 {
                            entry.0 = depth;
                        }
                        entry.1 += mass * p;
                    } else if nm <= cur_m && pv2.insert(nid) {
                        pq2.push_back((nid, depth + 1, mass * p));
                    }
                }
            }
        }

        let best_next = advancing.into_iter().min_by(|&(a, (da, pa)), &(b, (db, pb))| {
            let sa = &graph.states[a];
            let sb = &graph.states[b];
            let sup_a = (sa.target_mask & cur_mask) == cur_mask;
            let sup_b = (sb.target_mask & cur_mask) == cur_mask;
            let direct_a = da == 0;
            let direct_b = db == 0;
            let dec_a = values[a] <= cur_val + 1e-6;
            let dec_b = values[b] <= cur_val + 1e-6;
            let clean_a = sa.blocked_target_mask == 0;
            let clean_b = sb.blocked_target_mask == 0;
            let step1_a = pool.goal.goal_progress(sa) == cur_m + 1;
            let step1_b = pool.goal.goal_progress(sb) == cur_m + 1;
            sup_b
                .cmp(&sup_a)
                .then_with(|| direct_b.cmp(&direct_a))
                .then_with(|| dec_b.cmp(&dec_a))
                .then_with(|| clean_b.cmp(&clean_a))
                .then_with(|| step1_b.cmp(&step1_a))
                .then_with(|| da.cmp(&db))
                .then_with(|| values[a].total_cmp(&values[b]))
                .then_with(|| pb.total_cmp(&pa))
        });

        let Some((next_sid, _)) = best_next else {
            break;
        };
        cur_sid = next_sid;
        cur_m = pool.goal.goal_progress(&graph.states[cur_sid]);
        main_by_milestone.insert(cur_m, cur_sid);
    }

    let mut selected: Vec<usize> = Vec::new();
    let start_hits = pool.goal.goal_progress(&graph.states[graph.start_id]);
    let phases_remaining = max_hits.saturating_sub(start_hits).max(1);
    let per_milestone = (max_rows / phases_remaining).clamp(4, 6);
    for hits in start_hits..max_hits {
        let mut group: Vec<usize> = reachable_order
            .iter()
            .copied()
            .filter(|&sid| pool.goal.goal_progress(&graph.states[sid]) == hits)
            .collect();
        group.sort_by(|&a, &b| values[a].total_cmp(&values[b]));

        let mut seen_vis_action: HashSet<(
            (u8, u8, u8, u8, u8, u8, u8, u8, u8, u8, u8),
            &str,
        )> = HashSet::new();
        let mut seen_actions: HashSet<&str> = HashSet::new();
        let mut seen_target_action: HashSet<(u8, u8, &str)> = HashSet::new();
        let mut added = 0usize;

        if let Some(&main_sid) = main_by_milestone.get(&hits) {
            selected.push(main_sid);
            if let Some(ai) = policy[main_sid] {
                let act_name = graph.actions[main_sid][ai].name.as_str();
                let st = &graph.states[main_sid];
                seen_actions.insert(act_name);
                seen_vis_action.insert((visible_state_key(st), act_name));
                seen_target_action.insert((st.target_mask, st.blocked_target_mask, act_name));
            }
            added += 1;
        } else if hits == pool.goal.goal_progress(&graph.states[graph.start_id]) {
            selected.push(graph.start_id);
            if let Some(ai) = policy[graph.start_id] {
                let act_name = graph.actions[graph.start_id][ai].name.as_str();
                let st = &graph.states[graph.start_id];
                seen_actions.insert(act_name);
                seen_vis_action.insert((visible_state_key(st), act_name));
                seen_target_action.insert((st.target_mask, st.blocked_target_mask, act_name));
            }
            added += 1;
        }
        for &sid in &group {
            if added >= per_milestone || selected.len() >= max_rows {
                break;
            }
            if selected.contains(&sid) {
                continue;
            }
            let act_name = policy[sid]
                .map(|ai| graph.actions[sid][ai].name.as_str())
                .unwrap_or("");
            let st = &graph.states[sid];
            let vkey = visible_state_key(st);
            if seen_actions.insert(act_name) {
                seen_vis_action.insert((vkey, act_name));
                seen_target_action.insert((st.target_mask, st.blocked_target_mask, act_name));
                selected.push(sid);
                added += 1;
            }
        }
        for &sid in &group {
            if added >= per_milestone || selected.len() >= max_rows {
                break;
            }
            if selected.contains(&sid) {
                continue;
            }
            let act_name = policy[sid]
                .map(|ai| graph.actions[sid][ai].name.as_str())
                .unwrap_or("");
            let st = &graph.states[sid];
            let vkey = visible_state_key(st);
            if seen_target_action.insert((st.target_mask, st.blocked_target_mask, act_name))
                && seen_vis_action.insert((vkey, act_name))
            {
                selected.push(sid);
                added += 1;
            }
        }
        for &sid in &group {
            if added >= per_milestone || selected.len() >= max_rows {
                break;
            }
            if selected.contains(&sid) {
                continue;
            }
            let act_name = policy[sid]
                .map(|ai| graph.actions[sid][ai].name.as_str())
                .unwrap_or("");
            let vkey = visible_state_key(&graph.states[sid]);
            if seen_vis_action.insert((vkey, act_name)) {
                selected.push(sid);
                added += 1;
            }
        }
    }

    let unit = &prices.unit;
    let mut rows = Vec::new();
    for sid in selected.into_iter().take(max_rows) {
        let Some(ai) = policy[sid] else {
            continue;
        };
        let act = &graph.actions[sid][ai];
        let mut p_self = 0.0;
        match &act.transition {
            IndexedTransition::Standard(edges) => {
                for &(nid, p) in edges {
                    if nid == sid {
                        p_self += p;
                    }
                }
            }
            IndexedTransition::ChoiceReveal(draws)
            | IndexedTransition::ChoiceRevealWithReroll(draws) => {
                for (p, opts) in draws {
                    if let Some(&best_nid) = opts
                        .iter()
                        .min_by(|&&a, &&b| values[a].total_cmp(&values[b]))
                        && best_nid == sid
                    {
                        p_self += *p;
                    }
                }
            }
        }

        let note = if p_self > 0.05 {
            let avg_tries = 1.0 / (1.0 - p_self);
            format!(
                "~{avg_tries:.1} clicks on avg to change state (~{:.2}{unit})",
                avg_tries * act.cost
            )
        } else if matches!(act.transition, IndexedTransition::ChoiceRevealWithReroll(_)) {
            "Pick best of 3 options (reroll once if all miss)".to_string()
        } else if matches!(act.transition, IndexedTransition::ChoiceReveal(_)) {
            "Pick best of 3 options at Well of Souls".to_string()
        } else {
            format!("Single click ({:.2}{unit})", act.cost)
        };

        let st = &graph.states[sid];
        let (rarity, filled_p, max_p, filled_s, max_s, mod_tags, status_flags) =
            describe_state_structured(st, pool);

        rows.push(PlaybookRow {
            milestone_hits: pool.goal.goal_progress(st),
            state_label: st.describe_with_cap(
                &pool.goal.targets,
                pool.max_prefixes,
                pool.max_suffixes,
            ),
            is_start: sid == graph.start_id,
            rarity,
            filled_p,
            max_p,
            filled_s,
            max_s,
            mod_tags,
            status_flags,
            remaining_ev: values[sid],
            remaining_ev_formatted: prices.format_multi_currency(values[sid]),
            action_name: act.name.clone(),
            action_cost: act.cost,
            note,
        });
    }
    rows
}

fn extract_flip_arbitrage(
    graph: &MdpGraph,
    policy: &[Option<usize>],
    values: &[f64],
    pool: &ModPool,
    prices: &PriceTable,
    optimal_from_scratch_ev: f64,
) -> (Option<SideCompletionAnalysis>, Vec<FlipOpportunityRow>) {
    let req_p = pool.goal.required_mask & pool.goal.prefix_target_mask;
    let req_s = pool.goal.required_mask & pool.goal.suffix_target_mask;

    let mut best_finish_suffixes = f64::INFINITY;
    let mut best_finish_prefixes = f64::INFINITY;
    let mut best_by_sig: HashMap<(u8, u8, bool, bool), usize> = HashMap::new();

    for (sid, st) in graph.states.iter().enumerate() {
        if graph.is_goal[sid] || !values[sid].is_finite() {
            continue;
        }
        let v = values[sid];
        if req_p != 0 && req_s != 0 && !st.has_any_fractured() && !st.has_unrevealed_marks() && !st.has_unrevealed_bone() {
            if (st.target_mask & req_p) == req_p
                && (st.target_mask & req_s) == 0
                && v < best_finish_suffixes
            {
                best_finish_suffixes = v;
            }
            if (st.target_mask & req_s) == req_s
                && (st.target_mask & req_p) == 0
                && v < best_finish_prefixes
            {
                best_finish_prefixes = v;
            }
        }
        let total_goal_targets = pool.goal.goal_target_count();
        let hits = pool.goal.goal_progress(st);
        let savings = optimal_from_scratch_ev - v;
        if hits >= 1
            && hits < total_goal_targets
            && st.blocked_target_mask == 0
            && !st.has_unrevealed_marks()
            && !st.has_unrevealed_bone()
            && savings > 0.05
        {
            let sig = (
                st.target_mask,
                st.fractured.target_mask,
                st.open_p_for_cap(pool.max_prefixes) > 0,
                st.open_s_for_cap(pool.max_suffixes) > 0,
            );
            best_by_sig
                .entry(sig)
                .and_modify(|prev_id| {
                    if v < values[*prev_id] {
                        *prev_id = sid;
                    }
                })
                .or_insert(sid);
        }
    }

    let side_analysis = if best_finish_prefixes.is_finite() && best_finish_suffixes.is_finite() {
        let (harder_side, recommended_buy_side, ratio, summary) =
            if best_finish_suffixes > best_finish_prefixes * 1.05 {
                let r = best_finish_suffixes / best_finish_prefixes.max(1e-6);
                (
                    "Suffixes".to_string(),
                    "Buy Finished Suffixes → Craft Prefixes".to_string(),
                    r,
                    format!(
                        "Suffixes are {r:.1}× harder to roll than Prefixes. Search PoE2 Trade for bases with your target Suffixes already done (even with dead Prefixes) and finish Prefixes yourself."
                    ),
                )
            } else if best_finish_prefixes > best_finish_suffixes * 1.05 {
                let r = best_finish_prefixes / best_finish_suffixes.max(1e-6);
                (
                    "Prefixes".to_string(),
                    "Buy Finished Prefixes → Craft Suffixes".to_string(),
                    r,
                    format!(
                        "Prefixes are {r:.1}× harder to roll than Suffixes. Search PoE2 Trade for bases with your target Prefixes already done (even with dead Suffixes) and finish Suffixes yourself."
                    ),
                )
            } else {
                (
                    "Balanced".to_string(),
                    "Either Side Works (Balanced Difficulty)".to_string(),
                    1.0,
                    "Prefixes and Suffixes cost roughly the same to finish — snipe whichever half is priced cheaper on PoE2 Trade.".to_string(),
                )
            };
        Some(SideCompletionAnalysis {
            finish_prefixes_ev: best_finish_prefixes,
            finish_suffixes_ev: best_finish_suffixes,
            harder_side,
            difficulty_ratio: ratio,
            recommended_buy_side,
            summary,
        })
    } else {
        None
    };

    let mut flip_ids: Vec<usize> = best_by_sig.into_values().collect();
    flip_ids.sort_by(|&a, &b| values[a].total_cmp(&values[b]));

    let clause_progress = |st: &CraftState| -> (u8, Vec<usize>) {
        let req_hits = st.target_mask & pool.goal.required_mask;
        let grp_hits = pool
            .goal
            .at_least_masks
            .iter()
            .map(|&(k, mask)| ((st.target_mask & mask).count_ones() as usize).min(k))
            .collect();
        (req_hits, grp_hits)
    };
    let mut non_dominated: Vec<usize> = Vec::with_capacity(flip_ids.len());
    for &cand in &flip_ids {
        let sc = &graph.states[cand];
        let vc = values[cand];
        let (req_c, grp_c) = clause_progress(sc);
        let dominated = flip_ids.iter().any(|&other| {
            if other == cand {
                return false;
            }
            let so = &graph.states[other];
            if values[other] > vc + 0.01 || so.fractured.target_mask != sc.fractured.target_mask {
                return false;
            }
            if (so.target_mask & sc.target_mask) != so.target_mask || so.target_mask == sc.target_mask {
                return false;
            }
            let (req_o, grp_o) = clause_progress(so);
            (req_o & req_c) == req_c && grp_o.iter().zip(&grp_c).all(|(&go, &gc)| go >= gc)
        });
        if !dominated {
            non_dominated.push(cand);
        }
    }
    let flip_ids = non_dominated;

    let total_targets = pool.goal.goal_target_count();
    let flip_opportunities: Vec<FlipOpportunityRow> = flip_ids
        .into_iter()
        .take(8)
        .map(|sid| {
            let st = &graph.states[sid];
            let v = values[sid];
            let hits = pool.goal.goal_progress(st);
            let act_name = policy[sid]
                .map(|ai| graph.actions[sid][ai].name.clone())
                .unwrap_or_else(|| "—".to_string());
            let (_, filled_p, max_p, filled_s, max_s, mod_tags, status_flags) =
                describe_state_structured(st, pool);
            let category_badge = if req_p != 0
                && (st.target_mask & req_p) == req_p
                && (st.target_mask & req_s) != req_s
            {
                "Prefixes Done".to_string()
            } else if req_s != 0
                && (st.target_mask & req_s) == req_s
                && (st.target_mask & req_p) != req_p
            {
                "Suffixes Done".to_string()
            } else if st.fractured.target_mask != 0 && hits == 1 {
                "Fractured Base".to_string()
            } else {
                format!("{hits}/{total_targets} Targets")
            };
            FlipOpportunityRow {
                state_label: st.describe_with_cap(
                    &pool.goal.targets,
                    pool.max_prefixes,
                    pool.max_suffixes,
                ),
                hits,
                total_targets,
                category_badge,
                filled_p,
                max_p,
                filled_s,
                max_s,
                mod_tags,
                status_flags,
                has_fractured_target: st.fractured.target_mask != 0,
                remaining_craft_ev: v,
                remaining_craft_ev_formatted: prices.format_multi_currency(v),
                max_buy_price_at_breakeven: (optimal_from_scratch_ev - v).max(0.0),
                best_first_action: act_name,
            }
        })
        .collect();

    (side_analysis, flip_opportunities)
}
