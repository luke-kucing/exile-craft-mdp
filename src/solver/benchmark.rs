use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, anyhow};
use rayon::prelude::*;
use serde::Serialize;

use crate::data::repoe::{PriceTable, RepoeDataset};
use crate::data::spec::{BuyInBase, CraftSpec, CraftingMethod, GameMode};
use crate::engine::actions::ActionEngine;
use crate::engine::mod_pool::ModPool;
use crate::service::{CompileGoalRequest, CraftService, PresetSummary, prune_irrelevant_methods};
use crate::solver::graph::MdpGraph;
use crate::solver::human_regret::{
    HumanRegretRow, HumanStrategy, evaluate_human_regret_on_graph,
    evaluate_human_regret_with_concrete,
};
use crate::solver::lao_star::solve_lao_star;
use crate::solver::late_refinement::{LateRefinementConfig, solve_late_refinement};
use crate::solver::policy_iteration::{PolicySolution, solve_policy_iteration};
use crate::solver::policy_rag::{
    CraftSignature, PolicyRagIndex, WarmStartEvalRow, build_warm_start_policy, cosine_similarity,
    embed_craft, evaluate_warm_start,
};
use crate::solver::residual::{
    ConcreteResidualModel, DEFAULT_RIDGE_LAMBDA, KumoExportManifest, ResidualSample,
    SolvedCraftInput, collect_concrete_residual_samples, export_kumo_relational_bundle,
};
use crate::solver::steering::{
    StateActionGroup, SteeringModel, SteeringTrainConfig, SteeringTrainMetrics,
    collect_training_groups_from_solution, evaluate_steering_groups, solve_steered_lao_star,
    train_steering_model,
};

/// Default relative path for the trained Phase 3 Model A action-steering prior.
pub const DEFAULT_STEERING_MODEL_REL: &str = "data/models/action_steering_v1.json";

/// Default Top-K action budget for `BenchStrategy::SteeredLaoStar`.
pub const DEFAULT_STEERING_TOP_K: usize = 8;

/// Solver strategy evaluated by the PoE2-CraftBench benchmark harness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchStrategy {
    /// Unpruned BFS state expansion capped at `cap`.
    BfsCapped,
    /// Goal-pruned BFS state expansion capped at `cap`.
    BfsPruned,
    /// Unpruned Heuristic-Steered LAO* capped at `cap`.
    LaoStar,
    /// Goal-pruned Heuristic-Steered LAO* capped at `cap`.
    LaoStarPruned,
    /// Goal-pruned Price-Conditioned Late-Milestone Refinement capped at `cap`.
    LateRefinement,
    /// Goal-pruned Certified Top-K Neural-Steered LAO* capped at `cap`.
    SteeredLaoStar,
    /// High-cap goal-pruned BFS oracle baseline capped at `oracle_cap`.
    BfsOracle,
}

impl BenchStrategy {
    pub const ALL: &'static [BenchStrategy] = &[
        BenchStrategy::BfsCapped,
        BenchStrategy::BfsPruned,
        BenchStrategy::LaoStar,
        BenchStrategy::LaoStarPruned,
        BenchStrategy::LateRefinement,
        BenchStrategy::SteeredLaoStar,
        BenchStrategy::BfsOracle,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            BenchStrategy::BfsCapped => "bfs_capped",
            BenchStrategy::BfsPruned => "bfs_pruned",
            BenchStrategy::LaoStar => "lao_star",
            BenchStrategy::LaoStarPruned => "lao_star_pruned",
            BenchStrategy::LateRefinement => "late_refinement",
            BenchStrategy::SteeredLaoStar => "steered_lao_star",
            BenchStrategy::BfsOracle => "bfs_oracle",
        }
    }

    pub fn uses_pruning(&self) -> bool {
        match self {
            BenchStrategy::BfsCapped | BenchStrategy::LaoStar => false,
            BenchStrategy::BfsPruned
            | BenchStrategy::LaoStarPruned
            | BenchStrategy::LateRefinement
            | BenchStrategy::SteeredLaoStar
            | BenchStrategy::BfsOracle => true,
        }
    }

    pub fn state_limit(&self, cap: usize, oracle_cap: usize) -> usize {
        match self {
            BenchStrategy::BfsCapped
            | BenchStrategy::BfsPruned
            | BenchStrategy::LaoStar
            | BenchStrategy::LaoStarPruned
            | BenchStrategy::LateRefinement
            | BenchStrategy::SteeredLaoStar => cap,
            BenchStrategy::BfsOracle => oracle_cap,
        }
    }
}

/// Single `(case, strategy)` row in a solver benchmark report.
#[derive(Debug, Clone, Serialize)]
pub struct SolverBenchRow {
    pub case_id: String,
    pub label: String,
    pub strategy: String,
    pub buy_in_name: String,
    pub total_ev_div: f64,
    pub oracle_ev_div: f64,
    pub ev_gap_pct: f64,
    pub states: usize,
    pub expanded_states: usize,
    pub envelope_states: Option<usize>,
    pub edges: usize,
    pub hit_cap: bool,
    pub solve_ms: f64,
    pub first_action: String,
    pub pruned_methods: Vec<String>,
}

/// Full reproducible solver benchmark report across all selected cases and strategies.
#[derive(Debug, Clone, Serialize)]
pub struct SolverBenchReport {
    pub generated_at_unix: u64,
    pub cap: usize,
    pub oracle_cap: usize,
    pub rows: Vec<SolverBenchRow>,
}

/// Source definition for a benchmark case.
#[derive(Debug, Clone)]
pub enum BenchCaseSource {
    Preset {
        preset_id: &'static str,
    },
    NaturalGoal {
        prompt: &'static str,
        method_mode: &'static str,
    },
}

/// Curated benchmark case descriptor.
#[derive(Debug, Clone)]
pub struct BenchCaseDef {
    pub case_id: &'static str,
    pub label: &'static str,
    pub source: BenchCaseSource,
}

/// Curated 8-case PoE2 1.0.0 solver benchmark suite.
pub fn default_bench_cases() -> Vec<BenchCaseDef> {
    vec![
        BenchCaseDef {
            case_id: "poe2_gloves_haunted_katla",
            label: "Haunted Katla Gloves (preset)",
            source: BenchCaseSource::Preset {
                preset_id: "poe2_gloves_haunted_katla",
            },
        },
        BenchCaseDef {
            case_id: "poe2_ritual_tablet_rerolls",
            label: "Ritual Tablet Rerolls (preset)",
            source: BenchCaseSource::Preset {
                preset_id: "poe2_ritual_tablet_rerolls",
            },
        },
        BenchCaseDef {
            case_id: "poe2_vile_robe_es",
            label: "Vile Robe ES (preset)",
            source: BenchCaseSource::Preset {
                preset_id: "poe2_vile_robe_es",
            },
        },
        BenchCaseDef {
            case_id: "poe2_siphoning_wand_1_0",
            label: "Siphoning Wand 1.0 (preset)",
            source: BenchCaseSource::Preset {
                preset_id: "poe2_siphoning_wand_1_0",
            },
        },
        BenchCaseDef {
            case_id: "poe2_gemini_bow_phys_full_repoe",
            label: "Gemini Bow Phys Full RePoE (preset)",
            source: BenchCaseSource::Preset {
                preset_id: "poe2_gemini_bow_phys_full_repoe",
            },
        },
        BenchCaseDef {
            case_id: "poe2_solar_amulet_3skills_spirit",
            label: "Solar Amulet +3 Skills Spirit (preset)",
            source: BenchCaseSource::Preset {
                preset_id: "poe2_solar_amulet_3skills_spirit",
            },
        },
        BenchCaseDef {
            case_id: "goal_800_pdps_mace",
            label: "Natural Goal: 800 pDPS Mace (full)",
            source: BenchCaseSource::NaturalGoal {
                prompt: "800 pdps mace",
                method_mode: "full",
            },
        },
        BenchCaseDef {
            case_id: "goal_ring_life_rarity_res",
            label: "Natural Goal: Ring 100 Life + Rarity + 75 Ele Res (full)",
            source: BenchCaseSource::NaturalGoal {
                prompt: "ring with 100 life rarity 75 ele res",
                method_mode: "full",
            },
        },
    ]
}

struct BaseEval {
    buy_in_name: String,
    total_ev_div: f64,
    states: usize,
    expanded_states: usize,
    envelope_states: Option<usize>,
    edges: usize,
    hit_cap: bool,
    first_action: String,
    pruned_dimensions: Vec<String>,
}

enum BaseSolveOutcome {
    Solved(BaseEval),
    Failed {
        buy_in_name: String,
        states: usize,
        expanded_states: usize,
        envelope_states: Option<usize>,
        edges: usize,
        hit_cap: bool,
        reason: String,
    },
}

#[allow(clippy::too_many_arguments)]
fn solve_base_with_strategy(
    strategy: BenchStrategy,
    dataset: &RepoeDataset,
    pool: &ModPool,
    spec: &CraftSpec,
    prices: &PriceTable,
    base: &BuyInBase,
    limit: usize,
    track_w: bool,
    track_h: bool,
    steering_model: Option<&SteeringModel>,
) -> Result<BaseSolveOutcome> {
    let start_state = pool.state_from_buy_in_base(base, spec, track_w, track_h)?;

    match strategy {
        BenchStrategy::BfsCapped | BenchStrategy::BfsPruned | BenchStrategy::BfsOracle => {
            let engine =
                ActionEngine::new(dataset, pool, spec, prices.clone(), start_state, base.cost);
            let graph = MdpGraph::build_with_limit(pool, &engine, start_state, Some(limit));
            let states = graph.num_states();
            let edges = graph.num_edges();
            let hit_cap = states >= limit;
            match solve_policy_iteration(&graph) {
                Ok(sol) => {
                    let total_ev_div = base.cost + sol.start_cost(&graph);
                    let first_action = sol
                        .start_action_name(&graph)
                        .unwrap_or("GOAL")
                        .to_string();
                    Ok(BaseSolveOutcome::Solved(BaseEval {
                        buy_in_name: base.name.clone(),
                        total_ev_div,
                        states,
                        expanded_states: states,
                        envelope_states: None,
                        edges,
                        hit_cap,
                        first_action,
                        pruned_dimensions: Vec::new(),
                    }))
                }
                Err(err) => Ok(BaseSolveOutcome::Failed {
                    buy_in_name: base.name.clone(),
                    states,
                    expanded_states: states,
                    envelope_states: None,
                    edges,
                    hit_cap,
                    reason: err.to_string(),
                }),
            }
        }
        BenchStrategy::LaoStar | BenchStrategy::LaoStarPruned => {
            let engine =
                ActionEngine::new(dataset, pool, spec, prices.clone(), start_state, base.cost);
            match solve_lao_star(pool, &engine, start_state, Some(limit)) {
                Ok(res) => {
                    let states = res.graph.num_states();
                    let edges = res.graph.num_edges();
                    let total_ev_div = base.cost + res.solution.start_cost(&res.graph);
                    let first_action = res
                        .solution
                        .start_action_name(&res.graph)
                        .unwrap_or("GOAL")
                        .to_string();
                    Ok(BaseSolveOutcome::Solved(BaseEval {
                        buy_in_name: base.name.clone(),
                        total_ev_div,
                        states,
                        expanded_states: res.expanded_states,
                        envelope_states: Some(res.envelope_states),
                        edges,
                        hit_cap: res.hit_state_cap,
                        first_action,
                        pruned_dimensions: Vec::new(),
                    }))
                }
                Err(err) => Ok(BaseSolveOutcome::Failed {
                    buy_in_name: base.name.clone(),
                    states: 0,
                    expanded_states: 0,
                    envelope_states: None,
                    edges: 0,
                    hit_cap: false,
                    reason: err.to_string(),
                }),
            }
        }
        BenchStrategy::LateRefinement => {
            match solve_late_refinement(
                dataset,
                pool,
                spec,
                prices,
                start_state,
                start_state,
                base.cost,
                Some(limit),
                LateRefinementConfig::default(),
            ) {
                Ok(res) => {
                    let states = res.graph.num_states();
                    let edges = res.graph.num_edges();
                    let total_ev_div = base.cost + res.solution.start_cost(&res.graph);
                    let first_action = res
                        .solution
                        .start_action_name(&res.graph)
                        .unwrap_or("GOAL")
                        .to_string();
                    Ok(BaseSolveOutcome::Solved(BaseEval {
                        buy_in_name: base.name.clone(),
                        total_ev_div,
                        states,
                        expanded_states: res.fine_expanded,
                        envelope_states: Some(res.fine_envelope),
                        edges,
                        hit_cap: res.hit_state_cap,
                        first_action,
                        pruned_dimensions: res.pruned_dimensions,
                    }))
                }
                Err(err) => Ok(BaseSolveOutcome::Failed {
                    buy_in_name: base.name.clone(),
                    states: 0,
                    expanded_states: 0,
                    envelope_states: None,
                    edges: 0,
                    hit_cap: false,
                    reason: err.to_string(),
                }),
            }
        }
        BenchStrategy::SteeredLaoStar => {
            let model = steering_model.ok_or_else(|| {
                anyhow!("BenchStrategy::SteeredLaoStar requires a loaded SteeringModel")
            })?;
            let engine =
                ActionEngine::new(dataset, pool, spec, prices.clone(), start_state, base.cost);
            match solve_steered_lao_star(
                pool,
                &engine,
                start_state,
                Some(limit),
                model,
                DEFAULT_STEERING_TOP_K,
            ) {
                Ok(res) => {
                    let states = res.graph.num_states();
                    let edges = res.graph.num_edges();
                    let total_ev_div = base.cost + res.solution.start_cost(&res.graph);
                    let first_action = res
                        .solution
                        .start_action_name(&res.graph)
                        .unwrap_or("GOAL")
                        .to_string();
                    Ok(BaseSolveOutcome::Solved(BaseEval {
                        buy_in_name: base.name.clone(),
                        total_ev_div,
                        states,
                        expanded_states: res.expanded_states,
                        envelope_states: Some(res.envelope_states),
                        edges,
                        hit_cap: res.hit_state_cap,
                        first_action,
                        pruned_dimensions: Vec::new(),
                    }))
                }
                Err(err) => Ok(BaseSolveOutcome::Failed {
                    buy_in_name: base.name.clone(),
                    states: 0,
                    expanded_states: 0,
                    envelope_states: None,
                    edges: 0,
                    hit_cap: false,
                    reason: err.to_string(),
                }),
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_case_strategy(
    case: &BenchCaseDef,
    strategy: BenchStrategy,
    base_spec: &CraftSpec,
    dataset: &RepoeDataset,
    pool: &ModPool,
    prices: &PriceTable,
    cap: usize,
    oracle_cap: usize,
    steering_model: Option<&SteeringModel>,
) -> Result<SolverBenchRow> {
    let t0 = Instant::now();
    let mut spec = base_spec.clone();
    let pruned_methods = if strategy.uses_pruning() {
        prune_irrelevant_methods(&mut spec, pool, dataset)
    } else {
        Vec::new()
    };
    let limit = strategy.state_limit(cap, oracle_cap);
    spec.risk.max_states = Some(limit);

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

    let outcomes: Vec<BaseSolveOutcome> = bases
        .par_iter()
        .map(|b| {
            solve_base_with_strategy(
                strategy,
                dataset,
                pool,
                &spec,
                prices,
                b,
                limit,
                track_w,
                track_h,
                steering_model,
            )
        })
        .collect::<Result<Vec<_>>>()?;

    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut solved: Vec<BaseEval> = Vec::new();
    let mut first_failed: Option<(String, usize, usize, Option<usize>, usize, bool, String)> = None;
    for outcome in outcomes {
        match outcome {
            BaseSolveOutcome::Solved(ev) => solved.push(ev),
            BaseSolveOutcome::Failed {
                buy_in_name,
                states,
                expanded_states,
                envelope_states,
                edges,
                hit_cap,
                reason,
            } => {
                if first_failed.is_none() {
                    first_failed = Some((
                        buy_in_name,
                        states,
                        expanded_states,
                        envelope_states,
                        edges,
                        hit_cap,
                        reason,
                    ));
                }
            }
        }
    }

    if !solved.is_empty() {
        solved.sort_by(|a, b| a.total_ev_div.total_cmp(&b.total_ev_div));
        let best = &solved[0];
        let mut pruned_all = pruned_methods;
        for dim in &best.pruned_dimensions {
            if !pruned_all.contains(dim) {
                pruned_all.push(dim.clone());
            }
        }
        Ok(SolverBenchRow {
            case_id: case.case_id.to_string(),
            label: case.label.to_string(),
            strategy: strategy.as_str().to_string(),
            buy_in_name: best.buy_in_name.clone(),
            total_ev_div: best.total_ev_div,
            oracle_ev_div: 0.0,
            ev_gap_pct: 0.0,
            states: best.states,
            expanded_states: best.expanded_states,
            envelope_states: best.envelope_states,
            edges: best.edges,
            hit_cap: best.hit_cap,
            solve_ms,
            first_action: best.first_action.clone(),
            pruned_methods: pruned_all,
        })
    } else if let Some((
        buy_in_name,
        states,
        expanded_states,
        envelope_states,
        edges,
        hit_cap,
        reason,
    )) = first_failed
    {
        Ok(SolverBenchRow {
            case_id: case.case_id.to_string(),
            label: case.label.to_string(),
            strategy: strategy.as_str().to_string(),
            buy_in_name,
            total_ev_div: f64::INFINITY,
            oracle_ev_div: 0.0,
            ev_gap_pct: f64::INFINITY,
            states,
            expanded_states,
            envelope_states,
            edges,
            hit_cap,
            solve_ms,
            first_action: format!("UNSOLVED: {reason}"),
            pruned_methods,
        })
    } else {
        Err(anyhow!("no buy-in bases evaluated for case '{}'", case.case_id))
    }
}

fn resolve_case_spec(
    svc: &CraftService,
    case: &BenchCaseDef,
    presets: &HashMap<String, PresetSummary>,
) -> Result<(CraftSpec, Option<String>)> {
    match &case.source {
        BenchCaseSource::Preset { preset_id } => {
            let preset = presets
                .get(*preset_id)
                .ok_or_else(|| anyhow!("benchmark preset '{preset_id}' not found in examples/"))?;
            Ok((preset.spec.clone(), Some(preset.repoe_dir.clone())))
        }
        BenchCaseSource::NaturalGoal {
            prompt,
            method_mode,
        } => {
            let compiled = svc.compile_natural_goal(&CompileGoalRequest {
                prompt: (*prompt).to_string(),
                current_base: None,
                ilvl: None,
                method_mode: Some((*method_mode).to_string()),
            })?;
            Ok((compiled.spec, Some(compiled.repoe_dir)))
        }
    }
}

fn select_bench_cases(filter: Option<&str>) -> Result<Vec<BenchCaseDef>> {
    let all_cases = default_bench_cases();
    let selected: Vec<BenchCaseDef> = match filter.map(str::trim).filter(|s| !s.is_empty()) {
        Some(needle) => {
            let lo = needle.to_ascii_lowercase();
            all_cases
                .into_iter()
                .filter(|c| {
                    c.case_id.to_ascii_lowercase().contains(&lo)
                        || c.label.to_ascii_lowercase().contains(&lo)
                })
                .collect()
        }
        None => all_cases,
    };

    if selected.is_empty() {
        let available: Vec<&str> = default_bench_cases().iter().map(|c| c.case_id).collect();
        anyhow::bail!(
            "no benchmark cases matched filter '{}' (available: {})",
            filter.unwrap_or_default(),
            available.join(", ")
        );
    }

    Ok(selected)
}

fn load_preset_map(
    svc: &CraftService,
    selected: &[BenchCaseDef],
) -> Result<HashMap<String, PresetSummary>> {
    let needs_presets = selected
        .iter()
        .any(|c| matches!(c.source, BenchCaseSource::Preset { .. }));
    if needs_presets {
        Ok(svc
            .list_presets()?
            .into_iter()
            .map(|p| (p.id.clone(), p))
            .collect())
    } else {
        Ok(HashMap::new())
    }
}

/// Run the curated PoE2-CraftBench solver benchmark suite across all strategies.
///
/// Automatically loads `data/models/action_steering_v1.json` relative to `svc.root_dir()` when
/// present so `BenchStrategy::SteeredLaoStar` is included alongside the Phase 0–2 baselines.
pub fn run_solver_benchmark(
    svc: &CraftService,
    cap: usize,
    oracle_cap: usize,
    filter: Option<&str>,
) -> Result<SolverBenchReport> {
    let default_model_path = svc.root_dir().join(DEFAULT_STEERING_MODEL_REL);
    let loaded_model = if default_model_path.exists() {
        Some(SteeringModel::load(&default_model_path)?)
    } else {
        None
    };
    run_solver_benchmark_with_model(svc, cap, oracle_cap, filter, loaded_model.as_ref())
}

/// Run the curated PoE2-CraftBench solver benchmark suite with an explicit optional `SteeringModel`.
pub fn run_solver_benchmark_with_model(
    svc: &CraftService,
    cap: usize,
    oracle_cap: usize,
    filter: Option<&str>,
    steering_model: Option<&SteeringModel>,
) -> Result<SolverBenchReport> {
    if cap == 0 || oracle_cap == 0 {
        anyhow::bail!("benchmark state caps must be > 0 (got cap={cap}, oracle_cap={oracle_cap})");
    }

    let selected = select_bench_cases(filter)?;
    let preset_map = load_preset_map(svc, &selected)?;

    let strategies: Vec<BenchStrategy> = BenchStrategy::ALL
        .iter()
        .copied()
        .filter(|s| *s != BenchStrategy::SteeredLaoStar || steering_model.is_some())
        .collect();

    let prices = svc.current_price_table();
    let mut rows = Vec::with_capacity(selected.len() * strategies.len());

    for case in &selected {
        let (base_spec, explicit_dir) = resolve_case_spec(svc, case, &preset_map)?;
        base_spec.validate()?;
        let (_resolved_dir, dataset) =
            svc.resolve_dataset_for_spec(&base_spec, explicit_dir.as_deref())?;
        let pool = ModPool::build(&dataset, &base_spec)?;

        let mut case_rows = Vec::with_capacity(strategies.len());
        for &strategy in &strategies {
            let row = run_case_strategy(
                case,
                strategy,
                &base_spec,
                &dataset,
                &pool,
                &prices,
                cap,
                oracle_cap,
                steering_model,
            )?;
            case_rows.push(row);
        }

        let oracle_ev = case_rows
            .iter()
            .find(|r| r.strategy == BenchStrategy::BfsOracle.as_str())
            .map(|r| r.total_ev_div)
            .unwrap_or(f64::INFINITY);

        for row in &mut case_rows {
            row.oracle_ev_div = oracle_ev;
            if row.total_ev_div.is_finite() && oracle_ev.is_finite() {
                let gap = 100.0 * (row.total_ev_div - oracle_ev) / oracle_ev.max(1e-9);
                row.ev_gap_pct = if gap.abs() < 1e-9 { 0.0 } else { gap };
            } else {
                row.ev_gap_pct = f64::INFINITY;
            }
        }

        rows.extend(case_rows);
    }

    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Ok(SolverBenchReport {
        generated_at_unix,
        cap,
        oracle_cap,
        rows,
    })
}

fn escape_md_cell(s: &str) -> String {
    s.replace('|', "\\|")
}

/// Format a `SolverBenchReport` as a GitHub-flavored Markdown table.
pub fn format_bench_markdown(report: &SolverBenchReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# PoE2-CraftBench Solver Benchmark (cap={}, oracle_cap={})\n\n",
        report.cap, report.oracle_cap
    ));
    out.push_str(
        "| Case | Strategy | Buy-In | Total EV (div) | Oracle EV (div) | EV Gap % | States | Expanded | Env | Edges | Hit Cap | Solve (ms) | First Action | Pruned |\n",
    );
    out.push_str(
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- | --- |\n",
    );

    for row in &report.rows {
        let total_ev = if row.total_ev_div.is_finite() {
            format!("{:.3}", row.total_ev_div)
        } else {
            "UNSOLVED".to_string()
        };
        let oracle_ev = if row.oracle_ev_div.is_finite() {
            format!("{:.3}", row.oracle_ev_div)
        } else {
            "UNSOLVED".to_string()
        };
        let gap = if row.ev_gap_pct.is_finite() {
            format!("{:+.2}%", row.ev_gap_pct)
        } else {
            "n/a".to_string()
        };
        let env_str = match row.envelope_states {
            Some(n) => n.to_string(),
            None => "-".to_string(),
        };
        let hit_cap = if row.hit_cap { "YES" } else { "no" };
        let pruned = if row.pruned_methods.is_empty() {
            "-".to_string()
        } else {
            escape_md_cell(&row.pruned_methods.join("; "))
        };
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {:.1} | {} | {} |\n",
            escape_md_cell(&row.case_id),
            escape_md_cell(&row.strategy),
            escape_md_cell(&row.buy_in_name),
            total_ev,
            oracle_ev,
            gap,
            row.states,
            row.expanded_states,
            env_str,
            row.edges,
            hit_cap,
            row.solve_ms,
            escape_md_cell(&row.first_action),
            pruned,
        ));
    }
    out
}

/// Economic price regime for Phase 2 price-conditioned Pareto sweep experiments.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EconomyRegime {
    /// Early league economy: cheaper late-stage omens/locks (0.45x), pricier basic chaos/exalts (1.4x).
    Day2LeagueStart,
    /// Unmodified live league price snapshot.
    Week2Live,
    /// Late league inflation: expensive late-stage omens/locks/fracturing/ancient orbs (3.0x).
    LateLeagueInflation,
}

impl EconomyRegime {
    pub const ALL: &'static [EconomyRegime] = &[
        EconomyRegime::Day2LeagueStart,
        EconomyRegime::Week2Live,
        EconomyRegime::LateLeagueInflation,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            EconomyRegime::Day2LeagueStart => "day2_league_start",
            EconomyRegime::Week2Live => "week2_live",
            EconomyRegime::LateLeagueInflation => "late_league_inflation",
        }
    }
}

fn is_expensive_late_price_key(key: &str) -> bool {
    matches!(
        key,
        "omen_of_whittling"
            | "omen_of_light"
            | "omen_of_abyssal_echoes"
            | "omen_greater_exaltation"
            | "omen_catalysing_exaltation"
            | "fracturing_orb"
            | "perfect_exalted_orb"
            | "perfect_chaos_orb"
    ) || key.starts_with("omen_homogenising_")
        || key.starts_with("ancient_")
}

/// Pure helper returning a price table scaled for a target PoE2 economy regime.
pub fn apply_economy_regime(base_prices: &PriceTable, regime: EconomyRegime) -> PriceTable {
    let mut out = base_prices.clone();
    match regime {
        EconomyRegime::Week2Live => {}
        EconomyRegime::Day2LeagueStart => {
            for (k, v) in out.prices.iter_mut() {
                if is_expensive_late_price_key(k) {
                    *v *= 0.45;
                } else if matches!(k.as_str(), "chaos_orb" | "exalted_orb") {
                    *v *= 1.4;
                }
            }
        }
        EconomyRegime::LateLeagueInflation => {
            for (k, v) in out.prices.iter_mut() {
                if is_expensive_late_price_key(k) {
                    *v *= 3.0;
                }
            }
        }
    }
    out
}

/// Single `(case, economy, alpha)` row in a price-conditioned Pareto sweep report.
#[derive(Debug, Clone, Serialize)]
pub struct ParetoSweepRow {
    pub case_id: String,
    pub economy: String,
    pub alpha: f64,
    pub buy_in_name: String,
    pub total_ev_div: f64,
    pub oracle_ev_div: f64,
    pub ev_gap_pct: f64,
    pub coarse_states: usize,
    pub fine_states: usize,
    pub gated_actions: usize,
    pub pruned_dimensions: Vec<String>,
    pub used_coarse_fallback: bool,
    pub solve_ms: f64,
}

/// Full price-conditioned Late-Milestone Refinement Pareto sweep report.
#[derive(Debug, Clone, Serialize)]
pub struct ParetoSweepReport {
    pub generated_at_unix: u64,
    pub cap: usize,
    pub oracle_cap: usize,
    pub alphas: Vec<f64>,
    pub rows: Vec<ParetoSweepRow>,
}

struct ParetoBaseEval {
    buy_in_name: String,
    total_ev_div: f64,
    coarse_states: usize,
    fine_states: usize,
    gated_actions: usize,
    pruned_dimensions: Vec<String>,
    used_coarse_fallback: bool,
}

/// Run the price-conditioned Late-Milestone Refinement Pareto sweep across economy regimes and `alphas`.
pub fn run_pareto_sweep(
    svc: &CraftService,
    cap: usize,
    oracle_cap: usize,
    alphas: &[f64],
    filter: Option<&str>,
) -> Result<ParetoSweepReport> {
    if cap == 0 || oracle_cap == 0 {
        anyhow::bail!("pareto state caps must be > 0 (got cap={cap}, oracle_cap={oracle_cap})");
    }
    if alphas.is_empty() {
        anyhow::bail!("alphas must contain at least one positive finite value");
    }
    for &a in alphas {
        if !a.is_finite() || a <= 0.0 {
            anyhow::bail!("alpha must be finite and > 0 (got {a})");
        }
    }

    let selected = select_bench_cases(filter)?;
    let preset_map = load_preset_map(svc, &selected)?;
    let base_prices = svc.current_price_table();
    let mut rows = Vec::with_capacity(selected.len() * EconomyRegime::ALL.len() * alphas.len());

    for case in &selected {
        let (base_spec, explicit_dir) = resolve_case_spec(svc, case, &preset_map)?;
        base_spec.validate()?;
        let (_resolved_dir, dataset) =
            svc.resolve_dataset_for_spec(&base_spec, explicit_dir.as_deref())?;
        let pool = ModPool::build(&dataset, &base_spec)?;

        let mut working_spec = base_spec.clone();
        let _ = prune_irrelevant_methods(&mut working_spec, &pool, &dataset);
        working_spec.risk.max_states = Some(cap);

        let bases: Vec<BuyInBase> = if working_spec.buy_in_bases.is_empty() {
            vec![BuyInBase {
                name: format!("Clean {}", pool.base.name),
                cost: 0.05,
                rarity: None,
                initial_mods: Vec::new(),
            }]
        } else {
            working_spec.buy_in_bases.clone()
        };

        let track_w = working_spec.game == GameMode::Poe2
            && working_spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = working_spec.game == GameMode::Poe2
            && (working_spec.has_method(CraftingMethod::HomogenisingExalt)
                || working_spec.has_method(CraftingMethod::HomogenisingCoronation));

        for &regime in EconomyRegime::ALL {
            let regime_prices = apply_economy_regime(&base_prices, regime);

            // Compute regime oracle baseline once (BFS oracle, falling back to LAO* pruned at oracle_cap if BFS is unsolved).
            let bfs_oracle_row = run_case_strategy(
                case,
                BenchStrategy::BfsOracle,
                &base_spec,
                &dataset,
                &pool,
                &regime_prices,
                cap,
                oracle_cap,
                None,
            )?;
            let oracle_ev = if bfs_oracle_row.total_ev_div.is_finite() {
                bfs_oracle_row.total_ev_div
            } else {
                let lao_oracle_row = run_case_strategy(
                    case,
                    BenchStrategy::LaoStarPruned,
                    &base_spec,
                    &dataset,
                    &pool,
                    &regime_prices,
                    oracle_cap,
                    oracle_cap,
                    None,
                )?;
                lao_oracle_row.total_ev_div
            };

            for &alpha in alphas {
                let t0 = Instant::now();
                let cfg = LateRefinementConfig {
                    alpha,
                    ..LateRefinementConfig::default()
                };

                let outcomes: Vec<Option<ParetoBaseEval>> = bases
                    .par_iter()
                    .map(|b| -> Result<Option<ParetoBaseEval>> {
                        let start_state =
                            pool.state_from_buy_in_base(b, &working_spec, track_w, track_h)?;
                        match solve_late_refinement(
                            &dataset,
                            &pool,
                            &working_spec,
                            &regime_prices,
                            start_state,
                            start_state,
                            b.cost,
                            Some(cap),
                            cfg,
                        ) {
                            Ok(res) => Ok(Some(ParetoBaseEval {
                                buy_in_name: b.name.clone(),
                                total_ev_div: b.cost + res.solution.start_cost(&res.graph),
                                coarse_states: res.coarse_states,
                                fine_states: res.fine_states,
                                gated_actions: res.gated_actions,
                                pruned_dimensions: res.pruned_dimensions,
                                used_coarse_fallback: res.used_coarse_fallback,
                            })),
                            Err(_) => Ok(None),
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;

                let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;
                let mut solved: Vec<ParetoBaseEval> = outcomes.into_iter().flatten().collect();

                if !solved.is_empty() {
                    solved.sort_by(|a, b| a.total_ev_div.total_cmp(&b.total_ev_div));
                    let best = solved.remove(0);
                    let ev_gap_pct = if best.total_ev_div.is_finite() && oracle_ev.is_finite() {
                        let gap = 100.0 * (best.total_ev_div - oracle_ev) / oracle_ev.max(1e-9);
                        if gap.abs() < 1e-9 { 0.0 } else { gap }
                    } else {
                        f64::INFINITY
                    };
                    rows.push(ParetoSweepRow {
                        case_id: case.case_id.to_string(),
                        economy: regime.as_str().to_string(),
                        alpha,
                        buy_in_name: best.buy_in_name,
                        total_ev_div: best.total_ev_div,
                        oracle_ev_div: oracle_ev,
                        ev_gap_pct,
                        coarse_states: best.coarse_states,
                        fine_states: best.fine_states,
                        gated_actions: best.gated_actions,
                        pruned_dimensions: best.pruned_dimensions,
                        used_coarse_fallback: best.used_coarse_fallback,
                        solve_ms,
                    });
                } else {
                    rows.push(ParetoSweepRow {
                        case_id: case.case_id.to_string(),
                        economy: regime.as_str().to_string(),
                        alpha,
                        buy_in_name: bases[0].name.clone(),
                        total_ev_div: f64::INFINITY,
                        oracle_ev_div: oracle_ev,
                        ev_gap_pct: f64::INFINITY,
                        coarse_states: 0,
                        fine_states: 0,
                        gated_actions: 0,
                        pruned_dimensions: Vec::new(),
                        used_coarse_fallback: false,
                        solve_ms,
                    });
                }
            }
        }
    }

    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Ok(ParetoSweepReport {
        generated_at_unix,
        cap,
        oracle_cap,
        alphas: alphas.to_vec(),
        rows,
    })
}

/// Format a `ParetoSweepReport` as a GitHub-flavored Markdown table.
pub fn format_pareto_markdown(report: &ParetoSweepReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# PoE2-CraftBench Price-Conditioned Pareto Sweep (cap={}, oracle_cap={})\n\n",
        report.cap, report.oracle_cap
    ));
    out.push_str(
        "| Case | Economy | Alpha | Buy-In | Total EV (div) | Oracle EV (div) | EV Gap % | Coarse | Fine | Gated | Fallback | Solve (ms) | Pruned Dims |\n",
    );
    out.push_str(
        "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | --- |\n",
    );

    for row in &report.rows {
        let total_ev = if row.total_ev_div.is_finite() {
            format!("{:.3}", row.total_ev_div)
        } else {
            "UNSOLVED".to_string()
        };
        let oracle_ev = if row.oracle_ev_div.is_finite() {
            format!("{:.3}", row.oracle_ev_div)
        } else {
            "UNSOLVED".to_string()
        };
        let gap = if row.ev_gap_pct.is_finite() {
            format!("{:+.2}%", row.ev_gap_pct)
        } else {
            "n/a".to_string()
        };
        let fallback = if row.used_coarse_fallback { "YES" } else { "no" };
        let pruned = if row.pruned_dimensions.is_empty() {
            "-".to_string()
        } else {
            escape_md_cell(&row.pruned_dimensions.join("; "))
        };
        out.push_str(&format!(
            "| {} | {} | {:.2} | {} | {} | {} | {} | {} | {} | {} | {} | {:.1} | {} |\n",
            escape_md_cell(&row.case_id),
            escape_md_cell(&row.economy),
            row.alpha,
            escape_md_cell(&row.buy_in_name),
            total_ev,
            oracle_ev,
            gap,
            row.coarse_states,
            row.fine_states,
            row.gated_actions,
            fallback,
            row.solve_ms,
            pruned,
        ));
    }
    out
}

/// Single Leave-One-Craft-Out (LOCO) zero-shot evaluation fold for `SteeringModel`.
#[derive(Debug, Clone, Serialize)]
pub struct LocoFoldRow {
    pub craft_id: String,
    pub heldout_groups: usize,
    pub top1_recall: f64,
    pub top3_recall: f64,
    pub top6_recall: f64,
    pub top8_recall: f64,
    pub mean_opt_rank: f64,
    pub train_ms: f64,
}

/// Summary report emitted by `run_train_steering`.
#[derive(Debug, Clone, Serialize)]
pub struct TrainSteeringReport {
    pub generated_at_unix: u64,
    pub model_path: String,
    pub model_bytes: usize,
    pub cap: usize,
    pub max_groups_per_craft: usize,
    pub crafts_collected: Vec<String>,
    pub total_groups: usize,
    pub loco_folds: Vec<LocoFoldRow>,
    pub loco_mean_top1: Option<f64>,
    pub loco_mean_top3: Option<f64>,
    pub loco_mean_top6: Option<f64>,
    pub loco_mean_top8: Option<f64>,
    pub loco_mean_opt_rank: Option<f64>,
    pub final_metrics: SteeringTrainMetrics,
}

fn effective_buy_in_bases(spec: &CraftSpec, pool: &ModPool) -> Vec<BuyInBase> {
    if spec.buy_in_bases.is_empty() {
        vec![BuyInBase {
            name: format!("Clean {}", pool.base.name),
            cost: 0.05,
            rarity: None,
            initial_mods: Vec::new(),
        }]
    } else {
        spec.buy_in_bases.clone()
    }
}

/// Collect multi-economy `StateActionGroup`s from solved benchmark crafts, optionally run
/// Leave-One-Craft-Out (LOCO) zero-shot evaluation, train the full `SteeringModel`, and save it.
pub fn run_train_steering(
    svc: &CraftService,
    cap: usize,
    max_groups_per_craft: usize,
    run_loco: bool,
    filter: Option<&str>,
    out_path: &Path,
) -> Result<TrainSteeringReport> {
    if cap == 0 {
        anyhow::bail!("train-steering state cap must be > 0");
    }
    if max_groups_per_craft == 0 {
        anyhow::bail!("max_groups_per_craft must be > 0");
    }

    let selected = select_bench_cases(filter)?;
    let preset_map = load_preset_map(svc, &selected)?;
    let base_prices = svc.current_price_table();
    let per_regime_cap = (max_groups_per_craft / EconomyRegime::ALL.len()).max(1);

    let mut all_groups: Vec<StateActionGroup> = Vec::new();
    let mut crafts_collected: Vec<String> = Vec::new();

    for case in &selected {
        let (base_spec, explicit_dir) = resolve_case_spec(svc, case, &preset_map)?;
        base_spec.validate()?;
        let (_resolved_dir, dataset) =
            svc.resolve_dataset_for_spec(&base_spec, explicit_dir.as_deref())?;
        let pool = ModPool::build(&dataset, &base_spec)?;

        let mut working_spec = base_spec.clone();
        let _ = prune_irrelevant_methods(&mut working_spec, &pool, &dataset);
        working_spec.risk.max_states = Some(cap);

        let bases = effective_buy_in_bases(&working_spec, &pool);
        let track_w = working_spec.game == GameMode::Poe2
            && working_spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = working_spec.game == GameMode::Poe2
            && (working_spec.has_method(CraftingMethod::HomogenisingExalt)
                || working_spec.has_method(CraftingMethod::HomogenisingCoronation));

        let mut craft_group_count = 0usize;
        for &regime in EconomyRegime::ALL {
            let regime_prices = apply_economy_regime(&base_prices, regime);
            let solved_bases: Vec<Option<(f64, ActionEngine, crate::solver::lao_star::LaoStarResult)>> =
                bases
                    .par_iter()
                    .map(|b| -> Result<_> {
                        let start_state =
                            pool.state_from_buy_in_base(b, &working_spec, track_w, track_h)?;
                        let engine = ActionEngine::new(
                            &dataset,
                            &pool,
                            &working_spec,
                            regime_prices.clone(),
                            start_state,
                            b.cost,
                        );
                        match solve_lao_star(&pool, &engine, start_state, Some(cap)) {
                            Ok(res) => {
                                let total_ev = b.cost + res.solution.start_cost(&res.graph);
                                Ok(Some((total_ev, engine, res)))
                            }
                            Err(_) => Ok(None),
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;

            let mut valid: Vec<(f64, ActionEngine, crate::solver::lao_star::LaoStarResult)> =
                solved_bases.into_iter().flatten().collect();
            if valid.is_empty() {
                continue;
            }
            valid.sort_by(|a, b| a.0.total_cmp(&b.0));
            let (_, best_engine, best_res) = valid.remove(0);

            let groups = collect_training_groups_from_solution(
                case.case_id,
                &pool,
                &best_engine,
                &best_res.graph,
                &best_res.solution,
                per_regime_cap,
            );
            craft_group_count += groups.len();
            all_groups.extend(groups);
        }

        if craft_group_count > 0 {
            crafts_collected.push(case.case_id.to_string());
        }
    }

    if all_groups.is_empty() {
        anyhow::bail!("no valid StateActionGroups were collected for SteeringModel training");
    }

    let cfg = SteeringTrainConfig::default();

    let loco_folds: Vec<LocoFoldRow> = if run_loco && crafts_collected.len() >= 2 {
        crafts_collected
            .par_iter()
            .map(|heldout_id| -> Result<LocoFoldRow> {
                let mut train_set = Vec::new();
                let mut val_set = Vec::new();
                for g in &all_groups {
                    if g.craft_id == *heldout_id {
                        val_set.push(g.clone());
                    } else {
                        train_set.push(g.clone());
                    }
                }
                let (fold_model, metrics) = train_steering_model(&train_set, &val_set, &cfg)?;
                let (top1, top3, top6, top8, mean_rank) =
                    evaluate_steering_groups(&fold_model, &val_set);
                Ok(LocoFoldRow {
                    craft_id: heldout_id.clone(),
                    heldout_groups: val_set.len(),
                    top1_recall: top1,
                    top3_recall: top3,
                    top6_recall: top6,
                    top8_recall: top8,
                    mean_opt_rank: mean_rank,
                    train_ms: metrics.train_ms,
                })
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };

    let (loco_mean_top1, loco_mean_top3, loco_mean_top6, loco_mean_top8, loco_mean_opt_rank) =
        if !loco_folds.is_empty() {
            let n = loco_folds.len() as f64;
            (
                Some(loco_folds.iter().map(|r| r.top1_recall).sum::<f64>() / n),
                Some(loco_folds.iter().map(|r| r.top3_recall).sum::<f64>() / n),
                Some(loco_folds.iter().map(|r| r.top6_recall).sum::<f64>() / n),
                Some(loco_folds.iter().map(|r| r.top8_recall).sum::<f64>() / n),
                Some(loco_folds.iter().map(|r| r.mean_opt_rank).sum::<f64>() / n),
            )
        } else {
            (None, None, None, None, None)
        };

    let (final_model, final_metrics) = train_steering_model(&all_groups, &[], &cfg)?;
    final_model.save(out_path)?;
    let model_bytes = fs::metadata(out_path)
        .map(|m| m.len() as usize)
        .unwrap_or(0);

    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Ok(TrainSteeringReport {
        generated_at_unix,
        model_path: out_path.display().to_string(),
        model_bytes,
        cap,
        max_groups_per_craft,
        crafts_collected,
        total_groups: all_groups.len(),
        loco_folds,
        loco_mean_top1,
        loco_mean_top3,
        loco_mean_top6,
        loco_mean_top8,
        loco_mean_opt_rank,
        final_metrics,
    })
}

/// Format a `TrainSteeringReport` as a GitHub-flavored Markdown summary + LOCO table.
pub fn format_train_steering_markdown(report: &TrainSteeringReport) -> String {
    let mut out = String::new();
    out.push_str("# PoE2-CraftBench Model A: Action-Steering Prior Training Report\n\n");
    out.push_str(&format!(
        "- **Model Saved**: `{}` ({:.1} KB)\n",
        report.model_path,
        report.model_bytes as f64 / 1024.0
    ));
    out.push_str(&format!(
        "- **Dataset**: {} groups across {} crafts (cap={}, max_groups/craft={}, 3 economy regimes)\n",
        report.total_groups,
        report.crafts_collected.len(),
        report.cap,
        report.max_groups_per_craft
    ));
    out.push_str(&format!(
        "- **Full-Model Fit**: Top-1 {:.1}% | Top-3 {:.1}% | Top-6 {:.1}% | Top-8 {:.1}% | Mean Opt Rank {:.2} ({:.1} ms)\n\n",
        report.final_metrics.top1_recall * 100.0,
        report.final_metrics.top3_recall * 100.0,
        report.final_metrics.top6_recall * 100.0,
        report.final_metrics.top8_recall * 100.0,
        report.final_metrics.mean_opt_rank,
        report.final_metrics.train_ms,
    ));

    if !report.loco_folds.is_empty() {
        out.push_str("## Leave-One-Craft-Out (LOCO) Zero-Shot Evaluation\n\n");
        out.push_str(
            "| Held-Out Craft | Groups | Top-1 | Top-3 | Top-6 | Top-8 | Mean Opt Rank | Train (ms) |\n",
        );
        out.push_str("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n");
        for f in &report.loco_folds {
            out.push_str(&format!(
                "| {} | {} | {:.1}% | {:.1}% | {:.1}% | {:.1}% | {:.2} | {:.1} |\n",
                escape_md_cell(&f.craft_id),
                f.heldout_groups,
                f.top1_recall * 100.0,
                f.top3_recall * 100.0,
                f.top6_recall * 100.0,
                f.top8_recall * 100.0,
                f.mean_opt_rank,
                f.train_ms,
            ));
        }
        if let (Some(t1), Some(t3), Some(t6), Some(t8), Some(mr)) = (
            report.loco_mean_top1,
            report.loco_mean_top3,
            report.loco_mean_top6,
            report.loco_mean_top8,
            report.loco_mean_opt_rank,
        ) {
            out.push_str(&format!(
                "| **LOCO Macro Mean** | {} | **{:.1}%** | **{:.1}%** | **{:.1}%** | **{:.1}%** | **{:.2}** | - |\n",
                report.total_groups,
                t1 * 100.0,
                t3 * 100.0,
                t6 * 100.0,
                t8 * 100.0,
                mr,
            ));
        }
    }
    out
}

struct OwnedSolvedCraft {
    craft_id: String,
    dataset: Arc<RepoeDataset>,
    pool: ModPool,
    spec: CraftSpec,
    start_base: BuyInBase,
    graph: MdpGraph,
    sol: PolicySolution,
}

/// Solve selected benchmark crafts via pruned LAO*, export the 5-file Kumo relational bundle,
/// and fit/save `ConcreteResidualModel` (`concrete_residual_model.json`) in `out_dir`.
pub fn run_export_kumo(
    svc: &CraftService,
    out_dir: &Path,
    rollouts: usize,
    cap: usize,
    seed: u64,
    filter: Option<&str>,
) -> Result<KumoExportManifest> {
    if cap == 0 {
        anyhow::bail!("export-kumo state cap must be > 0");
    }
    if rollouts == 0 {
        anyhow::bail!("export-kumo rollouts must be > 0");
    }

    let selected = select_bench_cases(filter)?;
    let preset_map = load_preset_map(svc, &selected)?;
    let prices = svc.current_price_table();

    let mut owned_crafts: Vec<OwnedSolvedCraft> = Vec::with_capacity(selected.len());

    for case in &selected {
        let (base_spec, explicit_dir) = resolve_case_spec(svc, case, &preset_map)?;
        base_spec.validate()?;
        let (_resolved_dir, dataset) =
            svc.resolve_dataset_for_spec(&base_spec, explicit_dir.as_deref())?;
        let pool = ModPool::build(&dataset, &base_spec)?;

        let mut working_spec = base_spec.clone();
        let _ = prune_irrelevant_methods(&mut working_spec, &pool, &dataset);
        working_spec.risk.max_states = Some(cap);

        let bases = effective_buy_in_bases(&working_spec, &pool);
        let track_w = working_spec.game == GameMode::Poe2
            && working_spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = working_spec.game == GameMode::Poe2
            && (working_spec.has_method(CraftingMethod::HomogenisingExalt)
                || working_spec.has_method(CraftingMethod::HomogenisingCoronation));

        let solved_bases: Vec<Option<(f64, BuyInBase, MdpGraph, PolicySolution)>> = bases
            .par_iter()
            .map(|b| -> Result<_> {
                let start_state =
                    pool.state_from_buy_in_base(b, &working_spec, track_w, track_h)?;
                let engine = ActionEngine::new(
                    &dataset,
                    &pool,
                    &working_spec,
                    prices.clone(),
                    start_state,
                    b.cost,
                );
                match solve_lao_star(&pool, &engine, start_state, Some(cap)) {
                    Ok(res) => {
                        let total_ev = b.cost + res.solution.start_cost(&res.graph);
                        Ok(Some((total_ev, b.clone(), res.graph, res.solution)))
                    }
                    Err(_) => Ok(None),
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let mut valid: Vec<(f64, BuyInBase, MdpGraph, PolicySolution)> =
            solved_bases.into_iter().flatten().collect();
        if valid.is_empty() {
            continue;
        }
        valid.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (_, best_base, best_graph, best_sol) = valid.remove(0);

        owned_crafts.push(OwnedSolvedCraft {
            craft_id: case.case_id.to_string(),
            dataset,
            pool,
            spec: working_spec,
            start_base: best_base,
            graph: best_graph,
            sol: best_sol,
        });
    }

    if owned_crafts.is_empty() {
        anyhow::bail!("no benchmark crafts solved cleanly for Kumo relational export");
    }

    let inputs: Vec<SolvedCraftInput<'_>> = owned_crafts
        .iter()
        .map(|c| SolvedCraftInput {
            craft_id: c.craft_id.as_str(),
            dataset: &c.dataset,
            pool: &c.pool,
            spec: &c.spec,
            prices: &prices,
            start_base: &c.start_base,
            graph: &c.graph,
            sol: &c.sol,
        })
        .collect();

    let manifest = export_kumo_relational_bundle(&inputs, rollouts, seed, out_dir)?;

    // Also fit & persist the deployable ConcreteResidualModel JSON beside `kumo_manifest.json`.
    let samples: Vec<ResidualSample> = inputs
        .par_iter()
        .enumerate()
        .flat_map(|(ci, craft)| {
            let ep_offset = (ci as u64) * 1_000_000;
            let craft_seed = seed.wrapping_add((ci as u64).wrapping_mul(0x517C_C1B7_2722_0A95));
            collect_concrete_residual_samples(craft, rollouts, ep_offset, craft_seed)
        })
        .collect();
    if let Ok((residual_model, _)) =
        ConcreteResidualModel::fit_and_evaluate(&samples, DEFAULT_RIDGE_LAMBDA)
    {
        let model_path = out_dir.join("concrete_residual_model.json");
        fs::write(&model_path, residual_model.to_json()?).with_context(|| {
            format!(
                "failed to write ConcreteResidualModel to {}",
                model_path.display()
            )
        })?;
    }

    Ok(manifest)
}

/// Format a `KumoExportManifest` as a GitHub-flavored Markdown summary.
pub fn format_kumo_export_markdown(out_dir: &Path, manifest: &KumoExportManifest) -> String {
    let mut out = String::new();
    out.push_str("# PoE2-CraftBench Kumo Relational Export & Model B Residual Summary\n\n");
    out.push_str(&format!("- **Schema Version**: `{}`\n", manifest.schema_version));
    out.push_str(&format!("- **Output Directory**: `{}`\n", out_dir.display()));
    out.push_str(&format!(
        "- **Episodes**: {} / {} completed\n\n",
        manifest.table_counts.completed_episodes, manifest.table_counts.requested_episodes
    ));

    out.push_str("## Relational Table Counts\n\n");
    out.push_str("| Table | Rows | Primary Key |\n");
    out.push_str("| --- | ---: | --- |\n");
    for (table, count) in [
        ("crafts.csv", manifest.table_counts.crafts),
        ("currency_prices.csv", manifest.table_counts.currency_prices),
        ("mdp_rollouts.csv", manifest.table_counts.mdp_rollouts),
        ("rollout_mods.csv", manifest.table_counts.rollout_mods),
    ] {
        let pk = manifest
            .primary_keys
            .get(table)
            .map(String::as_str)
            .unwrap_or("-");
        out.push_str(&format!("| `{table}` | {count} | `{pk}` |\n"));
    }

    if let Some(ev) = &manifest.residual_eval {
        out.push_str("\n## Held-Out Concrete Residual Evaluation (80/20 Episode Split)\n\n");
        out.push_str(&format!(
            "- **Train**: {} steps ({} episodes) | **Test**: {} steps ({} episodes)\n\n",
            ev.train_steps, ev.train_episodes, ev.test_steps, ev.test_episodes
        ));
        out.push_str("| Metric | Raw Abstract MDP | Residual-Corrected | Improvement |\n");
        out.push_str("| --- | ---: | ---: | ---: |\n");
        out.push_str(&format!(
            "| MAE (div) | {:.4} | {:.4} | {:+.2}% |\n",
            ev.raw_mdp_mae,
            ev.corrected_mae,
            if ev.raw_mdp_mae > 1e-12 {
                100.0 * (ev.raw_mdp_mae - ev.corrected_mae) / ev.raw_mdp_mae
            } else {
                0.0
            }
        ));
        out.push_str(&format!(
            "| RMSE (div) | {:.4} | {:.4} | {:+.2}% |\n",
            ev.raw_mdp_rmse, ev.corrected_rmse, ev.rmse_reduction_pct
        ));
        out.push_str(&format!(
            "| Mean Bias (div) | {:+.4} | {:+.4} | {:+.2}% (|Bias|) |\n",
            ev.raw_mdp_bias, ev.corrected_bias, ev.bias_reduction_pct
        ));
        if !ev.top_feature_weights.is_empty() {
            out.push_str("\n### Top Standardized Residual Feature Weights\n\n");
            out.push_str("| Feature | Weight (div / σ) |\n");
            out.push_str("| --- | ---: |\n");
            for (name, w) in ev.top_feature_weights.iter().take(6) {
                out.push_str(&format!("| `{}` | {:+.4} |\n", escape_md_cell(name), w));
            }
        }
    }
    out
}

/// Aggregate Policy-RAG warm-start summary across a set of evaluation rows.
#[derive(Debug, Clone, Serialize)]
pub struct RagAggregateSummary {
    pub count: usize,
    pub avg_cold_iters: f64,
    pub avg_warm_iters: f64,
    pub iter_reduction_pct: f64,
    pub avg_speedup_x: f64,
    pub max_ev_diff: f64,
}

/// Full Phase 4 Part A Policy-RAG benchmark report (cross-economy + LOCO cross-craft).
#[derive(Debug, Clone, Serialize)]
pub struct PolicyRagBenchReport {
    pub generated_at_unix: u64,
    pub cap: usize,
    pub indexed_crafts: usize,
    pub cross_economy_rows: Vec<WarmStartEvalRow>,
    pub cross_economy_summary: Option<RagAggregateSummary>,
    pub cross_craft_rows: Vec<WarmStartEvalRow>,
    pub cross_craft_summary: Option<RagAggregateSummary>,
}

fn summarize_rag_rows(rows: &[WarmStartEvalRow]) -> Option<RagAggregateSummary> {
    if rows.is_empty() {
        return None;
    }
    let n = rows.len() as f64;
    let avg_cold_iters = rows.iter().map(|r| r.cold_iters as f64).sum::<f64>() / n;
    let avg_warm_iters = rows.iter().map(|r| r.warm_iters as f64).sum::<f64>() / n;
    let iter_reduction_pct = if avg_cold_iters > 1e-12 {
        100.0 * (1.0 - avg_warm_iters / avg_cold_iters)
    } else {
        0.0
    };
    let avg_speedup_x = rows.iter().map(|r| r.speedup_x).sum::<f64>() / n;
    let max_ev_diff = rows
        .iter()
        .map(|r| r.ev_diff)
        .fold(0.0f64, f64::max);

    Some(RagAggregateSummary {
        count: rows.len(),
        avg_cold_iters,
        avg_warm_iters,
        iter_reduction_pct,
        avg_speedup_x,
        max_ev_diff,
    })
}

struct OwnedRagCraft {
    craft_id: String,
    dataset: Arc<RepoeDataset>,
    pool: ModPool,
    spec: CraftSpec,
    start_base: BuyInBase,
    start_state: crate::engine::state::CraftState,
    week2_graph: MdpGraph,
    week2_sig: CraftSignature,
}

/// Run the Phase 4 Part A Policy-RAG warm-start benchmark:
/// 1. Cross-Economy Warm-Start (`Week2Live` -> `Day2LeagueStart` and `LateLeagueInflation`).
/// 2. Leave-One-Craft-Out Cross-Craft Retrieval (`Week2Live` nearest-neighbor transfer).
pub fn run_rag_benchmark(
    svc: &CraftService,
    cap: usize,
    filter: Option<&str>,
) -> Result<PolicyRagBenchReport> {
    if cap == 0 {
        anyhow::bail!("bench-rag state cap must be > 0");
    }

    let selected = select_bench_cases(filter)?;
    let preset_map = load_preset_map(svc, &selected)?;
    let base_prices = svc.current_price_table();
    let week2_prices = apply_economy_regime(&base_prices, EconomyRegime::Week2Live);

    let mut index = PolicyRagIndex::new();
    let mut owned: Vec<OwnedRagCraft> = Vec::with_capacity(selected.len());

    for case in &selected {
        let (base_spec, explicit_dir) = resolve_case_spec(svc, case, &preset_map)?;
        base_spec.validate()?;
        let (_resolved_dir, dataset) =
            svc.resolve_dataset_for_spec(&base_spec, explicit_dir.as_deref())?;
        let pool = ModPool::build(&dataset, &base_spec)?;

        let mut working_spec = base_spec.clone();
        let _ = prune_irrelevant_methods(&mut working_spec, &pool, &dataset);
        working_spec.risk.max_states = Some(cap);

        let bases = effective_buy_in_bases(&working_spec, &pool);
        let track_w = working_spec.game == GameMode::Poe2
            && working_spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = working_spec.game == GameMode::Poe2
            && (working_spec.has_method(CraftingMethod::HomogenisingExalt)
                || working_spec.has_method(CraftingMethod::HomogenisingCoronation));

        let solved_bases: Vec<
            Option<(
                f64,
                BuyInBase,
                crate::engine::state::CraftState,
                crate::solver::lao_star::LaoStarResult,
            )>,
        > = bases
            .par_iter()
            .map(|b| -> Result<_> {
                let start_state =
                    pool.state_from_buy_in_base(b, &working_spec, track_w, track_h)?;
                let engine = ActionEngine::new(
                    &dataset,
                    &pool,
                    &working_spec,
                    week2_prices.clone(),
                    start_state,
                    b.cost,
                );
                match solve_lao_star(&pool, &engine, start_state, Some(cap)) {
                    Ok(res) => {
                        let total_ev = b.cost + res.solution.start_cost(&res.graph);
                        Ok(Some((total_ev, b.clone(), start_state, res)))
                    }
                    Err(_) => Ok(None),
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let mut valid: Vec<_> = solved_bases.into_iter().flatten().collect();
        if valid.is_empty() {
            continue;
        }
        valid.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (_, best_base, best_start_state, best_res) = valid.remove(0);

        let week2_sig = embed_craft(&pool, &working_spec, &week2_prices, best_base.cost);
        index.add_solved_craft(
            case.case_id,
            EconomyRegime::Week2Live.as_str(),
            &pool,
            &working_spec,
            &week2_prices,
            best_base.cost,
            &best_res.graph,
            &best_res.solution,
        );

        owned.push(OwnedRagCraft {
            craft_id: case.case_id.to_string(),
            dataset,
            pool,
            spec: working_spec,
            start_base: best_base,
            start_state: best_start_state,
            week2_graph: best_res.graph,
            week2_sig,
        });
    }

    if owned.is_empty() {
        anyhow::bail!("no benchmark crafts solved cleanly for Policy-RAG evaluation");
    }

    // 1. Cross-Economy Warm-Start: Week2Live seeding Day2LeagueStart and LateLeagueInflation.
    let mut cross_economy_rows: Vec<WarmStartEvalRow> = Vec::new();
    for (idx, craft) in owned.iter().enumerate() {
        let entry = &index.entries[idx];
        for target_regime in [
            EconomyRegime::Day2LeagueStart,
            EconomyRegime::LateLeagueInflation,
        ] {
            let regime_prices = apply_economy_regime(&base_prices, target_regime);
            let engine = ActionEngine::new(
                &craft.dataset,
                &craft.pool,
                &craft.spec,
                regime_prices.clone(),
                craft.start_state,
                craft.start_base.cost,
            );
            let Ok(target_res) =
                solve_lao_star(&craft.pool, &engine, craft.start_state, Some(cap))
            else {
                continue;
            };
            let target_sig =
                embed_craft(&craft.pool, &craft.spec, &regime_prices, craft.start_base.cost);
            let sim = cosine_similarity(&target_sig, &entry.signature);
            let (seed_policy, matched_frac) =
                build_warm_start_policy(&craft.pool, &target_res.graph, entry, true);
            let row = evaluate_warm_start(
                &craft.craft_id,
                target_regime.as_str(),
                &entry.craft_id,
                &entry.economy,
                sim,
                &target_res.graph,
                &seed_policy,
                matched_frac,
            )?;
            cross_economy_rows.push(row);
        }
    }

    // 2. Leave-One-Craft-Out Cross-Craft Retrieval.
    let mut cross_craft_rows: Vec<WarmStartEvalRow> = Vec::new();
    if index.len() >= 2 {
        for craft in &owned {
            if let Some((entry, sim)) =
                index.retrieve_nearest(&craft.week2_sig, Some(&craft.craft_id), None)
            {
                let (seed_policy, matched_frac) =
                    build_warm_start_policy(&craft.pool, &craft.week2_graph, entry, false);
                let row = evaluate_warm_start(
                    &craft.craft_id,
                    EconomyRegime::Week2Live.as_str(),
                    &entry.craft_id,
                    &entry.economy,
                    sim,
                    &craft.week2_graph,
                    &seed_policy,
                    matched_frac,
                )?;
                cross_craft_rows.push(row);
            }
        }
    }

    let cross_economy_summary = summarize_rag_rows(&cross_economy_rows);
    let cross_craft_summary = summarize_rag_rows(&cross_craft_rows);
    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Ok(PolicyRagBenchReport {
        generated_at_unix,
        cap,
        indexed_crafts: owned.len(),
        cross_economy_rows,
        cross_economy_summary,
        cross_craft_rows,
        cross_craft_summary,
    })
}

fn push_rag_table(
    out: &mut String,
    title: &str,
    rows: &[WarmStartEvalRow],
    summary: Option<&RagAggregateSummary>,
) {
    out.push_str(&format!("## {title}\n\n"));
    if rows.is_empty() {
        out.push_str("_No evaluation rows (cross-craft retrieval requires >= 2 indexed crafts)._\n\n");
        return;
    }
    out.push_str(
        "| Target Craft | Target Econ | Source Craft | Cos Sim | States | Match % | Cold Iters | Warm Iters | Iter Red % | Cold (ms) | Warm (ms) | Speedup | |ΔEV| |\n",
    );
    out.push_str(
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n",
    );
    for r in rows {
        out.push_str(&format!(
            "| {} | {} | {} | {:.3} | {} | {:.1}% | {} | {} | {:+.1}% | {:.2} | {:.2} | {:.2}x | {:.2e} |\n",
            escape_md_cell(&r.craft_id),
            escape_md_cell(&r.target_economy),
            escape_md_cell(&r.source_craft_id),
            r.cosine_sim,
            r.states,
            r.matched_state_pct,
            r.cold_iters,
            r.warm_iters,
            r.iter_reduction_pct,
            r.cold_ms,
            r.warm_ms,
            r.speedup_x,
            r.ev_diff,
        ));
    }
    if let Some(s) = summary {
        out.push_str(&format!(
            "| **Aggregate Mean (n={})** | - | - | - | - | - | **{:.2}** | **{:.2}** | **{:+.1}%** | - | - | **{:.2}x** | **{:.2e}** |\n",
            s.count,
            s.avg_cold_iters,
            s.avg_warm_iters,
            s.iter_reduction_pct,
            s.avg_speedup_x,
            s.max_ev_diff,
        ));
    }
    out.push('\n');
}

/// Format a `PolicyRagBenchReport` as GitHub-flavored Markdown tables + aggregate summaries.
pub fn format_rag_benchmark_markdown(report: &PolicyRagBenchReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "# PoE2-CraftBench Policy-RAG Warm-Start Benchmark (cap={}, indexed_crafts={})\n\n",
        report.cap, report.indexed_crafts
    ));
    push_rag_table(
        &mut out,
        "1. Cross-Economy Warm-Start (Week2Live -> Day2 / Late Inflation)",
        &report.cross_economy_rows,
        report.cross_economy_summary.as_ref(),
    );
    push_rag_table(
        &mut out,
        "2. Leave-One-Craft-Out Cross-Craft Retrieval",
        &report.cross_craft_rows,
        report.cross_craft_summary.as_ref(),
    );
    out
}

/// Full Phase 4 Part B Human-vs-MDP Regret Audit report.
#[derive(Debug, Clone, Serialize)]
pub struct HumanRegretBenchReport {
    pub generated_at_unix: u64,
    pub cap: usize,
    pub concrete_rollouts: usize,
    pub rows: Vec<HumanRegretRow>,
}

/// Run the Phase 4 Part B Human-vs-MDP Crafting Regret Audit across selected benchmark cases.
pub fn run_regret_benchmark(
    svc: &CraftService,
    cap: usize,
    concrete_rollouts: usize,
    filter: Option<&str>,
) -> Result<HumanRegretBenchReport> {
    if cap == 0 {
        anyhow::bail!("bench-regret state cap must be > 0");
    }

    let selected = select_bench_cases(filter)?;
    let preset_map = load_preset_map(svc, &selected)?;
    let prices = svc.current_price_table();
    let mut rows: Vec<HumanRegretRow> = Vec::new();

    for case in &selected {
        let (base_spec, explicit_dir) = resolve_case_spec(svc, case, &preset_map)?;
        base_spec.validate()?;
        let (_resolved_dir, dataset) =
            svc.resolve_dataset_for_spec(&base_spec, explicit_dir.as_deref())?;
        let pool = ModPool::build(&dataset, &base_spec)?;

        let mut working_spec = base_spec.clone();
        let _ = prune_irrelevant_methods(&mut working_spec, &pool, &dataset);
        working_spec.risk.max_states = Some(cap);

        let bases = effective_buy_in_bases(&working_spec, &pool);
        let track_w = working_spec.game == GameMode::Poe2
            && working_spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = working_spec.game == GameMode::Poe2
            && (working_spec.has_method(CraftingMethod::HomogenisingExalt)
                || working_spec.has_method(CraftingMethod::HomogenisingCoronation));

        let solved_bases: Vec<
            Option<(
                f64,
                BuyInBase,
                ActionEngine,
                crate::solver::lao_star::LaoStarResult,
            )>,
        > = bases
            .par_iter()
            .map(|b| -> Result<_> {
                let start_state =
                    pool.state_from_buy_in_base(b, &working_spec, track_w, track_h)?;
                let engine = ActionEngine::new(
                    &dataset,
                    &pool,
                    &working_spec,
                    prices.clone(),
                    start_state,
                    b.cost,
                );
                match solve_lao_star(&pool, &engine, start_state, Some(cap)) {
                    Ok(res) => {
                        let total_ev = b.cost + res.solution.start_cost(&res.graph);
                        Ok(Some((total_ev, b.clone(), engine, res)))
                    }
                    Err(_) => Ok(None),
                }
            })
            .collect::<Result<Vec<_>>>()?;

        let mut valid: Vec<_> = solved_bases.into_iter().flatten().collect();
        if valid.is_empty() {
            continue;
        }
        valid.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (_, best_base, best_engine, best_res) = valid.remove(0);

        let case_rows = if concrete_rollouts > 0 {
            evaluate_human_regret_with_concrete(
                case.case_id,
                &dataset,
                &pool,
                &working_spec,
                &best_engine,
                &best_base,
                &best_res.graph,
                &best_res.solution,
                HumanStrategy::ALL,
                concrete_rollouts,
                42,
            )
        } else {
            evaluate_human_regret_on_graph(
                case.case_id,
                &best_base.name,
                &pool,
                &best_res.graph,
                &best_res.solution,
                HumanStrategy::ALL,
            )
        };
        rows.extend(case_rows);
    }

    if rows.is_empty() {
        anyhow::bail!("no benchmark crafts solved cleanly for Human-vs-MDP Regret Audit");
    }

    let generated_at_unix = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    Ok(HumanRegretBenchReport {
        generated_at_unix,
        cap,
        concrete_rollouts,
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_ritual_tablet_fast_smoke() {
        let svc = CraftService::new(CraftService::discover_root())
            .expect("CraftService should initialize from repo root");
        let report = run_solver_benchmark(&svc, 4_000, 12_000, Some("ritual_tablet"))
            .expect("ritual_tablet benchmark should succeed");

        assert_eq!(report.cap, 4_000);
        assert_eq!(report.oracle_cap, 12_000);
        let has_model = svc.root_dir().join(DEFAULT_STEERING_MODEL_REL).exists();
        let expected_rows = if has_model {
            BenchStrategy::ALL.len()
        } else {
            BenchStrategy::ALL.len() - 1
        };
        assert_eq!(report.rows.len(), expected_rows);

        for row in &report.rows {
            assert_eq!(row.case_id, "poe2_ritual_tablet_rerolls");
            assert!(
                row.total_ev_div.is_finite() && row.total_ev_div > 0.0,
                "expected positive finite EV for {}, got {}",
                row.strategy,
                row.total_ev_div
            );
            assert!(
                row.oracle_ev_div.is_finite() && row.oracle_ev_div > 0.0,
                "expected positive finite oracle EV, got {}",
                row.oracle_ev_div
            );
            assert!(
                row.ev_gap_pct.abs() < 1.0,
                "expected ev_gap_pct near 0 for {}, got {:.4}%",
                row.strategy,
                row.ev_gap_pct
            );
            assert!(row.states > 0);
            assert!(row.expanded_states > 0);
            assert!(row.edges > 0);
            assert!(!row.first_action.is_empty());
        }

        let md = format_bench_markdown(&report);
        assert!(!md.is_empty());
        assert!(md.contains("poe2_ritual_tablet_rerolls"));
        assert!(md.contains("lao_star"));
        assert!(md.contains("lao_star_pruned"));
        assert!(md.contains("late_refinement"));
        assert!(md.contains("bfs_oracle"));
        println!("{md}");
    }

    #[test]
    fn apply_economy_regime_and_pareto_gloves_smoke() {
        let svc = CraftService::new(CraftService::discover_root())
            .expect("CraftService should initialize from repo root");
        let base_prices = svc.current_price_table();

        let day2 = apply_economy_regime(&base_prices, EconomyRegime::Day2LeagueStart);
        let live = apply_economy_regime(&base_prices, EconomyRegime::Week2Live);
        let late = apply_economy_regime(&base_prices, EconomyRegime::LateLeagueInflation);

        if let Some(&w) = base_prices.prices.get("omen_of_whittling") {
            assert!((day2.prices["omen_of_whittling"] - w * 0.45).abs() < 1e-12);
            assert!((live.prices["omen_of_whittling"] - w).abs() < 1e-12);
            assert!((late.prices["omen_of_whittling"] - w * 3.0).abs() < 1e-12);
        }
        if let Some(&c) = base_prices.prices.get("chaos_orb") {
            assert!((day2.prices["chaos_orb"] - c * 1.4).abs() < 1e-12);
            assert!((late.prices["chaos_orb"] - c).abs() < 1e-12);
        }

        let report = run_pareto_sweep(&svc, 2_000, 6_000, &[1.0, 2.5], Some("gloves"))
            .expect("gloves pareto sweep should succeed");
        assert_eq!(report.rows.len(), EconomyRegime::ALL.len() * 2);
        for row in &report.rows {
            assert_eq!(row.case_id, "poe2_gloves_haunted_katla");
            assert!(row.total_ev_div.is_finite() && row.total_ev_div > 0.0);
            assert!(row.oracle_ev_div.is_finite() && row.oracle_ev_div > 0.0);
            assert!(row.ev_gap_pct.is_finite());
        }
        let md = format_pareto_markdown(&report);
        assert!(md.contains("day2_league_start"));
        assert!(md.contains("week2_live"));
        assert!(md.contains("late_league_inflation"));
        println!("{md}");
    }
}
