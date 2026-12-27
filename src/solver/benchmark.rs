use std::collections::HashMap;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use anyhow::{Result, anyhow};
use rayon::prelude::*;
use serde::Serialize;

use crate::data::repoe::{PriceTable, RepoeDataset};
use crate::data::spec::{BuyInBase, CraftSpec, CraftingMethod, GameMode};
use crate::engine::actions::ActionEngine;
use crate::engine::mod_pool::ModPool;
use crate::service::{CompileGoalRequest, CraftService, PresetSummary, prune_irrelevant_methods};
use crate::solver::graph::MdpGraph;
use crate::solver::lao_star::solve_lao_star;
use crate::solver::policy_iteration::solve_policy_iteration;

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
    /// High-cap goal-pruned BFS oracle baseline capped at `oracle_cap`.
    BfsOracle,
}

impl BenchStrategy {
    pub const ALL: &'static [BenchStrategy] = &[
        BenchStrategy::BfsCapped,
        BenchStrategy::BfsPruned,
        BenchStrategy::LaoStar,
        BenchStrategy::LaoStarPruned,
        BenchStrategy::BfsOracle,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            BenchStrategy::BfsCapped => "bfs_capped",
            BenchStrategy::BfsPruned => "bfs_pruned",
            BenchStrategy::LaoStar => "lao_star",
            BenchStrategy::LaoStarPruned => "lao_star_pruned",
            BenchStrategy::BfsOracle => "bfs_oracle",
        }
    }

    pub fn uses_pruning(&self) -> bool {
        match self {
            BenchStrategy::BfsCapped | BenchStrategy::LaoStar => false,
            BenchStrategy::BfsPruned
            | BenchStrategy::LaoStarPruned
            | BenchStrategy::BfsOracle => true,
        }
    }

    pub fn state_limit(&self, cap: usize, oracle_cap: usize) -> usize {
        match self {
            BenchStrategy::BfsCapped
            | BenchStrategy::BfsPruned
            | BenchStrategy::LaoStar
            | BenchStrategy::LaoStarPruned => cap,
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
) -> Result<BaseSolveOutcome> {
    let start_state = pool.state_from_buy_in_base(base, spec, track_w, track_h)?;
    let engine = ActionEngine::new(dataset, pool, spec, prices.clone(), start_state, base.cost);

    match strategy {
        BenchStrategy::BfsCapped | BenchStrategy::BfsPruned | BenchStrategy::BfsOracle => {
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

fn run_case_strategy(
    case: &BenchCaseDef,
    strategy: BenchStrategy,
    base_spec: &CraftSpec,
    dataset: &RepoeDataset,
    pool: &ModPool,
    prices: &PriceTable,
    cap: usize,
    oracle_cap: usize,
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
                strategy, dataset, pool, &spec, prices, b, limit, track_w, track_h,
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
            pruned_methods,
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

/// Run the curated PoE2-CraftBench solver benchmark suite across all strategies.
pub fn run_solver_benchmark(
    svc: &CraftService,
    cap: usize,
    oracle_cap: usize,
    filter: Option<&str>,
) -> Result<SolverBenchReport> {
    if cap == 0 || oracle_cap == 0 {
        anyhow::bail!("benchmark state caps must be > 0 (got cap={cap}, oracle_cap={oracle_cap})");
    }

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

    let needs_presets = selected
        .iter()
        .any(|c| matches!(c.source, BenchCaseSource::Preset { .. }));
    let preset_map: HashMap<String, PresetSummary> = if needs_presets {
        svc.list_presets()?
            .into_iter()
            .map(|p| (p.id.clone(), p))
            .collect()
    } else {
        HashMap::new()
    };

    let prices = svc.current_price_table();
    let mut rows = Vec::with_capacity(selected.len() * BenchStrategy::ALL.len());

    for case in &selected {
        let (base_spec, explicit_dir) = resolve_case_spec(svc, case, &preset_map)?;
        base_spec.validate()?;
        let (_resolved_dir, dataset) =
            svc.resolve_dataset_for_spec(&base_spec, explicit_dir.as_deref())?;
        let pool = ModPool::build(&dataset, &base_spec)?;

        let mut case_rows = Vec::with_capacity(BenchStrategy::ALL.len());
        for &strategy in BenchStrategy::ALL {
            let row = run_case_strategy(
                case,
                strategy,
                &base_spec,
                &dataset,
                &pool,
                &prices,
                cap,
                oracle_cap,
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
        assert_eq!(report.rows.len(), BenchStrategy::ALL.len());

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
        assert!(md.contains("bfs_oracle"));
        println!("{md}");
    }
}
