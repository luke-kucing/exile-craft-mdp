use std::collections::VecDeque;
use std::fs;
use std::io::{self, Read};
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use serde::Serialize;

use exile_craft_mdp::data::repoe::{ExchangeRates, PriceTable, RepoeDataset};
use exile_craft_mdp::data::spec::{BuyInBase, CraftSpec, CraftingMethod, GameMode};
use exile_craft_mdp::data::sync::{
    PriceSource, SyncOptions, load_or_fetch_live_prices, run_sync_report,
};
use exile_craft_mdp::engine::actions::ActionEngine;
use exile_craft_mdp::engine::clipboard::{
    abstract_concrete_item, advise_exact_next_action, parse_clipboard_item,
};
use exile_craft_mdp::engine::mod_pool::{
    GREATER_ORB_ILVL_FLOOR, ModPool, PERFECT_ORB_ILVL_FLOOR,
};
use exile_craft_mdp::engine::state::CraftState;
use exile_craft_mdp::service::CraftService;
use exile_craft_mdp::solver::analytics::{analyze_policy, run_mechanic_ablation};
use exile_craft_mdp::solver::benchmark::{
    format_bench_markdown, format_kumo_export_markdown, format_pareto_markdown,
    format_rag_benchmark_markdown, format_train_steering_markdown, run_export_kumo,
    run_pareto_sweep, run_rag_benchmark, run_regret_benchmark, run_solver_benchmark,
    run_train_steering,
};
use exile_craft_mdp::solver::human_regret::format_human_regret_markdown;
use exile_craft_mdp::solver::graph::{IndexedTransition, MdpGraph};
use exile_craft_mdp::solver::policy_iteration::solve_policy_iteration;
use exile_craft_mdp::solver::profiler::{profile_budget_policy, profile_stationary_policy};
use exile_craft_mdp::solver::risk::{solve_budget_survival, solve_risk_averse};
use exile_craft_mdp::solver::sensitivity::run_weight_sensitivity;
use exile_craft_mdp::solver::validator::{dump_concrete_rollouts, validate_policy_concrete};

#[derive(Parser, Debug)]
#[command(
    name = "exile-craft-mdp",
    version,
    about = "Stochastic Shortest Path MDP crafting optimizer for Path of Exile 1 & 2 (RePoE-native)"
)]
struct Cli {
    /// Directory containing RePoE JSON files (`base_items.json`, `mods.json`, optional `essences.json`)
    #[arg(long, default_value = "data/repoe_sample", global = true)]
    repoe_dir: PathBuf,

    /// Optional PoE2 community weight overlay JSON (Prohibited Library / PoE2DB weights)
    #[arg(long, global = true)]
    weights: Option<PathBuf>,

    /// Normalized currency/omen price table JSON
    #[arg(long, default_value = "data/prices_sample.json", global = true)]
    prices: PathBuf,

    /// Automatically pull/cache live ex/c/div & crafting prices from poe.ninja for this league
    #[arg(long, global = true)]
    live_prices: Option<String>,

    /// Price source when using --live-prices (`auto`, `poeninja`, or `poe2scout`)
    #[arg(long, default_value = "auto", global = true)]
    live_price_source: String,

    /// Emit machine-readable JSON output instead of human-readable tables
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Solve the optimal crafting MDP policy, compare buy-in bases, and run risk/sensitivity analysis
    Solve {
        /// Path to craft specification TOML file
        spec: PathBuf,

        /// Override budget (in price table units) for Budget Survival DP
        #[arg(long)]
        budget: Option<f64>,

        /// Maximum number of policy states to print in the decision table
        #[arg(long, default_value_t = 18)]
        max_policy_rows: usize,

        /// Skip PoE2 weight sensitivity perturbation check
        #[arg(long)]
        no_sensitivity: bool,
    },

    /// Exact 1-step next-action advisor for a concrete in-game item (Ctrl+C text via file or stdin)
    Next {
        /// Path to craft specification TOML file
        spec: PathBuf,

        /// Optional file containing copied item text (reads stdin if omitted)
        #[arg(long)]
        item_file: Option<PathBuf>,
    },

    /// Exact graph analytics: expected currency shopping list, milestone cost breakdown, and mechanic ablation
    Analyze {
        /// Path to craft specification TOML file
        spec: PathBuf,
    },

    /// Inspect resolved RePoE mod pool, tiers, and single-roll target hit probabilities
    InspectPool {
        /// Path to craft specification TOML file
        spec: PathBuf,
    },

    /// Validate the solved abstract MDP against an independent concrete-item Monte Carlo simulator
    Validate {
        /// Path to craft specification TOML file
        spec: PathBuf,

        /// Number of real-item Monte Carlo trajectories to simulate
        #[arg(long, default_value_t = 2000)]
        rollouts: usize,
    },

    /// Dump relational concrete-item crafting trajectories (`mdp_rollouts.jsonl` + `rollout_mods.jsonl`) for Kumo / ML
    DumpRollouts {
        /// Path to craft specification TOML file
        spec: PathBuf,

        /// Output directory for JSONL relational tables
        #[arg(long, default_value = "data/craftbench/rollouts")]
        out_dir: PathBuf,

        /// Number of concrete episodes to simulate
        #[arg(long, default_value_t = 500)]
        rollouts: usize,

        /// RNG seed
        #[arg(long, default_value_t = 2026)]
        seed: u64,
    },

    /// Sync live RePoE JSON (base_items, mods, essences) and poe.ninja / poe2scout exchange prices
    SyncData {
        /// Game target: `poe2` or `poe1`
        #[arg(long, default_value = "poe2")]
        game: String,

        /// League name (e.g., "Conquerors of Wraeclast", "Standard", "Settlers")
        #[arg(long, default_value = "Conquerors of Wraeclast")]
        league: String,

        /// Output directory for downloaded RePoE JSON and `prices.json`
        #[arg(long, default_value = "data/live")]
        out_dir: PathBuf,

        /// Price source: `auto`, `poeninja`, or `poe2scout`
        #[arg(long, default_value = "auto")]
        price_source: String,

        /// Optional URL for PoE2 community weight overlay JSON
        #[arg(long)]
        weights_url: Option<String>,

        /// Skip downloading RePoE JSON files (refresh prices only)
        #[arg(long)]
        skip_repoe: bool,

        /// Skip fetching live prices (download RePoE only)
        #[arg(long)]
        skip_prices: bool,

        /// Ignore local TTL cache and re-download everything
        #[arg(long)]
        force: bool,
    },

    /// Run reproducible PoE2-CraftBench solver benchmark across strategies
    BenchSolvers {
        /// State cap for capped solver strategies
        #[arg(long, default_value_t = 6000)]
        cap: usize,

        /// High state cap for the oracle baseline
        #[arg(long, default_value_t = 30000)]
        oracle_cap: usize,

        /// Optional substring filter on benchmark case ID or label
        #[arg(long)]
        filter: Option<String>,

        /// Optional output path for the JSON benchmark report
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Run price-conditioned Late-Milestone Refinement Pareto sweep across economy regimes and alphas
    BenchPareto {
        /// State cap for Late-Milestone Refinement
        #[arg(long, default_value_t = 2000)]
        cap: usize,

        /// High state cap for the per-regime oracle baseline
        #[arg(long, default_value_t = 12000)]
        oracle_cap: usize,

        /// Comma-separated economic activation multipliers alpha
        #[arg(long, default_value = "1.0,1.5,2.5,4.0")]
        alphas: String,

        /// Optional substring filter on benchmark case ID or label
        #[arg(long)]
        filter: Option<String>,

        /// Optional output path for the JSON Pareto sweep report
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Train Model A (`SteeringModel`) on solved benchmark crafts with optional LOCO evaluation
    TrainSteering {
        /// Output path for the trained SteeringModel JSON
        #[arg(long, default_value = "data/models/action_steering_v1.json")]
        out: PathBuf,

        /// State cap per craft solve when collecting training groups
        #[arg(long, default_value_t = 4000)]
        cap: usize,

        /// Maximum `(state, actions, Q*)` training groups collected per craft across economy regimes
        #[arg(long, default_value_t = 1200)]
        max_groups_per_craft: usize,

        /// Skip Leave-One-Craft-Out (LOCO) zero-shot evaluation
        #[arg(long)]
        skip_loco: bool,

        /// Optional substring filter on benchmark case ID or label
        #[arg(long)]
        filter: Option<String>,
    },

    /// Export 5-file Kumo relational rollout dataset and fit ConcreteResidualModel
    ExportKumo {
        /// Output directory for Kumo CSVs, manifest, and residual model JSON
        #[arg(long, default_value = "data/craftbench/kumo_v1")]
        out_dir: PathBuf,

        /// Concrete Monte Carlo rollout episodes per craft
        #[arg(long, default_value_t = 250)]
        rollouts: usize,

        /// State cap per craft solve (LAO* with method pruning)
        #[arg(long, default_value_t = 4000)]
        cap: usize,

        /// Deterministic RNG seed
        #[arg(long, default_value_t = 42)]
        seed: u64,

        /// Optional substring filter on benchmark case ID or label
        #[arg(long)]
        filter: Option<String>,
    },

    /// Run Phase 4 Policy-RAG cross-economy & LOCO cross-craft warm-start benchmark
    BenchRag {
        /// State cap per craft solve (LAO* with method pruning)
        #[arg(long, default_value_t = 3000)]
        cap: usize,

        /// Optional substring filter on benchmark case ID or label
        #[arg(long)]
        filter: Option<String>,

        /// Optional output path for the JSON Policy-RAG report
        #[arg(long)]
        out: Option<PathBuf>,
    },

    /// Run Phase 4 Human-vs-MDP Crafting Regret Audit across 6 community strategies
    BenchRegret {
        /// State cap per craft solve (LAO* with method pruning)
        #[arg(long, default_value_t = 4000)]
        cap: usize,

        /// Optional concrete RePoE Monte Carlo rollouts per strategy (0 = exact analytical only)
        #[arg(long, default_value_t = 0)]
        concrete_rollouts: usize,

        /// Optional substring filter on benchmark case ID or label
        #[arg(long)]
        filter: Option<String>,

        /// Optional output path for the JSON Human Regret report
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    // `sync-data` does not require an existing RePoE directory on disk!
    if let Commands::SyncData {
        game,
        league,
        out_dir,
        price_source,
        weights_url,
        skip_repoe,
        skip_prices,
        force,
    } = cli.command
    {
        let game_mode = match game.to_ascii_lowercase().as_str() {
            "poe1" => GameMode::Poe1,
            "poe2" => GameMode::Poe2,
            other => anyhow::bail!("invalid --game '{other}' (expected 'poe1' or 'poe2')"),
        };
        let src = match price_source.to_ascii_lowercase().as_str() {
            "auto" => PriceSource::Auto,
            "poeninja" | "poe.ninja" => PriceSource::PoeNinja,
            "poe2scout" => PriceSource::Poe2Scout,
            other => {
                anyhow::bail!("invalid --price-source '{other}' (expected auto|poeninja|poe2scout)")
            }
        };
        if !cli.json {
            println!(
                "Syncing {:?} data for league '{}' into {}...",
                game_mode,
                league,
                out_dir.display()
            );
        }
        let report = run_sync_report(
            &SyncOptions {
                game: game_mode,
                league,
                out_dir,
                skip_repoe,
                skip_prices,
                price_source: src,
                weights_url,
                force,
            },
            cli.json,
        )?;
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        return Ok(());
    }

    // `bench-solvers` discovers live RePoE, prices, and presets automatically via CraftService.
    if let Commands::BenchSolvers {
        cap,
        oracle_cap,
        filter,
        out,
    } = cli.command
    {
        let svc = CraftService::new(CraftService::discover_root())?;
        let report = run_solver_benchmark(&svc, cap, oracle_cap, filter.as_deref())?;
        if let Some(out_path) = out {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&out_path, serde_json::to_string_pretty(&report)?).with_context(|| {
                format!("failed to write benchmark report to {}", out_path.display())
            })?;
        }
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print!("{}", format_bench_markdown(&report));
        }
        return Ok(());
    }

    // `bench-pareto` runs the Phase 2 price-conditioned Late-Milestone Refinement Pareto sweep.
    if let Commands::BenchPareto {
        cap,
        oracle_cap,
        alphas,
        filter,
        out,
    } = cli.command
    {
        let parsed_alphas: Vec<f64> = alphas
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| {
                s.parse::<f64>()
                    .with_context(|| format!("invalid alpha value '{s}' in --alphas"))
            })
            .collect::<Result<Vec<_>>>()?;
        let svc = CraftService::new(CraftService::discover_root())?;
        let report =
            run_pareto_sweep(&svc, cap, oracle_cap, &parsed_alphas, filter.as_deref())?;
        if let Some(out_path) = out {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&out_path, serde_json::to_string_pretty(&report)?).with_context(|| {
                format!("failed to write Pareto report to {}", out_path.display())
            })?;
        }
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print!("{}", format_pareto_markdown(&report));
        }
        return Ok(());
    }

    // `train-steering` collects multi-economy Q* groups, evaluates LOCO zero-shot recall, and saves Model A.
    if let Commands::TrainSteering {
        out,
        cap,
        max_groups_per_craft,
        skip_loco,
        filter,
    } = cli.command
    {
        let svc = CraftService::new(CraftService::discover_root())?;
        let report = run_train_steering(
            &svc,
            cap,
            max_groups_per_craft,
            !skip_loco,
            filter.as_deref(),
            &out,
        )?;
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print!("{}", format_train_steering_markdown(&report));
        }
        return Ok(());
    }

    // `export-kumo` exports the 5-file relational dataset + Model B concrete residual estimator.
    if let Commands::ExportKumo {
        out_dir,
        rollouts,
        cap,
        seed,
        filter,
    } = cli.command
    {
        let svc = CraftService::new(CraftService::discover_root())?;
        let manifest = run_export_kumo(&svc, &out_dir, rollouts, cap, seed, filter.as_deref())?;
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&manifest)?);
        } else {
            print!("{}", format_kumo_export_markdown(&out_dir, &manifest));
        }
        return Ok(());
    }

    // `bench-rag` runs Policy-RAG cross-economy & LOCO cross-craft warm-start evaluation.
    if let Commands::BenchRag { cap, filter, out } = cli.command {
        let svc = CraftService::new(CraftService::discover_root())?;
        let report = run_rag_benchmark(&svc, cap, filter.as_deref())?;
        if let Some(out_path) = out {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&out_path, serde_json::to_string_pretty(&report)?).with_context(|| {
                format!("failed to write Policy-RAG report to {}", out_path.display())
            })?;
        }
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print!("{}", format_rag_benchmark_markdown(&report));
        }
        return Ok(());
    }

    // `bench-regret` runs the exact analytical (+ optional concrete) Human-vs-MDP Regret Audit.
    if let Commands::BenchRegret {
        cap,
        concrete_rollouts,
        filter,
        out,
    } = cli.command
    {
        let svc = CraftService::new(CraftService::discover_root())?;
        let report = run_regret_benchmark(&svc, cap, concrete_rollouts, filter.as_deref())?;
        if let Some(out_path) = out {
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            fs::write(&out_path, serde_json::to_string_pretty(&report)?).with_context(|| {
                format!(
                    "failed to write Human Regret report to {}",
                    out_path.display()
                )
            })?;
        }
        if cli.json {
            println!("{}", serde_json::to_string_pretty(&report)?);
        } else {
            print!("{}", format_human_regret_markdown(&report.rows));
        }
        return Ok(());
    }

    let dataset = RepoeDataset::load(&cli.repoe_dir, cli.weights.as_deref())?;

    let load_prices = |game: GameMode| -> Result<PriceTable> {
        if let Some(league) = &cli.live_prices {
            let src = match cli.live_price_source.to_ascii_lowercase().as_str() {
                "auto" => PriceSource::Auto,
                "poeninja" | "poe.ninja" => PriceSource::PoeNinja,
                "poe2scout" => PriceSource::Poe2Scout,
                other => anyhow::bail!(
                    "invalid --live-price-source '{other}' (expected auto|poeninja|poe2scout)"
                ),
            };
            let slug: String = league
                .chars()
                .map(|c| {
                    if c.is_ascii_alphanumeric() {
                        c.to_ascii_lowercase()
                    } else {
                        '_'
                    }
                })
                .collect();
            let cache_path = PathBuf::from(format!("data/live/prices_{slug}.json"));
            load_or_fetch_live_prices(game, league, src, &cache_path, false)
        } else {
            PriceTable::load(&cli.prices)
        }
    };

    match cli.command {
        Commands::Solve {
            spec: spec_path,
            budget,
            max_policy_rows,
            no_sensitivity,
        } => {
            let spec = CraftSpec::load(&spec_path)?;
            let prices = load_prices(spec.game)?;
            cmd_solve(
                &dataset,
                &spec,
                &prices,
                budget,
                max_policy_rows,
                !no_sensitivity,
                cli.json,
            )
        }
        Commands::Next {
            spec: spec_path,
            item_file,
        } => {
            let spec = CraftSpec::load(&spec_path)?;
            let prices = load_prices(spec.game)?;
            let text = match item_file {
                Some(p) => fs::read_to_string(&p)
                    .with_context(|| format!("failed to read item file {}", p.display()))?,
                None => {
                    let mut buf = String::new();
                    io::stdin().read_to_string(&mut buf)?;
                    buf
                }
            };
            cmd_next(&dataset, &spec, &prices, &text, cli.json)
        }
        Commands::Analyze { spec: spec_path } => {
            let spec = CraftSpec::load(&spec_path)?;
            let prices = load_prices(spec.game)?;
            cmd_analyze(&dataset, &spec, &prices, cli.json)
        }
        Commands::InspectPool { spec: spec_path } => {
            let spec = CraftSpec::load(&spec_path)?;
            cmd_inspect_pool(&dataset, &spec, cli.json)
        }
        Commands::Validate {
            spec: spec_path,
            rollouts,
        } => {
            let spec = CraftSpec::load(&spec_path)?;
            let prices = load_prices(spec.game)?;
            cmd_validate(&dataset, &spec, &prices, rollouts, cli.json)
        }
        Commands::DumpRollouts {
            spec: spec_path,
            out_dir,
            rollouts,
            seed,
        } => {
            let spec = CraftSpec::load(&spec_path)?;
            let prices = load_prices(spec.game)?;
            let spec_id = spec_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("craft");
            cmd_dump_rollouts(&dataset, &spec, spec_id, &prices, &out_dir, rollouts, seed, cli.json)
        }
        Commands::SyncData { .. }
        | Commands::BenchSolvers { .. }
        | Commands::BenchPareto { .. }
        | Commands::TrainSteering { .. }
        | Commands::ExportKumo { .. }
        | Commands::BenchRag { .. }
        | Commands::BenchRegret { .. } => {
            unreachable!("handled before RepoeDataset::load")
        }
    }
}

fn cmd_inspect_pool(dataset: &RepoeDataset, spec: &CraftSpec, as_json: bool) -> Result<()> {
    let pool = ModPool::build(dataset, spec)?;
    let empty = CraftState::empty();
    let mut orb_probs = Vec::new();
    for (label, floor) in [
        ("Normal Exalt (floor 0)", 0),
        ("Greater Exalt (floor 35)", GREATER_ORB_ILVL_FLOOR),
        ("Perfect Exalt (floor 50)", PERFECT_ORB_ILVL_FLOOR),
    ] {
        let dist = pool.roll_distribution_abstract(&empty, None, floor, None, false, false);
        let hit_p: f64 = dist
            .iter()
            .filter_map(|(o, p)| match o {
                exile_craft_mdp::engine::mod_pool::RollOutcome::Target(_) => Some(*p),
                _ => None,
            })
            .sum();
        orb_probs.push((label, floor, hit_p));
    }

    if as_json {
        #[derive(Serialize)]
        struct InspectTargetJson {
            index: usize,
            label: String,
            lowest_satisfying_req_ilvl: u32,
            tag_mask: u8,
        }
        #[derive(Serialize)]
        struct InspectOrbProbJson {
            label: &'static str,
            floor: u32,
            any_target_hit_prob: f64,
        }
        #[derive(Serialize)]
        struct InspectOutJson {
            game: GameMode,
            base_item: String,
            item_class: String,
            ilvl: u32,
            base_tags: Vec<String>,
            goal: String,
            whittling_threshold_ilvl: u32,
            relevant_tags: Vec<String>,
            regular_families: usize,
            desecrated_families: usize,
            bloodforged_families: usize,
            orb_hit_probs: Vec<InspectOrbProbJson>,
            targets: Vec<InspectTargetJson>,
        }
        let out = InspectOutJson {
            game: spec.game,
            base_item: pool.base.name.clone(),
            item_class: pool.base.item_class.clone(),
            ilvl: pool.ilvl,
            base_tags: pool.base.tags.clone(),
            goal: pool.goal.describe_goal(&spec.goal),
            whittling_threshold_ilvl: pool.goal.whittle_threshold_ilvl,
            relevant_tags: pool.relevant_tags.clone(),
            regular_families: pool.regular_families.len(),
            desecrated_families: pool.desecrated_families.len(),
            bloodforged_families: pool.bloodforged_families.len(),
            orb_hit_probs: orb_probs
                .into_iter()
                .map(|(label, floor, any_target_hit_prob)| InspectOrbProbJson {
                    label,
                    floor,
                    any_target_hit_prob,
                })
                .collect(),
            targets: pool
                .goal
                .targets
                .iter()
                .map(|t| InspectTargetJson {
                    index: t.index,
                    label: t.label(),
                    lowest_satisfying_req_ilvl: t.lowest_satisfying_ilvl,
                    tag_mask: t.tag_mask,
                })
                .collect(),
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("=== RePoE Mod Pool Inspection ===");
    println!(
        "Game: {:?} | Base: {} ({}) | ilvl: {}",
        spec.game, pool.base.name, pool.base.item_class, pool.ilvl
    );
    println!("Base Tags: {}", pool.base.tags.join(", "));
    println!("Goal: {}", pool.goal.describe_goal(&spec.goal));
    println!(
        "Whittling Target ilvl Threshold: {} | Relevant Tags: [{}]",
        pool.goal.whittle_threshold_ilvl,
        pool.relevant_tags.join(", ")
    );
    println!(
        "Regular families: {} | Desecrated/Veiled families: {} | Bloodforged families: {}\n",
        pool.regular_families.len(),
        pool.desecrated_families.len(),
        pool.bloodforged_families.len()
    );

    for (label, _, hit_p) in orb_probs {
        println!("  {:<26} -> any target hit: {:6.2}%", label, hit_p * 100.0);
    }

    println!("\nTarget Clauses:");
    for t in &pool.goal.targets {
        println!(
            "  [{}] {} | lowest satisfying req_ilvl={} | tag_mask={:0b}",
            t.index,
            t.label(),
            t.lowest_satisfying_ilvl,
            t.tag_mask
        );
    }
    Ok(())
}

fn cmd_solve(
    dataset: &RepoeDataset,
    spec: &CraftSpec,
    prices: &PriceTable,
    budget_override: Option<f64>,
    max_policy_rows: usize,
    run_sensitivity: bool,
    as_json: bool,
) -> Result<()> {
    let t0 = Instant::now();
    let pool = ModPool::build(dataset, spec)?;
    let unit = &prices.unit;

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

    let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
    let track_h = spec.game == GameMode::Poe2
        && (spec.has_method(CraftingMethod::HomogenisingExalt)
            || spec.has_method(CraftingMethod::HomogenisingCoronation));

    struct BaseResult {
        base: BuyInBase,
        start_state: CraftState,
        engine: ActionEngine,
        graph: MdpGraph,
        sol: exile_craft_mdp::solver::policy_iteration::PolicySolution,
        total_expected: f64,
    }

    let mut evaluated: Vec<BaseResult> = Vec::new();
    for b in bases {
        let start_state = pool.state_from_buy_in_base(&b, spec, track_w, track_h)?;
        let engine = ActionEngine::new(dataset, &pool, spec, prices.clone(), start_state, b.cost);
        let graph = MdpGraph::build(&pool, &engine, start_state);
        let sol = solve_policy_iteration(&graph)?;
        let total_expected = b.cost + sol.start_cost(&graph);
        evaluated.push(BaseResult {
            base: b,
            start_state,
            engine,
            graph,
            sol,
            total_expected,
        });
    }

    evaluated.sort_by(|a, b| a.total_expected.total_cmp(&b.total_expected));
    let best = &evaluated[0];
    let warnings = best.engine.price_warnings(&pool);
    let solve_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // 2. Risk & Distribution Comparison
    let budget = budget_override.or(spec.risk.budget);
    let rollouts = spec.risk.monte_carlo_rollouts;
    let rn_prof = profile_stationary_policy(
        &best.graph,
        &best.sol.policy,
        &best.sol.values,
        rollouts,
        budget.map(|b| (b - best.base.cost).max(0.0)),
        42,
    );

    let ra_sol = solve_risk_averse(
        &best.graph,
        spec.risk.risk_aversion_lambda,
        &best.sol.values,
    );
    let ra_prof = profile_stationary_policy(
        &best.graph,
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
            let b_sol = solve_budget_survival(&best.graph, craft_b, spec.risk.budget_buckets);
            let b_prof = profile_budget_policy(&best.graph, &b_sol, rollouts, 44);
            budget_dp_prob_opt = Some(b_sol.start_survival_prob(&best.graph));
            budget_prof_opt = Some(b_prof);
        }
    }

    let sens_opt = if run_sensitivity && spec.risk.weight_sensitivity_trials > 0 {
        let nom_act = best.sol.start_action_name(&best.graph).unwrap_or("GOAL");
        Some(run_weight_sensitivity(
            &pool,
            &best.engine,
            best.start_state,
            nom_act,
            spec.risk.weight_sensitivity_pct,
            spec.risk.weight_sensitivity_trials,
            99,
        ))
    } else {
        None
    };

    if as_json {
        #[derive(Serialize)]
        struct EntryJson {
            name: String,
            buy_cost: f64,
            craft_ev: f64,
            total_ev: f64,
            states: usize,
            edges: usize,
            first_action: String,
        }
        #[derive(Serialize)]
        struct SolveJson {
            game: GameMode,
            base_item: String,
            ilvl: u32,
            goal: String,
            unit: String,
            exchange_rates: Option<ExchangeRates>,
            solve_ms: f64,
            warnings: Vec<String>,
            entries: Vec<EntryJson>,
            optimal_entry: String,
            optimal_total_ev: f64,
            optimal_total_ev_formatted: String,
            risk_neutral: exile_craft_mdp::solver::profiler::PolicyProfile,
            risk_averse: exile_craft_mdp::solver::profiler::PolicyProfile,
            budget: Option<f64>,
            budget_safe: Option<exile_craft_mdp::solver::profiler::PolicyProfile>,
            budget_dp_survival_prob: Option<f64>,
            sensitivity: Option<exile_craft_mdp::solver::sensitivity::SensitivityReport>,
        }
        let entries: Vec<EntryJson> = evaluated
            .iter()
            .map(|r| EntryJson {
                name: r.base.name.clone(),
                buy_cost: r.base.cost,
                craft_ev: r.sol.start_cost(&r.graph),
                total_ev: r.total_expected,
                states: r.graph.num_states(),
                edges: r.graph.num_edges(),
                first_action: r
                    .sol
                    .start_action_name(&r.graph)
                    .unwrap_or("GOAL")
                    .to_string(),
            })
            .collect();
        let out = SolveJson {
            game: spec.game,
            base_item: pool.base.name.clone(),
            ilvl: pool.ilvl,
            goal: pool.goal.describe_goal(&spec.goal),
            unit: unit.clone(),
            exchange_rates: prices.exchange_rates.clone(),
            solve_ms,
            warnings,
            entries,
            optimal_entry: best.base.name.clone(),
            optimal_total_ev: best.total_expected,
            optimal_total_ev_formatted: prices.format_multi_currency(best.total_expected),
            risk_neutral: rn_prof,
            risk_averse: ra_prof,
            budget,
            budget_safe: budget_prof_opt,
            budget_dp_survival_prob: budget_dp_prob_opt,
            sensitivity: sens_opt,
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    println!("================================================================");
    println!(
        " exile-craft-mdp | {:?} | {} (ilvl {})",
        spec.game, pool.base.name, pool.ilvl
    );
    println!(" Goal: {}", pool.goal.describe_goal(&spec.goal));
    if let Some(ov) = &dataset.weight_overlay {
        println!(" Weight Overlay: {}", ov.source);
    } else {
        println!(" Weights: RePoE native spawn_weights");
    }
    let (c_per_d, ex_per_d) = prices.inferred_rates();
    if c_per_d.is_some() || ex_per_d.is_some() {
        let src = prices
            .exchange_rates
            .as_ref()
            .and_then(|r| r.source.as_deref())
            .unwrap_or("price table");
        println!(
            " Rates ({src}): 1 div = {}c | {}ex",
            c_per_d.map(|v| format!("{v:.1}")).unwrap_or_else(|| "?".into()),
            ex_per_d.map(|v| format!("{v:.1}")).unwrap_or_else(|| "?".into())
        );
    }
    println!("================================================================\n");

    for w in &warnings {
        eprintln!("  [warn] {w}");
    }

    println!("1. Buy-In Entry Comparison (Ranked by Total Expected Cost)");
    println!(
        "  {:<34} {:>9} {:>11} {:>11} {:>9}  {}",
        "Starting Base", "Buy Cost", "Craft EV", "Total EV", "States", "First Action"
    );
    println!("  {}", "-".repeat(96));
    for r in &evaluated {
        let first = r.sol.start_action_name(&r.graph).unwrap_or("GOAL");
        println!(
            "  {:<34} {:>7.2}{} {:>9.2}{} {:>9.2}{} {:>9}  {}",
            r.base.name,
            r.base.cost,
            unit,
            r.sol.start_cost(&r.graph),
            unit,
            r.total_expected,
            unit,
            r.graph.num_states(),
            first
        );
    }

    println!(
        "\nSelected optimal base: '{}' -> {} ({} states, {} edges, Policy Iteration converged in {} sweeps, {:.1} ms)\n",
        best.base.name,
        prices.format_multi_currency(best.total_expected),
        best.graph.num_states(),
        best.graph.num_edges(),
        best.sol.iterations,
        solve_ms
    );

    println!("2. Cost & Risk Distribution (Monte Carlo n={rollouts}, excluding {:.2}{unit} initial base)", best.base.cost);
    println!(
        "  {:<26} {:>9} {:>9} {:>9} {:>9} {:>9} {:>8} {:>10}",
        "Policy Mode", "Mean", "Median", "p90", "p99", "StdDev", "Resets", "P(<=Budget)"
    );
    println!("  {}", "-".repeat(98));
    let fmt_prob = |p: Option<f64>| match p {
        Some(v) => format!("{:8.1}%", v * 100.0),
        None => "      n/a".to_string(),
    };
    println!(
        "  {:<26} {:>7.2}{} {:>7.2}{} {:>7.2}{} {:>7.2}{} {:>7.2}{} {:>8.2} {}",
        "Risk-Neutral (min E[C])",
        rn_prof.mean,
        unit,
        rn_prof.p50,
        unit,
        rn_prof.p90,
        unit,
        rn_prof.p99,
        unit,
        rn_prof.std_dev,
        unit,
        rn_prof.avg_resets,
        fmt_prob(rn_prof.prob_within_budget)
    );
    println!(
        "  {:<26} {:>7.2}{} {:>7.2}{} {:>7.2}{} {:>7.2}{} {:>7.2}{} {:>8.2} {}",
        format!("Risk-Averse (lam={:.2})", ra_sol.lambda),
        ra_prof.mean,
        unit,
        ra_prof.p50,
        unit,
        ra_prof.p90,
        unit,
        ra_prof.p99,
        unit,
        ra_prof.std_dev,
        unit,
        ra_prof.avg_resets,
        fmt_prob(ra_prof.prob_within_budget)
    );

    if let Some(total_b) = budget {
        if let (Some(b_prof), Some(dp_prob)) = (budget_prof_opt, budget_dp_prob_opt) {
            println!(
                "  {:<26} {:>7.2}{} {:>7.2}{} {:>7.2}{} {:>7.2}{} {:>7.2}{} {:>8.2} {:>8.1}% (DP: {:.1}%)",
                format!("Budget-Safe (<= {:.1}{unit})", total_b),
                b_prof.mean,
                unit,
                b_prof.p50,
                unit,
                b_prof.p90,
                unit,
                b_prof.p99,
                unit,
                b_prof.std_dev,
                unit,
                b_prof.avg_resets,
                b_prof.prob_within_budget.unwrap_or(0.0) * 100.0,
                dp_prob * 100.0
            );
        } else {
            println!(
                "  [note] Budget-Safe DP skipped: total budget ({total_b:.2}{unit}) <= optimal base buy-in ({:.2}{unit}).",
                best.base.cost
            );
        }
    }

    // 3. Human-Readable Policy Table (BFS along optimal policy from start_id)
    println!("\n3. Optimal Policy Playbook (Top {max_policy_rows} Reachable Policy States)");
    print_policy_playbook(&best.graph, &best.sol.policy, &best.sol.values, &pool, unit, max_policy_rows);

    // 4. Weight Sensitivity Check (crucial for PoE2 empirical weights)
    if let Some(sens) = sens_opt {
        println!(
            "\n4. Weight Sensitivity (±{:.0}% jitter, {} trials)",
            sens.perturbation_pct, sens.trials
        );
        println!(
            "  Start action '{}' held in {:.1}% of perturbations | Craft EV range: [{:.2}{unit}, median {:.2}{unit}, {:.2}{unit}]",
            sens.nominal_start_action,
            sens.policy_agreement_pct,
            sens.min_cost,
            sens.median_cost,
            sens.max_cost
        );
    }

    Ok(())
}

fn print_policy_playbook(
    graph: &MdpGraph,
    policy: &[Option<usize>],
    values: &[f64],
    pool: &ModPool,
    unit: &str,
    max_rows: usize,
) {
    // Traverse reachable policy graph, then pick representative states across every target-hit milestone!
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
                    let best_nid = *opts
                        .iter()
                        .min_by(|&&a, &&b| values[a].total_cmp(&values[b]))
                        .unwrap();
                    if !visited[best_nid] && !graph.is_goal[best_nid] {
                        visited[best_nid] = true;
                        q.push_back(best_nid);
                    }
                }
            }
        }
    }

    // Group reachable states by target hit count and take the lowest-EV (on-track) + distinct-action states per milestone!
    let max_hits = pool.goal.targets.len();
    let mut selected: Vec<usize> = Vec::new();
    let per_milestone = (max_rows / (max_hits.max(1))).max(3);
    for hits in 0..max_hits {
        let mut group: Vec<usize> = reachable_order
            .iter()
            .copied()
            .filter(|&sid| pool.goal.target_hits(&graph.states[sid]) == hits)
            .collect();
        group.sort_by(|&a, &b| values[a].total_cmp(&values[b]));

        // Always include start_id if hits == start hits, plus distinct action types in this milestone.
        let mut seen_actions: std::collections::HashSet<&str> = std::collections::HashSet::new();
        let mut added = 0usize;
        if hits == pool.goal.target_hits(&graph.states[graph.start_id]) {
            selected.push(graph.start_id);
            if let Some(ai) = policy[graph.start_id] {
                seen_actions.insert(graph.actions[graph.start_id][ai].name.as_str());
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
            if seen_actions.insert(act_name) {
                selected.push(sid);
                added += 1;
            }
        }
        for &sid in &group {
            if added >= per_milestone || selected.len() >= max_rows {
                break;
            }
            if !selected.contains(&sid) {
                selected.push(sid);
                added += 1;
            }
        }
    }

    println!(
        "  {:<46} {:>9}  {:<36}  {}",
        "State (by Milestone)", "Rem EV", "Optimal Action", "Self-Loop / Notes"
    );
    println!("  {}", "-".repeat(114));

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
                    let best_nid = *opts
                        .iter()
                        .min_by(|&&a, &&b| values[a].total_cmp(&values[b]))
                        .unwrap();
                    if best_nid == sid {
                        p_self += *p;
                    }
                }
            }
        }

        let note = if p_self > 0.05 {
            let avg_tries = 1.0 / (1.0 - p_self);
            format!(
                "repeat ~{:.1}x (avg {:.2}{unit} to leave)",
                avg_tries,
                avg_tries * act.cost
            )
        } else if matches!(act.transition, IndexedTransition::ChoiceRevealWithReroll(_)) {
            "3-choice reveal + 1 reroll (optimal stop)".to_string()
        } else if matches!(act.transition, IndexedTransition::ChoiceReveal(_)) {
            "3-choice reveal (pick min EV)".to_string()
        } else {
            format!("cost {:.3}{unit}", act.cost)
        };

        let s_desc = graph.states[sid].describe(&pool.goal.targets);
        println!(
            "  {:<46} {:>7.2}{}  {:<36}  {}",
            truncate(&s_desc, 46),
            values[sid],
            unit,
            truncate(&act.name, 36),
            note
        );
    }
}

fn cmd_analyze(
    dataset: &RepoeDataset,
    spec: &CraftSpec,
    prices: &PriceTable,
    as_json: bool,
) -> Result<()> {
    let pool = ModPool::build(dataset, spec)?;
    let unit = &prices.unit;
    let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
    let track_h = spec.game == GameMode::Poe2
        && (spec.has_method(CraftingMethod::HomogenisingExalt)
            || spec.has_method(CraftingMethod::HomogenisingCoronation));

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

    // Pick lowest total EV base
    let mut best_tuple = None;
    let mut best_total = f64::INFINITY;
    for b in bases {
        let start = pool.state_from_buy_in_base(&b, spec, track_w, track_h)?;
        let eng = ActionEngine::new(dataset, &pool, spec, prices.clone(), start, b.cost);
        let g = MdpGraph::build(&pool, &eng, start);
        let s = solve_policy_iteration(&g)?;
        let tot = b.cost + s.start_cost(&g);
        if tot < best_total {
            best_total = tot;
            best_tuple = Some((b, eng, g, s));
        }
    }
    let (best_base, best_eng, graph, sol) = best_tuple.unwrap();
    let warnings = best_eng.price_warnings(&pool);
    let analytics = analyze_policy(&graph, &sol, &pool);
    let ablations = run_mechanic_ablation(
        dataset,
        &pool,
        spec,
        prices,
        &best_base,
        sol.start_cost(&graph),
    );

    if as_json {
        #[derive(Serialize)]
        struct AnalyzeJson {
            base_item: String,
            entry: String,
            unit: String,
            exchange_rates: Option<ExchangeRates>,
            total_ev: f64,
            total_ev_formatted: String,
            craft_ev: f64,
            expected_steps: f64,
            warnings: Vec<String>,
            shopping_list: Vec<exile_craft_mdp::solver::analytics::ActionUsage>,
            cost_by_milestone: Vec<(usize, f64, f64)>,
            ablations: Vec<exile_craft_mdp::solver::analytics::AblationEntry>,
        }
        let out = AnalyzeJson {
            base_item: pool.base.name.clone(),
            entry: best_base.name.clone(),
            unit: unit.clone(),
            exchange_rates: prices.exchange_rates.clone(),
            total_ev: best_total,
            total_ev_formatted: prices.format_multi_currency(best_total),
            craft_ev: sol.start_cost(&graph),
            expected_steps: analytics.total_expected_steps,
            warnings,
            shopping_list: analytics.shopping_list,
            cost_by_milestone: analytics.cost_by_milestone,
            ablations,
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    for w in &warnings {
        eprintln!("  [warn] {w}");
    }

    println!("================================================================");
    println!(
        " Graph Analytics | {} | Entry: '{}' (Total EV: {})",
        pool.base.name,
        best_base.name,
        prices.format_multi_currency(best_total)
    );
    println!(
        " Expected steps: {:.1} | Attributed Craft EV: {:.2}{unit} (exact V*: {:.2}{unit})",
        analytics.total_expected_steps,
        analytics.total_attributed_cost,
        sol.start_cost(&graph)
    );
    println!("================================================================\n");

    println!("1. Exact Expected Currency & Action Shopping List");
    println!(
        "  {:<44} {:>10} {:>11} {:>9}",
        "Action", "Exp Uses", "Exp Spend", "% of EV"
    );
    println!("  {}", "-".repeat(78));
    for u in analytics.shopping_list.iter().take(14) {
        println!(
            "  {:<44} {:>10.2} {:>9.2}{} {:>8.1}%",
            truncate(&u.action_name, 44),
            u.expected_uses,
            u.expected_spend,
            unit,
            u.share_of_cost_pct
        );
    }

    println!("\n2. Cost Attribution by Milestone (Where Your Divines Go)");
    println!(
        "  {:<18} {:>12} {:>12} {:>10}",
        "Target Hits", "Exp Visits", "Exp Spend", "% of EV"
    );
    println!("  {}", "-".repeat(56));
    let denom = analytics.total_attributed_cost.max(1e-12);
    for (hits, visits, spend) in &analytics.cost_by_milestone {
        println!(
            "  {:<18} {:>12.2} {:>10.2}{} {:>9.1}%",
            format!("{hits} / {} targets", pool.goal.targets.len()),
            visits,
            spend,
            unit,
            100.0 * spend / denom
        );
    }

    println!("\n3. Mechanic Ablation (Exact Divine Value Saved by Each Mechanic)");
    println!(
        "  {:<30} {:>13} {:>14}",
        "Mechanic Removed", "Craft EV w/o", "Value Saved"
    );
    println!("  {}", "-".repeat(62));
    for a in ablations {
        let ev_str = match a.ev_without {
            Some(v) => format!("{v:.2}{unit}"),
            None => "UNREACHABLE".to_string(),
        };
        let sav_str = match a.savings {
            Some(s) => format!("{s:+.2}{unit}"),
            None => "essential".to_string(),
        };
        println!("  {:<30} {:>13} {:>14}", format!("{:?}", a.method), ev_str, sav_str);
    }

    Ok(())
}

fn cmd_next(
    dataset: &RepoeDataset,
    spec: &CraftSpec,
    prices: &PriceTable,
    item_text: &str,
    as_json: bool,
) -> Result<()> {
    let pool = ModPool::build(dataset, spec)?;
    let unit = &prices.unit;
    let track_w = spec.game == GameMode::Poe2
        && spec.has_method(CraftingMethod::ChaosWhittling);
    let track_h = spec.game == GameMode::Poe2
        && (spec.has_method(CraftingMethod::HomogenisingExalt)
            || spec.has_method(CraftingMethod::HomogenisingCoronation));

    let item = parse_clipboard_item(item_text, &pool)?;
    let abs_state = abstract_concrete_item(&item, &pool, track_w, track_h);

    let default_base = spec.buy_in_bases.first().cloned().unwrap_or(BuyInBase {
        name: pool.base.name.clone(),
        cost: 0.05,
        rarity: None,
        initial_mods: Vec::new(),
    });
    let restart_state = pool.state_from_buy_in_base(&default_base, spec, track_w, track_h)?;
    let engine = ActionEngine::new(
        dataset,
        &pool,
        spec,
        prices.clone(),
        restart_state,
        default_base.cost,
    );

    let warnings = engine.price_warnings(&pool);
    let graph = MdpGraph::build(&pool, &engine, abs_state);
    let sol = solve_policy_iteration(&graph)?;
    let advice = advise_exact_next_action(&item, &pool, &engine, &graph, &sol.values);

    if as_json {
        #[derive(Serialize)]
        struct NextJson {
            unit: String,
            exchange_rates: Option<ExchangeRates>,
            item: exile_craft_mdp::engine::state::ConcreteItem,
            abstract_state: CraftState,
            abstract_state_label: String,
            abstract_policy_value: f64,
            warnings: Vec<String>,
            advice: Vec<exile_craft_mdp::engine::clipboard::NextActionAdvice>,
        }
        let out = NextJson {
            unit: unit.clone(),
            exchange_rates: prices.exchange_rates.clone(),
            abstract_state: abs_state,
            abstract_state_label: abs_state.describe(&pool.goal.targets),
            abstract_policy_value: sol.start_cost(&graph),
            warnings,
            item,
            advice,
        };
        println!("{}", serde_json::to_string_pretty(&out)?);
        return Ok(());
    }

    for w in &warnings {
        eprintln!("  [warn] {w}");
    }

    println!("=== Live Exact Next-Action Advisor ===");
    println!("{item}");
    println!("Mapped Abstract State: {}", abs_state.describe(&pool.goal.targets));
    println!(
        "Abstract Policy Value: {}\n",
        prices.format_multi_currency(sol.start_cost(&graph))
    );

    println!(
        "  {:<36} {:>9} {:>11}  {}",
        "Action", "Orb Cost", "Total EV", "Exact Item Mechanics"
    );
    println!("  {}", "-".repeat(100));
    for (rank, a) in advice.iter().take(8).enumerate() {
        let marker = if rank == 0 { ">>" } else { "  " };
        println!(
            "{} {:<35} {:>7.3}{} {:>9.2}{}  {}",
            marker,
            truncate(&a.action_name, 35),
            a.immediate_cost,
            unit,
            a.expected_total_remaining_cost,
            unit,
            a.notes
        );
    }

    Ok(())
}

fn cmd_validate(
    dataset: &RepoeDataset,
    spec: &CraftSpec,
    prices: &PriceTable,
    rollouts: usize,
    as_json: bool,
) -> Result<()> {
    let pool = ModPool::build(dataset, spec)?;
    let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
    let track_h = spec.game == GameMode::Poe2
        && (spec.has_method(CraftingMethod::HomogenisingExalt)
            || spec.has_method(CraftingMethod::HomogenisingCoronation));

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

    let mut best = None;
    let mut best_total = f64::INFINITY;
    for b in bases {
        let start = pool.state_from_buy_in_base(&b, spec, track_w, track_h)?;
        let eng = ActionEngine::new(dataset, &pool, spec, prices.clone(), start, b.cost);
        let g = MdpGraph::build(&pool, &eng, start);
        let s = solve_policy_iteration(&g)?;
        let tot = b.cost + s.start_cost(&g);
        if tot < best_total {
            best_total = tot;
            best = Some((b, eng, g, s));
        }
    }
    let (best_base, eng, graph, sol) = best.unwrap();
    let report = validate_policy_concrete(dataset, &pool, spec, &eng, &graph, &sol, &best_base, rollouts, 1337);

    if as_json {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    let unit = &prices.unit;
    println!("=== Concrete-Item Simulator Validation ({} rollouts) ===", report.rollouts);
    println!("Base: {} (ilvl {}) | Entry: '{}'", pool.base.name, pool.ilvl, best_base.name);
    println!("Completed: {}/{} | Bellman residual: {:.2e}", report.completed, report.rollouts, sol.bellman_residual);
    println!(
        "MDP Craft EV (V*):     {:.2}{unit} ({})",
        report.mdp_expected_cost,
        prices.format_multi_currency(report.mdp_expected_cost)
    );
    println!(
        "Concrete-Item Mean:    {:.2}{unit} ± {:.2}{unit} (95% CI) | p50={:.2}{unit}, p90={:.2}{unit}",
        report.concrete_mean_cost,
        1.96 * report.concrete_std_err,
        report.concrete_p50,
        report.concrete_p90
    );
    println!(
        "Abstraction Delta:     {:+.2}{unit} ({:+.2}%) | Fallbacks: {}",
        report.abs_diff, report.rel_diff_pct, report.unsupported_action_fallbacks
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn cmd_dump_rollouts(
    dataset: &RepoeDataset,
    spec: &CraftSpec,
    spec_id: &str,
    prices: &PriceTable,
    out_dir: &std::path::Path,
    rollouts: usize,
    seed: u64,
    as_json: bool,
) -> Result<()> {
    let pool = ModPool::build(dataset, spec)?;
    let track_w = spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
    let track_h = spec.game == GameMode::Poe2
        && (spec.has_method(CraftingMethod::HomogenisingExalt)
            || spec.has_method(CraftingMethod::HomogenisingCoronation));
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

    let mut best = None;
    let mut best_total = f64::INFINITY;
    for b in bases {
        let start = pool.state_from_buy_in_base(&b, spec, track_w, track_h)?;
        let eng = ActionEngine::new(dataset, &pool, spec, prices.clone(), start, b.cost);
        let g = MdpGraph::build(&pool, &eng, start);
        let s = solve_policy_iteration(&g)?;
        let tot = b.cost + s.start_cost(&g);
        if tot < best_total {
            best_total = tot;
            best = Some((b, eng, g, s));
        }
    }
    let (best_base, eng, graph, sol) = best.unwrap();
    let summary = dump_concrete_rollouts(
        dataset, &pool, spec, spec_id, &eng, &graph, &sol, &best_base, rollouts, seed, out_dir,
    )?;
    if as_json {
        println!("{}", serde_json::to_string_pretty(&summary)?);
    } else {
        println!(
            "Dumped {} completed episodes ({} step rows, {} mod rows) -> {} | MDP V*={:.2}d, Concrete Mean={:.2}d, Mean Residual dV={:+.2}d",
            summary.completed_episodes,
            summary.step_rows,
            summary.mod_rows,
            out_dir.display(),
            summary.mdp_expected_cost,
            summary.concrete_mean_cost,
            summary.mean_residual_dv,
        );
    }
    Ok(())
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.chars().count() <= max_len {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max_len.saturating_sub(1)).collect();
        out.push('…');
        out
    }
}
