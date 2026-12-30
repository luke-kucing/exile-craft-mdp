use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use rand::rngs::SmallRng;
use rand::SeedableRng;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::data::repoe::{AffixSide, ExchangeRates, ModStat, PriceTable, RepoeDataset};
use crate::data::spec::{
    AtLeastGroup, BuyInBase, CraftSpec, CraftingMethod, GameMode, GoalSpec, ItemRarity, RiskSpec,
    TargetClause,
};
use crate::data::sync::{PriceSource, load_or_fetch_live_prices};
use crate::engine::actions::ActionEngine;
use crate::engine::clipboard::{
    NextActionAdvice, abstract_concrete_item, advise_exact_next_action, parse_clipboard_item,
};
use crate::engine::mod_pool::{ANCIENT_BONE_ILVL_FLOOR, ModPool};
use crate::engine::state::{
    ConcreteItem, ConcreteMod, CraftState, CraftedSlot, DesecratedSlot, LOCK_PREFIXES,
    LOCK_SUFFIXES,
};
use crate::solver::analytics::{ActionUsage, analyze_policy};
use crate::solver::graph::{IndexedTransition, MdpGraph};
use crate::solver::lao_star::solve_lao_star;
use crate::solver::late_refinement::{LateRefinementConfig, solve_late_refinement};
use crate::solver::policy_iteration::{PolicySolution, solve_policy_iteration};
use crate::solver::profiler::{PolicyProfile, profile_budget_policy, profile_stationary_policy};
use crate::solver::risk::{solve_budget_survival, solve_risk_averse};
use crate::solver::validator::{
    apply_concrete_action, build_concrete_base_item, remove_one_concrete_mod,
    sample_reveal_3_concrete,
};

/// Active price table + provenance metadata (live poe.ninja vs static fallback).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PriceSnapshot {
    pub unit: String,
    pub source_label: String,
    pub exchange_rates: Option<ExchangeRates>,
    pub chaos_per_div: Option<f64>,
    pub exalt_per_div: Option<f64>,
    pub prices: BTreeMap<String, f64>,
    pub fallback_keys: Vec<String>,
}

/// Discovered craft spec preset from `examples/*.toml`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PresetSummary {
    pub id: String,
    pub filename: String,
    pub title: String,
    pub game: GameMode,
    pub base_item: String,
    pub ilvl: u32,
    pub repoe_dir: String,
    pub suggested_sell_price: f64,
    pub spec: CraftSpec,
}

/// Discovered RePoE base item for the Visual Craft Planner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaseItemCatalogEntry {
    pub name: String,
    pub item_class: String,
    pub tags: Vec<String>,
    pub repoe_dir: String,
    pub essences: Vec<String>,
    #[serde(default)]
    pub req_level: u32,
    #[serde(default)]
    pub base_stats_summary: String,
    #[serde(default)]
    pub implicits: Vec<String>,
    #[serde(default)]
    pub base_power_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModTierInfo {
    pub id: String,
    pub name: String,
    pub tier: u32,
    pub required_level: u32,
    pub weight: u32,
    pub stats: Vec<ModStat>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModGroupInfo {
    pub group: String,
    pub side: AffixSide,
    pub is_desecrated: bool,
    pub is_bloodforged: bool,
    pub is_essence_only: bool,
    pub tags: Vec<String>,
    pub total_weight: u32,
    pub tiers: Vec<ModTierInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaseModsResponse {
    pub base_item: String,
    pub item_class: String,
    pub ilvl: u32,
    pub tags: Vec<String>,
    pub essences: Vec<String>,
    pub groups: Vec<ModGroupInfo>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SolveRequest {
    pub spec: CraftSpec,
    pub repoe_dir: Option<String>,
    pub budget: Option<f64>,
    #[serde(default = "default_playbook_rows")]
    pub max_policy_rows: usize,
    #[serde(default)]
    pub include_analytics: bool,
    #[serde(default)]
    pub max_states_override: Option<usize>,
    #[serde(default)]
    pub solver_mode: Option<String>,
}

fn default_playbook_rows() -> usize {
    24
}

fn default_solver_engine() -> String {
    "bfs".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuyInEntrySummary {
    pub name: String,
    pub buy_cost: f64,
    pub craft_ev: f64,
    pub total_ev: f64,
    pub total_ev_formatted: String,
    pub states: usize,
    pub edges: usize,
    #[serde(default)]
    pub state_capped: bool,
    #[serde(default = "default_solver_engine")]
    pub solver_engine: String,
    #[serde(default)]
    pub expanded_states: usize,
    #[serde(default)]
    pub envelope_states: Option<usize>,
    pub first_action: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StateModTag {
    pub group: String,
    pub side: AffixSide,
    pub tier_max: u32,
    #[serde(default)]
    pub fractured: bool,
    #[serde(default)]
    pub desecrated: bool,
    #[serde(default)]
    pub crafted: bool,
    #[serde(default)]
    pub blocked: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlaybookRow {
    pub milestone_hits: usize,
    pub state_label: String,
    #[serde(default)]
    pub is_start: bool,
    #[serde(default)]
    pub rarity: String,
    #[serde(default)]
    pub filled_p: u8,
    #[serde(default)]
    pub max_p: u8,
    #[serde(default)]
    pub filled_s: u8,
    #[serde(default)]
    pub max_s: u8,
    #[serde(default)]
    pub mod_tags: Vec<StateModTag>,
    #[serde(default)]
    pub status_flags: Vec<String>,
    pub remaining_ev: f64,
    pub remaining_ev_formatted: String,
    pub action_name: String,
    pub action_cost: f64,
    pub note: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MilestoneSpendRow {
    pub hits: usize,
    pub total_targets: usize,
    pub expected_visits: f64,
    pub expected_spend: f64,
    pub share_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SideCompletionAnalysis {
    pub finish_prefixes_ev: f64,
    pub finish_suffixes_ev: f64,
    pub harder_side: String,
    pub difficulty_ratio: f64,
    pub recommended_buy_side: String,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlipOpportunityRow {
    pub state_label: String,
    pub hits: usize,
    #[serde(default)]
    pub total_targets: usize,
    #[serde(default)]
    pub category_badge: String,
    #[serde(default)]
    pub filled_p: u8,
    #[serde(default)]
    pub max_p: u8,
    #[serde(default)]
    pub filled_s: u8,
    #[serde(default)]
    pub max_s: u8,
    #[serde(default)]
    pub mod_tags: Vec<StateModTag>,
    #[serde(default)]
    pub status_flags: Vec<String>,
    pub has_fractured_target: bool,
    pub remaining_craft_ev: f64,
    pub remaining_craft_ev_formatted: String,
    pub max_buy_price_at_breakeven: f64,
    pub best_first_action: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct SolveResponse {
    pub game: GameMode,
    pub base_item: String,
    pub item_class: String,
    pub ilvl: u32,
    pub goal: String,
    pub unit: String,
    pub exchange_rates: Option<ExchangeRates>,
    pub solve_ms: f64,
    pub warnings: Vec<String>,
    pub entries: Vec<BuyInEntrySummary>,
    pub optimal_entry: String,
    pub optimal_buy_cost: f64,
    pub optimal_craft_ev: f64,
    pub optimal_total_ev: f64,
    pub optimal_total_ev_formatted: String,
    pub risk_neutral: PolicyProfile,
    pub risk_averse: PolicyProfile,
    pub budget: Option<f64>,
    pub budget_safe: Option<PolicyProfile>,
    pub budget_dp_survival_prob: Option<f64>,
    pub playbook: Vec<PlaybookRow>,
    pub shopping_list: Vec<ActionUsage>,
    pub cost_by_milestone: Vec<MilestoneSpendRow>,
    pub expected_steps: Option<f64>,
    pub side_analysis: Option<SideCompletionAnalysis>,
    pub flip_opportunities: Vec<FlipOpportunityRow>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pruned_methods: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NextRequest {
    pub spec: CraftSpec,
    pub repoe_dir: Option<String>,
    pub item_text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct NextResponse {
    pub unit: String,
    pub exchange_rates: Option<ExchangeRates>,
    pub item: ConcreteItem,
    pub abstract_state: CraftState,
    pub abstract_state_label: String,
    pub abstract_policy_value: f64,
    pub abstract_policy_value_formatted: String,
    pub solve_ms: f64,
    pub cache_hit: bool,
    pub warnings: Vec<String>,
    pub advice: Vec<NextActionAdvice>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct InspectClipboardRequest {
    pub item_text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct InspectClipboardResponse {
    pub base_item: String,
    pub item_class: String,
    pub ilvl: u32,
    pub is_tablet: bool,
    pub repoe_dir: String,
    pub item: ConcreteItem,
    pub default_spec: CraftSpec,
    pub mod_groups: Vec<ModGroupInfo>,
    pub matching_preset_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfitScanTarget {
    pub preset_id: String,
    pub sell_price: f64,
    #[serde(default)]
    pub budget: Option<f64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProfitScanRequest {
    #[serde(default)]
    pub targets: Vec<ProfitScanTarget>,
    #[serde(default = "default_scan_max_states")]
    pub max_states: usize,
}

fn default_scan_max_states() -> usize {
    12_000
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfitScanRow {
    pub preset_id: String,
    pub title: String,
    pub base_item: String,
    pub ilvl: u32,
    pub goal: String,
    pub optimal_entry: String,
    pub buy_cost: f64,
    pub craft_ev: f64,
    pub total_ev: f64,
    pub total_ev_formatted: String,
    pub sell_price: f64,
    pub expected_profit: f64,
    pub expected_profit_formatted: String,
    pub roi_pct: f64,
    pub p50_cost: f64,
    pub p90_cost: f64,
    pub prob_within_sell_price: f64,
    pub first_action: String,
    pub solve_ms: f64,
    pub warnings: Vec<String>,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfitScanResponse {
    pub unit: String,
    pub exchange_rates: Option<ExchangeRates>,
    pub total_ms: f64,
    pub rows: Vec<ProfitScanRow>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmulateInitRequest {
    pub spec: CraftSpec,
    pub repoe_dir: Option<String>,
    #[serde(default)]
    pub buy_in_index: usize,
    #[serde(default)]
    pub item_override: Option<ConcreteItem>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmulateStepRequest {
    pub spec: CraftSpec,
    pub repoe_dir: Option<String>,
    #[serde(default)]
    pub buy_in_index: usize,
    pub item: ConcreteItem,
    pub action_name: String,
    #[serde(default = "default_true")]
    pub interactive_reveal: bool,
    #[serde(default)]
    pub reveal_pick: Option<ConcreteMod>,
    #[serde(default)]
    pub reroll_echoes: bool,
    #[serde(default)]
    pub reveal_side: Option<AffixSide>,
    #[serde(default)]
    pub reveal_floor_ilvl: Option<u32>,
    #[serde(default)]
    pub seed: Option<u64>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RevealOption {
    pub mod_data: ConcreteMod,
    pub post_remaining_ev: f64,
    pub is_goal_after: bool,
    pub is_best: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingReveal {
    pub action_name: String,
    pub side: AffixSide,
    pub can_reroll_echoes: bool,
    pub floor_ilvl: u32,
    pub options: Vec<RevealOption>,
}

#[derive(Debug, Clone, Serialize)]
pub struct EmulateResponse {
    pub unit: String,
    pub item: ConcreteItem,
    pub is_goal: bool,
    pub buy_cost: f64,
    pub action_cost: f64,
    pub summary_diff: String,
    pub pending_reveal: Option<PendingReveal>,
    pub abstract_state_label: String,
    pub remaining_ev: f64,
    pub remaining_ev_formatted: String,
    pub solve_ms: f64,
    pub cache_hit: bool,
    pub advice: Vec<NextActionAdvice>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EmulateAutoRunRequest {
    pub spec: CraftSpec,
    pub repoe_dir: Option<String>,
    #[serde(default)]
    pub buy_in_index: usize,
    pub item: ConcreteItem,
    #[serde(default = "default_auto_steps")]
    pub max_steps: usize,
    #[serde(default)]
    pub seed: Option<u64>,
}

fn default_auto_steps() -> usize {
    400
}

#[derive(Debug, Clone, Serialize)]
pub struct EmulateAutoRunResponse {
    pub unit: String,
    pub item: ConcreteItem,
    pub reached_goal: bool,
    pub steps_taken: usize,
    pub resets: usize,
    pub craft_spent: f64,
    pub remaining_ev: f64,
    pub solve_ms: f64,
    pub action_counts: BTreeMap<String, usize>,
    pub recent_log: Vec<String>,
    pub advice: Vec<NextActionAdvice>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CompileGoalRequest {
    pub prompt: String,
    #[serde(default)]
    pub current_base: Option<String>,
    #[serde(default)]
    pub ilvl: Option<u32>,
    #[serde(default)]
    pub method_mode: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CompileGoalResponse {
    pub title: String,
    pub spec: CraftSpec,
    pub repoe_dir: String,
    pub explanation: String,
    pub estimated_output: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TradeSearchRequest {
    pub base_item: String,
    #[serde(default)]
    pub ilvl: u32,
    #[serde(default)]
    pub league: Option<String>,
    #[serde(default)]
    pub mod_tags: Vec<StateModTag>,
    #[serde(default)]
    pub min_open_prefixes: u8,
    #[serde(default)]
    pub min_open_suffixes: u8,
    #[serde(default)]
    pub max_price_div: Option<f64>,
    #[serde(default = "default_true")]
    pub instant_buyout_only: bool,
    #[serde(default = "default_true")]
    pub uncorrupted_only: bool,
    #[serde(default)]
    pub spec: Option<CraftSpec>,
    #[serde(default)]
    pub repoe_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TradeListingSample {
    pub amount: f64,
    pub currency: String,
    pub corrupted: bool,
    pub uses_remaining: Option<u32>,
    pub max_uses: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RobustTradeFloor {
    pub robust_floor: Option<String>,
    pub raw_lowest: Option<String>,
    pub sample_prices: Vec<String>,
    pub price_fixer_warning: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TradeSearchResponse {
    pub url: String,
    pub query_id: String,
    pub total: usize,
    pub cheapest_price: Option<String>,
    pub raw_lowest_price: Option<String>,
    pub price_fixer_warning: Option<String>,
    pub sample_prices: Vec<String>,
    pub league: String,
    pub mapped_filters: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct WasmDatasetBundle {
    pub repoe_dir: String,
    pub base_items_json: String,
    pub mods_json: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub essences_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlay_mods_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub overlay_essences_json: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weights_json: Option<String>,
    pub prices_json: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SyncPricesRequest {
    #[serde(default = "default_game_poe2")]
    pub game: GameMode,
    #[serde(default = "default_league")]
    pub league: String,
    #[serde(default = "default_price_source")]
    pub price_source: String,
    #[serde(default)]
    pub force: bool,
}

fn default_game_poe2() -> GameMode {
    GameMode::Poe2
}
fn default_league() -> String {
    "Conquerors of Wraeclast".to_string()
}
fn default_price_source() -> String {
    "auto".to_string()
}

struct PriceState {
    table: PriceTable,
    source_label: String,
    fallback_keys: Vec<String>,
}

struct CachedPolicy {
    graph: MdpGraph,
    values: Vec<f64>,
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
    crate::solver::cancel::check_cancelled()?;
    let solution = solve_policy_iteration(&graph)?;
    let expanded_states = graph.num_states();
    let hit_state_cap = max_states.map_or(false, |cap| expanded_states >= cap);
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

/// Smart MDP solver dispatch supporting `"auto"` (default), `"late_refinement"`, `"lao_star"`, and `"bfs"`.
///
/// - `"auto"`: uses Phase 2 Price-Conditioned Late-Milestone Refinement (`solve_late_refinement`)
///   for complex (`>= 3` target clause / group) PoE2 crafts (falling back cleanly to LAO* -> BFS
///   only on `Err`), and LAO* for complex PoE1 crafts. For `<= 2` target crafts, runs exact BFS
///   first and automatically re-solves with `solve_late_refinement` (falling back to LAO*) if BFS
///   hits `max_states`, keeping whichever solution yields lower finite `start_cost`.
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

/// Thread-safe application service shared by both the local Axum web server and Tauri v2 desktop/overlay app.
pub struct CraftService {
    root_dir: PathBuf,
    datasets: RwLock<HashMap<PathBuf, Arc<RepoeDataset>>>,
    price_state: RwLock<PriceState>,
    price_version: AtomicU64,
    policy_cache: RwLock<HashMap<String, Arc<CachedPolicy>>>,
}

impl CraftService {
    pub fn new(root_dir: PathBuf) -> Result<Self> {
        let initial_prices = Self::load_initial_prices(&root_dir)?;
        Ok(Self {
            root_dir,
            datasets: RwLock::new(HashMap::new()),
            price_state: RwLock::new(initial_prices),
            price_version: AtomicU64::new(1),
            policy_cache: RwLock::new(HashMap::new()),
        })
    }

    /// Resolve workspace root automatically (handles running from repo root, `app/`, or `app/src-tauri/`).
    pub fn discover_root() -> PathBuf {
        if let Ok(env_root) = std::env::var("EXILE_CRAFT_ROOT") {
            let p = PathBuf::from(env_root);
            if p.join("data").is_dir() {
                return p;
            }
        }
        let mut candidates = Vec::new();
        if let Ok(cwd) = std::env::current_dir() {
            candidates.push(cwd.clone());
            if let Some(p) = cwd.parent() {
                candidates.push(p.to_path_buf());
                if let Some(gp) = p.parent() {
                    candidates.push(gp.to_path_buf());
                }
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            let mut cur = exe.parent().map(Path::to_path_buf);
            for _ in 0..6 {
                if let Some(dir) = cur {
                    candidates.push(dir.clone());
                    cur = dir.parent().map(Path::to_path_buf);
                }
            }
        }
        for c in candidates {
            if c.join("data").is_dir() && c.join("examples").is_dir() {
                return c;
            }
        }
        std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    fn load_initial_prices(root_dir: &Path) -> Result<PriceState> {
        let live_path = root_dir.join("data/live/prices.json");
        let fallback_path = root_dir.join("data/prices_1_0_live.json");
        let sample_path = root_dir.join("data/prices_sample.json");

        let fallback = if fallback_path.exists() {
            PriceTable::load(&fallback_path).ok()
        } else if sample_path.exists() {
            PriceTable::load(&sample_path).ok()
        } else {
            None
        };

        if live_path.exists() {
            let live = PriceTable::load(&live_path)?;
            return Ok(Self::merge_live_with_fallback(
                live,
                fallback.as_ref(),
                "poe.ninja live (cached)".to_string(),
            ));
        }

        if let Some(fb) = fallback {
            return Ok(PriceState {
                table: fb,
                source_label: "PoE2 1.0 snapshot".to_string(),
                fallback_keys: Vec::new(),
            });
        }

        Ok(PriceState {
            table: PriceTable::default(),
            source_label: "empty".to_string(),
            fallback_keys: Vec::new(),
        })
    }

    fn merge_live_with_fallback(
        mut live: PriceTable,
        fallback: Option<&PriceTable>,
        source_label: String,
    ) -> PriceState {
        let mut fallback_keys = Vec::new();
        if let Some(fb) = fallback {
            for (k, &v) in &fb.prices {
                if !live.prices.contains_key(k) {
                    live.prices.insert(k.clone(), v);
                    fallback_keys.push(k.clone());
                }
            }
        }
        PriceState {
            table: live,
            source_label,
            fallback_keys,
        }
    }

    pub fn get_prices(&self) -> PriceSnapshot {
        let st = self.price_state.read().unwrap();
        let (c_per_d, ex_per_d) = st.table.inferred_rates();
        PriceSnapshot {
            unit: st.table.unit.clone(),
            source_label: st.source_label.clone(),
            exchange_rates: st.table.exchange_rates.clone(),
            chaos_per_div: c_per_d,
            exalt_per_div: ex_per_d,
            prices: st.table.prices.clone(),
            fallback_keys: st.fallback_keys.clone(),
        }
    }

    pub fn current_price_table(&self) -> PriceTable {
        self.price_state.read().unwrap().table.clone()
    }

    pub fn update_price(&self, key: &str, value: f64) -> Result<PriceSnapshot> {
        if !value.is_finite() || value < 0.0 {
            anyhow::bail!("price must be finite and >= 0");
        }
        {
            let mut st = self.price_state.write().unwrap();
            st.table.prices.insert(key.to_string(), value);
            st.fallback_keys.retain(|k| k != key);
            if key == "chaos_orb" && value > 0.0 {
                if let Some(r) = st.table.exchange_rates.as_mut() {
                    r.chaos_per_div = Some(1.0 / value);
                }
            } else if key == "exalted_orb" && value > 0.0 {
                if let Some(r) = st.table.exchange_rates.as_mut() {
                    r.exalt_per_div = Some(1.0 / value);
                }
            }
        }
        self.price_version.fetch_add(1, Ordering::Relaxed);
        self.policy_cache.write().unwrap().clear();
        Ok(self.get_prices())
    }

    pub fn sync_live_prices(&self, req: &SyncPricesRequest) -> Result<PriceSnapshot> {
        let src = match req.price_source.to_ascii_lowercase().as_str() {
            "auto" => PriceSource::Auto,
            "poeninja" | "poe.ninja" => PriceSource::PoeNinja,
            "poe2scout" => PriceSource::Poe2Scout,
            other => anyhow::bail!("invalid price_source '{other}'"),
        };
        let cache_path = self.root_dir.join("data/live/prices.json");
        let live = load_or_fetch_live_prices(req.game, &req.league, src, &cache_path, req.force)?;
        let fallback_path = self.root_dir.join("data/prices_1_0_live.json");
        let fallback = fallback_path
            .exists()
            .then(|| PriceTable::load(&fallback_path).ok())
            .flatten();

        let label = format!("poe.ninja live ({})", req.league);
        let merged = Self::merge_live_with_fallback(live, fallback.as_ref(), label);
        {
            let mut st = self.price_state.write().unwrap();
            *st = merged;
        }
        self.price_version.fetch_add(1, Ordering::Relaxed);
        self.policy_cache.write().unwrap().clear();
        Ok(self.get_prices())
    }

    fn repoe_dirs(&self) -> Vec<PathBuf> {
        let data_dir = self.root_dir.join("data");
        let mut dirs = Vec::new();
        let live_repoe = data_dir.join("live/repoe");
        if live_repoe.is_dir()
            && live_repoe.join("base_items.json").exists()
            && live_repoe.join("mods.json").exists()
        {
            dirs.push(live_repoe);
        }
        if let Ok(entries) = fs::read_dir(&data_dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_dir() && p.join("base_items.json").exists() && p.join("mods.json").exists()
                {
                    dirs.push(p);
                }
            }
        }
        dirs.sort();
        dirs
    }

    fn rel_path(&self, abs: &Path) -> String {
        abs.strip_prefix(&self.root_dir)
            .unwrap_or(abs)
            .to_string_lossy()
            .replace('\\', "/")
    }

    pub fn load_dataset(&self, repoe_dir: &Path) -> Result<Arc<RepoeDataset>> {
        let abs = if repoe_dir.is_absolute() {
            repoe_dir.to_path_buf()
        } else {
            self.root_dir.join(repoe_dir)
        };
        if let Some(ds) = self.datasets.read().unwrap().get(&abs) {
            return Ok(Arc::clone(ds));
        }
        let loaded = Arc::new(RepoeDataset::load(&abs, None)?);
        self.datasets
            .write()
            .unwrap()
            .insert(abs, Arc::clone(&loaded));
        Ok(loaded)
    }

    /// Bundle raw RePoE JSON files + PoE2 1.0 overlays + live prices in one payload so the
    /// browser Web Worker can hydrate the client-side WASM solver in a single HTTP request.
    pub fn wasm_dataset_bundle(&self, requested_dir: Option<&str>) -> Result<WasmDatasetBundle> {
        let available = self.repoe_dirs();
        let chosen = if let Some(req_dir) = requested_dir.filter(|s| !s.trim().is_empty()) {
            let norm = req_dir.trim().replace('\\', "/");
            available
                .iter()
                .find(|p| self.rel_path(p) == norm)
                .cloned()
                .ok_or_else(|| anyhow!("unknown repoe_dir '{norm}'"))?
        } else {
            let live_dir = self.root_dir.join("data/live/repoe");
            if live_dir.is_dir()
                && live_dir.join("base_items.json").exists()
                && live_dir.join("mods.json").exists()
            {
                live_dir
            } else {
                available
                    .into_iter()
                    .next()
                    .ok_or_else(|| anyhow!("no RePoE dataset found under data/"))?
            }
        };

        let base_items_json = fs::read_to_string(chosen.join("base_items.json"))
            .with_context(|| format!("failed to read {}/base_items.json", chosen.display()))?;
        let mods_json = fs::read_to_string(chosen.join("mods.json"))
            .with_context(|| format!("failed to read {}/mods.json", chosen.display()))?;
        let essences_path = chosen.join("essences.json");
        let essences_json = if essences_path.exists() {
            Some(
                fs::read_to_string(&essences_path)
                    .with_context(|| format!("failed to read {}", essences_path.display()))?,
            )
        } else {
            None
        };

        let overlays_dir = self.root_dir.join("data/overlays");
        let overlay_mods_json = fs::read_to_string(overlays_dir.join("poe2_1_0_overlay_mods.json")).ok();
        let overlay_essences_json =
            fs::read_to_string(overlays_dir.join("poe2_1_0_overlay_essences.json")).ok();

        // Include community weight overlay only when this dataset has placeholder weights.
        let ds = self.load_dataset(&chosen)?;
        let weights_json = if ds.has_placeholder_weights() {
            fs::read_to_string(overlays_dir.join("poe2_1_0_weights.json")).ok()
        } else {
            None
        };

        let prices = self.current_price_table();
        let prices_json =
            serde_json::to_string(&prices).context("failed to serialize live prices")?;

        Ok(WasmDatasetBundle {
            repoe_dir: self.rel_path(&chosen),
            base_items_json,
            mods_json,
            essences_json,
            overlay_mods_json,
            overlay_essences_json,
            weights_json,
            prices_json,
        })
    }

    /// Resolve the right RePoE directory for a given base item name (or explicit `repoe_dir`).
    pub fn resolve_dataset_for_base(
        &self,
        base_item: &str,
        explicit_dir: Option<&str>,
    ) -> Result<(String, Arc<RepoeDataset>)> {
        if let Some(dir) = explicit_dir {
            if !dir.trim().is_empty() {
                let ds = self.load_dataset(Path::new(dir))?;
                if ds.find_base(base_item).is_ok() {
                    return Ok((dir.to_string(), ds));
                }
            }
        }
        let mut best: Option<(String, Arc<RepoeDataset>, usize)> = None;
        for dir in self.repoe_dirs() {
            if let Ok(ds) = self.load_dataset(&dir) {
                if ds.find_base(base_item).is_ok() {
                    // Prefer dedicated / richer dataset (more mods) over `repoe_sample`.
                    let score = ds.raw_mods.len()
                        + if dir.file_name().and_then(|n| n.to_str()) == Some("repoe_sample") {
                            0
                        } else {
                            10_000
                        };
                    if best.as_ref().map_or(true, |b| score > b.2) {
                        best = Some((self.rel_path(&dir), ds, score));
                    }
                }
            }
        }
        best.map(|(rel, ds, _)| (rel, ds)).ok_or_else(|| {
            anyhow!("could not find base item '{base_item}' in any data/repoe_* directory")
        })
    }

    /// Resolve the richest RePoE directory that contains `spec.base_item` AND can build `ModPool`
    /// for all target clauses in `spec` (so full-RePoE specs use `data/live/repoe` while legacy
    /// sample-group specs cleanly fall back to their matching `data/repoe_*` folder).
    pub fn resolve_dataset_for_spec(
        &self,
        spec: &CraftSpec,
        explicit_dir: Option<&str>,
    ) -> Result<(String, Arc<RepoeDataset>)> {
        if let Some(dir) = explicit_dir {
            if !dir.trim().is_empty() {
                if let Ok(ds) = self.load_dataset(Path::new(dir)) {
                    if ds.find_base(&spec.base_item).is_ok() && ModPool::build(&ds, spec).is_ok() {
                        return Ok((dir.to_string(), ds));
                    }
                }
            }
        }
        let mut best: Option<(String, Arc<RepoeDataset>, usize)> = None;
        for dir in self.repoe_dirs() {
            if let Ok(ds) = self.load_dataset(&dir) {
                if ds.find_base(&spec.base_item).is_ok() && ModPool::build(&ds, spec).is_ok() {
                    let score = ds.raw_mods.len()
                        + if dir.file_name().and_then(|n| n.to_str()) == Some("repoe_sample") {
                            0
                        } else {
                            10_000
                        };
                    if best.as_ref().map_or(true, |b| score > b.2) {
                        best = Some((self.rel_path(&dir), ds, score));
                    }
                }
            }
        }
        if let Some((rel, ds, _)) = best {
            return Ok((rel, ds));
        }
        self.resolve_dataset_for_base(&spec.base_item, explicit_dir)
    }

    pub fn list_presets(&self) -> Result<Vec<PresetSummary>> {
        let examples_dir = self.root_dir.join("examples");
        let mut files: Vec<PathBuf> = fs::read_dir(&examples_dir)
            .with_context(|| format!("failed to read {}", examples_dir.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("toml"))
            .collect();
        files.sort();

        let mut out = Vec::new();
        for path in files {
            let Ok(spec) = CraftSpec::load(&path) else {
                continue;
            };
            let Ok((repoe_dir, ds)) = self.resolve_dataset_for_spec(&spec, None) else {
                continue;
            };
            if ModPool::build(&ds, &spec).is_err() {
                continue;
            }
            let filename = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_string();
            let id = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_string();
            let title = prettify_preset_id(&id);
            let suggested_sell_price = default_sell_price_for_preset(&id, &spec);
            out.push(PresetSummary {
                id,
                filename,
                title,
                game: spec.game,
                base_item: spec.base_item.clone(),
                ilvl: spec.ilvl,
                repoe_dir,
                suggested_sell_price,
                spec,
            });
        }
        Ok(out)
    }

    pub fn list_bases(&self) -> Result<Vec<BaseItemCatalogEntry>> {
        let mut by_name: BTreeMap<String, (usize, BaseItemCatalogEntry)> = BTreeMap::new();
        for dir in self.repoe_dirs() {
            let Ok(ds) = self.load_dataset(&dir) else {
                continue;
            };
            let rel = self.rel_path(&dir);
            let mut essences: Vec<String> = ds.essences.values().map(|e| e.name.clone()).collect();
            essences.sort();
            essences.dedup();
            let richness = ds.raw_mods.len()
                + if dir.file_name().and_then(|n| n.to_str()) == Some("repoe_sample") {
                    0
                } else {
                    10_000
                };
            for base in ds.base_items.values() {
                if base.name.trim().is_empty() {
                    continue;
                }
                let craftable_class = matches!(
                    base.item_class.as_str(),
                    "Amulet"
                        | "Belt"
                        | "Body Armour"
                        | "Boots"
                        | "Bow"
                        | "Buckler"
                        | "Claw"
                        | "CrestShield"
                        | "Crossbow"
                        | "Dagger"
                        | "Flail"
                        | "Focus"
                        | "Gloves"
                        | "Helmet"
                        | "Jewel"
                        | "LifeFlask"
                        | "ManaFlask"
                        | "One Hand Axe"
                        | "One Hand Mace"
                        | "One Hand Sword"
                        | "Quiver"
                        | "Ring"
                        | "Sceptre"
                        | "Shield"
                        | "Spear"
                        | "Staff"
                        | "Talisman"
                        | "Targe"
                        | "TowerAugmentation"
                        | "TowerShield"
                        | "Trap"
                        | "TrapTool"
                        | "Two Hand Axe"
                        | "Two Hand Mace"
                        | "Two Hand Sword"
                        | "UtilityFlask"
                        | "Wand"
                        | "Warstaff"
                );
                if !craftable_class {
                    continue;
                }
                if base.release_state.as_deref() == Some("unreleased") {
                    continue;
                }
                let (req_level, base_stats_summary, implicits, base_power_score) =
                    describe_base_stats_and_implicits(base, &ds);
                let entry = BaseItemCatalogEntry {
                    name: base.name.clone(),
                    item_class: base.item_class.clone(),
                    tags: base.tags.clone(),
                    repoe_dir: rel.clone(),
                    essences: essences.clone(),
                    req_level,
                    base_stats_summary,
                    implicits,
                    base_power_score,
                };
                if by_name
                    .get(&base.name)
                    .map_or(true, |(prev_r, _)| richness > *prev_r)
                {
                    by_name.insert(base.name.clone(), (richness, entry));
                }
            }
        }
        Ok(by_name.into_values().map(|(_, e)| e).collect())
    }

    pub fn inspect_base_mods(
        &self,
        base_item: &str,
        ilvl: u32,
        repoe_dir: Option<&str>,
    ) -> Result<BaseModsResponse> {
        let (_resolved_dir, ds) = self.resolve_dataset_for_base(base_item, repoe_dir)?;
        let base = ds.find_base(base_item)?;
        let mods = ds.mods_for_base(base, ilvl, true);

        let mut grouped: BTreeMap<(AffixSide, String), Vec<_>> = BTreeMap::new();
        for m in mods {
            grouped
                .entry((m.side, m.primary_group.clone()))
                .or_default()
                .push(m);
        }

        let mut groups = Vec::with_capacity(grouped.len());
        for ((side, group), mut defs) in grouped {
            defs.sort_by_key(|d| d.tier);
            let is_desecrated = defs.iter().all(|d| d.is_desecrated);
            let is_bloodforged = defs.iter().all(|d| d.is_bloodforged);
            let is_essence_only = defs.iter().all(|d| d.is_essence_only);
            let total_weight: u32 = defs.iter().map(|d| d.weight).sum();
            let mut tag_set = HashSet::new();
            let mut tags = Vec::new();
            for d in &defs {
                for t in &d.tags {
                    if tag_set.insert(t.clone()) {
                        tags.push(t.clone());
                    }
                }
            }
            let tiers = defs
                .into_iter()
                .map(|d| ModTierInfo {
                    id: d.id,
                    name: d.name,
                    tier: d.tier,
                    required_level: d.required_level,
                    weight: d.weight,
                    stats: d.stats,
                })
                .collect();
            groups.push(ModGroupInfo {
                group,
                side,
                is_desecrated,
                is_bloodforged,
                is_essence_only,
                tags,
                total_weight,
                tiers,
            });
        }

        // Put special/interesting mods and high-signal groups in readable order: Prefix then Suffix, alpha.
        groups.sort_by(|a, b| a.side.cmp(&b.side).then_with(|| a.group.cmp(&b.group)));

        let mut essences: Vec<String> = ds
            .essences
            .values()
            .filter(|e| {
                e.mods.contains_key(&base.item_class)
                    || e.mods.contains_key("default")
                    || e.mods.is_empty()
            })
            .map(|e| e.name.clone())
            .collect();
        essences.sort();
        essences.dedup();

        Ok(BaseModsResponse {
            base_item: base.name.clone(),
            item_class: base.item_class.clone(),
            ilvl,
            tags: base.tags.clone(),
            essences,
            groups,
        })
    }

    pub fn solve(&self, req: &SolveRequest) -> Result<SolveResponse> {
        let t0 = Instant::now();
        req.spec.validate()?;
        let mut spec = req.spec.clone();
        if let Some(cap) = req.max_states_override {
            spec.risk.max_states = Some(cap);
        } else if spec.risk.max_states.is_none() {
            // Interactive UI safety rail so complex specs never hang the UI.
            spec.risk.max_states = Some(25_000);
        }

        let (_dir, dataset) =
            self.resolve_dataset_for_spec(&spec, req.repoe_dir.as_deref())?;
        let prices = self.current_price_table();
        let pool = ModPool::build(&dataset, &spec)?;
        let mut pruned_methods = prune_irrelevant_methods(&mut spec, &pool, &dataset);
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
        let cancel_token = crate::solver::cancel::current_token();
        let mut evaluated: Vec<BaseResult> = bases
            .into_par_iter()
            .map(|b| -> Result<BaseResult> {
                let _cancel_guard = crate::solver::cancel::CancelGuard::enter(cancel_token.clone());
                crate::solver::cancel::check_cancelled()?;
                let start_state = pool.state_from_buy_in_base(&b, &spec, track_w, track_h)?;
                let engine =
                    ActionEngine::new(&dataset, &pool, &spec, prices.clone(), start_state, b.cost);
                let solved = solve_mdp_with_mode(
                    &dataset,
                    &pool,
                    &engine,
                    start_state,
                    spec.risk.max_states,
                    solver_mode,
                )?;
                let total_expected = b.cost + solved.solution.start_cost(&solved.graph);
                Ok(BaseResult {
                    base: b,
                    engine,
                    solved,
                    total_expected,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        evaluated.sort_by(|a, b| a.total_expected.total_cmp(&b.total_expected));
        let best = &evaluated[0];
        for dim in &best.solved.pruned_dimensions {
            if !pruned_methods.contains(dim) {
                pruned_methods.push(dim.clone());
            }
        }
        let warnings = best.engine.price_warnings(&pool);

        let budget = req.budget.or(spec.risk.budget);
        let rollouts = spec.risk.monte_carlo_rollouts.min(10_000);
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

        let playbook = extract_playbook(
            &best.solved.graph,
            &best.solved.solution.policy,
            &best.solved.solution.values,
            &pool,
            &prices,
            req.max_policy_rows,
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

        Ok(SolveResponse {
            game: spec.game,
            base_item: pool.base.name.clone(),
            item_class: pool.base.item_class.clone(),
            ilvl: pool.ilvl,
            goal: pool.goal.describe_goal(&spec.goal),
            unit,
            exchange_rates: prices.exchange_rates.clone(),
            solve_ms: t0.elapsed().as_secs_f64() * 1000.0,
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

    pub fn advise_next(&self, req: &NextRequest) -> Result<NextResponse> {
        let t0 = Instant::now();
        let mut spec = req.spec.clone();
        if spec.risk.max_states.is_none() {
            spec.risk.max_states = Some(25_000);
        }
        let (resolved_dir, dataset) =
            self.resolve_dataset_for_spec(&spec, req.repoe_dir.as_deref())?;
        let prices = self.current_price_table();
        let pool = ModPool::build(&dataset, &spec)?;
        let _ = prune_irrelevant_methods(&mut spec, &pool, &dataset);

        let track_w =
            spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        let item = parse_clipboard_item(&req.item_text, &pool)?;
        let abs_state = abstract_concrete_item(&item, &pool, track_w, track_h);

        let default_base = spec.buy_in_bases.first().cloned().unwrap_or(BuyInBase {
            name: pool.base.name.clone(),
            cost: 0.05,
            rarity: None,
            initial_mods: Vec::new(),
        });
        let restart_state = pool.state_from_buy_in_base(&default_base, &spec, track_w, track_h)?;
        let engine = ActionEngine::new(
            &dataset,
            &pool,
            &spec,
            prices.clone(),
            restart_state,
            default_base.cost,
        );

        let warnings = engine.price_warnings(&pool);
        // 1. Check sub-10ms MDP value-vector cache: first the full-craft graph from `restart_state`,
        //    then a state-specific cached graph (for unreachable/exotic fractured states).
        let (cached_pol, cache_hit) = self.get_or_solve_cached_policy(
            &dataset,
            &spec,
            &resolved_dir,
            &pool,
            &engine,
            restart_state,
            abs_state,
        )?;

        let advice = advise_exact_next_action(
            &item,
            &pool,
            &engine,
            &cached_pol.graph,
            &cached_pol.values,
        );
        let abs_val = cached_pol
            .graph
            .state_to_id
            .get(&abs_state)
            .map(|&id| cached_pol.values[id])
            .unwrap_or(0.0);

        Ok(NextResponse {
            unit: prices.unit.clone(),
            exchange_rates: prices.exchange_rates.clone(),
            abstract_state: abs_state,
            abstract_state_label: abs_state.describe_with_cap(
                &pool.goal.targets,
                pool.max_prefixes,
                pool.max_suffixes,
            ),
            abstract_policy_value: abs_val,
            abstract_policy_value_formatted: prices.format_multi_currency(abs_val),
            solve_ms: t0.elapsed().as_secs_f64() * 1000.0,
            cache_hit,
            warnings,
            item,
            advice,
        })
    }

    /// Auto-detect base item, ilvl, mods, eligible target groups, and a ready-to-customize
    /// `CraftSpec` directly from raw PoE1/PoE2 `Ctrl+C` clipboard text (no preset required!).
    pub fn inspect_clipboard_item(&self, item_text: &str) -> Result<InspectClipboardResponse> {
        let trimmed = item_text.trim();
        if trimmed.is_empty() {
            return Err(anyhow!("clipboard text is empty"));
        }

        // Extract header lines (first section before `--------`) and Item Level.
        let mut header_lines: Vec<String> = Vec::new();
        let mut in_header = true;
        let mut ilvl: u32 = 82;
        for raw in trimmed.lines() {
            let line = raw.trim();
            if line.is_empty() {
                continue;
            }
            if line.chars().all(|c| c == '-') && line.len() >= 4 {
                in_header = false;
                continue;
            }
            if let Some(rest) = line.strip_prefix("Item Level:") {
                if let Ok(parsed) = rest.trim().parse::<u32>() {
                    ilvl = parsed.clamp(1, 100);
                }
            }
            if in_header
                && !line.starts_with("Item Class:")
                && !line.to_ascii_lowercase().starts_with("rarity:")
            {
                header_lines.push(line.to_string());
            }
        }

        if header_lines.is_empty() {
            return Err(anyhow!(
                "could not find an item base name in clipboard text — copy an item with Ctrl+C in PoE2"
            ));
        }

        // Match header lines against all known RePoE base items (prefer exact match on richest dataset).
        let mut best_match: Option<(usize, String, String, Vec<String>, String, Arc<RepoeDataset>)> =
            None;
        for dir in self.repoe_dirs() {
            let Ok(ds) = self.load_dataset(&dir) else {
                continue;
            };
            let rel = self.rel_path(&dir);
            let richness = ds.raw_mods.len();
            for base in ds.base_items.values() {
                let b_lower = base.name.to_ascii_lowercase();
                if b_lower.len() < 3 {
                    continue;
                }
                let core_lower = b_lower
                    .split('(')
                    .next()
                    .unwrap_or(&b_lower)
                    .trim()
                    .to_string();
                let mut match_score = 0usize;
                for hl in &header_lines {
                    let h_lower = hl.to_ascii_lowercase();
                    if h_lower == b_lower {
                        match_score = match_score.max(10_000 + b_lower.len() * 10);
                    } else if h_lower == core_lower {
                        match_score = match_score.max(8_000 + core_lower.len() * 10);
                    } else if h_lower.contains(&b_lower) {
                        match_score = match_score.max(4_000 + b_lower.len() * 10);
                    } else if core_lower.len() >= 5 && h_lower.contains(&core_lower) {
                        match_score = match_score.max(2_000 + core_lower.len() * 10);
                    }
                }
                if match_score == 0 {
                    continue;
                }
                // Slightly prefer rich live dataset over tiny hand-cut samples unless exact variant matches.
                let total_score = match_score * 100 + (richness.min(25_000) / 100);
                if best_match.as_ref().is_none_or(|b| total_score > b.0) {
                    best_match = Some((
                        total_score,
                        base.name.clone(),
                        base.item_class.clone(),
                        base.tags.clone(),
                        rel.clone(),
                        Arc::clone(&ds),
                    ));
                }
            }
        }

        let Some((_, base_item, item_class, base_tags, repoe_dir, dataset)) = best_match else {
            return Err(anyhow!(
                "unrecognized PoE2 base item ({}) — make sure you copied a craftable gear/jewellery/tablet item",
                header_lines.join(" / ")
            ));
        };

        let is_tablet = base_item.to_ascii_lowercase().contains("tablet")
            || item_class == "TowerAugmentation"
            || base_tags.iter().any(|t| t == "tower_augment");
        let is_jewellery = base_tags.iter().any(|t| t == "ring" || t == "amulet");

        let enabled_methods = if is_tablet {
            vec![
                CraftingMethod::TransmuteAugment,
                CraftingMethod::Regal,
                CraftingMethod::Alchemy,
                CraftingMethod::NormalExalt,
                CraftingMethod::NormalChaos,
                CraftingMethod::Annul,
                CraftingMethod::SinistralDextralOmens,
                CraftingMethod::RestartFromBase,
            ]
        } else {
            let mut m = vec![
                CraftingMethod::TransmuteAugment,
                CraftingMethod::GreaterTransmuteAugment,
                CraftingMethod::Regal,
                CraftingMethod::GreaterRegal,
                CraftingMethod::Alchemy,
                CraftingMethod::NormalExalt,
                CraftingMethod::GreaterExalt,
                CraftingMethod::PerfectExalt,
                CraftingMethod::GreaterExaltationOmen,
                CraftingMethod::SinistralDextralOmens,
                CraftingMethod::NormalChaos,
                CraftingMethod::GreaterChaos,
                CraftingMethod::Annul,
                CraftingMethod::Desecration,
                CraftingMethod::OmenOfAbyssalEchoes,
                CraftingMethod::OmenOfLight,
                CraftingMethod::Essence,
                CraftingMethod::RestartFromBase,
            ];
            if is_jewellery {
                m.push(CraftingMethod::CatalysingExaltation);
            }
            m
        };

        let mut default_spec = CraftSpec {
            game: GameMode::Poe2,
            base_item: base_item.clone(),
            ilvl,
            enabled_methods,
            essences: Vec::new(),
            recombinator_donors: Vec::new(),
            salvage_rules: Vec::new(),
            buy_in_bases: vec![BuyInBase {
                name: format!("Clean {base_item} (ilvl {ilvl})"),
                cost: if is_tablet { 0.05 } else { 0.15 },
                rarity: Some(ItemRarity::Normal),
                initial_mods: Vec::new(),
            }],
            goal: crate::data::spec::GoalSpec {
                min_open_prefixes: 0,
                min_open_suffixes: 0,
                all_of: Vec::new(),
                at_least_groups: Vec::new(),
            },
            risk: crate::data::spec::RiskSpec {
                budget: Some(15.0),
                budget_buckets: 100,
                risk_aversion_lambda: 0.05,
                monte_carlo_rollouts: 6_000,
                weight_sensitivity_pct: 15.0,
                weight_sensitivity_trials: 0,
                max_states: Some(8_000),
                tablet_3_to_1_recycle: is_tablet,
            },
            allow_legacy_methods: false,
        };

        // Parse concrete mods on the pasted item using an empty-goal pool for this exact base.
        let pool = ModPool::build(&dataset, &default_spec)?;
        let item = parse_clipboard_item(trimmed, &pool)?;
        let base_mods = self.inspect_base_mods(&base_item, ilvl, Some(&repoe_dir))?;

        // Pre-seed starter targets from the item's best existing mods (fractured or <= T2, up to 2)
        // so the user can either keep/add mods in 1 click or replace via Quick Goal.
        let mut seen_groups = std::collections::HashSet::new();
        let mut candidate_mods: Vec<_> = item.mods.iter().collect();
        candidate_mods.sort_by_key(|m| (!m.fractured, m.tier));
        for m in candidate_mods {
            if default_spec.goal.all_of.len() >= 2 {
                break;
            }
            if (m.fractured || m.tier <= 2) && seen_groups.insert(m.primary_group.clone()) {
                default_spec.goal.all_of.push(crate::data::spec::TargetClause {
                    group: m.primary_group.clone(),
                    side: Some(m.side),
                    tier_max: m.tier.clamp(1, 2),
                    min_required_level: None,
                });
            }
        }

        // Fast-scan example TOMLs for optional matching preset IDs (no ModPool builds).
        let base_low = base_item.to_ascii_lowercase();
        let mut matching_preset_ids = Vec::new();
        if let Ok(entries) = std::fs::read_dir(self.root_dir.join("examples")) {
            for ent in entries.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) != Some("toml") {
                    continue;
                }
                if let Ok(sp) = CraftSpec::load(&p) {
                    let sp_base = sp.base_item.split('(').next().unwrap_or(&sp.base_item).trim().to_ascii_lowercase();
                    if !sp_base.is_empty() && (sp_base.contains(&base_low) || base_low.contains(&sp_base)) {
                        if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                            matching_preset_ids.push(stem.to_string());
                        }
                    }
                }
            }
        }
        matching_preset_ids.sort();

        Ok(InspectClipboardResponse {
            base_item,
            item_class,
            ilvl,
            is_tablet,
            repoe_dir,
            item,
            default_spec,
            mod_groups: base_mods.groups,
            matching_preset_ids,
        })
    }

    pub fn profit_scan(&self, req: &ProfitScanRequest) -> Result<ProfitScanResponse> {
        let t0 = Instant::now();
        let (preset_map, targets): (HashMap<String, PresetSummary>, Vec<ProfitScanTarget>) =
            if req.targets.is_empty() {
                let presets = self.list_presets()?;
                let map = presets
                    .iter()
                    .cloned()
                    .map(|p| (p.id.clone(), p))
                    .collect();
                let tgts = presets
                    .iter()
                    .filter(|p| p.game == GameMode::Poe2)
                    .map(|p| ProfitScanTarget {
                        preset_id: p.id.clone(),
                        sell_price: p.suggested_sell_price,
                        budget: p.spec.risk.budget,
                    })
                    .collect();
                (map, tgts)
            } else {
                // Fast path: load ONLY the requested preset TOML(s) instead of parsing all 28 presets!
                let examples_dir = self.root_dir.join("examples");
                let mut map = HashMap::new();
                for t in &req.targets {
                    if map.contains_key(&t.preset_id) {
                        continue;
                    }
                    let path = examples_dir.join(format!("{}.toml", t.preset_id));
                    if let Ok(spec) = CraftSpec::load(&path)
                        && let Ok((repoe_dir, _ds)) = self.resolve_dataset_for_spec(&spec, None)
                    {
                        let title = prettify_preset_id(&t.preset_id);
                        let suggested_sell_price =
                            default_sell_price_for_preset(&t.preset_id, &spec);
                        map.insert(
                            t.preset_id.clone(),
                            PresetSummary {
                                id: t.preset_id.clone(),
                                filename: format!("{}.toml", t.preset_id),
                                title,
                                game: spec.game,
                                base_item: spec.base_item.clone(),
                                ilvl: spec.ilvl,
                                repoe_dir,
                                suggested_sell_price,
                                spec,
                            },
                        );
                    }
                }
                (map, req.targets.clone())
            };

        let prices = self.current_price_table();
        let max_states = req.max_states.clamp(1_000, 35_000);
        let cancel_token = crate::solver::cancel::current_token();

        let mut rows: Vec<ProfitScanRow> = targets
            .par_iter()
            .filter_map(|t| {
                let _outer_guard = crate::solver::cancel::CancelGuard::enter(cancel_token.clone());
                if crate::solver::cancel::is_cancelled() {
                    return None;
                }
                let Some(preset) = preset_map.get(&t.preset_id) else {
                    return Some(ProfitScanRow {
                        preset_id: t.preset_id.clone(),
                        title: prettify_preset_id(&t.preset_id),
                        base_item: "—".to_string(),
                        ilvl: 0,
                        goal: String::new(),
                        optimal_entry: "—".to_string(),
                        buy_cost: 0.0,
                        craft_ev: 0.0,
                        total_ev: 0.0,
                        total_ev_formatted: "—".to_string(),
                        sell_price: t.sell_price,
                        expected_profit: 0.0,
                        expected_profit_formatted: "—".to_string(),
                        roi_pct: 0.0,
                        p50_cost: 0.0,
                        p90_cost: 0.0,
                        prob_within_sell_price: 0.0,
                        first_action: "—".to_string(),
                        solve_ms: 0.0,
                        warnings: Vec::new(),
                        error: Some(format!("Preset '{}' not found or failed to load", t.preset_id)),
                    });
                };
                let item_t0 = Instant::now();
                let mut spec = preset.spec.clone();
                spec.risk.max_states = Some(
                    spec.risk
                        .max_states
                        .map_or(max_states, |existing| existing.min(max_states)),
                );
                spec.risk.monte_carlo_rollouts = 4_000;

                let res = (|| -> Result<ProfitScanRow> {
                    let (_dir, dataset) =
                        self.resolve_dataset_for_spec(&spec, Some(&preset.repoe_dir))?;
                    let pool = ModPool::build(&dataset, &spec)?;
                    let _ = prune_irrelevant_methods(&mut spec, &pool, &dataset);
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
                    let track_w = spec.game == GameMode::Poe2
                        && spec.has_method(CraftingMethod::ChaosWhittling);
                    let track_h = spec.game == GameMode::Poe2
                        && (spec.has_method(CraftingMethod::HomogenisingExalt)
                            || spec.has_method(CraftingMethod::HomogenisingCoronation));

                    let solved_bases: Vec<(BuyInBase, ActionEngine, MdpGraph, crate::solver::policy_iteration::PolicySolution, f64)> = bases
                        .into_par_iter()
                        .map(|b| -> Result<_> {
                            let _inner_guard = crate::solver::cancel::CancelGuard::enter(cancel_token.clone());
                            crate::solver::cancel::check_cancelled()?;
                            let start = pool.state_from_buy_in_base(&b, &spec, track_w, track_h)?;
                            let eng = ActionEngine::new(
                                &dataset,
                                &pool,
                                &spec,
                                prices.clone(),
                                start,
                                b.cost,
                            );
                            let solved = solve_mdp_with_mode(
                                &dataset,
                                &pool,
                                &eng,
                                start,
                                spec.risk.max_states,
                                None,
                            )?;
                            let tot = b.cost + solved.solution.start_cost(&solved.graph);
                            Ok((b, eng, solved.graph, solved.solution, tot))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let (best_base, best_eng, graph, sol, _best_total) = solved_bases
                        .into_iter()
                        .min_by(|a, b| a.4.total_cmp(&b.4))
                        .ok_or_else(|| anyhow!("no valid buy-in bases"))?;
                    let craft_ev = sol.start_cost(&graph);
                    let total_ev = best_base.cost + craft_ev;
                    let warnings = best_eng.price_warnings(&pool);
                    let prof = profile_stationary_policy(
                        &graph,
                        &sol.policy,
                        &sol.values,
                        4_000,
                        Some((t.sell_price - best_base.cost).max(0.0)),
                        42,
                    );
                    let expected_profit = t.sell_price - total_ev;
                    let roi_pct = if total_ev > 1e-9 {
                        100.0 * expected_profit / total_ev
                    } else {
                        0.0
                    };
                    Ok(ProfitScanRow {
                        preset_id: preset.id.clone(),
                        title: preset.title.clone(),
                        base_item: pool.base.name.clone(),
                        ilvl: pool.ilvl,
                        goal: pool.goal.describe_goal(&spec.goal),
                        optimal_entry: best_base.name,
                        buy_cost: best_base.cost,
                        craft_ev,
                        total_ev,
                        total_ev_formatted: prices.format_multi_currency(total_ev),
                        sell_price: t.sell_price,
                        expected_profit,
                        expected_profit_formatted: prices.format_multi_currency(expected_profit),
                        roi_pct,
                        p50_cost: best_base.cost + prof.p50,
                        p90_cost: best_base.cost + prof.p90,
                        prob_within_sell_price: prof.prob_within_budget.unwrap_or(0.0),
                        first_action: sol.start_action_name(&graph).unwrap_or("GOAL").to_string(),
                        solve_ms: item_t0.elapsed().as_secs_f64() * 1000.0,
                        warnings,
                        error: None,
                    })
                })();

                if crate::solver::cancel::is_cancelled() {
                    return None;
                }
                Some(match res {
                    Ok(row) => row,
                    Err(e) => ProfitScanRow {
                        preset_id: preset.id.clone(),
                        title: preset.title.clone(),
                        base_item: preset.base_item.clone(),
                        ilvl: preset.ilvl,
                        goal: String::new(),
                        optimal_entry: String::new(),
                        buy_cost: 0.0,
                        craft_ev: 0.0,
                        total_ev: 0.0,
                        total_ev_formatted: "n/a".into(),
                        sell_price: t.sell_price,
                        expected_profit: 0.0,
                        expected_profit_formatted: "error".into(),
                        roi_pct: 0.0,
                        p50_cost: 0.0,
                        p90_cost: 0.0,
                        prob_within_sell_price: 0.0,
                        first_action: String::new(),
                        solve_ms: item_t0.elapsed().as_secs_f64() * 1000.0,
                        warnings: Vec::new(),
                        error: Some(e.to_string()),
                    },
                })
            })
            .collect();

        rows.sort_by(|a, b| {
            let a_ok = a.error.is_none();
            let b_ok = b.error.is_none();
            b_ok.cmp(&a_ok)
                .then_with(|| b.expected_profit.total_cmp(&a.expected_profit))
        });

        Ok(ProfitScanResponse {
            unit: prices.unit,
            exchange_rates: prices.exchange_rates,
            total_ms: t0.elapsed().as_secs_f64() * 1000.0,
            rows,
        })
    }

    fn get_or_solve_cached_policy(
        &self,
        dataset: &RepoeDataset,
        spec: &CraftSpec,
        resolved_dir: &str,
        pool: &ModPool,
        engine: &ActionEngine,
        restart_state: CraftState,
        abs_state: CraftState,
    ) -> Result<(Arc<CachedPolicy>, bool)> {
        let pv = self.price_version.load(Ordering::Relaxed);
        let spec_key = serde_json::to_string(spec).unwrap_or_default();
        let base_cache_key = format!("{pv}|{resolved_dir}|{spec_key}");
        let state_cache_key = format!("{base_cache_key}|{abs_state:?}");

        let cached_opt: Option<Arc<CachedPolicy>> = {
            let cache = self.policy_cache.read().unwrap();
            cache
                .get(&base_cache_key)
                .filter(|c| c.graph.state_to_id.contains_key(&abs_state))
                .cloned()
                .or_else(|| cache.get(&state_cache_key).cloned())
        };

        if let Some(hit) = cached_opt {
            return Ok((hit, true));
        }

        let base_entry = {
            let solved = solve_mdp_with_mode(
                dataset,
                pool,
                engine,
                restart_state,
                spec.risk.max_states,
                None,
            )?;
            Arc::new(CachedPolicy {
                graph: solved.graph,
                values: solved.solution.values,
            })
        };
        {
            let mut cache = self.policy_cache.write().unwrap();
            if cache.len() >= 24 {
                cache.clear();
            }
            cache.insert(base_cache_key, Arc::clone(&base_entry));
        }
        if base_entry.graph.state_to_id.contains_key(&abs_state) {
            Ok((base_entry, false))
        } else {
            let solved = solve_mdp_with_mode(
                dataset,
                pool,
                engine,
                abs_state,
                spec.risk.max_states,
                None,
            )?;
            let st_entry = Arc::new(CachedPolicy {
                graph: solved.graph,
                values: solved.solution.values,
            });
            let mut cache = self.policy_cache.write().unwrap();
            if cache.len() >= 24 {
                cache.clear();
            }
            cache.insert(state_cache_key, Arc::clone(&st_entry));
            Ok((st_entry, false))
        }
    }

    pub fn emulate_init(&self, req: &EmulateInitRequest) -> Result<EmulateResponse> {
        let t0 = Instant::now();
        let mut spec = req.spec.clone();
        if spec.risk.max_states.is_none() {
            spec.risk.max_states = Some(12_000);
        }
        let (resolved_dir, dataset) =
            self.resolve_dataset_for_spec(&spec, req.repoe_dir.as_deref())?;
        let prices = self.current_price_table();
        let pool = ModPool::build(&dataset, &spec)?;
        let _ = prune_irrelevant_methods(&mut spec, &pool, &dataset);

        let track_w =
            spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        let base = spec
            .buy_in_bases
            .get(req.buy_in_index)
            .or_else(|| spec.buy_in_bases.first())
            .cloned()
            .unwrap_or(BuyInBase {
                name: format!("Clean {}", pool.base.name),
                cost: 0.05,
                rarity: Some(ItemRarity::Normal),
                initial_mods: Vec::new(),
            });

        let item = req
            .item_override
            .clone()
            .unwrap_or_else(|| build_concrete_base_item(&pool, &spec, &base));
        let restart_state = pool.state_from_buy_in_base(&base, &spec, track_w, track_h)?;
        let abs_state = abstract_concrete_item(&item, &pool, track_w, track_h);
        let engine = ActionEngine::new(
            &dataset,
            &pool,
            &spec,
            prices.clone(),
            restart_state,
            base.cost,
        );

        let (cached_pol, cache_hit) = self.get_or_solve_cached_policy(
            &dataset,
            &spec,
            &resolved_dir,
            &pool,
            &engine,
            restart_state,
            abs_state,
        )?;

        let is_goal = pool.goal.is_goal(&abs_state);
        let advice = if is_goal {
            Vec::new()
        } else {
            advise_exact_next_action(&item, &pool, &engine, &cached_pol.graph, &cached_pol.values)
        };
        let rem_ev = if is_goal {
            0.0
        } else {
            cached_pol
                .graph
                .state_to_id
                .get(&abs_state)
                .map(|&id| cached_pol.values[id])
                .or_else(|| advice.first().map(|a| a.expected_total_remaining_cost))
                .unwrap_or(0.0)
        };

        Ok(EmulateResponse {
            unit: prices.unit.clone(),
            item,
            is_goal,
            buy_cost: base.cost,
            action_cost: 0.0,
            summary_diff: format!("Loaded starting base: {}", base.name),
            pending_reveal: None,
            abstract_state_label: abs_state.describe_with_cap(
                &pool.goal.targets,
                pool.max_prefixes,
                pool.max_suffixes,
            ),
            remaining_ev: rem_ev,
            remaining_ev_formatted: prices.format_multi_currency(rem_ev),
            solve_ms: t0.elapsed().as_secs_f64() * 1000.0,
            cache_hit,
            advice,
        })
    }

    pub fn emulate_step(&self, req: &EmulateStepRequest) -> Result<EmulateResponse> {
        let t0 = Instant::now();
        let mut spec = req.spec.clone();
        if spec.risk.max_states.is_none() {
            spec.risk.max_states = Some(12_000);
        }
        let (resolved_dir, dataset) =
            self.resolve_dataset_for_spec(&spec, req.repoe_dir.as_deref())?;
        let prices = self.current_price_table();
        let pool = ModPool::build(&dataset, &spec)?;
        let _ = prune_irrelevant_methods(&mut spec, &pool, &dataset);

        let track_w =
            spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        let base = spec
            .buy_in_bases
            .get(req.buy_in_index)
            .or_else(|| spec.buy_in_bases.first())
            .cloned()
            .unwrap_or(BuyInBase {
                name: format!("Clean {}", pool.base.name),
                cost: 0.05,
                rarity: Some(ItemRarity::Normal),
                initial_mods: Vec::new(),
            });
        let restart_state = pool.state_from_buy_in_base(&base, &spec, track_w, track_h)?;
        let engine = ActionEngine::new(
            &dataset,
            &pool,
            &spec,
            prices.clone(),
            restart_state,
            base.cost,
        );

        let before_item = req.item.clone();
        let before_abs = abstract_concrete_item(&before_item, &pool, track_w, track_h);
        let (cached_pol, cache_hit) = self.get_or_solve_cached_policy(
            &dataset,
            &spec,
            &resolved_dir,
            &pool,
            &engine,
            restart_state,
            before_abs,
        )?;

        let mut rng = match req.seed {
            Some(s) => SmallRng::seed_from_u64(s),
            None => SmallRng::from_entropy(),
        };

        let mut item = before_item.clone();
        let mut pending_reveal = None;
        let mut action_cost = 0.0;
        let summary_diff: String;

        // Case 1: User picked one of the 3 Well of Souls reveal options
        if let Some(picked) = &req.reveal_pick {
            item.mods.push(picked.clone());
            summary_diff = format!(
                "Revealed T{} {} ({})",
                picked.tier,
                picked.primary_group,
                if picked.side == AffixSide::Prefix { "P" } else { "S" }
            );
        } else if req.reroll_echoes {
            // Case 2: User clicked "Reroll with Abyssal Echoes"
            let side = req.reveal_side.unwrap_or(AffixSide::Prefix);
            let floor = req.reveal_floor_ilvl.unwrap_or(0);
            let opts = sample_reveal_3_concrete(&item, &pool, side, floor, &mut rng);
            let evaluated_opts = score_reveal_options(
                &item,
                &opts,
                &pool,
                &cached_pol.graph.state_to_id,
                &cached_pol.values,
                track_w,
                track_h,
            );
            pending_reveal = Some(PendingReveal {
                action_name: req.action_name.clone(),
                side,
                can_reroll_echoes: false,
                floor_ilvl: floor,
                options: evaluated_opts,
            });
            summary_diff = "Rerolled Well of Souls with Omen of Abyssal Echoes (pick 1 of 3)".to_string();
        } else {
            // Find exact action cost from advisor (or fallback estimate)
            let pre_advice = advise_exact_next_action(
                &item,
                &pool,
                &engine,
                &cached_pol.graph,
                &cached_pol.values,
            );
            action_cost = pre_advice
                .iter()
                .find(|a| a.action_name == req.action_name)
                .map(|a| a.immediate_cost)
                .unwrap_or(0.0);

            if is_restart_action_name(&req.action_name) {
                item = build_concrete_base_item(&pool, &spec, &base);
                action_cost = if action_cost > 0.0 { action_cost } else { base.cost };
                summary_diff = format!("Restarted on fresh {}", base.name);
            } else if req.interactive_reveal
                && !req.action_name.starts_with("Hold Unrevealed")
                && (req.action_name.contains("Desecrate")
                    || req.action_name.contains("Ancient")
                    || req.action_name.contains("Veiled")
                    || req.action_name.starts_with("Reveal Unrevealed"))
            {
                if req.action_name.starts_with("Reveal Unrevealed") {
                    item.mods.retain(|m| {
                        m.mod_id != "UnrevealedDesecratedBone" && m.mod_id != "UnrevealedAncientBone"
                    });
                }
                let floor = if req.action_name.contains("Ancient") {
                    ANCIENT_BONE_ILVL_FLOOR
                } else {
                    0
                };
                let echo = req.action_name.contains("Abyssal Echoes");
                let mut removed_note = String::new();
                let reveal_side = if req.action_name.contains("6-mod Swap") {
                    let rem_side = if req.action_name.contains("Sinistral") {
                        Some(AffixSide::Prefix)
                    } else if req.action_name.contains("Dextral") {
                        Some(AffixSide::Suffix)
                    } else {
                        None
                    };
                    let removed = remove_one_concrete_mod(&mut item, rem_side, false, &mut rng);
                    if let Some(rm) = &removed {
                        removed_note = format!("Removed T{} {} · ", rm.tier, rm.primary_group);
                    }
                    removed.map(|m| m.side).unwrap_or(AffixSide::Prefix)
                } else if req.action_name.contains("Prefix") {
                    AffixSide::Prefix
                } else if req.action_name.contains("Suffix") {
                    AffixSide::Suffix
                } else if item.mods.iter().filter(|m| m.side == AffixSide::Prefix).count()
                    < pool.max_prefixes as usize
                {
                    AffixSide::Prefix
                } else {
                    AffixSide::Suffix
                };

                let opts = sample_reveal_3_concrete(&item, &pool, reveal_side, floor, &mut rng);
                let evaluated_opts = score_reveal_options(
                    &item,
                    &opts,
                    &pool,
                    &cached_pol.graph.state_to_id,
                    &cached_pol.values,
                    track_w,
                    track_h,
                );
                pending_reveal = Some(PendingReveal {
                    action_name: req.action_name.clone(),
                    side: reveal_side,
                    can_reroll_echoes: echo,
                    floor_ilvl: floor,
                    options: evaluated_opts,
                });
                summary_diff = format!(
                    "{removed_note}Well of Souls opened (choose 1 of 3 {})",
                    if reveal_side == AffixSide::Prefix {
                        "Prefixes"
                    } else {
                        "Suffixes"
                    }
                );
            } else {
                let ok = apply_concrete_action(
                    &mut item,
                    &req.action_name,
                    &dataset,
                    &pool,
                    &spec,
                    &engine,
                    &cached_pol.graph.state_to_id,
                    &cached_pol.values,
                    track_w,
                    track_h,
                    &mut rng,
                );
                if !ok {
                    return Err(anyhow!(
                        "Action '{}' could not be simulated on this item state",
                        req.action_name
                    ));
                }
                summary_diff = describe_item_diff(&before_item, &item, &req.action_name);
            }
        }

        let after_abs = abstract_concrete_item(&item, &pool, track_w, track_h);
        let (post_pol, post_cache_hit) = self.get_or_solve_cached_policy(
            &dataset,
            &spec,
            &resolved_dir,
            &pool,
            &engine,
            restart_state,
            after_abs,
        )?;
        let is_goal = pool.goal.is_goal(&after_abs);
        let advice = if is_goal || pending_reveal.is_some() {
            Vec::new()
        } else {
            advise_exact_next_action(&item, &pool, &engine, &post_pol.graph, &post_pol.values)
        };
        let rem_ev = if is_goal {
            0.0
        } else {
            post_pol
                .graph
                .state_to_id
                .get(&after_abs)
                .map(|&id| post_pol.values[id])
                .or_else(|| advice.first().map(|a| a.expected_total_remaining_cost))
                .unwrap_or(0.0)
        };

        Ok(EmulateResponse {
            unit: prices.unit.clone(),
            item,
            is_goal,
            buy_cost: base.cost,
            action_cost,
            summary_diff,
            pending_reveal,
            abstract_state_label: after_abs.describe_with_cap(
                &pool.goal.targets,
                pool.max_prefixes,
                pool.max_suffixes,
            ),
            remaining_ev: rem_ev,
            remaining_ev_formatted: prices.format_multi_currency(rem_ev),
            solve_ms: t0.elapsed().as_secs_f64() * 1000.0,
            cache_hit: cache_hit && post_cache_hit,
            advice,
        })
    }

    pub fn emulate_auto_run(&self, req: &EmulateAutoRunRequest) -> Result<EmulateAutoRunResponse> {
        let t0 = Instant::now();
        let mut spec = req.spec.clone();
        if spec.risk.max_states.is_none() {
            spec.risk.max_states = Some(12_000);
        }
        let (resolved_dir, dataset) =
            self.resolve_dataset_for_spec(&spec, req.repoe_dir.as_deref())?;
        let prices = self.current_price_table();
        let pool = ModPool::build(&dataset, &spec)?;
        let _ = prune_irrelevant_methods(&mut spec, &pool, &dataset);

        let track_w =
            spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        let base = spec
            .buy_in_bases
            .get(req.buy_in_index)
            .or_else(|| spec.buy_in_bases.first())
            .cloned()
            .unwrap_or(BuyInBase {
                name: format!("Clean {}", pool.base.name),
                cost: 0.05,
                rarity: Some(ItemRarity::Normal),
                initial_mods: Vec::new(),
            });
        let restart_state = pool.state_from_buy_in_base(&base, &spec, track_w, track_h)?;
        let engine = ActionEngine::new(
            &dataset,
            &pool,
            &spec,
            prices.clone(),
            restart_state,
            base.cost,
        );

        let mut item = req.item.clone();
        let init_abs = abstract_concrete_item(&item, &pool, track_w, track_h);
        let (cached_pol, _) = self.get_or_solve_cached_policy(
            &dataset,
            &spec,
            &resolved_dir,
            &pool,
            &engine,
            restart_state,
            init_abs,
        )?;

        let mut rng = match req.seed {
            Some(s) => SmallRng::seed_from_u64(s),
            None => SmallRng::from_entropy(),
        };

        let max_steps = req.max_steps.clamp(1, 2_000);
        let mut steps_taken = 0usize;
        let mut resets = 0usize;
        let mut craft_spent = 0.0;
        let mut action_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut recent_log: VecDeque<String> = VecDeque::with_capacity(24);
        let mut reached_goal = false;

        while steps_taken < max_steps {
            let abs = abstract_concrete_item(&item, &pool, track_w, track_h);
            if pool.goal.is_goal(&abs) {
                reached_goal = true;
                break;
            }
            let adv = advise_exact_next_action(
                &item,
                &pool,
                &engine,
                &cached_pol.graph,
                &cached_pol.values,
            );
            let Some(best) = adv.first() else {
                break;
            };
            let act_name = best.action_name.clone();
            let cost = best.immediate_cost;
            steps_taken += 1;
            craft_spent += cost;
            *action_counts.entry(act_name.clone()).or_insert(0) += 1;

            let before = item.clone();
            if is_restart_action_name(&act_name) {
                item = build_concrete_base_item(&pool, &spec, &base);
                resets += 1;
                if recent_log.len() >= 20 {
                    recent_log.pop_front();
                }
                recent_log.push_back(format!("#{steps_taken}: Restarted base ({:.2}{})", cost, prices.unit));
                continue;
            }
            let ok = apply_concrete_action(
                &mut item,
                &act_name,
                &dataset,
                &pool,
                &spec,
                &engine,
                &cached_pol.graph.state_to_id,
                &cached_pol.values,
                track_w,
                track_h,
                &mut rng,
            );
            if !ok {
                break;
            }
            let diff = describe_item_diff(&before, &item, &act_name);
            if recent_log.len() >= 20 {
                recent_log.pop_front();
            }
            recent_log.push_back(format!("#{steps_taken}: {act_name} → {diff}"));
        }

        let end_abs = abstract_concrete_item(&item, &pool, track_w, track_h);
        if pool.goal.is_goal(&end_abs) {
            reached_goal = true;
        }
        let advice = if reached_goal {
            Vec::new()
        } else {
            advise_exact_next_action(&item, &pool, &engine, &cached_pol.graph, &cached_pol.values)
        };
        let rem_ev = if reached_goal {
            0.0
        } else {
            cached_pol
                .graph
                .state_to_id
                .get(&end_abs)
                .map(|&id| cached_pol.values[id])
                .or_else(|| advice.first().map(|a| a.expected_total_remaining_cost))
                .unwrap_or(0.0)
        };

        Ok(EmulateAutoRunResponse {
            unit: prices.unit,
            item,
            reached_goal,
            steps_taken,
            resets,
            craft_spent,
            remaining_ev: rem_ev,
            solve_ms: t0.elapsed().as_secs_f64() * 1000.0,
            action_counts,
            recent_log: recent_log.into_iter().collect(),
            advice,
        })
    }

    pub fn compile_natural_goal(&self, req: &CompileGoalRequest) -> Result<CompileGoalResponse> {
        let prompt = req.prompt.trim();
        if prompt.is_empty() {
            return Err(anyhow!("Enter a craft goal like \"800 pdps mace\" or \"ring with 100 life rarity 75 ele res\""));
        }
        let lo = prompt.to_ascii_lowercase();
        let ilvl = req.ilvl.unwrap_or(82).clamp(65, 100);

        // Load full live RePoE dataset first
        let live_dir = self.root_dir.join("data/live/repoe");
        let (resolved_dir, ds) = if live_dir.is_dir() {
            ("data/live/repoe".to_string(), self.load_dataset(&live_dir)?)
        } else if let Some(cb) = req.current_base.as_deref() {
            self.resolve_dataset_for_base(cb, None)?
        } else {
            return Err(anyhow!("No RePoE dataset available"));
        };

        // 1. Detect desired item class & pick best released base
        let (target_class, prefer_es, explicit_base_opt) = detect_base_class_from_prompt(&lo);
        let chosen_base = if let Some(eb) = explicit_base_opt {
            ds.find_base(eb).ok()
        } else if let Some(cls) = target_class {
            pick_best_base_in_class(&ds, cls, prefer_es)
        } else if let Some(cb) = req.current_base.as_deref() {
            ds.find_base(cb).ok()
        } else {
            None
        }
        .ok_or_else(|| {
            anyhow!(
                "Could not infer a base item from '{prompt}'. Mention an item type like mace, bow, ring, amulet, chest, gloves, boots, helmet, or wand."
            )
        })?;

        let mods_on_base = ds.mods_for_base(chosen_base, ilvl, false);
        let mut all_of: Vec<TargetClause> = Vec::new();
        let mut at_least_groups: Vec<AtLeastGroup> = Vec::new();
        let mut notes: Vec<String> = Vec::new();
        let mut est_parts: Vec<String> = Vec::new();

        // 2. Check for pDPS target (e.g. "800 pdps mace", "600pdps bow")
        if let Some(target_pdps) = extract_number_before(&lo, &["pdps", "phys dps", "physical dps"]) {
            let (pmin, pmax, aps) = base_weapon_stats(chosen_base);
            if pmax <= 0.0 {
                return Err(anyhow!("'{}' is not a physical weapon base", chosen_base.name));
            }
            let base_pdps = ((pmin + pmax) / 2.0) * aps;
            let (clauses, est_pdps, summary) =
                compile_pdps_goal(target_pdps, pmin, pmax, aps, &mods_on_base)?;
            all_of.extend(clauses);
            notes.push(format!(
                "{} ({:.1} base pDPS) · {}",
                chosen_base.name, base_pdps, summary
            ));
            est_parts.push(format!("~{est_pdps:.0} pDPS (w/ 20% qual + 2× Iron Runes)"));
        }

        // 3. Check for ES target (e.g. "700 es chest", "400 es helmet")
        if let Some(target_es) = extract_number_before(&lo, &["es", "energy shield"]) {
            let base_es = base_es_stat(chosen_base);
            if base_es > 0.0 {
                let (clauses, est_es, summary) = compile_es_goal(target_es, base_es, &mods_on_base)?;
                all_of.extend(clauses);
                notes.push(format!(
                    "{} ({:.0} base ES) · {}",
                    chosen_base.name, base_es, summary
                ));
                est_parts.push(format!("~{est_es:.0} ES (w/ 20% qual)"));
            } else if let Some(t) = pick_tier_for_group(&mods_on_base, "EnergyShieldPercent", AffixSide::Prefix, 1) {
                all_of.push(t);
                notes.push("% Energy Shield ≤T1".to_string());
            }
        }

        // 4. Individual stat clauses: Life, Mana, Rarity, Ele Res, Fire/Cold/Light/Chaos Res, Spirit, Skill Levels, Cast/Attack Speed, MS, Crit
        if let Some(life_min) = extract_number_before(&lo, &["life", "hp", "max life"]) {
            if let Some((clause, tier_desc)) =
                pick_tier_meeting_value(&mods_on_base, "IncreasedLife", AffixSide::Prefix, life_min as i64)
            {
                all_of.push(clause);
                notes.push(format!("Life ≥ {life_min:.0} ({tier_desc})"));
                est_parts.push(format!("{life_min:.0}+ Life"));
            }
        } else if lo.contains("life") && !lo.contains("leech") {
            if let Some(c) = pick_tier_for_group(&mods_on_base, "IncreasedLife", AffixSide::Prefix, 2) {
                all_of.push(c);
                notes.push("Life ≤T2".to_string());
            }
        }

        if let Some(mana_min) = extract_number_before(&lo, &["mana"]) {
            if let Some((clause, tier_desc)) =
                pick_tier_meeting_value(&mods_on_base, "IncreasedMana", AffixSide::Prefix, mana_min as i64)
            {
                all_of.push(clause);
                notes.push(format!("Mana ≥ {mana_min:.0} ({tier_desc})"));
                est_parts.push(format!("{mana_min:.0}+ Mana"));
            }
        }

        // Rarity (supports Prefix OR Suffix on Rings/Amulets/Helmets!)
        if lo.contains("rarity") || lo.contains("iir") {
            let rar_min = extract_number_before(&lo, &["rarity", "iir"]).unwrap_or(14.0) as i64;
            let mut rar_opts = Vec::new();
            if let Some((c, _)) = pick_tier_meeting_value(&mods_on_base, "ItemFoundRarityIncreasePrefix", AffixSide::Prefix, rar_min) {
                rar_opts.push(c);
            }
            if let Some((c, _)) = pick_tier_meeting_value(&mods_on_base, "ItemFoundRarityIncrease", AffixSide::Suffix, rar_min) {
                rar_opts.push(c);
            }
            if rar_opts.len() >= 2 {
                at_least_groups.push(AtLeastGroup { k: 1, of: rar_opts });
                notes.push("Item Rarity (Prefix or Suffix ≤T2)".to_string());
                est_parts.push("Item Rarity".to_string());
            } else if let Some(one) = rar_opts.into_iter().next() {
                all_of.push(one);
                notes.push("Item Rarity".to_string());
                est_parts.push("Item Rarity".to_string());
            }
        }

        // Total Elemental Resistance (e.g. "75 ele res" -> ANY 2 of Fire/Cold/Lightning meeting ~38% each!)
        if let Some(ele_res) = extract_number_before(&lo, &["ele res", "elemental res", "total res", "res"]) {
            if !lo.contains("chaos res") || lo.contains("ele res") || lo.contains("elemental res") {
                let single_max = max_roll_in_group(&mods_on_base, "FireResistance", AffixSide::Suffix).unwrap_or(45) as f64;
                let k = if ele_res > single_max * 1.95 {
                    3usize
                } else if ele_res > single_max * 0.98 {
                    2usize
                } else {
                    1usize
                };
                let per_mod = (ele_res / k as f64).ceil() as i64;
                let mut res_opts = Vec::new();
                let mut tier_lbl = String::new();
                for grp in ["FireResistance", "ColdResistance", "LightningResistance"] {
                    if let Some((c, lbl)) = pick_tier_meeting_value(&mods_on_base, grp, AffixSide::Suffix, per_mod) {
                        tier_lbl = lbl;
                        res_opts.push(c);
                    }
                }
                if res_opts.len() >= k {
                    at_least_groups.push(AtLeastGroup { k, of: res_opts });
                    notes.push(format!("{ele_res:.0}% Ele Res → Any {k} of Fire/Cold/Light ({tier_lbl})"));
                    est_parts.push(format!("{ele_res:.0}%+ Ele Res"));
                }
            }
        }

        // Specific resistances
        for (kw, grp, label) in [
            ("chaos res", "ChaosResistance", "Chaos Res"),
            ("fire res", "FireResistance", "Fire Res"),
            ("cold res", "ColdResistance", "Cold Res"),
            ("lightning res", "LightningResistance", "Lightning Res"),
        ] {
            if lo.contains(kw) {
                let target_v = extract_number_before(&lo, &[kw]).unwrap_or(20.0) as i64;
                if let Some((c, lbl)) = pick_tier_meeting_value(&mods_on_base, grp, AffixSide::Suffix, target_v) {
                    if !all_of.iter().any(|x| x.group == grp) {
                        all_of.push(c);
                        notes.push(format!("{label} ({lbl})"));
                        est_parts.push(format!("{target_v}%+ {label}"));
                    }
                }
            }
        }

        // Spirit
        if lo.contains("spirit") {
            let sp_min = extract_number_before(&lo, &["spirit"]).unwrap_or(40.0) as i64;
            if let Some((c, lbl)) = pick_tier_meeting_value(&mods_on_base, "BaseSpirit", AffixSide::Prefix, sp_min) {
                all_of.push(c);
                notes.push(format!("Spirit ({lbl})"));
                est_parts.push(format!("{sp_min}+ Spirit"));
            }
        }

        // +Skill Levels
        if lo.contains("spell") && (lo.contains("+3") || lo.contains("+2") || lo.contains("skill") || lo.contains("level")) {
            let side = if chosen_base.item_class == "Wand" || chosen_base.item_class == "Staff" {
                AffixSide::Prefix
            } else {
                AffixSide::Suffix
            };
            if let Some(c) = pick_tier_for_group(&mods_on_base, "IncreaseSocketedGemLevel", side, 1) {
                all_of.push(c);
                notes.push("+ Skill Gem Levels ≤T1".to_string());
                est_parts.push("+Skill Levels".to_string());
            }
        }

        // Cast Speed / Attack Speed / Movement Speed
        if lo.contains("cast speed") {
            if let Some(c) = pick_tier_for_group(&mods_on_base, "IncreasedCastSpeed", AffixSide::Suffix, 2) {
                all_of.push(c);
                notes.push("Cast Speed ≤T2".to_string());
                est_parts.push("Cast Speed".to_string());
            }
        }
        if lo.contains("attack speed") && !all_of.iter().any(|x| x.group == "IncreasedAttackSpeed") {
            if let Some(c) = pick_tier_for_group(&mods_on_base, "IncreasedAttackSpeed", AffixSide::Suffix, 2) {
                all_of.push(c);
                notes.push("Attack Speed ≤T2".to_string());
                est_parts.push("Attack Speed".to_string());
            }
        }
        if lo.contains("movement speed") || lo.contains("move speed") || lo.contains(" ms") {
            let ms_min = extract_number_before(&lo, &["movement speed", "move speed", "ms"]).unwrap_or(30.0) as i64;
            if let Some((c, lbl)) = pick_tier_meeting_value(&mods_on_base, "MovementVelocity", AffixSide::Prefix, ms_min) {
                all_of.push(c);
                notes.push(format!("Movement Speed ({lbl})"));
                est_parts.push(format!("{ms_min}%+ MS"));
            }
        }
        if lo.contains("spell damage") || lo.contains("spell dmg") {
            let grp = if chosen_base.item_class == "Wand" || chosen_base.item_class == "Staff" {
                "WeaponCasterDamagePrefix"
            } else {
                "SpellDamage"
            };
            if let Some(c) = pick_tier_for_group(&mods_on_base, grp, AffixSide::Prefix, 2) {
                all_of.push(c);
                notes.push("Spell Damage ≤T2".to_string());
                est_parts.push("Spell Damage".to_string());
            }
        }

        if all_of.is_empty() && at_least_groups.is_empty() {
            return Err(anyhow!(
                "Couldn't extract specific stats from '{prompt}'. Try e.g. \"800 pdps mace\", \"600 pdps bow\", \"ring with 100 life rarity 75 ele res\", or \"700 es chest\"."
            ));
        }

        let is_tablet = chosen_base.item_class == "TowerAugmentation"
            || chosen_base.tags.iter().any(|t| t == "tower_augment");
        let mode = req.method_mode.as_deref().unwrap_or("auto");
        let enabled_methods = default_methods_for_mode(mode, is_tablet);

        // Pick smart base-matched Essences if any directly match a goal target!
        let mut goal_groups: HashSet<String> = all_of.iter().map(|c| c.group.clone()).collect();
        for g in &at_least_groups {
            for c in &g.of {
                goal_groups.insert(c.group.clone());
            }
        }
        let mut essences: Vec<String> = Vec::new();
        if !is_tablet {
            for ess in ds.essences.values() {
                if let Some(mid) = ess.mods.get(&chosen_base.item_class) {
                    if let Some(mdef) = mods_on_base.iter().find(|m| &m.id == mid) {
                        if goal_groups.contains(&mdef.primary_group)
                            || mdef.groups.iter().any(|g| goal_groups.contains(g))
                        {
                            essences.push(ess.name.clone());
                        }
                    }
                }
            }
            essences.sort();
            essences.dedup();
            essences.truncate(4);
        }

        // Build Clean Normal + Magic starter buy-in bases
        let mut buy_in_bases = vec![BuyInBase {
            name: format!("Clean Normal ilvl{ilvl} {}", chosen_base.name),
            cost: if is_tablet { 0.05 } else { 0.15 },
            rarity: Some(ItemRarity::Normal),
            initial_mods: Vec::new(),
        }];
        if let Some(first_t) = all_of.first() {
            let short_mod = match first_t.group.as_str() {
                "LocalPhysicalDamagePercent" => "%Phys",
                "PhysicalDamage" => "Flat Phys",
                "LocalIncreasedPhysicalDamagePercentAndAccuracyRating" => "Hybrid Phys",
                "IncreasedAttackSpeed" => "Attack Speed",
                "IncreasedLife" => "Life",
                "DefencesPercent" | "EnergyShieldPercent" => "%ES",
                "BaseEnergyShield" => "Flat ES",
                "BaseSpirit" => "Spirit",
                "IncreaseSocketedGemLevel" => "+Skills",
                "ItemFoundRarityIncrease" => "Rarity",
                other => other,
            };
            buy_in_bases.push(BuyInBase {
                name: format!("Magic T{} {} {}", first_t.tier_max, short_mod, chosen_base.name),
                cost: if first_t.tier_max == 1 { 2.5 } else { 0.75 },
                rarity: Some(ItemRarity::Magic),
                initial_mods: vec![crate::data::spec::InitialModSpec {
                    group: first_t.group.clone(),
                    side: first_t.side,
                    tier_max: first_t.tier_max,
                    fractured: false,
                    crafted: false,
                    desecrated: false,
                }],
            });
        }

        let spec = CraftSpec {
            game: GameMode::Poe2,
            base_item: chosen_base.name.clone(),
            ilvl,
            allow_legacy_methods: false,
            buy_in_bases,
            recombinator_donors: Vec::new(),
            goal: GoalSpec {
                all_of,
                at_least_groups,
                min_open_prefixes: 0,
                min_open_suffixes: 0,
            },
            enabled_methods,
            essences,
            salvage_rules: Vec::new(),
            risk: RiskSpec {
                budget: Some(25.0),
                budget_buckets: 100,
                risk_aversion_lambda: 0.05,
                monte_carlo_rollouts: 8_000,
                weight_sensitivity_pct: 15.0,
                weight_sensitivity_trials: 0,
                max_states: Some(10_000),
                tablet_3_to_1_recycle: true,
            },
        };

        Ok(CompileGoalResponse {
            title: prompt.to_string(),
            spec,
            repoe_dir: resolved_dir,
            explanation: notes.join(" · "),
            estimated_output: est_parts.join(" · "),
        })
    }

    pub fn create_trade_search_link(&self, req: &TradeSearchRequest) -> Result<TradeSearchResponse> {
        let prices = self.current_price_table();
        let league = req
            .league
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                prices
                    .exchange_rates
                    .as_ref()
                    .and_then(|r| r.league.as_deref())
            })
            .unwrap_or("Conquerors of Wraeclast")
            .to_string();

        let clean_base = req
            .base_item
            .split('(')
            .next()
            .unwrap_or(&req.base_item)
            .trim()
            .to_string();

        // Optional ModPool lookup to pull exact minimum tier roll values (e.g. T1 %Phys -> min 170)
        let pool_opt = req.spec.as_ref().and_then(|sp| {
            let (_, ds) = self
                .resolve_dataset_for_spec(sp, req.repoe_dir.as_deref())
                .ok()?;
            ModPool::build(&ds, sp).ok()
        });

        // Accumulate per-stat filters, combining duplicate (domain, stat_hash) such as %Phys + Hybrid %Phys
        let mut stat_accum: BTreeMap<String, Option<i64>> = BTreeMap::new();
        let mut mapped_filters = vec![clean_base.clone()];

        for mt in &req.mod_tags {
            if mt.blocked {
                continue;
            }
            let Some(stat_hash) = map_group_to_trade2_stat_hash(&mt.group, &clean_base) else {
                continue;
            };
            let domain = if mt.fractured {
                "fractured"
            } else if mt.desecrated {
                "desecrated"
            } else {
                "explicit"
            };
            let full_id = format!("{domain}.{stat_hash}");
            let min_val = estimate_min_roll_for_tag(mt, pool_opt.as_ref());
            stat_accum
                .entry(full_id)
                .and_modify(|prev| {
                    if let (Some(a), Some(b)) = (*prev, min_val) {
                        *prev = Some(a + b);
                    }
                })
                .or_insert(min_val);

            let tag_lbl = if mt.fractured {
                "Frac "
            } else if mt.desecrated {
                "Desec "
            } else {
                ""
            };
            if let Some(mv) = min_val {
                mapped_filters.push(format!("{tag_lbl}{} ≥ {mv}", mt.group));
            } else {
                mapped_filters.push(format!("{tag_lbl}{}", mt.group));
            }
        }

        let mut and_filters: Vec<serde_json::Value> = Vec::new();
        for (stat_id, min_opt) in stat_accum {
            if let Some(mv) = min_opt {
                and_filters.push(serde_json::json!({
                    "id": stat_id,
                    "value": { "min": mv }
                }));
            } else {
                and_filters.push(serde_json::json!({ "id": stat_id }));
            }
        }
        if req.min_open_prefixes > 0 {
            and_filters.push(serde_json::json!({
                "id": "pseudo.pseudo_number_of_empty_prefix_mods",
                "value": { "min": req.min_open_prefixes }
            }));
            mapped_filters.push(format!("Open Prefix ≥ {}", req.min_open_prefixes));
        }
        if req.min_open_suffixes > 0 {
            and_filters.push(serde_json::json!({
                "id": "pseudo.pseudo_number_of_empty_suffix_mods",
                "value": { "min": req.min_open_suffixes }
            }));
            mapped_filters.push(format!("Open Suffix ≥ {}", req.min_open_suffixes));
        }

        let mut filters_obj = serde_json::Map::new();
        let mut misc_filters = serde_json::Map::new();
        if req.ilvl > 0 {
            let search_ilvl = req.ilvl.min(82);
            misc_filters.insert("ilvl".to_string(), serde_json::json!({ "min": search_ilvl }));
            mapped_filters.push(format!("ilvl ≥ {search_ilvl}"));
        }
        if req.uncorrupted_only {
            misc_filters.insert(
                "corrupted".to_string(),
                serde_json::json!({ "option": "false" }),
            );
            mapped_filters.push("Uncorrupted".to_string());
        }
        if !misc_filters.is_empty() {
            filters_obj.insert(
                "misc_filters".to_string(),
                serde_json::json!({ "filters": misc_filters }),
            );
        }

        if let Some(max_d) = req.max_price_div {
            if max_d.is_finite() && max_d > 0.0 {
                let capped = max_d.ceil().max(1.0) as u64;
                filters_obj.insert(
                    "trade_filters".to_string(),
                    serde_json::json!({
                        "filters": {
                            "price": { "option": "divine", "max": capped }
                        }
                    }),
                );
                mapped_filters.push(format!("Buyout ≤ {capped}d"));
            }
        }

        let status_opt = if req.instant_buyout_only {
            "securable"
        } else {
            "online"
        };

        let mut query_obj = serde_json::Map::new();
        query_obj.insert("status".to_string(), serde_json::json!({ "option": status_opt }));
        if !clean_base.is_empty() {
            query_obj.insert("type".to_string(), serde_json::json!(clean_base));
        }
        if !filters_obj.is_empty() {
            query_obj.insert("filters".to_string(), serde_json::Value::Object(filters_obj));
        }
        if !and_filters.is_empty() {
            query_obj.insert(
                "stats".to_string(),
                serde_json::json!([{ "type": "and", "filters": and_filters }]),
            );
        }

        let payload = serde_json::json!({
            "query": query_obj,
            "sort": { "price": "asc" }
        });

        let encoded_league = percent_encode_path(&league);
        let search_api_url = format!(
            "https://www.pathofexile.com/api/trade2/search/poe2/{encoded_league}"
        );
        let body_str = serde_json::to_string(&payload)?;
        let out = crate::data::sync::new_hidden_curl()
            .args([
                "-sS",
                "--compressed",
                "--max-time",
                "20",
                "-X",
                "POST",
                "-H",
                "User-Agent: ExileCraftStudio/0.1 (https://github.com/luke-kucing/exile-craft-mdp)",
                "-H",
                "Content-Type: application/json",
                "-H",
                "Accept: application/json",
                "-d",
                &body_str,
                &search_api_url,
            ])
            .output()
            .context("failed to invoke curl for PoE2 Trade2 search")?;

        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(anyhow!("PoE2 Trade2 API request failed: {}", stderr.trim()));
        }
        let resp_json: serde_json::Value = serde_json::from_slice(&out.stdout)
            .context("invalid JSON returned by PoE2 Trade2 API")?;
        if let Some(err) = resp_json.get("error") {
            let msg = err
                .get("message")
                .and_then(|m| m.as_str())
                .unwrap_or("Trade2 search rejected");
            return Err(anyhow!("PoE2 Trade2: {msg}"));
        }

        let qid = resp_json
            .get("id")
            .and_then(|v| v.as_str())
            .ok_or_else(|| anyhow!("PoE2 Trade2 response missing search id"))?
            .to_string();
        let total = resp_json
            .get("total")
            .and_then(|v| v.as_u64())
            .unwrap_or(0) as usize;

        // Fetch up to 10 cheapest listings in a single request to filter corrupted/depleted
        // Precursor Tablets and price-fixer lowballs for a realistic buyable Trade2 floor.
        let is_tablet = clean_base.to_ascii_lowercase().contains("tablet")
            || req.base_item.to_ascii_lowercase().contains("tablet");
        let (c_per_d_opt, ex_per_d_opt) = prices.inferred_rates();
        let chaos_per_div = c_per_d_opt.unwrap_or(35.0);
        let ex_per_div = ex_per_d_opt.unwrap_or(150.0);

        let mut samples: Vec<TradeListingSample> = Vec::new();
        let ids: Vec<&str> = resp_json
            .get("result")
            .and_then(|r| r.as_array())
            .map(|arr| {
                arr.iter()
                    .take(10)
                    .filter_map(|v| v.as_str())
                    .collect()
            })
            .unwrap_or_default();

        if !ids.is_empty() {
            let joined_ids = ids.join(",");
            let fetch_url = format!(
                "https://www.pathofexile.com/api/trade2/fetch/{joined_ids}?query={qid}&realm=poe2"
            );
            if let Ok(fout) = crate::data::sync::new_hidden_curl()
                .args([
                    "-sS",
                    "--compressed",
                    "--max-time",
                    "15",
                    "-H",
                    "User-Agent: ExileCraftStudio/0.1 (https://github.com/luke-kucing/exile-craft-mdp)",
                    "-H",
                    "Accept: application/json",
                    &fetch_url,
                ])
                .output()
            {
                if fout.status.success() {
                    if let Ok(fj) = serde_json::from_slice::<serde_json::Value>(&fout.stdout) {
                        if let Some(entries) = fj.get("result").and_then(|r| r.as_array()) {
                            for entry in entries {
                                let Some(pr) = entry.get("listing").and_then(|l| l.get("price")) else {
                                    continue;
                                };
                                let (Some(amt), Some(cur)) = (
                                    pr.get("amount").and_then(|a| a.as_f64()),
                                    pr.get("currency").and_then(|c| c.as_str()),
                                ) else {
                                    continue;
                                };
                                let item = entry.get("item");
                                let corrupted = item
                                    .and_then(|it| it.get("corrupted"))
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                                let (uses_remaining, max_uses) = if is_tablet {
                                    extract_tablet_uses(item)
                                } else {
                                    (None, None)
                                };
                                samples.push(TradeListingSample {
                                    amount: amt,
                                    currency: cur.to_string(),
                                    corrupted,
                                    uses_remaining,
                                    max_uses,
                                });
                            }
                        }
                    }
                }
            }
        }

        let robust = compute_robust_trade_floor(&samples, chaos_per_div, ex_per_div, is_tablet);
        let url = format!("https://www.pathofexile.com/trade2/search/poe2/{encoded_league}/{qid}");
        Ok(TradeSearchResponse {
            url,
            query_id: qid,
            total,
            cheapest_price: robust.robust_floor,
            raw_lowest_price: robust.raw_lowest,
            price_fixer_warning: robust.price_fixer_warning,
            sample_prices: robust.sample_prices,
            league,
            mapped_filters,
        })
    }

    pub fn spec_to_toml(&self, spec: &CraftSpec) -> Result<String> {
        toml::to_string_pretty(spec).context("failed to serialize CraftSpec to TOML")
    }

    pub fn spec_from_toml(&self, toml_str: &str) -> Result<CraftSpec> {
        toml::from_str(toml_str).context("failed to parse CraftSpec TOML")
    }
}

fn format_trade_price(amount: f64, currency: &str) -> String {
    let lower = currency.to_ascii_lowercase();
    let short_c = match lower.as_str() {
        "divine" | "div" => "d",
        "chaos" | "c" => "c",
        "exalted" | "exalt" | "ex" => "ex",
        "mirror" => " mirror",
        other => other,
    };
    if (amount - amount.round()).abs() < 1e-6 {
        format!("{}{}", amount.round() as i64, short_c)
    } else {
        format!("{amount:.1}{short_c}")
    }
}

fn trade_price_to_div(amount: f64, currency: &str, chaos_per_div: f64, ex_per_div: f64) -> Option<f64> {
    if !amount.is_finite() || amount <= 0.0 {
        return None;
    }
    match currency.to_ascii_lowercase().as_str() {
        "divine" | "div" => Some(amount),
        "chaos" | "c" => Some(amount / chaos_per_div.max(1e-6)),
        "exalted" | "exalt" | "ex" => Some(amount / ex_per_div.max(1e-6)),
        "mirror" => Some(amount * 1000.0),
        _ => None,
    }
}

fn parse_tablet_uses_str(raw: &str) -> (Option<u32>, Option<u32>) {
    let trimmed = raw.trim();
    if let Some((lhs, rhs)) = trimmed.split_once('/') {
        let rem = lhs.trim().parse::<u32>().ok();
        let max_u = rhs.trim().parse::<u32>().ok();
        (rem, max_u)
    } else {
        let rem = trimmed.parse::<u32>().ok();
        (rem, None)
    }
}

fn extract_tablet_uses(item: Option<&serde_json::Value>) -> (Option<u32>, Option<u32>) {
    let Some(props) = item
        .and_then(|it| it.get("properties"))
        .and_then(|p| p.as_array())
    else {
        return (None, None);
    };
    for prop in props {
        let name = prop.get("name").and_then(|n| n.as_str()).unwrap_or("");
        if name.to_ascii_lowercase().contains("uses") {
            if let Some(val_str) = prop
                .get("values")
                .and_then(|v| v.as_array())
                .and_then(|arr| arr.first())
                .and_then(|pair| pair.as_array().and_then(|p| p.first()).or(Some(pair)))
                .and_then(|s| s.as_str())
            {
                let parsed = parse_tablet_uses_str(val_str);
                if parsed.0.is_some() {
                    return parsed;
                }
            }
        }
    }
    (None, None)
}

/// Compute an outlier-resistant buyable Trade2 floor price from fetched listing samples,
/// suppressing corrupted bricks, depleted low-use Precursor Tablets, and price-fixer lowballs.
pub fn compute_robust_trade_floor(
    listings: &[TradeListingSample],
    chaos_per_div: f64,
    ex_per_div: f64,
    is_tablet: bool,
) -> RobustTradeFloor {
    #[derive(Clone)]
    struct PricedSample<'a> {
        div_price: f64,
        formatted: String,
        sample: &'a TradeListingSample,
    }

    let mut all_priced: Vec<PricedSample<'_>> = listings
        .iter()
        .filter_map(|sample| {
            let div_price =
                trade_price_to_div(sample.amount, &sample.currency, chaos_per_div, ex_per_div)?;
            let formatted = format_trade_price(sample.amount, &sample.currency);
            Some(PricedSample {
                div_price,
                formatted,
                sample,
            })
        })
        .collect();

    if all_priced.is_empty() {
        return RobustTradeFloor {
            robust_floor: None,
            raw_lowest: None,
            sample_prices: Vec::new(),
            price_fixer_warning: None,
        };
    }

    all_priced.sort_by(|a, b| a.div_price.total_cmp(&b.div_price));
    let raw_lowest = all_priced[0].formatted.clone();
    let raw_lowest_div = all_priced[0].div_price;
    let sample_prices: Vec<String> = all_priced
        .iter()
        .take(6)
        .map(|p| p.formatted.clone())
        .collect();

    // Filter out corrupted items when uncorrupted listings exist.
    let mut valid: Vec<PricedSample<'_>> = if all_priced.iter().any(|p| !p.sample.corrupted) {
        all_priced
            .iter()
            .filter(|p| !p.sample.corrupted)
            .cloned()
            .collect()
    } else {
        all_priced.clone()
    };

    // For Precursor Tablets, filter out depleted (<= 2 uses) tablets when full / >= 5 use tablets exist.
    if is_tablet {
        let has_healthy_uses = valid.iter().any(|p| {
            match (p.sample.uses_remaining, p.sample.max_uses) {
                (Some(rem), Some(max_u)) => rem >= 5 || (max_u > 0 && rem >= max_u),
                (Some(rem), None) => rem >= 5,
                _ => false,
            }
        });
        if has_healthy_uses {
            let healthy: Vec<PricedSample<'_>> = valid
                .iter()
                .filter(|p| !matches!(p.sample.uses_remaining, Some(rem) if rem <= 2))
                .cloned()
                .collect();
            if !healthy.is_empty() {
                valid = healthy;
            }
        }
    }

    // Outlier / price-fixer suppression on ascending Divine-sorted valid listings.
    let mut chosen_idx = 0usize;
    if valid.len() >= 5 {
        let median = valid[valid.len() / 2].div_price;
        let max_skip = valid.len() / 2;
        while chosen_idx < max_skip && valid[chosen_idx].div_price < 0.55 * median {
            chosen_idx += 1;
        }
        if valid.len() >= 6 && valid[0].div_price < 0.75 * valid[2].div_price {
            chosen_idx = chosen_idx.max(2);
        }
    } else if valid.len() >= 3 && valid[0].div_price < 0.55 * valid[1].div_price {
        chosen_idx = 1;
    }

    let chosen = &valid[chosen_idx];
    let robust_floor = chosen.formatted.clone();
    let robust_div = chosen.div_price;

    let price_fixer_warning = if raw_lowest_div < 0.80 * robust_div {
        Some(format!(
            "Skipped lowball/depleted outlier(s) at {raw_lowest}; real floor ≈ {robust_floor}"
        ))
    } else {
        None
    };

    RobustTradeFloor {
        robust_floor: Some(robust_floor),
        raw_lowest: Some(raw_lowest),
        sample_prices,
        price_fixer_warning,
    }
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
                    {
                        if !visited[best_nid] && !graph.is_goal[best_nid] {
                            visited[best_nid] = true;
                            q.push_back(best_nid);
                        }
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

    // Trace a causally connected main path from `start_id` forward across milestones.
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

        // Deduplicate internal Whittling/Homogenising tracking bits (`lowP/lowS`, `jtags`)
        // when the human-visible item state and recommended action are identical.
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
        // Pass 1: one representative per distinct optimal action in this phase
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
        // Pass 2: distinct target/blocked combinations using a different or same action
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
        // Pass 3: distinct visible affix shapes (never duplicate lowP/lowS internal states)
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
                    {
                        if best_nid == sid {
                            p_self += *p;
                        }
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

/// Compute Completed-Side Completion EV (Prefixes-Done vs. Suffixes-Done) and Undervalued
/// Partial-Base Flip Opportunities directly from the solved MDP value vector `V*(s)`.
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
    // Deduplicate trade-snipe profiles by (target_mask, fractured_target_mask, has_open_prefix, has_open_suffix)
    // so we surface genuinely distinct bases to search on PoE2 Trade instead of 6 identical junk-suffix counts.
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

    // Drop dominated snipes (e.g. holding both prefix & suffix Rarity when the goal only
    // needs Any 1 of 2 Rarity: strictly more target mods for the exact same goal clauses at >= EV).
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
            let category_badge = if req_p != 0 && (st.target_mask & req_p) == req_p && (st.target_mask & req_s) != req_s {
                "Prefixes Done".to_string()
            } else if req_s != 0 && (st.target_mask & req_s) == req_s && (st.target_mask & req_p) != req_p {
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

fn score_reveal_options<S: std::hash::BuildHasher>(
    item: &ConcreteItem,
    opts: &[ConcreteMod],
    pool: &ModPool,
    state_to_id: &HashMap<CraftState, usize, S>,
    values: &[f64],
    track_w: bool,
    track_h: bool,
) -> Vec<RevealOption> {
    let mut scored: Vec<RevealOption> = opts
        .iter()
        .map(|m| {
            let mut cand = item.clone();
            cand.mods.push(m.clone());
            let abs = abstract_concrete_item(&cand, pool, track_w, track_h);
            let is_goal = pool.goal.is_goal(&abs);
            let ev = if is_goal {
                0.0
            } else {
                state_to_id
                    .get(&abs)
                    .map(|&id| values[id])
                    .unwrap_or(f64::INFINITY)
            };
            RevealOption {
                mod_data: m.clone(),
                post_remaining_ev: ev,
                is_goal_after: is_goal,
                is_best: false,
            }
        })
        .collect();
    if let Some((best_idx, _)) = scored
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| a.post_remaining_ev.total_cmp(&b.post_remaining_ev))
    {
        scored[best_idx].is_best = true;
    }
    scored
}

fn describe_item_diff(before: &ConcreteItem, after: &ConcreteItem, action_name: &str) -> String {
    let before_keys: Vec<(&str, bool)> = before
        .mods
        .iter()
        .map(|m| (m.mod_id.as_str(), m.fractured))
        .collect();
    let after_keys: Vec<(&str, bool)> = after
        .mods
        .iter()
        .map(|m| (m.mod_id.as_str(), m.fractured))
        .collect();

    // Check newly fractured mod
    for m in &after.mods {
        if m.fractured
            && before
                .mods
                .iter()
                .any(|bm| bm.mod_id == m.mod_id && !bm.fractured)
        {
            return format!("Fractured T{} {}!", m.tier, m.primary_group);
        }
    }

    let mut added = Vec::new();
    for m in &after.mods {
        if !before_keys.iter().any(|&(id, _)| id == m.mod_id) {
            added.push(format!("+T{} {}", m.tier, m.primary_group));
        }
    }
    let mut removed = Vec::new();
    for m in &before.mods {
        if !after_keys.iter().any(|&(id, _)| id == m.mod_id) {
            removed.push(format!("-T{} {}", m.tier, m.primary_group));
        }
    }

    let mut parts = Vec::new();
    if !removed.is_empty() {
        parts.push(removed.join(", "));
    }
    if !added.is_empty() {
        parts.push(added.join(", "));
    }
    if parts.is_empty() {
        format!("Applied {action_name}")
    } else {
        parts.join(" · ")
    }
}

fn json_stat_num(v: Option<&serde_json::Value>) -> f64 {
    let Some(v) = v else { return 0.0 };
    if let Some(n) = v.as_f64() {
        return n;
    }
    if let Some(obj) = v.as_object() {
        return obj
            .get("max")
            .or_else(|| obj.get("min"))
            .and_then(|x| x.as_f64())
            .unwrap_or(0.0);
    }
    0.0
}

fn base_weapon_stats(base: &crate::data::repoe::BaseItem) -> (f64, f64, f64) {
    let Some(props) = base.properties.as_ref().and_then(|p| p.as_object()) else {
        return (0.0, 0.0, 0.0);
    };
    let pmin = json_stat_num(props.get("physical_damage_min"));
    let pmax = json_stat_num(props.get("physical_damage_max"));
    let at = json_stat_num(props.get("attack_time"));
    let aps = if at > 0.0 { 1000.0 / at } else { 0.0 };
    (pmin, pmax, aps)
}

fn base_es_stat(base: &crate::data::repoe::BaseItem) -> f64 {
    base.properties
        .as_ref()
        .and_then(|p| p.as_object())
        .map(|o| json_stat_num(o.get("energy_shield")))
        .unwrap_or(0.0)
}

fn detect_base_class_from_prompt(lo: &str) -> (Option<&'static str>, bool, Option<&'static str>) {
    let prefer_es = lo.contains(" es") || lo.starts_with("es ") || lo.contains("energy shield");
    if lo.contains("gemini bow") {
        return (Some("Bow"), false, Some("Gemini Bow"));
    }
    if lo.contains("warmonger") {
        return (Some("Bow"), false, Some("Warmonger Bow"));
    }
    if lo.contains("warbow") {
        return (Some("Bow"), false, Some("Warbow"));
    }
    if lo.contains("vile robe") {
        return (Some("Body Armour"), true, Some("Vile Robe"));
    }
    if lo.contains("solar amulet") {
        return (Some("Amulet"), false, Some("Solar Amulet"));
    }
    if lo.contains("breach ring") {
        return (Some("Ring"), false, Some("Breach Ring"));
    }
    if lo.contains("amethyst ring") {
        return (Some("Ring"), false, Some("Amethyst Ring"));
    }
    if lo.contains("one hand mace") || lo.contains("1h mace") {
        return (Some("One Hand Mace"), false, None);
    }
    if lo.contains("mace") || lo.contains("maul") || lo.contains("hammer") || lo.contains("greatclub") {
        return (Some("Two Hand Mace"), false, None);
    }
    if lo.contains("crossbow") || lo.contains("xbow") {
        return (Some("Crossbow"), false, None);
    }
    if lo.contains("bow") {
        return (Some("Bow"), false, None);
    }
    if lo.contains("quarterstaff") || lo.contains("warstaff") {
        return (Some("Warstaff"), false, None);
    }
    if lo.contains("wand") {
        return (Some("Wand"), false, Some("Siphoning Wand"));
    }
    if lo.contains("ring") {
        return (Some("Ring"), false, Some("Amethyst Ring"));
    }
    if lo.contains("amulet") {
        return (Some("Amulet"), false, Some("Solar Amulet"));
    }
    if lo.contains("chest") || lo.contains("body") || lo.contains("robe") || lo.contains("armour") {
        return (Some("Body Armour"), prefer_es, if prefer_es { Some("Vile Robe") } else { None });
    }
    if lo.contains("helmet") || lo.contains("helm") {
        return (Some("Helmet"), prefer_es, None);
    }
    if lo.contains("glove") {
        return (Some("Gloves"), prefer_es, None);
    }
    if lo.contains("boot") {
        return (Some("Boots"), prefer_es, None);
    }
    if lo.contains("belt") {
        return (Some("Belt"), false, None);
    }
    if lo.contains("trap") {
        return (Some("Trap"), false, Some("Heavy Trap"));
    }
    (None, prefer_es, None)
}

fn pick_best_base_in_class<'a>(
    ds: &'a RepoeDataset,
    item_class: &str,
    prefer_es: bool,
) -> Option<&'a crate::data::repoe::BaseItem> {
    ds.base_items
        .values()
        .filter(|b| {
            b.item_class == item_class
                && b.release_state.as_deref() != Some("unreleased")
                && !b.name.starts_with("Runeforged ")
                && !b.name.starts_with("Runemastered ")
                && (!prefer_es || base_es_stat(b) > 0.0)
        })
        .max_by(|a, b| {
            let sa = {
                let (pmin, pmax, aps) = base_weapon_stats(a);
                let pdps = ((pmin + pmax) / 2.0) * aps;
                let es = base_es_stat(a);
                let req = a
                    .requirements
                    .as_ref()
                    .and_then(|r| r.get("level"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                if pdps > 0.0 {
                    pdps * 10.0 + req
                } else if prefer_es {
                    es * 10.0 + req
                } else {
                    req * 10.0 + es
                }
            };
            let sb = {
                let (pmin, pmax, aps) = base_weapon_stats(b);
                let pdps = ((pmin + pmax) / 2.0) * aps;
                let es = base_es_stat(b);
                let req = b
                    .requirements
                    .as_ref()
                    .and_then(|r| r.get("level"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                if pdps > 0.0 {
                    pdps * 10.0 + req
                } else if prefer_es {
                    es * 10.0 + req
                } else {
                    req * 10.0 + es
                }
            };
            sa.total_cmp(&sb)
        })
}

fn extract_number_before(lo: &str, keywords: &[&str]) -> Option<f64> {
    for kw in keywords {
        let mut search_from = 0usize;
        while let Some(rel) = lo[search_from..].find(kw) {
            let idx = search_from + rel;
            let prefix = lo[..idx].trim_end_matches(|c: char| c.is_whitespace() || c == '%' || c == '+');
            let num_start = prefix
                .rfind(|c: char| !c.is_ascii_digit() && c != '.')
                .map(|i| i + 1)
                .unwrap_or(0);
            if num_start < prefix.len() {
                if let Ok(v) = prefix[num_start..].parse::<f64>() {
                    if v > 0.0 {
                        return Some(v);
                    }
                }
            }
            search_from = idx + kw.len();
        }
    }
    None
}

fn group_tiers<'a>(
    mods: &'a [crate::data::repoe::ModDef],
    group: &str,
    side: AffixSide,
) -> Vec<&'a crate::data::repoe::ModDef> {
    let mut v: Vec<_> = mods
        .iter()
        .filter(|m| {
            m.side == side
                && !m.is_desecrated
                && !m.is_bloodforged
                && !m.is_essence_only
                && (m.primary_group == group || m.groups.iter().any(|g| g == group))
        })
        .collect();
    v.sort_by_key(|m| m.tier);
    v
}

fn mod_mid_value(m: &crate::data::repoe::ModDef) -> f64 {
    if m.stats.len() >= 2
        && m.stats[0].id.contains("minimum")
        && m.stats[1].id.contains("maximum")
    {
        let a = (m.stats[0].min + m.stats[0].max) as f64 / 2.0;
        let b = (m.stats[1].min + m.stats[1].max) as f64 / 2.0;
        return (a + b) / 2.0;
    }
    m.stats
        .first()
        .map(|s| (s.min + s.max) as f64 / 2.0)
        .unwrap_or(0.0)
}

fn max_roll_in_group(
    mods: &[crate::data::repoe::ModDef],
    group: &str,
    side: AffixSide,
) -> Option<i64> {
    group_tiers(mods, group, side)
        .first()
        .and_then(|m| m.stats.first())
        .map(|s| s.max)
}

fn pick_tier_for_group(
    mods: &[crate::data::repoe::ModDef],
    group: &str,
    side: AffixSide,
    tier_max: u32,
) -> Option<TargetClause> {
    let tiers = group_tiers(mods, group, side);
    if tiers.is_empty() {
        return None;
    }
    let clamped = tier_max.min(tiers.last().unwrap().tier).max(1);
    Some(TargetClause {
        group: group.to_string(),
        side: Some(side),
        tier_max: clamped,
        min_required_level: None,
    })
}

fn pick_tier_meeting_value(
    mods: &[crate::data::repoe::ModDef],
    group: &str,
    side: AffixSide,
    target_val: i64,
) -> Option<(TargetClause, String)> {
    let tiers = group_tiers(mods, group, side);
    if tiers.is_empty() {
        return None;
    }
    // Find the easiest (largest tier number) whose max roll reaches target_val (or fallback to T1)
    let mut best_tier = 1u32;
    for m in &tiers {
        let hi = m.stats.first().map(|s| s.max).unwrap_or(0);
        if hi >= target_val {
            best_tier = m.tier;
        }
    }
    Some((
        TargetClause {
            group: group.to_string(),
            side: Some(side),
            tier_max: best_tier,
            min_required_level: None,
        },
        format!("≤T{best_tier}"),
    ))
}

fn compile_pdps_goal(
    target_pdps: f64,
    pmin: f64,
    pmax: f64,
    aps: f64,
    mods: &[crate::data::repoe::ModDef],
) -> Result<(Vec<TargetClause>, f64, String)> {
    let pct_tiers = group_tiers(mods, "LocalPhysicalDamagePercent", AffixSide::Prefix);
    let flat_tiers = group_tiers(mods, "PhysicalDamage", AffixSide::Prefix);
    let hyb_tiers = group_tiers(
        mods,
        "LocalIncreasedPhysicalDamagePercentAndAccuracyRating",
        AffixSide::Prefix,
    );
    let as_tiers = group_tiers(mods, "IncreasedAttackSpeed", AffixSide::Suffix);

    if pct_tiers.is_empty() || flat_tiers.is_empty() {
        return Err(anyhow!("Selected weapon base does not roll standard Physical Damage mods"));
    }

    // Assume 20% Quality + 2x Iron Runes (+40% local phys) = +60% baseline local phys
    let base_avg = (pmin + pmax) / 2.0;
    let qual_runes_pct = 60.0;

    // Evaluate 3-mod (%Phys + Flat + AS) and 4-mod (+ Hybrid) combos, preferring highest combined weight (easiest/cheapest!)
    let mut best: Option<(f64, Vec<TargetClause>, f64, String)> = None;
    let max_t = 4u32;
    let hyb_opts: Vec<Option<u32>> = std::iter::once(None)
        .chain((1..=max_t).map(Some))
        .collect();
    let as_opts: Vec<Option<u32>> = std::iter::once(None)
        .chain((1..=3u32).map(Some))
        .collect();

    for tp in 1..=max_t {
        let Some(mp) = pct_tiers.iter().find(|m| m.tier == tp) else { continue };
        let pct_v = mod_mid_value(mp);
        let pct_w: f64 = pct_tiers.iter().filter(|m| m.tier <= tp).map(|m| m.weight as f64).sum();

        for tf in 1..=max_t {
            let Some(mf) = flat_tiers.iter().find(|m| m.tier == tf) else { continue };
            let flat_v = mod_mid_value(mf);
            let flat_w: f64 = flat_tiers.iter().filter(|m| m.tier <= tf).map(|m| m.weight as f64).sum();

            for &th_opt in &hyb_opts {
                let (hyb_v, hyb_w) = if let Some(th) = th_opt {
                    let Some(mh) = hyb_tiers.iter().find(|m| m.tier == th) else { continue };
                    let w: f64 = hyb_tiers.iter().filter(|m| m.tier <= th).map(|m| m.weight as f64).sum();
                    (mod_mid_value(mh), w)
                } else {
                    (0.0, 20_000.0)
                };

                for &ta_opt in &as_opts {
                    let (as_v, as_w) = if let Some(ta) = ta_opt {
                        let Some(ma) = as_tiers.iter().find(|m| m.tier == ta) else { continue };
                        let w: f64 = as_tiers.iter().filter(|m| m.tier <= ta).map(|m| m.weight as f64).sum();
                        (mod_mid_value(ma), w)
                    } else {
                        (0.0, 20_000.0)
                    };

                    let est_pdps = (base_avg + flat_v)
                        * (1.0 + (pct_v + hyb_v + qual_runes_pct) / 100.0)
                        * aps
                        * (1.0 + as_v / 100.0);

                    if est_pdps >= target_pdps {
                        // Ease score: prefer fewer required mods + higher cumulative tier weights
                        let mod_count = 2 + usize::from(th_opt.is_some()) + usize::from(ta_opt.is_some());
                        let ease = (pct_w * flat_w * hyb_w * as_w).powf(0.25)
                            / (if mod_count == 4 { 4.5 } else if mod_count == 3 { 1.6 } else { 1.0 });
                        if best.as_ref().is_none_or(|b| ease > b.0) {
                            let mut clauses = vec![
                                TargetClause {
                                    group: "LocalPhysicalDamagePercent".to_string(),
                                    side: Some(AffixSide::Prefix),
                                    tier_max: tp,
                                    min_required_level: None,
                                },
                                TargetClause {
                                    group: "PhysicalDamage".to_string(),
                                    side: Some(AffixSide::Prefix),
                                    tier_max: tf,
                                    min_required_level: None,
                                },
                            ];
                            let mut parts = vec![format!("%Phys ≤T{tp}"), format!("Flat Phys ≤T{tf}")];
                            if let Some(th) = th_opt {
                                clauses.push(TargetClause {
                                    group: "LocalIncreasedPhysicalDamagePercentAndAccuracyRating".to_string(),
                                    side: Some(AffixSide::Prefix),
                                    tier_max: th,
                                    min_required_level: None,
                                });
                                parts.push(format!("Hybrid %Phys ≤T{th}"));
                            }
                            if let Some(ta) = ta_opt {
                                clauses.push(TargetClause {
                                    group: "IncreasedAttackSpeed".to_string(),
                                    side: Some(AffixSide::Suffix),
                                    tier_max: ta,
                                    min_required_level: None,
                                });
                                parts.push(format!("Attack Speed ≤T{ta}"));
                            }
                            best = Some((ease, clauses, est_pdps, parts.join(" + ")));
                        }
                    }
                }
            }
        }
    }

    if let Some((_, clauses, est, summary)) = best {
        Ok((clauses, est, summary))
    } else {
        // Fallback to Quad-T1 if requested pDPS exceeds even T1 rolls
        let mut clauses = vec![
            TargetClause {
                group: "LocalPhysicalDamagePercent".to_string(),
                side: Some(AffixSide::Prefix),
                tier_max: 1,
                min_required_level: None,
            },
            TargetClause {
                group: "PhysicalDamage".to_string(),
                side: Some(AffixSide::Prefix),
                tier_max: 1,
                min_required_level: None,
            },
        ];
        if !hyb_tiers.is_empty() {
            clauses.push(TargetClause {
                group: "LocalIncreasedPhysicalDamagePercentAndAccuracyRating".to_string(),
                side: Some(AffixSide::Prefix),
                tier_max: 1,
                min_required_level: None,
            });
        }
        if !as_tiers.is_empty() {
            clauses.push(TargetClause {
                group: "IncreasedAttackSpeed".to_string(),
                side: Some(AffixSide::Suffix),
                tier_max: 1,
                min_required_level: None,
            });
        }
        let max_est = (base_avg + mod_mid_value(flat_tiers[0]))
            * (1.0
                + (mod_mid_value(pct_tiers[0])
                    + hyb_tiers.first().map(|m| mod_mid_value(m)).unwrap_or(0.0)
                    + qual_runes_pct)
                    / 100.0)
            * aps
            * (1.0 + as_tiers.first().map(|m| mod_mid_value(m)).unwrap_or(0.0) / 100.0);
        Ok((
            clauses,
            max_est,
            "Max Quad-T1 Phys + AS (highest possible on this base)".to_string(),
        ))
    }
}

fn compile_es_goal(
    target_es: f64,
    base_es: f64,
    mods: &[crate::data::repoe::ModDef],
) -> Result<(Vec<TargetClause>, f64, String)> {
    let flat_tiers = group_tiers(mods, "BaseLocalDefences", AffixSide::Prefix);
    let pct_tiers = group_tiers(mods, "DefencesPercent", AffixSide::Prefix);
    let hyb_tiers = group_tiers(mods, "BaseLocalDefencesAndDefencePercent", AffixSide::Prefix);
    if flat_tiers.is_empty() || pct_tiers.is_empty() {
        return Err(anyhow!("Selected base does not roll local Energy Shield prefixes"));
    }

    let mut best: Option<(f64, Vec<TargetClause>, f64, String)> = None;
    let hyb_opts: Vec<Option<u32>> = std::iter::once(None)
        .chain((1..=3u32).map(Some))
        .collect();
    for tf in 1..=4u32 {
        let Some(mf) = flat_tiers.iter().find(|m| m.tier == tf) else { continue };
        let fv = mod_mid_value(mf);
        let fw: f64 = flat_tiers.iter().filter(|m| m.tier <= tf).map(|m| m.weight as f64).sum();
        for tp in 1..=4u32 {
            let Some(mp) = pct_tiers.iter().find(|m| m.tier == tp) else { continue };
            let pv = mod_mid_value(mp);
            let pw: f64 = pct_tiers.iter().filter(|m| m.tier <= tp).map(|m| m.weight as f64).sum();
            for &th_opt in &hyb_opts {
                let (hv_flat, hv_pct, hw) = if let Some(th) = th_opt {
                    let Some(mh) = hyb_tiers.iter().find(|m| m.tier == th) else { continue };
                    let w: f64 = hyb_tiers.iter().filter(|m| m.tier <= th).map(|m| m.weight as f64).sum();
                    let hf = mh.stats.first().map(|s| (s.min + s.max) as f64 / 2.0).unwrap_or(0.0);
                    let hp = mh.stats.get(1).map(|s| (s.min + s.max) as f64 / 2.0).unwrap_or(0.0);
                    (hf, hp, w)
                } else {
                    (0.0, 0.0, 20_000.0)
                };
                // 20% quality is multiplicative/additive (~+20% local ES)
                let est = (base_es + fv + hv_flat) * (1.0 + (pv + hv_pct + 20.0) / 100.0);
                if est >= target_es {
                    let ease = (fw * pw * hw).powf(1.0 / 3.0) / if th_opt.is_some() { 3.0 } else { 1.0 };
                    if best.as_ref().is_none_or(|b| ease > b.0) {
                        let mut clauses = vec![
                            TargetClause {
                                group: "BaseLocalDefences".to_string(),
                                side: Some(AffixSide::Prefix),
                                tier_max: tf,
                                min_required_level: None,
                            },
                            TargetClause {
                                group: "DefencesPercent".to_string(),
                                side: Some(AffixSide::Prefix),
                                tier_max: tp,
                                min_required_level: None,
                            },
                        ];
                        let mut parts = vec![format!("Flat ES ≤T{tf}"), format!("%ES ≤T{tp}")];
                        if let Some(th) = th_opt {
                            clauses.push(TargetClause {
                                group: "BaseLocalDefencesAndDefencePercent".to_string(),
                                side: Some(AffixSide::Prefix),
                                tier_max: th,
                                min_required_level: None,
                            });
                            parts.push(format!("Hybrid ES ≤T{th}"));
                        }
                        best = Some((ease, clauses, est, parts.join(" + ")));
                    }
                }
            }
        }
    }

    if let Some((_, clauses, est, summary)) = best {
        Ok((clauses, est, summary))
    } else {
        let clauses = vec![
            TargetClause { group: "BaseLocalDefences".to_string(), side: Some(AffixSide::Prefix), tier_max: 1, min_required_level: None },
            TargetClause { group: "DefencesPercent".to_string(), side: Some(AffixSide::Prefix), tier_max: 1, min_required_level: None },
            TargetClause { group: "BaseLocalDefencesAndDefencePercent".to_string(), side: Some(AffixSide::Prefix), tier_max: 1, min_required_level: None },
        ];
        Ok((clauses, base_es * 4.5, "Triple-T1 Energy Shield Prefixes".to_string()))
    }
}

/// Goal-aware state-space pruning: automatically disables crafting mechanics that are provably
/// irrelevant or dominated for the current base & target mods (preventing 2x-9x state bloat!).
pub(crate) fn prune_irrelevant_methods(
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

    // 1. Catalysing Exaltation is only legal on jewellery (Rings, Amulets, Belts).
    let is_jewellery = matches!(pool.base.item_class.as_str(), "Ring" | "Amulet" | "Belt");
    if spec.has_method(CraftingMethod::CatalysingExaltation) && !is_jewellery {
        spec.enabled_methods
            .retain(|m| *m != CraftingMethod::CatalysingExaltation);
        pruned.push("Catalysing (non-jewellery)".to_string());
    }

    // 2. Lich Desecration Omens only help if at least one target has a Lich-specific Desecrated mod.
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

    // 3. Resistance Flux only helps when targeting a SPECIFIC elemental resistance (not symmetric "Any K of Fire/Cold/Light").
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

    // 4. Bloodvial Reforge adds a 2x state bit (`has_bloodmark`); skip when the base has no Bloodforged mods
    //    OR when no target is Bloodforged.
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

    // 5. Omen of Whittling (`track_whittling`) multiplies the state space by up to 9x (`lowP x lowS`).
    //    When the lowest satisfying target has `required_level <= 42` (e.g. Rarity req 30, T2 Attack Speed req 30),
    //    almost no junk mods sit below it so Whittling would target your own goal mod first!
    if spec.has_method(CraftingMethod::ChaosWhittling) && pool.goal.whittle_threshold_ilvl <= 42 {
        spec.enabled_methods
            .retain(|m| *m != CraftingMethod::ChaosWhittling);
        pruned.push(format!(
            "Whittling (target req {} ≤ 42)",
            pool.goal.whittle_threshold_ilvl
        ));
    }

    // 6. Standard Forgemark caps at ilvl 64; prune if every target strictly requires > 64.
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

    // 7. Prune Essences that don't match this base item class or any goal target (except utility Essences).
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

fn default_methods_for_mode(mode: &str, is_tablet: bool) -> Vec<CraftingMethod> {
    if is_tablet {
        return vec![
            CraftingMethod::TransmuteAugment,
            CraftingMethod::Regal,
            CraftingMethod::Alchemy,
            CraftingMethod::NormalExalt,
            CraftingMethod::NormalChaos,
            CraftingMethod::Annul,
            CraftingMethod::SinistralDextralOmens,
            CraftingMethod::RestartFromBase,
        ];
    }
    match mode {
        "budget" => vec![
            CraftingMethod::TransmuteAugment,
            CraftingMethod::GreaterTransmuteAugment,
            CraftingMethod::Regal,
            CraftingMethod::GreaterRegal,
            CraftingMethod::Alchemy,
            CraftingMethod::NormalExalt,
            CraftingMethod::GreaterExalt,
            CraftingMethod::NormalChaos,
            CraftingMethod::GreaterChaos,
            CraftingMethod::Annul,
            CraftingMethod::Desecration,
            CraftingMethod::Essence,
            CraftingMethod::RestartFromBase,
        ],
        "full" => vec![
            CraftingMethod::TransmuteAugment,
            CraftingMethod::GreaterTransmuteAugment,
            CraftingMethod::PerfectTransmuteAugment,
            CraftingMethod::Regal,
            CraftingMethod::GreaterRegal,
            CraftingMethod::PerfectRegal,
            CraftingMethod::Alchemy,
            CraftingMethod::NormalExalt,
            CraftingMethod::GreaterExalt,
            CraftingMethod::PerfectExalt,
            CraftingMethod::NormalChaos,
            CraftingMethod::GreaterChaos,
            CraftingMethod::PerfectChaos,
            CraftingMethod::Annul,
            CraftingMethod::SinistralDextralOmens,
            CraftingMethod::ChaosWhittling,
            CraftingMethod::FracturingOrb,
            CraftingMethod::Desecration,
            CraftingMethod::OmenOfAbyssalEchoes,
            CraftingMethod::OmenOfLight,
            CraftingMethod::Essence,
            CraftingMethod::CrystallisationOmens,
            CraftingMethod::GreaterForgemark,
            CraftingMethod::UpgradingForgemark,
            CraftingMethod::BloodvialReforge,
            CraftingMethod::RestartFromBase,
        ],
        _ => vec![
            CraftingMethod::TransmuteAugment,
            CraftingMethod::GreaterTransmuteAugment,
            CraftingMethod::PerfectTransmuteAugment,
            CraftingMethod::Regal,
            CraftingMethod::GreaterRegal,
            CraftingMethod::PerfectRegal,
            CraftingMethod::Alchemy,
            CraftingMethod::NormalExalt,
            CraftingMethod::GreaterExalt,
            CraftingMethod::PerfectExalt,
            CraftingMethod::NormalChaos,
            CraftingMethod::GreaterChaos,
            CraftingMethod::PerfectChaos,
            CraftingMethod::Annul,
            CraftingMethod::SinistralDextralOmens,
            CraftingMethod::ChaosWhittling,
            CraftingMethod::FracturingOrb,
            CraftingMethod::Desecration,
            CraftingMethod::OmenOfAbyssalEchoes,
            CraftingMethod::OmenOfLight,
            CraftingMethod::Essence,
            CraftingMethod::CrystallisationOmens,
            CraftingMethod::RestartFromBase,
        ],
    }
}

fn describe_base_stats_and_implicits(
    base: &crate::data::repoe::BaseItem,
    ds: &RepoeDataset,
) -> (u32, String, Vec<String>, f64) {
    let req_level = base
        .requirements
        .as_ref()
        .and_then(|r| r.get("level"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;

    let mut summary_parts = Vec::new();
    let mut score = req_level as f64;

    if let Some(props) = base.properties.as_ref().and_then(|p| p.as_object()) {
        let pmin = json_stat_num(props.get("physical_damage_min"));
        let pmax = json_stat_num(props.get("physical_damage_max"));
        let attack_time = json_stat_num(props.get("attack_time"));
        if pmax > 0.0 && attack_time > 0.0 {
            let aps = 1000.0 / attack_time;
            let pdps = ((pmin + pmax) / 2.0) * aps;
            summary_parts.push(format!(
                "{:.0}–{:.0} @ {:.2} APS ({:.1} base pDPS)",
                pmin, pmax, aps, pdps
            ));
            score = pdps * 10.0 + req_level as f64;
        }
        let crit = json_stat_num(props.get("critical_strike_chance"));
        if crit > 0.0 && (crit - 500.0).abs() > 1.0 {
            summary_parts.push(format!("{:.2}% Crit", crit / 100.0));
        }
        let es = json_stat_num(props.get("energy_shield"));
        let ar = json_stat_num(props.get("armour"));
        let ev = json_stat_num(props.get("evasion"));
        if es > 0.0 || ar > 0.0 || ev > 0.0 {
            let mut defs = Vec::new();
            if ar > 0.0 {
                defs.push(format!("AR {:.0}", ar));
            }
            if ev > 0.0 {
                defs.push(format!("EV {:.0}", ev));
            }
            if es > 0.0 {
                defs.push(format!("ES {:.0}", es));
            }
            summary_parts.push(defs.join(" · "));
            score = es * 2.0 + ar + ev + req_level as f64;
        }
    }

    let mut implicits = Vec::new();
    for imp_id in &base.implicits {
        if let Some(m) = ds.raw_mods.get(imp_id) {
            if !m.stats.is_empty() {
                let txt = format_implicit_stats(imp_id, &m.stats);
                if !txt.is_empty() {
                    implicits.push(txt);
                }
                continue;
            }
        }
        let fallback = format_implicit_id_fallback(imp_id);
        if !fallback.is_empty() {
            implicits.push(fallback);
        }
    }

    (req_level, summary_parts.join(" · "), implicits, score)
}

fn format_implicit_stats(imp_id: &str, stats: &[ModStat]) -> String {
    let mut parts = Vec::new();
    for st in stats {
        let range = if st.min == st.max {
            format!("{}", st.min)
        } else {
            format!("{}-{}", st.min, st.max)
        };
        let nice = match st.id.as_str() {
            "number_of_additional_arrows" | "bow_attacks_fire_additional_arrows" => {
                format!("Bow Attacks fire +{range} Additional Arrow")
            }
            "chance_to_fire_1_additional_projectile_%_with_rollover_with_bow_attacks" => {
                format!("{range}% chance to fire an additional Projectile")
            }
            "local_additional_attack_chain_chance_%" => {
                format!("{range}% chance to Chain an additional time")
            }
            "bow_rain_skills_number_of_arrows_+%" => {
                format!("Bow Rain Skills fire {range}% more Arrows")
            }
            "local_weapon_implicit_hidden_added_minimum_chaos_damage" => {
                format!("Adds {range} Min Chaos Damage")
            }
            "local_weapon_implicit_hidden_added_maximum_chaos_damage" => {
                format!("to {range} Max Chaos Damage")
            }
            "local_maximum_quality_+" => format!("+{range}% to Maximum Quality"),
            "projectile_attack_range_+%" => format!("{range}% Projectile Attack Range"),
            "number_of_marks_allowed_per_type" => format!("+{range} to Mark Limit"),
            "base_spirit_from_equipment" => format!("+{range} to Spirit"),
            "base_chaos_damage_resistance_%" => format!("+{range}% to Chaos Resistance"),
            "base_fire_damage_resistance_%" => format!("+{range}% to Fire Resistance"),
            "base_cold_damage_resistance_%" => format!("+{range}% to Cold Resistance"),
            "base_lightning_damage_resistance_%" => format!("+{range}% to Lightning Resistance"),
            "base_all_elemental_damage_resistance_%" => {
                format!("+{range}% to all Elemental Resistances")
            }
            "base_maximum_life" => format!("+{range} to Maximum Life"),
            "base_maximum_mana" => format!("+{range} to Maximum Mana"),
            "base_maximum_energy_shield" => format!("+{range} to Maximum Energy Shield"),
            "base_item_found_rarity_+%" => format!("{range}% increased Item Rarity"),
            "local_chance_to_chain_%" | "number_of_chains" => {
                format!("Chain +{range}")
            }
            other => {
                let clean = other
                    .replace("_+%", "%")
                    .replace("_%", "%")
                    .replace('_', " ");
                if st.min != 0 || st.max != 0 {
                    format!("{range} {clean}")
                } else {
                    clean
                }
            }
        };
        parts.push(nice);
    }
    if parts.is_empty() {
        format_implicit_id_fallback(imp_id)
    } else {
        parts.join(", ")
    }
}

fn format_implicit_id_fallback(imp_id: &str) -> String {
    imp_id
        .replace("BowImplicit", "")
        .replace("Implicit", "")
        .replace('_', " ")
        .trim()
        .to_string()
}

fn percent_encode_path(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn map_group_to_trade2_stat_hash(group: &str, base_item: &str) -> Option<&'static str> {
    let base_lo = base_item.to_ascii_lowercase();
    match group {
        "LocalPhysicalDamagePercent"
        | "LocalIncreasedPhysicalDamagePercent"
        | "LocalIncreasedPhysicalDamagePercentAndAccuracyRating" => Some("stat_1509134228"),
        "PhysicalDamage" | "LocalAddedPhysicalDamage" => Some("stat_1940865751"),
        "IncreasedAttackSpeed" => Some("stat_681332047"),
        "BaseLocalDefences" => Some("stat_4052037485"),
        "DefencesPercent" | "EnergyShieldPercent" | "BaseLocalDefencesAndDefencePercent" => {
            Some("stat_4015621042")
        }
        "BaseSpirit" | "IncreasedSpirit" => Some("stat_3981240776"),
        "IncreasedLife" => Some("stat_3299347043"),
        "IncreasedMana" => Some("stat_1050105434"),
        "FireResistance" => Some("stat_3372524247"),
        "ColdResistance" => Some("stat_4220027924"),
        "LightningResistance" => Some("stat_1671376347"),
        "ChaosResistance" => Some("stat_2923486259"),
        "IncreasedCastSpeed" | "CastSpeed" => Some("stat_2891184298"),
        "WeaponCasterDamagePrefix" | "SpellDamage" => Some("stat_2974417149"),
        "LightningDamage" | "GainExtraLightning" if base_lo.contains("wand") => {
            Some("stat_3278136794")
        }
        "IncreaseSocketedGemLevel" => {
            if base_lo.contains("trap") {
                Some("stat_239953100")
            } else if base_lo.contains("wand") {
                Some("stat_1545858329")
            } else {
                Some("stat_124131830")
            }
        }
        "SpellSkillLevel" => Some("stat_124131830"),
        "TrapSkillLevel" => Some("stat_239953100"),
        "LightningSpellLevel" => Some("stat_1545858329"),
        "IgniteMagnitude" => Some("stat_3791899485"),
        "AilmentMagnitude" => Some("stat_1303248024"),
        "BloodforgedHaunted" | "ApplyHauntedOnBlind" => Some("stat_2976823491"),
        "MapPackSizeIncrease" => Some("stat_2017682521"),
        "BreachMonsterQuantity" => Some("stat_1210760818"),
        "DeliriumMonsterSplinterIncrease" => Some("stat_3836551197"),
        "DeliriumPackSizeIncrease" => Some("stat_3465791711"),
        "RitualAdditionalReroll" => Some("stat_2500154144"),
        "AbyssAdditionalChance" => Some("stat_1070816711"),
        _ => None,
    }
}

fn estimate_min_roll_for_tag(mt: &StateModTag, pool: Option<&ModPool>) -> Option<i64> {
    if let Some(p) = pool {
        let mut candidates: Vec<&crate::data::repoe::ModDef> = p
            .all_mods
            .iter()
            .filter(|m| {
                m.side == mt.side
                    && (m.primary_group == mt.group || m.groups.iter().any(|g| g == &mt.group))
                    && m.tier <= mt.tier_max
                    && !m.stats.is_empty()
            })
            .collect();
        if !candidates.is_empty() {
            candidates.sort_by_key(|m| std::cmp::Reverse(m.tier));
            let lowest_ok = candidates[0];
            // For Adds # to # damage (2 stats: min & max), Trade2 filters on the average of min and max.
            if lowest_ok.stats.len() >= 2
                && lowest_ok.stats[0].id.contains("minimum")
                && lowest_ok.stats[1].id.contains("maximum")
            {
                let avg_min = (lowest_ok.stats[0].min + lowest_ok.stats[1].min) / 2;
                if avg_min > 0 {
                    return Some(avg_min);
                }
            }
            if let Some(st) = lowest_ok.stats.first() {
                if st.min > 0 {
                    return Some(st.min);
                }
            }
        }
    }
    None
}

fn prettify_preset_id(id: &str) -> String {
    id.split('_')
        .map(|w| match w {
            "poe2" => "PoE2".to_string(),
            "poe1" => "PoE1".to_string(),
            "es" => "ES".to_string(),
            "bis" => "BiS".to_string(),
            "t1" => "T1".to_string(),
            "pdps" => "pDPS".to_string(),
            "700pdps" => "700 pDPS".to_string(),
            "ilvl80" => "ilvl 80".to_string(),
            "as" => "AS".to_string(),
            "2p" => "2P".to_string(),
            "3p" => "3P".to_string(),
            "plus3" => "+3".to_string(),
            "plus4" => "+4".to_string(),
            "plus5" => "+5".to_string(),
            other => {
                let mut chars = other.chars();
                match chars.next() {
                    Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
                    None => String::new(),
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_restart_action_name(name: &str) -> bool {
    name.starts_with("Restart")
        || name.starts_with("Abandon")
        || name.contains("Restart Base")
}

fn default_sell_price_for_preset(id: &str, spec: &CraftSpec) -> f64 {
    if id.contains("gloves_haunted") {
        18.0
    } else if id.contains("gloves_katla_ignite_t1") {
        12.0
    } else if id.contains("gloves_katla_ignite") {
        8.0
    } else if id.contains("vile_robe_es_4mod") {
        35.0
    } else if id.contains("vile_robe_es") {
        15.0
    } else if id.contains("heavy_trap_1_0_bloodforged") {
        32.0
    } else if id.contains("heavy_trap_ilvl80") {
        12.0
    } else if id.contains("heavy_trap_plus5") {
        40.0
    } else if id.contains("heavy_trap") || id.contains("trap_700pdps") {
        10.0
    } else if id.contains("siphoning_wand") {
        50.0
    } else if id.contains("solar_amulet") {
        25.0
    } else if id.contains("ritual_tablet") {
        4.5
    } else if id.contains("delirium_tablet") {
        3.0
    } else if id.contains("abyss_tablet") {
        3.5
    } else if id.contains("breach_tablet") {
        2.5
    } else if id.contains("gemini_bow") {
        20.0
    } else if id.contains("catalyst_ring") {
        12.0
    } else if id.contains("es_helmet") {
        15.0
    } else if id.contains("evasion_chest") {
        18.0
    } else {
        ((spec.risk.budget.unwrap_or(10.0) * 1.4) * 100.0).round() / 100.0
    }
}
