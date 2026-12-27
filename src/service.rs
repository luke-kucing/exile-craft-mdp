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
use crate::data::spec::{BuyInBase, CraftSpec, CraftingMethod, GameMode, ItemRarity};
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
use crate::solver::policy_iteration::solve_policy_iteration;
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
}

fn default_playbook_rows() -> usize {
    24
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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProfitScanTarget {
    pub preset_id: String,
    pub sell_price: f64,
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
    #[serde(default)]
    pub uncorrupted_only: bool,
    #[serde(default)]
    pub spec: Option<CraftSpec>,
    #[serde(default)]
    pub repoe_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TradeSearchResponse {
    pub url: String,
    pub query_id: String,
    pub total: usize,
    pub cheapest_price: Option<String>,
    pub league: String,
    pub mapped_filters: Vec<String>,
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
            let Ok((repoe_dir, _)) = self.resolve_dataset_for_spec(&spec, None) else {
                continue;
            };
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
                if matches!(
                    base.item_class.as_str(),
                    "StackableCurrency"
                        | "Currency"
                        | "SkillGem"
                        | "SupportGem"
                        | "MetaGem"
                        | "Active Skill Gem"
                        | "Support Skill Gem"
                        | "UncutSkillGem"
                        | "UncutSupportGem"
                        | "UncutSpiritGem"
                        | "QuestItem"
                        | "HideoutDoodad"
                        | "Microtransaction"
                        | "MapFragment"
                        | "DivinationCard"
                        | "InstanceLocalItem"
                        | "PinnacleKey"
                        | "Omen"
                        | "SoulCore"
                        | "Rune"
                        | "Socketable"
                        | "ExpeditionLogbook"
                        | "VaultKey"
                        | "TrialCoin"
                        | "Barya"
                        | "Ultimatum"
                ) {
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

        let mut essences: Vec<String> = ds.essences.values().map(|e| e.name.clone()).collect();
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
            graph: MdpGraph,
            sol: crate::solver::policy_iteration::PolicySolution,
            total_expected: f64,
        }

        let mut evaluated: Vec<BaseResult> = bases
            .into_par_iter()
            .map(|b| -> Result<BaseResult> {
                let start_state = pool.state_from_buy_in_base(&b, &spec, track_w, track_h)?;
                let engine =
                    ActionEngine::new(&dataset, &pool, &spec, prices.clone(), start_state, b.cost);
                let graph = MdpGraph::build(&pool, &engine, start_state);
                let sol = solve_policy_iteration(&graph)?;
                let total_expected = b.cost + sol.start_cost(&graph);
                Ok(BaseResult {
                    base: b,
                    engine,
                    graph,
                    sol,
                    total_expected,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        evaluated.sort_by(|a, b| a.total_expected.total_cmp(&b.total_expected));
        let best = &evaluated[0];
        let warnings = best.engine.price_warnings(&pool);

        let budget = req.budget.or(spec.risk.budget);
        let rollouts = spec.risk.monte_carlo_rollouts.min(10_000);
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

        let playbook = extract_playbook(
            &best.graph,
            &best.sol.policy,
            &best.sol.values,
            &pool,
            &prices,
            req.max_policy_rows,
        );

        let (shopping_list, cost_by_milestone, expected_steps) = if req.include_analytics {
            let analytics = analyze_policy(&best.graph, &best.sol, &pool);
            let denom = analytics.total_attributed_cost.max(1e-12);
            let total_targets = pool.goal.targets.len();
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

        let state_cap = spec.risk.max_states;
        let entries = evaluated
            .iter()
            .map(|r| BuyInEntrySummary {
                name: r.base.name.clone(),
                buy_cost: r.base.cost,
                craft_ev: r.sol.start_cost(&r.graph),
                total_ev: r.total_expected,
                total_ev_formatted: prices.format_multi_currency(r.total_expected),
                states: r.graph.num_states(),
                edges: r.graph.num_edges(),
                state_capped: state_cap.map_or(false, |cap| r.graph.num_states() >= cap),
                first_action: r
                    .sol
                    .start_action_name(&r.graph)
                    .unwrap_or("GOAL")
                    .to_string(),
            })
            .collect();

        let (side_analysis, flip_opportunities) = extract_flip_arbitrage(
            &best.graph,
            &best.sol.policy,
            &best.sol.values,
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
            optimal_craft_ev: best.sol.start_cost(&best.graph),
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
        let pv = self.price_version.load(Ordering::Relaxed);
        let spec_key = serde_json::to_string(&spec).unwrap_or_default();
        let base_cache_key = format!("{pv}|{resolved_dir}|{spec_key}");
        let state_cache_key = format!("{base_cache_key}|{abs_state:?}");

        // 1. Check sub-10ms MDP value-vector cache: first the full-craft graph from `restart_state`,
        //    then a state-specific cached graph (for unreachable/exotic fractured states).
        let cached_opt: Option<Arc<CachedPolicy>> = {
            let cache = self.policy_cache.read().unwrap();
            cache
                .get(&base_cache_key)
                .filter(|c| c.graph.state_to_id.contains_key(&abs_state))
                .cloned()
                .or_else(|| cache.get(&state_cache_key).cloned())
        };

        let (cached_pol, cache_hit) = if let Some(hit) = cached_opt {
            (hit, true)
        } else {
            let base_entry = {
                let g = MdpGraph::build(&pool, &engine, restart_state);
                let s = solve_policy_iteration(&g)?;
                Arc::new(CachedPolicy {
                    graph: g,
                    values: s.values,
                })
            };
            {
                let mut cache = self.policy_cache.write().unwrap();
                if cache.len() >= 24 {
                    cache.clear();
                }
                cache.insert(base_cache_key.clone(), Arc::clone(&base_entry));
            }
            if base_entry.graph.state_to_id.contains_key(&abs_state) {
                (base_entry, false)
            } else {
                let g = MdpGraph::build(&pool, &engine, abs_state);
                let s = solve_policy_iteration(&g)?;
                let st_entry = Arc::new(CachedPolicy {
                    graph: g,
                    values: s.values,
                });
                let mut cache = self.policy_cache.write().unwrap();
                if cache.len() >= 24 {
                    cache.clear();
                }
                cache.insert(state_cache_key, Arc::clone(&st_entry));
                (st_entry, false)
            }
        };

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

    pub fn profit_scan(&self, req: &ProfitScanRequest) -> Result<ProfitScanResponse> {
        let t0 = Instant::now();
        let presets = self.list_presets()?;
        let preset_map: HashMap<String, PresetSummary> = presets
            .iter()
            .cloned()
            .map(|p| (p.id.clone(), p))
            .collect();

        let targets: Vec<ProfitScanTarget> = if req.targets.is_empty() {
            presets
                .iter()
                .filter(|p| p.game == GameMode::Poe2)
                .map(|p| ProfitScanTarget {
                    preset_id: p.id.clone(),
                    sell_price: p.suggested_sell_price,
                    budget: p.spec.risk.budget,
                })
                .collect()
        } else {
            req.targets.clone()
        };

        let prices = self.current_price_table();
        let max_states = req.max_states.clamp(1_000, 35_000);

        let mut rows: Vec<ProfitScanRow> = targets
            .par_iter()
            .filter_map(|t| {
                let preset = preset_map.get(&t.preset_id)?;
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

                    let mut best_tuple = None;
                    let mut best_total = f64::INFINITY;
                    for b in bases {
                        let start = pool.state_from_buy_in_base(&b, &spec, track_w, track_h)?;
                        let eng = ActionEngine::new(
                            &dataset,
                            &pool,
                            &spec,
                            prices.clone(),
                            start,
                            b.cost,
                        );
                        let g = MdpGraph::build(&pool, &eng, start);
                        let s = solve_policy_iteration(&g)?;
                        let tot = b.cost + s.start_cost(&g);
                        if tot < best_total {
                            best_total = tot;
                            best_tuple = Some((b, eng, g, s));
                        }
                    }
                    let (best_base, best_eng, graph, sol) =
                        best_tuple.ok_or_else(|| anyhow!("no valid buy-in bases"))?;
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
                        expected_profit: f64::NEG_INFINITY,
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
            let g = MdpGraph::build(pool, engine, restart_state);
            let s = solve_policy_iteration(&g)?;
            Arc::new(CachedPolicy {
                graph: g,
                values: s.values,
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
            let g = MdpGraph::build(pool, engine, abs_state);
            let s = solve_policy_iteration(&g)?;
            let st_entry = Arc::new(CachedPolicy {
                graph: g,
                values: s.values,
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

            if req.action_name.starts_with("Restart from") {
                item = build_concrete_base_item(&pool, &spec, &base);
                action_cost = base.cost;
                summary_diff = format!("Restarted on fresh {}", base.name);
            } else if req.interactive_reveal
                && (req.action_name.contains("Desecrate")
                    || req.action_name.contains("Ancient")
                    || req.action_name.contains("Veiled"))
            {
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
            if act_name.starts_with("Restart from") {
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

    pub fn create_trade_search_link(&self, req: &TradeSearchRequest) -> Result<TradeSearchResponse> {
        use std::process::Command;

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
        let out = Command::new("curl")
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

        // Optionally fetch the #1 cheapest listing price if at least 1 listing exists
        let mut cheapest_price = None;
        if let Some(first_id) = resp_json
            .get("result")
            .and_then(|r| r.as_array())
            .and_then(|arr| arr.first())
            .and_then(|v| v.as_str())
        {
            let fetch_url = format!(
                "https://www.pathofexile.com/api/trade2/fetch/{first_id}?query={qid}&realm=poe2"
            );
            if let Ok(fout) = Command::new("curl")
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
                        if let Some(pr) = fj
                            .get("result")
                            .and_then(|r| r.as_array())
                            .and_then(|a| a.first())
                            .and_then(|x| x.get("listing"))
                            .and_then(|l| l.get("price"))
                        {
                            let amt = pr.get("amount").and_then(|a| a.as_f64());
                            let cur = pr.get("currency").and_then(|c| c.as_str());
                            if let (Some(a), Some(c)) = (amt, cur) {
                                let short_c = match c {
                                    "divine" => "d",
                                    "chaos" => "c",
                                    "exalted" => "ex",
                                    "mirror" => " mirror",
                                    other => other,
                                };
                                cheapest_price = if (a - a.round()).abs() < 1e-6 {
                                    Some(format!("{}{}", a.round() as i64, short_c))
                                } else {
                                    Some(format!("{a:.1}{short_c}"))
                                };
                            }
                        }
                    }
                }
            }
        }

        let url = format!("https://www.pathofexile.com/trade2/search/poe2/{encoded_league}/{qid}");
        Ok(TradeSearchResponse {
            url,
            query_id: qid,
            total,
            cheapest_price,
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
    if st.abyss_mark == 1 {
        status_flags.push("Abyssal Mark (Prefix)".to_string());
    } else if st.abyss_mark == 2 {
        status_flags.push("Abyssal Mark (Suffix)".to_string());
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

    let max_hits = pool.goal.targets.len();
    let mut selected: Vec<usize> = Vec::new();
    let per_milestone = (max_rows / (max_hits.max(1))).clamp(4, 6);
    for hits in 0..max_hits {
        let mut group: Vec<usize> = reachable_order
            .iter()
            .copied()
            .filter(|&sid| pool.goal.target_hits(&graph.states[sid]) == hits)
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

        if hits == pool.goal.target_hits(&graph.states[graph.start_id]) {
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
                "Repeat ~{avg_tries:.1}x on avg (~{:.2}{unit} to advance)",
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
            milestone_hits: pool.goal.target_hits(st),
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
        if req_p != 0 && req_s != 0 && !st.has_any_fractured() && !st.has_unrevealed_marks() {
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
        let hits = pool.goal.target_hits(st);
        let savings = optimal_from_scratch_ev - v;
        if hits >= 1
            && st.blocked_target_mask == 0
            && !st.has_unrevealed_marks()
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

    let total_targets = pool.goal.targets.len();
    let flip_opportunities: Vec<FlipOpportunityRow> = flip_ids
        .into_iter()
        .take(8)
        .map(|sid| {
            let st = &graph.states[sid];
            let v = values[sid];
            let hits = pool.goal.target_hits(st);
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
        let pmin = props
            .get("physical_damage_min")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let pmax = props
            .get("physical_damage_max")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let attack_time = props
            .get("attack_time")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        if pmax > 0.0 && attack_time > 0.0 {
            let aps = 1000.0 / attack_time;
            let pdps = ((pmin + pmax) / 2.0) * aps;
            summary_parts.push(format!(
                "{:.0}–{:.0} @ {:.2} APS ({:.1} base pDPS)",
                pmin, pmax, aps, pdps
            ));
            score = pdps * 10.0 + req_level as f64;
        }
        let crit = props
            .get("critical_strike_chance")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        if crit > 0.0 && (crit - 500.0).abs() > 1.0 {
            summary_parts.push(format!("{:.2}% Crit", crit / 100.0));
        }
        let es = props
            .get("energy_shield")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0);
        let ar = props.get("armour").and_then(|v| v.as_f64()).unwrap_or(0.0);
        let ev = props.get("evasion").and_then(|v| v.as_f64()).unwrap_or(0.0);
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
    } else {
        spec.risk.budget.unwrap_or(10.0) * 1.4
    }
}
