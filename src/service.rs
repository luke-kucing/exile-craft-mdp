use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Instant;

use anyhow::{Context, Result, anyhow};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::data::repoe::{AffixSide, ExchangeRates, ModStat, PriceTable, RepoeDataset};
use crate::data::spec::{BuyInBase, CraftSpec, CraftingMethod, GameMode, ItemRarity};
use crate::data::sync::{PriceSource, load_or_fetch_live_prices};
use crate::engine::actions::ActionEngine;
use crate::engine::clipboard::{
    NextActionAdvice, abstract_concrete_item, advise_exact_next_action, parse_clipboard_item,
};
use crate::engine::mod_pool::ModPool;
use crate::engine::state::{
    ConcreteItem, CraftState, CraftedSlot, DesecratedSlot, LOCK_PREFIXES, LOCK_SUFFIXES,
};
use crate::solver::analytics::{ActionUsage, analyze_policy};
use crate::solver::graph::{IndexedTransition, MdpGraph};
use crate::solver::policy_iteration::solve_policy_iteration;
use crate::solver::profiler::{PolicyProfile, profile_budget_policy, profile_stationary_policy};
use crate::solver::risk::{solve_budget_survival, solve_risk_averse};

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
                let entry = BaseItemCatalogEntry {
                    name: base.name.clone(),
                    item_class: base.item_class.clone(),
                    tags: base.tags.clone(),
                    repoe_dir: rel.clone(),
                    essences: essences.clone(),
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
