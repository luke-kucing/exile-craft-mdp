use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;

use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Deserializer, Serialize};

/// Affix side in Path of Exile 1 & 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AffixSide {
    Prefix,
    Suffix,
}

/// Raw RePoE `base_items.json` entry.
/// Compatible with both PoE1 and PoE2 exports from `repoe-fork/repoe`.
#[derive(Debug, Clone, Deserialize)]
pub struct RawBaseItem {
    pub name: String,
    #[serde(default)]
    pub domain: String,
    #[serde(default)]
    pub item_class: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub release_state: Option<String>,
    #[serde(default)]
    pub implicits: Vec<String>,
    #[serde(default)]
    pub properties: Option<serde_json::Value>,
    #[serde(default)]
    pub requirements: Option<serde_json::Value>,
}

/// Raw RePoE `spawn_weights` entry (order matters: first matching tag wins).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SpawnWeight {
    pub tag: String,
    pub weight: u32,
}

/// Raw RePoE stat range entry.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModStat {
    pub id: String,
    #[serde(default)]
    pub min: i64,
    #[serde(default)]
    pub max: i64,
}

/// Deserializes either `"group": "Foo"` (older RePoE) or `"groups": ["Foo", ...]` (newer RePoE).
fn deserialize_groups<'de, D>(deserializer: D) -> std::result::Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(String),
        Many(Vec<String>),
    }
    match Option::<OneOrMany>::deserialize(deserializer)? {
        Some(OneOrMany::One(s)) => Ok(vec![s]),
        Some(OneOrMany::Many(v)) => Ok(v),
        None => Ok(Vec::new()),
    }
}

/// Raw RePoE `mods.json` entry.
#[derive(Debug, Clone, Deserialize)]
pub struct RawMod {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub domain: String,
    #[serde(default)]
    pub generation_type: String,
    #[serde(default, alias = "group", deserialize_with = "deserialize_groups")]
    pub groups: Vec<String>,
    #[serde(default)]
    pub implicit_tags: Vec<String>,
    #[serde(default)]
    pub is_essence_only: bool,
    #[serde(default)]
    pub required_level: u32,
    #[serde(default)]
    pub spawn_weights: Vec<SpawnWeight>,
    #[serde(default)]
    pub stats: Vec<ModStat>,
    /// Optional explicit tier metadata (present in some PoE2 community datasets).
    #[serde(default)]
    pub tier: Option<u32>,
    /// Optional domain flag for desecrated / veiled reveal pools.
    #[serde(default)]
    pub is_desecrated: bool,
    /// Optional domain flag for PoE2 1.0.0 Bloodvial exclusive Bloodforged suffix pool.
    #[serde(default)]
    pub is_bloodforged: bool,
}

/// Exact PoE1 / PoE2 essence behavior classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EssenceBehavior {
    /// PoE1 Essence: wipes unlocked mods on Normal/Rare, guarantees essence mod + 3 random mods.
    #[default]
    Poe1Reroll,
    /// PoE2 Lesser/Normal/Greater Essence: upgrades a Magic item -> Rare while adding the guaranteed mod (no removal).
    Poe2MagicUpgrade,
    /// PoE2 Perfect/Corrupted Essence: ONLY works on Rare items; ALWAYS removes 1 random non-fractured mod
    /// (steerable via Sinistral/Dextral Crystallisation Omens) and adds the guaranteed essence mod.
    Poe2PerfectSwap,
}

/// Raw RePoE-compatible essence entry.
#[derive(Debug, Clone, Deserialize)]
pub struct RawEssence {
    pub name: String,
    #[serde(default)]
    pub tier: u32,
    #[serde(default)]
    pub mods: HashMap<String, String>,
    /// Legacy boolean flag (kept for backward compatibility; superseded by `behavior`).
    #[serde(default)]
    pub is_poe2_targeted: bool,
    /// Explicit essence mechanic (`poe1_reroll`, `poe2_magic_upgrade`, or `poe2_perfect_swap`).
    #[serde(default)]
    pub behavior: Option<EssenceBehavior>,
}

impl RawEssence {
    pub fn resolved_behavior(&self, is_poe2: bool) -> EssenceBehavior {
        if let Some(b) = self.behavior {
            return b;
        }
        if !is_poe2 && !self.is_poe2_targeted {
            return EssenceBehavior::Poe1Reroll;
        }
        let lower = self.name.to_ascii_lowercase();
        if lower.contains("perfect") || lower.contains("corrupted") || self.tier >= 4 {
            EssenceBehavior::Poe2PerfectSwap
        } else {
            EssenceBehavior::Poe2MagicUpgrade
        }
    }
}

/// Pluggable community weight overlay for PoE2 (e.g., Prohibited Library / PoE2DB exports).
///
/// Supports overriding weights by:
/// 1. Exact `mod_id` -> weight
/// 2. `item_tag` -> (`mod_id` -> weight)
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct WeightOverlay {
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub global_weights: HashMap<String, u32>,
    #[serde(default)]
    pub by_tag: HashMap<String, HashMap<String, u32>>,
}

/// Live or snapshot exchange rates for formatting costs across Divines, Chaos, and Exalts.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ExchangeRates {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub league: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub synced_at_unix: Option<u64>,
    /// How many Exalted Orbs equal 1 Divine Orb (e.g., 280.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exalt_per_div: Option<f64>,
    /// How many Chaos Orbs equal 1 Divine Orb (e.g., 28.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chaos_per_div: Option<f64>,
    /// How many Exalted Orbs equal 1 Chaos Orb (e.g., 10.0).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exalt_per_chaos: Option<f64>,
}

/// Currency and crafting material price table, normalized to a single unit (e.g. Divines or Exalts).
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct PriceTable {
    #[serde(default = "default_unit")]
    pub unit: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exchange_rates: Option<ExchangeRates>,
    #[serde(default)]
    pub prices: BTreeMap<String, f64>,
}

fn default_unit() -> String {
    "div".to_string()
}

impl PriceTable {
    pub fn from_json_str(json: &str) -> Result<Self> {
        let table: PriceTable =
            serde_json::from_str(json).context("failed to parse price table JSON")?;
        Ok(table)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read price table at {}", path.display()))?;
        Self::from_json_str(&text)
            .with_context(|| format!("failed to parse price table JSON at {}", path.display()))
    }

    pub fn get(&self, key: &str) -> Result<f64> {
        self.prices
            .get(key)
            .copied()
            .ok_or_else(|| anyhow!("missing price for currency/item '{key}' in price table"))
    }

    pub fn get_or(&self, key: &str, default: f64) -> f64 {
        self.prices.get(key).copied().unwrap_or(default)
    }

    /// Infer `(chaos_per_div, exalt_per_div)` from explicit `exchange_rates` or inverse orb prices.
    pub fn inferred_rates(&self) -> (Option<f64>, Option<f64>) {
        let c_per_d = self
            .exchange_rates
            .as_ref()
            .and_then(|r| r.chaos_per_div)
            .or_else(|| {
                self.prices
                    .get("chaos_orb")
                    .copied()
                    .filter(|&v| v > 0.0)
                    .map(|v| 1.0 / v)
            });
        let ex_per_d = self
            .exchange_rates
            .as_ref()
            .and_then(|r| r.exalt_per_div)
            .or_else(|| {
                self.prices
                    .get("exalted_orb")
                    .copied()
                    .filter(|&v| v > 0.0)
                    .map(|v| 1.0 / v)
            });
        (c_per_d, ex_per_d)
    }

    /// Format a Divine-denominated cost with live Chaos / Exalt equivalents when rates are known.
    pub fn format_multi_currency(&self, amount: f64) -> String {
        if self.unit != "div" || !amount.is_finite() {
            return format!("{amount:.2}{}", self.unit);
        }
        let (c_per_d, ex_per_d) = self.inferred_rates();
        match (c_per_d, ex_per_d) {
            (Some(c), Some(ex)) => {
                format!("{amount:.2}div (~{:.0}c / ~{:.0}ex)", amount * c, amount * ex)
            }
            (Some(c), None) => format!("{amount:.2}div (~{:.0}c)", amount * c),
            (None, Some(ex)) => format!("{amount:.2}div (~{:.0}ex)", amount * ex),
            (None, None) => format!("{amount:.2}div"),
        }
    }
}

/// Normalized base item ready for the crafting engine.
#[derive(Debug, Clone)]
pub struct BaseItem {
    pub id: String,
    pub name: String,
    pub domain: String,
    pub item_class: String,
    pub tags: Vec<String>,
    pub tag_set: HashSet<String>,
    pub release_state: Option<String>,
    pub implicits: Vec<String>,
    pub properties: Option<serde_json::Value>,
    pub requirements: Option<serde_json::Value>,
}

/// Normalized modifier with computed tier ranking within its group on a given base.
#[derive(Debug, Clone)]
pub struct ModDef {
    pub id: String,
    pub name: String,
    pub side: AffixSide,
    pub primary_group: String,
    pub groups: Vec<String>,
    pub tags: Vec<String>,
    pub required_level: u32,
    pub weight: u32,
    pub is_essence_only: bool,
    pub is_desecrated: bool,
    pub is_bloodforged: bool,
    pub domain: String,
    pub stats: Vec<ModStat>,
    /// 1 = highest tier (highest `required_level` in group), 2 = second highest, etc.
    pub tier: u32,
}

/// Full loaded RePoE dataset (+ optional PoE2 community weight overlay).
#[derive(Debug, Clone)]
pub struct RepoeDataset {
    pub base_items: HashMap<String, BaseItem>,
    pub raw_mods: HashMap<String, RawMod>,
    pub essences: HashMap<String, RawEssence>,
    pub weight_overlay: Option<WeightOverlay>,
}

impl RepoeDataset {
    /// Build a `RepoeDataset` directly from in-memory JSON strings (shared by both native disk
    /// loading and client-side WASM hydration). Preserves exact PoE2 1.0 Bloodforged normalization,
    /// overlay merging with native Bloodforged deduplication, and community weight overlays.
    pub fn load_from_json_strs(
        base_items_json: &str,
        mods_json: &str,
        essences_json: Option<&str>,
        overlay_mods_json: Option<&str>,
        overlay_essences_json: Option<&str>,
        weights_json: Option<&str>,
    ) -> Result<Self> {
        let raw_bases: HashMap<String, RawBaseItem> =
            serde_json::from_str(base_items_json).context("failed to parse base_items JSON")?;

        let mut base_items = HashMap::with_capacity(raw_bases.len());
        for (id, raw) in raw_bases {
            let tag_set: HashSet<String> = raw.tags.iter().cloned().collect();
            base_items.insert(
                id.clone(),
                BaseItem {
                    id,
                    name: raw.name,
                    domain: raw.domain,
                    item_class: raw.item_class,
                    tags: raw.tags,
                    tag_set,
                    release_state: raw.release_state,
                    implicits: raw.implicits,
                    properties: raw.properties,
                    requirements: raw.requirements,
                },
            );
        }

        let mut raw_mods: HashMap<String, RawMod> =
            serde_json::from_str(mods_json).context("failed to parse mods JSON")?;

        let mut essences: HashMap<String, RawEssence> = match essences_json {
            Some(txt) if !txt.trim().is_empty() => {
                serde_json::from_str(txt).context("failed to parse essences JSON")?
            }
            _ => HashMap::new(),
        };

        // Normalize PoE2 1.0.0 `domain == "conquerors"` / `"bloodforged"` mods so `is_bloodforged`
        // is consistently set on native upstream RePoE datasets as well as sample/overlay datasets.
        for m in raw_mods.values_mut() {
            if m.domain == "conquerors" || m.domain == "bloodforged" {
                m.is_bloodforged = true;
            }
        }

        // When loading a large upstream RePoE dataset that lacks 1.0.0 Essences or Bloodforged pools
        // (e.g. `data/live/repoe`), automatically merge curated PoE2 1.0.0 overlays if provided!
        // Never inject synthetic `Bloodforged*Overlay` placeholders when the dataset already provides
        // the real PoE2 1.0.0 `domain == "conquerors"` / `"bloodforged"` pool (prevents duplicate
        // Haunted / Crit Cull / Impale entries and weight-scale distortion).
        let has_native_bloodforged = raw_mods
            .values()
            .any(|m| m.is_bloodforged || m.domain == "bloodforged" || m.domain == "conquerors");
        if raw_mods.len() > 500 && (essences.is_empty() || !has_native_bloodforged) {
            if let Some(txt) = overlay_mods_json
                && let Ok(ov_mods) = serde_json::from_str::<HashMap<String, RawMod>>(txt)
            {
                for (k, v) in ov_mods {
                    if has_native_bloodforged
                        && (v.is_bloodforged || v.domain == "bloodforged")
                    {
                        continue;
                    }
                    raw_mods.entry(k).or_insert(v);
                }
            }
            if essences.is_empty()
                && let Some(txt) = overlay_essences_json
                && let Ok(ov_ess) = serde_json::from_str::<HashMap<String, RawEssence>>(txt)
            {
                for (k, v) in ov_ess {
                    essences.entry(k).or_insert(v);
                }
            }
        }

        let weight_overlay = match weights_json {
            Some(txt) if !txt.trim().is_empty() => {
                let overlay: WeightOverlay =
                    serde_json::from_str(txt).context("failed to parse weight overlay JSON")?;
                Some(overlay)
            }
            _ => None,
        };

        Ok(Self {
            base_items,
            raw_mods,
            essences,
            weight_overlay,
        })
    }

    /// Returns true if an upstream PoE2 RePoE dataset uses uniform placeholder weights (`<= 1`).
    pub fn has_placeholder_weights(&self) -> bool {
        self.raw_mods.len() > 500
            && !self
                .raw_mods
                .values()
                .filter(|m| m.domain == "item")
                .flat_map(|m| m.spawn_weights.iter())
                .any(|sw| sw.weight > 1)
    }

    /// Load RePoE JSON files from a directory (`base_items.json`, `mods.json`, optional `essences.json`)
    /// and an optional community weight overlay (`poe2_weights.json` or explicit path).
    pub fn load(repoe_dir: &Path, weight_overlay_path: Option<&Path>) -> Result<Self> {
        let base_items_path = repoe_dir.join("base_items.json");
        let mods_path = repoe_dir.join("mods.json");
        let essences_path = repoe_dir.join("essences.json");

        let base_items_txt = fs::read_to_string(&base_items_path)
            .with_context(|| format!("failed to read {}", base_items_path.display()))?;
        let mods_txt = fs::read_to_string(&mods_path)
            .with_context(|| format!("failed to read {}", mods_path.display()))?;
        let essences_txt = if essences_path.exists() {
            Some(
                fs::read_to_string(&essences_path)
                    .with_context(|| format!("failed to read {}", essences_path.display()))?,
            )
        } else {
            None
        };

        let overlay_roots = [
            repoe_dir.to_path_buf(),
            repoe_dir.join("../overlays"),
            repoe_dir.join("../../data/overlays"),
            std::path::PathBuf::from("data/overlays"),
        ];
        let mut overlay_mods_txt = None;
        let mut overlay_essences_txt = None;
        for root in &overlay_roots {
            let ov_mods_path = root.join("poe2_1_0_overlay_mods.json");
            let ov_ess_path = root.join("poe2_1_0_overlay_essences.json");
            if ov_mods_path.exists() {
                overlay_mods_txt = fs::read_to_string(&ov_mods_path).ok();
                if ov_ess_path.exists() {
                    overlay_essences_txt = fs::read_to_string(&ov_ess_path).ok();
                }
                break;
            }
        }

        let explicit_weights_txt = if let Some(path) = weight_overlay_path {
            Some(
                fs::read_to_string(path)
                    .with_context(|| format!("failed to read weight overlay {}", path.display()))?,
            )
        } else {
            None
        };

        let mut ds = Self::load_from_json_strs(
            &base_items_txt,
            &mods_txt,
            essences_txt.as_deref(),
            overlay_mods_txt.as_deref(),
            overlay_essences_txt.as_deref(),
            explicit_weights_txt.as_deref(),
        )?;

        if weight_overlay_path.is_none() && ds.has_placeholder_weights() {
            for root in &overlay_roots {
                let wp = root.join("poe2_1_0_weights.json");
                if wp.exists()
                    && let Ok(txt) = fs::read_to_string(&wp)
                    && let Ok(ov) = serde_json::from_str::<WeightOverlay>(&txt)
                {
                    ds.weight_overlay = Some(ov);
                    break;
                }
            }
        }

        Ok(ds)
    }

    /// Look up a base item by exact ID (e.g. `Metadata/Items/Rings/BreachRing`) or exact display name (case-insensitive).
    pub fn find_base(&self, query: &str) -> Result<&BaseItem> {
        if let Some(b) = self.base_items.get(query) {
            return Ok(b);
        }
        let q_lower = query.to_ascii_lowercase();
        self.base_items
            .values()
            .find(|b| b.name.to_ascii_lowercase() == q_lower)
            .ok_or_else(|| anyhow!("base item '{query}' not found in RePoE base_items.json"))
    }

    /// Resolve the exact PoE spawn weight of a mod on a given base item.
    ///
    /// Follows exact PoE / RePoE semantics:
    /// 1. Walk `spawn_weights` in order and find the weight of the **first** tag present in `base.tag_set`.
    ///    If `0` (or no tag matches), the mod CANNOT spawn on this base (`0`).
    /// 2. If spawnable (`base_sw > 0`) and a community weight overlay is loaded, override with
    ///    `overlay.by_tag[tag][mod_id]` (first matching tag) or `overlay.global_weights[mod_id]`.
    pub fn resolve_spawn_weight(&self, mod_id: &str, raw: &RawMod, base: &BaseItem) -> u32 {
        let mut base_sw = 0u32;
        for sw in &raw.spawn_weights {
            if base.tag_set.contains(&sw.tag) {
                base_sw = sw.weight;
                break;
            }
        }
        if base_sw == 0 {
            return 0;
        }
        if let Some(overlay) = &self.weight_overlay {
            for tag in &base.tags {
                if let Some(tag_map) = overlay.by_tag.get(tag)
                    && let Some(&w) = tag_map.get(mod_id)
                {
                    return w;
                }
            }
            if let Some(&w) = overlay.global_weights.get(mod_id) {
                return w;
            }
        }
        base_sw
    }

    /// Materialize all eligible prefix/suffix mods for a specific base item and item level,
    /// computing T1/T2/... tier ranks within each `(side, primary_group)` family.
    pub fn mods_for_base(&self, base: &BaseItem, ilvl: u32, include_desecrated: bool) -> Vec<ModDef> {
        let mut candidates: Vec<ModDef> = Vec::new();

        for (mod_id, raw) in &self.raw_mods {
            let side = match raw.generation_type.as_str() {
                "prefix" => AffixSide::Prefix,
                "suffix" => AffixSide::Suffix,
                _ => continue,
            };

            let is_desecrated = raw.is_desecrated
                || raw.domain == "desecrated"
                || raw.domain == "veiled"
                || raw.domain == "unveiled";

            let is_bloodforged = raw.is_bloodforged
                || raw.domain == "bloodforged"
                || raw.domain == "conquerors";

            if is_desecrated && !include_desecrated {
                continue;
            }

            // Standard item mods must match base domain (usually "item") unless desecrated/veiled/bloodforged.
            if !is_desecrated
                && !is_bloodforged
                && !raw.domain.is_empty()
                && !base.domain.is_empty()
                && raw.domain != base.domain
            {
                continue;
            }

            let weight = self.resolve_spawn_weight(mod_id, raw, base);
            if weight == 0 {
                if !raw.is_essence_only {
                    continue;
                }
                let reachable_via_essence = self.essences.values().any(|ess| {
                    ess.mods.iter().any(|(k, target_id)| {
                        target_id == mod_id
                            && (k.eq_ignore_ascii_case(&base.item_class)
                                || k == "default"
                                || base.tags.iter().any(|t| t.eq_ignore_ascii_case(k)))
                    })
                });
                if !reachable_via_essence {
                    continue;
                }
            }

            let primary_group = raw
                .groups
                .first()
                .cloned()
                .unwrap_or_else(|| mod_id.clone());

            candidates.push(ModDef {
                id: mod_id.clone(),
                name: raw.name.clone(),
                side,
                primary_group,
                groups: raw.groups.clone(),
                tags: raw.implicit_tags.clone(),
                required_level: raw.required_level,
                weight,
                is_essence_only: raw.is_essence_only,
                is_desecrated,
                is_bloodforged,
                domain: raw.domain.clone(),
                stats: raw.stats.clone(),
                tier: raw.tier.unwrap_or(0),
            });
        }

        // Compute deterministic T1 (highest req_ilvl / highest stat max) .. Tn ranks per (side, primary_group)
        // BEFORE filtering by `ilvl`, so sub-82 bases never shift lower tiers upward (e.g. T2 -> T1)!
        let mut by_group: HashMap<(AffixSide, String), Vec<usize>> = HashMap::new();
        for (idx, m) in candidates.iter().enumerate() {
            if !m.is_essence_only && !m.is_desecrated && !m.is_bloodforged {
                by_group
                    .entry((m.side, m.primary_group.clone()))
                    .or_default()
                    .push(idx);
            }
        }

        for indices in by_group.values_mut() {
            indices.sort_by(|&a, &b| {
                let ma = &candidates[a];
                let mb = &candidates[b];
                mb.required_level
                    .cmp(&ma.required_level)
                    .then_with(|| {
                        let sa = ma.stats.first().map(|s| s.max).unwrap_or(0);
                        let sb = mb.stats.first().map(|s| s.max).unwrap_or(0);
                        sb.cmp(&sa)
                    })
                    .then_with(|| ma.id.cmp(&mb.id))
            });
            for (rank, &idx) in indices.iter().enumerate() {
                if candidates[idx].tier == 0 {
                    candidates[idx].tier = (rank as u32) + 1;
                }
            }
        }

        // Filter out mods whose required_level exceeds the item's ilvl AFTER global tier ranks are fixed.
        candidates.retain(|m| m.required_level <= ilvl);

        // Assign tier 1 to essence/desecrated mods lacking explicit tier.
        for m in &mut candidates {
            if m.tier == 0 {
                m.tier = 1;
            }
        }

        candidates.sort_by(|a, b| a.id.cmp(&b.id));
        candidates
    }
}
