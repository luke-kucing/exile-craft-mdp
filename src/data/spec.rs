use std::fs;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::data::repoe::AffixSide;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GameMode {
    Poe1,
    Poe2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ItemRarity {
    Normal,
    Magic,
    Rare,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CraftSpec {
    pub game: GameMode,
    pub base_item: String,
    pub ilvl: u32,
    #[serde(default)]
    pub buy_in_bases: Vec<BuyInBase>,
    #[serde(default)]
    pub recombinator_donors: Vec<RecombinatorDonor>,
    pub goal: GoalSpec,
    #[serde(default)]
    pub enabled_methods: Vec<CraftingMethod>,
    #[serde(default)]
    pub essences: Vec<String>,
    #[serde(default)]
    pub salvage_rules: Vec<SalvageRule>,
    #[serde(default)]
    pub risk: RiskSpec,
    /// Opt-in escape hatch to allow removed pre-1.0 PoE2 methods (Recombinator / Homogenising)
    /// for historical comparison benchmarks. Rejected by default in PoE2 1.0.0+.
    #[serde(default)]
    pub allow_legacy_methods: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BuyInBase {
    pub name: String,
    pub cost: f64,
    #[serde(default)]
    pub rarity: Option<ItemRarity>,
    #[serde(default)]
    pub initial_mods: Vec<InitialModSpec>,
}

/// Donor item available on trade for PoE2 Recombinator merges (e.g., cheap 1-mod T1 Flat ES or T1 %ES base).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RecombinatorDonor {
    pub name: String,
    pub cost: f64,
    pub group: String,
    pub side: Option<AffixSide>,
    #[serde(default = "default_tier_one")]
    pub tier_max: u32,
    /// Optional explicit base success probability override for combining this donor with another 1-mod item.
    /// If omitted, derived automatically from RePoE mod weights (Prohibited Library power-law curve).
    #[serde(default)]
    pub base_success_prob_override: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InitialModSpec {
    pub group: String,
    pub side: Option<AffixSide>,
    #[serde(default = "default_tier_one")]
    pub tier_max: u32,
    #[serde(default)]
    pub fractured: bool,
    #[serde(default)]
    pub desecrated: bool,
    #[serde(default)]
    pub crafted: bool,
}

fn default_tier_one() -> u32 {
    1
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GoalSpec {
    /// Required target clauses (all must be satisfied).
    #[serde(default)]
    pub all_of: Vec<TargetClause>,
    /// Optional K-of-N groups (e.g., "at least 2 of Fire/Cold/Lightning/Chaos Res >= T2").
    #[serde(default)]
    pub at_least_groups: Vec<AtLeastGroup>,
    #[serde(default)]
    pub min_open_prefixes: u8,
    #[serde(default)]
    pub min_open_suffixes: u8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AtLeastGroup {
    pub k: usize,
    pub of: Vec<TargetClause>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TargetClause {
    pub group: String,
    #[serde(default)]
    pub side: Option<AffixSide>,
    /// Maximum acceptable tier number (1 = T1 only, 2 = T1 or T2, etc.).
    #[serde(default = "default_tier_one")]
    pub tier_max: u32,
    /// Optional explicit minimum `required_level` override.
    #[serde(default)]
    pub min_required_level: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SalvageRule {
    pub name: String,
    pub min_target_hits: usize,
    pub value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RiskSpec {
    #[serde(default)]
    pub budget: Option<f64>,
    #[serde(default = "default_budget_buckets")]
    pub budget_buckets: usize,
    #[serde(default = "default_risk_lambda")]
    pub risk_aversion_lambda: f64,
    #[serde(default = "default_rollouts")]
    pub monte_carlo_rollouts: usize,
    #[serde(default = "default_sensitivity_pct")]
    pub weight_sensitivity_pct: f64,
    #[serde(default = "default_sensitivity_trials")]
    pub weight_sensitivity_trials: usize,
    /// Optional safety cap on MDP graph states (prevents runaway state explosion in GUIs/CLIs).
    #[serde(default)]
    pub max_states: Option<usize>,
    /// For PoE2 Precursor Tablets, enable 3-to-1 Reforging Bench recycling of bricked Rare tablets
    /// (3 bricked tablets -> 1 fresh Normal tablet, reducing effective Rare reset cost by 1/3).
    #[serde(default = "default_true")]
    pub tablet_3_to_1_recycle: bool,
}

fn default_true() -> bool {
    true
}
fn default_budget_buckets() -> usize {
    100
}
fn default_risk_lambda() -> f64 {
    0.05
}
fn default_rollouts() -> usize {
    10_000
}
fn default_sensitivity_pct() -> f64 {
    15.0
}
fn default_sensitivity_trials() -> usize {
    25
}

impl Default for RiskSpec {
    fn default() -> Self {
        Self {
            budget: None,
            budget_buckets: default_budget_buckets(),
            risk_aversion_lambda: default_risk_lambda(),
            monte_carlo_rollouts: default_rollouts(),
            weight_sensitivity_pct: default_sensitivity_pct(),
            weight_sensitivity_trials: default_sensitivity_trials(),
            max_states: None,
            tablet_3_to_1_recycle: true,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CraftingMethod {
    // Normal -> Magic -> Rare pipeline (PoE2 & PoE1)
    TransmuteAugment,
    GreaterTransmuteAugment,
    PerfectTransmuteAugment,
    Regal,
    GreaterRegal,
    PerfectRegal,
    // Legacy / Pre-0.5 PoE2 methods (removed from PoE2 1.0.0 league drops; kept for legacy/comparison runs)
    HomogenisingCoronation,
    Alchemy,
    // Rare currency & Omens
    NormalExalt,
    GreaterExalt,
    PerfectExalt,
    Annul,
    NormalChaos,
    GreaterChaos,
    PerfectChaos,
    SinistralDextralOmens,
    /// PoE2 `Omen of Greater Exaltation`: next Normal/Greater/Perfect Exalted Orb adds 2 modifiers.
    GreaterExaltationOmen,
    /// PoE2 `Omen of Catalysing Exaltation`: consumes Catalyst quality on Rings/Amulets/Jewels to
    /// multiply the spawn weight of modifiers matching the Catalyst's tags during an Exalt slam.
    CatalysingExaltation,
    /// PoE2 `Omen of Sinistral/Dextral Coronation` (prefix/suffix-only Regal) & `Sinistral/Dextral Alchemy`.
    CoronationAlchemyOmens,
    /// PoE2 Lich Desecration Omens (`Omen of the Liege` Amanamu, `Omen of the Blackblooded` Kurgal,
    /// `Omen of the Sovereign` Ulaman) — guarantee a specific Lich pool on Weapon/Jewellery Desecration.
    LichDesecrationOmens,
    /// PoE2 `Essence of the Abyss`: removes 1 mod (steerable via Crystallisation Omens) and inserts
    /// `Mark of the Abyssal Lord`, which the next Abyssal Bone deterministically replaces with a Desecrated mod.
    EssenceOfTheAbyss,
    /// PoE2 `Essence of the Breach`: removes 1 mod (steerable via Crystallisation Omens) and adds a
    /// guaranteed FRACTURED Crafted modifier (`+20% Maximum Quality`).
    EssenceOfTheBreach,
    ChaosWhittling,
    /// Legacy / Pre-0.4 PoE2 omen (removed from drop tables; disabled in 1.0.0 specs).
    HomogenisingExalt,
    FracturingOrb,
    /// PoE2 1.0.0 Forgemarks (Crimson Iron / Scarlet Hide / Vermilion Gold — normal, max ilvl 64, min lvl 0;
    /// replaces any chosen Prefix or Suffix with an unrevealed Forgemark; strips Desecrated/Crafted tags!).
    Forgemark,
    /// PoE2 1.0.0 Greater Forgemarks (Sanguine Iron / Incurable Hide / Refined Gold — min mod level 35 when reforged).
    GreaterForgemark,
    /// PoE2 1.0.0 Perfect Forgemarks (Sovereign Iron / Undying Hide / Eternal Gold — min mod level 50 when reforged).
    PerfectForgemark,
    /// PoE2 1.0.0c Upgrading Forgemarks (Sanguar Resin / Sanguar Thread / Sanguar Oil — formerly Crimson
    /// Copper/Leather/Silver): marks a chosen modifier on an unfractured Rare and upgrades it by +1 tier
    /// (permanently fracturing it) at Varric's Reforging Bench!
    UpgradingForgemark,
    /// PoE2 1.0.0 (Conquerors of Wraeclast) Bloodvial Reforging (Komaki / Eldra / Rithva / Sevira):
    /// marks an unwanted SUFFIX with a Bloodmark (max 1; strips Desecrated/Crafted tag); at Varric's Reforging Bench
    /// converts into a permanently Fractured mod from the exclusive Bloodforged suffix pool (min mod level 65).
    BloodvialReforge,
    /// PoE2 1.0.0 Elemental Resistance Fluxes (Blazing / Chilling / Crackling / Void Flux):
    /// transforms 1 random elemental resistance modifier into the target resistance type (no duplicates).
    ResistanceFlux,
    // Desecration & Abyssal Omens (PoE2)
    Desecration,
    /// PoE2 Ancient Desecration Bones (`Ancient Rib` / `Ancient Jawbone` / `Ancient Collarbone`, min mod level 40).
    AncientDesecration,
    OmenOfAbyssalEchoes,
    OmenOfLight,
    // Recombinator (Removed in PoE2 0.5.0, remains removed in 1.0.0; kept only for legacy/historical benchmarks)
    Recombinator,
    OmenOfRecombination,
    // Essences & PoE1
    Essence,
    CrystallisationOmens,
    Poe1Metamods,
    Poe1Scour,
    Poe1VeiledOrb,
    RestartFromBase,
}

impl CraftSpec {
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read craft spec at {}", path.display()))?;
        let spec: CraftSpec = toml::from_str(&text)
            .with_context(|| format!("failed to parse craft spec TOML at {}", path.display()))?;
        spec.validate()?;
        Ok(spec)
    }

    /// Reject removed/illegal methods for the configured game mode unless `allow_legacy_methods = true`.
    pub fn validate(&self) -> Result<()> {
        if self.game == GameMode::Poe2 && !self.allow_legacy_methods {
            for &m in &self.enabled_methods {
                if matches!(
                    m,
                    CraftingMethod::Recombinator | CraftingMethod::OmenOfRecombination
                ) {
                    anyhow::bail!(
                        "CraftingMethod::{m:?} was removed from Path of Exile 2 (Patch 0.5.0+ / 1.0.0); remove it from `enabled_methods` or set `allow_legacy_methods = true` for historical benchmarks"
                    );
                }
            }
            if !self.recombinator_donors.is_empty() {
                anyhow::bail!(
                    "`recombinator_donors` is disabled in PoE2 1.0.0+ (Recombinator removed); remove it or set `allow_legacy_methods = true`"
                );
            }
        }
        Ok(())
    }

    pub fn has_method(&self, method: CraftingMethod) -> bool {
        self.enabled_methods.contains(&method)
    }
}
