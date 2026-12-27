//! Phase 4 (#14 Part A): Policy-RAG Structural Craft Retrieval & Warm-Started Howard Policy Iteration.
//!
//! Embeds solved crafting MDPs into a 16-dimensional structural + economic signature, abstracts
//! optimal policies into base-agnostic `(CanonicalStateKey -> ActionCategory)` maps (plus optional
//! exact state-action maps for same-craft live price-tick warm-starts), retrieves the nearest
//! previously solved craft via cosine similarity, and warm-starts Howard Policy Iteration with
//! zero loss of exactness (`|V_warm - V_cold| == 0`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::data::repoe::{AffixSide, PriceTable};
use crate::data::spec::{CraftSpec, CraftingMethod, ItemRarity};
use crate::engine::mod_pool::{ModPool, RollOutcome};
use crate::engine::state::{CraftState, CraftedSlot, DesecratedSlot, FracturedState};
use crate::solver::graph::{IndexedAction, IndexedTransition, MdpGraph};
use crate::solver::policy_iteration::{
    PolicySolution, solve_policy_iteration, solve_policy_iteration_warm_started,
};

/// Dimensionality of the structural + economic craft signature vector.
pub const CRAFT_SIGNATURE_DIM: usize = 16;

/// 16-dimensional structural + economic craft embedding.
pub type CraftSignature = [f32; CRAFT_SIGNATURE_DIM];

/// Compute the 16-dimensional structural + economic craft embedding for nearest-neighbor retrieval.
///
/// Layout:
/// - `[0]`: `max_prefixes / 3.0`
/// - `[1]`: `max_suffixes / 3.0`
/// - `[2]`: `is_tablet` (`0.0` or `1.0`)
/// - `[3]`: `num_required_targets / 4.0`
/// - `[4]`: `num_at_least_groups / 3.0`
/// - `[5]`: `prefix_target_frac`
/// - `[6]`: `suffix_target_frac`
/// - `[7]`: `mean_neg_log_p_prefix` (scaled by `1/10`)
/// - `[8]`: `mean_neg_log_p_suffix` (scaled by `1/10`)
/// - `[9]`: `has_target_essence` (`0.0` or `1.0`)
/// - `[10]`: `has_desecration` (`0.0` or `1.0`)
/// - `[11]`: `has_fracturing` (`0.0` or `1.0`)
/// - `[12]`: `has_whittling` (`0.0` or `1.0`)
/// - `[13]`: `has_bloodforged_target` (`0.0` or `1.0`)
/// - `[14]`: `log_exalt_over_chaos` (`(exalt / chaos).ln().clamp(-5.0, 5.0) / 5.0`)
/// - `[15]`: `log_restart_over_chaos` (`(restart_cost / chaos).ln().clamp(-5.0, 5.0) / 5.0`)
pub fn embed_craft(
    pool: &ModPool,
    spec: &CraftSpec,
    prices: &PriceTable,
    restart_cost: f64,
) -> CraftSignature {
    let mut sig = [0.0f32; CRAFT_SIGNATURE_DIM];

    sig[0] = pool.max_prefixes as f32 / 3.0;
    sig[1] = pool.max_suffixes as f32 / 3.0;
    sig[2] = if pool.is_tablet { 1.0 } else { 0.0 };
    sig[3] = spec.goal.all_of.len() as f32 / 4.0;
    sig[4] = spec.goal.at_least_groups.len() as f32 / 3.0;

    let total_targets = pool.goal.targets.len().max(1) as f32;
    let n_prefix_targets = pool.goal.prefix_target_mask.count_ones() as f32;
    let n_suffix_targets = pool.goal.suffix_target_mask.count_ones() as f32;
    sig[5] = n_prefix_targets / total_targets;
    sig[6] = n_suffix_targets / total_targets;

    let empty = CraftState::empty_rare();
    let dist_p = pool.roll_distribution_with_slots(
        &empty,
        pool.max_prefixes,
        pool.max_suffixes,
        Some(AffixSide::Prefix),
        0,
        None,
        false,
        false,
    );
    let dist_s = pool.roll_distribution_with_slots(
        &empty,
        pool.max_prefixes,
        pool.max_suffixes,
        Some(AffixSide::Suffix),
        0,
        None,
        false,
        false,
    );
    let dist_bf = pool.bloodforged_suffix_distribution(&empty, false, false);

    let mut sum_neg_log_p = 0.0f64;
    let mut cnt_p = 0usize;
    let mut sum_neg_log_s = 0.0f64;
    let mut cnt_s = 0usize;

    for t in &pool.goal.targets {
        let idx = t.index as u8;
        match t.side {
            AffixSide::Prefix => {
                let p = dist_p
                    .iter()
                    .find_map(|&(o, prob)| (o == RollOutcome::Target(idx)).then_some(prob))
                    .unwrap_or(0.0);
                let eff_p = p.max(1e-5);
                sum_neg_log_p += (-eff_p.ln() / 10.0).clamp(0.0, 1.5);
                cnt_p += 1;
            }
            AffixSide::Suffix => {
                let p_reg = dist_s
                    .iter()
                    .find_map(|&(o, prob)| (o == RollOutcome::Target(idx)).then_some(prob))
                    .unwrap_or(0.0);
                let p_bf = if p_reg <= 0.0 {
                    dist_bf
                        .iter()
                        .find_map(|&(o, prob)| (o == RollOutcome::Target(idx)).then_some(prob))
                        .unwrap_or(0.0)
                } else {
                    0.0
                };
                let eff_p = p_reg.max(p_bf).max(1e-5);
                sum_neg_log_s += (-eff_p.ln() / 10.0).clamp(0.0, 1.5);
                cnt_s += 1;
            }
        }
    }

    sig[7] = if cnt_p > 0 {
        (sum_neg_log_p / cnt_p as f64) as f32
    } else {
        0.0
    };
    sig[8] = if cnt_s > 0 {
        (sum_neg_log_s / cnt_s as f64) as f32
    } else {
        0.0
    };

    sig[9] = if spec.has_method(CraftingMethod::Essence) && !spec.essences.is_empty() {
        1.0
    } else {
        0.0
    };
    sig[10] = if spec.has_method(CraftingMethod::Desecration)
        || spec.has_method(CraftingMethod::AncientDesecration)
    {
        1.0
    } else {
        0.0
    };
    sig[11] = if spec.has_method(CraftingMethod::FracturingOrb) {
        1.0
    } else {
        0.0
    };
    sig[12] = if spec.has_method(CraftingMethod::ChaosWhittling) {
        1.0
    } else {
        0.0
    };
    sig[13] = if pool.bloodforged_only_required_mask != 0
        || pool
            .bloodforged_families
            .iter()
            .any(|f| f.target_index.is_some())
    {
        1.0
    } else {
        0.0
    };

    let chaos = prices.get_or("chaos_orb", 0.035).max(1e-6);
    let exalt = prices.get_or("exalted_orb", 0.0035).max(1e-6);
    sig[14] = ((exalt / chaos).ln().clamp(-5.0, 5.0) / 5.0) as f32;
    sig[15] = ((restart_cost.max(1e-6) / chaos).ln().clamp(-5.0, 5.0) / 5.0) as f32;

    for v in &mut sig {
        if !v.is_finite() {
            *v = 0.0;
        }
    }

    sig
}

/// Cosine similarity in `[-1.0, 1.0]` between two 16-dimensional craft signatures.
pub fn cosine_similarity(a: &CraftSignature, b: &CraftSignature) -> f32 {
    let mut dot = 0.0f64;
    let mut norm_a = 0.0f64;
    let mut norm_b = 0.0f64;
    for i in 0..CRAFT_SIGNATURE_DIM {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    let denom = (norm_a * norm_b).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0) as f32
    }
}

/// Minimum remaining target clauses required to satisfy `pool.goal` from `state`.
#[inline]
fn remaining_targets(state: &CraftState, pool: &ModPool) -> usize {
    let required_missing = (pool.goal.required_mask & !state.target_mask).count_ones() as usize;
    if pool.goal.at_least_masks.is_empty() {
        return required_missing;
    }
    let mut seen_mask = pool.goal.required_mask;
    let mut disjoint = true;
    let mut sum_deficits = 0usize;
    let mut max_deficit = 0usize;
    for &(k, mask) in &pool.goal.at_least_masks {
        if (seen_mask & mask) != 0 {
            disjoint = false;
        }
        seen_mask |= mask;
        let hits = (state.target_mask & mask).count_ones() as usize;
        let deficit = k.saturating_sub(hits);
        sum_deficits += deficit;
        if deficit > max_deficit {
            max_deficit = deficit;
        }
    }
    if disjoint {
        required_missing + sum_deficits
    } else {
        required_missing.max(max_deficit)
    }
}

/// Base-agnostic canonical state abstraction enabling cross-craft policy transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CanonicalStateKey {
    pub rarity: u8,
    pub hits: u8,
    pub missing: u8,
    pub open_p: u8,
    pub open_s: u8,
    pub has_blocked: bool,
    pub has_frac_target: bool,
    pub has_desecrated: bool,
    pub has_crafted: bool,
}

impl CanonicalStateKey {
    /// Project a concrete `CraftState` and `ModPool` into a base-agnostic `CanonicalStateKey`.
    pub fn from_state(state: &CraftState, pool: &ModPool) -> Self {
        let rarity = match state.rarity {
            ItemRarity::Normal => 0,
            ItemRarity::Magic => 1,
            ItemRarity::Rare => 2,
        };
        let hits = pool.goal.target_hits(state) as u8;
        let missing = remaining_targets(state, pool) as u8;
        let open_p = state.open_p_for_cap(pool.max_prefixes);
        let open_s = state.open_s_for_cap(pool.max_suffixes);
        Self {
            rarity,
            hits,
            missing,
            open_p,
            open_s,
            has_blocked: state.blocked_target_mask != 0,
            has_frac_target: state.fractured.target_mask != 0,
            has_desecrated: state.has_desecrated(),
            has_crafted: state.has_crafted(),
        }
    }
}

/// Compact, base-agnostic crafting action category for cross-craft policy transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ActionCategory {
    Reset,
    Transmute,
    GreaterTransmute,
    PerfectTransmute,
    Augment,
    GreaterAugment,
    PerfectAugment,
    Regal,
    GreaterRegal,
    PerfectRegal,
    Alchemy,
    NormalExalt,
    GreaterExalt,
    PerfectExalt,
    ExaltSinistral,
    ExaltDextral,
    GreaterExaltSinistral,
    GreaterExaltDextral,
    PerfectExaltSinistral,
    PerfectExaltDextral,
    GreaterExaltationOmen,
    Annul,
    AnnulSinistral,
    AnnulDextral,
    OmenOfLight,
    NormalChaos,
    GreaterChaos,
    PerfectChaos,
    ChaosWhittling,
    FracturingOrb,
    Desecration,
    AncientDesecration,
    DesecrationEchoes,
    Essence,
    Bloodvial,
    Forgemark,
    VarricBench,
    Other,
}

/// Classify a concrete `ActionEngine` action name into a base-agnostic `ActionCategory`.
pub fn classify_action_category(name: &str, is_reset: bool) -> ActionCategory {
    let lc = name.to_ascii_lowercase();
    if is_reset || lc.contains("abandon") || lc.contains("fresh base") {
        return ActionCategory::Reset;
    }
    if lc.contains("transmut") {
        return if lc.contains("perfect") {
            ActionCategory::PerfectTransmute
        } else if lc.contains("greater") {
            ActionCategory::GreaterTransmute
        } else {
            ActionCategory::Transmute
        };
    }
    if lc.contains("augment") {
        return if lc.contains("perfect") {
            ActionCategory::PerfectAugment
        } else if lc.contains("greater") {
            ActionCategory::GreaterAugment
        } else {
            ActionCategory::Augment
        };
    }
    if lc.contains("regal") {
        return if lc.contains("perfect") {
            ActionCategory::PerfectRegal
        } else if lc.contains("greater") {
            ActionCategory::GreaterRegal
        } else {
            ActionCategory::Regal
        };
    }
    if lc.contains("alchemy") {
        return ActionCategory::Alchemy;
    }
    if lc.contains("greater exaltation") {
        return ActionCategory::GreaterExaltationOmen;
    }
    if lc.contains("exalt") {
        let sin = lc.contains("sinistral");
        let dex = lc.contains("dextral");
        return if lc.contains("perfect") {
            if sin {
                ActionCategory::PerfectExaltSinistral
            } else if dex {
                ActionCategory::PerfectExaltDextral
            } else {
                ActionCategory::PerfectExalt
            }
        } else if lc.contains("greater") {
            if sin {
                ActionCategory::GreaterExaltSinistral
            } else if dex {
                ActionCategory::GreaterExaltDextral
            } else {
                ActionCategory::GreaterExalt
            }
        } else if sin {
            ActionCategory::ExaltSinistral
        } else if dex {
            ActionCategory::ExaltDextral
        } else {
            ActionCategory::NormalExalt
        };
    }
    if lc.contains("omen of light") {
        return ActionCategory::OmenOfLight;
    }
    if lc.contains("annul") {
        return if lc.contains("sinistral") {
            ActionCategory::AnnulSinistral
        } else if lc.contains("dextral") {
            ActionCategory::AnnulDextral
        } else {
            ActionCategory::Annul
        };
    }
    if lc.contains("whittl") {
        return ActionCategory::ChaosWhittling;
    }
    if lc.contains("chaos") {
        return if lc.contains("perfect") {
            ActionCategory::PerfectChaos
        } else if lc.contains("greater") {
            ActionCategory::GreaterChaos
        } else {
            ActionCategory::NormalChaos
        };
    }
    if lc.contains("fracturing orb") {
        return ActionCategory::FracturingOrb;
    }
    if lc.contains("desecrat") || lc.contains("veiled") {
        return if lc.contains("abyssal echoes") {
            ActionCategory::DesecrationEchoes
        } else if lc.contains("ancient") {
            ActionCategory::AncientDesecration
        } else {
            ActionCategory::Desecration
        };
    }
    if lc.contains("essence") {
        return ActionCategory::Essence;
    }
    if lc.contains("bloodvial") || lc.contains("bloodmark") {
        return ActionCategory::Bloodvial;
    }
    if lc.contains("reforging bench") {
        return ActionCategory::VarricBench;
    }
    if lc.contains("forgemark") || lc.contains("sanguar") {
        return ActionCategory::Forgemark;
    }
    ActionCategory::Other
}

/// Ordered preference list of compatible categories within the same orb family for fallback matching.
fn compatible_categories(cat: ActionCategory) -> &'static [ActionCategory] {
    use ActionCategory::*;
    match cat {
        Reset => &[Reset],
        Transmute => &[Transmute, GreaterTransmute, PerfectTransmute],
        GreaterTransmute => &[GreaterTransmute, Transmute, PerfectTransmute],
        PerfectTransmute => &[PerfectTransmute, GreaterTransmute, Transmute],
        Augment => &[Augment, GreaterAugment, PerfectAugment],
        GreaterAugment => &[GreaterAugment, Augment, PerfectAugment],
        PerfectAugment => &[PerfectAugment, GreaterAugment, Augment],
        Regal => &[Regal, GreaterRegal, PerfectRegal],
        GreaterRegal => &[GreaterRegal, Regal, PerfectRegal],
        PerfectRegal => &[PerfectRegal, GreaterRegal, Regal],
        Alchemy => &[Alchemy],
        NormalExalt => &[
            NormalExalt,
            GreaterExalt,
            PerfectExalt,
            ExaltSinistral,
            ExaltDextral,
        ],
        GreaterExalt => &[
            GreaterExalt,
            NormalExalt,
            PerfectExalt,
            GreaterExaltSinistral,
            GreaterExaltDextral,
        ],
        PerfectExalt => &[
            PerfectExalt,
            GreaterExalt,
            NormalExalt,
            PerfectExaltSinistral,
            PerfectExaltDextral,
        ],
        ExaltSinistral => &[
            ExaltSinistral,
            GreaterExaltSinistral,
            PerfectExaltSinistral,
            NormalExalt,
            GreaterExalt,
            PerfectExalt,
        ],
        ExaltDextral => &[
            ExaltDextral,
            GreaterExaltDextral,
            PerfectExaltDextral,
            NormalExalt,
            GreaterExalt,
            PerfectExalt,
        ],
        GreaterExaltSinistral => &[
            GreaterExaltSinistral,
            ExaltSinistral,
            PerfectExaltSinistral,
            GreaterExalt,
            NormalExalt,
            PerfectExalt,
        ],
        GreaterExaltDextral => &[
            GreaterExaltDextral,
            ExaltDextral,
            PerfectExaltDextral,
            GreaterExalt,
            NormalExalt,
            PerfectExalt,
        ],
        PerfectExaltSinistral => &[
            PerfectExaltSinistral,
            GreaterExaltSinistral,
            ExaltSinistral,
            PerfectExalt,
            GreaterExalt,
            NormalExalt,
        ],
        PerfectExaltDextral => &[
            PerfectExaltDextral,
            GreaterExaltDextral,
            ExaltDextral,
            PerfectExalt,
            GreaterExalt,
            NormalExalt,
        ],
        GreaterExaltationOmen => &[
            GreaterExaltationOmen,
            NormalExalt,
            GreaterExalt,
            PerfectExalt,
        ],
        Annul => &[Annul, AnnulSinistral, AnnulDextral],
        AnnulSinistral => &[AnnulSinistral, Annul, AnnulDextral],
        AnnulDextral => &[AnnulDextral, Annul, AnnulSinistral],
        OmenOfLight => &[OmenOfLight, Annul, AnnulSinistral, AnnulDextral],
        NormalChaos => &[NormalChaos, GreaterChaos, PerfectChaos, ChaosWhittling],
        GreaterChaos => &[GreaterChaos, NormalChaos, PerfectChaos, ChaosWhittling],
        PerfectChaos => &[PerfectChaos, GreaterChaos, NormalChaos, ChaosWhittling],
        ChaosWhittling => &[ChaosWhittling, NormalChaos, GreaterChaos, PerfectChaos],
        FracturingOrb => &[FracturingOrb],
        Desecration => &[Desecration, AncientDesecration, DesecrationEchoes],
        AncientDesecration => &[AncientDesecration, Desecration, DesecrationEchoes],
        DesecrationEchoes => &[DesecrationEchoes, Desecration, AncientDesecration],
        Essence => &[Essence],
        Bloodvial => &[Bloodvial],
        Forgemark => &[Forgemark],
        VarricBench => &[VarricBench],
        Other => &[Other],
    }
}

/// Quick 1-step progress heuristic for breaking ties among multiple legal actions sharing the same
/// `ActionCategory` (e.g., `Desecrate Prefix` vs `Desecrate Suffix` on a prefix-only craft).
fn action_progress_score(
    s: usize,
    act: &IndexedAction,
    graph: &MdpGraph,
    pool: &ModPool,
) -> (f64, f64) {
    let cur_hits = pool.goal.target_hits(&graph.states[s]);
    let mut p_gain = 0.0f64;
    match &act.transition {
        IndexedTransition::Standard(edges) => {
            for &(nid, p) in edges {
                if p > 0.0 && (graph.is_goal[nid] || pool.goal.target_hits(&graph.states[nid]) > cur_hits)
                {
                    p_gain += p;
                }
            }
        }
        IndexedTransition::ChoiceReveal(draws)
        | IndexedTransition::ChoiceRevealWithReroll(draws) => {
            for (p, opts) in draws {
                if *p > 0.0
                    && opts.iter().any(|&nid| {
                        graph.is_goal[nid] || pool.goal.target_hits(&graph.states[nid]) > cur_hits
                    })
                {
                    p_gain += *p;
                }
            }
        }
    }
    (p_gain, -act.cost)
}

/// JSON-friendly serialization for `HashMap<CanonicalStateKey, ActionCategory>`.
mod serde_canonical_policy {
    use super::*;

    pub fn serialize<S>(
        map: &HashMap<CanonicalStateKey, ActionCategory>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut items: Vec<(CanonicalStateKey, ActionCategory)> =
            map.iter().map(|(&k, &v)| (k, v)).collect();
        items.sort_by_key(|&(k, _)| k);
        items.serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> std::result::Result<HashMap<CanonicalStateKey, ActionCategory>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let items: Vec<(CanonicalStateKey, ActionCategory)> = Vec::deserialize(deserializer)?;
        Ok(items.into_iter().collect())
    }
}

/// Lossless JSON-friendly wire codec for `Option<HashMap<CraftState, String>>`.
mod serde_exact_policy {
    use super::*;

    #[derive(Serialize, Deserialize)]
    struct FracturedWire {
        target_mask: u8,
        blocked_target_mask: u8,
        junk_p: u8,
        junk_s: u8,
    }

    #[derive(Serialize, Deserialize)]
    enum SlotWire {
        None,
        Target(u8),
        BlockedTarget { idx: u8, is_low_ilvl: bool },
        JunkPrefix { is_low_ilvl: bool },
        JunkSuffix { is_low_ilvl: bool },
    }

    impl From<DesecratedSlot> for SlotWire {
        fn from(v: DesecratedSlot) -> Self {
            match v {
                DesecratedSlot::None => SlotWire::None,
                DesecratedSlot::Target(i) => SlotWire::Target(i),
                DesecratedSlot::BlockedTarget { idx, is_low_ilvl } => {
                    SlotWire::BlockedTarget { idx, is_low_ilvl }
                }
                DesecratedSlot::JunkPrefix { is_low_ilvl } => SlotWire::JunkPrefix { is_low_ilvl },
                DesecratedSlot::JunkSuffix { is_low_ilvl } => SlotWire::JunkSuffix { is_low_ilvl },
            }
        }
    }

    impl From<SlotWire> for DesecratedSlot {
        fn from(v: SlotWire) -> Self {
            match v {
                SlotWire::None => DesecratedSlot::None,
                SlotWire::Target(i) => DesecratedSlot::Target(i),
                SlotWire::BlockedTarget { idx, is_low_ilvl } => {
                    DesecratedSlot::BlockedTarget { idx, is_low_ilvl }
                }
                SlotWire::JunkPrefix { is_low_ilvl } => DesecratedSlot::JunkPrefix { is_low_ilvl },
                SlotWire::JunkSuffix { is_low_ilvl } => DesecratedSlot::JunkSuffix { is_low_ilvl },
            }
        }
    }

    impl From<CraftedSlot> for SlotWire {
        fn from(v: CraftedSlot) -> Self {
            match v {
                CraftedSlot::None => SlotWire::None,
                CraftedSlot::Target(i) => SlotWire::Target(i),
                CraftedSlot::BlockedTarget { idx, is_low_ilvl } => {
                    SlotWire::BlockedTarget { idx, is_low_ilvl }
                }
                CraftedSlot::JunkPrefix { is_low_ilvl } => SlotWire::JunkPrefix { is_low_ilvl },
                CraftedSlot::JunkSuffix { is_low_ilvl } => SlotWire::JunkSuffix { is_low_ilvl },
            }
        }
    }

    impl From<SlotWire> for CraftedSlot {
        fn from(v: SlotWire) -> Self {
            match v {
                SlotWire::None => CraftedSlot::None,
                SlotWire::Target(i) => CraftedSlot::Target(i),
                SlotWire::BlockedTarget { idx, is_low_ilvl } => {
                    CraftedSlot::BlockedTarget { idx, is_low_ilvl }
                }
                SlotWire::JunkPrefix { is_low_ilvl } => CraftedSlot::JunkPrefix { is_low_ilvl },
                SlotWire::JunkSuffix { is_low_ilvl } => CraftedSlot::JunkSuffix { is_low_ilvl },
            }
        }
    }

    #[derive(Serialize, Deserialize)]
    struct CraftStateWire {
        rarity: ItemRarity,
        target_mask: u8,
        blocked_target_mask: u8,
        open_p: u8,
        open_s: u8,
        fractured: FracturedWire,
        desecrated: SlotWire,
        crafted: SlotWire,
        forgemark_p: u8,
        forgemark_s: u8,
        mark_tier: u8,
        has_bloodmark: bool,
        abyss_mark: u8,
        junk_p_low: u8,
        junk_s_low: u8,
        junk_tags: u8,
        locks: u8,
    }

    impl From<CraftState> for CraftStateWire {
        fn from(s: CraftState) -> Self {
            Self {
                rarity: s.rarity,
                target_mask: s.target_mask,
                blocked_target_mask: s.blocked_target_mask,
                open_p: s.open_p,
                open_s: s.open_s,
                fractured: FracturedWire {
                    target_mask: s.fractured.target_mask,
                    blocked_target_mask: s.fractured.blocked_target_mask,
                    junk_p: s.fractured.junk_p,
                    junk_s: s.fractured.junk_s,
                },
                desecrated: s.desecrated.into(),
                crafted: s.crafted.into(),
                forgemark_p: s.forgemark_p,
                forgemark_s: s.forgemark_s,
                mark_tier: s.mark_tier,
                has_bloodmark: s.has_bloodmark,
                abyss_mark: s.abyss_mark,
                junk_p_low: s.junk_p_low,
                junk_s_low: s.junk_s_low,
                junk_tags: s.junk_tags,
                locks: s.locks,
            }
        }
    }

    impl From<CraftStateWire> for CraftState {
        fn from(w: CraftStateWire) -> Self {
            Self {
                rarity: w.rarity,
                target_mask: w.target_mask,
                blocked_target_mask: w.blocked_target_mask,
                open_p: w.open_p,
                open_s: w.open_s,
                fractured: FracturedState {
                    target_mask: w.fractured.target_mask,
                    blocked_target_mask: w.fractured.blocked_target_mask,
                    junk_p: w.fractured.junk_p,
                    junk_s: w.fractured.junk_s,
                },
                desecrated: w.desecrated.into(),
                crafted: w.crafted.into(),
                forgemark_p: w.forgemark_p,
                forgemark_s: w.forgemark_s,
                mark_tier: w.mark_tier,
                has_bloodmark: w.has_bloodmark,
                abyss_mark: w.abyss_mark,
                junk_p_low: w.junk_p_low,
                junk_s_low: w.junk_s_low,
                junk_tags: w.junk_tags,
                locks: w.locks,
            }
        }
    }

    pub fn serialize<S>(
        opt: &Option<HashMap<CraftState, String>>,
        serializer: S,
    ) -> std::result::Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        match opt {
            Some(map) => {
                let items: Vec<(CraftStateWire, String)> = map
                    .iter()
                    .map(|(&s, name)| (CraftStateWire::from(s), name.clone()))
                    .collect();
                Some(items).serialize(serializer)
            }
            None => Option::<Vec<(CraftStateWire, String)>>::None.serialize(serializer),
        }
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> std::result::Result<Option<HashMap<CraftState, String>>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let opt: Option<Vec<(CraftStateWire, String)>> = Option::deserialize(deserializer)?;
        Ok(opt.map(|items| {
            items
                .into_iter()
                .map(|(sw, name)| (CraftState::from(sw), name))
                .collect()
        }))
    }
}

/// Stored solved craft entry in `PolicyRagIndex`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyRagEntry {
    pub craft_id: String,
    pub economy: String,
    pub signature: CraftSignature,
    pub exact_ev_div: f64,
    #[serde(with = "serde_canonical_policy")]
    pub canonical_policy: HashMap<CanonicalStateKey, ActionCategory>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "serde_exact_policy"
    )]
    pub exact_policy_by_state: Option<HashMap<CraftState, String>>,
}

/// Structural craft retrieval index for cross-economy and cross-craft Howard PI warm-starting.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PolicyRagIndex {
    pub entries: Vec<PolicyRagEntry>,
}

impl PolicyRagIndex {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Index a solved craft into the Policy-RAG store.
    ///
    /// Aggregates `canonical_policy` via inverse-`V*(s)`-weighted majority voting across all
    /// solvable non-goal states sharing the same `CanonicalStateKey`, and records the exact
    /// state-action map for same-craft cross-economy warm-starts.
    #[allow(clippy::too_many_arguments)]
    pub fn add_solved_craft(
        &mut self,
        craft_id: impl Into<String>,
        economy: impl Into<String>,
        pool: &ModPool,
        spec: &CraftSpec,
        prices: &PriceTable,
        restart_cost: f64,
        graph: &MdpGraph,
        sol: &PolicySolution,
    ) {
        let signature = embed_craft(pool, spec, prices, restart_cost);
        let exact_ev_div = sol.start_cost(graph);

        let mut votes: HashMap<CanonicalStateKey, HashMap<ActionCategory, f64>> = HashMap::new();
        let mut exact_map: HashMap<CraftState, String> = HashMap::new();

        for s in 0..graph.num_states() {
            if graph.is_goal[s] {
                continue;
            }
            let Some(ai) = sol.policy[s] else {
                continue;
            };
            let v_s = sol.values[s];
            if !v_s.is_finite() {
                continue;
            }
            let act = &graph.actions[s][ai];
            let key = CanonicalStateKey::from_state(&graph.states[s], pool);
            let cat = classify_action_category(&act.name, act.is_reset);
            // Weight by inverse `V*(s)` so near-goal / high-value states take precedence!
            let weight = 1.0 / (1.0 + v_s.max(0.0));
            *votes.entry(key).or_default().entry(cat).or_insert(0.0) += weight;
            exact_map.insert(graph.states[s], act.name.clone());
        }

        let mut canonical_policy: HashMap<CanonicalStateKey, ActionCategory> =
            HashMap::with_capacity(votes.len());
        for (key, cat_weights) in votes {
            if let Some((&best_cat, _)) = cat_weights.iter().max_by(|(ca, wa), (cb, wb)| {
                wa.total_cmp(wb).then_with(|| cb.cmp(ca))
            }) {
                canonical_policy.insert(key, best_cat);
            }
        }

        self.entries.push(PolicyRagEntry {
            craft_id: craft_id.into(),
            economy: economy.into(),
            signature,
            exact_ev_div,
            canonical_policy,
            exact_policy_by_state: Some(exact_map),
        });
    }

    /// Retrieve the nearest indexed craft by cosine similarity, optionally excluding a specific
    /// `craft_id` (for leave-one-craft-out transfer) and/or `economy`.
    pub fn retrieve_nearest(
        &self,
        sig: &CraftSignature,
        exclude_craft_id: Option<&str>,
        exclude_economy: Option<&str>,
    ) -> Option<(&PolicyRagEntry, f32)> {
        let mut best: Option<(&PolicyRagEntry, f32)> = None;
        for entry in &self.entries {
            if let Some(ex_c) = exclude_craft_id
                && entry.craft_id == ex_c
            {
                continue;
            }
            if let Some(ex_e) = exclude_economy
                && entry.economy == ex_e
            {
                continue;
            }
            let sim = cosine_similarity(sig, &entry.signature);
            match best {
                Some((_, best_sim)) if sim <= best_sim => {}
                _ => best = Some((entry, sim)),
            }
        }
        best
    }

    /// Construct a warm-start seed policy for `target_graph` from a retrieved `PolicyRagEntry`.
    ///
    /// - When `same_craft_hint == true` and `entry.exact_policy_by_state` contains an exact
    ///   action-name match for `target_graph.states[s]`, uses that exact legal action.
    /// - Otherwise (cross-craft transfer!), maps `CanonicalStateKey` through `entry.canonical_policy`
    ///   and selects the legal action in `target_graph.actions[s]` whose `ActionCategory` matches
    ///   (or the closest compatible category within the same orb family).
    ///
    /// Returns `(seed_policy, matched_state_fraction)`.
    pub fn build_warm_start_policy(
        target_pool: &ModPool,
        target_graph: &MdpGraph,
        entry: &PolicyRagEntry,
        same_craft_hint: bool,
    ) -> (Vec<Option<usize>>, f64) {
        let n = target_graph.num_states();
        let mut seed_policy: Vec<Option<usize>> = vec![None; n];
        let mut non_goal_count = 0usize;
        let mut matched_count = 0usize;

        for s in 0..n {
            if target_graph.is_goal[s] {
                continue;
            }
            non_goal_count += 1;
            let acts = &target_graph.actions[s];
            if acts.is_empty() {
                continue;
            }

            // 1. Exact state-action match (Cross-Economy Warm-Start on same craft)
            if same_craft_hint
                && let Some(exact_map) = &entry.exact_policy_by_state
                && let Some(target_name) = exact_map.get(&target_graph.states[s])
                && let Some(ai) = acts.iter().position(|a| a.name == *target_name)
            {
                seed_policy[s] = Some(ai);
                matched_count += 1;
                continue;
            }

            // 2. CanonicalStateKey -> ActionCategory match (exact first, then structural backoff
            //    relaxing `has_frac_target`/`has_crafted`/`hits` while preserving rarity, remaining
            //    target count, desecrated status, and open/full affix-side boundaries).
            let key = CanonicalStateKey::from_state(&target_graph.states[s], target_pool);
            let desired_cat = if let Some(&cat) = entry.canonical_policy.get(&key) {
                cat
            } else {
                let mut best_fallback: Option<((u8, u8, u8, u8, u8), ActionCategory)> = None;
                for (&cand_key, &cand_cat) in &entry.canonical_policy {
                    if cand_key.rarity != key.rarity
                        || cand_key.missing != key.missing
                        || cand_key.has_desecrated != key.has_desecrated
                        || (cand_key.open_p == 0) != (key.open_p == 0)
                        || (cand_key.open_s == 0) != (key.open_s == 0)
                    {
                        continue;
                    }
                    let slot_dist =
                        cand_key.open_p.abs_diff(key.open_p) + cand_key.open_s.abs_diff(key.open_s);
                    if slot_dist > 1 {
                        continue;
                    }
                    let dist = (
                        slot_dist,
                        u8::from(cand_key.has_blocked != key.has_blocked),
                        u8::from(cand_key.has_frac_target != key.has_frac_target),
                        u8::from(cand_key.has_crafted != key.has_crafted),
                        cand_key.hits.abs_diff(key.hits),
                    );
                    match best_fallback {
                        Some((best_dist, _)) if dist >= best_dist => {}
                        _ => best_fallback = Some((dist, cand_cat)),
                    }
                }
                match best_fallback {
                    Some((_, cat)) => cat,
                    None => continue,
                }
            };

            let mut chosen: Option<usize> = None;
            for &cand_cat in compatible_categories(desired_cat) {
                let mut best_ai: Option<(usize, (f64, f64))> = None;
                for (ai, act) in acts.iter().enumerate() {
                    if classify_action_category(&act.name, act.is_reset) == cand_cat {
                        let score = action_progress_score(s, act, target_graph, target_pool);
                        let is_better = match best_ai {
                            None => true,
                            Some((_, prev)) => {
                                score.0 > prev.0 + 1e-12
                                    || ((score.0 - prev.0).abs() <= 1e-12 && score.1 > prev.1)
                            }
                        };
                        if is_better {
                            best_ai = Some((ai, score));
                        }
                    }
                }
                if let Some((ai, _)) = best_ai {
                    chosen = Some(ai);
                    break;
                }
            }

            if let Some(ai) = chosen {
                seed_policy[s] = Some(ai);
                matched_count += 1;
            }
        }

        let matched_frac = if non_goal_count > 0 {
            matched_count as f64 / non_goal_count as f64
        } else {
            1.0
        };
        (seed_policy, matched_frac)
    }

    /// Persist the `PolicyRagIndex` to a JSON file.
    pub fn save(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed to create parent directory for PolicyRagIndex at {}",
                    path.display()
                )
            })?;
        }
        let json =
            serde_json::to_string_pretty(self).context("failed to serialize PolicyRagIndex")?;
        fs::write(path, json)
            .with_context(|| format!("failed to write PolicyRagIndex to {}", path.display()))?;
        Ok(())
    }

    /// Load a persisted `PolicyRagIndex` from a JSON file.
    pub fn load(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("failed to read PolicyRagIndex from {}", path.display()))?;
        let index: Self = serde_json::from_str(&text)
            .with_context(|| format!("failed to parse PolicyRagIndex JSON at {}", path.display()))?;
        Ok(index)
    }
}

/// Free-function alias for `PolicyRagIndex::build_warm_start_policy`.
pub fn build_warm_start_policy(
    target_pool: &ModPool,
    target_graph: &MdpGraph,
    entry: &PolicyRagEntry,
    same_craft_hint: bool,
) -> (Vec<Option<usize>>, f64) {
    PolicyRagIndex::build_warm_start_policy(target_pool, target_graph, entry, same_craft_hint)
}

/// Single evaluation row comparing cold Howard PI vs Policy-RAG warm-started Howard PI.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WarmStartEvalRow {
    pub craft_id: String,
    pub target_economy: String,
    pub source_craft_id: String,
    pub source_economy: String,
    pub cosine_sim: f32,
    pub states: usize,
    pub matched_state_pct: f64,
    pub cold_iters: usize,
    pub warm_iters: usize,
    pub iter_reduction_pct: f64,
    pub cold_ms: f64,
    pub warm_ms: f64,
    pub speedup_x: f64,
    pub cold_ev: f64,
    pub warm_ev: f64,
    pub ev_diff: f64,
}

/// Run head-to-head cold vs warm-started Howard Policy Iteration on `graph` and record exact
/// iteration counts, timings, speedup, and EV equivalence (`|warm_ev - cold_ev|`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_warm_start(
    craft_id: impl Into<String>,
    target_economy: impl Into<String>,
    source_craft_id: impl Into<String>,
    source_economy: impl Into<String>,
    cosine_sim: f32,
    graph: &MdpGraph,
    seed_policy: &[Option<usize>],
    matched_state_fraction: f64,
) -> Result<WarmStartEvalRow> {
    let t_cold = Instant::now();
    let cold_sol = solve_policy_iteration(graph)?;
    let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;
    let cold_ev = cold_sol.start_cost(graph);

    let t_warm = Instant::now();
    let warm_sol = solve_policy_iteration_warm_started(graph, seed_policy)?;
    let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;
    let warm_ev = warm_sol.start_cost(graph);

    let ev_diff = (warm_ev - cold_ev).abs();
    let iter_reduction_pct = if cold_sol.iterations > 0 {
        100.0 * (1.0 - warm_sol.iterations as f64 / cold_sol.iterations as f64)
    } else {
        0.0
    };
    let speedup_x = if warm_ms > 1e-9 {
        cold_ms / warm_ms
    } else {
        1.0
    };

    Ok(WarmStartEvalRow {
        craft_id: craft_id.into(),
        target_economy: target_economy.into(),
        source_craft_id: source_craft_id.into(),
        source_economy: source_economy.into(),
        cosine_sim,
        states: graph.num_states(),
        matched_state_pct: matched_state_fraction * 100.0,
        cold_iters: cold_sol.iterations,
        warm_iters: warm_sol.iterations,
        iter_reduction_pct,
        cold_ms,
        warm_ms,
        speedup_x,
        cold_ev,
        warm_ev,
        ev_diff,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::repoe::RepoeDataset;
    use crate::data::spec::GameMode;
    use crate::engine::actions::ActionEngine;
    use crate::solver::benchmark::{EconomyRegime, apply_economy_regime};

    struct CraftFixture {
        craft_id: &'static str,
        label: &'static str,
        dataset: RepoeDataset,
        spec: CraftSpec,
        pool: ModPool,
        start_state: CraftState,
        restart_cost: f64,
    }

    fn load_craft_fixture(
        craft_id: &'static str,
        label: &'static str,
        spec_rel: &str,
        repoe_rel: &str,
        buy_in_idx: usize,
        prune: bool,
    ) -> CraftFixture {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let dataset = RepoeDataset::load(&root.join(repoe_rel), None).expect("load repoe");
        let mut spec = CraftSpec::load(&root.join(spec_rel)).expect("load spec");
        let pool = ModPool::build(&dataset, &spec).expect("build pool");
        if prune {
            let _ = crate::service::prune_irrelevant_methods(&mut spec, &pool, &dataset);
        }
        let track_w =
            spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_h = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));
        let restart_cost = spec.buy_in_bases[buy_in_idx].cost;
        let start_state = pool
            .state_from_buy_in_base(&spec.buy_in_bases[buy_in_idx], &spec, track_w, track_h)
            .expect("build start state");
        CraftFixture {
            craft_id,
            label,
            dataset,
            spec,
            pool,
            start_state,
            restart_cost,
        }
    }

    fn build_graph_for_prices(fix: &CraftFixture, prices: &PriceTable) -> MdpGraph {
        let engine = ActionEngine::new(
            &fix.dataset,
            &fix.pool,
            &fix.spec,
            prices.clone(),
            fix.start_state,
            fix.restart_cost,
        );
        MdpGraph::build_with_limit(&fix.pool, &engine, fix.start_state, None)
    }

    #[test]
    fn test_policy_rag_cross_economy_and_cross_craft_warmstart() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let week2_prices =
            PriceTable::load(&root.join("data/prices_1_0_live.json")).expect("load prices");
        let day2_prices = apply_economy_regime(&week2_prices, EconomyRegime::Day2LeagueStart);
        let late_prices = apply_economy_regime(&week2_prices, EconomyRegime::LateLeagueInflation);

        let fixtures = vec![
            load_craft_fixture(
                "haunted_katla_gloves",
                "Haunted Katla Gloves",
                "examples/poe2_gloves_haunted_katla.toml",
                "data/repoe_gloves",
                0,
                false,
            ),
            load_craft_fixture(
                "ritual_tablet",
                "Ritual Tablet",
                "examples/poe2_ritual_tablet_rerolls.toml",
                "data/live/repoe",
                0,
                false,
            ),
            load_craft_fixture(
                "vile_robe_es",
                "Vile Robe ES",
                "examples/poe2_vile_robe_es.toml",
                "data/live/repoe",
                3,
                false,
            ),
            load_craft_fixture(
                "gemini_bow_magic",
                "Gemini Bow Magic T1 %Phys",
                "examples/poe2_gemini_bow_phys_full_repoe.toml",
                "data/live/repoe",
                1,
                true,
            ),
        ];

        // Build Week2Live PolicyRagIndex across all 4 crafts.
        let mut index = PolicyRagIndex::new();
        let mut week2_graphs: Vec<MdpGraph> = Vec::with_capacity(fixtures.len());
        for fix in &fixtures {
            let graph = build_graph_for_prices(fix, &week2_prices);
            let sol = solve_policy_iteration(&graph).expect("solve Week2Live baseline");
            index.add_solved_craft(
                fix.craft_id,
                EconomyRegime::Week2Live.as_str(),
                &fix.pool,
                &fix.spec,
                &week2_prices,
                fix.restart_cost,
                &graph,
                &sol,
            );
            week2_graphs.push(graph);
        }

        // ---------------------------------------------------------------------
        // Experiment 1: Cross-Economy Warm-Start (live poe.ninja price tick!)
        // ---------------------------------------------------------------------
        println!(
            "\n=== Experiment 1: Cross-Economy Warm-Start (Seeded from Week2Live Index) ==="
        );
        println!(
            "{:<26} | {:<21} | {:>6} | {:>7} | {:>11} | {:>15} | {:>8} | {:>10}",
            "Craft",
            "Target Economy",
            "States",
            "Match%",
            "Iters C->W",
            "Time ms C->W",
            "Speedup",
            "|dEV|"
        );

        let mut total_cold_iters = 0usize;
        let mut total_warm_iters = 0usize;

        for (regime, prices) in [
            (EconomyRegime::Day2LeagueStart, &day2_prices),
            (EconomyRegime::LateLeagueInflation, &late_prices),
        ] {
            for (idx_i, fix) in fixtures.iter().enumerate() {
                let target_graph = build_graph_for_prices(fix, prices);
                let source_entry = &index.entries[idx_i];
                let target_sig = embed_craft(&fix.pool, &fix.spec, prices, fix.restart_cost);
                let sim = cosine_similarity(&target_sig, &source_entry.signature);

                let (seed_policy, matched_frac) = PolicyRagIndex::build_warm_start_policy(
                    &fix.pool,
                    &target_graph,
                    source_entry,
                    true,
                );
                let row = evaluate_warm_start(
                    fix.craft_id,
                    regime.as_str(),
                    &source_entry.craft_id,
                    &source_entry.economy,
                    sim,
                    &target_graph,
                    &seed_policy,
                    matched_frac,
                )
                .expect("evaluate cross-economy warm start");

                println!(
                    "{:<26} | {:<21} | {:>6} | {:>6.1}% | {:>4} -> {:<4} | {:>6.2} -> {:<6.2} | {:>7.2}x | {:>10.2e}",
                    fix.label,
                    row.target_economy,
                    row.states,
                    row.matched_state_pct,
                    row.cold_iters,
                    row.warm_iters,
                    row.cold_ms,
                    row.warm_ms,
                    row.speedup_x,
                    row.ev_diff,
                );

                assert!(
                    row.ev_diff < 1e-6,
                    "Cross-economy EV mismatch on {} ({}): cold={:.8}, warm={:.8}, diff={:.3e}",
                    fix.craft_id,
                    row.target_economy,
                    row.cold_ev,
                    row.warm_ev,
                    row.ev_diff
                );
                total_cold_iters += row.cold_iters;
                total_warm_iters += row.warm_iters;
            }
        }

        let avg_cold = total_cold_iters as f64 / (fixtures.len() * 2) as f64;
        let avg_warm = total_warm_iters as f64 / (fixtures.len() * 2) as f64;
        let avg_iter_red = 100.0 * (1.0 - avg_warm / avg_cold);
        println!(
            "Cross-Economy Summary: avg_cold_iters={avg_cold:.2} -> avg_warm_iters={avg_warm:.2} ({avg_iter_red:.1}% fewer iterations)\n"
        );
        assert!(
            avg_warm < avg_cold,
            "Expected cross-economy average warm-start iterations ({avg_warm:.2}) < cold ({avg_cold:.2})"
        );

        // ---------------------------------------------------------------------
        // Experiment 2: Leave-One-Craft-Out Cross-Craft Retrieval
        // ---------------------------------------------------------------------
        println!("=== Experiment 2: Leave-One-Craft-Out Cross-Craft Retrieval (Week2Live) ===");
        println!(
            "{:<26} | {:<21} | {:>6} | {:>7} | {:>11} | {:>15} | {:>8} | {:>10}",
            "Target Craft",
            "Nearest Neighbor",
            "CosSim",
            "Match%",
            "Iters C->W",
            "Time ms C->W",
            "Speedup",
            "|dEV|"
        );

        for (i, fix) in fixtures.iter().enumerate() {
            let target_sig = embed_craft(&fix.pool, &fix.spec, &week2_prices, fix.restart_cost);
            let (neighbor, sim) = index
                .retrieve_nearest(&target_sig, Some(fix.craft_id), None)
                .expect("nearest other craft");
            assert_ne!(neighbor.craft_id, fix.craft_id);

            let (seed_policy, matched_frac) = PolicyRagIndex::build_warm_start_policy(
                &fix.pool,
                &week2_graphs[i],
                neighbor,
                false,
            );
            let row = evaluate_warm_start(
                fix.craft_id,
                EconomyRegime::Week2Live.as_str(),
                &neighbor.craft_id,
                &neighbor.economy,
                sim,
                &week2_graphs[i],
                &seed_policy,
                matched_frac,
            )
            .expect("evaluate cross-craft warm start");

            println!(
                "{:<26} | {:<21} | {:>6.3} | {:>6.1}% | {:>4} -> {:<4} | {:>6.2} -> {:<6.2} | {:>7.2}x | {:>10.2e}",
                fix.label,
                row.source_craft_id,
                row.cosine_sim,
                row.matched_state_pct,
                row.cold_iters,
                row.warm_iters,
                row.cold_ms,
                row.warm_ms,
                row.speedup_x,
                row.ev_diff,
            );

            assert!(
                row.ev_diff < 1e-6,
                "Cross-craft EV mismatch on {} (from {}): cold={:.8}, warm={:.8}, diff={:.3e}",
                fix.craft_id,
                row.source_craft_id,
                row.cold_ev,
                row.warm_ev,
                row.ev_diff
            );
        }
    }

    #[test]
    fn test_policy_rag_index_json_roundtrip_and_corrupt_seed_safety() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let prices =
            PriceTable::load(&root.join("data/prices_1_0_live.json")).expect("load prices");
        let fix = load_craft_fixture(
            "haunted_katla_gloves",
            "Haunted Katla Gloves",
            "examples/poe2_gloves_haunted_katla.toml",
            "data/repoe_gloves",
            0,
            false,
        );
        let graph = build_graph_for_prices(&fix, &prices);
        let cold_sol = solve_policy_iteration(&graph).expect("cold PI");

        // 1. JSON save/load roundtrip preserves exact signatures, canonical policies, and exact policies.
        let mut index = PolicyRagIndex::new();
        index.add_solved_craft(
            fix.craft_id,
            "week2_live",
            &fix.pool,
            &fix.spec,
            &prices,
            fix.restart_cost,
            &graph,
            &cold_sol,
        );
        let tmp_path = std::env::temp_dir().join("exile_craft_policy_rag_roundtrip_test.json");
        index.save(&tmp_path).expect("save PolicyRagIndex");
        let loaded = PolicyRagIndex::load(&tmp_path).expect("load PolicyRagIndex");
        let _ = fs::remove_file(&tmp_path);

        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded.entries[0].craft_id, fix.craft_id);
        assert_eq!(
            loaded.entries[0].canonical_policy.len(),
            index.entries[0].canonical_policy.len()
        );
        assert_eq!(
            loaded.entries[0]
                .exact_policy_by_state
                .as_ref()
                .map(|m| m.len()),
            index.entries[0]
                .exact_policy_by_state
                .as_ref()
                .map(|m| m.len())
        );

        let (seed, frac) = PolicyRagIndex::build_warm_start_policy(
            &fix.pool,
            &graph,
            &loaded.entries[0],
            true,
        );
        assert!(frac > 0.99, "expected >99% exact match, got {frac:.3}");
        let exact_warm =
            solve_policy_iteration_warm_started(&graph, &seed).expect("warm PI from loaded index");
        assert!(
            (exact_warm.start_cost(&graph) - cold_sol.start_cost(&graph)).abs() < 1e-9,
            "exact warm start EV mismatch"
        );
        assert!(
            exact_warm.iterations <= 2,
            "identical graph + exact seed should converge in <= 2 iters, got {}",
            exact_warm.iterations
        );

        // 2. Deliberately adversarial / out-of-bounds / self-looping seed policy must still converge cleanly!
        let mut bad_seed: Vec<Option<usize>> = Vec::with_capacity(graph.num_states());
        for s in 0..graph.num_states() {
            if graph.is_goal[s] {
                bad_seed.push(None);
            } else if s % 3 == 0 {
                // Deliberate out-of-bounds action index
                bad_seed.push(Some(999_999));
            } else if s % 3 == 1 {
                // Deliberate reset / arbitrary action index (can form cycles!)
                bad_seed.push(Some(graph.actions[s].len().saturating_sub(1)));
            } else {
                bad_seed.push(None);
            }
        }
        let repaired_sol = solve_policy_iteration_warm_started(&graph, &bad_seed)
            .expect("warm PI must survive adversarial seed");
        assert!(
            (repaired_sol.start_cost(&graph) - cold_sol.start_cost(&graph)).abs() < 1e-9,
            "repaired warm start EV mismatch"
        );
    }
}
