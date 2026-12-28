use std::collections::{BTreeSet, HashMap, HashSet};

use anyhow::{Result, anyhow};
use rand::Rng;

use crate::data::repoe::{AffixSide, BaseItem, ModDef, RepoeDataset};
use crate::data::spec::{BuyInBase, CraftSpec, CraftingMethod, ItemRarity, TargetClause};
use crate::engine::state::{
    CraftState, CraftedSlot, DesecratedSlot, GoalEvaluator, MAX_RELEVANT_TAGS, MAX_TARGETS,
    ResolvedTarget,
};

/// Minimum modifier level floors for PoE2 tiered currencies, Ancient Bones, and 1.0.0 Bloodvials.
pub const GREATER_ORB_ILVL_FLOOR: u32 = 35;
pub const PERFECT_ORB_ILVL_FLOOR: u32 = 50;
pub const GREATER_TRANSMUTE_ILVL_FLOOR: u32 = 44;
pub const PERFECT_TRANSMUTE_ILVL_FLOOR: u32 = 70;
pub const ANCIENT_BONE_ILVL_FLOOR: u32 = 40;
pub const BLOODVIAL_ILVL_FLOOR: u32 = 65;

/// Single abstract roll outcome bucket when adding one modifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RollOutcome {
    /// Hit target clause `i` (satisfying its tier/ilvl requirement).
    Target(u8),
    /// Hit a wrong (sub-target) tier of target `idx`'s mod family — blocks rolling target `idx` until removed!
    BlockedTarget {
        idx: u8,
        is_low_ilvl: bool,
        tag_mask: u8,
    },
    /// Hit a junk mod on `side` with `is_low_ilvl` (below Whittling threshold) and relevant `tag_mask`.
    Junk {
        side: AffixSide,
        is_low_ilvl: bool,
        tag_mask: u8,
    },
}

/// Mod family grouped by `(side, primary_group)` with exact tier list.
#[derive(Debug, Clone)]
pub struct ModFamily {
    pub side: AffixSide,
    pub group: String,
    /// All mod-group identifiers shared by mods in this family (supports cross-side mutual exclusion!).
    pub groups: Vec<String>,
    pub mods: Vec<ModDef>,
    /// Target index `Some(i)` if this family corresponds to target clause `i`.
    pub target_index: Option<usize>,
    /// Bitmask of target clauses that share ANY mod group with this family (same-side or cross-side).
    pub conflict_target_mask: u8,
    /// Whether this family belongs to the desecrated/veiled reveal pool.
    pub is_desecrated: bool,
}

/// Weighted modifier pool engine for a specific `(BaseItem, ilvl, GoalSpec)`.
#[derive(Debug, Clone)]
pub struct ModPool {
    pub base: BaseItem,
    pub ilvl: u32,
    /// Maximum Rare prefixes (`2` for Precursor Tablets & Jewels, `3` for standard gear).
    pub max_prefixes: u8,
    /// Maximum Rare suffixes (`2` for Precursor Tablets & Jewels, `3` for standard gear).
    pub max_suffixes: u8,
    /// True for PoE2 Precursor Tablets (`TowerAugmentation` / `domain == "tablet"`).
    pub is_tablet: bool,
    pub all_mods: Vec<ModDef>,
    pub regular_families: Vec<ModFamily>,
    pub desecrated_families: Vec<ModFamily>,
    /// PoE2 1.0.0 exclusive Bloodforged fractured suffix pool (only accessible via Bloodvials).
    pub bloodforged_families: Vec<ModFamily>,
    /// Bitmask of required target clauses that can ONLY be satisfied by Bloodforged mods.
    pub bloodforged_only_required_mask: u8,
    pub goal: GoalEvaluator,
    /// Target-relevant tags mapped to bit indices `0..MAX_RELEVANT_TAGS`.
    pub relevant_tags: Vec<String>,
    /// Average weight of a single non-target prefix/suffix mod family (for abstract blocking adjustment).
    pub avg_junk_family_weight_p: f64,
    pub avg_junk_family_weight_s: f64,
    pub junk_family_count_p: usize,
    pub junk_family_count_s: usize,
}

impl ModPool {
    /// Build a complete `ModPool` from a loaded RePoE dataset and a `CraftSpec`.
    pub fn build(dataset: &RepoeDataset, spec: &CraftSpec) -> Result<Self> {
        let base = dataset.find_base(&spec.base_item)?.clone();
        let mut all_mods = dataset.mods_for_base(&base, spec.ilvl, true);
        // Deterministic ordering guarantees bit-for-bit reproducible concrete rollouts and benchmarks.
        all_mods.sort_by(|a, b| a.id.cmp(&b.id));
        if all_mods.is_empty() {
            return Err(anyhow!(
                "no eligible mods found for base '{}' at ilvl {}",
                base.name,
                spec.ilvl
            ));
        }

        // Flatten all unique target clauses from `all_of` and `at_least_groups`.
        let mut clauses: Vec<TargetClause> = Vec::new();
        let mut required_mask: u8 = 0;
        let mut at_least_masks: Vec<(usize, u8)> = Vec::new();

        for c in &spec.goal.all_of {
            let idx = find_or_push_clause(&mut clauses, c)?;
            required_mask |= 1 << idx;
        }
        for grp in &spec.goal.at_least_groups {
            let mut mask = 0u8;
            for c in &grp.of {
                let idx = find_or_push_clause(&mut clauses, c)?;
                mask |= 1 << idx;
            }
            at_least_masks.push((grp.k, mask));
        }

        // Collect all tags used by target mods to build compact relevant_tags bitmask.
        let mut tag_set = BTreeSet::new();
        for c in &clauses {
            for m in &all_mods {
                if mod_matches_clause(m, c) {
                    for t in &m.tags {
                        tag_set.insert(t.clone());
                    }
                }
            }
        }
        let relevant_tags: Vec<String> = tag_set.into_iter().take(MAX_RELEVANT_TAGS).collect();
        let tag_to_bit = |tags: &[String]| -> u8 {
            let mut mask = 0u8;
            for (bit, rt) in relevant_tags.iter().enumerate() {
                if tags.iter().any(|t| t == rt) {
                    mask |= 1 << bit;
                }
            }
            mask
        };

        // Resolve each target clause.
        let mut targets: Vec<ResolvedTarget> = Vec::with_capacity(clauses.len());
        let mut prefix_target_mask = 0u8;
        let mut suffix_target_mask = 0u8;
        let mut whittle_threshold_ilvl = u32::MAX;

        for (i, c) in clauses.iter().enumerate() {
            let matching: Vec<&ModDef> = all_mods
                .iter()
                .filter(|m| mod_matches_clause(m, c))
                .collect();
            if matching.is_empty() {
                return Err(anyhow!(
                    "target clause '{}' (<=T{}) matched 0 mods on base '{}' at ilvl {}",
                    c.group,
                    c.tier_max,
                    base.name,
                    spec.ilvl
                ));
            }
            let side = c.side.unwrap_or(matching[0].side);
            let lowest_ilvl = matching
                .iter()
                .map(|m| m.required_level)
                .min()
                .unwrap_or(1);
            whittle_threshold_ilvl = whittle_threshold_ilvl.min(lowest_ilvl);

            let mut tmask = 0u8;
            for m in &matching {
                tmask |= tag_to_bit(&m.tags);
            }

            match side {
                AffixSide::Prefix => prefix_target_mask |= 1 << i,
                AffixSide::Suffix => suffix_target_mask |= 1 << i,
            }

            targets.push(ResolvedTarget {
                index: i,
                group: c.group.clone(),
                side,
                tier_max: c.tier_max,
                min_required_level: c.min_required_level.unwrap_or(0),
                lowest_satisfying_ilvl: lowest_ilvl,
                tag_mask: tmask,
                clause: c.clone(),
            });
        }

        if whittle_threshold_ilvl == u32::MAX {
            whittle_threshold_ilvl = 1;
        }

        let is_tablet = base.domain == "tablet"
            || base.item_class.eq_ignore_ascii_case("TowerAugmentation")
            || base.tags.iter().any(|t| t == "tower_augment");
        let is_jewel = base.item_class.eq_ignore_ascii_case("Jewel")
            || base.item_class.eq_ignore_ascii_case("AbyssJewel")
            || base.tags.iter().any(|t| t == "jewel");
        let (max_prefixes, max_suffixes) = if is_tablet || is_jewel { (2, 2) } else { (3, 3) };

        let goal = GoalEvaluator {
            targets: targets.clone(),
            required_mask,
            at_least_masks,
            prefix_target_mask,
            suffix_target_mask,
            min_open_prefixes: spec.goal.min_open_prefixes,
            min_open_suffixes: spec.goal.min_open_suffixes,
            max_prefixes,
            max_suffixes,
            whittle_threshold_ilvl,
        };

        // Group into regular, desecrated, and exclusive 1.0.0 Bloodforged families.
        let (regular_families, desecrated_families, bloodforged_families) =
            group_families(&all_mods, &targets);

        let (avg_junk_family_weight_p, junk_family_count_p) =
            compute_avg_junk_family_weight(&regular_families, AffixSide::Prefix);
        let (avg_junk_family_weight_s, junk_family_count_s) =
            compute_avg_junk_family_weight(&regular_families, AffixSide::Suffix);

        let mut bloodforged_only_required_mask = 0u8;
        for (i, t) in targets.iter().enumerate() {
            if (required_mask & (1 << i)) == 0 {
                continue;
            }
            let matching: Vec<&ModDef> = all_mods
                .iter()
                .filter(|m| mod_matches_clause(m, &t.clause))
                .collect();
            if !matching.is_empty() && matching.iter().all(|m| m.is_bloodforged) {
                bloodforged_only_required_mask |= 1 << i;
            }
        }

        Ok(Self {
            base,
            ilvl: spec.ilvl,
            max_prefixes,
            max_suffixes,
            is_tablet,
            all_mods,
            regular_families,
            desecrated_families,
            bloodforged_families,
            bloodforged_only_required_mask,
            goal,
            relevant_tags,
            avg_junk_family_weight_p,
            avg_junk_family_weight_s,
            junk_family_count_p,
            junk_family_count_s,
        })
    }

    /// Exact dead-end detector: returns `true` if `state` can NEVER satisfy `self.goal`
    /// without abandoning/restarting the base (e.g. fractured too many junk mods on a required side,
    /// or fractured before acquiring a Bloodforged-only required target).
    pub fn is_permanently_bricked(&self, state: &CraftState) -> bool {
        if self.goal.is_goal(state) {
            return false;
        }
        let req_p = (self.goal.required_mask & self.goal.prefix_target_mask).count_ones() as u8;
        let req_s = (self.goal.required_mask & self.goal.suffix_target_mask).count_ones() as u8;
        if state.fractured.junk_p + req_p + self.goal.min_open_prefixes > self.max_prefixes {
            return true;
        }
        if state.fractured.junk_s + req_s + self.goal.min_open_suffixes > self.max_suffixes {
            return true;
        }
        if (state.fractured.blocked_target_mask & self.goal.required_mask) != 0 {
            return true;
        }
        if state.has_any_fractured()
            && (state.target_mask & self.bloodforged_only_required_mask)
                != self.bloodforged_only_required_mask
        {
            return true;
        }
        false
    }

    /// Return a cloned `ModPool` with every mod's spawn weight randomly perturbed within `±pct%`.
    /// Used for PoE2 weight-uncertainty sensitivity analysis.
    pub fn perturbed<R: Rng>(&self, pct: f64, rng: &mut R) -> Self {
        let frac = (pct / 100.0).clamp(0.0, 0.95);
        let scale_mod = |m: &ModDef, rng: &mut R| -> ModDef {
            let mut copy = m.clone();
            if copy.weight > 0 {
                let factor = rng.gen_range((1.0 - frac)..=(1.0 + frac));
                copy.weight = ((copy.weight as f64) * factor).round().max(1.0) as u32;
            }
            copy
        };

        let all_mods: Vec<ModDef> = self.all_mods.iter().map(|m| scale_mod(m, rng)).collect();
        let (regular_families, desecrated_families, bloodforged_families) =
            group_families(&all_mods, &self.goal.targets);
        let (avg_junk_family_weight_p, junk_family_count_p) =
            compute_avg_junk_family_weight(&regular_families, AffixSide::Prefix);
        let (avg_junk_family_weight_s, junk_family_count_s) =
            compute_avg_junk_family_weight(&regular_families, AffixSide::Suffix);

        Self {
            base: self.base.clone(),
            ilvl: self.ilvl,
            max_prefixes: self.max_prefixes,
            max_suffixes: self.max_suffixes,
            is_tablet: self.is_tablet,
            all_mods,
            regular_families,
            desecrated_families,
            bloodforged_families,
            bloodforged_only_required_mask: self.bloodforged_only_required_mask,
            goal: self.goal.clone(),
            relevant_tags: self.relevant_tags.clone(),
            avg_junk_family_weight_p,
            avg_junk_family_weight_s,
            junk_family_count_p,
            junk_family_count_s,
        }
    }

    /// Compute the relevant tag bitmask for a slice of tag strings.
    pub fn tag_bitmask(&self, tags: &[String]) -> u8 {
        let mut mask = 0u8;
        for (bit, rt) in self.relevant_tags.iter().enumerate() {
            if tags.iter().any(|t| t == rt) {
                mask |= 1 << bit;
            }
        }
        mask
    }

    /// Return eligible mods in a single `ModFamily` under a PoE2 minimum modifier level floor.
    ///
    /// Implements the verified PoE2 rule:
    /// - Include all mods with `required_level >= orb_floor`.
    /// - If *no* tier in the family meets `orb_floor`, fallback to the family's highest-level tier.
    pub fn eligible_family_mods<'a>(&self, fam: &'a ModFamily, orb_floor: u32) -> Vec<&'a ModDef> {
        let spawnable: Vec<&ModDef> = fam
            .mods
            .iter()
            .filter(|m| m.weight > 0 && !m.is_essence_only && m.required_level <= self.ilvl)
            .collect();
        if spawnable.is_empty() {
            return Vec::new();
        }
        if orb_floor == 0 {
            return spawnable;
        }
        let above: Vec<&ModDef> = spawnable
            .iter()
            .copied()
            .filter(|m| m.required_level >= orb_floor)
            .collect();
        if !above.is_empty() {
            above
        } else {
            // Max-tier fallback rule
            let best = spawnable
                .iter()
                .copied()
                .max_by_key(|m| m.required_level)
                .unwrap();
            vec![best]
        }
    }

    /// Compute the probability distribution over `RollOutcome` for adding a single random modifier
    /// from the regular pool in an abstract `CraftState`.
    ///
    /// - `allowed_side`: `Some(Prefix)` / `Some(Suffix)` for Sinistral/Dextral or full other side; `None` for either open side.
    /// - `orb_floor`: `0` (Normal), `35` (Greater), or `50` (Perfect).
    /// - `homogenise_tag_mask`: `Some(mask)` when `Omen of Homogenising` restricts rolls to share a tag with existing item mods.
    /// - `track_whittling` / `track_homogenising`: whether to split junk buckets by ilvl / tags.
    pub fn roll_distribution_abstract(
        &self,
        state: &CraftState,
        allowed_side: Option<AffixSide>,
        orb_floor: u32,
        homogenise_tag_mask: Option<u8>,
        track_whittling: bool,
        track_homogenising: bool,
    ) -> Vec<(RollOutcome, f64)> {
        self.roll_distribution_with_slots(
            state,
            state.open_p_for_rare_cap(self.max_prefixes),
            state.open_s_for_rare_cap(self.max_suffixes),
            allowed_side,
            orb_floor,
            homogenise_tag_mask,
            track_whittling,
            track_homogenising,
        )
    }

    /// Compute the probability distribution over `RollOutcome` for PoE2 1.0.0 Bloodvial Reforging.
    ///
    /// Strictly draws ONLY from `self.bloodforged_families` (exclusive Bloodforged suffix pool,
    /// min modifier level 65) — NEVER from the regular item suffix pool!
    pub fn bloodforged_suffix_distribution(
        &self,
        state: &CraftState,
        track_whittling: bool,
        track_homogenising: bool,
    ) -> Vec<(RollOutcome, f64)> {
        if self.bloodforged_families.is_empty() {
            return Vec::new();
        }
        let mut weights: HashMap<RollOutcome, f64> = HashMap::new();
        let mut total = 0.0;

        let occupied_targets = state.target_mask | state.blocked_target_mask;
        for fam in &self.bloodforged_families {
            if fam.side != AffixSide::Suffix {
                continue;
            }
            if (occupied_targets & fam.conflict_target_mask) != 0 {
                continue;
            }
            let eligible = self.eligible_family_mods(fam, BLOODVIAL_ILVL_FLOOR);
            for m in eligible {
                let w = m.weight as f64;
                if w <= 0.0 {
                    continue;
                }
                let is_low = track_whittling && m.required_level < self.goal.whittle_threshold_ilvl;
                let tmask = if track_homogenising {
                    self.tag_bitmask(&m.tags)
                } else {
                    0
                };
                let outcome = if let Some(t_idx) = fam.target_index {
                    if mod_matches_clause(m, &self.goal.targets[t_idx].clause) {
                        RollOutcome::Target(t_idx as u8)
                    } else {
                        RollOutcome::BlockedTarget {
                            idx: t_idx as u8,
                            is_low_ilvl: is_low,
                            tag_mask: tmask,
                        }
                    }
                } else {
                    RollOutcome::Junk {
                        side: AffixSide::Suffix,
                        is_low_ilvl: is_low,
                        tag_mask: tmask,
                    }
                };
                *weights.entry(outcome).or_insert(0.0) += w;
                total += w;
            }
        }

        if total <= 0.0 {
            return Vec::new();
        }
        let mut out: Vec<(RollOutcome, f64)> =
            weights.into_iter().map(|(o, w)| (o, w / total)).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Roll distribution parameterized by explicit available `(avail_p, avail_s)` slots
    /// (used for Magic Augmentation `1P/1S` cap as well as Rare `3P/3S` capacity).
    #[allow(clippy::too_many_arguments)]
    pub fn roll_distribution_with_slots(
        &self,
        state: &CraftState,
        avail_p: u8,
        avail_s: u8,
        allowed_side: Option<AffixSide>,
        orb_floor: u32,
        homogenise_tag_mask: Option<u8>,
        track_whittling: bool,
        track_homogenising: bool,
    ) -> Vec<(RollOutcome, f64)> {
        let can_p = avail_p > 0 && allowed_side != Some(AffixSide::Suffix);
        let can_s = avail_s > 0 && allowed_side != Some(AffixSide::Prefix);
        if !can_p && !can_s {
            return Vec::new();
        }

        // Discount generic junk weight proportionally to how many non-target junk families are already occupied
        // on each side (excluding blocked-target mods, which occupy target families rather than generic junk!).
        let blocked_p = (state.blocked_target_mask & self.goal.prefix_target_mask).count_ones() as u8;
        let blocked_s = (state.blocked_target_mask & self.goal.suffix_target_mask).count_ones() as u8;
        let jp = state
            .junk_p_total(self.goal.prefix_target_mask)
            .saturating_sub(blocked_p) as f64;
        let js = state
            .junk_s_total(self.goal.suffix_target_mask)
            .saturating_sub(blocked_s) as f64;
        let junk_scale_p = if self.junk_family_count_p > 0 {
            ((self.junk_family_count_p as f64 - jp).max(0.0)) / (self.junk_family_count_p as f64)
        } else {
            1.0
        };
        let junk_scale_s = if self.junk_family_count_s > 0 {
            ((self.junk_family_count_s as f64 - js).max(0.0)) / (self.junk_family_count_s as f64)
        } else {
            1.0
        };

        let mut bucket_weights: HashMap<RollOutcome, f64> = HashMap::new();
        let mut total_weight = 0.0f64;
        let occupied_targets = state.target_mask | state.blocked_target_mask;

        for fam in &self.regular_families {
            if fam.side == AffixSide::Prefix && !can_p {
                continue;
            }
            if fam.side == AffixSide::Suffix && !can_s {
                continue;
            }
            // Exclude mod families that share any group with an already-present target OR wrong-tier blocked target!
            if (occupied_targets & fam.conflict_target_mask) != 0 {
                continue;
            }

            let eligible = self.eligible_family_mods(fam, orb_floor);
            let junk_scale = if fam.target_index.is_some() {
                1.0
            } else if fam.side == AffixSide::Prefix {
                junk_scale_p
            } else {
                junk_scale_s
            };

            for m in eligible {
                let m_tags = self.tag_bitmask(&m.tags);
                if let Some(req_tags) = homogenise_tag_mask
                    && req_tags != 0
                    && (m_tags & req_tags) == 0
                {
                    continue;
                }

                let w = (m.weight as f64) * junk_scale;
                if w <= 0.0 {
                    continue;
                }

                let is_low = track_whittling && m.required_level < self.goal.whittle_threshold_ilvl;
                let tmask = if track_homogenising { m_tags } else { 0 };
                let outcome = if let Some(t_idx) = fam.target_index {
                    if mod_matches_clause(m, &self.goal.targets[t_idx].clause) {
                        RollOutcome::Target(t_idx as u8)
                    } else {
                        RollOutcome::BlockedTarget {
                            idx: t_idx as u8,
                            is_low_ilvl: is_low,
                            tag_mask: tmask,
                        }
                    }
                } else {
                    RollOutcome::Junk {
                        side: fam.side,
                        is_low_ilvl: is_low,
                        tag_mask: tmask,
                    }
                };

                *bucket_weights.entry(outcome).or_insert(0.0) += w;
                total_weight += w;
            }
        }

        if total_weight <= 0.0 {
            return Vec::new();
        }

        let mut out: Vec<(RollOutcome, f64)> = bucket_weights
            .into_iter()
            .map(|(k, w)| (k, w / total_weight))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Weighted roll distribution for PoE2 `Omen of Catalysing Exaltation`:
    /// multiplies the spawn weight of every eligible modifier whose tags intersect `catalyst_tags`
    /// by `weight_mult` (e.g., 4.0x at 20% quality, 7.0x at 40% quality on Breach Rings).
    pub fn roll_distribution_catalysed(
        &self,
        state: &CraftState,
        allowed_side: Option<AffixSide>,
        orb_floor: u32,
        catalyst_tags: &[&str],
        weight_mult: f64,
        track_whittling: bool,
        track_homogenising: bool,
    ) -> Vec<(RollOutcome, f64)> {
        let open_p = state.open_p_for_rare_cap(self.max_prefixes);
        let open_s = state.open_s_for_rare_cap(self.max_suffixes);
        let can_p = open_p > 0 && allowed_side != Some(AffixSide::Suffix);
        let can_s = open_s > 0 && allowed_side != Some(AffixSide::Prefix);
        if !can_p && !can_s {
            return Vec::new();
        }

        let jp = state.junk_p_total(self.goal.prefix_target_mask) as usize;
        let js = state.junk_s_total(self.goal.suffix_target_mask) as usize;
        let junk_scale_p = if self.junk_family_count_p > 0 {
            ((self.junk_family_count_p.saturating_sub(jp)) as f64)
                / (self.junk_family_count_p as f64)
        } else {
            0.0
        };
        let junk_scale_s = if self.junk_family_count_s > 0 {
            ((self.junk_family_count_s.saturating_sub(js)) as f64)
                / (self.junk_family_count_s as f64)
        } else {
            0.0
        };

        let mut bucket_weights: HashMap<RollOutcome, f64> = HashMap::new();
        let mut total_weight = 0.0;
        let occupied_targets = state.target_mask | state.blocked_target_mask;

        for fam in &self.regular_families {
            if fam.side == AffixSide::Prefix && !can_p {
                continue;
            }
            if fam.side == AffixSide::Suffix && !can_s {
                continue;
            }
            if (occupied_targets & fam.conflict_target_mask) != 0 {
                continue;
            }
            let eligible = self.eligible_family_mods(fam, orb_floor);
            let junk_scale = if fam.target_index.is_some() {
                1.0
            } else if fam.side == AffixSide::Prefix {
                junk_scale_p
            } else {
                junk_scale_s
            };
            for m in eligible {
                let matches_cat = m
                    .tags
                    .iter()
                    .any(|t| catalyst_tags.iter().any(|ct| ct.eq_ignore_ascii_case(t)));
                let mult = if matches_cat { weight_mult } else { 1.0 };
                let w = (m.weight as f64) * junk_scale * mult;
                if w <= 0.0 {
                    continue;
                }
                let is_low = track_whittling && m.required_level < self.goal.whittle_threshold_ilvl;
                let tmask = if track_homogenising {
                    self.tag_bitmask(&m.tags)
                } else {
                    0
                };
                let outcome = if let Some(t_idx) = fam.target_index {
                    if mod_matches_clause(m, &self.goal.targets[t_idx].clause) {
                        RollOutcome::Target(t_idx as u8)
                    } else {
                        RollOutcome::BlockedTarget {
                            idx: t_idx as u8,
                            is_low_ilvl: is_low,
                            tag_mask: tmask,
                        }
                    }
                } else {
                    RollOutcome::Junk {
                        side: fam.side,
                        is_low_ilvl: is_low,
                        tag_mask: tmask,
                    }
                };
                *bucket_weights.entry(outcome).or_insert(0.0) += w;
                total_weight += w;
            }
        }

        if total_weight <= 0.0 {
            return Vec::new();
        }
        let mut out: Vec<(RollOutcome, f64)> = bucket_weights
            .into_iter()
            .map(|(k, w)| (k, w / total_weight))
            .collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1));
        out
    }

    /// Compute exact 3-of-N without-replacement reveal draws (PoE2 Desecration / PoE1 Veiled Orb).
    ///
    /// Authentic PoE2 Well of Souls rule: the reveal pool combines **all regular item mod families
    /// on that side PLUS exclusive Abyssal/Desecrated mod families** (deduplicated by group), using
    /// exact tier weights so lower-tier rolls of a target family properly count as misses.
    pub fn reveal_3_distribution_abstract(
        &self,
        state: &CraftState,
        side: AffixSide,
        track_whittling: bool,
        track_homogenising: bool,
    ) -> Vec<(f64, Vec<RollOutcome>)> {
        self.reveal_3_distribution_abstract_with_floor(
            state,
            side,
            0,
            track_whittling,
            track_homogenising,
        )
    }

    /// 3-of-N without-replacement reveal draws with an explicit minimum modifier level floor
    /// (`0` for Preserved Bones, `40` for PoE2 Ancient Bones).
    pub fn reveal_3_distribution_abstract_with_floor(
        &self,
        state: &CraftState,
        side: AffixSide,
        orb_floor: u32,
        track_whittling: bool,
        track_homogenising: bool,
    ) -> Vec<(f64, Vec<RollOutcome>)> {
        self.reveal_3_distribution_filtered(
            state,
            side,
            orb_floor,
            None,
            track_whittling,
            track_homogenising,
        )
    }

    /// 3-of-N without-replacement reveal draws with optional Lich pool filter
    /// (`Some("amanamu")` for Omen of the Liege, `Some("kurgal")` for Blackblooded,
    /// `Some("ulaman")` for Sovereign).
    pub fn reveal_3_distribution_filtered(
        &self,
        state: &CraftState,
        side: AffixSide,
        orb_floor: u32,
        lich_filter: Option<&str>,
        track_whittling: bool,
        track_homogenising: bool,
    ) -> Vec<(f64, Vec<RollOutcome>)> {
        let mut seen_groups: HashSet<&str> = HashSet::new();
        let mut source_fams: Vec<&ModFamily> = Vec::new();
        if let Some(lich) = lich_filter {
            for f in &self.desecrated_families {
                if f.side == side
                    && f.mods
                        .iter()
                        .any(|m| m.id.to_ascii_lowercase().contains(lich))
                    && seen_groups.insert(f.group.as_str())
                {
                    source_fams.push(f);
                }
            }
        } else {
            for f in &self.regular_families {
                if f.side == side {
                    seen_groups.insert(f.group.as_str());
                    source_fams.push(f);
                }
            }
            for f in &self.desecrated_families {
                if f.side == side && seen_groups.insert(f.group.as_str()) {
                    source_fams.push(f);
                }
            }
        }

        // Build per-family (weight, outcome-split) entries.
        // Because in PoE2 Well of Souls a family can only appear ONCE among the 3 revealed choices,
        // each family is drawn without replacement by its TOTAL family weight, and if a target family
        // is drawn, it rolls its satisfying tiers vs non-satisfying tiers proportionally!
        struct FamSlot {
            weight: f64,
            hit_prob: f64,
            hit_outcome: Option<RollOutcome>,
            miss_outcome: RollOutcome,
        }

        let mut fam_slots: Vec<FamSlot> = Vec::new();
        let occupied_targets = state.target_mask | state.blocked_target_mask;
        for fam in source_fams {
            // Block same-side AND cross-side mutually exclusive mod groups already present on the item!
            if (occupied_targets & fam.conflict_target_mask) != 0 {
                continue;
            }
            let eligible = self.eligible_family_mods(fam, orb_floor);
            if eligible.is_empty() {
                continue;
            }
            let total_w: f64 = eligible.iter().map(|m| m.weight as f64).sum();
            if total_w <= 0.0 {
                continue;
            }
            if let Some(t_idx) = fam.target_index {
                let hit_w: f64 = eligible
                    .iter()
                    .filter(|m| mod_matches_clause(m, &self.goal.targets[t_idx].clause))
                    .map(|m| m.weight as f64)
                    .sum();
                let low_miss = track_whittling
                    && eligible.iter().any(|m| {
                        !mod_matches_clause(m, &self.goal.targets[t_idx].clause)
                            && m.required_level < self.goal.whittle_threshold_ilvl
                    });
                let tmask = if track_homogenising {
                    eligible
                        .first()
                        .map(|m| self.tag_bitmask(&m.tags))
                        .unwrap_or(0)
                } else {
                    0
                };
                fam_slots.push(FamSlot {
                    weight: total_w,
                    hit_prob: (hit_w / total_w).clamp(0.0, 1.0),
                    hit_outcome: if hit_w > 0.0 {
                        Some(RollOutcome::Target(t_idx as u8))
                    } else {
                        None
                    },
                    miss_outcome: RollOutcome::BlockedTarget {
                        idx: t_idx as u8,
                        is_low_ilvl: low_miss,
                        tag_mask: tmask,
                    },
                });
            } else {
                let low_w: f64 = eligible
                    .iter()
                    .filter(|m| m.required_level < self.goal.whittle_threshold_ilvl)
                    .map(|m| m.weight as f64)
                    .sum();
                let is_low = track_whittling && (low_w >= 0.5 * total_w);
                let tmask = if track_homogenising {
                    eligible
                        .first()
                        .map(|m| self.tag_bitmask(&m.tags))
                        .unwrap_or(0)
                } else {
                    0
                };
                fam_slots.push(FamSlot {
                    weight: total_w,
                    hit_prob: 0.0,
                    hit_outcome: None,
                    miss_outcome: RollOutcome::Junk {
                        side,
                        is_low_ilvl: is_low,
                        tag_mask: tmask,
                    },
                });
            }
        }

        if fam_slots.is_empty() {
            return Vec::new();
        }

        // Collapse excessive non-target junk families into <= 6 representative buckets if > 16 families
        // so exact 3-of-N without-replacement enumeration stays blazingly fast (< 1ms).
        if fam_slots.len() > 16 {
            let mut kept = Vec::new();
            let mut junk_buckets: HashMap<RollOutcome, (f64, usize)> = HashMap::new();
            for fs in fam_slots {
                if fs.hit_outcome.is_some() {
                    kept.push(fs);
                } else {
                    let e = junk_buckets.entry(fs.miss_outcome).or_insert((0.0, 0));
                    e.0 += fs.weight;
                    e.1 += 1;
                }
            }
            for (out, (sum_w, cnt)) in junk_buckets {
                let pieces = cnt.min(3);
                let each_w = sum_w / (pieces as f64);
                for _ in 0..pieces {
                    kept.push(FamSlot {
                        weight: each_w,
                        hit_prob: 0.0,
                        hit_outcome: None,
                        miss_outcome: out,
                    });
                }
            }
            fam_slots = kept;
        }

        let n = fam_slots.len();
        let draw_k = n.min(3);
        let total_w: f64 = fam_slots.iter().map(|f| f.weight).sum();
        if total_w <= 0.0 {
            return Vec::new();
        }

        // Helper: expand a chosen tuple of family indices into (prob, deduplicated RollOutcomes)
        // accounting for each target family's tier hit_prob vs miss_prob.
        let mut dist: HashMap<Vec<RollOutcome>, f64> = HashMap::new();
        let mut record_draw = |p_draw: f64, chosen: &[usize]| {
            // At most 3 families -> at most 2^3 = 8 tier hit/miss branches.
            let mut branches: Vec<(f64, Vec<RollOutcome>)> = vec![(p_draw, Vec::with_capacity(3))];
            for &idx in chosen {
                let fs = &fam_slots[idx];
                if let Some(hit_o) = fs.hit_outcome {
                    let mut next_b = Vec::with_capacity(branches.len() * 2);
                    for (bp, mut outs) in branches {
                        if fs.hit_prob > 0.0 {
                            let mut o_hit = outs.clone();
                            o_hit.push(hit_o);
                            next_b.push((bp * fs.hit_prob, o_hit));
                        }
                        if fs.hit_prob < 1.0 {
                            outs.push(fs.miss_outcome);
                            next_b.push((bp * (1.0 - fs.hit_prob), outs));
                        }
                    }
                    branches = next_b;
                } else {
                    for (_, outs) in &mut branches {
                        outs.push(fs.miss_outcome);
                    }
                }
            }
            for (bp, mut outs) in branches {
                if bp > 0.0 {
                    dedup_outcomes(&mut outs);
                    *dist.entry(outs).or_insert(0.0) += bp;
                }
            }
        };

        if draw_k == 1 {
            for i in 0..n {
                record_draw(fam_slots[i].weight / total_w, &[i]);
            }
        } else if draw_k == 2 {
            for i in 0..n {
                let pi = fam_slots[i].weight / total_w;
                let rem1 = total_w - fam_slots[i].weight;
                if rem1 <= 0.0 {
                    continue;
                }
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    record_draw(pi * (fam_slots[j].weight / rem1), &[i, j]);
                }
            }
        } else {
            for i in 0..n {
                let pi = fam_slots[i].weight / total_w;
                let rem1 = total_w - fam_slots[i].weight;
                if rem1 <= 0.0 {
                    continue;
                }
                for j in 0..n {
                    if j == i {
                        continue;
                    }
                    let pij = pi * (fam_slots[j].weight / rem1);
                    let rem2 = rem1 - fam_slots[j].weight;
                    if rem2 <= 0.0 {
                        continue;
                    }
                    for k in 0..n {
                        if k == i || k == j {
                            continue;
                        }
                        record_draw(pij * (fam_slots[k].weight / rem2), &[i, j, k]);
                    }
                }
            }
        }

        dist.into_iter().map(|(opts, p)| (p, opts)).collect()
    }

    /// Exact single-mod roll distribution for a CONCRETE item (excludes exact present groups, uses exact tags).
    pub fn roll_distribution_exact(
        &self,
        existing_groups: &HashSet<String>,
        allowed_side: Option<AffixSide>,
        open_p: u8,
        open_s: u8,
        orb_floor: u32,
        homogenise_tags: Option<&HashSet<String>>,
    ) -> Vec<(&ModDef, f64)> {
        let can_p = open_p > 0 && allowed_side != Some(AffixSide::Suffix);
        let can_s = open_s > 0 && allowed_side != Some(AffixSide::Prefix);
        if !can_p && !can_s {
            return Vec::new();
        }

        let mut mods_w: Vec<(&ModDef, f64)> = Vec::new();
        let mut total_w = 0.0;

        for fam in &self.regular_families {
            if fam.side == AffixSide::Prefix && !can_p {
                continue;
            }
            if fam.side == AffixSide::Suffix && !can_s {
                continue;
            }
            if existing_groups.contains(&fam.group)
                || fam.groups.iter().any(|g| existing_groups.contains(g))
            {
                continue;
            }

            for m in self.eligible_family_mods(fam, orb_floor) {
                if let Some(htags) = homogenise_tags
                    && !htags.is_empty()
                    && !m.tags.iter().any(|t| htags.contains(t))
                {
                    continue;
                }
                let w = m.weight as f64;
                if w > 0.0 {
                    mods_w.push((m, w));
                    total_w += w;
                }
            }
        }

        if total_w <= 0.0 {
            return Vec::new();
        }
        for (_, w) in &mut mods_w {
            *w /= total_w;
        }
        mods_w
    }

    /// Map a concrete mod to whether it satisfies a target clause.
    pub fn classify_mod(&self, m: &ModDef) -> Option<usize> {
        for (i, t) in self.goal.targets.iter().enumerate() {
            if mod_matches_clause(m, &t.clause) {
                return Some(i);
            }
        }
        None
    }

    /// Estimate PoE2 Recombinator base success probability for selecting 1 target mod from Item A
    /// and 1 target mod from Donor B onto the target base.
    ///
    /// Calibrated to Prohibited Library's side-normalized weight curve:
    /// - Normalizes each mod's tier weight against its OWN side's pool weight (prefix vs suffix).
    /// - Ultra-rare pairs (e.g. +3 Spell weight 150 + T1 Spirit weight 250) -> ~20-26% base (~36-45% Lucky).
    /// - Asymmetric or moderate T1 pairs (e.g. +5 Lightning + T1 Spell Dmg, or T1 Flat ES + T1 %ES)
    ///   -> ~32-48% base (~54-73% Lucky with Omen of Recombination).
    pub fn estimate_recombinator_prob(&self, target_a: usize, target_b: usize) -> f64 {
        let side_rel_weight = |t_idx: usize| -> f64 {
            let t = &self.goal.targets[t_idx];
            let side_total: f64 = self
                .regular_families
                .iter()
                .filter(|f| f.side == t.side)
                .flat_map(|f| f.mods.iter())
                .filter(|m| !m.is_essence_only)
                .map(|m| m.weight as f64)
                .sum::<f64>()
                .max(5_000.0);

            let fam = self
                .regular_families
                .iter()
                .find(|f| f.group == t.group && f.side == t.side);
            let target_w: f64 = fam
                .map(|f| {
                    f.mods
                        .iter()
                        .filter(|m| mod_matches_clause(m, &t.clause))
                        .map(|m| m.weight as f64)
                        .sum()
                })
                .unwrap_or(500.0)
                .max(50.0);

            (target_w / side_total).clamp(1e-4, 0.5)
        };

        let ra = side_rel_weight(target_a);
        let rb = side_rel_weight(target_b);
        // Side-normalized geometric mean ratio; power 0.16 matches empirical PoE2 Recombinator UI odds.
        let geom = (ra * rb).sqrt();
        (0.74 * geom.powf(0.16)).clamp(0.10, 0.68)
    }

    /// Build the initial `CraftState` from a `BuyInBase`, respecting explicit or inferred `ItemRarity`.
    pub fn state_from_buy_in_base(
        &self,
        base: &BuyInBase,
        spec: &CraftSpec,
        track_whittling: bool,
        track_homogenising: bool,
    ) -> Result<CraftState> {
        let mut s = self.state_from_initial_mods(
            &base.initial_mods,
            track_whittling,
            track_homogenising,
        )?;
        let has_magic_pipeline = spec.has_method(CraftingMethod::TransmuteAugment)
            || spec.has_method(CraftingMethod::GreaterTransmuteAugment)
            || spec.has_method(CraftingMethod::PerfectTransmuteAugment)
            || spec.has_method(CraftingMethod::Alchemy);

        s.rarity = match base.rarity {
            Some(r) => r,
            None => {
                if base.initial_mods.is_empty() && has_magic_pipeline {
                    ItemRarity::Normal
                } else {
                    ItemRarity::Rare
                }
            }
        };
        Ok(s)
    }

    /// Build the initial `CraftState` corresponding to a `BuyInBase`'s starting mods.
    pub fn state_from_initial_mods(
        &self,
        initial_mods: &[crate::data::spec::InitialModSpec],
        track_whittling: bool,
        track_homogenising: bool,
    ) -> Result<CraftState> {
        let mut s = CraftState::empty_rare();
        for im in initial_mods {
            let mut matched_target: Option<usize> = None;
            for (i, t) in self.goal.targets.iter().enumerate() {
                if t.group == im.group
                    && im.side.is_none_or(|sd| sd == t.side)
                    && im.tier_max <= t.tier_max
                {
                    matched_target = Some(i);
                    break;
                }
            }
            if let Some(idx) = matched_target {
                let side = self.goal.targets[idx].side;
                s.target_mask |= 1 << idx;
                match side {
                    AffixSide::Prefix => s.open_p = s.open_p.saturating_sub(1),
                    AffixSide::Suffix => s.open_s = s.open_s.saturating_sub(1),
                }
                if im.fractured {
                    s.fractured.mark_target(idx as u8);
                }
                if im.desecrated {
                    s.desecrated = DesecratedSlot::Target(idx as u8);
                }
                if im.crafted {
                    s.crafted = CraftedSlot::Target(idx as u8);
                }
            } else {
                // Check if initial mod is a sub-target tier of a required target group (blocks that target!).
                let blocked_target = self.goal.targets.iter().position(|t| {
                    t.group == im.group && im.side.is_none_or(|sd| sd == t.side)
                });
                let side = blocked_target
                    .map(|idx| self.goal.targets[idx].side)
                    .or(im.side)
                    .unwrap_or_else(|| {
                        self.regular_families
                            .iter()
                            .find(|f| f.group == im.group)
                            .map(|f| f.side)
                            .unwrap_or(AffixSide::Prefix)
                    });
                if let Some(b_idx) = blocked_target {
                    s.blocked_target_mask |= 1 << b_idx;
                    match side {
                        AffixSide::Prefix => s.open_p = s.open_p.saturating_sub(1),
                        AffixSide::Suffix => s.open_s = s.open_s.saturating_sub(1),
                    }
                    if im.fractured {
                        s.fractured.mark_blocked_target(b_idx as u8, side);
                    }
                    if im.desecrated {
                        s.desecrated = DesecratedSlot::BlockedTarget {
                            idx: b_idx as u8,
                            is_low_ilvl: false,
                        };
                    }
                    if im.crafted {
                        s.crafted = CraftedSlot::BlockedTarget {
                            idx: b_idx as u8,
                            is_low_ilvl: false,
                        };
                    }
                } else {
                    match side {
                        AffixSide::Prefix => {
                            s.open_p = s.open_p.saturating_sub(1);
                            if im.fractured {
                                s.fractured.junk_p = s.fractured.junk_p.saturating_add(1);
                            }
                            if im.desecrated {
                                s.desecrated = DesecratedSlot::JunkPrefix { is_low_ilvl: false };
                            }
                            if im.crafted {
                                s.crafted = CraftedSlot::JunkPrefix { is_low_ilvl: false };
                            }
                        }
                        AffixSide::Suffix => {
                            s.open_s = s.open_s.saturating_sub(1);
                            if im.fractured {
                                s.fractured.junk_s = s.fractured.junk_s.saturating_add(1);
                            }
                            if im.desecrated {
                                s.desecrated = DesecratedSlot::JunkSuffix { is_low_ilvl: false };
                            }
                            if im.crafted {
                                s.crafted = CraftedSlot::JunkSuffix { is_low_ilvl: false };
                            }
                        }
                    }
                }
            }
        }
        Ok(s.canonicalize(
            self.goal.prefix_target_mask,
            self.goal.suffix_target_mask,
            track_whittling,
            track_homogenising,
        ))
    }
}

fn find_or_push_clause(clauses: &mut Vec<TargetClause>, c: &TargetClause) -> Result<usize> {
    if let Some(pos) = clauses.iter().position(|x| {
        x.group == c.group
            && x.side == c.side
            && x.tier_max == c.tier_max
            && x.min_required_level == c.min_required_level
    }) {
        return Ok(pos);
    }
    if clauses.len() >= MAX_TARGETS {
        return Err(anyhow!(
            "exceeded maximum supported distinct target clauses ({MAX_TARGETS})"
        ));
    }
    clauses.push(c.clone());
    Ok(clauses.len() - 1)
}

pub fn mod_matches_clause(m: &ModDef, c: &TargetClause) -> bool {
    if m.primary_group != c.group && !m.groups.iter().any(|g| g == &c.group) {
        return false;
    }
    if let Some(side) = c.side
        && m.side != side
    {
        return false;
    }
    if m.tier > c.tier_max {
        return false;
    }
    if let Some(min_lv) = c.min_required_level
        && m.required_level < min_lv
    {
        return false;
    }
    true
}

fn group_families(
    all_mods: &[ModDef],
    targets: &[ResolvedTarget],
) -> (Vec<ModFamily>, Vec<ModFamily>, Vec<ModFamily>) {
    let mut reg_map: HashMap<(AffixSide, String), Vec<ModDef>> = HashMap::new();
    let mut des_map: HashMap<(AffixSide, String), Vec<ModDef>> = HashMap::new();
    let mut bf_map: HashMap<(AffixSide, String), Vec<ModDef>> = HashMap::new();

    for m in all_mods {
        if m.is_bloodforged {
            bf_map
                .entry((m.side, m.primary_group.clone()))
                .or_default()
                .push(m.clone());
        } else if m.is_desecrated {
            des_map
                .entry((m.side, m.primary_group.clone()))
                .or_default()
                .push(m.clone());
        } else {
            reg_map
                .entry((m.side, m.primary_group.clone()))
                .or_default()
                .push(m.clone());
        }
    }

    // Precompute every group identifier associated with each target clause (including secondary groups)
    // so cross-side mutual exclusions (e.g. `of Ulaman` suffix vs Katla prefix sharing `AilmentEffect`)
    // are strictly enforced!
    let mut target_group_sets: Vec<HashSet<String>> = vec![HashSet::new(); targets.len()];
    for (i, t) in targets.iter().enumerate() {
        target_group_sets[i].insert(t.group.clone());
        for m in all_mods {
            if mod_matches_clause(m, &t.clause) {
                target_group_sets[i].insert(m.primary_group.clone());
                for g in &m.groups {
                    target_group_sets[i].insert(g.clone());
                }
            }
        }
    }

    let build_vec = |map: HashMap<(AffixSide, String), Vec<ModDef>>, is_des: bool| -> Vec<ModFamily> {
        let mut fams: Vec<ModFamily> = map
            .into_iter()
            .map(|((side, group), mods)| {
                let mut fam_groups: BTreeSet<String> = BTreeSet::new();
                fam_groups.insert(group.clone());
                for m in &mods {
                    fam_groups.insert(m.primary_group.clone());
                    for g in &m.groups {
                        fam_groups.insert(g.clone());
                    }
                }
                let groups: Vec<String> = fam_groups.into_iter().collect();

                let target_index = targets.iter().position(|t| {
                    t.side == side && (t.group == group || groups.iter().any(|g| g == &t.group))
                });

                let mut conflict_target_mask = 0u8;
                for (ti, t_set) in target_group_sets.iter().enumerate() {
                    if groups.iter().any(|g| t_set.contains(g)) {
                        conflict_target_mask |= 1 << ti;
                    }
                }

                ModFamily {
                    side,
                    group,
                    groups,
                    mods,
                    target_index,
                    conflict_target_mask,
                    is_desecrated: is_des,
                }
            })
            .collect();
        fams.sort_by(|a, b| a.side.cmp(&b.side).then_with(|| a.group.cmp(&b.group)));
        fams
    };

    (
        build_vec(reg_map, false),
        build_vec(des_map, true),
        build_vec(bf_map, false),
    )
}

fn compute_avg_junk_family_weight(families: &[ModFamily], side: AffixSide) -> (f64, usize) {
    let mut sum = 0.0;
    let mut count = 0usize;
    for f in families {
        if f.side == side && f.target_index.is_none() {
            let fw: f64 = f
                .mods
                .iter()
                .filter(|m| !m.is_essence_only)
                .map(|m| m.weight as f64)
                .sum();
            if fw > 0.0 {
                sum += fw;
                count += 1;
            }
        }
    }
    let avg = if count > 0 { sum / (count as f64) } else { 0.0 };
    (avg, count)
}

fn dedup_outcomes(opts: &mut Vec<RollOutcome>) {
    let mut unique = Vec::with_capacity(opts.len());
    for o in opts.drain(..) {
        if !unique.contains(&o) {
            unique.push(o);
        }
    }
    // Canonical order so identical choice sets merge cleanly in the HashMap.
    unique.sort_by_key(|o| match *o {
        RollOutcome::Target(i) => (0u8, i, 0u8, 0u8),
        RollOutcome::BlockedTarget {
            idx,
            is_low_ilvl,
            tag_mask,
        } => (1u8, idx, u8::from(is_low_ilvl), tag_mask),
        RollOutcome::Junk {
            side,
            is_low_ilvl,
            tag_mask,
        } => (
            2u8,
            match side {
                AffixSide::Prefix => 0,
                AffixSide::Suffix => 1,
            },
            u8::from(is_low_ilvl),
            tag_mask,
        ),
    });
    *opts = unique;
}
