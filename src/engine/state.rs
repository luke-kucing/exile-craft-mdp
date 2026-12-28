use std::fmt;

use serde::{Deserialize, Serialize};

use crate::data::repoe::AffixSide;
use crate::data::spec::{GoalSpec, ItemRarity, TargetClause};

/// Maximum distinct target clauses tracked in the compact bitmask state.
pub const MAX_TARGETS: usize = 8;
/// Maximum distinct target-relevant tags tracked in the tag bitmask (for Homogenising / PoE1 tag locks).
pub const MAX_RELEVANT_TAGS: usize = 8;

/// Compact multi-fracture state (supports single fractures from Fracturing Orbs as well as
/// simultaneous multi-fractures from Varric's Reforging Bench in PoE2 1.0.0!).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize)]
pub struct FracturedState {
    /// Bitmask of permanently fractured target clauses (`bit i` = target `i` is fractured).
    pub target_mask: u8,
    /// Bitmask of permanently fractured *sub-target* (wrong-tier) target families (`bit i` = target `i`
    /// is permanently blocked by a fractured lower tier; also counted inside `junk_p` / `junk_s`).
    pub blocked_target_mask: u8,
    /// Count of permanently fractured non-target (junk) prefixes (`0..=3`, includes fractured blocked prefix targets).
    pub junk_p: u8,
    /// Count of permanently fractured non-target (junk) suffixes (`0..=3`, includes fractured blocked suffix targets).
    pub junk_s: u8,
}

impl FracturedState {
    #[inline]
    pub fn none() -> Self {
        Self::default()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.target_mask == 0
            && self.blocked_target_mask == 0
            && self.junk_p == 0
            && self.junk_s == 0
    }

    #[inline]
    pub fn has_target(&self, idx: u8) -> bool {
        (self.target_mask & (1 << idx)) != 0
    }

    #[inline]
    pub fn has_blocked_target(&self, idx: u8) -> bool {
        (self.blocked_target_mask & (1 << idx)) != 0
    }

    #[inline]
    pub fn mark_target(&mut self, idx: u8) {
        self.target_mask |= 1 << idx;
    }

    #[inline]
    pub fn mark_blocked_target(&mut self, idx: u8, side: AffixSide) {
        if !self.has_blocked_target(idx) {
            self.blocked_target_mask |= 1 << idx;
            match side {
                AffixSide::Prefix => self.junk_p = self.junk_p.saturating_add(1),
                AffixSide::Suffix => self.junk_s = self.junk_s.saturating_add(1),
            }
        }
    }

    #[inline]
    pub fn total(&self) -> u8 {
        self.target_mask.count_ones() as u8 + self.junk_p + self.junk_s
    }
}

/// Tracks which modifier (if any) is currently the single Desecrated/Veiled mod on the item.
/// Essential for PoE2 `Omen of Light` (which deterministically annuls ONLY the desecrated mod!)
/// and PoE2 1.0.0 Fracturing Orb rules (Desecrated mods CANNOT be fractured).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum DesecratedSlot {
    None,
    Target(u8),
    BlockedTarget { idx: u8, is_low_ilvl: bool },
    JunkPrefix { is_low_ilvl: bool },
    JunkSuffix { is_low_ilvl: bool },
}

/// Tracks which modifier (if any) is currently the single Crafted Modifier (Essence / Alloy)
/// on a PoE2 item. Since Patch 0.5.0 (and in 1.0.0), items can hold at most ONE Crafted Modifier
/// at a time — even if fractured! Desecrated modifiers do NOT count toward this limit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum CraftedSlot {
    None,
    Target(u8),
    BlockedTarget { idx: u8, is_low_ilvl: bool },
    JunkPrefix { is_low_ilvl: bool },
    JunkSuffix { is_low_ilvl: bool },
}

/// PoE1 metamod lock flags (zeroed out in PoE2 mode).
pub const LOCK_PREFIXES: u8 = 1 << 0;
pub const LOCK_SUFFIXES: u8 = 1 << 1;

/// Compact, Copy, Markov-preserving feature-abstracted item state.
///
/// Unused mechanic dimensions are canonically zeroed when those methods are disabled
/// so the reachable state space stays minimal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub struct CraftState {
    /// Item rarity (`Normal`: 0 mods, `Magic`: max 1P + 1S, `Rare`: max 3P + 3S).
    pub rarity: ItemRarity,
    /// Bitmask of satisfied target clauses (bit `i` = target clause `i` present).
    pub target_mask: u8,
    /// Bitmask of target mod-groups currently occupied by a *wrong (sub-target) tier*
    /// (e.g. T5 Life when hunting T1 Life) — blocks rolling target `i` until removed!
    pub blocked_target_mask: u8,
    /// Open prefix slots remaining (relative to 3-slot Rare capacity: `0..=3`).
    pub open_p: u8,
    /// Open suffix slots remaining (relative to 3-slot Rare capacity: `0..=3`).
    pub open_s: u8,
    /// Permanently fractured modifiers (immune to Annul, Chaos, Essence, Whittling, Scour).
    pub fractured: FracturedState,
    /// Single Desecrated/Veiled modifier slot (removable deterministically via PoE2 `Omen of Light`,
    /// overwritable via PoE2 1.0.0 Forgemark/Bloodmark, and NOT fracturable in PoE2 1.0.0).
    pub desecrated: DesecratedSlot,
    /// Single Crafted Modifier slot (Essence / Alloy in PoE2 0.5+/1.0; max 1 per item, even if fractured).
    pub crafted: CraftedSlot,
    /// Unrevealed PoE2 1.0.0 Forgemarks sitting in prefix slots (counted within `junk_p_total`).
    pub forgemark_p: u8,
    /// Unrevealed PoE2 1.0.0 Forgemarks sitting in suffix slots (counted within `junk_s_total`).
    pub forgemark_s: u8,
    /// Tier of unrevealed Forgemarks (`0`=none, `1`=normal, `2`=greater lvl35+, `3`=perfect lvl50+).
    pub mark_tier: u8,
    /// Whether an unrevealed PoE2 1.0.0 Bloodmark (max 1, suffix-only) occupies a suffix slot.
    pub has_bloodmark: bool,
    /// Abyssal placeholder / unrevealed bone slot:
    /// - `0` = none
    /// - `1` / `2` = `Mark of the Abyssal Lord` (Prefix / Suffix, from `Essence of the Abyss`)
    /// - `3` / `4` = Unrevealed Preserved Bone held in Prefix / Suffix (bone already paid; free Well of Souls reveal)
    /// - `5` / `6` = Unrevealed Ancient Bone held in Prefix / Suffix (bone already paid; free Ancient reveal)
    pub abyss_mark: u8,
    /// Count of junk prefixes with `required_level < min_target_req_ilvl` (for PoE2 Whittling).
    pub junk_p_low: u8,
    /// Count of junk suffixes with `required_level < min_target_req_ilvl` (for PoE2 Whittling).
    pub junk_s_low: u8,
    /// Bitmask of target-relevant tags present on existing junk mods (for PoE2 Homogenising).
    pub junk_tags: u8,
    /// PoE1 metamod lock bitmask (`LOCK_PREFIXES`, `LOCK_SUFFIXES`).
    pub locks: u8,
}

impl CraftState {
    pub fn empty() -> Self {
        Self::empty_rare()
    }

    pub fn empty_normal() -> Self {
        Self {
            rarity: ItemRarity::Normal,
            target_mask: 0,
            blocked_target_mask: 0,
            open_p: 3,
            open_s: 3,
            fractured: FracturedState::none(),
            desecrated: DesecratedSlot::None,
            crafted: CraftedSlot::None,
            forgemark_p: 0,
            forgemark_s: 0,
            mark_tier: 0,
            has_bloodmark: false,
            abyss_mark: 0,
            junk_p_low: 0,
            junk_s_low: 0,
            junk_tags: 0,
            locks: 0,
        }
    }

    pub fn empty_rare() -> Self {
        Self {
            rarity: ItemRarity::Rare,
            target_mask: 0,
            blocked_target_mask: 0,
            open_p: 3,
            open_s: 3,
            fractured: FracturedState::none(),
            desecrated: DesecratedSlot::None,
            crafted: CraftedSlot::None,
            forgemark_p: 0,
            forgemark_s: 0,
            mark_tier: 0,
            has_bloodmark: false,
            abyss_mark: 0,
            junk_p_low: 0,
            junk_s_low: 0,
            junk_tags: 0,
            locks: 0,
        }
    }

    #[inline]
    pub fn has_desecrated(&self) -> bool {
        self.desecrated != DesecratedSlot::None
    }

    #[inline]
    pub fn has_crafted(&self) -> bool {
        self.crafted != CraftedSlot::None
    }

    #[inline]
    pub fn has_any_fractured(&self) -> bool {
        !self.fractured.is_empty()
    }

    #[inline]
    pub fn has_unrevealed_marks(&self) -> bool {
        self.forgemark_p > 0 || self.forgemark_s > 0 || self.has_bloodmark
    }

    #[inline]
    pub fn has_unrevealed_bone(&self) -> bool {
        self.abyss_mark >= 3
    }

    #[inline]
    pub fn unrevealed_bone_side(&self) -> Option<AffixSide> {
        match self.abyss_mark {
            3 | 5 => Some(AffixSide::Prefix),
            4 | 6 => Some(AffixSide::Suffix),
            _ => None,
        }
    }

    #[inline]
    pub fn unrevealed_bone_is_ancient(&self) -> bool {
        matches!(self.abyss_mark, 5 | 6)
    }

    /// Number of modifiers eligible to be fractured by a Fracturing Orb in PoE2 1.0.0
    /// (Desecrated mods, unrevealed Forgemarks/Bloodmarks, and Mark of the Abyssal Lord cannot be fractured).
    #[inline]
    pub fn fracturable_mods(&self) -> u8 {
        let non_frac = u8::from(self.has_desecrated())
            + self.forgemark_p
            + self.forgemark_s
            + u8::from(self.has_bloodmark)
            + u8::from(self.abyss_mark != 0);
        self.total_mods().saturating_sub(non_frac)
    }

    /// Available prefix slots on a Rare item respecting base affix cap (`max_p`: 2 for Tablets/Jewels, 3 for gear).
    #[inline]
    pub fn open_p_for_rare_cap(&self, max_p: u8) -> u8 {
        max_p.saturating_sub(self.filled_p())
    }

    /// Available suffix slots on a Rare item respecting base affix cap (`max_s`: 2 for Tablets/Jewels, 3 for gear).
    #[inline]
    pub fn open_s_for_rare_cap(&self, max_s: u8) -> u8 {
        max_s.saturating_sub(self.filled_s())
    }

    /// Available prefix slots respecting both current item rarity and Rare base cap (`max_p`).
    #[inline]
    pub fn open_p_for_cap(&self, max_p: u8) -> u8 {
        match self.rarity {
            ItemRarity::Normal => 1,
            ItemRarity::Magic => 1u8.saturating_sub(self.filled_p()),
            ItemRarity::Rare => self.open_p_for_rare_cap(max_p),
        }
    }

    /// Available suffix slots respecting both current item rarity and Rare base cap (`max_s`).
    #[inline]
    pub fn open_s_for_cap(&self, max_s: u8) -> u8 {
        match self.rarity {
            ItemRarity::Normal => 1,
            ItemRarity::Magic => 1u8.saturating_sub(self.filled_s()),
            ItemRarity::Rare => self.open_s_for_rare_cap(max_s),
        }
    }

    /// Available prefix slots respecting current item rarity (Magic allows at most 1P, Rare allows 3P).
    #[inline]
    pub fn open_p_for_rarity(&self) -> u8 {
        self.open_p_for_cap(3)
    }

    /// Available suffix slots respecting current item rarity (Magic allows at most 1S, Rare allows 3S).
    #[inline]
    pub fn open_s_for_rarity(&self) -> u8 {
        self.open_s_for_cap(3)
    }

    /// Number of filled prefix slots (`0..=3`).
    #[inline]
    pub fn filled_p(&self) -> u8 {
        3 - self.open_p
    }

    /// Number of filled suffix slots (`0..=3`).
    #[inline]
    pub fn filled_s(&self) -> u8 {
        3 - self.open_s
    }

    #[inline]
    pub fn total_mods(&self) -> u8 {
        self.filled_p() + self.filled_s()
    }

    /// Count of target prefixes currently hit.
    #[inline]
    pub fn target_p_count(&self, prefix_target_mask: u8) -> u8 {
        (self.target_mask & prefix_target_mask).count_ones() as u8
    }

    /// Count of target suffixes currently hit.
    #[inline]
    pub fn target_s_count(&self, suffix_target_mask: u8) -> u8 {
        (self.target_mask & suffix_target_mask).count_ones() as u8
    }

    /// Count of metamods occupying prefix/suffix slots (PoE1: P-lock is a suffix, S-lock is a prefix).
    #[inline]
    pub fn metamod_p_count(&self) -> u8 {
        u8::from(self.locks & LOCK_SUFFIXES != 0)
    }

    #[inline]
    pub fn metamod_s_count(&self) -> u8 {
        u8::from(self.locks & LOCK_PREFIXES != 0)
    }

    /// Total non-target, non-metamod junk prefixes currently on the item.
    #[inline]
    pub fn junk_p_total(&self, prefix_target_mask: u8) -> u8 {
        self.filled_p()
            .saturating_sub(self.target_p_count(prefix_target_mask) + self.metamod_p_count())
    }

    /// Total non-target, non-metamod junk suffixes currently on the item.
    #[inline]
    pub fn junk_s_total(&self, suffix_target_mask: u8) -> u8 {
        self.filled_s()
            .saturating_sub(self.target_s_count(suffix_target_mask) + self.metamod_s_count())
    }

    /// Enforce invariants (e.g., `junk_*_low <= junk_*_total`, clear tags when no junk exists).
    pub fn canonicalize(
        mut self,
        prefix_target_mask: u8,
        suffix_target_mask: u8,
        track_whittling: bool,
        track_homogenising: bool,
    ) -> Self {
        let jp = self.junk_p_total(prefix_target_mask);
        let js = self.junk_s_total(suffix_target_mask);
        // Blocked targets cannot overlap satisfied targets and must fit within junk counts.
        self.blocked_target_mask &= !self.target_mask;
        self.fractured.blocked_target_mask &= self.blocked_target_mask;
        if jp == 0 {
            self.blocked_target_mask &= !prefix_target_mask;
            if matches!(self.abyss_mark, 1 | 3 | 5) {
                self.abyss_mark = 0;
            }
        }
        if js == 0 {
            self.blocked_target_mask &= !suffix_target_mask;
            if matches!(self.abyss_mark, 2 | 4 | 6) {
                self.abyss_mark = 0;
            }
        }
        // Keep Desecrated/Crafted BlockedTarget consistent with blocked_target_mask.
        if let DesecratedSlot::BlockedTarget { idx, .. } = self.desecrated
            && (self.blocked_target_mask & (1 << idx)) == 0
        {
            self.desecrated = DesecratedSlot::None;
        }
        if let CraftedSlot::BlockedTarget { idx, .. } = self.crafted
            && (self.blocked_target_mask & (1 << idx)) == 0
        {
            self.crafted = CraftedSlot::None;
        }
        self.forgemark_p = self.forgemark_p.min(jp);
        self.forgemark_s = self.forgemark_s.min(js.saturating_sub(u8::from(self.has_bloodmark)));
        if self.forgemark_p == 0 && self.forgemark_s == 0 {
            self.mark_tier = 0;
        }
        if js == 0 {
            self.has_bloodmark = false;
        }
        if track_whittling {
            let unmk_jp = jp.saturating_sub(self.forgemark_p + self.fractured.junk_p);
            let unmk_js =
                js.saturating_sub(self.forgemark_s + u8::from(self.has_bloodmark) + self.fractured.junk_s);
            self.junk_p_low = self.junk_p_low.min(unmk_jp);
            self.junk_s_low = self.junk_s_low.min(unmk_js);
        } else {
            self.junk_p_low = 0;
            self.junk_s_low = 0;
        }
        if !track_homogenising || (jp + js == 0) {
            self.junk_tags = 0;
        }
        self
    }

    pub fn describe(&self, targets: &[ResolvedTarget]) -> String {
        let mut hit_names: Vec<String> = Vec::new();
        for (i, t) in targets.iter().enumerate() {
            if self.target_mask & (1 << i) != 0 {
                let frac = if self.fractured.has_target(i as u8) {
                    "[F]"
                } else {
                    ""
                };
                hit_names.push(format!("{}{}", t.label(), frac));
            }
        }
        let hits = if hit_names.is_empty() {
            "none".to_string()
        } else {
            hit_names.join("+")
        };

        let mut extras = Vec::new();
        if self.blocked_target_mask != 0 {
            let mut bnames = Vec::new();
            for (i, t) in targets.iter().enumerate() {
                if (self.blocked_target_mask & (1 << i)) != 0 {
                    let f = if self.fractured.has_blocked_target(i as u8) {
                        "[F]"
                    } else {
                        ""
                    };
                    bnames.push(format!("{}{}", t.group, f));
                }
            }
            extras.push(format!("Blocked({})", bnames.join("+")));
        }
        if self.fractured.junk_p > 0 {
            extras.push(format!("frac:junkP({})", self.fractured.junk_p));
        }
        if self.fractured.junk_s > 0 {
            extras.push(format!("frac:junkS({})", self.fractured.junk_s));
        }
        if self.forgemark_p > 0 || self.forgemark_s > 0 {
            let t_lbl = match self.mark_tier {
                3 => "Perf",
                2 => "Gtr",
                _ => "Std",
            };
            extras.push(format!(
                "FMark[{t_lbl}]:P{}S{}",
                self.forgemark_p, self.forgemark_s
            ));
        }
        if self.has_bloodmark {
            extras.push("Bloodmark:S1".to_string());
        }
        match self.abyss_mark {
            1 => extras.push("AbyssMark:P".to_string()),
            2 => extras.push("AbyssMark:S".to_string()),
            3 => extras.push("UnrevBone:P".to_string()),
            4 => extras.push("UnrevBone:S".to_string()),
            5 => extras.push("UnrevAncBone:P".to_string()),
            6 => extras.push("UnrevAncBone:S".to_string()),
            _ => {}
        }
        if self.junk_p_low > 0 || self.junk_s_low > 0 {
            extras.push(format!("lowP:{} lowS:{}", self.junk_p_low, self.junk_s_low));
        }
        if self.junk_tags != 0 {
            extras.push(format!("jtags:{:0b}", self.junk_tags));
        }
        if self.locks & LOCK_PREFIXES != 0 {
            extras.push("P-Lock".to_string());
        }
        if self.locks & LOCK_SUFFIXES != 0 {
            extras.push("S-Lock".to_string());
        }
        match self.desecrated {
            DesecratedSlot::Target(i) => extras.push(format!("Desec:T{i}")),
            DesecratedSlot::BlockedTarget { idx, .. } => extras.push(format!("Desec:BlkT{idx}")),
            DesecratedSlot::JunkPrefix { .. } => extras.push("Desec:junkP".to_string()),
            DesecratedSlot::JunkSuffix { .. } => extras.push("Desec:junkS".to_string()),
            DesecratedSlot::None => {}
        }
        match self.crafted {
            CraftedSlot::Target(i) => extras.push(format!("Craft:T{i}")),
            CraftedSlot::BlockedTarget { idx, .. } => extras.push(format!("Craft:BlkT{idx}")),
            CraftedSlot::JunkPrefix { .. } => extras.push("Craft:junkP".to_string()),
            CraftedSlot::JunkSuffix { .. } => extras.push("Craft:junkS".to_string()),
            CraftedSlot::None => {}
        }

        let extra_str = if extras.is_empty() {
            String::new()
        } else {
            format!(" [{}]", extras.join(", "))
        };

        let r_tag = match self.rarity {
            ItemRarity::Normal => "N ",
            ItemRarity::Magic => "M ",
            ItemRarity::Rare => "",
        };

        format!(
            "{}Hits({}) | P:{}/3 S:{}/3{}",
            r_tag,
            hits,
            self.filled_p(),
            self.filled_s(),
            extra_str
        )
    }

    pub fn describe_with_cap(&self, targets: &[ResolvedTarget], max_p: u8, max_s: u8) -> String {
        let base = self.describe(targets);
        if max_p == 3 && max_s == 3 {
            return base;
        }
        base.replace(
            &format!("P:{}/3 S:{}/3", self.filled_p(), self.filled_s()),
            &format!("P:{}/{} S:{}/{}", self.filled_p(), max_p, self.filled_s(), max_s),
        )
    }
}

/// A resolved goal clause mapped onto concrete RePoE mod IDs and tags.
#[derive(Debug, Clone)]
pub struct ResolvedTarget {
    pub index: usize,
    pub group: String,
    pub side: AffixSide,
    pub tier_max: u32,
    pub min_required_level: u32,
    /// Smallest `required_level` among mods satisfying this target clause.
    pub lowest_satisfying_ilvl: u32,
    /// Relevant tag bitmask for mods satisfying this target clause.
    pub tag_mask: u8,
    pub clause: TargetClause,
}

impl ResolvedTarget {
    pub fn label(&self) -> String {
        let side_ch = match self.side {
            AffixSide::Prefix => 'P',
            AffixSide::Suffix => 'S',
        };
        format!("{}:{}<=T{}", side_ch, self.group, self.tier_max)
    }
}

/// Evaluates whether an abstract `CraftState` satisfies a `GoalSpec`.
#[derive(Debug, Clone)]
pub struct GoalEvaluator {
    pub targets: Vec<ResolvedTarget>,
    pub required_mask: u8,
    pub at_least_masks: Vec<(usize, u8)>,
    pub prefix_target_mask: u8,
    pub suffix_target_mask: u8,
    pub min_open_prefixes: u8,
    pub min_open_suffixes: u8,
    /// Maximum prefixes allowed on a Rare base (`2` for Precursor Tablets & Jewels, `3` for gear).
    pub max_prefixes: u8,
    /// Maximum suffixes allowed on a Rare base (`2` for Precursor Tablets & Jewels, `3` for gear).
    pub max_suffixes: u8,
    /// Lowest `required_level` across all satisfying target mods (reference threshold for Whittling).
    pub whittle_threshold_ilvl: u32,
}

impl GoalEvaluator {
    pub fn is_goal(&self, s: &CraftState) -> bool {
        if s.open_p_for_cap(self.max_prefixes) < self.min_open_prefixes
            || s.open_s_for_cap(self.max_suffixes) < self.min_open_suffixes
        {
            return false;
        }
        if (s.target_mask & self.required_mask) != self.required_mask {
            return false;
        }
        for &(k, mask) in &self.at_least_masks {
            if ((s.target_mask & mask).count_ones() as usize) < k {
                return false;
            }
        }
        true
    }

    pub fn target_hits(&self, s: &CraftState) -> usize {
        s.target_mask.count_ones() as usize
    }

    /// Total number of target conditions required to complete the goal
    /// (`all_of` count + sum of `k` across all `at_least_groups`).
    pub fn goal_target_count(&self) -> usize {
        let req = self.required_mask.count_ones() as usize;
        let grp: usize = self.at_least_masks.iter().map(|&(k, _)| k).sum();
        req + grp
    }

    /// Effective goal progress (`0..=goal_target_count()`): caps each `at_least(k, ...)`
    /// group at `k` so extra hits in an already-satisfied group never inflate progress.
    pub fn goal_progress(&self, s: &CraftState) -> usize {
        let req = (s.target_mask & self.required_mask).count_ones() as usize;
        let grp: usize = self
            .at_least_masks
            .iter()
            .map(|&(k, mask)| ((s.target_mask & mask).count_ones() as usize).min(k))
            .sum();
        req + grp
    }

    /// Bitmask of target-relevant tags present on currently hit target mods.
    pub fn active_target_tags(&self, s: &CraftState) -> u8 {
        let mut mask = 0u8;
        for (i, t) in self.targets.iter().enumerate() {
            if s.target_mask & (1 << i) != 0 {
                mask |= t.tag_mask;
            }
        }
        mask
    }

    pub fn total_active_tags(&self, s: &CraftState) -> u8 {
        self.active_target_tags(s) | s.junk_tags
    }

    pub fn describe_goal(&self, spec: &GoalSpec) -> String {
        let mut parts = Vec::new();
        for c in &spec.all_of {
            parts.push(format!("{} (<=T{})", c.group, c.tier_max));
        }
        for g in &spec.at_least_groups {
            let names: Vec<String> = g
                .of
                .iter()
                .map(|c| format!("{}<=T{}", c.group, c.tier_max))
                .collect();
            parts.push(format!("at_least({} of [{}])", g.k, names.join(", ")));
        }
        if self.min_open_prefixes > 0 {
            parts.push(format!("open_P>={}", self.min_open_prefixes));
        }
        if self.min_open_suffixes > 0 {
            parts.push(format!("open_S>={}", self.min_open_suffixes));
        }
        parts.join(" AND ")
    }
}

/// Exact in-game concrete item representation (for live `Ctrl+C` clipboard advisor & Craft Emulator).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConcreteItem {
    pub base_name: String,
    pub rarity: ItemRarity,
    pub ilvl: u32,
    #[serde(default)]
    pub corrupted: bool,
    #[serde(default)]
    pub mirrored: bool,
    #[serde(default)]
    pub mods: Vec<ConcreteMod>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unrecognized_lines: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConcreteMod {
    pub mod_id: String,
    pub side: AffixSide,
    pub primary_group: String,
    #[serde(default)]
    pub groups: Vec<String>,
    pub required_level: u32,
    pub tier: u32,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub fractured: bool,
    #[serde(default)]
    pub crafted: bool,
    #[serde(default)]
    pub desecrated: bool,
}

impl fmt::Display for ConcreteItem {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut flags = Vec::new();
        if self.corrupted {
            flags.push("CORRUPTED");
        }
        if self.mirrored {
            flags.push("MIRRORED");
        }
        let flag_str = if flags.is_empty() {
            String::new()
        } else {
            format!(" [{}]", flags.join(", "))
        };
        writeln!(
            f,
            "{} ({:?}, ilvl {}){}",
            self.base_name, self.rarity, self.ilvl, flag_str
        )?;
        for m in &self.mods {
            let side = match m.side {
                AffixSide::Prefix => "P",
                AffixSide::Suffix => "S",
            };
            let mut mflags = String::new();
            if m.fractured {
                mflags.push_str(" [FRACTURED]");
            }
            if m.crafted {
                mflags.push_str(" [CRAFTED]");
            }
            if m.desecrated {
                mflags.push_str(" [DESECRATED]");
            }
            writeln!(
                f,
                "  - [{}] {} (group={}, T{}, req_ilvl={}){}",
                side, m.mod_id, m.primary_group, m.tier, m.required_level, mflags
            )?;
        }
        if !self.unrecognized_lines.is_empty() {
            writeln!(
                f,
                "  [!] Unrecognized explicit mod lines ({}): {}",
                self.unrecognized_lines.len(),
                self.unrecognized_lines.join(" | ")
            )?;
        }
        Ok(())
    }
}
