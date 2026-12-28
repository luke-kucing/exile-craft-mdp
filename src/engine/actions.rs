use std::collections::{HashMap, HashSet};

use smallvec::SmallVec;

use crate::data::repoe::{AffixSide, EssenceBehavior, PriceTable, RepoeDataset};
use crate::data::spec::{CraftSpec, CraftingMethod, GameMode, ItemRarity};
use crate::engine::mod_pool::{
    ANCIENT_BONE_ILVL_FLOOR, GREATER_ORB_ILVL_FLOOR, GREATER_TRANSMUTE_ILVL_FLOOR, ModPool,
    PERFECT_ORB_ILVL_FLOOR, PERFECT_TRANSMUTE_ILVL_FLOOR, RollOutcome,
};
use crate::engine::state::{
    CraftState, CraftedSlot, DesecratedSlot, LOCK_PREFIXES, LOCK_SUFFIXES,
};

/// Transition semantics of an MDP action.
#[derive(Debug, Clone)]
pub enum TransitionKind {
    /// Standard stochastic transition: list of `(next_state, probability)`.
    Standard(Vec<(CraftState, f64)>),
    /// Single 3-choice reveal (PoE2 Well of Souls / PoE1 Veiled Orb):
    /// player observes offered states and picks the optimal one.
    ChoiceReveal(Vec<(f64, SmallVec<[CraftState; 3]>)>),
    /// 3-choice reveal with 1 optional full reroll (PoE2 `Omen of Abyssal Echoes`):
    /// player sees Draw 1 and either accepts `best(Draw 1)` or rerolls once for an independent Draw 2.
    ChoiceRevealWithReroll(Vec<(f64, SmallVec<[CraftState; 3]>)>),
}

/// A concrete action available from a `CraftState`.
#[derive(Debug, Clone)]
pub struct CraftAction {
    pub name: String,
    pub cost: f64,
    pub kind: TransitionKind,
    /// True if this action resets/abandons the base (counted as a brick/reset in profiling).
    pub is_reset: bool,
}

/// Resolved essence action bound to a specific target or junk side on the current base.
#[derive(Debug, Clone)]
pub struct ResolvedEssence {
    pub name: String,
    pub price_key: String,
    pub side: AffixSide,
    pub target_index: Option<u8>,
    pub behavior: EssenceBehavior,
    pub tag_mask: u8,
}

/// Resolved Recombinator donor item available to merge with a 1-mod item on this base.
#[derive(Debug, Clone)]
pub struct ResolvedDonor {
    pub name: String,
    pub cost: f64,
    pub target_index: usize,
    pub side: AffixSide,
    pub base_success_prob_override: Option<f64>,
}

/// Action generator configured from a `CraftSpec`, `ModPool`, and `PriceTable`.
#[derive(Debug, Clone)]
pub struct ActionEngine {
    pub game: GameMode,
    pub spec: CraftSpec,
    pub prices: PriceTable,
    pub track_whittling: bool,
    pub track_homogenising: bool,
    pub restart_state: CraftState,
    pub restart_cost: f64,
    pub essences: Vec<ResolvedEssence>,
    pub donors: Vec<ResolvedDonor>,
}

impl ActionEngine {
    pub fn new(
        dataset: &RepoeDataset,
        pool: &ModPool,
        spec: &CraftSpec,
        prices: PriceTable,
        restart_state: CraftState,
        restart_cost: f64,
    ) -> Self {
        let track_whittling =
            spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::ChaosWhittling);
        let track_homogenising = spec.game == GameMode::Poe2
            && (spec.has_method(CraftingMethod::HomogenisingExalt)
                || spec.has_method(CraftingMethod::HomogenisingCoronation));

        let mut essences = Vec::new();
        if spec.has_method(CraftingMethod::Essence) {
            for ess_name in &spec.essences {
                if let Some((_k, raw)) = dataset.essences.iter().find(|(k, v)| {
                    k.eq_ignore_ascii_case(ess_name) || v.name.eq_ignore_ascii_case(ess_name)
                }) {
                    let mod_id = raw.mods.get(&pool.base.item_class).or_else(|| {
                        pool.base.tags.iter().find_map(|t| raw.mods.get(t))
                    });
                    if let Some(mid) = mod_id
                        && let Some(mdef) = pool.all_mods.iter().find(|m| &m.id == mid)
                    {
                        let t_idx = pool.classify_mod(mdef).map(|i| i as u8);
                        essences.push(ResolvedEssence {
                            name: raw.name.clone(),
                            price_key: raw.name.clone(),
                            side: mdef.side,
                            target_index: t_idx,
                            behavior: raw.resolved_behavior(spec.game == GameMode::Poe2),
                            tag_mask: pool.tag_bitmask(&mdef.tags),
                        });
                    }
                }
            }
        }

        let mut donors = Vec::new();
        if spec.game == GameMode::Poe2 && spec.has_method(CraftingMethod::Recombinator) {
            for d in &spec.recombinator_donors {
                if let Some((idx, t)) = pool.goal.targets.iter().enumerate().find(|(_, t)| {
                    t.group == d.group
                        && d.side.is_none_or(|sd| sd == t.side)
                        && d.tier_max <= t.tier_max
                }) {
                    donors.push(ResolvedDonor {
                        name: d.name.clone(),
                        cost: d.cost,
                        target_index: idx,
                        side: t.side,
                        base_success_prob_override: d.base_success_prob_override,
                    });
                }
            }
        }

        Self {
            game: spec.game,
            spec: spec.clone(),
            prices,
            track_whittling,
            track_homogenising,
            restart_state,
            restart_cost,
            essences,
            donors,
        }
    }

    /// Apply a single `RollOutcome` to `state`, returning the canonicalized next state.
    pub fn apply_roll_outcome(
        &self,
        pool: &ModPool,
        state: CraftState,
        outcome: RollOutcome,
    ) -> CraftState {
        let mut next = state;
        match outcome {
            RollOutcome::Target(i) => {
                let side = pool.goal.targets[i as usize].side;
                next.target_mask |= 1 << i;
                next.blocked_target_mask &= !(1 << i);
                match side {
                    AffixSide::Prefix => next.open_p = next.open_p.saturating_sub(1),
                    AffixSide::Suffix => next.open_s = next.open_s.saturating_sub(1),
                }
            }
            RollOutcome::BlockedTarget {
                idx,
                is_low_ilvl,
                tag_mask,
            } => {
                let side = pool.goal.targets[idx as usize].side;
                next.blocked_target_mask |= 1 << idx;
                match side {
                    AffixSide::Prefix => {
                        next.open_p = next.open_p.saturating_sub(1);
                        if self.track_whittling && is_low_ilvl {
                            next.junk_p_low = next.junk_p_low.saturating_add(1);
                        }
                    }
                    AffixSide::Suffix => {
                        next.open_s = next.open_s.saturating_sub(1);
                        if self.track_whittling && is_low_ilvl {
                            next.junk_s_low = next.junk_s_low.saturating_add(1);
                        }
                    }
                }
                if self.track_homogenising {
                    next.junk_tags |= tag_mask;
                }
            }
            RollOutcome::Junk {
                side,
                is_low_ilvl,
                tag_mask,
            } => {
                match side {
                    AffixSide::Prefix => {
                        next.open_p = next.open_p.saturating_sub(1);
                        if self.track_whittling && is_low_ilvl {
                            next.junk_p_low = next.junk_p_low.saturating_add(1);
                        }
                    }
                    AffixSide::Suffix => {
                        next.open_s = next.open_s.saturating_sub(1);
                        if self.track_whittling && is_low_ilvl {
                            next.junk_s_low = next.junk_s_low.saturating_add(1);
                        }
                    }
                }
                if self.track_homogenising {
                    next.junk_tags |= tag_mask;
                }
            }
        }
        next.canonicalize(
            pool.goal.prefix_target_mask,
            pool.goal.suffix_target_mask,
            self.track_whittling,
            self.track_homogenising,
        )
    }

    /// Apply a PoE2 Essence outcome, marking the single Crafted Modifier slot
    /// (since PoE2 0.5.0/1.0.0 items can hold at most ONE Crafted Modifier at a time).
    fn apply_crafted_outcome(
        &self,
        pool: &ModPool,
        state: CraftState,
        outcome: RollOutcome,
    ) -> CraftState {
        let mut next = self.apply_roll_outcome(pool, state, outcome);
        next.crafted = match outcome {
            RollOutcome::Target(i) => CraftedSlot::Target(i),
            RollOutcome::BlockedTarget {
                idx, is_low_ilvl, ..
            } => CraftedSlot::BlockedTarget { idx, is_low_ilvl },
            RollOutcome::Junk {
                side: AffixSide::Prefix,
                is_low_ilvl,
                ..
            } => CraftedSlot::JunkPrefix { is_low_ilvl },
            RollOutcome::Junk {
                side: AffixSide::Suffix,
                is_low_ilvl,
                ..
            } => CraftedSlot::JunkSuffix { is_low_ilvl },
        };
        next
    }

    /// Apply a Desecrated / Veiled reveal outcome, recording the exact `DesecratedSlot`
    /// so `Omen of Light` can deterministically remove it later.
    fn apply_desecrated_outcome(
        &self,
        pool: &ModPool,
        state: CraftState,
        outcome: RollOutcome,
    ) -> CraftState {
        let mut next = self.apply_roll_outcome(pool, state, outcome);
        next.desecrated = match outcome {
            RollOutcome::Target(i) => DesecratedSlot::Target(i),
            RollOutcome::BlockedTarget {
                idx, is_low_ilvl, ..
            } => DesecratedSlot::BlockedTarget { idx, is_low_ilvl },
            RollOutcome::Junk {
                side: AffixSide::Prefix,
                is_low_ilvl,
                ..
            } => DesecratedSlot::JunkPrefix { is_low_ilvl },
            RollOutcome::Junk {
                side: AffixSide::Suffix,
                is_low_ilvl,
                ..
            } => DesecratedSlot::JunkSuffix { is_low_ilvl },
        };
        next
    }

    /// Deterministically remove ONLY the Desecrated modifier (PoE2 `Omen of Light + Annul`).
    fn remove_desecrated_only(&self, pool: &ModPool, state: CraftState) -> Option<CraftState> {
        let mut next = state;
        match state.desecrated {
            DesecratedSlot::None => return None,
            DesecratedSlot::Target(i) => {
                if state.fractured.has_target(i) {
                    return None;
                }
                let side = pool.goal.targets[i as usize].side;
                next.target_mask &= !(1 << i);
                match side {
                    AffixSide::Prefix => next.open_p += 1,
                    AffixSide::Suffix => next.open_s += 1,
                }
            }
            DesecratedSlot::BlockedTarget { idx, is_low_ilvl } => {
                if state.fractured.has_blocked_target(idx) {
                    return None;
                }
                let side = pool.goal.targets[idx as usize].side;
                next.blocked_target_mask &= !(1 << idx);
                match side {
                    AffixSide::Prefix => {
                        next.open_p += 1;
                        if is_low_ilvl {
                            next.junk_p_low = next.junk_p_low.saturating_sub(1);
                        }
                    }
                    AffixSide::Suffix => {
                        next.open_s += 1;
                        if is_low_ilvl {
                            next.junk_s_low = next.junk_s_low.saturating_sub(1);
                        }
                    }
                }
            }
            DesecratedSlot::JunkPrefix { is_low_ilvl } => {
                next.open_p += 1;
                if is_low_ilvl {
                    next.junk_p_low = next.junk_p_low.saturating_sub(1);
                }
            }
            DesecratedSlot::JunkSuffix { is_low_ilvl } => {
                next.open_s += 1;
                if is_low_ilvl {
                    next.junk_s_low = next.junk_s_low.saturating_sub(1);
                }
            }
        }
        next.desecrated = DesecratedSlot::None;
        Some(next.canonicalize(
            pool.goal.prefix_target_mask,
            pool.goal.suffix_target_mask,
            self.track_whittling,
            self.track_homogenising,
        ))
    }

    /// Compute the probability distribution of removing 1 removable modifier from `state`.
    pub fn removal_distribution(
        &self,
        pool: &ModPool,
        state: CraftState,
        side_filter: Option<AffixSide>,
        whittle_lowest: bool,
    ) -> Vec<(CraftState, f64)> {
        let mut candidates: Vec<(CraftState, f64)> = Vec::new();
        let mut low_junk_candidates: Vec<(CraftState, f64)> = Vec::new();

        let p_locked = (state.locks & LOCK_PREFIXES) != 0;
        let s_locked = (state.locks & LOCK_SUFFIXES) != 0;

        let allow_p = side_filter != Some(AffixSide::Suffix) && !p_locked;
        let allow_s = side_filter != Some(AffixSide::Prefix) && !s_locked;

        // 1. Removable target mods
        for (i, t) in pool.goal.targets.iter().enumerate() {
            if (state.target_mask & (1 << i)) == 0 {
                continue;
            }
            if state.fractured.has_target(i as u8) {
                continue;
            }
            if (t.side == AffixSide::Prefix && !allow_p)
                || (t.side == AffixSide::Suffix && !allow_s)
            {
                continue;
            }
            let mut next = state;
            next.target_mask &= !(1 << i);
            match t.side {
                AffixSide::Prefix => next.open_p += 1,
                AffixSide::Suffix => next.open_s += 1,
            }
            if next.desecrated == DesecratedSlot::Target(i as u8) {
                next.desecrated = DesecratedSlot::None;
            }
            if next.crafted == CraftedSlot::Target(i as u8) {
                next.crafted = CraftedSlot::None;
            }
            candidates.push((
                next.canonicalize(
                    pool.goal.prefix_target_mask,
                    pool.goal.suffix_target_mask,
                    self.track_whittling,
                    self.track_homogenising,
                ),
                1.0,
            ));
        }

        // 2. Removable PoE1 metamods
        if self.game == GameMode::Poe1 {
            if (state.locks & LOCK_PREFIXES) != 0 && allow_s {
                let mut next = state;
                next.locks &= !LOCK_PREFIXES;
                next.open_s += 1;
                candidates.push((
                    next.canonicalize(
                        pool.goal.prefix_target_mask,
                        pool.goal.suffix_target_mask,
                        self.track_whittling,
                        self.track_homogenising,
                    ),
                    1.0,
                ));
            }
            if (state.locks & LOCK_SUFFIXES) != 0 && allow_p {
                let mut next = state;
                next.locks &= !LOCK_SUFFIXES;
                next.open_p += 1;
                candidates.push((
                    next.canonicalize(
                        pool.goal.prefix_target_mask,
                        pool.goal.suffix_target_mask,
                        self.track_whittling,
                        self.track_homogenising,
                    ),
                    1.0,
                ));
            }
        }

        // 3. Removable junk prefixes (explicitly tracking blocked targets, desecrated, crafted, and Forgemarks)
        if allow_p {
            let total_jp = state.junk_p_total(pool.goal.prefix_target_mask);
            let frac_jp = state.fractured.junk_p;
            let rem_jp = total_jp.saturating_sub(frac_jp);
            if rem_jp > 0 {
                let fmark_p = state.forgemark_p.min(rem_jp);
                let unmk_rem_jp = rem_jp.saturating_sub(fmark_p);

                // First account for removable blocked target prefixes (wrong-tier target mods)!
                let mut rem_blocked_p_ids: SmallVec<[u8; 4]> = SmallVec::new();
                for (i, t) in pool.goal.targets.iter().enumerate() {
                    if t.side == AffixSide::Prefix
                        && (state.blocked_target_mask & (1 << i)) != 0
                        && !state.fractured.has_blocked_target(i as u8)
                    {
                        rem_blocked_p_ids.push(i as u8);
                    }
                }
                let blocked_p_cnt = (rem_blocked_p_ids.len() as u8).min(unmk_rem_jp);
                let non_blocked_unmk_jp = unmk_rem_jp.saturating_sub(blocked_p_cnt);

                // Split `junk_p_low` between blocked targets and anonymous junk prefixes.
                let mut rem_low_p = state.junk_p_low.min(unmk_rem_jp);
                for &b_idx in rem_blocked_p_ids.iter().take(blocked_p_cnt as usize) {
                    let mut next = state;
                    next.open_p += 1;
                    next.blocked_target_mask &= !(1 << b_idx);
                    let mut was_low = false;
                    if let DesecratedSlot::BlockedTarget { idx, is_low_ilvl } = state.desecrated
                        && idx == b_idx
                    {
                        next.desecrated = DesecratedSlot::None;
                        was_low |= is_low_ilvl;
                    }
                    if let CraftedSlot::BlockedTarget { idx, is_low_ilvl } = state.crafted
                        && idx == b_idx
                    {
                        next.crafted = CraftedSlot::None;
                        was_low |= is_low_ilvl;
                    }
                    if rem_low_p > non_blocked_unmk_jp || was_low {
                        if rem_low_p > 0 {
                            next.junk_p_low = next.junk_p_low.saturating_sub(1);
                            rem_low_p = rem_low_p.saturating_sub(1);
                        }
                        was_low = true;
                    }
                    let c = next.canonicalize(
                        pool.goal.prefix_target_mask,
                        pool.goal.suffix_target_mask,
                        self.track_whittling,
                        self.track_homogenising,
                    );
                    if was_low {
                        low_junk_candidates.push((c, 1.0));
                    }
                    candidates.push((c, 1.0));
                }

                let low_jp = rem_low_p.min(non_blocked_unmk_jp);
                let high_jp = non_blocked_unmk_jp.saturating_sub(low_jp);

                let des_is_low_jp = matches!(
                    state.desecrated,
                    DesecratedSlot::JunkPrefix { is_low_ilvl: true }
                );
                let des_is_high_jp = matches!(
                    state.desecrated,
                    DesecratedSlot::JunkPrefix { is_low_ilvl: false }
                );
                // If a crafted junk prefix is fractured, it stays permanently locked (not in `rem_jp`).
                let craft_jp_removable = !(frac_jp > 0 && unmk_rem_jp == 0);
                let craft_is_low_jp = craft_jp_removable
                    && matches!(state.crafted, CraftedSlot::JunkPrefix { is_low_ilvl: true });
                let craft_is_high_jp = craft_jp_removable
                    && matches!(
                        state.crafted,
                        CraftedSlot::JunkPrefix { is_low_ilvl: false }
                    );

                if fmark_p > 0 {
                    let mut next = state;
                    next.open_p += 1;
                    next.forgemark_p = next.forgemark_p.saturating_sub(1);
                    candidates.push((
                        next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        ),
                        fmark_p as f64,
                    ));
                }

                if low_jp > 0 {
                    let des_cnt = u8::from(des_is_low_jp).min(low_jp);
                    let craft_cnt = u8::from(craft_is_low_jp).min(low_jp.saturating_sub(des_cnt));
                    let plain_cnt = low_jp.saturating_sub(des_cnt + craft_cnt);
                    if des_cnt > 0 {
                        let mut next = state;
                        next.open_p += 1;
                        next.junk_p_low = next.junk_p_low.saturating_sub(1);
                        next.desecrated = DesecratedSlot::None;
                        let c = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        low_junk_candidates.push((c, des_cnt as f64));
                        candidates.push((c, des_cnt as f64));
                    }
                    if craft_cnt > 0 {
                        let mut next = state;
                        next.open_p += 1;
                        next.junk_p_low = next.junk_p_low.saturating_sub(1);
                        next.crafted = CraftedSlot::None;
                        let c = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        low_junk_candidates.push((c, craft_cnt as f64));
                        candidates.push((c, craft_cnt as f64));
                    }
                    if plain_cnt > 0 {
                        let mut next = state;
                        next.open_p += 1;
                        next.junk_p_low = next.junk_p_low.saturating_sub(1);
                        let c = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        low_junk_candidates.push((c, plain_cnt as f64));
                        candidates.push((c, plain_cnt as f64));
                    }
                }
                if high_jp > 0 {
                    let des_cnt = u8::from(des_is_high_jp).min(high_jp);
                    let craft_cnt = u8::from(craft_is_high_jp).min(high_jp.saturating_sub(des_cnt));
                    let plain_cnt = high_jp.saturating_sub(des_cnt + craft_cnt);
                    if des_cnt > 0 {
                        let mut next = state;
                        next.open_p += 1;
                        next.desecrated = DesecratedSlot::None;
                        candidates.push((
                            next.canonicalize(
                                pool.goal.prefix_target_mask,
                                pool.goal.suffix_target_mask,
                                self.track_whittling,
                                self.track_homogenising,
                            ),
                            des_cnt as f64,
                        ));
                    }
                    if craft_cnt > 0 {
                        let mut next = state;
                        next.open_p += 1;
                        next.crafted = CraftedSlot::None;
                        candidates.push((
                            next.canonicalize(
                                pool.goal.prefix_target_mask,
                                pool.goal.suffix_target_mask,
                                self.track_whittling,
                                self.track_homogenising,
                            ),
                            craft_cnt as f64,
                        ));
                    }
                    if plain_cnt > 0 {
                        let mut next = state;
                        next.open_p += 1;
                        candidates.push((
                            next.canonicalize(
                                pool.goal.prefix_target_mask,
                                pool.goal.suffix_target_mask,
                                self.track_whittling,
                                self.track_homogenising,
                            ),
                            plain_cnt as f64,
                        ));
                    }
                }
            }
        }

        // 4. Removable junk suffixes (tracking blocked targets, desecrated, crafted, Forgemarks, and Bloodmark)
        if allow_s {
            let total_js = state.junk_s_total(pool.goal.suffix_target_mask);
            let frac_js = state.fractured.junk_s;
            let rem_js = total_js.saturating_sub(frac_js);
            if rem_js > 0 {
                let bmark_s = u8::from(state.has_bloodmark).min(rem_js);
                let fmark_s = state.forgemark_s.min(rem_js.saturating_sub(bmark_s));
                let unmk_rem_js = rem_js.saturating_sub(bmark_s + fmark_s);

                // First account for removable blocked target suffixes (wrong-tier target mods)!
                let mut rem_blocked_s_ids: SmallVec<[u8; 4]> = SmallVec::new();
                for (i, t) in pool.goal.targets.iter().enumerate() {
                    if t.side == AffixSide::Suffix
                        && (state.blocked_target_mask & (1 << i)) != 0
                        && !state.fractured.has_blocked_target(i as u8)
                    {
                        rem_blocked_s_ids.push(i as u8);
                    }
                }
                let blocked_s_cnt = (rem_blocked_s_ids.len() as u8).min(unmk_rem_js);
                let non_blocked_unmk_js = unmk_rem_js.saturating_sub(blocked_s_cnt);

                let mut rem_low_s = state.junk_s_low.min(unmk_rem_js);
                for &b_idx in rem_blocked_s_ids.iter().take(blocked_s_cnt as usize) {
                    let mut next = state;
                    next.open_s += 1;
                    next.blocked_target_mask &= !(1 << b_idx);
                    let mut was_low = false;
                    if let DesecratedSlot::BlockedTarget { idx, is_low_ilvl } = state.desecrated
                        && idx == b_idx
                    {
                        next.desecrated = DesecratedSlot::None;
                        was_low |= is_low_ilvl;
                    }
                    if let CraftedSlot::BlockedTarget { idx, is_low_ilvl } = state.crafted
                        && idx == b_idx
                    {
                        next.crafted = CraftedSlot::None;
                        was_low |= is_low_ilvl;
                    }
                    if rem_low_s > non_blocked_unmk_js || was_low {
                        if rem_low_s > 0 {
                            next.junk_s_low = next.junk_s_low.saturating_sub(1);
                            rem_low_s = rem_low_s.saturating_sub(1);
                        }
                        was_low = true;
                    }
                    let c = next.canonicalize(
                        pool.goal.prefix_target_mask,
                        pool.goal.suffix_target_mask,
                        self.track_whittling,
                        self.track_homogenising,
                    );
                    if was_low {
                        low_junk_candidates.push((c, 1.0));
                    }
                    candidates.push((c, 1.0));
                }

                let low_js = rem_low_s.min(non_blocked_unmk_js);
                let high_js = non_blocked_unmk_js.saturating_sub(low_js);

                let des_is_low_js = matches!(
                    state.desecrated,
                    DesecratedSlot::JunkSuffix { is_low_ilvl: true }
                );
                let des_is_high_js = matches!(
                    state.desecrated,
                    DesecratedSlot::JunkSuffix { is_low_ilvl: false }
                );
                let craft_js_removable = !(frac_js > 0 && unmk_rem_js == 0);
                let craft_is_low_js = craft_js_removable
                    && matches!(state.crafted, CraftedSlot::JunkSuffix { is_low_ilvl: true });
                let craft_is_high_js = craft_js_removable
                    && matches!(
                        state.crafted,
                        CraftedSlot::JunkSuffix { is_low_ilvl: false }
                    );

                if bmark_s > 0 {
                    let mut next = state;
                    next.open_s += 1;
                    next.has_bloodmark = false;
                    candidates.push((
                        next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        ),
                        bmark_s as f64,
                    ));
                }
                if fmark_s > 0 {
                    let mut next = state;
                    next.open_s += 1;
                    next.forgemark_s = next.forgemark_s.saturating_sub(1);
                    candidates.push((
                        next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        ),
                        fmark_s as f64,
                    ));
                }

                if low_js > 0 {
                    let des_cnt = u8::from(des_is_low_js).min(low_js);
                    let craft_cnt = u8::from(craft_is_low_js).min(low_js.saturating_sub(des_cnt));
                    let plain_cnt = low_js.saturating_sub(des_cnt + craft_cnt);
                    if des_cnt > 0 {
                        let mut next = state;
                        next.open_s += 1;
                        next.junk_s_low = next.junk_s_low.saturating_sub(1);
                        next.desecrated = DesecratedSlot::None;
                        let c = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        low_junk_candidates.push((c, des_cnt as f64));
                        candidates.push((c, des_cnt as f64));
                    }
                    if craft_cnt > 0 {
                        let mut next = state;
                        next.open_s += 1;
                        next.junk_s_low = next.junk_s_low.saturating_sub(1);
                        next.crafted = CraftedSlot::None;
                        let c = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        low_junk_candidates.push((c, craft_cnt as f64));
                        candidates.push((c, craft_cnt as f64));
                    }
                    if plain_cnt > 0 {
                        let mut next = state;
                        next.open_s += 1;
                        next.junk_s_low = next.junk_s_low.saturating_sub(1);
                        let c = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        low_junk_candidates.push((c, plain_cnt as f64));
                        candidates.push((c, plain_cnt as f64));
                    }
                }
                if high_js > 0 {
                    let des_cnt = u8::from(des_is_high_js).min(high_js);
                    let craft_cnt = u8::from(craft_is_high_js).min(high_js.saturating_sub(des_cnt));
                    let plain_cnt = high_js.saturating_sub(des_cnt + craft_cnt);
                    if des_cnt > 0 {
                        let mut next = state;
                        next.open_s += 1;
                        next.desecrated = DesecratedSlot::None;
                        candidates.push((
                            next.canonicalize(
                                pool.goal.prefix_target_mask,
                                pool.goal.suffix_target_mask,
                                self.track_whittling,
                                self.track_homogenising,
                            ),
                            des_cnt as f64,
                        ));
                    }
                    if craft_cnt > 0 {
                        let mut next = state;
                        next.open_s += 1;
                        next.crafted = CraftedSlot::None;
                        candidates.push((
                            next.canonicalize(
                                pool.goal.prefix_target_mask,
                                pool.goal.suffix_target_mask,
                                self.track_whittling,
                                self.track_homogenising,
                            ),
                            craft_cnt as f64,
                        ));
                    }
                    if plain_cnt > 0 {
                        let mut next = state;
                        next.open_s += 1;
                        candidates.push((
                            next.canonicalize(
                                pool.goal.prefix_target_mask,
                                pool.goal.suffix_target_mask,
                                self.track_whittling,
                                self.track_homogenising,
                            ),
                            plain_cnt as f64,
                        ));
                    }
                }
            }
        }

        let chosen = if whittle_lowest && !low_junk_candidates.is_empty() {
            low_junk_candidates
        } else {
            candidates
        };

        normalize_transitions(chosen)
    }

    /// Validate configured essences & methods against the loaded `PriceTable`,
    /// returning human-readable warnings for any silently-unpriced items.
    pub fn price_warnings(&self, pool: &ModPool) -> Vec<String> {
        let mut warnings = Vec::new();
        if !pool.is_tablet && self.spec.has_method(CraftingMethod::Essence) {
            for ess in &self.essences {
                if self.prices.get_or(&ess.price_key, 0.0) <= 0.0 {
                    warnings.push(format!(
                        "missing/zero price for configured essence '{}' (action skipped)",
                        ess.price_key
                    ));
                }
            }
        }
        let check_method = |m: CraftingMethod, key: &str, warnings: &mut Vec<String>| {
            if self.spec.has_method(m) && self.prices.get_or(key, 0.0) <= 0.0 {
                warnings.push(format!(
                    "missing/zero price for '{key}' required by enabled method {m:?}"
                ));
            }
        };
        check_method(CraftingMethod::NormalExalt, "exalted_orb", &mut warnings);
        check_method(CraftingMethod::GreaterExalt, "greater_exalted_orb", &mut warnings);
        check_method(CraftingMethod::PerfectExalt, "perfect_exalted_orb", &mut warnings);
        check_method(CraftingMethod::NormalChaos, "chaos_orb", &mut warnings);
        check_method(CraftingMethod::GreaterChaos, "greater_chaos_orb", &mut warnings);
        check_method(CraftingMethod::PerfectChaos, "perfect_chaos_orb", &mut warnings);
        check_method(CraftingMethod::Annul, "orb_of_annulment", &mut warnings);
        check_method(CraftingMethod::ChaosWhittling, "omen_of_whittling", &mut warnings);
        check_method(CraftingMethod::FracturingOrb, "fracturing_orb", &mut warnings);
        check_method(CraftingMethod::Desecration, "abyssal_bone", &mut warnings);
        check_method(CraftingMethod::OmenOfAbyssalEchoes, "omen_of_abyssal_echoes", &mut warnings);
        check_method(CraftingMethod::OmenOfLight, "omen_of_light", &mut warnings);
        if self.spec.has_method(CraftingMethod::AncientDesecration) {
            let slot_key = ancient_bone_price_key(&pool.base.tags);
            if self.prices.get_or(slot_key, self.prices.get_or("ancient_bone", 0.0)) <= 0.0 {
                warnings.push(format!(
                    "missing/zero price for '{slot_key}' / 'ancient_bone' required by AncientDesecration"
                ));
            }
        }
        if self.spec.has_method(CraftingMethod::BloodvialReforge) {
            let (_, vkey) = bloodvial_for_base(&pool.base.tags);
            if self.prices.get_or(vkey, self.prices.get_or("bloodvial", 0.0)) <= 0.0 {
                warnings.push(format!(
                    "missing/zero price for '{vkey}' required by BloodvialReforge"
                ));
            }
        }
        if self.spec.has_method(CraftingMethod::UpgradingForgemark) {
            let (slabel, skey) = sanguar_for_base(&pool.base.tags);
            if self.prices.get_or(skey, 0.0) <= 0.0 {
                warnings.push(format!(
                    "missing/zero price for '{skey}' ({slabel}) required by UpgradingForgemark"
                ));
            }
        }
        warnings
    }

    /// Construct the reset / restart-from-base action for `state`.
    /// For PoE2 Precursor Tablets restarting to a Normal base, bricked Rare tablets can be
    /// 3-to-1 recycled at the Reforging Bench into 1 fresh Normal tablet of the same type,
    /// reducing the amortized reset cost to `2/3` of the Normal tablet price.
    fn restart_action(&self, pool: &ModPool, state: CraftState) -> CraftAction {
        if pool.is_tablet
            && self.spec.risk.tablet_3_to_1_recycle
            && state.rarity == ItemRarity::Rare
            && self.restart_state.rarity == ItemRarity::Normal
        {
            CraftAction {
                name: "3-to-1 Reforge Recycle (Restart Base)".to_string(),
                cost: (self.restart_cost * (2.0 / 3.0)).max(1e-6),
                kind: TransitionKind::Standard(vec![(self.restart_state, 1.0)]),
                is_reset: true,
            }
        } else {
            CraftAction {
                name: "Abandon & Buy Fresh Base".to_string(),
                cost: self.restart_cost.max(1e-6),
                kind: TransitionKind::Standard(vec![(self.restart_state, 1.0)]),
                is_reset: true,
            }
        }
    }

    /// Generate all legal actions and exact transitions from `state`.
    pub fn actions_from(&self, pool: &ModPool, state: CraftState) -> Vec<CraftAction> {
        if pool.goal.is_goal(&state) {
            return Vec::new();
        }

        // Exact dead-end collapse: if fractured mods make the goal permanently impossible,
        // only abandoning/restarting the base can make progress.
        if pool.is_permanently_bricked(&state) {
            let mut actions = Vec::new();
            if self.spec.has_method(CraftingMethod::RestartFromBase) && state != self.restart_state
            {
                actions.push(self.restart_action(pool, state));
            }
            return actions;
        }

        let mut actions = match state.rarity {
            ItemRarity::Normal => self.normal_actions(pool, state),
            ItemRarity::Magic => self.magic_actions(pool, state),
            ItemRarity::Rare => self.rare_actions(pool, state),
        };

        // Recombinator action: available on ANY non-fractured Magic or Rare item carrying exactly 1 target mod
        // (in PoE2's Recombinator UI you select ONLY your target mod + the donor's target mod,
        // stripping any unselected junk mods on success!).
        if self.game == GameMode::Poe2
            && self.spec.has_method(CraftingMethod::Recombinator)
            && !state.has_any_fractured()
            && !state.has_unrevealed_marks()
            && state.target_mask.count_ones() == 1
        {
            self.push_recombinator_actions(pool, state, &mut actions);
        }

        // Mandatory Reset / Buy Fresh Base Edge
        if self.spec.has_method(CraftingMethod::RestartFromBase) && state != self.restart_state {
            actions.push(self.restart_action(pool, state));
        }

        actions
    }

    /// Actions legal on a `Normal` (white, 0-mod) item.
    fn normal_actions(&self, pool: &ModPool, state: CraftState) -> Vec<CraftAction> {
        let mut actions = Vec::new();

        // 1. Transmutation Orbs (Normal / Greater / Perfect) -> Magic (+1 mod)
        let trans_tiers = [
            (
                CraftingMethod::TransmuteAugment,
                "Orb of Transmutation",
                "orb_of_transmutation",
                0,
            ),
            (
                CraftingMethod::GreaterTransmuteAugment,
                "Greater Orb of Transmutation",
                "greater_transmutation_orb",
                GREATER_TRANSMUTE_ILVL_FLOOR,
            ),
            (
                CraftingMethod::PerfectTransmuteAugment,
                "Perfect Orb of Transmutation",
                "perfect_transmutation_orb",
                PERFECT_TRANSMUTE_ILVL_FLOOR,
            ),
        ];

        for (method, label, key, floor) in trans_tiers {
            if !self.spec.has_method(method) {
                continue;
            }
            let cost = self.prices.get_or(key, 0.0);
            if cost <= 0.0 {
                continue;
            }
            let dist = pool.roll_distribution_with_slots(
                &state,
                1,
                1,
                None,
                floor,
                None,
                self.track_whittling,
                self.track_homogenising,
            );
            if !dist.is_empty() {
                let raw: Vec<(CraftState, f64)> = dist
                    .into_iter()
                    .map(|(o, p)| {
                        let mut ns = self.apply_roll_outcome(pool, state, o);
                        ns.rarity = ItemRarity::Magic;
                        (ns, p)
                    })
                    .collect();
                actions.push(CraftAction {
                    name: label.to_string(),
                    cost,
                    kind: TransitionKind::Standard(normalize_transitions(raw)),
                    is_reset: false,
                });
            }
        }

        // 2. Orb of Alchemy -> Rare (+4 random mods; +/- Sinistral/Dextral Alchemy for 3P/1S or 1P/3S!)
        if self.spec.has_method(CraftingMethod::Alchemy) {
            let cost = self.prices.get_or("orb_of_alchemy", 0.0);
            if cost > 0.0 {
                let mut rare_start = state;
                rare_start.rarity = ItemRarity::Rare;
                if let Some(trans) = self.roll_n_random_mods(pool, rare_start, 4) {
                    actions.push(CraftAction {
                        name: "Orb of Alchemy".to_string(),
                        cost,
                        kind: TransitionKind::Standard(trans),
                        is_reset: false,
                    });
                }
                if self.game == GameMode::Poe2
                    && self.spec.has_method(CraftingMethod::CoronationAlchemyOmens)
                    && pool.max_prefixes == 3
                    && pool.max_suffixes == 3
                {
                    let sin_alch = self.prices.get_or("omen_sinistral_alchemy", 0.0);
                    let dex_alch = self.prices.get_or("omen_dextral_alchemy", 0.0);
                    if sin_alch > 0.0
                        && let Some(trans) = self.roll_sided_mods(pool, rare_start, 3, 1)
                    {
                        actions.push(CraftAction {
                            name: "Orb of Alchemy + Sinistral Alchemy".to_string(),
                            cost: cost + sin_alch,
                            kind: TransitionKind::Standard(trans),
                            is_reset: false,
                        });
                    }
                    if dex_alch > 0.0
                        && let Some(trans) = self.roll_sided_mods(pool, rare_start, 1, 3)
                    {
                        actions.push(CraftAction {
                            name: "Orb of Alchemy + Dextral Alchemy".to_string(),
                            cost: cost + dex_alch,
                            kind: TransitionKind::Standard(trans),
                            is_reset: false,
                        });
                    }
                }
            }
        }

        // 3. Essences on Normal item: ONLY PoE1 Reroll Essences work on Normal items!
        // (In PoE2, Lesser/Normal/Greater Essences require Magic items, and Perfect Essences require Rare items.)
        if !pool.is_tablet
            && self.spec.has_method(CraftingMethod::Essence)
            && !state.has_unrevealed_bone()
        {
            for ess in &self.essences {
                if ess.behavior != EssenceBehavior::Poe1Reroll {
                    continue;
                }
                let cost = self.prices.get_or(&ess.price_key, 0.0);
                if cost <= 0.0 {
                    continue;
                }
                let outcome = match ess.target_index {
                    Some(i) => RollOutcome::Target(i),
                    None => RollOutcome::Junk {
                        side: ess.side,
                        is_low_ilvl: false,
                        tag_mask: 0,
                    },
                };
                let mut seeded = self.apply_roll_outcome(pool, state, outcome);
                seeded.rarity = ItemRarity::Rare;
                if let Some(trans) = self.roll_n_random_mods(pool, seeded, 3) {
                    actions.push(CraftAction {
                        name: format!("{} (Normal -> Rare)", ess.name),
                        cost,
                        kind: TransitionKind::Standard(trans),
                        is_reset: false,
                    });
                }
            }
        }

        actions
    }

    /// Actions legal on a `Magic` (blue, max 1P + 1S) item.
    fn magic_actions(&self, pool: &ModPool, state: CraftState) -> Vec<CraftAction> {
        let mut actions = Vec::new();
        let avail_p = state.open_p_for_rarity();
        let avail_s = state.open_s_for_rarity();

        // 1. Augmentation Orbs (Normal / Greater / Perfect) -> stays Magic, fills open side (1P/1S cap!)
        if avail_p > 0 || avail_s > 0 {
            let aug_tiers = [
                (
                    CraftingMethod::TransmuteAugment,
                    "Orb of Augmentation",
                    "orb_of_augmentation",
                    0,
                ),
                (
                    CraftingMethod::GreaterTransmuteAugment,
                    "Greater Orb of Augmentation",
                    "greater_augmentation_orb",
                    GREATER_TRANSMUTE_ILVL_FLOOR,
                ),
                (
                    CraftingMethod::PerfectTransmuteAugment,
                    "Perfect Orb of Augmentation",
                    "perfect_augmentation_orb",
                    PERFECT_TRANSMUTE_ILVL_FLOOR,
                ),
            ];
            for (method, label, key, floor) in aug_tiers {
                if !self.spec.has_method(method) {
                    continue;
                }
                let cost = self.prices.get_or(key, 0.0);
                if cost <= 0.0 {
                    continue;
                }
                let dist = pool.roll_distribution_with_slots(
                    &state,
                    avail_p,
                    avail_s,
                    None,
                    floor,
                    None,
                    self.track_whittling,
                    self.track_homogenising,
                );
                if !dist.is_empty() {
                    let raw: Vec<(CraftState, f64)> = dist
                        .into_iter()
                        .map(|(o, p)| {
                            let mut ns = self.apply_roll_outcome(pool, state, o);
                            ns.rarity = ItemRarity::Magic;
                            (ns, p)
                        })
                        .collect();
                    actions.push(CraftAction {
                        name: label.to_string(),
                        cost,
                        kind: TransitionKind::Standard(normalize_transitions(raw)),
                        is_reset: false,
                    });
                }
            }
        }

        // 2. Regal Orbs (Normal / Greater / Perfect, +/- Omen of Homogenising Coronation) -> Rare (+1 mod)
        let regal_tiers = [
            (CraftingMethod::Regal, "Regal Orb", "regal_orb", 0),
            (
                CraftingMethod::GreaterRegal,
                "Greater Regal Orb",
                "greater_regal_orb",
                GREATER_ORB_ILVL_FLOOR,
            ),
            (
                CraftingMethod::PerfectRegal,
                "Perfect Regal Orb",
                "perfect_regal_orb",
                PERFECT_ORB_ILVL_FLOOR,
            ),
        ];
        let homog_coro = self.game == GameMode::Poe2
            && self.spec.has_method(CraftingMethod::HomogenisingCoronation);
        let homog_coro_cost = self.prices.get_or("omen_homogenising_coronation", 0.0);
        let active_tags = pool.goal.total_active_tags(&state);

        for (method, label, key, floor) in regal_tiers {
            if !self.spec.has_method(method) {
                continue;
            }
            let base_cost = self.prices.get_or(key, 0.0);
            if base_cost <= 0.0 {
                continue;
            }

            // Standard Regal -> Rare (respects Rare prefix/suffix cap: 2P/2S for Tablets/Jewels, 3P/3S for gear!)
            let rare_open_p = state.open_p_for_rare_cap(pool.max_prefixes);
            let rare_open_s = state.open_s_for_rare_cap(pool.max_suffixes);
            let dist = pool.roll_distribution_with_slots(
                &state,
                rare_open_p,
                rare_open_s,
                None,
                floor,
                None,
                self.track_whittling,
                self.track_homogenising,
            );
            if !dist.is_empty() {
                let raw: Vec<(CraftState, f64)> = dist
                    .into_iter()
                    .map(|(o, p)| {
                        let mut ns = self.apply_roll_outcome(pool, state, o);
                        ns.rarity = ItemRarity::Rare;
                        (ns, p)
                    })
                    .collect();
                actions.push(CraftAction {
                    name: label.to_string(),
                    cost: base_cost,
                    kind: TransitionKind::Standard(normalize_transitions(raw)),
                    is_reset: false,
                });
            }

            // Regal + Omen of Sinistral / Dextral Coronation (Prefix-only / Suffix-only Regal!)
            if self.game == GameMode::Poe2
                && self.spec.has_method(CraftingMethod::CoronationAlchemyOmens)
            {
                for (side, side_open, omen_key, omen_label) in [
                    (
                        AffixSide::Prefix,
                        rare_open_p,
                        "omen_sinistral_coronation",
                        "Sinistral Coronation",
                    ),
                    (
                        AffixSide::Suffix,
                        rare_open_s,
                        "omen_dextral_coronation",
                        "Dextral Coronation",
                    ),
                ] {
                    let c_cost = self.prices.get_or(omen_key, 0.0);
                    if c_cost <= 0.0 || side_open == 0 {
                        continue;
                    }
                    let sdist = pool.roll_distribution_with_slots(
                        &state,
                        rare_open_p,
                        rare_open_s,
                        Some(side),
                        floor,
                        None,
                        self.track_whittling,
                        self.track_homogenising,
                    );
                    if !sdist.is_empty() {
                        let raw: Vec<(CraftState, f64)> = sdist
                            .into_iter()
                            .map(|(o, p)| {
                                let mut ns = self.apply_roll_outcome(pool, state, o);
                                ns.rarity = ItemRarity::Rare;
                                (ns, p)
                            })
                            .collect();
                        actions.push(CraftAction {
                            name: format!("{label} + {omen_label}"),
                            cost: base_cost + c_cost,
                            kind: TransitionKind::Standard(normalize_transitions(raw)),
                            is_reset: false,
                        });
                    }
                }
            }

            // Regal + Omen of Homogenising Coronation -> Rare (tag-matched!)
            if homog_coro && homog_coro_cost > 0.0 && active_tags != 0 {
                let hdist = pool.roll_distribution_with_slots(
                    &state,
                    rare_open_p,
                    rare_open_s,
                    None,
                    floor,
                    Some(active_tags),
                    self.track_whittling,
                    self.track_homogenising,
                );
                if !hdist.is_empty() {
                    let raw: Vec<(CraftState, f64)> = hdist
                        .into_iter()
                        .map(|(o, p)| {
                            let mut ns = self.apply_roll_outcome(pool, state, o);
                            ns.rarity = ItemRarity::Rare;
                            (ns, p)
                        })
                        .collect();
                    actions.push(CraftAction {
                        name: format!("{label} + Homogenising Coronation"),
                        cost: base_cost + homog_coro_cost,
                        kind: TransitionKind::Standard(normalize_transitions(raw)),
                        is_reset: false,
                    });
                }
            }
        }

        // 3. PoE2 Lesser/Normal/Greater Essence on Magic -> Rare (NO removal; Perfect Essences cannot be used on Magic!)
        // PoE2 0.5+/1.0 rule: Essences apply a Crafted Modifier, and items can hold at most ONE Crafted Modifier!
        if !pool.is_tablet && self.spec.has_method(CraftingMethod::Essence) && !state.has_crafted() {
            for ess in &self.essences {
                if ess.behavior != EssenceBehavior::Poe2MagicUpgrade {
                    continue;
                }
                let cost = self.prices.get_or(&ess.price_key, 0.0);
                if cost <= 0.0 {
                    continue;
                }
                if let Some(t_idx) = ess.target_index
                    && (state.target_mask & (1 << t_idx)) != 0
                {
                    continue;
                }
                let outcome = match ess.target_index {
                    Some(i) => RollOutcome::Target(i),
                    None => RollOutcome::Junk {
                        side: ess.side,
                        is_low_ilvl: false,
                        tag_mask: if self.track_homogenising { ess.tag_mask } else { 0 },
                    },
                };
                let mut ns = self.apply_crafted_outcome(pool, state, outcome);
                ns.rarity = ItemRarity::Rare;
                actions.push(CraftAction {
                    name: format!("{} (Magic -> Rare)", ess.name),
                    cost,
                    kind: TransitionKind::Standard(vec![(ns, 1.0)]),
                    is_reset: false,
                });
            }
        }

        // 4. Orb of Alchemy on Magic (PoE2: wipes unfractured Magic mods and rolls a fresh 4-mod Rare!)
        if self.game == GameMode::Poe2
            && self.spec.has_method(CraftingMethod::Alchemy)
            && !state.has_any_fractured()
        {
            let cost = self.prices.get_or("orb_of_alchemy", 0.0);
            if cost > 0.0 {
                if let Some(trans) = self.roll_n_random_mods(pool, CraftState::empty_rare(), 4) {
                    actions.push(CraftAction {
                        name: "Orb of Alchemy (Magic -> 4-mod Rare)".to_string(),
                        cost,
                        kind: TransitionKind::Standard(trans),
                        is_reset: false,
                    });
                }
            }
        }

        // 5. Orb of Annulment on Magic (removes 1 mod, stays Magic)
        if self.spec.has_method(CraftingMethod::Annul) && state.total_mods() > 0 {
            let cost = self.prices.get_or("orb_of_annulment", 0.0);
            if cost > 0.0 {
                let trans = self.removal_distribution(pool, state, None, false);
                if !trans.is_empty() {
                    actions.push(CraftAction {
                        name: "Orb of Annulment (Magic)".to_string(),
                        cost,
                        kind: TransitionKind::Standard(trans),
                        is_reset: false,
                    });
                }
            }
        }

        actions
    }

    /// Actions legal on a `Rare` (yellow, up to `max_prefixes` + `max_suffixes`) item.
    fn rare_actions(&self, pool: &ModPool, state: CraftState) -> Vec<CraftAction> {
        let mut actions = Vec::new();
        let open_p_cap = state.open_p_for_rare_cap(pool.max_prefixes);
        let open_s_cap = state.open_s_for_rare_cap(pool.max_suffixes);
        let has_omens = self.game == GameMode::Poe2
            && self.spec.has_method(CraftingMethod::SinistralDextralOmens);

        // --- 1. Exalted Orbs (Normal / Greater / Perfect, +/- Sinistral/Dextral, +/- Homogenising) ---
        // Dominance pruning: apply Forgemarks/Bloodmark AFTER Exalting (not before), avoiding
        // multiplying the open-slot Exalt graph across every `(forgemark_p, forgemark_s, mark_tier)` tuple.
        let exalt_tiers: &[(CraftingMethod, &str, &str, u32)] = if state.has_unrevealed_marks() {
            &[]
        } else {
            &[
                (CraftingMethod::NormalExalt, "Exalted Orb", "exalted_orb", 0),
                (
                    CraftingMethod::GreaterExalt,
                    "Greater Exalted Orb",
                    "greater_exalted_orb",
                    GREATER_ORB_ILVL_FLOOR,
                ),
                (
                    CraftingMethod::PerfectExalt,
                    "Perfect Exalted Orb",
                    "perfect_exalted_orb",
                    PERFECT_ORB_ILVL_FLOOR,
                ),
            ]
        };

        for &(method, label, price_key, floor) in exalt_tiers {
            if !self.spec.has_method(method) {
                continue;
            }
            let base_cost = self.prices.get_or(price_key, 0.0);
            if base_cost <= 0.0 {
                continue;
            }

            let mut side_variants: Vec<(Option<AffixSide>, String, f64)> =
                vec![(None, String::new(), 0.0)];
            if has_omens && open_p_cap > 0 && open_s_cap > 0 {
                let sp = self.prices.get_or("omen_sinistral_exaltation", 0.0);
                let ds = self.prices.get_or("omen_dextral_exaltation", 0.0);
                if sp > 0.0 {
                    side_variants.push((Some(AffixSide::Prefix), " + Sinistral".into(), sp));
                }
                if ds > 0.0 {
                    side_variants.push((Some(AffixSide::Suffix), " + Dextral".into(), ds));
                }
            }

            let homog_enabled = self.game == GameMode::Poe2
                && self.spec.has_method(CraftingMethod::HomogenisingExalt);
            let homog_cost = self.prices.get_or("omen_homogenising_exaltation", 0.0);
            let active_tags = pool.goal.total_active_tags(&state);

            // PoE2 Omen of Greater Exaltation: adds 2 random modifiers in 1 Exalt slam!
            if self.game == GameMode::Poe2
                && self.spec.has_method(CraftingMethod::GreaterExaltationOmen)
                && (open_p_cap + open_s_cap) >= 2
            {
                let ge_cost = self.prices.get_or("omen_greater_exaltation", 0.0);
                if ge_cost > 0.0 {
                    if let Some(trans2) =
                        self.build_double_exalt_transitions(pool, state, floor, None)
                    {
                        actions.push(CraftAction {
                            name: format!("{label} + Greater Exaltation"),
                            cost: base_cost + ge_cost,
                            kind: TransitionKind::Standard(trans2),
                            is_reset: false,
                        });
                    }
                    // Paired with Homogenising Exaltation: BOTH rolls use pre-slam `active_tags`!
                    if homog_enabled
                        && homog_cost > 0.0
                        && active_tags != 0
                        && let Some(trans2h) = self.build_double_exalt_transitions(
                            pool,
                            state,
                            floor,
                            Some(active_tags),
                        )
                    {
                        actions.push(CraftAction {
                            name: format!("{label} + Greater Exaltation + Homogenising"),
                            cost: base_cost + ge_cost + homog_cost,
                            kind: TransitionKind::Standard(trans2h),
                            is_reset: false,
                        });
                    }
                }
            }

            // PoE2 Omen of Catalysing Exaltation (Rings / Amulets / Jewels):
            // Consumes Catalyst quality (20% standard, 40% Breach Ring) to boost matching-tag weights!
            // Stackable with Sinistral/Dextral Exaltation and/or Omen of Greater Exaltation (2 rolls boosted!).
            if self.game == GameMode::Poe2
                && self.spec.has_method(CraftingMethod::CatalysingExaltation)
                && is_catalysable(&pool.base.tags)
                && (open_p_cap > 0 || open_s_cap > 0)
            {
                let cat_omen_cost = self.prices.get_or("omen_catalysing_exaltation", 0.0);
                if cat_omen_cost > 0.0 {
                    let is_breach_ring = pool.base.name.to_ascii_lowercase().contains("breach ring");
                    let is_jewel = pool.base.tags.iter().any(|t| t == "jewel");
                    let qual_pct: f64 = if is_breach_ring { 40.0 } else { 20.0 };
                    let weight_mult = 1.0 + 0.15 * qual_pct; // 4.0x at 20%, 7.0x at 40% Breach Ring
                    let target_tags_all: HashSet<String> = pool
                        .regular_families
                        .iter()
                        .filter(|f| f.target_index.is_some())
                        .flat_map(|f| f.mods.iter().flat_map(|m| m.tags.iter().cloned()))
                        .collect();
                    let target_tags_p: HashSet<String> = pool
                        .regular_families
                        .iter()
                        .filter(|f| f.target_index.is_some() && f.side == AffixSide::Prefix)
                        .flat_map(|f| f.mods.iter().flat_map(|m| m.tags.iter().cloned()))
                        .collect();
                    let target_tags_s: HashSet<String> = pool
                        .regular_families
                        .iter()
                        .filter(|f| f.target_index.is_some() && f.side == AffixSide::Suffix)
                        .flat_map(|f| f.mods.iter().flat_map(|m| m.tags.iter().cloned()))
                        .collect();

                    let ge_enabled = self.spec.has_method(CraftingMethod::GreaterExaltationOmen);
                    let ge_cost = self.prices.get_or("omen_greater_exaltation", 0.0);
                    let sin_ex_cost = if has_omens {
                        self.prices.get_or("omen_sinistral_exaltation", 0.0)
                    } else {
                        0.0
                    };
                    let dex_ex_cost = if has_omens {
                        self.prices.get_or("omen_dextral_exaltation", 0.0)
                    } else {
                        0.0
                    };

                    for &(cat_name, price_key, cat_tags) in POE2_CATALYSTS {
                        let matches_any = cat_tags
                            .iter()
                            .any(|ct| target_tags_all.iter().any(|tt| tt.eq_ignore_ascii_case(ct)));
                        if !matches_any {
                            continue;
                        }
                        let unit_cat = catalyst_unit_price(&self.prices, cat_name, price_key, is_jewel);
                        if unit_cat <= 0.0 {
                            continue;
                        }
                        let cat_label = if is_jewel {
                            format!("Refined {cat_name}")
                        } else {
                            cat_name.to_string()
                        };
                        let matches_p = cat_tags
                            .iter()
                            .any(|ct| target_tags_p.iter().any(|tt| tt.eq_ignore_ascii_case(ct)));
                        let matches_s = cat_tags
                            .iter()
                            .any(|ct| target_tags_s.iter().any(|tt| tt.eq_ignore_ascii_case(ct)));

                        let total_cat_cost = base_cost + cat_omen_cost + qual_pct * unit_cat;
                        if let Some(trans) = self.build_catalysed_exalt_transitions(
                            pool,
                            state,
                            None,
                            floor,
                            cat_tags,
                            weight_mult,
                        ) {
                            actions.push(CraftAction {
                                name: format!(
                                    "{label} + Catalysing ({cat_label} {}%)",
                                    qual_pct as u32
                                ),
                                cost: total_cat_cost,
                                kind: TransitionKind::Standard(trans),
                                is_reset: false,
                            });
                        }

                        // Stack Catalysing + Sinistral / Dextral Exaltation (when both sides open & side has matching target!)
                        if has_omens && open_p_cap > 0 && open_s_cap > 0 {
                            if sin_ex_cost > 0.0
                                && matches_p
                                && let Some(trans_p) = self.build_catalysed_exalt_transitions(
                                    pool,
                                    state,
                                    Some(AffixSide::Prefix),
                                    floor,
                                    cat_tags,
                                    weight_mult,
                                )
                            {
                                actions.push(CraftAction {
                                    name: format!(
                                        "{label} + Catalysing ({cat_label} {}%) + Sinistral",
                                        qual_pct as u32
                                    ),
                                    cost: total_cat_cost + sin_ex_cost,
                                    kind: TransitionKind::Standard(trans_p),
                                    is_reset: false,
                                });
                            }
                            if dex_ex_cost > 0.0
                                && matches_s
                                && let Some(trans_s) = self.build_catalysed_exalt_transitions(
                                    pool,
                                    state,
                                    Some(AffixSide::Suffix),
                                    floor,
                                    cat_tags,
                                    weight_mult,
                                )
                            {
                                actions.push(CraftAction {
                                    name: format!(
                                        "{label} + Catalysing ({cat_label} {}%) + Dextral",
                                        qual_pct as u32
                                    ),
                                    cost: total_cat_cost + dex_ex_cost,
                                    kind: TransitionKind::Standard(trans_s),
                                    is_reset: false,
                                });
                            }
                        }

                        // Stack Catalysing + Omen of Greater Exaltation (boosts BOTH rolls from 1 catalyst!)
                        if ge_enabled && ge_cost > 0.0 && (open_p_cap + open_s_cap) >= 2 {
                            if let Some(trans2) = self.build_double_catalysed_exalt_transitions(
                                pool,
                                state,
                                None,
                                floor,
                                cat_tags,
                                weight_mult,
                            ) {
                                actions.push(CraftAction {
                                    name: format!(
                                        "{label} + Catalysing ({cat_label} {}%) + Greater Exaltation",
                                        qual_pct as u32
                                    ),
                                    cost: total_cat_cost + ge_cost,
                                    kind: TransitionKind::Standard(trans2),
                                    is_reset: false,
                                });
                            }
                            if has_omens && sin_ex_cost > 0.0 && open_p_cap >= 2 && open_s_cap > 0 && matches_p {
                                if let Some(trans2p) = self.build_double_catalysed_exalt_transitions(
                                    pool,
                                    state,
                                    Some(AffixSide::Prefix),
                                    floor,
                                    cat_tags,
                                    weight_mult,
                                ) {
                                    actions.push(CraftAction {
                                        name: format!(
                                            "{label} + Catalysing ({cat_label} {}%) + Greater Exaltation + Sinistral",
                                            qual_pct as u32
                                        ),
                                        cost: total_cat_cost + ge_cost + sin_ex_cost,
                                        kind: TransitionKind::Standard(trans2p),
                                        is_reset: false,
                                    });
                                }
                            }
                            if has_omens && dex_ex_cost > 0.0 && open_s_cap >= 2 && open_p_cap > 0 && matches_s {
                                if let Some(trans2s) = self.build_double_catalysed_exalt_transitions(
                                    pool,
                                    state,
                                    Some(AffixSide::Suffix),
                                    floor,
                                    cat_tags,
                                    weight_mult,
                                ) {
                                    actions.push(CraftAction {
                                        name: format!(
                                            "{label} + Catalysing ({cat_label} {}%) + Greater Exaltation + Dextral",
                                            qual_pct as u32
                                        ),
                                        cost: total_cat_cost + ge_cost + dex_ex_cost,
                                        kind: TransitionKind::Standard(trans2s),
                                        is_reset: false,
                                    });
                                }
                            }
                        }
                    }
                }
            }

            for (side_opt, side_suffix, side_cost) in side_variants {
                if let Some(trans) = self.build_exalt_transitions(pool, state, side_opt, floor, None)
                {
                    actions.push(CraftAction {
                        name: format!("{label}{side_suffix}"),
                        cost: base_cost + side_cost,
                        kind: TransitionKind::Standard(trans),
                        is_reset: false,
                    });
                }

                if homog_enabled && homog_cost > 0.0 && active_tags != 0 {
                    if let Some(trans) = self.build_exalt_transitions(
                        pool,
                        state,
                        side_opt,
                        floor,
                        Some(active_tags),
                    ) {
                        actions.push(CraftAction {
                            name: format!("{label}{side_suffix} + Homogenising"),
                            cost: base_cost + side_cost + homog_cost,
                            kind: TransitionKind::Standard(trans),
                            is_reset: false,
                        });
                    }
                }
            }
        }

        // --- 2. Orb of Annulment (+/- Sinistral/Dextral, + Omen of Light!) ---
        // Dominance pruning: never Annul while holding unrevealed Forgemarks/Bloodmark/Unrevealed Bone
        // (reveal or finish slamming first to avoid multiplying the state graph).
        if self.spec.has_method(CraftingMethod::Annul)
            && !state.has_unrevealed_marks()
            && !state.has_unrevealed_bone()
        {
            let annul_cost = self.prices.get_or("orb_of_annulment", 0.0);
            if annul_cost > 0.0 {
                // Omen of Light + Annul: 100% deterministically removes ONLY the Desecrated mod!
                if self.game == GameMode::Poe2
                    && self.spec.has_method(CraftingMethod::OmenOfLight)
                    && state.has_desecrated()
                {
                    let light_cost = self.prices.get_or("omen_of_light", 0.0);
                    if light_cost > 0.0
                        && let Some(cleaned) = self.remove_desecrated_only(pool, state)
                    {
                        actions.push(CraftAction {
                            name: "Orb of Annulment + Omen of Light".to_string(),
                            cost: annul_cost + light_cost,
                            kind: TransitionKind::Standard(vec![(cleaned, 1.0)]),
                            is_reset: false,
                        });
                    }
                }

                let mut variants: Vec<(Option<AffixSide>, String, f64)> =
                    vec![(None, String::new(), 0.0)];
                if has_omens {
                    let sp = self.prices.get_or("omen_sinistral_annulment", 0.0);
                    let ds = self.prices.get_or("omen_dextral_annulment", 0.0);
                    if sp > 0.0 && state.filled_p() > 0 && state.filled_s() > 0 {
                        variants.push((Some(AffixSide::Prefix), " + Sinistral".into(), sp));
                    }
                    if ds > 0.0 && state.filled_p() > 0 && state.filled_s() > 0 {
                        variants.push((Some(AffixSide::Suffix), " + Dextral".into(), ds));
                    }
                }
                for (side_opt, suffix, omen_cost) in variants {
                    let trans = self.removal_distribution(pool, state, side_opt, false);
                    if !trans.is_empty() {
                        actions.push(CraftAction {
                            name: format!("Orb of Annulment{suffix}"),
                            cost: annul_cost + omen_cost,
                            kind: TransitionKind::Standard(trans),
                            is_reset: false,
                        });
                    }
                }
            }
        }

        // --- 3. Chaos Orbs ---
        // Dominance pruning: never Chaos/Whittle while holding unrevealed Forgemarks/Bloodmark/Bone.
        if self.game == GameMode::Poe2
            && !state.has_unrevealed_marks()
            && !state.has_unrevealed_bone()
        {
            let chaos_tiers: &[(CraftingMethod, &str, &str, u32)] = &[
                (CraftingMethod::NormalChaos, "Chaos Orb", "chaos_orb", 0),
                (
                    CraftingMethod::GreaterChaos,
                    "Greater Chaos Orb",
                    "greater_chaos_orb",
                    GREATER_ORB_ILVL_FLOOR,
                ),
                (
                    CraftingMethod::PerfectChaos,
                    "Perfect Chaos Orb",
                    "perfect_chaos_orb",
                    PERFECT_ORB_ILVL_FLOOR,
                ),
            ];
            let whittle_enabled = self.spec.has_method(CraftingMethod::ChaosWhittling);
            let whittle_cost = self.prices.get_or("omen_of_whittling", 0.0);

            for &(method, label, price_key, floor) in chaos_tiers {
                if !self.spec.has_method(method) {
                    continue;
                }
                let base_cost = self.prices.get_or(price_key, 0.0);
                if base_cost <= 0.0 {
                    continue;
                }

                if let Some(trans) =
                    self.build_poe2_chaos_transitions(pool, state, None, false, floor)
                {
                    actions.push(CraftAction {
                        name: label.to_string(),
                        cost: base_cost,
                        kind: TransitionKind::Standard(trans),
                        is_reset: false,
                    });
                }

                if has_omens {
                    let se = self.prices.get_or("omen_sinistral_erasure", 0.0);
                    let de = self.prices.get_or("omen_dextral_erasure", 0.0);
                    // Standalone Sinistral/Dextral Erasure (removes random Prefix or Suffix without Whittling)
                    if se > 0.0 && state.filled_p() > 0 && state.filled_s() > 0 {
                        if let Some(trans) = self.build_poe2_chaos_transitions(
                            pool,
                            state,
                            Some(AffixSide::Prefix),
                            false,
                            floor,
                        ) {
                            actions.push(CraftAction {
                                name: format!("{label} + Sinistral Erasure"),
                                cost: base_cost + se,
                                kind: TransitionKind::Standard(trans),
                                is_reset: false,
                            });
                        }
                    }
                    if de > 0.0 && state.filled_p() > 0 && state.filled_s() > 0 {
                        if let Some(trans) = self.build_poe2_chaos_transitions(
                            pool,
                            state,
                            Some(AffixSide::Suffix),
                            false,
                            floor,
                        ) {
                            actions.push(CraftAction {
                                name: format!("{label} + Dextral Erasure"),
                                cost: base_cost + de,
                                kind: TransitionKind::Standard(trans),
                                is_reset: false,
                            });
                        }
                    }
                }

                if whittle_enabled && whittle_cost > 0.0 {
                    if let Some(trans) =
                        self.build_poe2_chaos_transitions(pool, state, None, true, floor)
                    {
                        actions.push(CraftAction {
                            name: format!("{label} + Whittling"),
                            cost: base_cost + whittle_cost,
                            kind: TransitionKind::Standard(trans),
                            is_reset: false,
                        });
                    }
                    if has_omens {
                        let se = self.prices.get_or("omen_sinistral_erasure", 0.0);
                        let de = self.prices.get_or("omen_dextral_erasure", 0.0);
                        if se > 0.0 && state.filled_p() > 0 {
                            if let Some(trans) = self.build_poe2_chaos_transitions(
                                pool,
                                state,
                                Some(AffixSide::Prefix),
                                true,
                                floor,
                            ) {
                                actions.push(CraftAction {
                                    name: format!("{label} + Whittling + Sinistral Erasure"),
                                    cost: base_cost + whittle_cost + se,
                                    kind: TransitionKind::Standard(trans),
                                    is_reset: false,
                                });
                            }
                        }
                        if de > 0.0 && state.filled_s() > 0 {
                            if let Some(trans) = self.build_poe2_chaos_transitions(
                                pool,
                                state,
                                Some(AffixSide::Suffix),
                                true,
                                floor,
                            ) {
                                actions.push(CraftAction {
                                    name: format!("{label} + Whittling + Dextral Erasure"),
                                    cost: base_cost + whittle_cost + de,
                                    kind: TransitionKind::Standard(trans),
                                    is_reset: false,
                                });
                            }
                        }
                    }
                }
            }
        } else if self.spec.has_method(CraftingMethod::NormalChaos) {
            let chaos_cost = self.prices.get_or("chaos_orb", 0.0);
            if chaos_cost > 0.0 {
                if let Some(trans) = self.build_poe1_reroll_transitions(pool, state, 4) {
                    actions.push(CraftAction {
                        name: "Chaos Orb (PoE1 Reroll)".to_string(),
                        cost: chaos_cost,
                        kind: TransitionKind::Standard(trans),
                        is_reset: false,
                    });
                }
            }
        }

        // --- 4. Fracturing Orb ---
        // PoE2 1.0.0 client rule:
        //   "Fracture a random modifier on a rare item with at least 4 Fracturable modifiers, locking it in place."
        //   - Desecrated modifiers, unrevealed Forgemarks/Bloodmarks, and Mark of the Abyssal Lord
        //     CANNOT be fractured and do NOT count toward the 4-fracturable-modifier threshold!
        //   - Skip if a Bloodforged-only required target is still missing (fracturing locks out Bloodvials!).
        let missing_bloodforged_req = (state.target_mask & pool.bloodforged_only_required_mask)
            != pool.bloodforged_only_required_mask;
        if !pool.is_tablet
            && self.spec.has_method(CraftingMethod::FracturingOrb)
            && !state.has_any_fractured()
            && !missing_bloodforged_req
        {
            let frac_cost = self.prices.get_or("fracturing_orb", 0.0);
            let fracturable = if self.game == GameMode::Poe2 {
                state.fracturable_mods()
            } else {
                state.total_mods()
            };
            if frac_cost > 0.0
                && fracturable >= 4
                && let Some(trans) = self.build_fracture_transitions(pool, state)
            {
                actions.push(CraftAction {
                    name: "Fracturing Orb".to_string(),
                    cost: frac_cost,
                    kind: TransitionKind::Standard(trans),
                    is_reset: false,
                });
            }
        }

        // --- 4b. PoE2 1.0.0 Decoupled Forgemarks (Normal / Greater lvl35+ / Perfect lvl50+),
        //         Bloodmarks (Suffix-Only), and Varric's Reforging Bench! ---
        // Supports:
        //   1. Forgemark-Desecrate & Bloodmark-Desecrate loops (marking a bad Desecrated mod
        //      strips the Desecrated tag immediately, unlocking a fresh Desecration without Omen of Light!).
        //   2. Stacking multiple Forgemarks (+ 1 Bloodmark) before hitting the Reforging Bench.
        //   3. Leaving a Bloodmark/Forgemark unrevealed while crafting or fracturing other slots.
        //   4. Reforging at Varric's Bench -> simultaneously turns ALL unrevealed marks into permanently
        //      Fractured mods (immune to Annul / Chaos / Perfect Essence / Whittling!).
        if self.game == GameMode::Poe2 && !pool.is_tablet {
            // A. Apply Forgemarks (Prefixes OR Suffixes; requires unfractured Rare!)
            if !state.has_any_fractured() {
                let fmark_tiers: &[(CraftingMethod, u8, &str, &str)] = &[
                    (CraftingMethod::Forgemark, 1, "Forgemark", "forgemark"),
                    (
                        CraftingMethod::GreaterForgemark,
                        2,
                        "Greater Forgemark (Sanguine)",
                        "greater_forgemark",
                    ),
                    (
                        CraftingMethod::PerfectForgemark,
                        3,
                        "Perfect Forgemark (Sovereign)",
                        "perfect_forgemark",
                    ),
                ];

                let total_jp = state.junk_p_total(pool.goal.prefix_target_mask);
                let unmk_jp = total_jp.saturating_sub(state.forgemark_p);
                let total_js = state.junk_s_total(pool.goal.suffix_target_mask);
                let unmk_js =
                    total_js.saturating_sub(state.forgemark_s + u8::from(state.has_bloodmark));

                let total_fmarks = state.forgemark_p + state.forgemark_s;
                let has_p_targets = pool.goal.prefix_target_mask != 0;
                let has_s_targets = pool.goal.suffix_target_mask != 0;

                for &(method, tier, label, base_key) in fmark_tiers {
                    if !self.spec.has_method(method) {
                        continue;
                    }
                    // PoE2 1.0.0 rule: Base tier-1 Forgemarks (Crimson Iron / Scarlet Hide / Vermilion Gold)
                    // have Maximum Item Level 64 and cannot be applied to ilvl 65+ items!
                    if tier == 1 && pool.ilvl > 64 {
                        continue;
                    }
                    if total_fmarks >= 2 {
                        continue;
                    }
                    if state.mark_tier != 0 && state.mark_tier != tier {
                        continue;
                    }
                    let slot_key = forgemark_price_key(&pool.base.tags, tier);
                    let cost = self.prices.get_or(
                        slot_key,
                        if slot_key == "incurable_hide" {
                            self.prices
                                .get_or("refined_hide", self.prices.get_or(base_key, 0.0))
                        } else {
                            self.prices.get_or(base_key, 0.0)
                        },
                    );
                    if cost <= 0.0 {
                        continue;
                    }

                    // 1. Mark bad Desecrated Prefix -> strips Desecrated tag (Forgemark-Desecrate loop!)
                    if unmk_jp > 0 {
                        let des_prefix_blocked: Option<(Option<u8>, bool)> = match state.desecrated {
                            DesecratedSlot::JunkPrefix { is_low_ilvl } => Some((None, is_low_ilvl)),
                            DesecratedSlot::BlockedTarget { idx, is_low_ilvl }
                                if pool.goal.targets[idx as usize].side == AffixSide::Prefix =>
                            {
                                Some((Some(idx), is_low_ilvl))
                            }
                            _ => None,
                        };
                        if let Some((blk_idx, is_low_ilvl)) = des_prefix_blocked {
                            let mut next = state;
                            next.desecrated = DesecratedSlot::None;
                            if let Some(bi) = blk_idx {
                                next.blocked_target_mask &= !(1 << bi);
                            }
                            next.forgemark_p += 1;
                            next.mark_tier = tier;
                            if is_low_ilvl {
                                next.junk_p_low = next.junk_p_low.saturating_sub(1);
                            }
                            let next = next.canonicalize(
                                pool.goal.prefix_target_mask,
                                pool.goal.suffix_target_mask,
                                self.track_whittling,
                                self.track_homogenising,
                            );
                            actions.push(CraftAction {
                                name: format!("Apply {label} over Desecrated Prefix"),
                                cost,
                                kind: TransitionKind::Standard(vec![(next, 1.0)]),
                                is_reset: false,
                            });
                        }
                    }
                    // 2. Mark bad Desecrated Suffix -> strips Desecrated tag (Forgemark-Desecrate loop!)
                    if unmk_js > 0 {
                        let des_suffix_blocked: Option<(Option<u8>, bool)> = match state.desecrated {
                            DesecratedSlot::JunkSuffix { is_low_ilvl } => Some((None, is_low_ilvl)),
                            DesecratedSlot::BlockedTarget { idx, is_low_ilvl }
                                if pool.goal.targets[idx as usize].side == AffixSide::Suffix =>
                            {
                                Some((Some(idx), is_low_ilvl))
                            }
                            _ => None,
                        };
                        if let Some((blk_idx, is_low_ilvl)) = des_suffix_blocked {
                            let mut next = state;
                            next.desecrated = DesecratedSlot::None;
                            if let Some(bi) = blk_idx {
                                next.blocked_target_mask &= !(1 << bi);
                            }
                            next.forgemark_s += 1;
                            next.mark_tier = tier;
                            if is_low_ilvl {
                                next.junk_s_low = next.junk_s_low.saturating_sub(1);
                            }
                            let next = next.canonicalize(
                                pool.goal.prefix_target_mask,
                                pool.goal.suffix_target_mask,
                                self.track_whittling,
                                self.track_homogenising,
                            );
                            actions.push(CraftAction {
                                name: format!("Apply {label} over Desecrated Suffix"),
                                cost,
                                kind: TransitionKind::Standard(vec![(next, 1.0)]),
                                is_reset: false,
                            });
                        }
                    }
                    // 3. Mark unwanted Crafted Junk Prefix/Suffix -> frees 1-Crafted-Mod slot!
                    if let CraftedSlot::JunkPrefix { is_low_ilvl } = state.crafted
                        && unmk_jp > 0
                    {
                        let mut next = state;
                        next.crafted = CraftedSlot::None;
                        next.forgemark_p += 1;
                        next.mark_tier = tier;
                        if is_low_ilvl {
                            next.junk_p_low = next.junk_p_low.saturating_sub(1);
                        }
                        let next = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        actions.push(CraftAction {
                            name: format!("Apply {label} over Crafted Prefix"),
                            cost,
                            kind: TransitionKind::Standard(vec![(next, 1.0)]),
                            is_reset: false,
                        });
                    }
                    if let CraftedSlot::JunkSuffix { is_low_ilvl } = state.crafted
                        && unmk_js > 0
                    {
                        let mut next = state;
                        next.crafted = CraftedSlot::None;
                        next.forgemark_s += 1;
                        next.mark_tier = tier;
                        if is_low_ilvl {
                            next.junk_s_low = next.junk_s_low.saturating_sub(1);
                        }
                        let next = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        actions.push(CraftAction {
                            name: format!("Apply {label} over Crafted Suffix"),
                            cost,
                            kind: TransitionKind::Standard(vec![(next, 1.0)]),
                            is_reset: false,
                        });
                    }
                    // 4. Mark regular unmarked junk / blocked-target Prefix or Suffix
                    if unmk_jp > 0 && has_p_targets {
                        for (i, t) in pool.goal.targets.iter().enumerate() {
                            if t.side == AffixSide::Prefix
                                && (state.blocked_target_mask & (1 << i)) != 0
                            {
                                let mut next = state;
                                next.blocked_target_mask &= !(1 << i);
                                if matches!(next.desecrated, DesecratedSlot::BlockedTarget { idx, .. } if idx == i as u8) {
                                    next.desecrated = DesecratedSlot::None;
                                }
                                if matches!(next.crafted, CraftedSlot::BlockedTarget { idx, .. } if idx == i as u8) {
                                    next.crafted = CraftedSlot::None;
                                }
                                next.forgemark_p += 1;
                                next.mark_tier = tier;
                                if next.junk_p_low > 0 {
                                    next.junk_p_low -= 1;
                                }
                                let next = next.canonicalize(
                                    pool.goal.prefix_target_mask,
                                    pool.goal.suffix_target_mask,
                                    self.track_whittling,
                                    self.track_homogenising,
                                );
                                actions.push(CraftAction {
                                    name: format!("Apply {label} over Blocked {}", t.group),
                                    cost,
                                    kind: TransitionKind::Standard(vec![(next, 1.0)]),
                                    is_reset: false,
                                });
                            }
                        }
                    }
                    let plain_jp = unmk_jp.saturating_sub(
                        u8::from(matches!(state.desecrated, DesecratedSlot::JunkPrefix { .. }))
                            + u8::from(matches!(state.crafted, CraftedSlot::JunkPrefix { .. }))
                            + (state.blocked_target_mask & pool.goal.prefix_target_mask).count_ones() as u8,
                    );
                    if plain_jp > 0 && has_p_targets {
                        let mut next = state;
                        next.forgemark_p += 1;
                        next.mark_tier = tier;
                        if next.junk_p_low > 0 {
                            next.junk_p_low -= 1;
                        }
                        let next = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        actions.push(CraftAction {
                            name: format!("Apply {label} (Prefix)"),
                            cost,
                            kind: TransitionKind::Standard(vec![(next, 1.0)]),
                            is_reset: false,
                        });
                    }
                    if unmk_js > 0 && has_s_targets {
                        for (i, t) in pool.goal.targets.iter().enumerate() {
                            if t.side == AffixSide::Suffix
                                && (state.blocked_target_mask & (1 << i)) != 0
                            {
                                let mut next = state;
                                next.blocked_target_mask &= !(1 << i);
                                if matches!(next.desecrated, DesecratedSlot::BlockedTarget { idx, .. } if idx == i as u8) {
                                    next.desecrated = DesecratedSlot::None;
                                }
                                if matches!(next.crafted, CraftedSlot::BlockedTarget { idx, .. } if idx == i as u8) {
                                    next.crafted = CraftedSlot::None;
                                }
                                next.forgemark_s += 1;
                                next.mark_tier = tier;
                                if next.junk_s_low > 0 {
                                    next.junk_s_low -= 1;
                                }
                                let next = next.canonicalize(
                                    pool.goal.prefix_target_mask,
                                    pool.goal.suffix_target_mask,
                                    self.track_whittling,
                                    self.track_homogenising,
                                );
                                actions.push(CraftAction {
                                    name: format!("Apply {label} over Blocked {}", t.group),
                                    cost,
                                    kind: TransitionKind::Standard(vec![(next, 1.0)]),
                                    is_reset: false,
                                });
                            }
                        }
                    }
                    let plain_js = unmk_js.saturating_sub(
                        u8::from(matches!(state.desecrated, DesecratedSlot::JunkSuffix { .. }))
                            + u8::from(matches!(state.crafted, CraftedSlot::JunkSuffix { .. }))
                            + (state.blocked_target_mask & pool.goal.suffix_target_mask).count_ones() as u8,
                    );
                    if plain_js > 0 && has_s_targets {
                        let mut next = state;
                        next.forgemark_s += 1;
                        next.mark_tier = tier;
                        if next.junk_s_low > 0 {
                            next.junk_s_low -= 1;
                        }
                        let next = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        actions.push(CraftAction {
                            name: format!("Apply {label} (Suffix)"),
                            cost,
                            kind: TransitionKind::Standard(vec![(next, 1.0)]),
                            is_reset: false,
                        });
                    }
                }
            }

            // A2. PoE2 1.0.0c Upgrading Forgemarks (Sanguar Resin / Thread / Oil + Varric's Reforging Bench)
            self.append_sanguar_upgrade_actions(pool, state, missing_bloodforged_req, &mut actions);

            // B. Apply Bloodvial (Strictly SUFFIX-ONLY, max 1 Bloodmark, unfractured Rare only!)
            if self.spec.has_method(CraftingMethod::BloodvialReforge)
                && !state.has_any_fractured()
                && !state.has_bloodmark
                && !pool.bloodforged_families.is_empty()
            {
                let (vial_label, price_key) = bloodvial_for_base(&pool.base.tags);
                let vial_cost = self
                    .prices
                    .get_or(price_key, self.prices.get_or("bloodvial", 0.0));
                let total_js = state.junk_s_total(pool.goal.suffix_target_mask);
                let unmk_js = total_js.saturating_sub(state.forgemark_s);
                if vial_cost > 0.0 && unmk_js > 0 {
                    // 1. Bloodmark over bad Desecrated Suffix -> strips Desecrated tag (Bloodmark-Desecrate loop!)
                    if let DesecratedSlot::JunkSuffix { is_low_ilvl } = state.desecrated {
                        let mut next = state;
                        next.desecrated = DesecratedSlot::None;
                        next.has_bloodmark = true;
                        if is_low_ilvl {
                            next.junk_s_low = next.junk_s_low.saturating_sub(1);
                        }
                        let next = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        actions.push(CraftAction {
                            name: format!("Apply {vial_label} over Desecrated Suffix"),
                            cost: vial_cost,
                            kind: TransitionKind::Standard(vec![(next, 1.0)]),
                            is_reset: false,
                        });
                    }
                    // 2. Bloodmark over Crafted junk suffix
                    if let CraftedSlot::JunkSuffix { is_low_ilvl } = state.crafted {
                        let mut next = state;
                        next.crafted = CraftedSlot::None;
                        next.has_bloodmark = true;
                        if is_low_ilvl {
                            next.junk_s_low = next.junk_s_low.saturating_sub(1);
                        }
                        let next = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        actions.push(CraftAction {
                            name: format!("Apply {vial_label} over Crafted Suffix"),
                            cost: vial_cost,
                            kind: TransitionKind::Standard(vec![(next, 1.0)]),
                            is_reset: false,
                        });
                    }
                    // 3. Bloodmark over regular unmarked junk suffix (only useful if a target is Bloodforged!)
                    let has_bf_target = pool
                        .bloodforged_families
                        .iter()
                        .any(|f| f.target_index.is_some());
                    let plain_js = unmk_js.saturating_sub(
                        u8::from(matches!(state.desecrated, DesecratedSlot::JunkSuffix { .. }))
                            + u8::from(matches!(state.crafted, CraftedSlot::JunkSuffix { .. })),
                    );
                    if plain_js > 0 && has_bf_target {
                        let mut next = state;
                        next.has_bloodmark = true;
                        if next.junk_s_low > 0 {
                            next.junk_s_low -= 1;
                        }
                        let next = next.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        actions.push(CraftAction {
                            name: format!("Apply {vial_label} (Bloodmark Suffix)"),
                            cost: vial_cost,
                            kind: TransitionKind::Standard(vec![(next, 1.0)]),
                            is_reset: false,
                        });
                    }
                }
            }

            // C. Varric's Reforging Bench: simultaneously turns ALL unrevealed Forgemarks + Bloodmark
            //    into permanently FRACTURED modifiers (cannot be removed by Annul / Chaos / Essence)!
            //    (Skip reforging without a Bloodmark if a Bloodforged-only required target is missing.)
            let bench_can_satisfy_bf = !missing_bloodforged_req || state.has_bloodmark;
            if state.has_unrevealed_marks()
                && bench_can_satisfy_bf
                && let Some(trans) = self.build_reforging_bench_transitions(pool, state)
            {
                actions.push(CraftAction {
                    name: "Reforging Bench (Reveal Marks -> Fractured)".to_string(),
                    cost: 1e-5,
                    kind: TransitionKind::Standard(trans),
                    is_reset: false,
                });
            }

            // D. PoE2 1.0.0 Elemental Resistance Fluxes (Blazing / Chilling / Crackling / Void Flux)
            if self.spec.has_method(CraftingMethod::ResistanceFlux) {
                self.push_resistance_flux_actions(pool, state, &mut actions);
            }
        }

        // --- 5. Desecration / Well of Souls (Preserved floor 0 & Ancient floor 40, +/- Abyssal Echoes!) ---
        let has_preserved_desec = self.spec.has_method(CraftingMethod::Desecration);
        let has_ancient_desec = self.spec.has_method(CraftingMethod::AncientDesecration);
        if self.game == GameMode::Poe2
            && !pool.is_tablet
            && (has_preserved_desec || has_ancient_desec)
            && !state.has_desecrated()
        {
            let sin_necro = self.prices.get_or("omen_sinistral_necromancy", 0.0);
            let dex_necro = self.prices.get_or("omen_dextral_necromancy", 0.0);
            let echo_enabled = self.spec.has_method(CraftingMethod::OmenOfAbyssalEchoes);
            let echo_cost = self.prices.get_or("omen_of_abyssal_echoes", 0.0);

            let mut bone_tiers: Vec<(&str, f64, u32)> = Vec::new();
            if has_preserved_desec {
                let slot_key = preserved_bone_price_key(&pool.base.tags);
                let c = self
                    .prices
                    .get_or(slot_key, self.prices.get_or("abyssal_bone", 0.0));
                if c > 0.0 {
                    bone_tiers.push(("Desecrate", c, 0));
                }
            }
            if has_ancient_desec {
                let slot_key = ancient_bone_price_key(&pool.base.tags);
                let c = self
                    .prices
                    .get_or(slot_key, self.prices.get_or("ancient_bone", 0.0));
                if c > 0.0 {
                    bone_tiers.push(("Ancient Desecrate", c, ANCIENT_BONE_ILVL_FLOOR));
                }
            }

            // Special Path A1: Item holds an UNREVEALED Desecration Bone (`abyss_mark ∈ {3,4,5,6}`)!
            // Bone was already paid for earlier (e.g. held while slamming Greater Exaltation), so
            // revealing at the Well of Souls now costs 0 (plain) or `echo_cost` (+ Abyssal Echoes)!
            if state.has_unrevealed_bone() {
                let bone_side = state.unrevealed_bone_side().unwrap_or(AffixSide::Prefix);
                let bone_floor = if state.unrevealed_bone_is_ancient() {
                    ANCIENT_BONE_ILVL_FLOOR
                } else {
                    0
                };
                let mut cleared = state;
                cleared.abyss_mark = 0;
                match bone_side {
                    AffixSide::Prefix => cleared.open_p = (cleared.open_p + 1).min(3),
                    AffixSide::Suffix => cleared.open_s = (cleared.open_s + 1).min(3),
                }
                let cleared = cleared.canonicalize(
                    pool.goal.prefix_target_mask,
                    pool.goal.suffix_target_mask,
                    self.track_whittling,
                    self.track_homogenising,
                );
                let side_lbl = match bone_side {
                    AffixSide::Prefix => "Prefix",
                    AffixSide::Suffix => "Suffix",
                };
                let tier_lbl = if bone_floor > 0 {
                    "Ancient Bone"
                } else {
                    "Desecrated Bone"
                };
                let draws = pool.reveal_3_distribution_abstract_with_floor(
                    &cleared,
                    bone_side,
                    bone_floor,
                    self.track_whittling,
                    self.track_homogenising,
                );
                if !draws.is_empty() {
                    let mapped = self.map_reveal_draws(pool, cleared, draws);
                    let lbl = format!("Reveal Unrevealed {tier_lbl} ({side_lbl})");
                    actions.push(CraftAction {
                        name: lbl.clone(),
                        cost: 0.0,
                        kind: TransitionKind::ChoiceReveal(mapped.clone()),
                        is_reset: false,
                    });
                    if echo_enabled && echo_cost > 0.0 {
                        actions.push(CraftAction {
                            name: format!("{lbl} + Abyssal Echoes"),
                            cost: echo_cost,
                            kind: TransitionKind::ChoiceRevealWithReroll(mapped),
                            is_reset: false,
                        });
                    }
                }
            } else if state.abyss_mark != 0 {
                let mark_side = if state.abyss_mark == 1 {
                    AffixSide::Prefix
                } else {
                    AffixSide::Suffix
                };
                let mut cleared = state;
                cleared.abyss_mark = 0;
                match mark_side {
                    AffixSide::Prefix => cleared.open_p = (cleared.open_p + 1).min(3),
                    AffixSide::Suffix => cleared.open_s = (cleared.open_s + 1).min(3),
                }
                let cleared = cleared.canonicalize(
                    pool.goal.prefix_target_mask,
                    pool.goal.suffix_target_mask,
                    self.track_whittling,
                    self.track_homogenising,
                );
                let side_lbl = match mark_side {
                    AffixSide::Prefix => "Prefix",
                    AffixSide::Suffix => "Suffix",
                };
                for (desec_prefix, bone_cost, bone_floor) in &bone_tiers {
                    let eff_floor = (*bone_floor).max(ANCIENT_BONE_ILVL_FLOOR);
                    let draws = pool.reveal_3_distribution_abstract_with_floor(
                        &cleared,
                        mark_side,
                        eff_floor,
                        self.track_whittling,
                        self.track_homogenising,
                    );
                    if !draws.is_empty() {
                        let mapped = self.map_reveal_draws(pool, cleared, draws);
                        let lbl = format!("{desec_prefix} Mark of the Abyssal Lord ({side_lbl})");
                        actions.push(CraftAction {
                            name: lbl.clone(),
                            cost: *bone_cost,
                            kind: TransitionKind::ChoiceReveal(mapped.clone()),
                            is_reset: false,
                        });
                        if echo_enabled && echo_cost > 0.0 {
                            actions.push(CraftAction {
                                name: format!("{lbl} + Abyssal Echoes"),
                                cost: *bone_cost + echo_cost,
                                kind: TransitionKind::ChoiceRevealWithReroll(mapped),
                                is_reset: false,
                            });
                        }
                    }
                }
            } else {
            for (desec_prefix, bone_cost, bone_floor) in bone_tiers {
                for (side, open_side, other_open, necro_cost, side_label, necro_label) in [
                    (
                        AffixSide::Prefix,
                        open_p_cap,
                        open_s_cap,
                        sin_necro,
                        "Prefix",
                        "Sinistral Necromancy",
                    ),
                    (
                        AffixSide::Suffix,
                        open_s_cap,
                        open_p_cap,
                        dex_necro,
                        "Suffix",
                        "Dextral Necromancy",
                    ),
                ] {
                    if open_side == 0 {
                        continue;
                    }
                    let draws = pool.reveal_3_distribution_abstract_with_floor(
                        &state,
                        side,
                        bone_floor,
                        self.track_whittling,
                        self.track_homogenising,
                    );
                    if !draws.is_empty() {
                        let mapped = self.map_reveal_draws(pool, state, draws);
                        let base_c = if other_open == 0 {
                            bone_cost
                        } else {
                            bone_cost + necro_cost
                        };
                        let base_name = if other_open == 0 {
                            format!("{desec_prefix} {side_label} (Well of Souls)")
                        } else {
                            format!("{desec_prefix} {side_label} + {necro_label}")
                        };

                        actions.push(CraftAction {
                            name: base_name.clone(),
                            cost: base_c,
                            kind: TransitionKind::ChoiceReveal(mapped.clone()),
                            is_reset: false,
                        });

                        if echo_enabled && echo_cost > 0.0 {
                            actions.push(CraftAction {
                                name: format!("{base_name} + Abyssal Echoes"),
                                cost: base_c + echo_cost,
                                kind: TransitionKind::ChoiceRevealWithReroll(mapped),
                                is_reset: false,
                            });
                        }

                        // Delayed Unrevealed Bone Hold: apply bone NOW without unveiling so the
                        // crafter can Exalt / Greater Exaltation open slots first, then decide
                        // conditionally whether to spend Abyssal Echoes, reveal plain, or Hide/Abandon!
                        // Dominance guard: only useful when >= 1 OTHER open slot remains AND conditional
                        // payoff mechanics (Echoes / Greater Exaltation / Forgemarks) are enabled.
                        let side_has_missing_target = match side {
                            AffixSide::Prefix => {
                                (pool.goal.prefix_target_mask & !state.target_mask) != 0
                            }
                            AffixSide::Suffix => {
                                (pool.goal.suffix_target_mask & !state.target_mask) != 0
                            }
                        };
                        // Dominance proof: with single-mod Exalts, Exalting first and conditionally
                        // buying the Bone (+ Echoes) second strictly dominates holding an unrevealed
                        // bone (same mod pools, saves bone cost on bricks). Holding an unrevealed bone
                        // is strictly useful ONLY when `Omen of Greater Exaltation` is enabled (it
                        // reserves an affix slot on `side` before the 2-mod slam and lets the crafter
                        // inspect both slam hits before deciding whether to pay for Abyssal Echoes).
                        let allow_delayed_hold = bone_floor == 0
                            && (open_p_cap + open_s_cap) >= 2
                            && side_has_missing_target
                            && self.spec.has_method(CraftingMethod::GreaterExaltationOmen);
                        if allow_delayed_hold {
                            let mut held = state;
                            match side {
                                AffixSide::Prefix => {
                                    held.open_p = held.open_p.saturating_sub(1);
                                    held.abyss_mark = if bone_floor > 0 { 5 } else { 3 };
                                }
                                AffixSide::Suffix => {
                                    held.open_s = held.open_s.saturating_sub(1);
                                    held.abyss_mark = if bone_floor > 0 { 6 } else { 4 };
                                }
                            }
                            let held = held.canonicalize(
                                pool.goal.prefix_target_mask,
                                pool.goal.suffix_target_mask,
                                self.track_whittling,
                                self.track_homogenising,
                            );
                            let hold_name = if other_open == 0 {
                                format!("Hold Unrevealed {desec_prefix} {side_label}")
                            } else {
                                format!(
                                    "Hold Unrevealed {desec_prefix} {side_label} + {necro_label}"
                                )
                            };
                            actions.push(CraftAction {
                                name: hold_name,
                                cost: base_c,
                                kind: TransitionKind::Standard(vec![(held, 1.0)]),
                                is_reset: false,
                            });
                        }
                    }

                    // PoE2 Lich Desecration Omens (Weapon & Jewellery only):
                    // Omen of the Liege (Amanamu), Blackblooded (Kurgal), Sovereign (Ulaman)!
                    if self.spec.has_method(CraftingMethod::LichDesecrationOmens)
                        && is_weapon_or_jewellery(&pool.base.tags)
                    {
                        for (lich_tag, omen_key, omen_lbl) in [
                            ("amanamu", "omen_of_the_liege", "Omen of the Liege (Amanamu)"),
                            ("kurgal", "omen_of_the_blackblooded", "Omen of the Blackblooded (Kurgal)"),
                            ("ulaman", "omen_of_the_sovereign", "Omen of the Sovereign (Ulaman)"),
                        ] {
                            let l_cost = self.prices.get_or(omen_key, 0.0);
                            if l_cost <= 0.0 {
                                continue;
                            }
                            let l_draws = pool.reveal_3_distribution_filtered(
                                &state,
                                side,
                                bone_floor,
                                Some(lich_tag),
                                self.track_whittling,
                                self.track_homogenising,
                            );
                            if l_draws.is_empty() {
                                continue;
                            }
                            let mapped = self.map_reveal_draws(pool, state, l_draws);
                            let base_c = l_cost
                                + if other_open == 0 {
                                    bone_cost
                                } else {
                                    bone_cost + necro_cost
                                };
                            let base_name = if other_open == 0 {
                                format!("{desec_prefix} {side_label} + {omen_lbl}")
                            } else {
                                format!("{desec_prefix} {side_label} + {necro_label} + {omen_lbl}")
                            };
                            actions.push(CraftAction {
                                name: base_name.clone(),
                                cost: base_c,
                                kind: TransitionKind::ChoiceReveal(mapped.clone()),
                                is_reset: false,
                            });
                            if echo_enabled && echo_cost > 0.0 {
                                actions.push(CraftAction {
                                    name: format!("{base_name} + Abyssal Echoes"),
                                    cost: base_c + echo_cost,
                                    kind: TransitionKind::ChoiceRevealWithReroll(mapped),
                                    is_reset: false,
                                });
                            }
                        }
                    }
                }

                // PoE2 6-mod Rare Desecration: removes 1 random non-fractured modifier and adds a
                // Desecrated modifier on that SAME side (steerable with Sinistral/Dextral Necromancy)!
                if open_p_cap == 0 && open_s_cap == 0 {
                    let mut six_mod_variants: Vec<(Option<AffixSide>, String, f64)> = vec![(
                        None,
                        format!("{desec_prefix} 6-mod Swap (Well of Souls)"),
                        bone_cost,
                    )];
                    if sin_necro > 0.0 {
                        six_mod_variants.push((
                            Some(AffixSide::Prefix),
                            format!("{desec_prefix} 6-mod Prefix Swap + Sinistral Necromancy"),
                            bone_cost + sin_necro,
                        ));
                    }
                    if dex_necro > 0.0 {
                        six_mod_variants.push((
                            Some(AffixSide::Suffix),
                            format!("{desec_prefix} 6-mod Suffix Swap + Dextral Necromancy"),
                            bone_cost + dex_necro,
                        ));
                    }

                    for (rem_side, label, cost) in six_mod_variants {
                        let rem = self.removal_distribution(pool, state, rem_side, false);
                        if rem.is_empty() {
                            continue;
                        }
                        let mut merged_draws: HashMap<SmallVec<[CraftState; 3]>, f64> =
                            HashMap::new();
                        for (mid, p_rem) in &rem {
                            let freed_side = if mid.open_p > 0 {
                                AffixSide::Prefix
                            } else {
                                AffixSide::Suffix
                            };
                            let draws = pool.reveal_3_distribution_abstract_with_floor(
                                mid,
                                freed_side,
                                bone_floor,
                                self.track_whittling,
                                self.track_homogenising,
                            );
                            for (p_draw, offer) in self.map_reveal_draws(pool, *mid, draws) {
                                *merged_draws.entry(offer).or_insert(0.0) += p_rem * p_draw;
                            }
                        }
                        let combined_draws: Vec<(f64, SmallVec<[CraftState; 3]>)> =
                            merged_draws.into_iter().map(|(o, p)| (p, o)).collect();
                        if !combined_draws.is_empty() {
                            actions.push(CraftAction {
                                name: label.clone(),
                                cost,
                                kind: TransitionKind::ChoiceReveal(combined_draws.clone()),
                                is_reset: false,
                            });
                            // Abyssal Echoes rerolls only the 3 Well of Souls choices (not which mod
                            // was removed), so it is exact whenever the removed slot is deterministic.
                            if echo_enabled && echo_cost > 0.0 && rem.len() == 1 {
                                actions.push(CraftAction {
                                    name: format!("{label} + Abyssal Echoes"),
                                    cost: cost + echo_cost,
                                    kind: TransitionKind::ChoiceRevealWithReroll(combined_draws),
                                    is_reset: false,
                                });
                            }
                        }
                    }
                }
            }
            }
        }

        // --- 5b. PoE1 Veiled Orb ---
        if self.game == GameMode::Poe1
            && self.spec.has_method(CraftingMethod::Poe1VeiledOrb)
            && !state.has_desecrated()
        {
            let veiled_cost = self.prices.get_or("veiled_orb", 0.0);
            if veiled_cost > 0.0 {
                if state.open_p > 0 && (state.locks & LOCK_PREFIXES) == 0 {
                    let draws = pool.reveal_3_distribution_abstract(
                        &state,
                        AffixSide::Prefix,
                        false,
                        false,
                    );
                    if !draws.is_empty() {
                        actions.push(CraftAction {
                            name: "Veiled Orb (Unveil Prefix)".to_string(),
                            cost: veiled_cost,
                            kind: TransitionKind::ChoiceReveal(
                                self.map_reveal_draws(pool, state, draws),
                            ),
                            is_reset: false,
                        });
                    }
                }
                if state.open_s > 0 && (state.locks & LOCK_SUFFIXES) == 0 {
                    let draws = pool.reveal_3_distribution_abstract(
                        &state,
                        AffixSide::Suffix,
                        false,
                        false,
                    );
                    if !draws.is_empty() {
                        actions.push(CraftAction {
                            name: "Veiled Orb (Unveil Suffix)".to_string(),
                            cost: veiled_cost,
                            kind: TransitionKind::ChoiceReveal(
                                self.map_reveal_draws(pool, state, draws),
                            ),
                            is_reset: false,
                        });
                    }
                }
            }
        }

        // --- 6. Essences on Rare Items ---
        // - PoE2 Perfect/Corrupted Essences: ALWAYS remove 1 random non-fractured modifier first,
        //   then add the guaranteed Essence modifier! Steerable via Omen of Sinistral/Dextral Crystallisation.
        // - PoE2 Lesser/Normal/Greater Essences: CANNOT be used on Rare items (Magic -> Rare only!).
        // - PoE1 Essences: wipe unlocked mods and roll guaranteed mod + 3 random mods.
        if !pool.is_tablet
            && self.spec.has_method(CraftingMethod::Essence)
            && !state.has_unrevealed_bone()
        {
            let has_cryst = self.game == GameMode::Poe2
                && self.spec.has_method(CraftingMethod::CrystallisationOmens);
            let sin_cryst = self.prices.get_or("omen_sinistral_crystallisation", 0.0);
            let dex_cryst = self.prices.get_or("omen_dextral_crystallisation", 0.0);

            for ess in &self.essences {
                let ess_cost = self.prices.get_or(&ess.price_key, 0.0);
                if ess_cost <= 0.0 {
                    continue;
                }

                match ess.behavior {
                    EssenceBehavior::Poe2MagicUpgrade => {
                        // Illegal on Rare items in PoE2!
                        continue;
                    }
                    EssenceBehavior::Poe2PerfectSwap => {
                        // PoE2 0.5+/1.0 rule: Essences apply a Crafted Modifier, and items can hold
                        // at most ONE Crafted Modifier at a time (blocked if already crafted!).
                        if state.has_crafted() {
                            continue;
                        }
                        // Cannot apply if item already has this target mod group (either hit OR wrong-tier blocked!).
                        if let Some(t_idx) = ess.target_index
                            && ((state.target_mask | state.blocked_target_mask) & (1 << t_idx)) != 0
                        {
                            continue;
                        }
                        if state.total_mods() == 0 {
                            continue;
                        }
                        let side_open = match ess.side {
                            AffixSide::Prefix => open_p_cap > 0,
                            AffixSide::Suffix => open_s_cap > 0,
                        };
                        let outcome = match ess.target_index {
                            Some(i) => RollOutcome::Target(i),
                            None => RollOutcome::Junk {
                                side: ess.side,
                                is_low_ilvl: false,
                                tag_mask: if self.track_homogenising { ess.tag_mask } else { 0 },
                            },
                        };

                        // Build removal-side variants:
                        // 1. Bare Perfect Essence: if target side is open, removes ANY non-fractured mod uniformly;
                        //    if target side is full (3/3), must remove a mod on that side so the new mod fits.
                        let mut variants: Vec<(Option<AffixSide>, String, f64)> = Vec::new();
                        let bare_side = if side_open { None } else { Some(ess.side) };
                        variants.push((bare_side, String::new(), 0.0));

                        // 2. Omen of Sinistral Crystallisation (remove Prefix only)
                        //    Legal if target side is Prefix OR target side has an open slot!
                        if has_cryst
                            && sin_cryst > 0.0
                            && state.filled_p() > 0
                            && (ess.side == AffixSide::Prefix || side_open)
                        {
                            variants.push((
                                Some(AffixSide::Prefix),
                                " + Sinistral Crystallisation".into(),
                                sin_cryst,
                            ));
                        }

                        // 3. Omen of Dextral Crystallisation (remove Suffix only)
                        //    Legal if target side is Suffix OR target side has an open slot!
                        if has_cryst
                            && dex_cryst > 0.0
                            && state.filled_s() > 0
                            && (ess.side == AffixSide::Suffix || side_open)
                        {
                            variants.push((
                                Some(AffixSide::Suffix),
                                " + Dextral Crystallisation".into(),
                                dex_cryst,
                            ));
                        }

                        for (rem_side, suffix, omen_cost) in variants {
                            let rem = self.removal_distribution(pool, state, rem_side, false);
                            if rem.is_empty() {
                                continue;
                            }
                            let trans: Vec<(CraftState, f64)> = rem
                                .into_iter()
                                .map(|(mid, p)| (self.apply_crafted_outcome(pool, mid, outcome), p))
                                .collect();
                            actions.push(CraftAction {
                                name: format!("{}{suffix}", ess.name),
                                cost: ess_cost + omen_cost,
                                kind: TransitionKind::Standard(normalize_transitions(trans)),
                                is_reset: false,
                            });
                        }
                    }
                    EssenceBehavior::Poe1Reroll => {
                        let wiped = self.wipe_unlocked(pool, state, true);
                        let has_open = match ess.side {
                            AffixSide::Prefix => wiped.open_p > 0,
                            AffixSide::Suffix => wiped.open_s > 0,
                        };
                        if has_open {
                            let outcome = match ess.target_index {
                                Some(i) => RollOutcome::Target(i),
                                None => RollOutcome::Junk {
                                    side: ess.side,
                                    is_low_ilvl: false,
                                    tag_mask: 0,
                                },
                            };
                            let seeded = self.apply_roll_outcome(pool, wiped, outcome);
                            if let Some(trans) = self.roll_n_random_mods(pool, seeded, 3) {
                                actions.push(CraftAction {
                                    name: format!("{} (PoE1 Reroll)", ess.name),
                                    cost: ess_cost,
                                    kind: TransitionKind::Standard(trans),
                                    is_reset: false,
                                });
                            }
                        }
                    }
                }
            }
        }

        // --- 6b. PoE2 Essence of the Abyss (Mark of the Abyssal Lord) & Essence of the Breach ---
        if self.game == GameMode::Poe2 && !pool.is_tablet && state.total_mods() > 0 {
            let has_cryst = self.spec.has_method(CraftingMethod::CrystallisationOmens);
            let sin_cryst = self.prices.get_or("omen_sinistral_crystallisation", 0.0);
            let dex_cryst = self.prices.get_or("omen_dextral_crystallisation", 0.0);

            // Essence of the Abyss: removes 1 non-fractured mod (steerable via Crystallisation Omens)
            // and inserts `Mark of the Abyssal Lord` on Prefix or Suffix; next Desecration deterministically
            // replaces the Mark without needing an Omen of Light! Blocked if item already has Desecrated/Mark.
            if self.spec.has_method(CraftingMethod::EssenceOfTheAbyss)
                && !state.has_desecrated()
                && state.abyss_mark == 0
                && !state.has_unrevealed_marks()
            {
                let ab_cost = self.prices.get_or(
                    "essence_of_the_abyss",
                    self.prices.get_or("Essence of the Abyss", 0.0),
                );
                if ab_cost > 0.0 {
                    let mut ab_variants: Vec<(Option<AffixSide>, String, f64)> =
                        vec![(None, String::new(), 0.0)];
                    if has_cryst && sin_cryst > 0.0 && state.filled_p() > 0 {
                        ab_variants.push((
                            Some(AffixSide::Prefix),
                            " + Sinistral Crystallisation".into(),
                            sin_cryst,
                        ));
                    }
                    if has_cryst && dex_cryst > 0.0 && state.filled_s() > 0 {
                        ab_variants.push((
                            Some(AffixSide::Suffix),
                            " + Dextral Crystallisation".into(),
                            dex_cryst,
                        ));
                    }
                    for (rem_side, suffix, omen_cost) in ab_variants {
                        let rem = self.removal_distribution(pool, state, rem_side, false);
                        if rem.is_empty() {
                            continue;
                        }
                        let mut trans: Vec<(CraftState, f64)> = Vec::new();
                        for (mid, p) in rem {
                            let mp = mid.open_p_for_rare_cap(pool.max_prefixes) > 0;
                            let ms = mid.open_s_for_rare_cap(pool.max_suffixes) > 0;
                            let choices: &[(u8, f64)] = match (mp, ms) {
                                (true, true) => &[(1, 0.5), (2, 0.5)],
                                (true, false) => &[(1, 1.0)],
                                (false, true) => &[(2, 1.0)],
                                (false, false) => &[],
                            };
                            for &(mflag, sp) in choices {
                                let mut ns = mid;
                                ns.abyss_mark = mflag;
                                if mflag == 1 {
                                    ns.open_p = ns.open_p.saturating_sub(1);
                                } else {
                                    ns.open_s = ns.open_s.saturating_sub(1);
                                }
                                let ns = ns.canonicalize(
                                    pool.goal.prefix_target_mask,
                                    pool.goal.suffix_target_mask,
                                    self.track_whittling,
                                    self.track_homogenising,
                                );
                                trans.push((ns, p * sp));
                            }
                        }
                        if !trans.is_empty() {
                            actions.push(CraftAction {
                                name: format!("Essence of the Abyss{suffix}"),
                                cost: ab_cost + omen_cost,
                                kind: TransitionKind::Standard(normalize_transitions(trans)),
                                is_reset: false,
                            });
                        }
                    }
                }
            }

            // Essence of the Breach: removes 1 non-fractured mod (steerable via Crystallisation Omens)
            // and adds a guaranteed FRACTURED Crafted modifier (`+20% Maximum Quality` prefix).
            if self.spec.has_method(CraftingMethod::EssenceOfTheBreach)
                && !state.has_any_fractured()
                && !state.has_crafted()
                && !state.has_unrevealed_marks()
            {
                let br_cost = self.prices.get_or(
                    "essence_of_the_breach",
                    self.prices.get_or("Essence of the Breach", 0.0),
                );
                if br_cost > 0.0 {
                    let breach_target = pool
                        .goal
                        .targets
                        .iter()
                        .position(|t| t.group == "LocalMaximumQuality")
                        .map(|i| i as u8);
                    let mut br_variants: Vec<(Option<AffixSide>, String, f64)> = Vec::new();
                    let bare_side = if open_p_cap > 0 {
                        None
                    } else {
                        Some(AffixSide::Prefix)
                    };
                    br_variants.push((bare_side, String::new(), 0.0));
                    if has_cryst && sin_cryst > 0.0 && state.filled_p() > 0 {
                        br_variants.push((
                            Some(AffixSide::Prefix),
                            " + Sinistral Crystallisation".into(),
                            sin_cryst,
                        ));
                    }
                    if has_cryst && dex_cryst > 0.0 && state.filled_s() > 0 && open_p_cap > 0 {
                        br_variants.push((
                            Some(AffixSide::Suffix),
                            " + Dextral Crystallisation".into(),
                            dex_cryst,
                        ));
                    }
                    for (rem_side, suffix, omen_cost) in br_variants {
                        let rem = self.removal_distribution(pool, state, rem_side, false);
                        if rem.is_empty() {
                            continue;
                        }
                        let trans: Vec<(CraftState, f64)> = rem
                            .into_iter()
                            .map(|(mid, p)| {
                                let out = match breach_target {
                                    Some(i) => RollOutcome::Target(i),
                                    None => RollOutcome::Junk {
                                        side: AffixSide::Prefix,
                                        is_low_ilvl: false,
                                        tag_mask: 0,
                                    },
                                };
                                let mut ns = self.apply_crafted_outcome(pool, mid, out);
                                match breach_target {
                                    Some(i) => ns.fractured.mark_target(i),
                                    None => ns.fractured.junk_p = ns.fractured.junk_p.saturating_add(1),
                                }
                                (ns, p)
                            })
                            .collect();
                        actions.push(CraftAction {
                            name: format!("Essence of the Breach{suffix}"),
                            cost: br_cost + omen_cost,
                            kind: TransitionKind::Standard(normalize_transitions(trans)),
                            is_reset: false,
                        });
                    }
                }
            }
        }

        // --- 7. PoE1 Metamods & Scour ---
        if self.game == GameMode::Poe1 && self.spec.has_method(CraftingMethod::Poe1Metamods) {
            let meta_cost = self.prices.get_or("metamod_lock", 2.0);
            if (state.locks & LOCK_PREFIXES) == 0 && state.open_s > 0 && state.filled_p() > 0 {
                let mut next = state;
                next.locks |= LOCK_PREFIXES;
                next.open_s -= 1;
                actions.push(CraftAction {
                    name: "Bench: Prefixes Cannot Be Changed".to_string(),
                    cost: meta_cost,
                    kind: TransitionKind::Standard(vec![(next, 1.0)]),
                    is_reset: false,
                });
            }
            if (state.locks & LOCK_SUFFIXES) == 0 && state.open_p > 0 && state.filled_s() > 0 {
                let mut next = state;
                next.locks |= LOCK_SUFFIXES;
                next.open_p -= 1;
                actions.push(CraftAction {
                    name: "Bench: Suffixes Cannot Be Changed".to_string(),
                    cost: meta_cost,
                    kind: TransitionKind::Standard(vec![(next, 1.0)]),
                    is_reset: false,
                });
            }
        }

        if self.game == GameMode::Poe1 && self.spec.has_method(CraftingMethod::Poe1Scour) {
            let scour_cost = self.prices.get_or("orb_of_scouring", 0.005);
            let wiped = self.wipe_unlocked(pool, state, false);
            if wiped != state {
                actions.push(CraftAction {
                    name: "Orb of Scouring".to_string(),
                    cost: scour_cost,
                    kind: TransitionKind::Standard(vec![(wiped, 1.0)]),
                    is_reset: false,
                });
            }
        }

        actions
    }

    /// Push PoE2 Recombinator actions (combining current clean 1-mod target item with a bought donor base).
    /// On failure, BOTH items are destroyed -> pay `restart_cost` (bundled into cost) and land on `restart_state`.
    fn push_recombinator_actions(
        &self,
        pool: &ModPool,
        state: CraftState,
        actions: &mut Vec<CraftAction>,
    ) {
        let cur_t = state.target_mask.trailing_zeros() as usize;
        let fee = self.prices.get_or("recombinator_fee", 0.05);
        let omen_enabled = self.spec.has_method(CraftingMethod::OmenOfRecombination);
        let omen_cost = self.prices.get_or("omen_of_recombination", 0.0);

        for d in &self.donors {
            if d.target_index == cur_t {
                continue;
            }
            let base_p = d
                .base_success_prob_override
                .unwrap_or_else(|| pool.estimate_recombinator_prob(cur_t, d.target_index));

            // Resulting CLEAN 2-mod item carrying ONLY (cur_t, donor.target_index) —
            // all unselected junk mods are stripped by the PoE2 Recombinator!
            // Magic if 1P+1S, Rare if 2P or 2S!
            let clean_a = self.apply_roll_outcome(
                pool,
                CraftState::empty_rare(),
                RollOutcome::Target(cur_t as u8),
            );
            let mut merged = self.apply_roll_outcome(
                pool,
                clean_a,
                RollOutcome::Target(d.target_index as u8),
            );
            merged.rarity = if merged.filled_p() <= 1 && merged.filled_s() <= 1 {
                ItemRarity::Magic
            } else {
                ItemRarity::Rare
            };

            // 1. Standard Recombinator
            let fail_p = 1.0 - base_p;
            let total_cost = d.cost + fee + fail_p * self.restart_cost;
            actions.push(CraftAction {
                name: format!("Recombine w/ {}", d.name),
                cost: total_cost,
                kind: TransitionKind::Standard(normalize_transitions(vec![
                    (merged, base_p),
                    (self.restart_state, fail_p),
                ])),
                is_reset: false,
            });

            // 2. Recombinator + Omen of Recombination (Lucky roll: 1 - (1 - p)^2!)
            if omen_enabled && omen_cost > 0.0 {
                let lucky_p = 1.0 - (1.0 - base_p).powi(2);
                let lucky_fail = 1.0 - lucky_p;
                let lucky_cost = d.cost + fee + omen_cost + lucky_fail * self.restart_cost;
                actions.push(CraftAction {
                    name: format!("Recombine w/ {} + Omen of Recomb", d.name),
                    cost: lucky_cost,
                    kind: TransitionKind::Standard(normalize_transitions(vec![
                        (merged, lucky_p),
                        (self.restart_state, lucky_fail),
                    ])),
                    is_reset: false,
                });
            }
        }
    }

    fn build_exalt_transitions(
        &self,
        pool: &ModPool,
        state: CraftState,
        allowed_side: Option<AffixSide>,
        orb_floor: u32,
        homog_tags: Option<u8>,
    ) -> Option<Vec<(CraftState, f64)>> {
        let dist = pool.roll_distribution_abstract(
            &state,
            allowed_side,
            orb_floor,
            homog_tags,
            self.track_whittling,
            self.track_homogenising,
        );
        if dist.is_empty() {
            return None;
        }
        let raw: Vec<(CraftState, f64)> = dist
            .into_iter()
            .map(|(out, p)| (self.apply_roll_outcome(pool, state, out), p))
            .collect();
        Some(normalize_transitions(raw))
    }

    /// Exact 2-mod Exalt transitions for PoE2 `Omen of Greater Exaltation`
    /// (when `homog_tags` is `Some`, BOTH rolls check against the pre-slam baseline tags!).
    fn build_catalysed_exalt_transitions(
        &self,
        pool: &ModPool,
        state: CraftState,
        side: Option<AffixSide>,
        orb_floor: u32,
        cat_tags: &[&str],
        weight_mult: f64,
    ) -> Option<Vec<(CraftState, f64)>> {
        let dist = pool.roll_distribution_catalysed(
            &state,
            side,
            orb_floor,
            cat_tags,
            weight_mult,
            self.track_whittling,
            self.track_homogenising,
        );
        if dist.is_empty() {
            return None;
        }
        let raw: Vec<(CraftState, f64)> = dist
            .into_iter()
            .map(|(o, p)| (self.apply_roll_outcome(pool, state, o), p))
            .collect();
        Some(normalize_transitions(raw))
    }

    fn build_double_catalysed_exalt_transitions(
        &self,
        pool: &ModPool,
        state: CraftState,
        side: Option<AffixSide>,
        orb_floor: u32,
        cat_tags: &[&str],
        weight_mult: f64,
    ) -> Option<Vec<(CraftState, f64)>> {
        let first = self.build_catalysed_exalt_transitions(
            pool,
            state,
            side,
            orb_floor,
            cat_tags,
            weight_mult,
        )?;
        let mut combined: HashMap<CraftState, f64> = HashMap::new();
        for (mid, p1) in first {
            if let Some(second) = self.build_catalysed_exalt_transitions(
                pool,
                mid,
                side,
                orb_floor,
                cat_tags,
                weight_mult,
            ) {
                for (fin, p2) in second {
                    *combined.entry(fin).or_insert(0.0) += p1 * p2;
                }
            } else {
                *combined.entry(mid).or_insert(0.0) += p1;
            }
        }
        if combined.is_empty() {
            None
        } else {
            Some(normalize_transitions(combined.into_iter().collect()))
        }
    }

    fn build_double_exalt_transitions(
        &self,
        pool: &ModPool,
        state: CraftState,
        orb_floor: u32,
        homog_tags: Option<u8>,
    ) -> Option<Vec<(CraftState, f64)>> {
        let first = self.build_exalt_transitions(pool, state, None, orb_floor, homog_tags)?;
        let mut combined: HashMap<CraftState, f64> = HashMap::new();
        for (mid, p1) in first {
            if let Some(second) =
                self.build_exalt_transitions(pool, mid, None, orb_floor, homog_tags)
            {
                for (fin, p2) in second {
                    *combined.entry(fin).or_insert(0.0) += p1 * p2;
                }
            } else {
                *combined.entry(mid).or_insert(0.0) += p1;
            }
        }
        if combined.is_empty() {
            None
        } else {
            Some(normalize_transitions(combined.into_iter().collect()))
        }
    }

    /// Roll `n_p` prefixes followed by `n_s` suffixes (for `Omen of Sinistral/Dextral Alchemy`).
    fn roll_sided_mods(
        &self,
        pool: &ModPool,
        start: CraftState,
        n_p: usize,
        n_s: usize,
    ) -> Option<Vec<(CraftState, f64)>> {
        let mut cur: HashMap<CraftState, f64> = HashMap::new();
        cur.insert(start, 1.0);
        for side in std::iter::repeat_n(AffixSide::Prefix, n_p)
            .chain(std::iter::repeat_n(AffixSide::Suffix, n_s))
        {
            let mut next_map: HashMap<CraftState, f64> = HashMap::new();
            for (st, prob) in cur {
                let dist = pool.roll_distribution_abstract(
                    &st,
                    Some(side),
                    0,
                    None,
                    self.track_whittling,
                    self.track_homogenising,
                );
                if dist.is_empty() {
                    *next_map.entry(st).or_insert(0.0) += prob;
                } else {
                    for (out, p) in dist {
                        let ns = self.apply_roll_outcome(pool, st, out);
                        *next_map.entry(ns).or_insert(0.0) += prob * p;
                    }
                }
            }
            cur = next_map;
        }
        if cur.is_empty() {
            None
        } else {
            Some(normalize_transitions(cur.into_iter().collect()))
        }
    }

    fn build_poe2_chaos_transitions(
        &self,
        pool: &ModPool,
        state: CraftState,
        remove_side: Option<AffixSide>,
        whittle_lowest: bool,
        orb_floor: u32,
    ) -> Option<Vec<(CraftState, f64)>> {
        let rem_dist = self.removal_distribution(pool, state, remove_side, whittle_lowest);
        if rem_dist.is_empty() {
            return None;
        }
        let mut combined: HashMap<CraftState, f64> = HashMap::new();
        for (mid_state, p_rem) in rem_dist {
            let add_dist = pool.roll_distribution_abstract(
                &mid_state,
                None,
                orb_floor,
                None,
                self.track_whittling,
                self.track_homogenising,
            );
            for (out, p_add) in add_dist {
                let next = self.apply_roll_outcome(pool, mid_state, out);
                *combined.entry(next).or_insert(0.0) += p_rem * p_add;
            }
        }
        if combined.is_empty() {
            return None;
        }
        Some(normalize_transitions(combined.into_iter().collect()))
    }

    fn build_fracture_transitions(
        &self,
        pool: &ModPool,
        state: CraftState,
    ) -> Option<Vec<(CraftState, f64)>> {
        // PoE2 1.0.0: Desecrated modifiers and unrevealed Forgemarks/Bloodmarks CANNOT be fractured!
        // Crafted (Essence/Alloy) modifiers CAN be fractured, and retain their crafted slot permanently!
        let exclude_special = self.game == GameMode::Poe2;
        let mut choices: Vec<(CraftState, f64)> = Vec::new();
        for (i, _) in pool.goal.targets.iter().enumerate() {
            if (state.target_mask & (1 << i)) != 0 {
                if exclude_special && state.desecrated == DesecratedSlot::Target(i as u8) {
                    continue;
                }
                let mut next = state;
                next.fractured.mark_target(i as u8);
                choices.push((next, 1.0));
            }
        }
        let non_frac_jp = if exclude_special {
            let des_p = match state.desecrated {
                DesecratedSlot::JunkPrefix { .. } => 1,
                DesecratedSlot::BlockedTarget { idx, .. }
                    if pool.goal.targets[idx as usize].side == AffixSide::Prefix =>
                {
                    1
                }
                _ => 0,
            };
            des_p + state.forgemark_p
        } else {
            0
        };
        let jp = state
            .junk_p_total(pool.goal.prefix_target_mask)
            .saturating_sub(non_frac_jp);
        let mut frac_blocked_p = 0u8;
        for (i, t) in pool.goal.targets.iter().enumerate() {
            if t.side == AffixSide::Prefix && (state.blocked_target_mask & (1 << i)) != 0 {
                if exclude_special
                    && matches!(state.desecrated, DesecratedSlot::BlockedTarget { idx, .. } if idx == i as u8)
                {
                    continue;
                }
                let mut next = state;
                next.fractured.mark_blocked_target(i as u8, AffixSide::Prefix);
                let next = next.canonicalize(
                    pool.goal.prefix_target_mask,
                    pool.goal.suffix_target_mask,
                    self.track_whittling,
                    self.track_homogenising,
                );
                choices.push((next, 1.0));
                frac_blocked_p += 1;
            }
        }
        let plain_jp = jp.saturating_sub(frac_blocked_p);
        if plain_jp > 0 {
            let mut next = state;
            next.fractured.junk_p = next.fractured.junk_p.saturating_add(1);
            let next = next.canonicalize(
                pool.goal.prefix_target_mask,
                pool.goal.suffix_target_mask,
                self.track_whittling,
                self.track_homogenising,
            );
            choices.push((next, plain_jp as f64));
        }
        let non_frac_js = if exclude_special {
            let des_s = match state.desecrated {
                DesecratedSlot::JunkSuffix { .. } => 1,
                DesecratedSlot::BlockedTarget { idx, .. }
                    if pool.goal.targets[idx as usize].side == AffixSide::Suffix =>
                {
                    1
                }
                _ => 0,
            };
            des_s + state.forgemark_s + u8::from(state.has_bloodmark)
        } else {
            0
        };
        let js = state
            .junk_s_total(pool.goal.suffix_target_mask)
            .saturating_sub(non_frac_js);
        let mut frac_blocked_s = 0u8;
        for (i, t) in pool.goal.targets.iter().enumerate() {
            if t.side == AffixSide::Suffix && (state.blocked_target_mask & (1 << i)) != 0 {
                if exclude_special
                    && matches!(state.desecrated, DesecratedSlot::BlockedTarget { idx, .. } if idx == i as u8)
                {
                    continue;
                }
                let mut next = state;
                next.fractured.mark_blocked_target(i as u8, AffixSide::Suffix);
                let next = next.canonicalize(
                    pool.goal.prefix_target_mask,
                    pool.goal.suffix_target_mask,
                    self.track_whittling,
                    self.track_homogenising,
                );
                choices.push((next, 1.0));
                frac_blocked_s += 1;
            }
        }
        let plain_js = js.saturating_sub(frac_blocked_s);
        if plain_js > 0 {
            let mut next = state;
            next.fractured.junk_s = next.fractured.junk_s.saturating_add(1);
            let next = next.canonicalize(
                pool.goal.prefix_target_mask,
                pool.goal.suffix_target_mask,
                self.track_whittling,
                self.track_homogenising,
            );
            choices.push((next, plain_js as f64));
        }
        if choices.is_empty() {
            None
        } else {
            Some(normalize_transitions(choices))
        }
    }

    /// PoE2 1.0.0c Upgrading Forgemarks (Sanguar Resin / Thread / Oil + Varric's Reforging Bench):
    /// Upgrades a blocked sub-target modifier by +1 tier (permanently fracturing it).
    #[inline(never)]
    fn append_sanguar_upgrade_actions(
        &self,
        pool: &ModPool,
        state: CraftState,
        missing_bloodforged_req: bool,
        actions: &mut Vec<CraftAction>,
    ) {
        if !self.spec.has_method(CraftingMethod::UpgradingForgemark)
            || state.has_any_fractured()
            || state.has_unrevealed_marks()
            || missing_bloodforged_req
            || state.blocked_target_mask == 0
        {
            return;
        }
        let (slabel, skey) = sanguar_for_base(&pool.base.tags);
        let scost = self.prices.get_or(skey, 0.0);
        if scost <= 0.0 {
            return;
        }
        for (i, t) in pool.goal.targets.iter().enumerate() {
            if (state.blocked_target_mask & (1 << i)) == 0 || pool.ilvl < t.lowest_satisfying_ilvl {
                continue;
            }
            let mut one_below_w = 0.0f64;
            let mut all_sub_w = 0.0f64;
            for fam in &pool.regular_families {
                if fam.target_index == Some(i) {
                    for m in &fam.mods {
                        if m.weight > 0
                            && !m.is_essence_only
                            && m.required_level <= pool.ilvl
                            && m.tier > t.tier_max
                        {
                            all_sub_w += m.weight as f64;
                            if m.tier == t.tier_max + 1 {
                                one_below_w += m.weight as f64;
                            }
                        }
                    }
                }
            }
            if all_sub_w <= 0.0 || one_below_w <= 0.0 {
                continue;
            }
            let p_hit = (one_below_w / all_sub_w).clamp(0.0, 1.0);
            let p_miss = (1.0 - p_hit).max(0.0);

            let mut hit_state = state;
            hit_state.blocked_target_mask &= !(1 << i);
            hit_state.target_mask |= 1 << i;
            hit_state.fractured.mark_target(i as u8);
            if matches!(hit_state.desecrated, DesecratedSlot::BlockedTarget { idx, .. } if idx == i as u8) {
                hit_state.desecrated = DesecratedSlot::None;
            }
            if matches!(hit_state.crafted, CraftedSlot::BlockedTarget { idx, .. } if idx == i as u8) {
                hit_state.crafted = CraftedSlot::None;
            }
            let hit_state = hit_state.canonicalize(
                pool.goal.prefix_target_mask,
                pool.goal.suffix_target_mask,
                self.track_whittling,
                self.track_homogenising,
            );

            let mut trans = vec![(hit_state, p_hit)];
            if p_miss > 1e-12 {
                let mut miss_state = state;
                miss_state.fractured.mark_blocked_target(i as u8, t.side);
                if matches!(miss_state.desecrated, DesecratedSlot::BlockedTarget { idx, .. } if idx == i as u8) {
                    miss_state.desecrated = DesecratedSlot::None;
                }
                let miss_state = miss_state.canonicalize(
                    pool.goal.prefix_target_mask,
                    pool.goal.suffix_target_mask,
                    self.track_whittling,
                    self.track_homogenising,
                );
                trans.push((miss_state, p_miss));
            }

            actions.push(CraftAction {
                name: format!("{slabel} + Reforge Upgrade ({})", t.group),
                cost: scost,
                kind: TransitionKind::Standard(normalize_transitions(trans)),
                is_reset: false,
            });
        }
    }

    /// Resolve ALL unrevealed Forgemarks + Bloodmark simultaneously at Varric's Reforging Bench,
    /// converting every mark into a permanently Fractured modifier!
    fn build_reforging_bench_transitions(
        &self,
        pool: &ModPool,
        state: CraftState,
    ) -> Option<Vec<(CraftState, f64)>> {
        let fmark_p = state.forgemark_p;
        let fmark_s = state.forgemark_s;
        let has_bmark = state.has_bloodmark;
        let floor = match state.mark_tier {
            3 => PERFECT_ORB_ILVL_FLOOR,
            2 => GREATER_ORB_ILVL_FLOOR,
            _ => 0,
        };

        // Free up the marked slots and clear the unrevealed mark flags before rolling replacements.
        let mut base = state;
        base.open_p += fmark_p;
        base.open_s += fmark_s + u8::from(has_bmark);
        base.forgemark_p = 0;
        base.forgemark_s = 0;
        base.mark_tier = 0;
        base.has_bloodmark = false;
        base = base.canonicalize(
            pool.goal.prefix_target_mask,
            pool.goal.suffix_target_mask,
            self.track_whittling,
            self.track_homogenising,
        );

        let mut current: HashMap<CraftState, f64> = HashMap::new();
        current.insert(base, 1.0);

        // 1. Resolve Prefix Forgemarks -> Fractured Prefixes (regular pool with Forgemark floor)
        for _ in 0..fmark_p {
            let mut next_map: HashMap<CraftState, f64> = HashMap::new();
            for (st, prob) in current {
                let dist = pool.roll_distribution_with_slots(
                    &st,
                    st.open_p,
                    0,
                    Some(AffixSide::Prefix),
                    floor,
                    None,
                    self.track_whittling,
                    self.track_homogenising,
                );
                if dist.is_empty() {
                    *next_map.entry(st).or_insert(0.0) += prob;
                } else {
                    for (out, p) in dist {
                        let mut ns = self.apply_roll_outcome(pool, st, out);
                        match out {
                            RollOutcome::Target(i) => ns.fractured.mark_target(i),
                            RollOutcome::BlockedTarget { idx, .. } => {
                                ns.fractured.mark_blocked_target(idx, AffixSide::Prefix);
                            }
                            RollOutcome::Junk { .. } => {
                                ns.fractured.junk_p = ns.fractured.junk_p.saturating_add(1);
                            }
                        }
                        let ns = ns.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        *next_map.entry(ns).or_insert(0.0) += prob * p;
                    }
                }
            }
            current = next_map;
        }

        // 2. Resolve Suffix Forgemarks -> Fractured Suffixes (regular pool with Forgemark floor)
        for _ in 0..fmark_s {
            let mut next_map: HashMap<CraftState, f64> = HashMap::new();
            for (st, prob) in current {
                let dist = pool.roll_distribution_with_slots(
                    &st,
                    0,
                    st.open_s,
                    Some(AffixSide::Suffix),
                    floor,
                    None,
                    self.track_whittling,
                    self.track_homogenising,
                );
                if dist.is_empty() {
                    *next_map.entry(st).or_insert(0.0) += prob;
                } else {
                    for (out, p) in dist {
                        let mut ns = self.apply_roll_outcome(pool, st, out);
                        match out {
                            RollOutcome::Target(i) => ns.fractured.mark_target(i),
                            RollOutcome::BlockedTarget { idx, .. } => {
                                ns.fractured.mark_blocked_target(idx, AffixSide::Suffix);
                            }
                            RollOutcome::Junk { .. } => {
                                ns.fractured.junk_s = ns.fractured.junk_s.saturating_add(1);
                            }
                        }
                        let ns = ns.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        *next_map.entry(ns).or_insert(0.0) += prob * p;
                    }
                }
            }
            current = next_map;
        }

        // 3. Resolve Bloodmark -> Fractured Bloodforged Suffix (exclusive Bloodforged pool, lvl 65+)
        if has_bmark {
            let mut next_map: HashMap<CraftState, f64> = HashMap::new();
            for (st, prob) in current {
                let dist = pool.bloodforged_suffix_distribution(
                    &st,
                    self.track_whittling,
                    self.track_homogenising,
                );
                if dist.is_empty() {
                    *next_map.entry(st).or_insert(0.0) += prob;
                } else {
                    for (out, p) in dist {
                        let mut ns = self.apply_roll_outcome(pool, st, out);
                        match out {
                            RollOutcome::Target(i) => ns.fractured.mark_target(i),
                            RollOutcome::BlockedTarget { idx, .. } => {
                                ns.fractured.mark_blocked_target(idx, AffixSide::Suffix);
                            }
                            RollOutcome::Junk { .. } => {
                                ns.fractured.junk_s = ns.fractured.junk_s.saturating_add(1);
                            }
                        }
                        let ns = ns.canonicalize(
                            pool.goal.prefix_target_mask,
                            pool.goal.suffix_target_mask,
                            self.track_whittling,
                            self.track_homogenising,
                        );
                        *next_map.entry(ns).or_insert(0.0) += prob * p;
                    }
                }
            }
            current = next_map;
        }

        if current.is_empty() {
            None
        } else {
            Some(normalize_transitions(current.into_iter().collect()))
        }
    }

    /// PoE2 1.0.0 Elemental Resistance Fluxes (Blazing / Chilling / Crackling / Void Flux):
    /// transforms 1 random eligible elemental resistance suffix into the target resistance type
    /// (cannot create duplicates!).
    fn push_resistance_flux_actions(
        &self,
        pool: &ModPool,
        state: CraftState,
        actions: &mut Vec<CraftAction>,
    ) {
        let flux_specs: &[(&str, &str, &str, &[&str])] = &[
            (
                "FireResistance",
                "Blazing Flux",
                "blazing_flux",
                &["ColdResistance", "LightningResistance"],
            ),
            (
                "ColdResistance",
                "Chilling Flux",
                "chilling_flux",
                &["FireResistance", "LightningResistance"],
            ),
            (
                "LightningResistance",
                "Crackling Flux",
                "crackling_flux",
                &["FireResistance", "ColdResistance"],
            ),
            (
                "ChaosResistance",
                "Void Flux",
                "void_flux",
                &["FireResistance", "ColdResistance", "LightningResistance"],
            ),
        ];

        for &(dest_group, label, price_key, src_groups) in flux_specs {
            let cost = self.prices.get_or(price_key, 0.0);
            if cost <= 0.0 {
                continue;
            }
            let Some((dest_idx, _)) = pool
                .goal
                .targets
                .iter()
                .enumerate()
                .find(|(_, t)| t.group == dest_group && t.side == AffixSide::Suffix)
            else {
                continue;
            };
            // Cannot create duplicate resistance type!
            if (state.target_mask & (1 << dest_idx)) != 0 {
                continue;
            }

            // Case 1: Convert an existing unfractured, non-required source resistance target -> dest_idx
            for (src_idx, t) in pool.goal.targets.iter().enumerate() {
                if (state.target_mask & (1 << src_idx)) != 0
                    && !state.fractured.has_target(src_idx as u8)
                    && src_groups.contains(&t.group.as_str())
                {
                    let mut next = state;
                    next.target_mask &= !(1 << src_idx);
                    next.target_mask |= 1 << dest_idx;
                    if next.desecrated == DesecratedSlot::Target(src_idx as u8) {
                        next.desecrated = DesecratedSlot::Target(dest_idx as u8);
                    }
                    if next.crafted == CraftedSlot::Target(src_idx as u8) {
                        next.crafted = CraftedSlot::Target(dest_idx as u8);
                    }
                    actions.push(CraftAction {
                        name: format!("{label} ({} -> {dest_group})", t.group),
                        cost,
                        kind: TransitionKind::Standard(vec![(next, 1.0)]),
                        is_reset: false,
                    });
                }
            }
        }
    }

    fn map_reveal_draws(
        &self,
        pool: &ModPool,
        state: CraftState,
        draws: Vec<(f64, Vec<RollOutcome>)>,
    ) -> Vec<(f64, SmallVec<[CraftState; 3]>)> {
        draws
            .into_iter()
            .map(|(p, outs)| {
                let mut states = SmallVec::new();
                for o in outs {
                    let s = self.apply_desecrated_outcome(pool, state, o);
                    if !states.contains(&s) {
                        states.push(s);
                    }
                }
                (p, states)
            })
            .collect()
    }

    /// PoE1 wipe of all unlocked, non-fractured modifiers.
    fn wipe_unlocked(&self, pool: &ModPool, state: CraftState, ignore_locks: bool) -> CraftState {
        let keep_p = !ignore_locks && (state.locks & LOCK_PREFIXES) != 0;
        let keep_s = !ignore_locks && (state.locks & LOCK_SUFFIXES) != 0;

        let mut next = CraftState::empty_rare();
        next.fractured = state.fractured;
        next.desecrated = DesecratedSlot::None;

        for (i, t) in pool.goal.targets.iter().enumerate() {
            if state.fractured.has_target(i as u8) {
                next.target_mask |= 1 << i;
                match t.side {
                    AffixSide::Prefix => next.open_p = next.open_p.saturating_sub(1),
                    AffixSide::Suffix => next.open_s = next.open_s.saturating_sub(1),
                }
            }
        }
        next.open_p = next.open_p.saturating_sub(state.fractured.junk_p);
        next.open_s = next.open_s.saturating_sub(state.fractured.junk_s);

        if keep_p {
            let kept_p_targets = state.target_mask & pool.goal.prefix_target_mask;
            next.target_mask |= kept_p_targets;
            next.open_p = state.open_p + state.metamod_p_count();
        }
        if keep_s {
            let kept_s_targets = state.target_mask & pool.goal.suffix_target_mask;
            next.target_mask |= kept_s_targets;
            next.open_s = state.open_s + state.metamod_s_count();
        }

        next.canonicalize(
            pool.goal.prefix_target_mask,
            pool.goal.suffix_target_mask,
            self.track_whittling,
            self.track_homogenising,
        )
    }

    fn build_poe1_reroll_transitions(
        &self,
        pool: &ModPool,
        state: CraftState,
        target_total_mods: u8,
    ) -> Option<Vec<(CraftState, f64)>> {
        let wiped = self.wipe_unlocked(pool, state, false);
        let rolls_needed = target_total_mods.saturating_sub(wiped.total_mods()).max(1);
        self.roll_n_random_mods(pool, wiped, rolls_needed)
    }

    fn roll_n_random_mods(
        &self,
        pool: &ModPool,
        start: CraftState,
        n: u8,
    ) -> Option<Vec<(CraftState, f64)>> {
        let mut current: HashMap<CraftState, f64> = HashMap::new();
        current.insert(start, 1.0);
        for _ in 0..n {
            let mut next_map: HashMap<CraftState, f64> = HashMap::new();
            for (st, prob) in current {
                let dist = pool.roll_distribution_abstract(
                    &st,
                    None,
                    0,
                    None,
                    self.track_whittling,
                    self.track_homogenising,
                );
                if dist.is_empty() {
                    *next_map.entry(st).or_insert(0.0) += prob;
                } else {
                    for (out, p) in dist {
                        let ns = self.apply_roll_outcome(pool, st, out);
                        *next_map.entry(ns).or_insert(0.0) += prob * p;
                    }
                }
            }
            current = next_map;
        }
        if current.is_empty() {
            None
        } else {
            Some(normalize_transitions(current.into_iter().collect()))
        }
    }
}

pub fn forgemark_price_key(tags: &[String], tier: u8) -> &'static str {
    let is_weapon = tags
        .iter()
        .any(|t| t == "weapon" || t == "one_hand_weapon" || t == "two_hand_weapon" || t == "quiver");
    let is_jewellery = tags.iter().any(|t| t == "ring" || t == "amulet");
    let is_armour = tags
        .iter()
        .any(|t| t == "armour" || t == "body_armour" || t == "belt" || t == "shield");
    match (tier, is_weapon, is_jewellery, is_armour) {
        (3, true, _, _) => "sovereign_iron",
        (2, true, _, _) => "sanguine_iron",
        (1, true, _, _) => "crimson_iron",
        (3, _, true, _) => "eternal_gold",
        (2, _, true, _) => "refined_gold",
        (1, _, true, _) => "vermilion_gold",
        (3, _, _, true) => "undying_hide",
        (2, _, _, true) => "incurable_hide",
        (1, _, _, true) => "scarlet_hide",
        (3, _, _, _) => "perfect_forgemark",
        (2, _, _, _) => "greater_forgemark",
        _ => "forgemark",
    }
}

pub fn preserved_bone_price_key(tags: &[String]) -> &'static str {
    if tags
        .iter()
        .any(|t| t == "weapon" || t == "one_hand_weapon" || t == "two_hand_weapon" || t == "quiver")
    {
        "preserved_jawbone"
    } else if tags.iter().any(|t| t == "ring" || t == "amulet") {
        "preserved_collarbone"
    } else if tags
        .iter()
        .any(|t| t == "armour" || t == "body_armour" || t == "gloves" || t == "belt" || t == "shield")
    {
        "preserved_rib"
    } else {
        "abyssal_bone"
    }
}

pub fn ancient_bone_price_key(tags: &[String]) -> &'static str {
    if tags
        .iter()
        .any(|t| t == "weapon" || t == "one_hand_weapon" || t == "two_hand_weapon" || t == "quiver")
    {
        "ancient_jawbone"
    } else if tags.iter().any(|t| t == "ring" || t == "amulet") {
        "ancient_collarbone"
    } else if tags
        .iter()
        .any(|t| t == "armour" || t == "body_armour" || t == "gloves" || t == "belt" || t == "shield")
    {
        "ancient_rib"
    } else {
        "ancient_bone"
    }
}

pub fn sanguar_for_base(tags: &[String]) -> (&'static str, &'static str) {
    if tags
        .iter()
        .any(|t| t == "weapon" || t == "one_hand_weapon" || t == "two_hand_weapon" || t == "quiver")
    {
        ("Sanguar Resin", "sanguar_resin")
    } else if tags.iter().any(|t| t == "ring" || t == "amulet") {
        ("Sanguar Oil", "sanguar_oil")
    } else {
        ("Sanguar Thread", "sanguar_thread")
    }
}

pub const POE2_CATALYSTS: &[(&str, &str, &[&str])] = &[
    ("Flesh", "catalyst_flesh", &["life"]),
    ("Carapace", "catalyst_carapace", &["defences", "energy_shield", "armour", "evasion", "jewellery_defense"]),
    ("Sibilant", "catalyst_sibilant", &["caster", "jewellery_caster"]),
    ("Reaver", "catalyst_reaver", &["attack", "jewellery_attack"]),
    ("Skittering", "catalyst_skittering", &["speed"]),
    ("Adaptive", "catalyst_adaptive", &["attribute", "jewellery_attribute"]),
    ("Neural", "catalyst_neural", &["mana"]),
    ("Necrotic", "catalyst_necrotic", &["minion"]),
    ("Xoph", "catalyst_xoph", &["fire"]),
    ("Tul", "catalyst_tul", &["cold"]),
    ("Esh", "catalyst_esh", &["lightning"]),
    ("Chayula", "catalyst_chayula", &["chaos", "chaos_damage"]),
    ("Uul-Netol", "catalyst_uul_netol", &["physical"]),
];

pub fn catalyst_unit_price(
    prices: &PriceTable,
    cat_name: &str,
    price_key: &str,
    is_jewel: bool,
) -> f64 {
    if is_jewel {
        // PoE2 1.0 Jewels use Refined Catalysts (`Refined Flesh Catalyst`, `Refined Xoph's Catalyst`, etc.)
        let refined_key = match cat_name {
            "Xoph" | "Tul" | "Esh" | "Chayula" | "Uul-Netol" => {
                format!("Refined {cat_name}'s Catalyst")
            }
            _ => format!("Refined {cat_name} Catalyst"),
        };
        prices.get_or(&refined_key, 0.0)
    } else {
        prices.get_or(price_key, 0.0)
    }
}

pub fn is_catalysable(tags: &[String]) -> bool {
    tags.iter()
        .any(|t| matches!(t.as_str(), "ring" | "amulet" | "jewel"))
}

pub fn is_weapon_or_jewellery(tags: &[String]) -> bool {
    tags.iter().any(|t| {
        matches!(
            t.as_str(),
            "weapon"
                | "one_hand_weapon"
                | "two_hand_weapon"
                | "quiver"
                | "ring"
                | "amulet"
                | "belt"
                | "bow"
                | "wand"
                | "staff"
                | "sceptre"
                | "crossbow"
        )
    })
}

pub fn bloodvial_for_base(tags: &[String]) -> (&'static str, &'static str) {
    if tags
        .iter()
        .any(|t| t == "weapon" || t == "one_hand_weapon" || t == "two_hand_weapon" || t == "quiver")
    {
        ("Bloodvial of Komaki", "bloodvial_weapon")
    } else if tags.iter().any(|t| t == "belt") {
        ("Bloodvial of Sevira", "bloodvial_sevira")
    } else if tags.iter().any(|t| t == "ring" || t == "amulet") {
        ("Bloodvial of Rithva", "bloodvial_jewellery")
    } else if tags
        .iter()
        .any(|t| t == "armour" || t == "body_armour" || t == "gloves" || t == "helmet" || t == "boots" || t == "shield")
    {
        ("Bloodvial of Eldra", "bloodvial_armour")
    } else {
        ("Bloodvial", "bloodvial")
    }
}

pub fn normalize_transitions(raw: Vec<(CraftState, f64)>) -> Vec<(CraftState, f64)> {
    let mut merged: HashMap<CraftState, f64> = HashMap::new();
    let mut total = 0.0;
    for (s, w) in raw {
        if w > 0.0 {
            *merged.entry(s).or_insert(0.0) += w;
            total += w;
        }
    }
    if total <= 0.0 {
        return Vec::new();
    }
    let mut out: Vec<(CraftState, f64)> = merged
        .into_iter()
        .map(|(s, w)| (s, w / total))
        .collect();
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}
