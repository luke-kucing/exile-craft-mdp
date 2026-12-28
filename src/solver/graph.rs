use std::collections::VecDeque;

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::engine::actions::{ActionEngine, TransitionKind};
use crate::engine::mod_pool::ModPool;
use crate::engine::state::CraftState;

/// Indexed transition representation inside `MdpGraph`.
#[derive(Debug, Clone)]
pub enum IndexedTransition {
    Standard(Vec<(usize, f64)>),
    ChoiceReveal(Vec<(f64, SmallVec<[usize; 3]>)>),
    /// 3-choice reveal with 1 optional independent reroll (`Omen of Abyssal Echoes`).
    ChoiceRevealWithReroll(Vec<(f64, SmallVec<[usize; 3]>)>),
}

/// An action indexed by integer state IDs for fast numerical solving.
#[derive(Debug, Clone)]
pub struct IndexedAction {
    pub name: String,
    pub cost: f64,
    pub transition: IndexedTransition,
    pub is_reset: bool,
}

/// Complete reachable MDP state graph built via BFS from one or more initial states.
#[derive(Debug, Clone)]
pub struct MdpGraph {
    pub states: Vec<CraftState>,
    pub state_to_id: FxHashMap<CraftState, usize>,
    pub is_goal: Vec<bool>,
    pub actions: Vec<Vec<IndexedAction>>,
    pub start_id: usize,
}

impl MdpGraph {
    /// Expand all states reachable from `start_state` (plus `engine.restart_state`).
    pub fn build(pool: &ModPool, engine: &ActionEngine, start_state: CraftState) -> Self {
        Self::build_with_limit(pool, engine, start_state, engine.spec.risk.max_states)
    }

    /// Expand reachable states with an optional `max_states` safety guard.
    /// When `max_states` is reached, newly discovered states are skipped cleanly (falling back to
    /// `restart_state` if `RestartFromBase` is enabled) so interactive UIs/CLIs never OOM.
    pub fn build_with_limit(
        pool: &ModPool,
        engine: &ActionEngine,
        start_state: CraftState,
        max_states: Option<usize>,
    ) -> Self {
        let mut states: Vec<CraftState> = Vec::new();
        let mut state_to_id: FxHashMap<CraftState, usize> = FxHashMap::default();
        let mut is_goal: Vec<bool> = Vec::new();
        let mut actions: Vec<Vec<IndexedAction>> = Vec::new();
        let mut queue: VecDeque<usize> = VecDeque::new();
        let limit = max_states.unwrap_or(usize::MAX);

        let intern = |s: CraftState,
                      states: &mut Vec<CraftState>,
                      state_to_id: &mut FxHashMap<CraftState, usize>,
                      is_goal: &mut Vec<bool>,
                      actions: &mut Vec<Vec<IndexedAction>>,
                      queue: &mut VecDeque<usize>|
         -> Option<usize> {
            if let Some(&id) = state_to_id.get(&s) {
                return Some(id);
            }
            if states.len() >= limit {
                return None;
            }
            let id = states.len();
            states.push(s);
            state_to_id.insert(s, id);
            let g = pool.goal.is_goal(&s);
            is_goal.push(g);
            actions.push(Vec::new());
            if !g {
                queue.push_back(id);
            }
            Some(id)
        };

        let start_id = intern(
            start_state,
            &mut states,
            &mut state_to_id,
            &mut is_goal,
            &mut actions,
            &mut queue,
        )
        .expect("start_state must fit within max_states");
        let _restart_id = intern(
            engine.restart_state,
            &mut states,
            &mut state_to_id,
            &mut is_goal,
            &mut actions,
            &mut queue,
        );

        let mut expanded_steps = 0usize;
        while let Some(sid) = queue.pop_front() {
            expanded_steps += 1;
            if (expanded_steps & 63) == 0 && crate::solver::cancel::is_cancelled() {
                break;
            }
            let s = states[sid];
            let raw_actions = engine.actions_from(pool, s);
            let mut indexed = Vec::with_capacity(raw_actions.len());

            for act in raw_actions {
                let transition = match act.kind {
                    TransitionKind::Standard(vec) => {
                        let mut mapped = Vec::with_capacity(vec.len());
                        let mut complete = true;
                        for (ns, p) in vec {
                            if let Some(nid) = intern(
                                ns,
                                &mut states,
                                &mut state_to_id,
                                &mut is_goal,
                                &mut actions,
                                &mut queue,
                            ) {
                                mapped.push((nid, p));
                            } else {
                                complete = false;
                                break;
                            }
                        }
                        if !complete {
                            continue;
                        }
                        IndexedTransition::Standard(mapped)
                    }
                    TransitionKind::ChoiceReveal(draws) => {
                        let mut mapped = Vec::with_capacity(draws.len());
                        let mut complete = true;
                        for (p, opts) in draws {
                            let mut ids: SmallVec<[usize; 3]> = SmallVec::new();
                            for ns in opts {
                                if let Some(nid) = intern(
                                    ns,
                                    &mut states,
                                    &mut state_to_id,
                                    &mut is_goal,
                                    &mut actions,
                                    &mut queue,
                                ) {
                                    if !ids.contains(&nid) {
                                        ids.push(nid);
                                    }
                                } else {
                                    complete = false;
                                    break;
                                }
                            }
                            if !complete {
                                break;
                            }
                            if !ids.is_empty() {
                                mapped.push((p, ids));
                            }
                        }
                        if !complete {
                            continue;
                        }
                        IndexedTransition::ChoiceReveal(mapped)
                    }
                    TransitionKind::ChoiceRevealWithReroll(draws) => {
                        let mut mapped = Vec::with_capacity(draws.len());
                        let mut complete = true;
                        for (p, opts) in draws {
                            let mut ids: SmallVec<[usize; 3]> = SmallVec::new();
                            for ns in opts {
                                if let Some(nid) = intern(
                                    ns,
                                    &mut states,
                                    &mut state_to_id,
                                    &mut is_goal,
                                    &mut actions,
                                    &mut queue,
                                ) {
                                    if !ids.contains(&nid) {
                                        ids.push(nid);
                                    }
                                } else {
                                    complete = false;
                                    break;
                                }
                            }
                            if !complete {
                                break;
                            }
                            if !ids.is_empty() {
                                mapped.push((p, ids));
                            }
                        }
                        if !complete {
                            continue;
                        }
                        IndexedTransition::ChoiceRevealWithReroll(mapped)
                    }
                };
                indexed.push(IndexedAction {
                    name: act.name,
                    cost: act.cost,
                    transition,
                    is_reset: act.is_reset,
                });
            }
            actions[sid] = indexed;
        }

        Self {
            states,
            state_to_id,
            is_goal,
            actions,
            start_id,
        }
    }

    pub fn num_states(&self) -> usize {
        self.states.len()
    }

    pub fn num_edges(&self) -> usize {
        self.actions.iter().map(|a| a.len()).sum()
    }
}
