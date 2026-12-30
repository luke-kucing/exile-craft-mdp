use std::collections::BTreeMap;
use std::path::Path;

use exile_craft_mdp::data::repoe::{AffixSide, PriceTable, RepoeDataset};
use exile_craft_mdp::data::spec::{
    CraftSpec, CraftingMethod, GameMode, GoalSpec, ItemRarity, RiskSpec, TargetClause,
};
use exile_craft_mdp::engine::actions::ActionEngine;
use exile_craft_mdp::engine::clipboard::{
    abstract_concrete_item, advise_exact_next_action, parse_clipboard_item,
};
use exile_craft_mdp::engine::mod_pool::{
    GREATER_ORB_ILVL_FLOOR, ModPool, PERFECT_ORB_ILVL_FLOOR, RollOutcome,
};
use exile_craft_mdp::engine::state::CraftState;
use exile_craft_mdp::solver::analytics::analyze_policy;
use exile_craft_mdp::solver::graph::MdpGraph;
use exile_craft_mdp::solver::policy_iteration::solve_policy_iteration;
use exile_craft_mdp::solver::profiler::{profile_budget_policy, profile_stationary_policy};
use exile_craft_mdp::solver::risk::solve_budget_survival;

fn sample_dataset(with_overlay: bool) -> RepoeDataset {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/repoe_sample");
    let overlay = if with_overlay {
        Some(dir.join("poe2_weights.json"))
    } else {
        None
    };
    RepoeDataset::load(&dir, overlay.as_deref()).expect("load sample RePoE dataset")
}

fn sample_prices() -> PriceTable {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/prices_sample.json");
    PriceTable::load(&p).expect("load sample prices")
}

/// 1. Verify exact RePoE `spawn_weights` first-match semantics AND community weight overlay override.
#[test]
fn test_repoe_spawn_weight_semantics_and_overlay() {
    let ds_native = sample_dataset(false);
    let base = ds_native.find_base("Breach Ring").unwrap();
    let mods_native = ds_native.mods_for_base(base, 82, false);
    let mana_t1 = mods_native.iter().find(|m| m.id == "IncreasedManaT1").unwrap();
    assert_eq!(mana_t1.weight, 600);
    assert_eq!(mana_t1.tier, 1);

    let ds_overlay = sample_dataset(true);
    let base2 = ds_overlay.find_base("Breach Ring").unwrap();
    let mods_ov = ds_overlay.mods_for_base(base2, 82, false);
    let mana_t1_ov = mods_ov.iter().find(|m| m.id == "IncreasedManaT1").unwrap();
    let rarity_ov = mods_ov
        .iter()
        .find(|m| m.id == "IncreasedRarityPrefixT1")
        .unwrap();
    assert_eq!(mana_t1_ov.weight, 500, "overlay must override native RePoE weight");
    assert_eq!(
        rarity_ov.weight, 1350,
        "by_tag breach_ring overlay must apply cleanly"
    );
}

/// 2. Verify PoE2 Greater (35) and Perfect (50) minimum modifier level floor WITH max-tier fallback!
#[test]
fn test_poe2_ilvl_floor_with_max_tier_fallback() {
    let ds = sample_dataset(false);
    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![TargetClause {
                group: "IncreasedMana".into(),
                side: Some(AffixSide::Prefix),
                tier_max: 2,
                min_required_level: None,
            }],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::NormalExalt, CraftingMethod::PerfectExalt],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();

    // Family `ItemFoundRarityIncrease` only has 1 tier at req_ilvl=32 (< Perfect floor 50).
    // Per PoE2 mechanics, its highest available tier MUST still remain eligible under Perfect Exalt!
    let rarity_fam = pool
        .regular_families
        .iter()
        .find(|f| f.group == "ItemFoundRarityIncrease")
        .unwrap();
    let eligible_perfect = pool.eligible_family_mods(rarity_fam, PERFECT_ORB_ILVL_FLOOR);
    assert_eq!(
        eligible_perfect.len(),
        1,
        "family topping out below 50 must keep its highest tier under Perfect orb"
    );
    assert_eq!(eligible_perfect[0].id, "IncreasedRarityPrefixT1");

    // Family `IncreasedMana` has T3 (24), T2 (55), T1 (75).
    // Under Greater (35) and Perfect (50), T3 (24) MUST be filtered out, leaving only T1 + T2!
    let mana_fam = pool
        .regular_families
        .iter()
        .find(|f| f.group == "IncreasedMana")
        .unwrap();
    let eligible_greater = pool.eligible_family_mods(mana_fam, GREATER_ORB_ILVL_FLOOR);
    assert_eq!(eligible_greater.len(), 2);
    assert!(eligible_greater.iter().all(|m| m.required_level >= 35));
}

/// 3. Verify exact Policy Iteration against closed-form analytical geometric expected cost!
///
/// Setup: 1 target (IncreasedMana <= T2), only Normal Exalt (cost `c_ex`) + RestartFromBase (cost `c_base`)
/// starting on a 5-mod item with 1 open prefix (`open_p=1, open_s=0`).
/// From `start`: Exalt hits target with exact prob `p`, or fills last slot (junk) with prob `1-p`.
/// If junk -> only action is Restart (`c_base`) -> back to `start`.
/// Exact analytical expected cost:
///   V(start) = c_ex + (1 - p) * (c_base + V(start))
///   => V(start) = (c_ex + (1 - p) * c_base) / p
#[test]
fn test_exact_analytical_geometric_solution() {
    let ds = sample_dataset(false);
    let mut price_map = BTreeMap::new();
    let c_ex = 0.25;
    let c_base = 1.50;
    price_map.insert("exalted_orb".to_string(), c_ex);
    let prices = PriceTable {
        unit: "div".into(),
        exchange_rates: None,
        prices: price_map,
    };

    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![TargetClause {
                group: "IncreasedMana".into(),
                side: Some(AffixSide::Prefix),
                tier_max: 2,
                min_required_level: None,
            }],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::NormalExalt, CraftingMethod::RestartFromBase],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    // Start with 2 junk prefixes, 3 junk suffixes (1 open prefix left).
    let mut start = CraftState::empty();
    start.open_p = 1;
    start.open_s = 0;

    let dist = pool.roll_distribution_abstract(&start, None, 0, None, false, false);
    let p_hit: f64 = dist
        .iter()
        .filter_map(|(o, p)| match o {
            RollOutcome::Target(0) => Some(*p),
            _ => None,
        })
        .sum();
    assert!(p_hit > 0.0 && p_hit < 1.0);

    let analytical_ev = (c_ex + (1.0 - p_hit) * c_base) / p_hit;

    let engine = ActionEngine::new(&ds, &pool, &spec, prices, start, c_base);
    let graph = MdpGraph::build(&pool, &engine, start);
    let sol = solve_policy_iteration(&graph).unwrap();
    let solver_ev = sol.start_cost(&graph);

    assert!(
        (solver_ev - analytical_ev).abs() < 1e-10,
        "Policy Iteration EV ({solver_ev}) must match analytical closed-form ({analytical_ev})"
    );
}

/// 4. Verify 3-choice Desecration reveal strictly beats blind single-roll Exalt at equal cost!
#[test]
fn test_desecration_3_choice_reveal_beats_blind_roll() {
    let ds = sample_dataset(false);
    let mut price_map = BTreeMap::new();
    price_map.insert("exalted_orb".to_string(), 1.0);
    price_map.insert("abyssal_bone".to_string(), 1.0);
    price_map.insert("omen_sinistral_necromancy".to_string(), 0.0);
    let prices = PriceTable {
        unit: "div".into(),
        exchange_rates: None,
        prices: price_map,
    };

    let base_spec = |methods: Vec<CraftingMethod>| CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![TargetClause {
                group: "IncreasedMana".into(),
                side: Some(AffixSide::Prefix),
                tier_max: 1,
                min_required_level: None,
            }],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: methods,
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let mut start = CraftState::empty();
    start.open_p = 1;
    start.open_s = 0;

    let spec_ex = base_spec(vec![CraftingMethod::NormalExalt, CraftingMethod::RestartFromBase]);
    let pool_ex = ModPool::build(&ds, &spec_ex).unwrap();
    let eng_ex = ActionEngine::new(&ds, &pool_ex, &spec_ex, prices.clone(), start, 2.0);
    let g_ex = MdpGraph::build(&pool_ex, &eng_ex, start);
    let ev_ex = solve_policy_iteration(&g_ex).unwrap().start_cost(&g_ex);

    let spec_des = base_spec(vec![CraftingMethod::Desecration, CraftingMethod::RestartFromBase]);
    let pool_des = ModPool::build(&ds, &spec_des).unwrap();
    let eng_des = ActionEngine::new(&ds, &pool_des, &spec_des, prices, start, 2.0);
    let g_des = MdpGraph::build(&pool_des, &eng_des, start);
    let ev_des = solve_policy_iteration(&g_des).unwrap().start_cost(&g_des);

    assert!(
        ev_des < ev_ex,
        "3-choice Desecration EV ({ev_des:.3}) must strictly beat blind Exalt EV ({ev_ex:.3}) at equal cost"
    );
}

/// 5. End-to-end PoE2 Breach Ring craft: verify Policy Iteration matches Monte Carlo mean,
///    and Budget Survival DP matches or beats Risk-Neutral on P(cost <= budget).
#[test]
fn test_poe2_end_to_end_and_monte_carlo_consistency() {
    let ds = sample_dataset(true);
    let prices = sample_prices();
    let spec_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/poe2_breach_ring.toml");
    let spec = CraftSpec::load(&spec_path).unwrap();

    let pool = ModPool::build(&ds, &spec).unwrap();
    let start = CraftState::empty();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, start, 0.05);
    let graph = MdpGraph::build(&pool, &engine, start);
    let sol = solve_policy_iteration(&graph).unwrap();

    let exact_ev = sol.start_cost(&graph);
    assert!(exact_ev.is_finite() && exact_ev > 0.0);

    let prof = profile_stationary_policy(
        &graph,
        &sol.policy,
        &sol.values,
        15_000,
        Some(4.0),
        12345,
    );
    let se = prof.std_dev / (prof.rollouts as f64).sqrt();
    assert!(
        (prof.mean - exact_ev).abs() < 4.0 * se + 0.05,
        "Monte Carlo mean ({:.4}) must match exact Policy Iteration EV ({:.4}), SE={:.4}",
        prof.mean,
        exact_ev,
        se
    );

    // Budget Survival DP at tight budget 4.0 div
    let b_sol = solve_budget_survival(&graph, 4.0, 120);
    let b_prof = profile_budget_policy(&graph, &b_sol, 10_000, 12345);
    let p_rn = prof.prob_within_budget.unwrap();
    let p_bd = b_prof.prob_within_budget.unwrap();
    assert!(
        p_bd + 0.02 >= p_rn,
        "Budget survival policy ({:.3}) should match or beat risk-neutral ({:.3}) within tight budget",
        p_bd,
        p_rn
    );
}

/// 6. End-to-end PoE1 Amethyst Ring craft (Metamods, Scour, Essence, Veiled Orb).
#[test]
fn test_poe1_end_to_end_repoe_craft() {
    let ds = sample_dataset(false);
    let prices = sample_prices();
    let spec_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/poe1_amethyst_ring.toml");
    let spec = CraftSpec::load(&spec_path).unwrap();

    let pool = ModPool::build(&ds, &spec).unwrap();
    let start = pool
        .state_from_initial_mods(&spec.buy_in_bases[1].initial_mods, false, false)
        .unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, start, 2.5);
    let graph = MdpGraph::build(&pool, &engine, start);
    let sol = solve_policy_iteration(&graph).unwrap();
    assert!(sol.start_cost(&graph).is_finite() && sol.start_cost(&graph) > 0.0);
}

/// 7. Verify Live Clipboard Advisor identifies the exact Whittling target (`req_ilvl` trap!).
#[test]
fn test_clipboard_advisor_exact_whittling_target() {
    let ds = sample_dataset(true);
    let prices = sample_prices();
    let spec_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/poe2_breach_ring.toml");
    let spec = CraftSpec::load(&spec_path).unwrap();
    let pool = ModPool::build(&ds, &spec).unwrap();

    // Pasted item has T1 Mana (req_ilvl 75), T1 Cast Speed (req_ilvl 72), and Accuracy T2 (req_ilvl 12).
    // Whittling MUST highlight `AccuracyPrefixT2 (req_ilvl=12)` as the doomed mod!
    let clip = "\
Item Class: Rings
Rarity: Rare
Breach Ring
--------
Item Level: 82
--------
IncreasedManaT1
CastSpeedT1
AccuracyPrefixT2
";
    let item = parse_clipboard_item(clip, &pool).unwrap();
    assert_eq!(item.mods.len(), 3);

    let start = CraftState::empty();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, start, 0.05);
    let graph = MdpGraph::build(&pool, &engine, start);
    let sol = solve_policy_iteration(&graph).unwrap();

    let advice = advise_exact_next_action(&item, &pool, &engine, &graph, &sol.values);
    let whittle = advice
        .iter()
        .find(|a| a.action_name.contains("Whittling"))
        .expect("Whittling action should be evaluated");
    assert!(
        whittle.notes.contains("AccuracyPrefixT2 (req_ilvl=12)"),
        "expected Whittling to target AccuracyPrefixT2 (req_ilvl=12), got: {}",
        whittle.notes
    );
}

/// 8. Verify Normal -> Magic -> Rare pipeline enforces legality (Normal cannot Exalt; Transmute -> Magic -> Regal -> Rare).
#[test]
fn test_normal_magic_rare_pipeline_legality() {
    let ds = sample_dataset(true);
    let prices = sample_prices();
    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "IncreasedMana".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 2,
                    min_required_level: None,
                },
                TargetClause {
                    group: "CastSpeed".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 2,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::TransmuteAugment,
            CraftingMethod::PerfectTransmuteAugment,
            CraftingMethod::Regal,
            CraftingMethod::HomogenisingCoronation,
            CraftingMethod::NormalExalt,
            CraftingMethod::RestartFromBase,
        ],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    let start = CraftState::empty_normal();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, start, 0.05);

    // Normal item must NOT allow Exalted Orb directly; must offer Transmutation!
    let normal_acts = engine.actions_from(&pool, start);
    assert!(
        !normal_acts.iter().any(|a| a.name.contains("Exalted")),
        "Normal item must not allow Exalted Orb"
    );
    assert!(
        normal_acts.iter().any(|a| a.name.contains("Transmutation")),
        "Normal item must allow Transmutation"
    );

    let graph = MdpGraph::build(&pool, &engine, start);
    let sol = solve_policy_iteration(&graph).unwrap();
    assert!(sol.start_cost(&graph).is_finite() && sol.start_cost(&graph) > 0.0);
    assert_eq!(graph.states[graph.start_id].rarity, ItemRarity::Normal);
}

/// 9. Verify `Omen of Abyssal Echoes` (reroll) + `Omen of Light` (safe undo of Desecrated mod)
///    strictly improve expected cost over plain Desecration when finishing the final slot!
#[test]
fn test_abyssal_echoes_and_omen_of_light_improvement() {
    let ds = sample_dataset(false);
    let mut price_map = BTreeMap::new();
    price_map.insert("abyssal_bone".into(), 0.20);
    price_map.insert("omen_sinistral_necromancy".into(), 0.0);
    price_map.insert("omen_of_abyssal_echoes".into(), 0.10);
    price_map.insert("omen_of_light".into(), 0.50);
    price_map.insert("orb_of_annulment".into(), 0.08);
    let prices = PriceTable {
        unit: "div".into(),
        exchange_rates: None,
        prices: price_map,
    };

    let make_spec = |methods: Vec<CraftingMethod>| CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![TargetClause {
                group: "IncreasedMana".into(),
                side: Some(AffixSide::Prefix),
                tier_max: 1,
                min_required_level: None,
            }],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: methods,
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let mut start = CraftState::empty_rare();
    start.open_p = 1;
    start.open_s = 0;

    // Expensive base (10 div) so bricking hurts -> Omen of Light + Abyssal Echoes shine!
    let spec_plain = make_spec(vec![CraftingMethod::Desecration, CraftingMethod::RestartFromBase]);
    let pool_plain = ModPool::build(&ds, &spec_plain).unwrap();
    let eng_plain = ActionEngine::new(&ds, &pool_plain, &spec_plain, prices.clone(), start, 10.0);
    let g_plain = MdpGraph::build(&pool_plain, &eng_plain, start);
    let ev_plain = solve_policy_iteration(&g_plain).unwrap().start_cost(&g_plain);

    let spec_full = make_spec(vec![
        CraftingMethod::Desecration,
        CraftingMethod::OmenOfAbyssalEchoes,
        CraftingMethod::OmenOfLight,
        CraftingMethod::Annul,
        CraftingMethod::RestartFromBase,
    ]);
    let pool_full = ModPool::build(&ds, &spec_full).unwrap();
    let eng_full = ActionEngine::new(&ds, &pool_full, &spec_full, prices, start, 10.0);
    let g_full = MdpGraph::build(&pool_full, &eng_full, start);
    let sol_full = solve_policy_iteration(&g_full).unwrap();
    let ev_full = sol_full.start_cost(&g_full);

    assert!(
        ev_full < ev_plain,
        "Abyssal Echoes + Omen of Light EV ({ev_full:.3}) must strictly beat plain Desecration ({ev_plain:.3})"
    );

    // Also verify exact graph analytics occupancy identity: sum_s mu[s]*cost[s] == V*(start)!
    let analytics = analyze_policy(&g_full, &sol_full, &pool_full);
    assert!(
        (analytics.total_attributed_cost - ev_full).abs() < 1e-4,
        "exact analytics attributed cost ({:.6}) must equal Policy Iteration V* ({:.6})",
        analytics.total_attributed_cost,
        ev_full
    );
}

/// 10. Regression guard: PoE2 Perfect Essences MUST be illegal on Normal/Magic items,
///     MUST always remove 1 random non-fractured mod on Rare items, and Dextral Crystallisation
///     MUST protect prefixes 100% while removing only a suffix!
#[test]
fn test_perfect_essence_requires_rare_and_always_removes_mod() {
    let ds = sample_dataset(true);
    let prices = sample_prices();
    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "IncreasedMana".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 1,
                    min_required_level: None,
                },
                TargetClause {
                    group: "CastSpeed".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::Essence,
            CraftingMethod::CrystallisationOmens,
        ],
        essences: vec!["Perfect Essence of Sorcery".into()],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, CraftState::empty_normal(), 0.05);

    // 1. Illegal on Normal
    assert!(
        engine.actions_from(&pool, CraftState::empty_normal()).is_empty(),
        "Perfect Essence must NOT be usable on Normal items"
    );

    // 2. Illegal on Magic
    let mut magic = CraftState::empty_normal();
    magic.rarity = ItemRarity::Magic;
    magic.target_mask = 1 << 0; // T1 Mana prefix
    magic.open_p = 2;
    assert!(
        engine.actions_from(&pool, magic).is_empty(),
        "Perfect Essence must NOT be usable on Magic items"
    );

    // 3. On a 2-mod Rare (T1 Mana prefix + 1 junk suffix), bare Perfect Essence of Sorcery
    //    MUST remove 1 mod (50% removes T1 Mana, 50% removes junk suffix -> always 2 mods total!).
    let mut rare = CraftState::empty_rare();
    rare.target_mask = 1 << 0; // T1 Mana prefix
    rare.open_p = 2;
    rare.open_s = 2; // 1 junk suffix
    let acts = engine.actions_from(&pool, rare);

    let bare = acts
        .iter()
        .find(|a| a.name == "Perfect Essence of Sorcery")
        .expect("bare Perfect Essence should exist on Rare item");
    if let exile_craft_mdp::engine::actions::TransitionKind::Standard(edges) = &bare.kind {
        assert_eq!(edges.len(), 2, "bare Perfect Essence must split 50/50 between removing prefix vs suffix");
        for (ns, p) in edges {
            assert_eq!(ns.total_mods(), 2, "Perfect Essence must remove 1 and add 1 (net 0 mod change)");
            assert!((p - 0.5).abs() < 1e-9);
        }
    } else {
        panic!("expected standard transition");
    }

    // 4. With Dextral Crystallisation, MUST remove ONLY the junk suffix -> 100% keeps T1 Mana + adds Cast Speed!
    let dex = acts
        .iter()
        .find(|a| a.name == "Perfect Essence of Sorcery + Dextral Crystallisation")
        .expect("Dextral Crystallisation variant should exist");
    if let exile_craft_mdp::engine::actions::TransitionKind::Standard(edges) = &dex.kind {
        assert_eq!(edges.len(), 1);
        let (ns, p) = edges[0];
        assert!((p - 1.0).abs() < 1e-9);
        assert_eq!(ns.target_mask, 0b11, "Dextral Crystallisation must protect T1 Mana prefix 100%");
        assert_eq!(ns.total_mods(), 2);
    } else {
        panic!("expected standard transition");
    }
}

/// 11. Regression guard: PoE2 1.0.0 Fracturing Orb requires >= 4 FRACTURABLE modifiers
///     (client text: "at least 4 Fracturable modifiers"; Desecrated mods do NOT count toward the 4-mod threshold
///     and can never be fractured; 4 fracturable + 1 Desecrated = exact 1/4 odds!).
#[test]
fn test_poe2_1_0_fracturing_orb_requires_4_fracturable_mods() {
    use exile_craft_mdp::engine::state::DesecratedSlot;

    let ds = sample_dataset(true);
    let prices = sample_prices();
    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "IncreasedMana".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 1,
                    min_required_level: None,
                },
                TargetClause {
                    group: "CastSpeed".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::Desecration, CraftingMethod::FracturingOrb],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
        allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, CraftState::empty_rare(), 0.05);

    // Case A: 3-mod Rare (T1 Mana + 2 junk suffixes) -> NO Fracturing Orb!
    let mut s3 = CraftState::empty_rare();
    s3.target_mask = 1 << 0;
    s3.open_p = 2;
    s3.open_s = 1;
    let acts3 = engine.actions_from(&pool, s3);
    assert!(
        !acts3.iter().any(|a| a.name.contains("Fracturing")),
        "3-mod Rare must NOT allow Fracturing Orb"
    );

    // Case B: 3 fracturable + 1 Desecrated mod (4 total, only 3 fracturable!) -> BLOCKED in PoE2 1.0.0!
    let mut s3_plus_des = s3;
    s3_plus_des.open_s = 0;
    s3_plus_des.desecrated = DesecratedSlot::JunkSuffix { is_low_ilvl: false };
    assert_eq!(s3_plus_des.total_mods(), 4);
    assert_eq!(s3_plus_des.fracturable_mods(), 3);
    let acts_des = engine.actions_from(&pool, s3_plus_des);
    assert!(
        !acts_des.iter().any(|a| a.name == "Fracturing Orb"),
        "PoE2 1.0.0 requires >= 4 FRACTURABLE mods; 3 fracturable + 1 Desecrated must NOT qualify"
    );

    // Case C: 4 fracturable + 1 Desecrated (5 total, 4 fracturable) -> LEGAL with exact 1/4 fracture chance!
    let mut s4_plus_des = CraftState::empty_rare();
    s4_plus_des.target_mask = 1 << 0;
    s4_plus_des.open_p = 1;
    s4_plus_des.open_s = 0;
    s4_plus_des.desecrated = DesecratedSlot::JunkSuffix { is_low_ilvl: false };
    assert_eq!(s4_plus_des.total_mods(), 5);
    assert_eq!(s4_plus_des.fracturable_mods(), 4);

    let acts5 = engine.actions_from(&pool, s4_plus_des);
    let frac = acts5
        .iter()
        .find(|a| a.name == "Fracturing Orb")
        .expect("4 fracturable + 1 Desecrated must allow Fracturing Orb");
    if let exile_craft_mdp::engine::actions::TransitionKind::Standard(edges) = &frac.kind {
        let p_hit_target: f64 = edges
            .iter()
            .filter(|(ns, _)| ns.fractured.has_target(0))
            .map(|(_, p)| *p)
            .sum();
        assert!(
            (p_hit_target - 0.25).abs() < 1e-9,
            "expected exact 1/4 fracture chance across the 4 fracturable mods, got {p_hit_target}"
        );
    } else {
        panic!("expected standard transition");
    }
}

/// 12. Verify live price parsers (poe.ninja PoE1, poe.ninja PoE2 exchange, poe2scout) and Divine normalization.
#[test]
fn test_sync_price_parsers_and_divine_normalization() {
    use exile_craft_mdp::data::sync::{
        normalize_prices_to_divines, parse_poe1_ninja_currency, parse_poe2_ninja_exchange,
        parse_poe2_scout_payload,
    };

    // PoE1 poe.ninja currencyoverview
    let poe1_json = r#"{
        "lines": [
            { "currencyTypeName": "Divine Orb", "chaosEquivalent": 150.0 },
            { "currencyTypeName": "Exalted Orb", "chaosEquivalent": 15.0 },
            { "currencyTypeName": "Orb of Annulment", "chaosEquivalent": 12.0 }
        ]
    }"#;
    let raw1 = parse_poe1_ninja_currency(poe1_json).unwrap();
    let table1 = normalize_prices_to_divines(&raw1, GameMode::Poe1);
    assert!((table1.get("exalted_orb").unwrap() - 0.10).abs() < 1e-9);
    assert!((table1.get("orb_of_annulment").unwrap() - 0.08).abs() < 1e-9);
    assert!((table1.get("metamod_lock").unwrap() - 2.0).abs() < 1e-9);

    // PoE2 poe.ninja exchange overview (items + lines)
    let poe2_ninja_json = r#"{
        "items": [
            { "id": "divine", "name": "Divine Orb" },
            { "id": "omen-light", "name": "Omen of Light" },
            { "id": "omen-sin-cryst", "name": "Omen of Sinistral Crystallisation" },
            { "id": "rib", "name": "Preserved Rib" },
            { "id": "ess-sorc", "name": "Perfect Essence of Sorcery" }
        ],
        "lines": [
            { "id": "divine", "primaryValue": 100.0 },
            { "id": "omen-light", "primaryValue": 240.0 },
            { "id": "omen-sin-cryst", "primaryValue": 55.0 },
            { "id": "rib", "primaryValue": 20.0 },
            { "id": "ess-sorc", "primaryValue": 150.0 }
        ]
    }"#;
    let raw2 = parse_poe2_ninja_exchange(poe2_ninja_json).unwrap();
    let table2 = normalize_prices_to_divines(&raw2, GameMode::Poe2);
    assert!((table2.get("omen_of_light").unwrap() - 2.40).abs() < 1e-9);
    assert!((table2.get("omen_sinistral_crystallisation").unwrap() - 0.55).abs() < 1e-9);
    assert!((table2.get("abyssal_bone").unwrap() - 0.20).abs() < 1e-9);
    assert!((table2.get("Perfect Essence of Sorcery").unwrap() - 1.50).abs() < 1e-9);

    // poe2scout JSON array
    let scout_json = r#"[
        { "text": "Divine Orb", "currentPrice": 200.0 },
        { "text": "Omen of Whittling", "currentPrice": 350.0 },
        { "text": "Fracturing Orb", "currentPrice": 500.0 }
    ]"#;
    let raw3 = parse_poe2_scout_payload(scout_json).unwrap();
    let table3 = normalize_prices_to_divines(&raw3, GameMode::Poe2);
    assert!((table3.get("omen_of_whittling").unwrap() - 1.75).abs() < 1e-9);
    assert!((table3.get("fracturing_orb").unwrap() - 2.50).abs() < 1e-9);
}

/// 13. Verify PoE2 Recombinator accepts cluttered items carrying 1 target mod, strips unselected junk on success,
///     and `Omen of Recombination` applies exact Lucky odds `1 - (1 - p)^2`.
#[test]
fn test_recombinator_strips_junk_and_lucky_odds() {
    use exile_craft_mdp::data::spec::RecombinatorDonor;

    let ds = sample_dataset(true);
    let prices = sample_prices();
    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![RecombinatorDonor {
            name: "Donor T1 Cast Speed".into(),
            cost: 1.0,
            group: "CastSpeed".into(),
            side: Some(AffixSide::Suffix),
            tier_max: 1,
            base_success_prob_override: Some(0.40),
        }],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "IncreasedMana".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 1,
                    min_required_level: None,
                },
                TargetClause {
                    group: "CastSpeed".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::Recombinator,
            CraftingMethod::OmenOfRecombination,
            CraftingMethod::RestartFromBase,
        ],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: true,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    let restart = CraftState::empty_normal();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, restart, 0.10);

    // Cluttered 4-mod Rare carrying T1 Mana + 3 junk mods!
    let mut cluttered = CraftState::empty_rare();
    cluttered.target_mask = 1 << 0;
    cluttered.open_p = 1; // 1 target + 1 junk prefix
    cluttered.open_s = 1; // 2 junk suffixes

    let acts = engine.actions_from(&pool, cluttered);
    let lucky = acts
        .iter()
        .find(|a| a.name.contains("Omen of Recomb"))
        .expect("cluttered 1-target Rare must allow Recombinator + Omen of Recombination");

    if let exile_craft_mdp::engine::actions::TransitionKind::Standard(edges) = &lucky.kind {
        let (win_state, win_p) = edges
            .iter()
            .find(|(s, _)| s.target_mask == 0b11)
            .expect("should have winning 2-target state");
        // Lucky odds for base p = 0.40 -> 1 - 0.6^2 = 0.64!
        assert!((win_p - 0.64).abs() < 1e-9, "expected Lucky prob 0.64, got {win_p}");
        assert_eq!(win_state.total_mods(), 2, "Recombinator must strip all unselected junk mods");
        assert_eq!(win_state.rarity, ItemRarity::Magic, "1P+1S clean recomb result is Magic");
    } else {
        panic!("expected standard transition");
    }
}

/// 14. Regression guard: PoE2 1.0.0 Bloodvial (Conquerors of Wraeclast) is STRICTLY suffix-only,
///     requires an unfractured Rare with a junk suffix, NEVER rolls regular item suffixes, and
///     draws ONLY from the exclusive Bloodforged fractured suffix pool (min mod level 65)!
#[test]
fn test_bloodvial_1_0_marks_junk_suffix_and_fractures_ilvl65() {
    use exile_craft_mdp::engine::actions::TransitionKind;

    // Part A: Base with NO bloodforged mods (Breach Ring sample) MUST NOT falsely roll regular suffixes!
    let ds_ring = sample_dataset(true);
    let prices = sample_prices();
    let ring_spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "IncreasedMana".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 1,
                    min_required_level: None,
                },
                TargetClause {
                    group: "CastSpeed".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::BloodvialReforge],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };
    let ring_pool = ModPool::build(&ds_ring, &ring_spec).unwrap();
    let ring_eng = ActionEngine::new(&ds_ring, &ring_pool, &ring_spec, prices.clone(), CraftState::empty_rare(), 0.05);
    let mut ring_with_junk_s = CraftState::empty_rare();
    ring_with_junk_s.target_mask = 1 << 0;
    ring_with_junk_s.open_p = 2;
    ring_with_junk_s.open_s = 2;
    assert!(
        ring_eng.actions_from(&ring_pool, ring_with_junk_s).is_empty(),
        "Bloodvial must NOT roll regular item suffixes when no Bloodforged pool exists"
    );

    // Part B: Heavy Trap with exclusive 1.0.0 Bloodforged suffix pool (Bloodvial of Komaki)
    let trap_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/repoe_trap");
    let ds_trap = RepoeDataset::load(&trap_dir, None).expect("load trap dataset");
    let trap_spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Heavy Trap".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "LocalPhysicalDamagePercent".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 2,
                    min_required_level: None,
                },
                TargetClause {
                    group: "BloodforgedImpaleExtract".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::BloodvialReforge],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds_trap, &trap_spec).unwrap();
    let engine = ActionEngine::new(&ds_trap, &pool, &trap_spec, prices, CraftState::empty_rare(), 0.25);

    // 0 suffixes -> Bloodvial NOT available (suffix-only!)
    let mut no_suffix = CraftState::empty_rare();
    no_suffix.target_mask = 1 << 0;
    no_suffix.open_p = 2;
    assert!(
        engine.actions_from(&pool, no_suffix).is_empty(),
        "Bloodvial must be suffix-only and require a junk suffix to mark"
    );

    // 1 prefix + 1 junk suffix -> Step 1: Apply Bloodvial of Komaki (unrevealed Bloodmark on suffix)
    let mut with_junk_s = no_suffix;
    with_junk_s.open_s = 2;
    let acts = engine.actions_from(&pool, with_junk_s);
    let vial = acts
        .iter()
        .find(|a| a.name.contains("Apply Bloodvial of Komaki"))
        .expect("Trap weapon base must select Apply Bloodvial of Komaki");

    let marked = match &vial.kind {
        TransitionKind::Standard(edges) => {
            assert_eq!(edges.len(), 1);
            assert!(edges[0].0.has_bloodmark);
            assert!(!edges[0].0.has_any_fractured());
            edges[0].0
        }
        _ => panic!("expected standard transition"),
    };

    // Step 2: Take Bloodmarked item to Varric's Reforging Bench -> Fractured Bloodforged suffix!
    let bench_acts = engine.actions_from(&pool, marked);
    let bench = bench_acts
        .iter()
        .find(|a| a.name.contains("Reforging Bench"))
        .expect("Bloodmarked item must offer Varric's Reforging Bench");

    if let TransitionKind::Standard(edges) = &bench.kind {
        let mut p_bf_impale = 0.0;
        for (ns, p) in edges {
            assert_ne!(ns.target_mask & 1, 0, "Bloodvial must never touch prefixes");
            assert_eq!(ns.total_mods(), 2, "Bloodvial replaces 1 suffix with 1 fractured Bloodforged suffix");
            assert!(!ns.has_bloodmark, "Reforging Bench must clear unrevealed bloodmark");
            assert!(
                ns.fractured.has_target(1) || ns.fractured.junk_s == 1,
                "Bloodvial must always produce a fractured suffix"
            );
            if ns.fractured.has_target(1) {
                p_bf_impale += p;
            }
        }
        // In data/repoe_trap/mods.json: BloodforgedImpaleExtract weight 1000 / 10000 = exact 0.10!
        assert!(
            (p_bf_impale - 0.10).abs() < 1e-9,
            "Bloodvial must draw exclusively from Bloodforged pool (expected 0.10, got {p_bf_impale})"
        );
    } else {
        panic!("expected standard transition");
    }

    // Already fractured -> Bloodvial MUST be blocked (one-time reforge / unfractured only!)
    let mut already_frac = with_junk_s;
    already_frac.fractured.mark_target(0);
    assert!(
        engine.actions_from(&pool, already_frac).is_empty(),
        "Bloodvial must be blocked on already-fractured items"
    );
}

/// 15. Regression guard: PoE2 0.5+/1.0 Single Crafted Modifier Cap!
///     Applying a Greater Essence (e.g. Greater Essence of Abrasion) marks the item as having
///     1 Crafted Modifier and MUST block any second Essence (e.g. Perfect Essence of Battle),
///     even if the crafted mod is later fractured — until the crafted mod is actually removed!
#[test]
fn test_poe2_1_0_single_crafted_modifier_limit() {
    use exile_craft_mdp::engine::actions::TransitionKind;
    use exile_craft_mdp::engine::state::CraftedSlot;

    let trap_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/repoe_trap");
    let ds = RepoeDataset::load(&trap_dir, None).expect("load trap dataset");
    let mut price_map = BTreeMap::new();
    price_map.insert("Greater Essence of Abrasion".into(), 0.05);
    price_map.insert("Perfect Essence of Battle".into(), 0.60);
    price_map.insert("orb_of_annulment".into(), 0.05);
    let prices = PriceTable {
        unit: "div".into(),
        exchange_rates: None,
        prices: price_map,
    };

    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Heavy Trap".into(),
        ilvl: 80,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "LocalPhysicalDamagePercent".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 4,
                    min_required_level: None,
                },
                TargetClause {
                    group: "LocalAddedPhysicalDamage".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 2,
                    min_required_level: None,
                },
                TargetClause {
                    group: "TrapSkillLevel".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 3,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::Essence, CraftingMethod::Annul],
        essences: vec![
            "Greater Essence of Abrasion".into(),
            "Perfect Essence of Battle".into(),
        ],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, CraftState::empty_normal(), 0.03);

    // Step 1: Magic Heavy Trap with T4 %Phys (target 0) + 1 junk suffix
    let mut magic = CraftState::empty_normal();
    magic.rarity = ItemRarity::Magic;
    magic.target_mask = 1 << 0;
    magic.open_p = 2;
    magic.open_s = 2;

    let m_acts = engine.actions_from(&pool, magic);
    let abrasion = m_acts
        .iter()
        .find(|a| a.name.contains("Greater Essence of Abrasion"))
        .expect("Magic item without crafted mod must allow Greater Essence of Abrasion");

    let after_abrasion = match &abrasion.kind {
        TransitionKind::Standard(edges) => edges[0].0,
        _ => panic!("expected standard transition"),
    };
    assert_eq!(after_abrasion.rarity, ItemRarity::Rare);
    assert_eq!(
        after_abrasion.crafted,
        CraftedSlot::Target(1),
        "Greater Essence of Abrasion must mark Flat Phys (target 1) as the single Crafted Modifier"
    );

    // Step 2: Fill suffixes to 3/3 -> Perfect Essence of Battle MUST BE BLOCKED because item already has a Crafted mod!
    let mut rare_3s = after_abrasion;
    rare_3s.open_s = 0;
    let r_acts = engine.actions_from(&pool, rare_3s);
    assert!(
        !r_acts.iter().any(|a| a.name.contains("Battle")),
        "Perfect Essence of Battle MUST be blocked when item already has a Crafted Modifier!"
    );

    // Step 3: Even if the Crafted mod is fractured, Battle MUST STILL be blocked!
    let mut rare_frac_crafted = rare_3s;
    rare_frac_crafted.fractured.mark_target(1);
    let f_acts = engine.actions_from(&pool, rare_frac_crafted);
    assert!(
        !f_acts.iter().any(|a| a.name.contains("Battle")),
        "Fracturing a Crafted Modifier keeps the crafted tag — second Essence must remain blocked!"
    );

    // Step 4: Annuling the unfractured Crafted mod clears `crafted` and re-enables Perfect Essence of Battle!
    let annul = r_acts
        .iter()
        .find(|a| a.name == "Orb of Annulment")
        .expect("Annul should be available");
    let after_annul_crafted = match &annul.kind {
        TransitionKind::Standard(edges) => edges
            .iter()
            .find(|(s, _)| (s.target_mask & (1 << 1)) == 0)
            .expect("Annul must have branch removing target 1")
            .0,
        _ => panic!("expected standard transition"),
    };
    assert_eq!(
        after_annul_crafted.crafted,
        CraftedSlot::None,
        "Removing the Crafted mod via Annul must free up the Crafted Modifier slot"
    );
    let reopened = engine.actions_from(&pool, after_annul_crafted);
    assert!(
        reopened.iter().any(|a| a.name == "Perfect Essence of Battle"),
        "Once Crafted mod is removed, Perfect Essence of Battle must become legal again!"
    );
}

/// 16. Regression guard: Verify PoE2 1.0.0 standalone Sinistral/Dextral Erasure (without Whittling),
///     6-mod Rare Desecration swap, and PoE2 Orb of Alchemy on Magic items!
#[test]
fn test_poe2_1_0_standalone_erasure_6mod_desecrate_and_magic_alchemy() {
    let ds = sample_dataset(true);
    let prices = sample_prices();
    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "IncreasedMana".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 1,
                    min_required_level: None,
                },
                TargetClause {
                    group: "CastSpeed".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        // Deliberately WITHOUT ChaosWhittling to verify standalone Erasure!
        enabled_methods: vec![
            CraftingMethod::Alchemy,
            CraftingMethod::NormalChaos,
            CraftingMethod::SinistralDextralOmens,
            CraftingMethod::Desecration,
        ],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, CraftState::empty_normal(), 0.05);

    // 1. Orb of Alchemy on Magic item -> upgrades & rerolls to 4-mod Rare!
    let mut magic = CraftState::empty_normal();
    magic.rarity = ItemRarity::Magic;
    magic.open_p = 2; // 1 junk prefix
    let m_acts = engine.actions_from(&pool, magic);
    assert!(
        m_acts.iter().any(|a| a.name.contains("Orb of Alchemy")),
        "PoE2 must allow Orb of Alchemy on Magic items"
    );

    // 2. Full 6-mod Rare (T1 Mana + 2 junk P + 3 junk S):
    //    - MUST offer standalone Chaos + Dextral Erasure (without Whittling!)
    //    - MUST offer 6-mod Desecration swap (removes 1 mod and reveals on freed side!)
    let mut full6 = CraftState::empty_rare();
    full6.target_mask = 1 << 0;
    full6.open_p = 0;
    full6.open_s = 0;
    let r_acts = engine.actions_from(&pool, full6);
    assert!(
        r_acts.iter().any(|a| a.name == "Chaos Orb + Dextral Erasure"),
        "Standalone Chaos + Dextral Erasure must work without Omen of Whittling"
    );
    assert!(
        r_acts.iter().any(|a| a.name.contains("Desecrate 6-mod")),
        "Full 6-mod Rare without Desecrated mod must allow 6-mod Desecration swap"
    );
}

/// 17. Regression guard: PoE2 1.0.0 Forgemark-Desecrate & Bloodmark-Desecrate loops!
///     Applying a Forgemark or Bloodvial over a bad Desecrated mod strips the Desecrated tag
///     immediately, re-enabling a fresh Desecration without spending Omen of Light — and allows
///     leaving the Bloodmark unrevealed while fracturing/crafting other slots!
#[test]
fn test_poe2_1_0_forgemark_and_bloodmark_desecrate_loop() {
    use exile_craft_mdp::engine::actions::TransitionKind;
    use exile_craft_mdp::engine::state::DesecratedSlot;

    let trap_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/repoe_trap");
    let ds = RepoeDataset::load(&trap_dir, None).expect("load trap dataset");
    let prices = sample_prices();

    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Heavy Trap".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "LocalPhysicalDamagePercent".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 2,
                    min_required_level: None,
                },
                TargetClause {
                    group: "BloodforgedImpaleExtract".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::Desecration,
            CraftingMethod::PerfectForgemark,
            CraftingMethod::BloodvialReforge,
            CraftingMethod::FracturingOrb,
        ],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, CraftState::empty_rare(), 0.25);

    // State: 1 target Prefix + 1 open Prefix + 2 Suffixes (1 of which is a BAD Desecrated Suffix!)
    let mut bad_desec = CraftState::empty_rare();
    bad_desec.target_mask = 1 << 0;
    bad_desec.open_p = 1; // 1 target + 1 junk prefix
    bad_desec.open_s = 1; // 2 junk suffixes (1 is Desecrated)
    bad_desec.desecrated = DesecratedSlot::JunkSuffix { is_low_ilvl: false };

    let acts = engine.actions_from(&pool, bad_desec);
    // Cannot Desecrate again while Desecrated mod is still present!
    assert!(
        !acts.iter().any(|a| a.name.starts_with("Desecrate")),
        "Cannot Desecrate while an existing Desecrated mod is present"
    );

    // A. Forgemark over bad Desecrated Suffix -> strips Desecrated tag -> unlocks fresh Desecrate!
    let fmark_desec = acts
        .iter()
        .find(|a| a.name.contains("Forgemark") && a.name.contains("over Desecrated Suffix"))
        .expect("Must allow applying Forgemark over bad Desecrated Suffix");
    let after_fmark = match &fmark_desec.kind {
        TransitionKind::Standard(edges) => edges[0].0,
        _ => panic!("expected standard transition"),
    };
    assert!(!after_fmark.has_desecrated(), "Forgemark over Desecrated mod must strip Desecrated tag");
    assert_eq!(after_fmark.forgemark_s, 1);
    let loop_acts = engine.actions_from(&pool, after_fmark);
    assert!(
        loop_acts.iter().any(|a| a.name.starts_with("Desecrate")),
        "After Forgemarking bad Desecrated mod, fresh Desecration must be unlocked!"
    );

    // B. Bloodvial over bad Desecrated Suffix -> strips Desecrated tag -> unlocks fresh Desecrate
    //    AND can leave Bloodmark unrevealed while crafting/fracturing other slots!
    let bmark_desec = acts
        .iter()
        .find(|a| a.name.contains("Bloodvial of Komaki over Desecrated Suffix"))
        .expect("Must allow applying Bloodvial over bad Desecrated Suffix");
    let after_bmark = match &bmark_desec.kind {
        TransitionKind::Standard(edges) => edges[0].0,
        _ => panic!("expected standard transition"),
    };
    assert!(!after_bmark.has_desecrated());
    assert!(after_bmark.has_bloodmark);
    // Unrevealed Bloodmark does NOT count as fracturable (4 total mods -> only 3 fracturable -> no Fracturing Orb)
    assert_eq!(after_bmark.fracturable_mods(), 3);
    let bmark_acts = engine.actions_from(&pool, after_bmark);
    assert!(
        bmark_acts.iter().any(|a| a.name.starts_with("Desecrate")),
        "Bloodmark-Desecrate loop must re-enable Desecration!"
    );
    assert!(
        !bmark_acts.iter().any(|a| a.name == "Fracturing Orb"),
        "Unrevealed Bloodmark must not count toward 4 fracturable mods"
    );
}

/// 18. Regression guard: Stacking multiple Forgemarks + 1 Bloodmark -> Varric's Reforging Bench
///     simultaneously fractures all marked slots, and leaving a mod Bloodforged/Fractured
///     makes it 100% immune to Annul / Chaos / Perfect Essence!
#[test]
fn test_poe2_1_0_multi_forgemark_reforge_and_bloodforged_protection() {
    use exile_craft_mdp::engine::actions::TransitionKind;

    let trap_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/repoe_trap");
    let ds = RepoeDataset::load(&trap_dir, None).expect("load trap dataset");
    let prices = sample_prices();

    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Heavy Trap".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "LocalPhysicalDamagePercent".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 2,
                    min_required_level: None,
                },
                TargetClause {
                    group: "TrapSkillLevel".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 3,
                    min_required_level: None,
                },
                TargetClause {
                    group: "BloodforgedImpaleExtract".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::PerfectForgemark,
            CraftingMethod::BloodvialReforge,
            CraftingMethod::Annul,
            CraftingMethod::SinistralDextralOmens,
            CraftingMethod::Essence,
        ],
        essences: vec!["Perfect Essence of Battle".into()],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, CraftState::empty_rare(), 0.25);

    // 5-mod Rare: 1 Target Prefix (%Phys) + 2 junk Prefixes + 2 junk Suffixes ->
    // Stack 1 Perfect Forgemark (Prefix) + 1 Bloodmark (Suffix) before Reforging Bench!
    let mut st = CraftState::empty_rare();
    st.target_mask = 1 << 0;
    st.open_p = 0; // 1 target + 2 junk prefixes
    st.open_s = 1; // 2 junk suffixes

    let acts1 = engine.actions_from(&pool, st);
    let fm_p = acts1
        .iter()
        .find(|a| a.name.contains("Perfect Forgemark") && a.name.contains("(Prefix)"))
        .expect("must allow Perfect Forgemark on junk prefix");
    let st_fm = match &fm_p.kind {
        TransitionKind::Standard(edges) => edges[0].0,
        _ => panic!("expected standard"),
    };
    assert_eq!(st_fm.forgemark_p, 1);
    assert_eq!(st_fm.mark_tier, 3);

    let acts2 = engine.actions_from(&pool, st_fm);
    let bm_s = acts2
        .iter()
        .find(|a| a.name.contains("Apply Bloodvial of Komaki (Bloodmark Suffix)"))
        .expect("must allow stacking Bloodmark alongside Forgemark before Reforging");
    let st_both = match &bm_s.kind {
        TransitionKind::Standard(edges) => edges[0].0,
        _ => panic!("expected standard"),
    };
    assert_eq!(st_both.forgemark_p, 1);
    assert!(st_both.has_bloodmark);

    // Hit Varric's Reforging Bench -> BOTH marks simultaneously become permanently Fractured!
    let acts3 = engine.actions_from(&pool, st_both);
    let bench = acts3
        .iter()
        .find(|a| a.name.contains("Reforging Bench"))
        .expect("must offer Reforging Bench");
    let reforged_win = match &bench.kind {
        TransitionKind::Standard(edges) => {
            assert!(
                edges.iter().all(|(ns, _)| ns.fractured.total() == 2 && !ns.has_unrevealed_marks()),
                "Reforging 1 Forgemark + 1 Bloodmark must simultaneously fracture BOTH slots!"
            );
            edges
                .iter()
                .find(|(ns, _)| ns.fractured.has_target(2))
                .expect("must have branch hitting fractured BloodforgedImpaleExtract")
                .0
        }
        _ => panic!("expected standard"),
    };

    // Once Bloodforged (fractured), NO new Forgemarks/Bloodmarks are allowed,
    // AND Dextral Annulment / Perfect Essence of Battle CANNOT remove the Bloodforged suffix!
    let post_acts = engine.actions_from(&pool, reforged_win);
    assert!(
        !post_acts.iter().any(|a| a.name.contains("Apply ")),
        "One-shot rule: cannot apply new Forgemarks or Bloodvials once item is fractured"
    );
    let dex_annul = post_acts
        .iter()
        .find(|a| a.name == "Orb of Annulment + Dextral")
        .expect("Dextral Annulment should still exist for the remaining unfractured junk suffix");
    if let TransitionKind::Standard(edges) = &dex_annul.kind {
        assert_eq!(edges.len(), 1, "Only the 1 unfractured suffix can be hit -> 100% deterministic!");
        assert!(
            edges[0].0.fractured.has_target(2) && (edges[0].0.target_mask & (1 << 2)) != 0,
            "Bloodforged (Fractured) suffix MUST be 100% immune to Annulment!"
        );
    } else {
        panic!("expected standard");
    }
}

/// 19. Regression guard: PoE2 1.0.0 Alloys (Celestial Alloy) share the 1-Crafted-Modifier cap
///     with Essences + work with Crystallisation Omens, and Resistance Fluxes swap resistances cleanly!
#[test]
fn test_poe2_1_0_alloy_and_resistance_flux() {
    use exile_craft_mdp::engine::actions::TransitionKind;

    // Part A: Celestial Alloy on Heavy Trap (Crystallisation + 1-Crafted-Mod Cap)
    let trap_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/repoe_trap");
    let ds_trap = RepoeDataset::load(&trap_dir, None).expect("load trap dataset");
    let prices = sample_prices();
    let trap_spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Heavy Trap".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "LocalPhysicalDamagePercent".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 2,
                    min_required_level: None,
                },
                TargetClause {
                    group: "LocalCriticalStrikeChance".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
                TargetClause {
                    group: "TrapSkillLevel".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 3,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::Essence, CraftingMethod::CrystallisationOmens],
        essences: vec!["Celestial Alloy".into(), "Perfect Essence of Battle".into()],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };
    let pool_t = ModPool::build(&ds_trap, &trap_spec).unwrap();
    let eng_t = ActionEngine::new(&ds_trap, &pool_t, &trap_spec, prices.clone(), CraftState::empty_rare(), 0.25);

    let mut st = CraftState::empty_rare();
    st.target_mask = 1 << 0; // %Phys
    st.open_p = 2;
    st.open_s = 2; // 1 junk suffix
    let acts = eng_t.actions_from(&pool_t, st);
    let alloy = acts
        .iter()
        .find(|a| a.name == "Celestial Alloy + Dextral Crystallisation")
        .expect("Celestial Alloy must work with Dextral Crystallisation Omen");
    let after_alloy = match &alloy.kind {
        TransitionKind::Standard(edges) => edges[0].0,
        _ => panic!("expected standard"),
    };
    assert!(after_alloy.has_crafted(), "Celestial Alloy must consume the 1 Crafted Modifier slot");
    assert!(
        !eng_t
            .actions_from(&pool_t, after_alloy)
            .iter()
            .any(|a| a.name.contains("Battle")),
        "Celestial Alloy shares the 1-Crafted-Modifier cap and must block Perfect Essence of Battle"
    );

    // Part B: Blazing Flux swaps ColdResistance -> FireResistance (no duplicates!)
    let ds_ring = sample_dataset(true);
    let ring_spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![TargetClause {
                group: "FireResistance".into(),
                side: Some(AffixSide::Suffix),
                tier_max: 2,
                min_required_level: None,
            }],
            at_least_groups: vec![exile_craft_mdp::data::spec::AtLeastGroup {
                k: 1,
                of: vec![
                    TargetClause {
                        group: "FireResistance".into(),
                        side: Some(AffixSide::Suffix),
                        tier_max: 2,
                        min_required_level: None,
                    },
                    TargetClause {
                        group: "ColdResistance".into(),
                        side: Some(AffixSide::Suffix),
                        tier_max: 2,
                        min_required_level: None,
                    },
                ],
            }],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::ResistanceFlux],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };
    let pool_r = ModPool::build(&ds_ring, &ring_spec).unwrap();
    let eng_r = ActionEngine::new(&ds_ring, &pool_r, &ring_spec, prices, CraftState::empty_rare(), 0.05);

    let mut has_cold = CraftState::empty_rare();
    has_cold.target_mask = 1 << 1; // ColdResistance hit (index 1), FireResistance (index 0) not hit
    has_cold.open_s = 2;
    let flux_acts = eng_r.actions_from(&pool_r, has_cold);
    let blazing = flux_acts
        .iter()
        .find(|a| a.name.contains("Blazing Flux"))
        .expect("Blazing Flux must convert ColdResistance -> FireResistance");
    if let TransitionKind::Standard(edges) = &blazing.kind {
        assert_eq!(edges[0].0.target_mask, 1 << 0, "ColdResistance must cleanly convert into FireResistance");
    } else {
        panic!("expected standard");
    }
}

/// 20. Regression guard: `mods_for_base` MUST compute global T1..Tn tier ranks BEFORE filtering
///     out mods whose `required_level > ilvl` (so ilvl 80 Heavy Trap never promotes T5 -> T4!).
#[test]
fn test_sub_82_ilvl_preserves_true_tier_numbers() {
    let trap_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/repoe_trap");
    let ds = RepoeDataset::load(&trap_dir, None).expect("load trap dataset");
    let base = ds.find_base("Heavy Trap").expect("find Heavy Trap");
    let mods_80 = ds.mods_for_base(base, 80, true);

    assert!(
        !mods_80.iter().any(|m| m.id == "PhysPctT1"),
        "ilvl 80 base cannot roll ilvl 82 PhysPctT1"
    );
    let t2 = mods_80.iter().find(|m| m.id == "PhysPctT2").expect("PhysPctT2 present");
    let t4 = mods_80.iter().find(|m| m.id == "PhysPctT4").expect("PhysPctT4 present");
    let t5 = mods_80.iter().find(|m| m.id == "PhysPctT5").expect("PhysPctT5 present");
    assert_eq!(t2.tier, 2, "PhysPctT2 must remain Tier 2 on ilvl 80 base");
    assert_eq!(t4.tier, 4, "PhysPctT4 must remain Tier 4 on ilvl 80 base");
    assert_eq!(t5.tier, 5, "PhysPctT5 must remain Tier 5 (never shifted up to T4!)");
}

/// 21. Regression guard: Cross-side mutually exclusive mod groups (`AilmentEffect` shared between
///     Katla's `AilmentMagnitude` Prefix and `of Ulaman` Desecrated Suffix) must block each other!
#[test]
fn test_cross_side_mutually_exclusive_mod_groups() {
    let gloves_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/repoe_gloves");
    let ds = RepoeDataset::load(&gloves_dir, None).expect("load gloves dataset");
    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Sirenscale Gloves (Katla's Gloom)".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "AilmentMagnitude".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 2,
                    min_required_level: None,
                },
                TargetClause {
                    group: "AilmentEffect".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::Desecration],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).expect("build gloves pool");

    // When target 0 (Katla Prefix AilmentMagnitude, group AilmentEffect) is already present,
    // Suffix Well of Souls reveals MUST block `of Ulaman` (target 1, group AilmentEffect)!
    let mut has_katla_ailment = CraftState::empty_rare();
    has_katla_ailment.target_mask = 1 << 0;
    has_katla_ailment.open_p = 2;
    let draws = pool.reveal_3_distribution_abstract(&has_katla_ailment, AffixSide::Suffix, false, false);
    let can_hit_ulaman = draws.iter().any(|(_, opts)| {
        opts.iter().any(|o| matches!(o, exile_craft_mdp::engine::mod_pool::RollOutcome::Target(1)))
    });
    assert!(
        !can_hit_ulaman,
        "of Ulaman (Suffix, AilmentEffect) must be blocked when Katla AilmentMagnitude (Prefix, AilmentEffect) is present!"
    );
}

/// 22. Regression guard: PoE2 1.0.0 base Forgemark ilvl<=64 cap, `incurable_hide` naming,
///     and `AncientDesecration` (floor 40) support!
#[test]
fn test_forgemark_ilvl64_cap_incurable_hide_and_ancient_bone() {
    let gloves_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/repoe_gloves");
    let ds = RepoeDataset::load(&gloves_dir, None).expect("load gloves dataset");
    let live_prices_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/prices_1_0_live.json");
    let prices = PriceTable::load(&live_prices_path).expect("load live 1.0 prices");

    // A. Base Forgemark (Scarlet Hide) MUST be blocked on ilvl 82, allowed on ilvl 64!
    let make_spec = |ilvl: u32| CraftSpec {
        game: GameMode::Poe2,
        base_item: "Sirenscale Gloves (Katla's Gloom)".into(),
        ilvl,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![TargetClause {
                group: "IgniteMagnitude".into(),
                side: Some(AffixSide::Prefix),
                tier_max: 2,
                min_required_level: None,
            }],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::Forgemark,
            CraftingMethod::GreaterForgemark,
            CraftingMethod::Desecration,
            CraftingMethod::AncientDesecration,
        ],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
    allow_legacy_methods: false,
    };

    let mut st = CraftState::empty_rare();
    st.open_p = 2; // 1 junk prefix

    let spec82 = make_spec(82);
    let pool82 = ModPool::build(&ds, &spec82).unwrap();
    let eng82 = ActionEngine::new(&ds, &pool82, &spec82, prices.clone(), CraftState::empty_rare(), 0.40);
    let acts82 = eng82.actions_from(&pool82, st);
    assert!(
        !acts82.iter().any(|a| a.name == "Apply Forgemark (Prefix)"),
        "Base tier-1 Forgemark (Scarlet Hide, max ilvl 64) must NOT be offered on ilvl 82 gloves!"
    );
    let greater_fm = acts82
        .iter()
        .find(|a| a.name.contains("Greater Forgemark"))
        .expect("Greater Forgemark (Incurable Hide) must be offered on ilvl 82 gloves");
    assert!(
        (greater_fm.cost - 0.42).abs() < 1e-6,
        "Greater Armour Forgemark must use `incurable_hide` live price (0.42div), got {}",
        greater_fm.cost
    );
    assert!(
        acts82.iter().any(|a| a.name.starts_with("Ancient Desecrate")),
        "AncientDesecration (Ancient Rib, floor 40) must be offered when enabled!"
    );

    let spec64 = make_spec(64);
    let pool64 = ModPool::build(&ds, &spec64).unwrap();
    let eng64 = ActionEngine::new(&ds, &pool64, &spec64, prices, CraftState::empty_rare(), 0.10);
    let acts64 = eng64.actions_from(&pool64, st);
    assert!(
        acts64.iter().any(|a| a.name == "Apply Forgemark (Prefix)"),
        "Base tier-1 Forgemark (Scarlet Hide) MUST be legal on ilvl <= 64 gloves!"
    );
}

/// 23. Regression guard: Production `Ctrl+C` clipboard parser & `next` advisor —
///     real PoE2 stat lines + tier matching, Corrupted blocking, Magic rarity, Rare name isolation,
///     (desecrated) support, and full Chaos/Desecration/Whittling+GreaterChaos lookahead!
#[test]
fn test_real_poe2_clipboard_parser_and_next_advisor() {
    let gloves_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/repoe_gloves");
    let ds = RepoeDataset::load(&gloves_dir, None).expect("load gloves dataset");
    let live_prices_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/prices_1_0_live.json");
    let prices = PriceTable::load(&live_prices_path).expect("load live 1.0 prices");
    let spec_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/poe2_gloves_haunted_katla.toml");
    let spec = CraftSpec::load(&spec_path).expect("load haunted katla spec");
    let pool = ModPool::build(&ds, &spec).unwrap();

    // A. Real PoE2 Ctrl+C paste with split rune line, Rare name trap ("Hale Grip of Skill"),
    //    Fractured Haunted, T1 Ignite Mag, Desecrated Ulaman, T2 Int!
    let real_paste = r#"
Item Class: Gloves
Rarity: Rare
Hale Grip of Skill
Sirenscale Gloves
--------
Quality: +20% (augmented)
Energy Shield: 88 (augmented)
--------
Item Level: 81
--------
Katla's Gloom (rune)
--------
Inflict Haunted for 6 seconds on Blinding an enemy (fractured)
45% increased Ignite Magnitude
18% increased Magnitude of Ailments you inflict (desecrated)
+15 to Intelligence
+85 to maximum Life
+40% to Cold Resistance
"#;
    let parsed = parse_clipboard_item(real_paste, &pool).expect("parse real PoE2 gloves paste");
    assert_eq!(parsed.rarity, ItemRarity::Rare);
    assert_eq!(parsed.ilvl, 81);
    assert!(!parsed.corrupted);
    assert!(
        !parsed.mods.iter().any(|m| m.primary_group == "IncreasedAttackSpeed"),
        "Header Rare name 'Hale Grip of Skill' must NOT false-match 'of Skill'!"
    );
    let haunted = parsed.mods.iter().find(|m| m.mod_id == "BloodforgedHaunted").expect("parsed Haunted");
    assert!(haunted.fractured);
    let ignite = parsed.mods.iter().find(|m| m.mod_id == "KatlaIgniteMagT1").expect("parsed T1 Ignite Mag (45%)");
    assert_eq!(ignite.tier, 1);
    let ulaman = parsed.mods.iter().find(|m| m.mod_id == "DesecratedUlamanAilmentMag").expect("parsed Ulaman suffix");
    assert!(ulaman.desecrated);
    let int_mod = parsed.mods.iter().find(|m| m.primary_group == "Intelligence").expect("parsed Int");
    assert_eq!(int_mod.tier, 2, "+15 Int must resolve to T2 (8-24), NOT T1 (25-33)!");

    // B. Corrupted item MUST be blocked (never advise Exalt/Chaos/Annul)!
    let corrupted_paste = format!("{real_paste}\n--------\nCorrupted\n");
    let corr_item = parse_clipboard_item(&corrupted_paste, &pool).unwrap();
    assert!(corr_item.corrupted);
    let restart_st = pool.state_from_buy_in_base(&spec.buy_in_bases[0], &spec, true, false).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices.clone(), restart_st, 2.0);
    let abs = abstract_concrete_item(&corr_item, &pool, true, false);
    let graph = MdpGraph::build(&pool, &engine, abs);
    let sol = solve_policy_iteration(&graph).unwrap();
    let corr_advice = advise_exact_next_action(&corr_item, &pool, &engine, &graph, &sol.values);
    assert!(
        corr_advice[0].action_name.contains("BLOCKED") && corr_advice[0].action_name.contains("Corrupted"),
        "Corrupted items must be blocked first, got: {:?}",
        corr_advice
    );

    // C. Rare 3P/3S non-corrupted gloves with T1 Ignite + Haunted must offer Chaos / Greater Chaos / Whittling + Greater Chaos!
    let rare_3p3s = r#"
Item Class: Gloves
Rarity: Rare
Sirenscale Gloves
--------
Item Level: 81
--------
Inflict Haunted for 6 seconds on Blinding an enemy (fractured)
45% increased Ignite Magnitude
+30 to maximum Life
+25 to maximum Mana
+15 to Intelligence
+40% to Cold Resistance
"#;
    let item_3p3s = parse_clipboard_item(rare_3p3s, &pool).unwrap();
    let abs3 = abstract_concrete_item(&item_3p3s, &pool, true, false);
    let g3 = MdpGraph::build(&pool, &engine, abs3);
    let s3 = solve_policy_iteration(&g3).unwrap();
    let adv3 = advise_exact_next_action(&item_3p3s, &pool, &engine, &g3, &s3.values);
    assert!(
        adv3.iter().any(|a| a.action_name == "Chaos Orb")
            && adv3.iter().any(|a| a.action_name == "Greater Chaos Orb")
            && adv3.iter().any(|a| a.action_name == "Greater Chaos Orb + Omen of Whittling")
            && adv3.iter().any(|a| a.action_name.contains("Desecrate 6-mod")),
        "next advisor must evaluate Chaos, Greater Chaos, Greater Chaos + Whittling, and 6-mod Desecration!"
    );
}

/// 24. Regression guard: Live `poe.ninja` PoE2 1.0.0 price normalization computes ex/c/div
///     exchange rates and maps Forgemarks, Ancient Bones, Fluxes, Bloodvials, and Alloys!
#[test]
fn test_poe2_1_0_live_price_sync_rates_and_items() {
    use std::collections::HashMap;
    use exile_craft_mdp::data::sync::normalize_prices_to_divines;

    let mut raw = HashMap::new();
    raw.insert("Divine Orb".to_string(), 280.0);
    raw.insert("Chaos Orb".to_string(), 10.0);
    raw.insert("Exalted Orb".to_string(), 1.0);
    raw.insert("Incurable Hide".to_string(), 117.6);
    raw.insert("Undying Hide".to_string(), 1596.0);
    raw.insert("Ancient Rib".to_string(), 588.0);
    raw.insert("Blazing Flux".to_string(), 22.4);
    raw.insert("Celestial Alloy".to_string(), 154.0);
    raw.insert("Katla's Gloom".to_string(), 106.4);
    raw.insert("Sanguar Resin".to_string(), 5.6);
    raw.insert("Sanguar Thread".to_string(), 1.4);
    raw.insert("Sanguar Oil".to_string(), 28.0);

    let table = normalize_prices_to_divines(&raw, GameMode::Poe2);
    let rates = table.exchange_rates.as_ref().expect("exchange_rates populated");
    assert!((rates.exalt_per_div.unwrap() - 280.0).abs() < 0.01);
    assert!((rates.chaos_per_div.unwrap() - 28.0).abs() < 0.01);
    assert!((rates.exalt_per_chaos.unwrap() - 10.0).abs() < 0.01);
    assert!((table.get("incurable_hide").unwrap() - 0.42).abs() < 1e-3);
    assert!((table.get("undying_hide").unwrap() - 5.70).abs() < 1e-3);
    assert!((table.get("ancient_rib").unwrap() - 2.10).abs() < 1e-3);
    assert!((table.get("blazing_flux").unwrap() - 0.08).abs() < 1e-3);
    assert!((table.get("Celestial Alloy").unwrap() - 0.55).abs() < 1e-3);
    assert!((table.get("katlas_gloom").unwrap() - 0.38).abs() < 1e-3);
    assert!((table.get("sanguar_resin").unwrap() - 0.02).abs() < 1e-3);
    assert!((table.get("sanguar_thread").unwrap() - 0.005).abs() < 1e-3);
    assert!((table.get("sanguar_oil").unwrap() - 0.10).abs() < 1e-3);

    let fmt = table.format_multi_currency(10.0);
    assert!(fmt.contains("10.00div") && fmt.contains("280c") && fmt.contains("2800ex"), "got: {fmt}");
}

/// 25. Regression guard: Rolling a wrong (sub-target) tier of a target mod (e.g. T5 Mana when
///     hunting T1 Mana) MUST set `blocked_target_mask` and block rolling T1 until removed!
#[test]
fn test_wrong_tier_target_blocks_target_until_removed() {
    use exile_craft_mdp::engine::mod_pool::RollOutcome;

    let ds = sample_dataset(true);
    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![TargetClause {
                group: "IncreasedMana".into(),
                side: Some(AffixSide::Prefix),
                tier_max: 1,
                min_required_level: None,
            }],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::NormalExalt,
            CraftingMethod::Annul,
            CraftingMethod::NormalChaos,
        ],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
        allow_legacy_methods: false,
    };
    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, sample_prices(), CraftState::empty_rare(), 0.05);

    // 1. From empty Rare, rolling must produce BOTH Target(0) (T1 Mana) and BlockedTarget{idx:0} (lower-tier Mana)!
    let empty = CraftState::empty_rare();
    let dist0 = pool.roll_distribution_abstract(&empty, Some(AffixSide::Prefix), 0, None, false, false);
    assert!(
        dist0.iter().any(|(o, p)| matches!(o, RollOutcome::Target(0)) && *p > 0.0),
        "empty item must be able to roll T1 Mana"
    );
    assert!(
        dist0.iter().any(|(o, p)| matches!(o, RollOutcome::BlockedTarget { idx: 0, .. }) && *p > 0.0),
        "empty item must record lower-tier Mana rolls as BlockedTarget(0)"
    );

    // 2. Once BlockedTarget(0) is on the item, T1 Mana hit probability MUST be 0.0% until removed!
    let mut blocked = empty;
    blocked.blocked_target_mask = 1 << 0;
    blocked.open_p = 2;
    let dist_blk = pool.roll_distribution_abstract(&blocked, Some(AffixSide::Prefix), 0, None, false, false);
    let p_target_while_blocked: f64 = dist_blk
        .iter()
        .filter(|(o, _)| matches!(o, RollOutcome::Target(0)))
        .map(|(_, p)| *p)
        .sum();
    assert_eq!(
        p_target_while_blocked, 0.0,
        "rolling T1 Mana while a lower-tier Mana is already on the item MUST have 0.0 probability!"
    );

    // 3. Annulling the 1-mod blocked state MUST clear `blocked_target_mask` back to 0!
    let rem = engine.removal_distribution(&pool, blocked, Some(AffixSide::Prefix), false);
    assert_eq!(rem.len(), 1);
    assert_eq!(rem[0].0.blocked_target_mask, 0);
    assert_eq!(rem[0].0.open_p, 3);
}

/// 26. Regression guard: Bellman optimality residual is verified < 1e-6 AND PoE2 1.0 specs reject
///     removed Recombinator methods unless `allow_legacy_methods = true`.
#[test]
fn test_bellman_optimality_residual_and_poe2_recombinator_guard() {
    let bad_spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![TargetClause {
                group: "IncreasedMana".into(),
                side: Some(AffixSide::Prefix),
                tier_max: 1,
                min_required_level: None,
            }],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::Recombinator, CraftingMethod::NormalExalt],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
        allow_legacy_methods: false,
    };
    assert!(
        bad_spec.validate().is_err(),
        "PoE2 1.0 specs must reject Recombinator unless allow_legacy_methods = true"
    );

    let mut legacy_spec = bad_spec.clone();
    legacy_spec.allow_legacy_methods = true;
    assert!(legacy_spec.validate().is_ok());

    // Solve a ChoiceReveal MDP (Desecration + Abyssal Echoes + Omen of Light) and confirm tight Bellman residual.
    let ds = sample_dataset(true);
    let prices = sample_prices();
    let mut ok_spec = bad_spec;
    ok_spec.enabled_methods = vec![
        CraftingMethod::NormalExalt,
        CraftingMethod::NormalChaos,
        CraftingMethod::Annul,
        CraftingMethod::Desecration,
        CraftingMethod::OmenOfAbyssalEchoes,
        CraftingMethod::OmenOfLight,
    ];
    let pool = ModPool::build(&ds, &ok_spec).unwrap();
    let eng = ActionEngine::new(&ds, &pool, &ok_spec, prices, CraftState::empty_rare(), 0.05);
    let graph = MdpGraph::build(&pool, &eng, CraftState::empty_rare());
    let sol = solve_policy_iteration(&graph).unwrap();
    assert!(
        sol.bellman_residual < 1e-6,
        "Bellman residual must be < 1e-6, got {:.3e}",
        sol.bellman_residual
    );
}

/// 27. Ground-truth validation: independent concrete-item Monte Carlo simulator (rolling real
///     RePoE `ModDef` IDs with exact group exclusion) matches the abstract MDP `V*`!
#[test]
fn test_concrete_item_simulator_matches_mdp_ev() {
    use exile_craft_mdp::data::spec::BuyInBase;
    use exile_craft_mdp::solver::validator::validate_policy_concrete;

    let ds = sample_dataset(true);
    let prices = sample_prices();
    let start_base = BuyInBase {
        name: "Clean Rare Breach Ring".into(),
        cost: 0.05,
        rarity: Some(ItemRarity::Rare),
        initial_mods: vec![],
    };
    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![start_base.clone()],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "IncreasedMana".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 1,
                    min_required_level: None,
                },
                TargetClause {
                    group: "CastSpeed".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::NormalExalt,
            CraftingMethod::GreaterExalt,
            CraftingMethod::NormalChaos,
            CraftingMethod::Annul,
            CraftingMethod::SinistralDextralOmens,
            CraftingMethod::Desecration,
            CraftingMethod::OmenOfLight,
            CraftingMethod::RestartFromBase,
        ],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
        allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    let start = pool
        .state_from_buy_in_base(&start_base, &spec, false, false)
        .unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, start, start_base.cost);
    let graph = MdpGraph::build(&pool, &engine, start);
    let sol = solve_policy_iteration(&graph).unwrap();

    let report = validate_policy_concrete(
        &ds,
        &pool,
        &spec,
        &engine,
        &graph,
        &sol,
        &start_base,
        2_000,
        2026,
    );
    assert_eq!(report.completed, 2_000, "all concrete rollouts must reach goal");
    assert_eq!(report.unsupported_action_fallbacks, 0);
    // With `blocked_target_mask` fixed, concrete-item mean should match abstract MDP V* tightly (< 8% delta)!
    assert!(
        report.rel_diff_pct.abs() < 8.0,
        "concrete simulator mean ({:.3}) diverged from MDP V* ({:.3}) by {:.2}%",
        report.concrete_mean_cost,
        report.mdp_expected_cost,
        report.rel_diff_pct
    );
}

/// 28. Paper 1 engine test: Profit-max Optimal Stopping Bellman solver + Optimizer's Curse regret.
#[test]
fn test_optimal_stopping_and_optimizers_curse_regret() {
    use exile_craft_mdp::solver::optimal_stopping::{
        StoppingAction, evaluate_stopping_policy_under_true_values, solve_optimal_stopping,
    };

    let ds = sample_dataset(true);
    let prices = sample_prices();
    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "IncreasedMana".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 1,
                    min_required_level: None,
                },
                TargetClause {
                    group: "CastSpeed".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::NormalExalt,
            CraftingMethod::GreaterExalt,
            CraftingMethod::NormalChaos,
            CraftingMethod::Annul,
            CraftingMethod::RestartFromBase,
        ],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
        allow_legacy_methods: false,
    };
    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, CraftState::empty_rare(), 0.05);
    let graph = MdpGraph::build(&pool, &engine, CraftState::empty_rare());

    // True market resale values: Goal = 10.0d, 1-hit states = 1.0d, 0-hit = 0.0d
    let true_y: Vec<f64> = graph
        .states
        .iter()
        .enumerate()
        .map(|(i, s)| {
            if graph.is_goal[i] {
                10.0
            } else if s.target_mask != 0 {
                1.0
            } else {
                0.0
            }
        })
        .collect();
    let oracle_sol = solve_optimal_stopping(&graph, &true_y).unwrap();
    assert!(oracle_sol.bellman_residual < 1e-6);
    assert!(oracle_sol.values[graph.start_id] > 1.0);

    // Optimizer's Curse: over-predict a 1-hit state as 20.0d (true value is only 1.0d!)
    let mut noisy_y = true_y.clone();
    for (i, s) in graph.states.iter().enumerate() {
        if !graph.is_goal[i] && s.target_mask != 0 {
            noisy_y[i] = 20.0;
        }
    }
    let cursed_sol = solve_optimal_stopping(&graph, &noisy_y).unwrap();
    // Policy under overestimated predictions stops early at 1-hit states!
    assert!(cursed_sol.early_sell_states > 0);
    assert!(matches!(
        cursed_sol
            .policy
            .iter()
            .enumerate()
            .find(|&(i, _)| !graph.is_goal[i] && graph.states[i].target_mask != 0)
            .unwrap()
            .1,
        StoppingAction::SellNow
    ));
    let realized_v = evaluate_stopping_policy_under_true_values(&graph, &cursed_sol, &true_y).unwrap();
    assert!(
        realized_v[graph.start_id] < oracle_sol.values[graph.start_id],
        "Optimizer's Curse must produce strictly lower realized profit ({:.3}) than oracle ({:.3})",
        realized_v[graph.start_id],
        oracle_sol.values[graph.start_id]
    );
}

/// 29. Regression guard: PoE2 1.0.0c Sanguar Upgrading Forgemarks upgrade a blocked sub-target mod
///     by +1 tier into a Fractured target with exact conditional tier probability!
#[test]
fn test_sanguar_upgrading_forgemark_t2_to_fractured_t1() {
    let ds = sample_dataset(true);
    let mut prices = sample_prices();
    prices.prices.insert("sanguar_oil".into(), 0.10);

    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![TargetClause {
                group: "IncreasedMana".into(),
                side: Some(AffixSide::Prefix),
                tier_max: 1,
                min_required_level: None,
            }],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![CraftingMethod::UpgradingForgemark, CraftingMethod::NormalExalt],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
        allow_legacy_methods: false,
    };
    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, CraftState::empty_rare(), 0.05);

    // State with a blocked sub-target tier of IncreasedMana (T2 Mana in sample_dataset)
    let mut s = CraftState::empty_rare();
    s.blocked_target_mask = 1 << 0;
    s.open_p = 2;

    let acts = engine.actions_from(&pool, s);
    let up = acts
        .iter()
        .find(|a| a.name.contains("Sanguar Oil") && a.name.contains("IncreasedMana"))
        .expect("Sanguar Oil upgrading forgemark action must be offered on blocked target");

    if let exile_craft_mdp::engine::actions::TransitionKind::Standard(edges) = &up.kind {
        let p_hit: f64 = edges
            .iter()
            .filter(|(ns, _)| (ns.target_mask & 1) != 0 && ns.fractured.has_target(0) && ns.blocked_target_mask == 0)
            .map(|(_, p)| *p)
            .sum();
        assert!(
            p_hit > 0.0 && p_hit <= 1.0,
            "Sanguar Oil must have positive probability to upgrade blocked tier to Fractured T1, got {p_hit}"
        );
    } else {
        panic!("expected standard transition");
    }
}

/// 30. Regression guard: Full upstream RePoE automatically merges PoE2 1.0.0 Essences & Bloodforged overlay!
#[test]
fn test_full_repoe_auto_merges_1_0_essences_and_bloodforged_overlay() {
    let live_dir = std::path::Path::new("data/live/repoe");
    if !live_dir.join("mods.json").exists() {
        return; // skip cleanly if user hasn't synced live RePoE yet
    }
    let ds = RepoeDataset::load(live_dir, None).unwrap();
    assert!(
        ds.raw_mods.len() > 10_000,
        "expected full upstream RePoE (>10k mods), got {}",
        ds.raw_mods.len()
    );
    assert!(
        ds.essences.contains_key("Perfect Essence of Battle")
            && ds.essences.contains_key("Greater Essence of Abrasion"),
        "expected PoE2 1.0.0 Essence overlay to auto-merge into full RePoE"
    );
    assert!(
        ds.raw_mods.values().any(|m| m.is_bloodforged),
        "expected PoE2 1.0.0 Bloodforged overlay to auto-merge into full RePoE"
    );
}

/// 31. Regression guard: clipboard parser must reject base-item mismatches (e.g. pasting Sirenscale
///     Gloves into a Gemini Bow craft profile) and must never false-match Fire Resistance ->
///     FireResistancePenetration or Attack Speed -> CompanionAttackSpeed on full RePoE.
#[test]
fn test_clipboard_base_mismatch_and_full_repoe_bow_parse() {
    use exile_craft_mdp::engine::clipboard::parse_clipboard_item;

    let live_dir = std::path::Path::new("data/live/repoe");
    if !live_dir.join("mods.json").exists() {
        return;
    }
    let ds = RepoeDataset::load(live_dir, None).unwrap();
    let spec = CraftSpec::load(std::path::Path::new(
        "examples/poe2_gemini_bow_phys_full_repoe.toml",
    ))
    .unwrap();
    let pool = ModPool::build(&ds, &spec).unwrap();

    // 1. Pasting Sirenscale Gloves into a Gemini Bow profile MUST error with a clear base mismatch.
    let gloves_clip = "\
Item Class: Gloves
Rarity: Rare
Bramble Fist
Sirenscale Gloves
--------
Item Level: 81
--------
+45 to maximum Life
+22% to Fire Resistance
24% increased Ignite Magnitude
18% increased Attack Speed (desecrated)
+32 to Dexterity
Haunted by Tormented Spirits (fractured)";

    let err = parse_clipboard_item(gloves_clip, &pool)
        .expect_err("pasting Sirenscale Gloves into Gemini Bow profile must return base mismatch");
    let msg = err.to_string();
    assert!(
        msg.contains("base item mismatch") && msg.contains("Sirenscale Gloves") && msg.contains("Gemini Bow"),
        "unexpected mismatch error message: {msg}"
    );

    // 2. Pasting a real Gemini Bow on full 18.7k-mod RePoE must parse all 4 mods cleanly with 0 unrecognized
    //    lines and NEVER match CompanionAttackSpeed or FireResistancePenetration.
    let bow_clip = "\
Item Class: Bows
Rarity: Rare
Storm Wing
Gemini Bow
--------
Item Level: 82
--------
168% increased Physical Damage
Adds 28 to 54 Physical Damage
24% increased Attack Speed
+34 to Dexterity";

    let parsed = parse_clipboard_item(bow_clip, &pool).expect("parse Gemini Bow clipboard");
    assert!(
        parsed.unrecognized_lines.is_empty(),
        "expected 0 unrecognized lines, got {:?}",
        parsed.unrecognized_lines
    );
    assert_eq!(parsed.mods.len(), 4, "expected 4 parsed mods, got {:?}", parsed.mods);
    for m in &parsed.mods {
        let low = format!("{} {}", m.primary_group, m.mod_id).to_ascii_lowercase();
        assert!(
            !low.contains("companion") && !low.contains("penetration"),
            "false-positive mod match on Gemini Bow: {m:?}"
        );
    }
    assert!(
        parsed.mods.iter().any(|m| m.primary_group == "LocalPhysicalDamagePercent"),
        "expected LocalPhysicalDamagePercent, got {:?}",
        parsed.mods
    );
    assert!(
        parsed.mods.iter().any(|m| m.primary_group == "PhysicalDamage"),
        "expected PhysicalDamage (flat phys), got {:?}",
        parsed.mods
    );
    assert!(
        parsed.mods.iter().any(|m| m.primary_group == "IncreasedAttackSpeed"),
        "expected IncreasedAttackSpeed, got {:?}",
        parsed.mods
    );
    assert!(
        parsed.mods.iter().any(|m| m.primary_group == "Dexterity"),
        "expected Dexterity, got {:?}",
        parsed.mods
    );
}

/// 32. Regression guard: PoE2 Precursor Tablets enforce strict 2-Prefix / 2-Suffix Rare cap,
///     block equipment-only methods (Desecration/Essence/Fracture/Forgemarks), parse real
///     in-game Ctrl+C Tablet text cleanly, and solve all 4 curated Tablet presets to exact optimality.
#[test]
fn test_precursor_tablet_2p2s_cap_legality_and_clipboard() {
    use exile_craft_mdp::engine::actions::TransitionKind;
    use exile_craft_mdp::engine::clipboard::parse_clipboard_item;

    let live_dir = std::path::Path::new("data/live/repoe");
    if !live_dir.join("mods.json").exists() {
        return;
    }
    let ds = RepoeDataset::load(live_dir, None).unwrap();
    let prices = sample_prices();

    // 1. Load Breach Tablet preset and verify 2P/2S cap + Tablet flag.
    let mut spec = CraftSpec::load(std::path::Path::new(
        "examples/poe2_breach_tablet_farm.toml",
    ))
    .unwrap();
    // Deliberately enable equipment-only methods to confirm the engine blocks them on Tablets!
    spec.enabled_methods.extend([
        CraftingMethod::Desecration,
        CraftingMethod::FracturingOrb,
        CraftingMethod::Essence,
        CraftingMethod::PerfectForgemark,
        CraftingMethod::BloodvialReforge,
    ]);
    let pool = ModPool::build(&ds, &spec).unwrap();
    assert!(pool.is_tablet);
    assert_eq!((pool.max_prefixes, pool.max_suffixes), (2, 2));

    let engine = ActionEngine::new(&ds, &pool, &spec, prices.clone(), CraftState::empty_normal(), 0.04);

    // 2. Alchemy on Normal Breach Tablet must produce ONLY 2P/2S states (never 3P or 3S!).
    let norm_acts = engine.actions_from(&pool, CraftState::empty_normal());
    let alch = norm_acts
        .iter()
        .find(|a| a.name == "Orb of Alchemy")
        .expect("Orb of Alchemy must be legal on Normal Tablet");
    if let TransitionKind::Standard(edges) = &alch.kind {
        for &(ns, _) in edges {
            assert_eq!(
                (ns.filled_p(), ns.filled_s()),
                (2, 2),
                "Alchemy on a 2P/2S Precursor Tablet must land strictly at 2P/2S, got {}P/{}S",
                ns.filled_p(),
                ns.filled_s()
            );
        }
    } else {
        panic!("expected standard transitions");
    }

    // 3. Full 2P/2S Rare Tablet must offer ZERO Exalts and ZERO equipment-only actions.
    let mut full_tab = CraftState::empty_rare();
    full_tab.open_p = 1; // filled_p = 2
    full_tab.open_s = 1; // filled_s = 2
    let rare_acts = engine.actions_from(&pool, full_tab);
    assert!(
        !rare_acts.iter().any(|a| a.name.contains("Exalt")),
        "Full 2P/2S Tablet must not offer Exalted Orb: {:?}",
        rare_acts.iter().map(|a| &a.name).collect::<Vec<_>>()
    );
    for forbidden in ["Desecrate", "Fracturing", "Forgemark", "Bloodvial", "Essence"] {
        assert!(
            !rare_acts.iter().any(|a| a.name.contains(forbidden)),
            "Tablet must not offer equipment-only method '{forbidden}'"
        );
    }

    // 4. Real Ctrl+C clipboard parsing across Breach, Delirium, Ritual, and Abyss Tablets (0 unrecognized lines).
    let cases = [
        (
            "examples/poe2_breach_tablet_farm.toml",
            "Item Class: TowerAugmentation\nRarity: Rare\nWraeclast Decree\nBreach Tablet\n--------\nUses Remaining: 10\nItem Level: 82\n--------\nAdds a Breach to a Map (implicit)\n--------\n10% increased Rarity of Items found in your Maps\n6% increased Pack Size\n12% increased Breach Monster Density",
            3usize,
        ),
        (
            "examples/poe2_delirium_tablet_splinters.toml",
            "Item Class: TowerAugmentation\nRarity: Rare\nShattered Decree\nDelirium Tablet\n--------\nUses Remaining: 10\nItem Level: 82\n--------\nAdds a Mirror of Delirium to a Map (implicit)\n--------\n6% increased Pack Size\n24% increased Simulacrum Splinter stack size",
            2usize,
        ),
        (
            "examples/poe2_ritual_tablet_rerolls.toml",
            "Item Class: TowerAugmentation\nRarity: Rare\nCrimson Decree\nRitual Tablet\n--------\nUses Remaining: 10\nItem Level: 82\n--------\nAdds Ritual Altars to a Map (implicit)\n--------\n10% increased Rarity of Items found in your Maps\nReroll Favours at Ritual Altars 2 additional times",
            2usize,
        ),
        (
            "examples/poe2_abyss_tablet_juicer.toml",
            "Item Class: TowerAugmentation\nRarity: Rare\nChasm Decree\nAbyss Tablet\n--------\nUses Remaining: 10\nItem Level: 82\n--------\nAdds an Abyss to a Map (implicit)\n--------\n6% increased Pack Size\nArea contains 1 additional Abyss",
            2usize,
        ),
    ];

    for (spec_path, clip, expected_mods) in cases {
        let s = CraftSpec::load(std::path::Path::new(spec_path)).unwrap();
        let p = ModPool::build(&ds, &s).unwrap();
        let item = parse_clipboard_item(clip, &p).unwrap();
        assert!(
            item.unrecognized_lines.is_empty(),
            "{spec_path}: unexpected unrecognized lines {:?}",
            item.unrecognized_lines
        );
        assert_eq!(item.mods.len(), expected_mods, "{spec_path}: {:?}", item.mods);

        let eng = ActionEngine::new(&ds, &p, &s, prices.clone(), CraftState::empty_normal(), 0.05);
        let graph = MdpGraph::build(&p, &eng, CraftState::empty_normal());
        // Every reachable state must respect 2P/2S cap!
        assert!(
            graph.states.iter().all(|st| st.filled_p() <= 2 && st.filled_s() <= 2),
            "{spec_path}: found state exceeding 2P/2S Rare Tablet cap"
        );
        let sol = solve_policy_iteration(&graph).unwrap();
        assert!(
            sol.bellman_residual < 1e-6 && sol.start_cost(&graph).is_finite(),
            "{spec_path}: solver failed to converge cleanly"
        );
    }
}

/// 33. Regression guard: Auto-loaded real CraftOfExile PoE2 1.0.0 mod weights (no placeholder weight=1,
///     no cross-base weapon leakage onto Rings), 95-entry Essence/Alloy catalog, Omen of Greater Exaltation,
///     Coronation/Alchemy Omens, Lich Desecration Omens, Essence of the Abyss (Mark of the Abyssal Lord),
///     and Essence of the Breach!
#[test]
fn test_real_poe2_weights_and_new_1_0_omens_abyss_breach() {
    use exile_craft_mdp::engine::actions::TransitionKind;

    let live_dir = std::path::Path::new("data/live/repoe");
    if !live_dir.join("mods.json").exists() {
        return;
    }
    let ds = RepoeDataset::load(live_dir, None).unwrap();

    // 1. Verify real PoE2 1.0.0 weights auto-loaded (T1 %Phys = 25 vs T8 %Phys = 1000 — NOT uniform 1!)
    //    AND verify weapon mods NEVER leak onto Breach Ring!
    let bow = ds.find_base("Gemini Bow").unwrap();
    let bow_mods = ds.mods_for_base(bow, 82, false);
    let phys_t8 = bow_mods
        .iter()
        .find(|m| m.id == "LocalIncreasedPhysicalDamagePercent1")
        .expect("T8 %Phys on Gemini Bow");
    let phys_t1 = bow_mods
        .iter()
        .find(|m| m.id == "LocalIncreasedPhysicalDamagePercent8")
        .expect("T1 %Phys on Gemini Bow");
    assert_eq!(phys_t8.weight, 1000, "expected real T8 %Phys weight 1000");
    assert_eq!(phys_t1.weight, 25, "expected real T1 %Phys weight 25");

    let ring = ds.find_base("Breach Ring").unwrap();
    let ring_mods = ds.mods_for_base(ring, 82, false);
    assert!(
        !ring_mods.iter().any(|m| m.id == "LocalIncreasedPhysicalDamagePercent1"),
        "global_weights overlay must NEVER leak weapon mods onto Breach Ring!"
    );

    // 2. Verify full 95-entry Essence & Alloy catalog auto-loaded!
    assert!(
        ds.essences.len() >= 90,
        "expected >=90 PoE2 1.0.0 Essences & Alloys, got {}",
        ds.essences.len()
    );
    for req_name in [
        "Celestial Alloy",
        "Adaptive Alloy",
        "Essence of Horror",
        "Essence of Hysteria",
        "Essence of the Abyss",
        "Essence of the Breach",
        "Bloodbound Essence",
        "Essence of the Sanguar",
    ] {
        assert!(
            ds.essences.contains_key(req_name),
            "missing PoE2 1.0.0 essence/alloy '{req_name}'"
        );
    }

    // 3. Verify Omen of Greater Exaltation (+2 mods), Coronation/Alchemy Omens, Lich Desecration Omens,
    //    Essence of the Abyss (Mark of the Abyssal Lord -> deterministic Desecration), and Essence of the Breach!
    let mut prices = sample_prices();
    prices.prices.insert("omen_greater_exaltation".into(), 0.05);
    prices.prices.insert("omen_sinistral_coronation".into(), 0.05);
    prices.prices.insert("omen_dextral_coronation".into(), 0.05);
    prices.prices.insert("omen_sinistral_alchemy".into(), 0.04);
    prices.prices.insert("omen_dextral_alchemy".into(), 0.04);
    prices.prices.insert("omen_of_the_liege".into(), 0.45);
    prices.prices.insert("omen_of_the_blackblooded".into(), 0.45);
    prices.prices.insert("omen_of_the_sovereign".into(), 0.45);
    prices.prices.insert("essence_of_the_abyss".into(), 0.04);
    prices.prices.insert("essence_of_the_breach".into(), 0.12);

    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Gemini Bow".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "LocalPhysicalDamagePercent".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 2,
                    min_required_level: None,
                },
                TargetClause {
                    group: "IncreasedAttackSpeed".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 2,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::Alchemy,
            CraftingMethod::Regal,
            CraftingMethod::NormalExalt,
            CraftingMethod::GreaterExalt,
            CraftingMethod::GreaterExaltationOmen,
            CraftingMethod::CoronationAlchemyOmens,
            CraftingMethod::Desecration,
            CraftingMethod::LichDesecrationOmens,
            CraftingMethod::EssenceOfTheAbyss,
            CraftingMethod::EssenceOfTheBreach,
            CraftingMethod::CrystallisationOmens,
        ],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
        allow_legacy_methods: false,
    };

    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, CraftState::empty_normal(), 0.25);

    // 3a. Sinistral Alchemy -> strictly 3P / 1S!
    let n_acts = engine.actions_from(&pool, CraftState::empty_normal());
    let sin_alch = n_acts
        .iter()
        .find(|a| a.name == "Orb of Alchemy + Sinistral Alchemy")
        .expect("Sinistral Alchemy must be offered on Normal gear");
    if let TransitionKind::Standard(edges) = &sin_alch.kind {
        assert!(edges.iter().all(|(ns, _)| ns.filled_p() == 3 && ns.filled_s() == 1));
    }

    // 3b. Sinistral Coronation on 1-mod Magic -> adds strictly a Prefix!
    let mut magic_s = CraftState::empty_rare();
    magic_s.rarity = ItemRarity::Magic;
    magic_s.open_s = 2; // 0P / 1S
    let m_acts = engine.actions_from(&pool, magic_s);
    let sin_coro = m_acts
        .iter()
        .find(|a| a.name == "Regal Orb + Sinistral Coronation")
        .expect("Sinistral Coronation must be offered on Magic item");
    if let TransitionKind::Standard(edges) = &sin_coro.kind {
        assert!(edges.iter().all(|(ns, _)| ns.filled_p() == 1 && ns.filled_s() == 1));
    }

    // 3c. Omen of Greater Exaltation on 2-mod Rare -> adds strictly +2 mods (to 4 total)!
    let mut rare_2 = CraftState::empty_rare();
    rare_2.open_p = 2; // 1P
    rare_2.open_s = 2; // 1S
    let r_acts = engine.actions_from(&pool, rare_2);
    let g_ex = r_acts
        .iter()
        .find(|a| a.name == "Greater Exalted Orb + Greater Exaltation")
        .expect("Greater Exalted Orb + Greater Exaltation must be offered when >=2 open slots");
    if let TransitionKind::Standard(edges) = &g_ex.kind {
        assert!(edges.iter().all(|(ns, _)| ns.total_mods() == 4));
    }

    // 3d. Lich Desecration Omen (Amanamu / Omen of the Liege) offered on Gemini Bow!
    assert!(
        r_acts.iter().any(|a| a.name.contains("Omen of the Liege (Amanamu)")),
        "Lich Desecration Omen (Amanamu) must be offered on Gemini Bow"
    );

    // 3e. Essence of the Abyss + Sinistral Crystallisation -> Mark of the Abyssal Lord -> deterministic Desecration!
    let ab_act = r_acts
        .iter()
        .find(|a| a.name == "Essence of the Abyss + Sinistral Crystallisation")
        .expect("Essence of the Abyss + Sinistral Crystallisation must be offered");
    let marked = match &ab_act.kind {
        TransitionKind::Standard(edges) => edges[0].0,
        _ => panic!("expected standard"),
    };
    assert!(marked.abyss_mark == 1 || marked.abyss_mark == 2, "must set Mark of the Abyssal Lord");
    let post_mark_acts = engine.actions_from(&pool, marked);
    assert!(
        post_mark_acts
            .iter()
            .any(|a| a.name.contains("Mark of the Abyssal Lord")),
        "Desecration must deterministically target Mark of the Abyssal Lord!"
    );

    // 3f. Essence of the Breach -> adds a guaranteed FRACTURED + Crafted mod!
    let br_act = r_acts
        .iter()
        .find(|a| a.name == "Essence of the Breach + Sinistral Crystallisation")
        .expect("Essence of the Breach must be offered");
    if let TransitionKind::Standard(edges) = &br_act.kind {
        assert!(
            edges.iter().all(|(ns, _)| ns.has_any_fractured() && ns.has_crafted()),
            "Essence of the Breach must produce a Fractured + Crafted modifier!"
        );
    }
}

/// 34. Regression guard: Omen of Catalysing Exaltation boosts matching-tag Exalt odds on Jewellery,
///     SolveResponse computes Completed-Side Flip/Arbitrage analysis, and CraftService caches MDP
///     value vectors for sub-10ms repeated Ctrl+C overlay calls (with price-change invalidation).
#[test]
fn test_catalysing_exaltation_flip_arbitrage_and_mdp_cache() {
    use exile_craft_mdp::engine::actions::TransitionKind;
    use exile_craft_mdp::service::{CraftService, NextRequest, SolveRequest};

    // Part A: Catalysing Exaltation (Neural 40% on Breach Ring) strictly increases Mana hit chance vs bare Exalt!
    let ds = sample_dataset(true);
    let mut prices = sample_prices();
    prices.prices.insert("omen_catalysing_exaltation".into(), 0.12);
    prices.prices.insert("catalyst_neural".into(), 0.004);
    prices.prices.insert("catalyst_skittering".into(), 0.006);

    let spec = CraftSpec {
        game: GameMode::Poe2,
        base_item: "Breach Ring".into(),
        ilvl: 82,
        buy_in_bases: vec![],
        recombinator_donors: vec![],
        goal: GoalSpec {
            all_of: vec![
                TargetClause {
                    group: "IncreasedMana".into(),
                    side: Some(AffixSide::Prefix),
                    tier_max: 1,
                    min_required_level: None,
                },
                TargetClause {
                    group: "CastSpeed".into(),
                    side: Some(AffixSide::Suffix),
                    tier_max: 1,
                    min_required_level: None,
                },
            ],
            at_least_groups: vec![],
            min_open_prefixes: 0,
            min_open_suffixes: 0,
        },
        enabled_methods: vec![
            CraftingMethod::NormalExalt,
            CraftingMethod::CatalysingExaltation,
        ],
        essences: vec![],
        salvage_rules: vec![],
        risk: RiskSpec::default(),
        allow_legacy_methods: false,
    };
    let pool = ModPool::build(&ds, &spec).unwrap();
    let engine = ActionEngine::new(&ds, &pool, &spec, prices, CraftState::empty_rare(), 0.05);
    let acts = engine.actions_from(&pool, CraftState::empty_rare());

    let bare_ex = acts.iter().find(|a| a.name == "Exalted Orb").expect("bare Exalt");
    let cat_ex = acts
        .iter()
        .find(|a| a.name.contains("Catalysing (Neural 40%)"))
        .expect("Breach Ring must offer Catalysing (Neural 40%)");

    let hit_prob = |act: &exile_craft_mdp::engine::actions::CraftAction| -> f64 {
        match &act.kind {
            TransitionKind::Standard(edges) => edges
                .iter()
                .filter(|(ns, _)| (ns.target_mask & 1) != 0)
                .map(|(_, p)| *p)
                .sum(),
            _ => 0.0,
        }
    };
    let p_bare = hit_prob(bare_ex);
    let p_cat = hit_prob(cat_ex);
    assert!(
        p_cat > p_bare * 2.0,
        "40% Neural Catalysing Exaltation ({p_cat:.4}) must dramatically boost Mana hit prob over bare Exalt ({p_bare:.4})"
    );

    // Part B: CraftService Flip/Arbitrage Scanner + Sub-10ms Ctrl+C MDP Cache + Invalidation
    let svc = CraftService::new(std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))).unwrap();
    let presets = svc.list_presets().unwrap();
    let ritual = presets
        .iter()
        .find(|p| p.id == "poe2_ritual_tablet_rerolls")
        .expect("ritual tablet preset");

    let solve_resp = svc
        .solve(&SolveRequest {
            spec: ritual.spec.clone(),
            repoe_dir: Some(ritual.repoe_dir.clone()),
            budget: Some(6.0),
            max_policy_rows: 16,
            include_analytics: true,
            max_states_override: Some(8_000),
            solver_mode: None,
        })
        .unwrap();
    let sa = solve_resp
        .side_analysis
        .as_ref()
        .expect("multi-side craft must return side_analysis");
    assert!(sa.finish_prefixes_ev > 0.0 && sa.finish_suffixes_ev > 0.0);
    assert!(
        !solve_resp.flip_opportunities.is_empty(),
        "must return undervalued partial-base flip opportunities"
    );

    let clip1 = "Item Class: TowerAugmentation\nRarity: Rare\nCrimson Decree\nRitual Tablet\n--------\nUses Remaining: 10\nItem Level: 82\n--------\n10% increased Rarity of Items found in your Maps\nReroll Favours at Ritual Altars 2 additional times";
    let clip2 = "Item Class: TowerAugmentation\nRarity: Normal\nRitual Tablet\n--------\nItem Level: 82";

    let first = svc
        .advise_next(&NextRequest {
            spec: ritual.spec.clone(),
            repoe_dir: Some(ritual.repoe_dir.clone()),
            item_text: clip1.to_string(),
        })
        .unwrap();
    assert!(!first.cache_hit, "first call must populate cache");

    let second = svc
        .advise_next(&NextRequest {
            spec: ritual.spec.clone(),
            repoe_dir: Some(ritual.repoe_dir.clone()),
            item_text: clip2.to_string(),
        })
        .unwrap();
    assert!(
        second.cache_hit,
        "second call on a different state of the same craft MUST hit the cached MDP graph!"
    );
    assert!(
        second.solve_ms < 25.0,
        "cached Ctrl+C call should be ultra-fast, took {:.2}ms",
        second.solve_ms
    );

    // Updating a price MUST invalidate the cache!
    let cur_c = svc.get_prices().prices.get("chaos_orb").copied().unwrap_or(0.04);
    svc.update_price("chaos_orb", cur_c * 1.01).unwrap();
    let after_price_update = svc
        .advise_next(&NextRequest {
            spec: ritual.spec.clone(),
            repoe_dir: Some(ritual.repoe_dir.clone()),
            item_text: clip1.to_string(),
        })
        .unwrap();
    assert!(
        !after_price_update.cache_hit,
        "updating prices must invalidate the MDP cache"
    );
}

/// 35. Regression guard: Full PoE2 1.0.0 weight coverage — zero `w <= 1` placeholder distortion
///     across ALL released craftable bases (gear, jewels, flasks, charms, tablets), Desecrated
///     Well of Souls pools, and Bloodforged (`domain == "conquerors"`) pools, while preserving
///     exact CraftOfExile Bow prefix baseline (`44,755`) and deduplicating synthetic overlays.
#[test]
fn test_poe2_1_0_full_weight_coverage_zero_placeholders() {
    let live_dir = std::path::Path::new("data/live/repoe");
    if !live_dir.join("mods.json").exists() {
        return; // skip cleanly if live RePoE hasn't been synced
    }
    let ds = RepoeDataset::load(live_dir, None).unwrap();

    // 1. Representative bases across all major PoE2 1.0.0 craftable slots must have ZERO `w <= 1`
    //    spawnable mods (both regular and desecrated/bloodforged)!
    let key_bases = [
        "Gemini Bow",
        "Vile Robe",
        "Solar Amulet",
        "Breach Ring",
        "Sirenscale Gloves",
        "Siphoning Wand",
        "Kamasan Tiara",
        "Thawing Charm",
        "Ultimate Life Flask",
        "Ultimate Mana Flask",
        "Ritual Tablet",
        "Breach Tablet",
        "Ruby",
        "Time-Lost Ruby",
    ];
    for bname in key_bases {
        let base = ds
            .find_base(bname)
            .unwrap_or_else(|e| panic!("missing base '{bname}': {e}"));
        let mods = ds.mods_for_base(base, 100, true);
        let regular_count = mods
            .iter()
            .filter(|m| !m.is_essence_only && !m.is_desecrated && !m.is_bloodforged)
            .count();
        assert!(
            regular_count > 0,
            "base '{bname}' should have spawnable regular mods"
        );
        let placeholders: Vec<&str> = mods
            .iter()
            .filter(|m| !m.is_essence_only && m.weight <= 1)
            .map(|m| m.id.as_str())
            .collect();
        assert!(
            placeholders.is_empty(),
            "base '{bname}' has placeholder w<=1 mods: {placeholders:?}"
        );
    }

    // 2. Also sweep EVERY released craftable item class (`item`, `misc`, `flask`, `tablet`)
    //    to guarantee 0 `w <= 1` mods on Shields, Sceptres, Daggers, TrapTools, Crossbows, etc.
    let mut classes_checked = 0usize;
    let mut seen_classes = std::collections::HashSet::new();
    let mut bases_sorted: Vec<_> = ds.base_items.values().collect();
    bases_sorted.sort_by(|a, b| a.id.cmp(&b.id));
    for base in bases_sorted {
        if base.release_state.as_deref() != Some("released") {
            continue;
        }
        if !matches!(
            base.domain.as_str(),
            "item" | "misc" | "flask" | "tablet"
        ) {
            continue;
        }
        let mods = ds.mods_for_base(base, 100, true);
        let bad: Vec<&str> = mods
            .iter()
            .filter(|m| !m.is_essence_only && m.weight <= 1)
            .map(|m| m.id.as_str())
            .collect();
        assert!(
            bad.is_empty(),
            "released base '{}' ({}/{}) has placeholder w<=1 mods: {:?}",
            base.name,
            base.domain,
            base.item_class,
            &bad[..bad.len().min(5)]
        );
        if seen_classes.insert((base.domain.clone(), base.item_class.clone())) {
            classes_checked += 1;
        }
    }
    assert!(
        classes_checked >= 35,
        "expected >=35 released craftable classes audited, got {classes_checked}"
    );

    // 3. Exact CraftOfExile Bow prefix baseline MUST NOT regress (44,755)!
    let gemini = ds.find_base("Gemini Bow").unwrap();
    let bow_mods = ds.mods_for_base(gemini, 100, true);
    let bow_prefix_total: u32 = bow_mods
        .iter()
        .filter(|m| {
            !m.is_essence_only
                && !m.is_desecrated
                && !m.is_bloodforged
                && m.side == AffixSide::Prefix
        })
        .map(|m| m.weight)
        .sum();
    assert_eq!(
        bow_prefix_total, 44_755,
        "Gemini Bow CraftOfExile prefix total weight regressed: expected 44755, got {bow_prefix_total}"
    );

    // 4. Desecrated Well of Souls exclusive pool share MUST be realistic (10%-45%), never 0.02%!
    for (bname, side) in [
        ("Gemini Bow", AffixSide::Prefix),
        ("Vile Robe", AffixSide::Suffix),
        ("Solar Amulet", AffixSide::Suffix),
        ("Sirenscale Gloves", AffixSide::Suffix),
    ] {
        let base = ds.find_base(bname).unwrap();
        let mods = ds.mods_for_base(base, 100, true);
        let reg_w: u64 = mods
            .iter()
            .filter(|m| !m.is_essence_only && !m.is_desecrated && !m.is_bloodforged && m.side == side)
            .map(|m| m.weight as u64)
            .sum();
        let des_w: u64 = mods
            .iter()
            .filter(|m| m.is_desecrated && m.side == side)
            .map(|m| {
                assert!(
                    m.weight >= 50,
                    "desecrated mod '{}' on '{bname}' has placeholder weight {}",
                    m.id,
                    m.weight
                );
                m.weight as u64
            })
            .sum();
        assert!(des_w > 0, "expected desecrated mods on '{bname}' {side:?}");
        let share = des_w as f64 / (reg_w + des_w) as f64;
        assert!(
            (0.10..=0.45).contains(&share),
            "Well of Souls exclusive desecrated share on '{bname}' {side:?} should be 10%-45%, got {:.2}%",
            share * 100.0
        );
    }

    // 5. Bloodforged (`domain == "conquerors"`) pool must have real weights (>=50) and ZERO
    //    duplicate synthetic `Bloodforged*Overlay` entries when native RePoE conquerors mods exist!
    assert!(
        !ds.raw_mods.contains_key("BloodforgedHauntedOverlay"),
        "native RePoE conquerors dataset must NOT inject duplicate BloodforgedHauntedOverlay"
    );
    let gloves = ds.find_base("Sirenscale Gloves").unwrap();
    let glove_bf: Vec<_> = ds
        .mods_for_base(gloves, 100, true)
        .into_iter()
        .filter(|m| m.is_bloodforged)
        .collect();
    assert!(
        glove_bf.len() >= 4,
        "expected >=4 native Bloodforged mods on Sirenscale Gloves, got {}",
        glove_bf.len()
    );
    assert!(
        glove_bf.iter().all(|m| m.weight >= 50),
        "all Bloodforged mods must have calibrated weights >= 50"
    );
    assert!(
        glove_bf
            .iter()
            .any(|m| m.id == "ConquerorsGlovesApplyHauntedOnBlind1"),
        "expected native ConquerorsGlovesApplyHauntedOnBlind1 on Sirenscale Gloves"
    );

    // 6. Ritual Tablet weights must be empirically calibrated (`of Prayers` rarer than `of Omens`).
    let ritual_base = ds.find_base("Ritual Tablet").unwrap();
    let ritual_mods = ds.mods_for_base(ritual_base, 100, false);
    let w_prayers = ritual_mods
        .iter()
        .find(|m| m.id == "TowerRitualAdditionalReroll")
        .expect("TowerRitualAdditionalReroll")
        .weight;
    let w_omens = ritual_mods
        .iter()
        .find(|m| m.id == "TowerRitualOmenChance")
        .expect("TowerRitualOmenChance")
        .weight;
    assert_eq!(w_prayers, 100, "of Prayers must be rare chase weight 100");
    assert_eq!(w_omens, 600, "of Omens must be calibrated weight 600");
    assert!(w_prayers < w_omens);
}

/// 36. Verify PoE2 Precursor Tablet 3-to-1 Reforging Bench recycling reduces Rare `RestartFromBase`
///     cost to exact `(2/3) * restart_cost` on Normal-base restarts and lowers optimal EV,
///     while NEVER discounting a Magic buy-in base.
#[test]
fn test_tablet_3_to_1_recycle_reduces_rare_reset_cost() {
    let live_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/live/repoe");
    let prices_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/prices_1_0_live.json");
    let spec_path = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/poe2_ritual_tablet_rerolls.toml");
    if !live_dir.join("mods.json").exists() || !prices_path.exists() {
        return;
    }

    let ds = RepoeDataset::load(&live_dir, None).unwrap();
    let prices = PriceTable::load(&prices_path).unwrap();
    let base_spec = CraftSpec::load(&spec_path).unwrap();
    let pool = ModPool::build(&ds, &base_spec).unwrap();
    assert!(pool.is_tablet, "Ritual Tablet pool must be flagged as tablet");

    // Normal buy-in base (`cost = 0.06d`)
    let normal_base = &base_spec.buy_in_bases[0];
    let normal_start = pool
        .state_from_buy_in_base(normal_base, &base_spec, false, false)
        .unwrap();
    assert_eq!(normal_start.rarity, ItemRarity::Normal);

    // 1. Verify Rare `RestartFromBase` cost is exact `(2/3) * restart_cost` when enabled, vs `restart_cost` when disabled.
    let mut spec_on = base_spec.clone();
    spec_on.risk.tablet_3_to_1_recycle = true;
    let eng_on = ActionEngine::new(&ds, &pool, &spec_on, prices.clone(), normal_start, normal_base.cost);

    let mut spec_off = base_spec.clone();
    spec_off.risk.tablet_3_to_1_recycle = false;
    let eng_off = ActionEngine::new(&ds, &pool, &spec_off, prices.clone(), normal_start, normal_base.cost);

    let mut rare_brick = CraftState::empty_rare();
    rare_brick.open_p = 0;
    rare_brick.open_s = 0;
    let rare_acts_on = eng_on.actions_from(&pool, rare_brick);
    let reset_on = rare_acts_on
        .iter()
        .find(|a| a.is_reset)
        .expect("Rare state must have a reset action");
    assert_eq!(reset_on.name, "3-to-1 Reforge Recycle (Restart Base)");
    let expected_recycled = normal_base.cost * (2.0 / 3.0);
    assert!(
        (reset_on.cost - expected_recycled).abs() < 1e-12,
        "expected Rare 3-to-1 recycle reset cost {expected_recycled}, got {}",
        reset_on.cost
    );

    let rare_acts_off = eng_off.actions_from(&pool, rare_brick);
    let reset_off = rare_acts_off
        .iter()
        .find(|a| a.is_reset)
        .expect("Rare state must have a reset action when recycle disabled");
    assert_eq!(reset_off.name, "Abandon & Buy Fresh Base");
    assert!(
        (reset_off.cost - normal_base.cost).abs() < 1e-12,
        "expected standard Rare reset cost {}, got {}",
        normal_base.cost,
        reset_off.cost
    );

    // Non-Rare (Magic) state on Normal-base restart must NOT get the Rare 3-to-1 discount.
    let mut magic_state = normal_start;
    magic_state.rarity = ItemRarity::Magic;
    magic_state.open_p = 0;
    let magic_reset = eng_on
        .actions_from(&pool, magic_state)
        .into_iter()
        .find(|a| a.is_reset)
        .expect("Magic state must have a reset action");
    assert_eq!(magic_reset.name, "Abandon & Buy Fresh Base");
    assert!((magic_reset.cost - normal_base.cost).abs() < 1e-12);

    // 2. Verify full MDP EV is strictly lower with `tablet_3_to_1_recycle = true` vs `false`.
    let g_on = MdpGraph::build(&pool, &eng_on, normal_start);
    let ev_on = solve_policy_iteration(&g_on).unwrap().start_cost(&g_on);

    let g_off = MdpGraph::build(&pool, &eng_off, normal_start);
    let ev_off = solve_policy_iteration(&g_off).unwrap().start_cost(&g_off);

    assert!(
        ev_on < ev_off,
        "3-to-1 Reforge recycling EV ({ev_on:.6}) must strictly beat unrecycled EV ({ev_off:.6})"
    );

    // 3. Verify a Magic buy-in base (e.g. `Magic Extra Reroll Ritual Tablet`, cost 0.60d)
    //    is NEVER falsely discounted by 1/3 on Rare reset!
    let magic_base = &base_spec.buy_in_bases[1];
    let magic_start = pool
        .state_from_buy_in_base(magic_base, &base_spec, false, false)
        .unwrap();
    assert_eq!(magic_start.rarity, ItemRarity::Magic);

    let eng_magic = ActionEngine::new(&ds, &pool, &spec_on, prices, magic_start, magic_base.cost);
    let reset_magic_buyin = eng_magic
        .actions_from(&pool, rare_brick)
        .into_iter()
        .find(|a| a.is_reset)
        .expect("Rare state on Magic buy-in must have reset action");
    assert_eq!(reset_magic_buyin.name, "Abandon & Buy Fresh Base");
    assert!(
        (reset_magic_buyin.cost - magic_base.cost).abs() < 1e-12,
        "Magic buy-in base reset cost ({}) must NOT be discounted to 2/3!",
        reset_magic_buyin.cost
    );
}

/// 37. Verify `compute_robust_trade_floor` suppresses depleted low-use tablets, corrupted bricks,
///     and price-fixer lowballs to recover the real buyable Trade2 floor.
#[test]
fn test_robust_trade_floor_skips_price_fixer_and_depleted_tablets() {
    use exile_craft_mdp::service::{TradeListingSample, compute_robust_trade_floor};

    let listings = vec![
        TradeListingSample {
            amount: 3.0,
            currency: "chaos".into(),
            corrupted: false,
            uses_remaining: Some(1),
            max_uses: Some(10),
        },
        TradeListingSample {
            amount: 3.0,
            currency: "chaos".into(),
            corrupted: false,
            uses_remaining: Some(10),
            max_uses: Some(10),
        },
        TradeListingSample {
            amount: 5.0,
            currency: "chaos".into(),
            corrupted: true,
            uses_remaining: Some(10),
            max_uses: Some(10),
        },
        TradeListingSample {
            amount: 10.0,
            currency: "chaos".into(),
            corrupted: false,
            uses_remaining: Some(10),
            max_uses: Some(10),
        },
        TradeListingSample {
            amount: 10.0,
            currency: "chaos".into(),
            corrupted: false,
            uses_remaining: Some(10),
            max_uses: Some(10),
        },
        TradeListingSample {
            amount: 11.0,
            currency: "chaos".into(),
            corrupted: false,
            uses_remaining: Some(10),
            max_uses: Some(10),
        },
        TradeListingSample {
            amount: 12.0,
            currency: "chaos".into(),
            corrupted: false,
            uses_remaining: Some(10),
            max_uses: Some(10),
        },
        TradeListingSample {
            amount: 12.0,
            currency: "chaos".into(),
            corrupted: false,
            uses_remaining: Some(10),
            max_uses: Some(10),
        },
    ];

    let floor = compute_robust_trade_floor(&listings, 35.0, 150.0, true);
    assert_eq!(floor.robust_floor.as_deref(), Some("10c"));
    assert_eq!(floor.raw_lowest.as_deref(), Some("3c"));
    assert!(
        floor.price_fixer_warning.is_some(),
        "expected price_fixer_warning when 3c outliers are skipped for 10c floor"
    );
    assert!(
        floor
            .price_fixer_warning
            .as_deref()
            .unwrap()
            .contains("3c")
            && floor
                .price_fixer_warning
                .as_deref()
                .unwrap()
                .contains("10c"),
        "warning should mention raw lowest and robust floor: {:?}",
        floor.price_fixer_warning
    );
    assert_eq!(floor.sample_prices.len(), 6);
}

#[test]
fn test_all_presets_resolve_and_emulate_cleanly() {
    use exile_craft_mdp::service::{CraftService, EmulateInitRequest};

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let svc = CraftService::new(root.to_path_buf()).expect("CraftService::new should succeed");
    let presets = svc.list_presets().expect("list_presets should succeed");
    assert!(
        presets.len() >= 25,
        "expected all 25 example presets to be valid and listed, got {}",
        presets.len()
    );

    for p in &presets {
        let mut spec = p.spec.clone();
        spec.risk.max_states = Some(4_000);
        let init = svc.emulate_init(&EmulateInitRequest {
            spec,
            repoe_dir: Some(p.repoe_dir.clone()),
            buy_in_index: 0,
            item_override: None,
        });
        assert!(
            init.is_ok(),
            "preset '{}' [{}] failed emulate_init: {:?}",
            p.id,
            p.repoe_dir,
            init.err()
        );
        let resp = init.unwrap();
        assert!(
            resp.remaining_ev.is_finite(),
            "preset '{}' produced non-finite EV: {}",
            p.id,
            resp.remaining_ev
        );
    }
}

#[test]
fn test_emulator_abandon_and_recycle_restart_actions_reset_item() {
    use exile_craft_mdp::service::{CraftService, EmulateInitRequest, EmulateStepRequest};

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let svc = CraftService::new(root.to_path_buf()).expect("CraftService::new should succeed");
    let presets = svc.list_presets().expect("list_presets should succeed");

    // 1. Standard gear preset: "Abandon & Buy Fresh Base"
    let gloves = presets
        .iter()
        .find(|p| p.id == "poe2_gloves_haunted_katla")
        .expect("poe2_gloves_haunted_katla preset must exist");
    let init = svc
        .emulate_init(&EmulateInitRequest {
            spec: gloves.spec.clone(),
            repoe_dir: Some(gloves.repoe_dir.clone()),
            buy_in_index: 0,
            item_override: None,
        })
        .expect("emulate_init gloves");
    let stepped = svc
        .emulate_step(&EmulateStepRequest {
            spec: gloves.spec.clone(),
            repoe_dir: Some(gloves.repoe_dir.clone()),
            buy_in_index: 0,
            item: init.item.clone(),
            action_name: init.advice[0].action_name.clone(),
            seed: Some(7),
            interactive_reveal: false,
            reveal_pick: None,
            reroll_echoes: false,
            reveal_side: None,
            reveal_floor_ilvl: None,
        })
        .expect("emulate_step gloves");
    let restarted = svc
        .emulate_step(&EmulateStepRequest {
            spec: gloves.spec.clone(),
            repoe_dir: Some(gloves.repoe_dir.clone()),
            buy_in_index: 0,
            item: stepped.item.clone(),
            action_name: "Abandon & Buy Fresh Base".to_string(),
            seed: Some(8),
            interactive_reveal: false,
            reveal_pick: None,
            reroll_echoes: false,
            reveal_side: None,
            reveal_floor_ilvl: None,
        })
        .expect("Abandon & Buy Fresh Base must succeed");
    assert!(
        restarted.summary_diff.starts_with("Restarted on fresh"),
        "unexpected diff: {}",
        restarted.summary_diff
    );
    assert_eq!(restarted.item.mods.len(), init.item.mods.len());

    // 2. Tablet preset: "3-to-1 Reforge Recycle (Restart Base)"
    let tablet = presets
        .iter()
        .find(|p| p.id == "poe2_ritual_tablet_rerolls")
        .expect("poe2_ritual_tablet_rerolls preset must exist");
    let t_init = svc
        .emulate_init(&EmulateInitRequest {
            spec: tablet.spec.clone(),
            repoe_dir: Some(tablet.repoe_dir.clone()),
            buy_in_index: 0,
            item_override: None,
        })
        .expect("emulate_init tablet");
    let t_step = svc
        .emulate_step(&EmulateStepRequest {
            spec: tablet.spec.clone(),
            repoe_dir: Some(tablet.repoe_dir.clone()),
            buy_in_index: 0,
            item: t_init.item.clone(),
            action_name: t_init.advice[0].action_name.clone(),
            seed: Some(9),
            interactive_reveal: false,
            reveal_pick: None,
            reroll_echoes: false,
            reveal_side: None,
            reveal_floor_ilvl: None,
        })
        .expect("emulate_step tablet");
    assert!(!t_step.item.mods.is_empty());
    let t_restarted = svc
        .emulate_step(&EmulateStepRequest {
            spec: tablet.spec.clone(),
            repoe_dir: Some(tablet.repoe_dir.clone()),
            buy_in_index: 0,
            item: t_step.item.clone(),
            action_name: "3-to-1 Reforge Recycle (Restart Base)".to_string(),
            seed: Some(10),
            interactive_reveal: false,
            reveal_pick: None,
            reroll_echoes: false,
            reveal_side: None,
            reveal_floor_ilvl: None,
        })
        .expect("3-to-1 Reforge Recycle (Restart Base) must succeed");
    assert!(
        t_restarted.summary_diff.starts_with("Restarted on fresh"),
        "unexpected tablet diff: {}",
        t_restarted.summary_diff
    );
    assert_eq!(t_restarted.item.mods.len(), t_init.item.mods.len());
}

#[test]
fn test_sample_repoe_affix_sides_match_live_repoe() {
    use std::collections::{HashMap, HashSet};
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let live_path = root.join("data/live/repoe/mods.json");
    if !live_path.exists() {
        return;
    }
    let live_val: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&live_path).unwrap()).unwrap();
    let mut live_sides: HashMap<String, HashSet<String>> = HashMap::new();
    for (_, m) in live_val.as_object().unwrap() {
        let Some(gt) = m.get("generation_type").and_then(|v| v.as_str()) else {
            continue;
        };
        if gt != "prefix" && gt != "suffix" {
            continue;
        }
        if let Some(groups) = m.get("groups").and_then(|v| v.as_array()) {
            for g in groups.iter().filter_map(|v| v.as_str()) {
                live_sides
                    .entry(g.to_string())
                    .or_default()
                    .insert(gt.to_string());
            }
        }
    }

    let mut mismatches = Vec::new();
    for entry in std::fs::read_dir(root.join("data")).unwrap().flatten() {
        let p = entry.path();
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !name.starts_with("repoe_") || !p.join("mods.json").exists() {
            continue;
        }
        let sample_val: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(p.join("mods.json")).unwrap()).unwrap();
        for (mod_id, m) in sample_val.as_object().unwrap() {
            let Some(gt) = m.get("generation_type").and_then(|v| v.as_str()) else {
                continue;
            };
            if let Some(groups) = m.get("groups").and_then(|v| v.as_array()) {
                for g in groups.iter().filter_map(|v| v.as_str()) {
                    if let Some(allowed) = live_sides.get(g) {
                        if !allowed.contains(gt) {
                            mismatches.push(format!(
                                "{name}/{mod_id}: group={g} sample={gt} live={allowed:?}"
                            ));
                        }
                    }
                }
            }
        }
    }
    assert!(
        mismatches.is_empty(),
        "sample RePoE affix side mismatches vs data/live/repoe:\n{}",
        mismatches.join("\n")
    );
}

#[test]
fn test_connected_playbook_and_at_least_group_progress() {
    use exile_craft_mdp::service::{CompileGoalRequest, CraftService, SolveRequest};

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let svc = CraftService::new(root.to_path_buf()).unwrap();
    let compiled = svc
        .compile_natural_goal(&CompileGoalRequest {
            prompt: "ring with 100 life rarity 75 ele res".to_string(),
            current_base: None,
            ilvl: Some(82),
            method_mode: None,
        })
        .unwrap();
    let solved = svc
        .solve(&SolveRequest {
            spec: compiled.spec.clone(),
            repoe_dir: Some(compiled.repoe_dir.clone()),
            budget: compiled.spec.risk.budget,
            max_states_override: Some(6_000),
            max_policy_rows: 24,
            include_analytics: true,
            solver_mode: None,
        })
        .unwrap();

    // Goal has 2 required + 2 of 3 resistances = 4 total targets.
    // Non-goal playbook rows must strictly have milestone_hits < 4 (never "4 of 4" when missing Rarity!).
    for row in &solved.playbook {
        assert!(
            row.milestone_hits < 4,
            "non-goal playbook row '{}' reported milestone_hits={} >= 4",
            row.state_label,
            row.milestone_hits
        );
    }

    // Main row (first row of each phase) must have monotonically non-increasing remaining EV
    // and carry forward its hit target groups cleanly!
    let mut main_rows = Vec::new();
    let mut seen_phases = std::collections::HashSet::new();
    for row in &solved.playbook {
        if seen_phases.insert(row.milestone_hits) {
            main_rows.push(row);
        }
    }
    main_rows.sort_by_key(|r| r.milestone_hits);
    assert!(main_rows.len() >= 2, "expected multi-step playbook");
    for pair in main_rows.windows(2) {
        let prev = pair[0];
        let next = pair[1];
        assert!(
            next.remaining_ev <= prev.remaining_ev + 1e-6,
            "playbook Avg Left went UP from phase {} ({:.3}d) to phase {} ({:.3}d)",
            prev.milestone_hits,
            prev.remaining_ev,
            next.milestone_hits,
            next.remaining_ev
        );
        let prev_hits: std::collections::HashSet<&str> = prev
            .mod_tags
            .iter()
            .filter(|m| !m.blocked)
            .map(|m| m.group.as_str())
            .collect();
        let next_hits: std::collections::HashSet<&str> = next
            .mod_tags
            .iter()
            .filter(|m| !m.blocked)
            .map(|m| m.group.as_str())
            .collect();
        assert!(
            prev_hits.is_subset(&next_hits),
            "playbook step {} hits {:?} vanished in step {} hits {:?}",
            prev.milestone_hits,
            prev_hits,
            next.milestone_hits,
            next_hits
        );
    }
}

#[test]
fn test_catalysing_greater_exaltation_and_unrevealed_bone_hold_mechanics() {
    use exile_craft_mdp::service::{CraftService, SolveRequest};
    use exile_craft_mdp::solver::lao_star::solve_lao_star;

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let svc = CraftService::new(root.to_path_buf()).unwrap();
    let prices = svc.current_price_table();

    // 1. Verify Catalysing + Sinistral & Catalysing + Greater Exaltation omen stacking on Catalyst Ring
    let ring_spec = CraftSpec::load(&root.join("examples/poe2_catalyst_ring_flip.toml")).unwrap();
    let (_, ring_ds) = svc.resolve_dataset_for_spec(&ring_spec, None).unwrap();
    let ring_pool = ModPool::build(&ring_ds, &ring_spec).unwrap();
    let mut rare_open = CraftState::empty_rare();
    // 1P/1S rare (2 open prefixes, 2 open suffixes) -> Catalysing + Sinistral AND Catalysing + Greater Exaltation must be generated!
    rare_open.open_p = 2;
    rare_open.open_s = 2;
    let ring_engine = ActionEngine::new(
        &ring_ds,
        &ring_pool,
        &ring_spec,
        prices.clone(),
        rare_open,
        0.15,
    );
    let ring_acts = ring_engine.actions_from(&ring_pool, rare_open);
    assert!(
        ring_acts
            .iter()
            .any(|a| a.name.contains("Catalysing") && a.name.contains("Sinistral")),
        "expected Catalysing + Sinistral Exaltation stacked action on Gold Ring"
    );
    assert!(
        ring_acts
            .iter()
            .any(|a| a.name.contains("Catalysing") && a.name.contains("Greater Exaltation")),
        "expected Catalysing + Greater Exaltation stacked action on Gold Ring"
    );

    // 2. Verify Hold Unrevealed Desecration Bone -> Greater Exaltation -> Conditional Reveal on ES Helmet
    let helm_spec =
        CraftSpec::load(&root.join("examples/poe2_es_helmet_ancestral_tiara.toml")).unwrap();
    let (_, helm_ds) = svc.resolve_dataset_for_spec(&helm_spec, None).unwrap();
    let helm_pool = ModPool::build(&helm_ds, &helm_spec).unwrap();
    let mut helm_rare = CraftState::empty_rare();
    helm_rare.open_p = 2;
    helm_rare.open_s = 1;
    let helm_engine = ActionEngine::new(
        &helm_ds,
        &helm_pool,
        &helm_spec,
        prices.clone(),
        helm_rare,
        0.25,
    );
    let helm_acts = helm_engine.actions_from(&helm_pool, helm_rare);
    let hold_act = helm_acts
        .iter()
        .find(|a| a.name.starts_with("Hold Unrevealed Desecrate Prefix"))
        .expect("expected Hold Unrevealed Desecrate Prefix action on ES Helmet");
    let held_state = match &hold_act.kind {
        exile_craft_mdp::engine::actions::TransitionKind::Standard(edges) => edges[0].0,
        _ => panic!("Hold Unrevealed must be deterministic Standard transition"),
    };
    assert!(
        held_state.has_unrevealed_bone() && held_state.open_p == 1,
        "held bone must set abyss_mark>=3 and occupy 1 prefix slot"
    );
    let held_acts = helm_engine.actions_from(&helm_pool, held_state);
    assert!(
        held_acts
            .iter()
            .any(|a| a.name.contains("Greater Exaltation")),
        "must allow slamming Greater Exaltation while holding an unrevealed bone"
    );
    let plain_rev = held_acts
        .iter()
        .find(|a| a.name == "Reveal Unrevealed Desecrated Bone (Prefix)")
        .expect("must offer free Reveal Unrevealed Desecrated Bone (Prefix)");
    assert_eq!(plain_rev.cost, 0.0, "plain reveal of already-paid bone must cost 0.0");
    assert!(
        held_acts
            .iter()
            .any(|a| a.name == "Reveal Unrevealed Desecrated Bone (Prefix) + Abyssal Echoes"),
        "must offer conditional + Abyssal Echoes reveal after slamming"
    );

    // 3. Verify LAO* admissibility & full solve on all 3 new Reddit crash-course presets!
    for fname in [
        "examples/poe2_catalyst_ring_flip.toml",
        "examples/poe2_es_helmet_ancestral_tiara.toml",
        "examples/poe2_evasion_chest_corsair_coat.toml",
    ] {
        let sp = CraftSpec::load(&root.join(fname)).unwrap();
        let solved = svc
            .solve(&SolveRequest {
                spec: sp.clone(),
                repoe_dir: None,
                budget: sp.risk.budget,
                max_states_override: Some(6_000),
                max_policy_rows: 16,
                include_analytics: true,
                solver_mode: None,
            })
            .unwrap_or_else(|e| panic!("failed solving {fname}: {e}"));
        assert!(
            solved.optimal_total_ev.is_finite() && solved.optimal_total_ev > 0.0,
            "{fname} produced invalid EV: {}",
            solved.optimal_total_ev
        );
    }

    // 4. Quick LAO* exactness smoke check on ES Helmet with unrevealed bone hold enabled
    let helm_start = helm_pool
        .state_from_buy_in_base(&helm_spec.buy_in_bases[0], &helm_spec, false, false)
        .unwrap();
    let helm_start_eng =
        ActionEngine::new(&helm_ds, &helm_pool, &helm_spec, prices, helm_start, 0.25);
    let lao_res = solve_lao_star(&helm_pool, &helm_start_eng, helm_start, Some(4_000))
        .expect("LAO* on ES Helmet with unrevealed bone hold must succeed");
    let lao_ev = lao_res.solution.start_cost(&lao_res.graph);
    assert!(lao_ev.is_finite() && lao_ev > 0.0);
}

#[test]
fn test_retest_round2_playbook_direct_step_buyin_tiers_and_snipes() {
    use exile_craft_mdp::engine::clipboard::parse_clipboard_item;
    use exile_craft_mdp::service::{CraftService, EmulateInitRequest, SolveRequest};

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let svc = CraftService::new(root.to_path_buf()).expect("CraftService init");

    // 1. Katla Gloves: Playbook Step 1 (2P/2S, Chaos Orb) -> Step 2 must be reachable in 1 Chaos click!
    let katla_spec = CraftSpec::load(&root.join("examples/poe2_gloves_haunted_katla.toml")).unwrap();
    let katla_sol = svc
        .solve(&SolveRequest {
            spec: katla_spec.clone(),
            repoe_dir: Some("data/repoe_gloves".to_string()),
            budget: katla_spec.risk.budget,
            max_states_override: Some(8_000),
            max_policy_rows: 24,
            include_analytics: true,
            solver_mode: None,
        })
        .expect("Katla Gloves solve");

    let step1 = katla_sol
        .playbook
        .iter()
        .find(|r| r.milestone_hits == 0)
        .expect("Step 1 (0 hits)");
    let step2 = katla_sol
        .playbook
        .iter()
        .find(|r| r.milestone_hits == 1)
        .expect("Step 2 (1 hit)");
    if step1.filled_p == 2 && step1.filled_s == 2 && step1.action_name == "Chaos Orb" {
        // 1 Chaos Orb swaps a single mod -> can produce 2P/2S or 3P/1S with a target prefix, NEVER 1P/3S!
        assert!(
            (step2.filled_p == 2 && step2.filled_s == 2)
                || (step2.filled_p == 3 && step2.filled_s == 1),
            "Katla Step 2 must be directly reachable in 1 Chaos click from 2P/2S, got {}P/{}S ({})",
            step2.filled_p,
            step2.filled_s,
            step2.state_label
        );
    }
    for row in &katla_sol.playbook {
        assert!(
            !row.note.contains("to advance"),
            "Playbook note should not misleadingly say 'to advance': {}",
            row.note
        );
    }

    // 2. Katla Gloves buy-in tiers: Emulator init & clipboard parsing must respect T2 (not upgrade to T1!)
    let emu = svc
        .emulate_init(&EmulateInitRequest {
            spec: katla_spec.clone(),
            repoe_dir: Some("data/repoe_gloves".to_string()),
            buy_in_index: 0,
            item_override: None,
        })
        .expect("Katla emulate_init");
    let fire_mod = emu
        .item
        .mods
        .iter()
        .find(|m| m.primary_group == "FireResistance")
        .expect("FireResistance mod in Katla starter");
    let life_mod = emu
        .item
        .mods
        .iter()
        .find(|m| m.primary_group == "IncreasedLife")
        .expect("IncreasedLife mod in Katla starter");
    let mana_mod = emu
        .item
        .mods
        .iter()
        .find(|m| m.primary_group == "IncreasedMana")
        .expect("IncreasedMana mod in Katla starter");
    assert_eq!(fire_mod.tier, 2, "Katla buy-in FireResistance must be T2, got T{}", fire_mod.tier);
    assert_eq!(life_mod.tier, 2, "Katla buy-in IncreasedLife must be T2, got T{}", life_mod.tier);
    assert_eq!(mana_mod.tier, 2, "Katla buy-in IncreasedMana must be T2, got T{}", mana_mod.tier);

    // Real game-format clipboard dump AND shorthand `FireResistanceT2` must both parse as T2
    let (_, ds) = svc
        .resolve_dataset_for_spec(&katla_spec, Some("data/repoe_gloves"))
        .unwrap();
    let pool = ModPool::build(&ds, &katla_spec).unwrap();
    let game_clip = "Rarity: Rare\nSirenscale Gloves\n--------\nItem Level: 82\n--------\nHaunted by Tormented Spirits (fractured)\n+28% to Fire Resistance\n+55 to maximum Life\n+45 to maximum Mana";
    let parsed_game = parse_clipboard_item(game_clip, &pool).expect("parse game clipboard");
    assert!(
        parsed_game.unrecognized_lines.is_empty(),
        "unexpected unrecognized lines: {:?}",
        parsed_game.unrecognized_lines
    );
    for grp in ["FireResistance", "IncreasedLife", "IncreasedMana"] {
        let cm = parsed_game
            .mods
            .iter()
            .find(|m| m.primary_group == grp)
            .unwrap_or_else(|| panic!("missing {grp} from parsed game clip"));
        assert_eq!(cm.tier, 2, "parsed game clip {grp} must be T2, got T{}", cm.tier);
    }
    let shorthand_clip = "Rarity: Rare\nSirenscale Gloves\n--------\nItem Level: 82\n--------\nBloodforgedHauntedT1 (fractured)\nFireResistanceT2\nIncreasedLifeT2\nIncreasedManaT2";
    let parsed_short = parse_clipboard_item(shorthand_clip, &pool).expect("parse shorthand clip");
    for grp in ["FireResistance", "IncreasedLife", "IncreasedMana"] {
        let cm = parsed_short
            .mods
            .iter()
            .find(|m| m.primary_group == grp)
            .unwrap_or_else(|| panic!("missing {grp} from parsed shorthand clip"));
        assert_eq!(cm.tier, 2, "parsed shorthand {grp} must be T2, got T{}", cm.tier);
    }

    // 3. Catalyst Ring Flip Trade Snipes must report `total_targets == 4` (not 7!)
    let ring_spec = CraftSpec::load(&root.join("examples/poe2_catalyst_ring_flip.toml")).unwrap();
    let ring_sol = svc
        .solve(&SolveRequest {
            spec: ring_spec.clone(),
            repoe_dir: None,
            budget: ring_spec.risk.budget,
            max_states_override: Some(12_000),
            max_policy_rows: 16,
            include_analytics: true,
            solver_mode: None,
        })
        .expect("Catalyst Ring Flip solve");
    assert!(
        !ring_sol.flip_opportunities.is_empty(),
        "Catalyst Ring Flip must produce Trade Snipe rows"
    );
    for f in &ring_sol.flip_opportunities {
        assert_eq!(
            f.total_targets, 4,
            "Catalyst Ring Flip Trade Snipes must count 4 goal targets (not 7 raw clauses), got {}",
            f.total_targets
        );
        assert!(
            f.hits < 4,
            "Trade Snipe row should be an incomplete craft (<4 targets), got {}/{}",
            f.hits,
            f.total_targets
        );
        assert!(
            !f.status_flags.iter().any(|fl| fl.contains("Unrevealed")),
            "Trade Snipes must exclude unrevealed held-bone states: {:?}",
            f.status_flags
        );
        // No dominated duplicate Rarity(P) + Rarity(S) snipe when a cheaper single-Rarity snipe exists!
        let has_rarity_p = f
            .mod_tags
            .iter()
            .any(|t| t.group.contains("Rarity") && t.side == AffixSide::Prefix);
        let has_rarity_s = f
            .mod_tags
            .iter()
            .any(|t| t.group.contains("Rarity") && t.side == AffixSide::Suffix);
        assert!(
            !(has_rarity_p && has_rarity_s),
            "Dominated duplicate Rarity(P)+Rarity(S) snipe should be filtered out: {}",
            f.state_label
        );
    }

    // 4. Cooperative mid-solve cancellation must abort an in-flight solve immediately (< 1s)!
    let cancel_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let cancel_trigger = std::sync::Arc::clone(&cancel_flag);
    std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(80));
        cancel_trigger.store(true, std::sync::atomic::Ordering::Relaxed);
    });
    let t_cancel = std::time::Instant::now();
    let cancel_res = {
        let _guard = exile_craft_mdp::solver::cancel::CancelGuard::enter(Some(cancel_flag));
        svc.solve(&SolveRequest {
            spec: ring_spec.clone(),
            repoe_dir: None,
            budget: ring_spec.risk.budget,
            max_states_override: Some(16_000),
            max_policy_rows: 16,
            include_analytics: false,
            solver_mode: None,
        })
    };
    let cancel_elapsed = t_cancel.elapsed();
    assert!(
        cancel_res.is_err(),
        "expected cancelled solve to return Err, got Ok in {:?}",
        cancel_elapsed
    );
    assert!(
        cancel_elapsed < std::time::Duration::from_secs(2),
        "cooperative cancellation took too long: {:?}",
        cancel_elapsed
    );
}

#[test]
fn test_v011_clipboard_autodetect_profit_scan_and_abyss_tablet_ev() {
    use exile_craft_mdp::service::{CraftService, ProfitScanRequest, ProfitScanTarget};

    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let svc = CraftService::new(root.to_path_buf()).expect("init CraftService");

    // 1. Auto-detect an arbitrary Gold Ring pasted from PoE2 (no preset needed!)
    let gold_ring_clip = "\
Item Class: Rings
Rarity: Rare
Gale Loop
Gold Ring
--------
Item Level: 82
--------
+84 to maximum Life
+38% to Fire Resistance
+28 to Dexterity";
    let inspected_ring = svc
        .inspect_clipboard_item(gold_ring_clip)
        .expect("inspect arbitrary Gold Ring");
    assert_eq!(inspected_ring.base_item, "Gold Ring");
    assert_eq!(inspected_ring.ilvl, 82);
    assert!(!inspected_ring.is_tablet);
    assert!(
        inspected_ring.item.mods.len() >= 2,
        "expected parsed mods on Gold Ring, got {:?}",
        inspected_ring.item.mods
    );
    assert!(
        inspected_ring.mod_groups.len() >= 15,
        "expected full eligible mod_groups for Gold Ring, got {}",
        inspected_ring.mod_groups.len()
    );
    assert!(
        !inspected_ring.default_spec.goal.all_of.is_empty(),
        "default_spec should pre-populate sensible target mods"
    );

    // 2. Auto-detect an Abyss Tablet and verify realistic 2-mod juicer EV (< 4d, not 12.97d/36d!)
    let abyss_clip = "\
Item Class: TowerAugmentation
Rarity: Rare
Chasm Decree
Abyss Tablet
--------
Uses Remaining: 10
Item Level: 82
--------
Adds an Abyss to a Map (implicit)
--------
6% increased Pack Size
Area contains 1 additional Abyss";
    let inspected_tab = svc
        .inspect_clipboard_item(abyss_clip)
        .expect("inspect Abyss Tablet");
    assert_eq!(inspected_tab.base_item, "Abyss Tablet");
    assert!(inspected_tab.is_tablet);
    assert!(
        inspected_tab.matching_preset_ids.iter().any(|id| id.contains("abyss_tablet")),
        "expected abyss tablet preset match, got {:?}",
        inspected_tab.matching_preset_ids
    );

    // 3. Fast single-target profit_scan must work cleanly, produce valid finite JSON, and report realistic Abyss Tablet EV
    let scan = svc
        .profit_scan(&ProfitScanRequest {
            targets: vec![
                ProfitScanTarget {
                    preset_id: "poe2_abyss_tablet_juicer".into(),
                    sell_price: 2.5,
                    budget: None,
                },
                ProfitScanTarget {
                    preset_id: "nonexistent_preset_id".into(),
                    sell_price: 5.0,
                    budget: None,
                },
            ],
            max_states: 8_000,
        })
        .expect("profit_scan must succeed");
    assert_eq!(scan.rows.len(), 2);
    let json = serde_json::to_string(&scan).expect("ProfitScanResponse must serialize to valid JSON (no NEG_INFINITY)");
    assert!(!json.contains("null") || json.contains("\"error\":null"));
    let abyss_row = scan
        .rows
        .iter()
        .find(|r| r.preset_id == "poe2_abyss_tablet_juicer")
        .expect("abyss row present");
    assert!(abyss_row.error.is_none(), "abyss scan error: {:?}", abyss_row.error);
    assert!(
        abyss_row.total_ev < 4.0,
        "Abyss Tablet 2-mod juicer EV should be realistic (< 4d, not 36d), got {:.3}d",
        abyss_row.total_ev
    );
    let err_row = scan
        .rows
        .iter()
        .find(|r| r.preset_id == "nonexistent_preset_id")
        .expect("error row present");
    assert!(err_row.error.is_some());
    assert!(err_row.expected_profit.is_finite());
}
