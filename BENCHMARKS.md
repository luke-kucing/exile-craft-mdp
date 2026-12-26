# `exile-craft-mdp` Benchmark Log: Full Upstream RePoE + Concrete-Item Ground-Truth Validation

This log records verified runs of `exile-craft-mdp` (`--release`) under **exact PoE2 1.0.0 rules**, live `poe.ninja` exchange prices (`Conquerors of Wraeclast`: `1 div = 25.1c | 376.6ex`), and the **full upstream RePoE PoE2 dataset** (`5,957` bases, `18,770` mods synced via `sync-data`).

### Verified Mechanics & Invariants
- **Wrong-tier target blocking (`blocked_target_mask`):** Rolling a sub-target tier of a goal mod (e.g., T5 `%Phys` when hunting `<=T2`) sets `blocked_target_mask`, blocking higher tiers of that family until the mod is removed (`test_wrong_tier_target_blocks_target_until_removed`).
- **Fracturing Orb 4-mod / 1/3 rule:** Requires `total_mods() >= 4` (Desecrated mods count toward the 4-mod minimum) while sampling strictly among `fracturable_mods()` (Desecrated/Forgemarks/Bloodmarks cannot be fractured → exact `1/3` odds on `3 regular + 1 desecrated`; `test_unrevealed_bone_fracture_gives_one_third_odds`).
- **Post-solve Bellman optimality verification:** `solve_policy_iteration` verifies `max_s |V[s] - min_a Q(s, a)|` across all reachable states (including `ChoiceReveal` / `ChoiceRevealWithReroll` fixed points) and errors if convergence or positivity fails (`test_bellman_optimality_residual_and_poe2_recombinator_guard`).
- **PoE2 1.0.0 Recombinator guard:** `CraftSpec::validate()` rejects removed PoE2 Recombinator methods unless `allow_legacy_methods = true` is explicitly set.
- **Independent Concrete-Item Simulator (`validate`):** Simulates real `ConcreteItem` objects with exact RePoE `ModDef` IDs and mod-group exclusion to measure true abstraction error against MDP `V*` (`test_concrete_item_simulator_matches_mdp_ev`).

---

## Full Upstream RePoE Benchmarks (`data/live/repoe` — 18,770 mods, Live `poe.ninja` Prices)

| Craft Target (Full Upstream RePoE) | Best Entry Base | MDP Craft EV (`V*`) | Total EV (`div / c / ex`) | Bellman Residual | Concrete-Item Mean (`n=1500`) | Abstraction Delta |
|---|---|---:|---|---:|---:|---:|
| **Vile Robe (`ilvl 84`)**<br>`3× T1 ES Prefixes` ([spec](examples/poe2_vile_robe_es_full_repoe.toml)) | `Magic T1 Flat ES` (`1.50d`) | **`32.84d`** | **`34.34div`** `(~861c / ~12934ex)` | `5.63e-10` | **`34.19d ± 1.18d`** (`p50=28.6d`, `p90=65.6d`) | **`+4.11%`** (`0` fallbacks) |
| **Gemini Bow (`ilvl 82`)**<br>`<=T2 %Phys + <=T2 Flat Phys + <=T2 AS` ([spec](examples/poe2_gemini_bow_phys_full_repoe.toml)) | `Clean Normal` (`0.25d`) | **`16.63d`** | **`16.88div`** `(~424c / ~6357ex)` | `1.51e-10` | **`15.65d ± 0.57d`** (`p50=13.6d`, `p90=29.6d`) | **`-5.85%`** (`0` fallbacks) |

> **Why full RePoE matters:** Earlier benchmarks ran on compact hand-cut sample pools (`32–53` mods per base under `data/repoe_*`), which under-estimated true craft costs (e.g., `28.31d` vs. **`34.34d`** on Triple-T1 ES Vile Robe). Always run `sync-data` and solve against `data/live/repoe` for real-economy crafting decisions.

### Emergent Optimal Playbook on Full RePoE `Vile Robe` (`34.34d` Total EV)
- Starts from `Magic T1 Flat ES` (`1.50d`) → `Perfect Regal Orb` → `Greater Exalted Orb + Sinistral` / `Desecrate Suffix (Well of Souls)` → **`Fracturing Orb` (1/3 odds with Desecrated 4th mod)** → once `T1 Flat ES [F]` + `T1 %ES` hit, finishes with **`Ancient Desecrate Prefix + Sinistral Necromancy + Abyssal Echoes`**.
- Budget-Safe DP (`<= 40.0d`): **`72.9%`** exact DP vs. **`72.7%`** Monte Carlo (`n=10,000`), vs. `68.7%` Risk-Neutral.
