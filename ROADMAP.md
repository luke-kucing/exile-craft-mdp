# `exile-craft-mdp` Roadmap & Architecture Notes

## Completed Foundations (v0.1 — PoE2 1.0.0 + ExileCraft Studio)
- **Exact SSP MDP Graph Solver:** Flat-array CSR hypergraph (`MdpGraph`), Howard Policy Iteration with Tarjan SCC decomposition, mandatory post-solve Bellman optimality residual verification (`max_s |V[s] - min_a Q(s, a)|`), and exact Budget-Survival DP (`solve_budget_survival`).
- **Full PoE2 1.0.0 Ruleset:**
  - Normal → Magic → Rare pipeline (Transmute/Aug/Regal tiers + Alchemy).
  - Exact 1-Crafted-Modifier cap, Perfect Essence swap (+ Sinistral/Dextral Crystallisation), and `blocked_target_mask` wrong-tier target blocking.
  - Desecration / Ancient Bones (ilvl 40 floor), `Omen of Abyssal Echoes`, `Omen of Light`, and exact `total_mods() >= 4` / `fracturable_mods()` Fracturing Orb 1/3 odds.
  - Forgemarks (`ilvl <= 64` tier-1 cap, `Incurable Hide` / `Sanguine Iron` / `Refined Gold`, `Undying` / `Sovereign` / `Eternal`), 1.0.0c Upgrading Forgemark live pricing (`Sanguar Resin` / `Thread` / `Oil`), Suffix-only Bloodvials (`Komaki` / `Eldra` / `Rithva` / `Sevira`), and single-mod Resistance Fluxes.
  - PoE2 1.0.0 Recombinator guard (`CraftSpec::validate()` rejects removed recombinator methods unless `allow_legacy_methods = true`).
- **Live Data & Verification:**
  - `sync-data` pulls full upstream RePoE PoE2 data (`5,957` bases, `18,770` mods) and live `poe.ninja` PoE2 Exchange prices (`148` items + live `div / c / ex` rates).
  - `validate` runs an independent concrete-item Monte Carlo simulator against real `ModDef` IDs to measure exact abstraction error vs. MDP `V*`.
- **ExileCraft Studio (`app/` + `exile-craft-server`):** Cross-platform Tauri v2 desktop companion + transparent always-on-top PoE2 HUD overlay + local Axum web server (Live `Ctrl+C` Companion, Visual Craft Planner, Parallel Profit Scanner).

---

## Tracked Next Issues

### Issue 1: PoE2 1.0.0c Upgrading Forgemarks (`Sanguar Resin / Thread / Oil`) in Action Engine
- **Status:** Live prices already synced from `poe.ninja` (`sanguar_resin`, `sanguar_thread`, `sanguar_oil`).
- **Next:** Add tier-upgrade Forgemark actions (`+1 tier` on an existing blocked sub-target mod when reforged at Varric's Bench, respecting ilvl constraints and Reforging Bench limits) so the MDP can evaluate *"buy T2/T3 mod + Sanguar upgrade"* vs. *"roll T1 directly"*.

### Issue 2: Full Upstream RePoE Essences & Bloodforged Overlay Merger
- Upstream `repoe-fork/repoe` PoE2 currently ships `base_items.min.json` + `mods.min.json` (18,770 mods), while `essences.min.json` and 1.0.0 Bloodforged suffix pools (`Bloodvial of Eldra/Komaki/Rithva`) are not yet published in upstream RePoE.
- **Next:** Auto-merge our curated 1.0.0 `essences` + `bloodforged` overlay JSON on top of `data/live/repoe/` inside `RepoeDataset::load` so full-RePoE specs can simultaneously use all 18,770 upstream mods **plus** PoE2 1.0.0 Essences and Bloodvials.

### Issue 3: NVIDIA Kumo Market-Pricing & Liquidity Module (Profit Scanner v2)
- **Problem:** `exile-craft-mdp` computes exact crafting cost (`EV`, `p50`, `p90`, `P(<=Budget)`), but the Profit Scanner still requires manual target sell prices and has no time-to-sell / liquidity estimate.
- **Architecture Decision — Raw Kumo on Parquet/DuckDB (NOT Kumo on ArangoDB):**
  - **Do NOT run Kumo on ArangoDB.** `Kumo Engine` (written in Rust) already constructs its own high-throughput out-of-core temporal graph on NVMe directly from standard relational tables (Parquet / DuckDB / Postgres). Adding ArangoDB underneath Kumo adds an unnecessary database tier, AQL↔relational ETL friction, and zero speedup.
  - **Do NOT replace the Rust MDP solver with Kumo or ArangoDB.** Crafting optimization is an exact Bellman shortest-path problem over known probabilities; Kumo's role is strictly the **noisy market-prediction half** where exact formulas don't exist.
- **Target Pipeline:**
  1. **Relational Tables (Parquet / DuckDB):**
     - `listings(listing_id, item_id, base_type, ilvl, price_div, listed_at, delisted_at, league)`
     - `item_mods(item_id, mod_group, side, tier, roll_pct, fractured, desecrated, bloodforged)`
     - `currency_prices(ts, item_key, div_value, chaos_per_div, exalt_per_div)` *(hourly `poe.ninja` snapshots)*
     - `meta_builds(ts, ascendancy, main_skill, share_pct, key_base_types)`
  2. **Kumo Predictive Queries:**
     - **Kumo Relational:** `PREDICT AVG(listings.price_div)` and `PREDICT MEDIAN(delisted_at - listed_at)` for any crafted item goal `(base_item, ilvl, goal_mods)` → automatic fair sell price + expected liquidity (hours to sell).
     - **Kumo Forecast:** 24h–72h currency/omen/forgemark price trajectories → flag underpriced crafting materials before meta spikes.
  3. **Integration:** Feed Kumo's `(predicted_sell_price, p_sell_24h, confidence)` straight into `CraftService::profit_scan()` so ExileCraft Studio ranks crafts by **risk-adjusted expected Divine/hour** automatically.

### Issue 4: Budget Survival DP Fractional Interpolation
- Replace integer bucket rounding in `src/solver/risk.rs` with linear interpolation between adjacent budget buckets for sub-bucket currencies (`0.003d` Exalts alongside `2.6d` Fracturing Orbs).
