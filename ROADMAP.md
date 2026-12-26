# `exile-craft-mdp` Roadmap & Research Notes

## Immediate High-ROI Engineering Upgrades
1. **Budget Survival DP Fractional Interpolation:** Replace `.ceil()` integer bucket rounding in `src/solver/risk.rs` with linear interpolation between `floor(cost/step)` and `ceil(cost/step)` so mixed-scale currencies (`0.012d` Exalts alongside `1.40d` Omens) are never overpriced by coarse budget buckets.
2. **`analyze` Subcommand (Exact Graph Analytics):**
   - **Expected Currency Shopping List:** Solve `(I - P_pi^T) * mu = e_start` to compute exact expected visit counts per state and exact expected consumption of every orb/omen/base.
   - **SCC & Cost-Bottleneck Attribution:** Report where % of total expected cost and p99 variance concentrate along the 4-zone topology (*Churn Basin → Ratchet Bridge → Surgical Rescue SCC → Acyclic Finisher*).
   - **Mechanic Ablation (`ΔEV`):** Automatically re-solve with each enabled crafting method removed one-by-one to quantify the divine value contributed by each mechanic.
   - **Price Phase-Transition Curves:** Sweep any currency/base price to locate the exact kink points where optimal policy topology flips.
3. **`sync-data` Subcommand (Live Data & Pricing):**
   - Fetch latest `base_items.json`, `mods.json`, `essences.json` from `repoe-fork/repoe`.
   - Fetch hourly live PoE2 exchange rates from `poe.ninja` PoE2 Exchange API / `poe2scout.com` (and PoE1 `poe.ninja` `currencyoverview`/`itemoverview`) with local TTL caching.

## Missing Endgame Mechanics (Tracked from Human Guide Audit)
- **Normal → Magic → Rare pipeline:** Transmutation / Augmentation / Regal (including Greater/Perfect tiers & `Omen of Homogenising Coronation`), buying cheap 1–2 mod Magic bases on trade.
- **Recombinators (Stochastic Hypergraph):** Outer fixed-point pass combining two donor bases `(s1, s2) -> s_out` (with NNN / natural-mod probability math).
- **Abyssal / Desecration Reroll Omens:** `Omen of Abyssal Echoes` (reroll the 3 Well of Souls choices once!) and `Omen of Light` (annul ONLY the desecrated modifier to retry Desecration!).
- **Salvage / "Sell Near-Miss" Terminal Rewards:** Modeling profit-crafting exits when rolling valuable off-target combinations.

## Longer-Term ML / GNN Research Directions
- **Unabstracted Exact-Item Value Function (`V_theta`):** Encode exact 6-mod items as heterogeneous bipartite graphs (`Item ↔ Affix [tier, ilvl, weight, fractured] ↔ Tag`) and train a GNN via Fitted Value Iteration / MCTS to eliminate state-abstraction error completely.
- **Zero-Shot Profit-Crafting Scanner:** Amortize policy value estimation across `(base, goal, price_vector)` to scan hundreds of market targets daily before running exact Policy Iteration on the top arbitrage candidates.
- **Policy-Graph Archetype Clustering:** Embed induced policy graphs `G_{pi*}` to track how league patches reshape endgame crafting archetypes.
