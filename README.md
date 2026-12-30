# ExileCraft Studio (`exile-craft-mdp`)

[![CI](https://github.com/luke-kucing/exile-craft-mdp/actions/workflows/ci.yml/badge.svg)](https://github.com/luke-kucing/exile-craft-mdp/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/luke-kucing/exile-craft-mdp)](https://github.com/luke-kucing/exile-craft-mdp/releases)

A fast, RePoE-native **Stochastic Shortest Path (SSP) Markov Decision Process** crafting optimizer and desktop overlay HUD for **Path of Exile 1** and **Path of Exile 2**, written in Rust.

## Key Capabilities

* **100% RePoE Schema Support:** Directly ingests standard `base_items.json`, `mods.json`, and `essences.json` from [`repoe-fork/repoe`](https://github.com/repoe-fork/repoe) (both `"group"` and `"groups"` formats, exact first-matching-tag `spawn_weights` resolution, and automatic T1..Tn tier ranking).
* **PoE 2 Community Weight Overlays:** Plug in reverse-engineered PoE 2 mod weights (Prohibited Library / PoE2DB) via `--weights`, plus built-in **±15% Weight Sensitivity Analysis** to verify whether your optimal strategy is robust to weight estimation error.
* **Exact PoE 1 & PoE 2 Mechanics:**
  * PoE 2 **Greater (ilvl 35)** and **Perfect (ilvl 50)** Exalt/Chaos minimum modifier level floors — including the **max-tier fallback rule** for families whose highest tier sits below the floor.
  * PoE 2 **Omen of Whittling** (`required_level`-aware targeting, not naive tier/count), **Omen of Homogenising** (tag intersection), **Sinistral / Dextral** directional omens, **Perfect Essences**, **Fracturing Orbs**, and **Desecration / Well of Souls** 3-choice reveal nodes (embedded $\min$ inside exact 3-of-N without-replacement draws).
  * PoE 1 **Metamods** (`Prefixes/Suffixes Cannot Be Changed`), **Scour**, **Chaos/Essence Rerolls**, and **Veiled Orb** 3-choice reveals.
  * **Buy-In Base Comparison** & automatic **Abandon / Restart** edges so the solver tells you both which fractured/clean base to buy and the exact point where rescuing a bricked item costs more than starting fresh.
* **Fast Exact & Risk-Aware Solvers:**
  * **Howard's Policy Iteration** with **induced-policy Tarjan SCC decomposition**, algebraic self-loop elimination, dense Gaussian elimination (`m ≤ 96`), and sparse BiCGSTAB (`m > 96`).
  * **Risk-Averse Exponential Utility SSP** ($\min \frac{1}{\lambda}\ln \mathbb{E}[e^{\lambda C}]$) in overflow-free log-space.
  * **Budget-Constrained Survival DP** ($\max \mathbb{P}(\text{cost} \le B)$) with budget-dependent policies.
  * **Parallel Rayon Monte Carlo Profiler** (`Mean`, `Median`, `p90`, `p99`, `StdDev`, `Resets`, `P(≤Budget)`).
* **Live Exact Next-Action Advisor (`next`):** Pipe a copied in-game item (`Ctrl+C`) to compute **exact 1-step lookahead** using exact blocked mod groups, exact Whittling `required_level` targeting, and exact Homogenising tags backed by the global MDP value function $V^*$.

## Quick Start

```bash
# Build & run test suite
cargo test --release

# Inspect resolved RePoE mod pool & single-roll odds
cargo run --release -- inspect-pool examples/poe2_breach_ring.toml \
  --weights data/repoe_sample/poe2_weights.json

# Solve PoE 2 Breach Ring craft (compares clean vs fractured buy-in, risk modes, sensitivity)
cargo run --release -- solve examples/poe2_breach_ring.toml \
  --weights data/repoe_sample/poe2_weights.json

# Solve PoE 1 Amethyst Ring craft (native RePoE weights, metamods, essences, veiled orb)
cargo run --release -- solve examples/poe1_amethyst_ring.toml

# Solve PoE 2 Vile Robe ES Chest & inspect exact currency shopping list / mechanic ablation
cargo run --release -- solve examples/poe2_vile_robe_es.toml --repoe-dir data/repoe_es_chest
cargo run --release -- analyze examples/poe2_vile_robe_es.toml --repoe-dir data/repoe_es_chest

# Sync live RePoE JSON (repoe-fork/repoe) + live poe.ninja / poe2scout prices
cargo run --release -- sync-data --game poe2 --league "Standard" --out-dir data/live_poe2
cargo run --release -- sync-data --game poe1 --league "Standard" --out-dir data/live_poe1

# Live exact next-action advisor on a concrete item
printf "Breach Ring\nItem Level: 82\nIncreasedManaT1\nCastSpeedT1\nAccuracyPrefixT2\n" | \
  cargo run --release -- next examples/poe2_breach_ring.toml \
    --weights data/repoe_sample/poe2_weights.json
```

## Using Full Live RePoE Data

Run `sync-data` (which caches RePoE files for 24h and prices for 1h), then point `--repoe-dir` and `--prices` at the synced directory:

```bash
cargo run --release -- sync-data --game poe2 --league "Standard" --out-dir data/live_poe2
cargo run --release -- solve my_craft.toml \
  --repoe-dir data/live_poe2/repoe \
  --weights data/live_poe2/poe2_weights.json \
  --prices data/live_poe2/prices.json
```

## Windows Desktop App & In-Game Overlay

Pre-built zero-dependency Windows installers (`.exe`) and portable builds (`.zip`) are published automatically via GitHub Actions on [GitHub Releases](https://github.com/luke-kucing/exile-craft-mdp/releases).

## Code Signing Policy

Free code signing provided by [SignPath.io](https://signpath.io), certificate by [SignPath Foundation](https://signpath.org).

- **Committers & Reviewers:** Project maintainers (`@luke-kucing`).
- **Build Environment:** Releases are built exclusively from tagged commits on GitHub-hosted `windows-latest` runners via `.github/workflows/release-windows.yml`.
- **Privacy:** ExileCraft Studio runs completely locally and does not collect telemetry. Network requests are limited to user-triggered live price/data syncs (`poe.ninja`, `repoe-fork/repoe`) and optional PoE2 Trade search link generation (`pathofexile.com`).

## License & Community

- **License:** MIT — see [LICENSE](LICENSE)
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md) and run `make help` for common dev/build/test commands
- **Security:** See [SECURITY.md](SECURITY.md)
- **Changelog:** See [CHANGELOG.md](CHANGELOG.md)
- **Code of Conduct:** See [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md)
