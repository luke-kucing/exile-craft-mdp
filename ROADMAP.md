# `exile-craft-mdp` Roadmap

All active feature requests, bugs, and research milestones are tracked in **[GitHub Issues](https://github.com/luke-kucing/exile-craft-mdp/issues)** rather than this file.

## Shipped Foundations (`v0.1.0`)
- **Exact SSP MDP Engine:** Flat-array CSR hypergraph (`MdpGraph`), Tarjan-SCC Howard Policy Iteration with mandatory Bellman residual verification, LAO\*, Price-Conditioned Late-Milestone Refinement, Certified Top-$K$ Neural Action Steering, Cross-Economy Policy-RAG warm-starting, and cooperative mid-solve cancellation.
- **Full PoE2 1.0.0 & PoE1 Ruleset:** Normal → Magic → Rare pipeline, Essences + Crystallisation omens, Catalysing + Greater + Sinistral/Dextral Exaltation (incl. Jewel Refined Catalysts), Desecration / Ancient Bones + delayed unrevealed bone holds + Abyssal Echoes / Omen of Light, Fracturing Orbs, Forgemarks / Sanguar upgrades, Bloodvials, Resistance Fluxes, 2P/2S Precursor Tablets + 3-to-1 recycle, and PoE1 metamods.
- **ExileCraft Studio:** Native Tauri v2 desktop app + transparent always-on-top PoE2 HUD overlay + Client-Side WebAssembly worker + local Axum server (Live Companion, Visual Planner, Craft Emulator, Parallel Profit Scanner).
- **PoE2-CraftBench Harness:** Deterministic 8-craft benchmark runner, Human-vs-MDP Regret Audit, and Kumo relational Parquet exporter (`src/solver/benchmark.rs`, `src/solver/human_regret.rs`, `src/solver/residual.rs`). *(Paper draft, figures, and analysis notebooks live in the separate `exile-craft-research` repo.)*

## Downloads
Pre-built zero-dependency Windows installers (`.exe` desktop + overlay installer and portable `.zip`) are published on **[GitHub Releases](https://github.com/luke-kucing/exile-craft-mdp/releases)**.
