# Contributing to ExileCraft Studio (`exile-craft-mdp`)

Thanks for your interest in contributing! Whether you're fixing a Path of Exile 2 crafting rule, calibrating mod weights, adding a new craft preset, improving solver speed, or polishing the desktop overlay HUD, pull requests and issues are very welcome.

## Prerequisites

- **Rust** (stable toolchain, edition 2024) + `wasm32-unknown-unknown` target
- **Node.js** 20+ (for the React/Vite frontend and Tauri CLI)
- **Platform Tauri deps** (only if building the native desktop installer): see [Tauri v2 Prerequisites](https://v2.tauri.app/start/prerequisites/)

## Getting Started

```bash
git clone https://github.com/luke-kucing/exile-craft-mdp.git
cd exile-craft-mdp

# Install frontend dependencies + wasm32 target
make setup

# Sync live RePoE + poe.ninja data (optional — bundled snapshots are included)
make sync-data

# Run the full test suite and TypeScript check
make test

# Build and start ExileCraft Studio locally at http://127.0.0.1:8787
make serve
```

Run `make help` to see all available developer commands.

## Repository Layout

```text
src/
  data/         # RePoE loader, craft spec TOML schema, live price/data sync
  engine/       # ModPool, affix weights, legal actions, clipboard parser, simulator
  solver/       # Howard's Policy Iteration, LAO*, Late Refinement, Risk/Budget DP, ML steering
  service.rs    # Shared application service used by HTTP server, Tauri, and WASM
  bin/          # CLI (exile-craft-mdp) and Axum web server (exile-craft-server)
app/
  src/          # React + TypeScript UI (Visual Planner, Live Companion, Emulator, Profit Scanner, HUD)
  src-tauri/    # Tauri v2 desktop wrapper, transparent overlay window, global hotkeys
examples/       # Craft preset TOML definitions (PoE2 & PoE1)
data/           # Bundled RePoE subsets, PoE2 weight tables, and price snapshots
tests/          # Integration and crafting-mechanics regression tests
research/       # PoE2-CraftBench benchmarks, analysis scripts, and paper draft
```

## Crafting Rule Accuracy Guidelines

Because every currency rule directly impacts optimal expected value (EV), please follow these standards when changing game mechanics:

1. **Cite authoritative sources:** Link PoE2DB, PoE2 Wiki, or official GGG patch notes in your PR description for any rule, tier floor, or weight change.
2. **Add a regression test:** Every bug fix or new currency/omen mechanic must include a focused test in `tests/solver_tests.rs` verifying legality, transition probabilities, and concrete simulator agreement.
3. **Never silently clamp or swallow errors:** Solver convergence checks (`Bellman residual`) and invalid-config guards (e.g. PoE1-only methods in PoE2) must remain strict.

## Adding a New Craft Preset

1. Add a `.toml` file under `examples/` (use an existing PoE2 preset like `examples/poe2_catalyst_ring_flip.toml` as a template).
2. Verify it resolves cleanly against full RePoE data:
   ```bash
   cargo test --release --test solver_tests test_all_presets_resolve_and_emulate_cleanly
   ```

## Pull Request Checklist

Before opening a PR:

- [ ] Run `make fmt` and `make check`
- [ ] Run `make test` (all Rust unit/integration tests and `tsc --noEmit` pass)
- [ ] If you modified solver/WASM code, rebuild with `make build-wasm`
- [ ] Keep PRs focused on a single bug, feature, or preset

## Community & Conduct

All contributors are expected to follow our [Code of Conduct](CODE_OF_CONDUCT.md).
