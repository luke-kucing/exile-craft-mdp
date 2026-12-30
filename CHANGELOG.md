# Changelog

All notable changes to **ExileCraft Studio (`exile-craft-mdp`)** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.3] - 2026-12-30

### Fixed
- **Trade / Snipe browser links on Windows Desktop:** Added native `open_external_url` Tauri command so Trade Snipe, Buy-In Trade, and HUD Check Trade buttons open directly in your default web browser (fixing WebView2 blocking `window.open` / `target="_blank"`).
- **Mod search for `+skills` & RePoE stats:** Upgraded mod search across Visual Planner, Live Companion, and Overlay HUD to tokenize symbols (`+`, `%`), tolerate plural/singular (`+skills` → `skill`), and search underlying RePoE stat IDs (`spell_skill_gem_level_+`, `minion_skill_gem_level_+`, `projectile_skill_gem_level_+`, `melee_skill_gem_level_+`).
- **Desktop Compute label:** Clarified `Native` vs `WASM` in the desktop topbar tooltip.

## [0.1.2] - 2026-12-30

### Added
- **In-app automatic update checker & 1-click self-updater** (`tauri-plugin-updater` + `tauri-plugin-process`): automatically checks GitHub Releases (`latest.json`) on startup and via the topbar version button, verifies the Ed25519 signature, installs in-place passively, and relaunches.
- **Seamless in-place NSIS upgrades** (`app/src-tauri/windows/installer.nsi` + `hooks.nsh`): automatically terminates any running instance and upgrades in place without forcing you to uninstall the previous version first.

## [0.1.1] - 2026-12-30

### Added
- **Auto-detect Custom Craft Builder HUD** (`overlay.tsx` & `LiveCompanionTab.tsx`): press `Ctrl+C` on any PoE2 item to auto-detect its exact base, ilvl, and mods, then build any custom craft goal inline with Quick Goal prompts, 1-click `+ Target` buttons, clickable tier chips, and a searchable mod picker.
- **Buy vs. Craft Trade Check** button right inside the HUD and Live Companion.
- **SignPath Foundation CI integration**, MIT `LICENSE`, and Code Signing Policy documentation.
- Cooperative `cancel_profit_scan` Tauri command for instant mid-scan cancellation on desktop.

### Fixed
- Silenced flashing Windows console windows during `Sync poe.ninja` and Trade lookups by launching `curl` with `CREATE_NO_WINDOW`.
- Fixed Windows desktop Profit Scanner stalling/failing by fast-loading only requested preset TOMLs and removing `f64::NEG_INFINITY` JSON serialization on error rows.
- Updated `poe2_abyss_tablet_juicer.toml` from an unrealistic 3-exact-T1 target (`12.97d` rem EV) to a realistic 2-mod Abyss Juicer (`0.77d` EV).

## [0.1.0] - 2026-12-30

### Added
- Initial zero-dependency Windows NSIS installer (`ExileCraft.Studio_0.1.0_x64-setup.exe`) and portable zip (`ExileCraft-Studio-Windows-Portable.zip`) built via GitHub Actions.
- Exact Stochastic Shortest Path (SSP) MDP crafting solver supporting PoE2 1.0.0 and PoE1 mechanics (Howard's Policy Iteration, LAO*, Late Refinement, Risk-Averse Exponential Utility, Budget Survival DP).
- Interactive Studio UI: Visual Craft Planner, Live Clipboard Companion, In-Game Transparent Overlay HUD, Interactive Craft Emulator, and Multi-Base Profit Scanner.
- In-browser WebAssembly (`wasm32`) solver worker alongside native Rust backend.
- Full 18,770-mod RePoE catalog + PoE2 1.0.0 community weight calibration and live `poe.ninja` price sync.
