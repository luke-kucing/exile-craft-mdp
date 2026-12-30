# Security Policy

## Supported Versions

Security updates are provided for the latest released version of ExileCraft Studio:

| Version | Supported |
| ------- | --------- |
| `0.1.x` | Yes       |

## Reporting a Vulnerability

If you discover a security vulnerability (for example in the local HTTP server, Tauri IPC layer, clipboard parser, or CI release pipeline), please **do not** open a public GitHub issue.

Instead, report it privately via **GitHub Security Advisories** ("Security" → "Report a vulnerability" on this repository). We will acknowledge receipt within 72 hours and coordinate a fix before public disclosure.

## Local-Only Architecture & Privacy

- ExileCraft Studio runs completely locally (`127.0.0.1`) and collects **no telemetry or analytics**.
- It never reads Path of Exile game memory, modifies game files, or automates in-game clicks (clipboard parsing only reads standard `Ctrl+C` item text).
- Outbound network calls occur only on explicit user actions:
  - `Sync poe.ninja` / `sync-data`: fetches public price & RePoE JSON from `poe.ninja`, `poe2scout.com`, and `github.com/repoe-fork/repoe`.
  - `Check Trade` / Trade Snipes: submits public item filter queries to `pathofexile.com/api/trade2/search`.

## Release Verification & Code Signing

Official Windows builds are produced exclusively from tagged commits via `.github/workflows/release-windows.yml` on GitHub-hosted runners. Free code signing is provided by [SignPath.io](https://signpath.io), certificate by [SignPath Foundation](https://signpath.org).
