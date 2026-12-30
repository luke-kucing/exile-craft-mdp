## Summary

<!-- Describe what this PR changes and why. -->

## Related Issues

<!-- e.g. Fixes #123 -->

## Crafting Rules / Sources (if applicable)

<!-- Link PoE2DB, wiki, or GGG patch notes for any mechanic, tier floor, or weight change. -->

## Verification Checklist

- [ ] `make check` passes (core crate, server, Tauri, and TypeScript)
- [ ] `make test` passes (all Rust unit/integration tests + `tsc --noEmit`)
- [ ] Added or updated regression test(s) in `tests/solver_tests.rs` for any rule/solver change
- [ ] Rebuilt WASM (`make build-wasm`) if solver/service code changed
