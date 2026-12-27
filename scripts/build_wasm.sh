#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[build_wasm] Compiling exile-craft-mdp for wasm32-unknown-unknown (release)..."
cargo build \
  --target wasm32-unknown-unknown \
  --release \
  --no-default-features \
  --features wasm \
  --offline

OUT_DIR="$ROOT_DIR/app/public/wasm"
mkdir -p "$OUT_DIR"
WASM_SRC="$ROOT_DIR/target/wasm32-unknown-unknown/release/exile_craft_mdp.wasm"
WASM_DST="$OUT_DIR/exile_craft_mdp.wasm"
cp "$WASM_SRC" "$WASM_DST"

SIZE_BYTES=$(wc -c < "$WASM_DST" | tr -d ' ')
SIZE_KB=$(awk "BEGIN { printf \"%.1f\", $SIZE_BYTES / 1024 }")
echo "[build_wasm] Built $WASM_DST (${SIZE_KB} KB / ${SIZE_BYTES} bytes)"
