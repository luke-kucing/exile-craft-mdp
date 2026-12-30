.DEFAULT_GOAL := help

SHELL := /bin/bash
LEAGUE ?= Conquerors of Wraeclast
GAME ?= poe2
HOST ?= 127.0.0.1
PORT ?= 8787

.PHONY: help setup build build-cli build-server build-wasm build-ui build-desktop \
        serve dev test test-fast check fmt sync-data bench clean

help: ## Show available commands
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make \033[36m<target>\033[0m\n\nTargets:\n"} /^[a-zA-Z0-9_-]+:.*?##/ { printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2 }' $(MAKEFILE_LIST)

setup: ## Install frontend dependencies and ensure wasm32 Rust target is installed
	rustup target add wasm32-unknown-unknown
	cd app && npm ci

build: build-cli build-server build-wasm build-ui ## Build CLI, web server, WASM solver, and frontend bundle

build-cli: ## Build release CLI binary (exile-craft-mdp)
	cargo build --release --bin exile-craft-mdp

build-server: ## Build release web server binary (exile-craft-server)
	cargo build --release --features server --bin exile-craft-server

build-wasm: ## Build in-browser WebAssembly solver into app/public/wasm/
	bash scripts/build_wasm.sh

build-ui: ## Type-check and build the React/Vite frontend bundle
	cd app && npm run build

build-desktop: build-wasm build-ui ## Stage bundled data and build the Tauri desktop app installer
	mkdir -p app/src-tauri/resources
	rm -rf app/src-tauri/resources/data app/src-tauri/resources/examples
	cp -R data app/src-tauri/resources/data
	cp -R examples app/src-tauri/resources/examples
	cd app && npx tauri build

serve: build-server build-ui ## Build and run ExileCraft Studio locally on http://$(HOST):$(PORT)
	./target/release/exile-craft-server --host $(HOST) --port $(PORT)

dev: ## Start backend API server (8787) and Vite hot-reload dev server (5173)
	cargo run --release --features server --bin exile-craft-server -- --host $(HOST) --port $(PORT) & \
	SERVER_PID=$$!; \
	trap "kill $$SERVER_PID 2>/dev/null || true" EXIT; \
	cd app && npm run dev

test: ## Run full Rust release test suite and frontend TypeScript check
	cargo test --release
	cd app && npx tsc --noEmit

test-fast: ## Run unit tests only (skip heavy integration tests)
	cargo test --release --lib

check: ## Run fast compile checks across core crate, server, Tauri, and TypeScript
	cargo check --all-targets --features server
	cargo check --manifest-path app/src-tauri/Cargo.toml
	cd app && npx tsc --noEmit

fmt: ## Format Rust source files with rustfmt
	cargo fmt --all

sync-data: build-cli ## Sync live RePoE JSON + poe.ninja prices (override with GAME=poe2 LEAGUE="...")
	./target/release/exile-craft-mdp sync-data --game $(GAME) --league "$(LEAGUE)" --force

bench: build-cli ## Run the core PoE2 solver benchmark suite
	./target/release/exile-craft-mdp solve examples/poe2_vile_robe_es.toml --repoe-dir data/live/repoe

clean: ## Remove build artifacts (target/ and app/dist/)
	cargo clean
	rm -rf app/dist app/src-tauri/target app/src-tauri/resources
