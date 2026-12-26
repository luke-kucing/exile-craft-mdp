# `PoE2-CraftBench` Research Kit (Exact SSP MDPs × NVIDIA Kumo)

This directory contains the relational schema, polite economy/trade collector, and rollout ingestion pipeline supporting all three arXiv research tracks:
1. **Paper 1 (Decision-Focused Optimal Stopping):** Optimizer's Curse when plugging Kumo Relational price predictions (both **buy-in bases** and **finished/near-miss rares**) into Bellman stopping.
2. **Paper 2 (Neuro-Symbolic Residual Value Functions):** Zero-scraping concrete-item residual learning $\widehat{\Delta V}(x) = V_{\text{concrete}}(x) - V_{\text{MDP}}(\phi(x))$ on full 18,770-mod upstream RePoE.
3. **Paper 3 (Market Efficiency & Arbitrage Bounds):** Testing whether live player markets obey exact stochastic production cost frontiers $(C^*_{\text{EV}}, C^*_{\text{p90}})$ and forecasting spreads with Kumo Forecast + Relational.

---

## Quickstart

### Track A — Paper 2 Concrete Rollout Dataset (Works Offline Today, Zero Trade Calls)
```bash
# 1. Generate relational concrete-item trajectories on full 18,770-mod RePoE
./target/release/exile-craft-mdp \
  --repoe-dir data/live/repoe --prices data/live/prices.json \
  dump-rollouts examples/poe2_vile_robe_es_full_repoe.toml --rollouts 1000

./target/release/exile-craft-mdp \
  --repoe-dir data/live/repoe --prices data/live/prices.json \
  dump-rollouts examples/poe2_gemini_bow_phys_full_repoe.toml --rollouts 1000

# 2. Ingest into SQLite + export normalized CSV / Parquet tables for raw Kumo Engine
python3 research/collector.py --mode export
```

### Track B — Papers 1 & 3 Live Market Collector (Bases + Fractured Bases + Finished Rares + Mats)
```bash
# Hourly currency/mat snapshot (poe.ninja + poe2scout)
python3 research/collector.py --mode economy --league "Conquerors of Wraeclast"

# Polite background collector: top 5 bases × 9 slots (45 bases) × 4 segments (clean/magic/fractured/rare)
python3 research/collector.py --mode all --league "Conquerors of Wraeclast" --top-k 5 --interval-min 60

# Or focus on specific slots (e.g., gloves, trap, body_armour, bow, ring)
python3 research/collector.py --mode all --slots gloves,trap,body_armour,bow,ring --top-k 5 --interval-min 60
```
*(Optional: `pip install -r research/requirements.txt` enables direct Parquet export via DuckDB for zero-copy ingestion into raw Kumo Engine.)*
