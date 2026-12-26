# `PoE2-CraftBench` v2 Research Kit (Exact SSP MDPs × NVIDIA Kumo)

Adversarially hardened relational dataset pipeline supporting all 3 arXiv papers:
- **Instant Buyout Only (`--status securable`) by default:** Binding Merchant Tab asks (no fake whisper price-fixers, and listings remain live 24/7 while sellers are offline so delisting = real market exit!).
- **Top 10 bases × 12 crafting slots (`120` verified RePoE bases)** covering all 6 armour defense archetypes (`AR`, `EV`, `ES`, `AR/EV`, `AR/ES`, `EV/ES`), Focuses, Quivers, Belts, Amulets, Rings, Bows, Traps, and Wands.
- **Category-pooled 3-price-band queries (`0.2-2d`, `2-15d`, `15-150d`):** Automatically excludes `99 mirror` meme tabs and captures unbiased market share across all archetypes in 4 searches/slot.
- **True `/fetch` survival verifier (`--mode verify`):** Direct ID re-checks (`0` searches) so "pushed off page 1" is never mistaken for a sale.
- **Dynamic 4-bucket GGG rate limiter** (`10s / 60s / 300s / 21600s` windows) + **self-calibrating hot-base velocity promotion** + `meta_watchlist.json` creator shock log.

---

## Quickstart

### Track A — Paper 2 Concrete Rollout Dataset (Offline, Zero Trade Calls)
```bash
./target/release/exile-craft-mdp --repoe-dir data/live/repoe --prices data/live/prices.json \
  dump-rollouts examples/poe2_vile_robe_es_full_repoe.toml --rollouts 1000
python3 research/collector.py --mode export
```

### Track B — Papers 1 & 3 Live Instant-Buyout Market Collector
```bash
# Single quick smoke test on gloves & traps
python3 research/collector.py --mode all --slots gloves,trap --max-items 20 --floor-batch 4

# Polite continuous background collector (every 30 min, ~40-50 searches/hr, well below GGG's 100/hr cap)
python3 research/collector.py --mode all --interval-min 30 --floor-batch 12 --verify-batch 100
```
