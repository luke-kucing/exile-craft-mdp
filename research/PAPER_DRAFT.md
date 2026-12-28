# PoE2-CraftBench: Price-Conditioned Neuro-Symbolic Search, Relational Residual Value Functions, and Human Regret in Stochastic Crafting MDPs

**Working Paper / arXiv Preprint Draft** (`cs.AI`, `cs.LG`, `math.OC`)  
**Code & Benchmark Suite:** `exile-craft-mdp` (Rust + WebAssembly + Python/Kumo Relational Bundle)  
**Reproducibility Snapshot:** `PoE2 1.0.0` (`Conquerors of Wraeclast` live `poe.ninja` economy: `1 div = 20.0c | 356.9ex`, 198 items; full 18,770-mod upstream RePoE catalog; deterministic `ModPool` ordering, commit `0481876+`)

---

## Abstract

Combinatorial item crafting in live-economy action RPGs such as *Path of Exile 2* (PoE2) poses a challenging Stochastic Shortest Path (SSP) Markov Decision Process with cyclic reset dynamics, nested optimal-stopping choices (`3-of-N` unveils with conditional rerolls), multi-tier modifier blocking over $>10^{12}$ concrete item states, and time-varying market prices. Standard uninformed breadth-first state expansion suffers severe truncation distortion under practical state budgets (`+122.1%` mean EV error at 6,000 states), while pure black-box RL struggles with 100-step cyclic transitions and high geometric rollout variance.

We introduce **PoE2-CraftBench**, an open, exact RePoE-native SSP benchmark suite and neuro-symbolic solver architecture combining four components: (1) **admissible-heuristic LAO\*** over cyclic crafting envelopes, (2) **Price-Conditioned Late-Milestone Refinement** that dynamically strips state-multiplying mechanics when their live market click cost exceeds coarse remaining value, (3) **Certified Top-$K$ Neural Action Steering** (a `34.9 KB` action-ranking prior achieving `95.2%` zero-shot Top-8 recall on unseen crafts) paired with **Cross-Economy Policy-RAG** warm-starting (`1.62×` speedup, `-37.4%` Howard PI sweeps, $|\Delta V^*| \le 1.1\times 10^{-7}$), and (4) a **1.96M-step / 6.02M-modifier relational dataset** (`poe2-craftbench-kumo-v1`, Parquet) for **concrete-vs-abstract residual value modeling**. Across 8 representative PoE2 1.0 crafts, `Steered-LAO*` (6k cap) achieves **`-2.57%` mean EV relative to a 30k-state BFS oracle** (beating truncated BFS on hard multi-mod crafts) with **`12.8×` fewer graph edges** and **`2.78×` faster wall-clock solve times**. Finally, a **Human-vs-MDP Regret Audit** across 6 widely used community strategies (verified via 1,000 concrete RePoE rollouts each) reveals a median player overspend of **`+507.7 div` (`+1,797%`)**, demonstrating substantial decision value from exact Bellman optimization.

---

## 1. Introduction

Real-world sequential manufacturing and virtual-economy crafting share three properties that stress both classical planning and modern reinforcement learning:
1. **Cyclic, non-monotone stochastic transitions:** Actions can add, overwrite, annul, fracture, or completely reset an item, inducing large strongly connected components (SCCs) in the state graph rather than a DAG.
2. **Embedded inner-loop optimal stopping:** PoE2's Abyssal Desecration (`Well of Souls`) presents 3 randomly drawn modifiers and lets the agent choose the best one; adding *Omen of Abyssal Echoes* grants a conditional reroll of all 3 options, embedding a 2-stage optimal stopping problem inside every Bellman backup.
3. **Price-coupled state-space explosion:** Endgame mechanics such as *Omen of Whittling* (tracks lowest-ilvl junk prefix/suffix, `9×` state blowup), *Forgemarks* (`6×`), and *Fracturing Orbs* (`4×`) multiply the abstract state space even when live market prices make those mechanics strictly suboptimal on early or low-budget crafts.

Rather than replacing exact dynamic programming with a neural network—which risks illegal crafting moves and hallucinated low-cost paths—we adopt a **neuro-symbolic division of labor**:
- **Exact symbolic Bellman backups** (Tarjan-SCC Howard Policy Iteration with verified residual $<10^{-5}$) guarantee every reported Expected Value (EV) is a **certified, physically realizable upper bound** on true $V^*$.
- **Learned neural & relational models** focus strictly on **search steering** (which 8 of 40+ legal actions to expand in LAO\*), **cross-economy policy retrieval** (warm-starting Howard PI when currency prices shift), and **concrete-vs-abstract residual estimation** ($\widehat{\Delta V}(x)$ over raw relational item-modifier tables).

---

## 2. Formal Problem Formulation

### 2.1 Crafting SSP MDP with Choice-Reveal & Buy-In Optimization
Given a base item $b$, item level $\text{ilvl}$, live currency price vector $p_t \in \mathbb{R}_+^{|\mathcal{C}|}$, and conjunctive/disjunctive target goal $\mathcal{G} = (\mathcal{M}_{\text{all}}, \{(k_j, \mathcal{M}_j)\}_j)$ over RePoE modifier families, an abstract state $s = \phi(x) \in \mathcal{S}$ tracks item rarity, open prefix/suffix slots, satisfied target bitmask, wrong-tier blocked target bitmask, fractured/crafted/desecrated slots, unrevealed bone/mark state, and optional Whittling/Homogenising tracking bits.

Each legal action $a \in \mathcal{A}(s)$ has live market cost $c(a; p_t) > 0$ and transition kernel of one of three forms:
1. **Standard Stochastic:** $Q(s, a) = c(a; p_t) + \sum_{s'} P(s' \mid s, a)\, V(s')$.
2. **3-Choice Reveal (Desecration):** $Q(s, a) = c(a; p_t) + \sum_{D} P(D \mid s, a) \min_{u \in D} V(u)$.
3. **2-Stage Optimal Stopping Reveal (+ Abyssal Echoes):**
   $$v_{\text{reroll}} = \sum_{D_2} P(D_2 \mid s, a) \min_{u \in D_2} V(u), \qquad Q(s, a) = c(a; p_t) + \sum_{D_1} P(D_1 \mid s, a) \min\!\Big(\min_{u \in D_1} V(u),\; v_{\text{reroll}}\Big).$$

The Bellman optimality operator $V^*(s) = \min_{a \in \mathcal{A}(s)} Q^*(s, a)$ (with $V^*(g) = 0$ for $g \in \mathcal{G}$) is solved via **Tarjan-SCC Howard Policy Iteration**, solving each induced-policy SCC linearly via dense partial-pivoting LU ($m \le 96$) or Jacobi-preconditioned BiCGSTAB with Gauss-Seidel fallback ($m > 96$). Over candidate market entry bases $b_0 \in \mathcal{B}$ (clean normal, magic 1-mod, pre-fractured), optimal total cost is $\min_{b_0 \in \mathcal{B}} [\text{cost}(b_0) + V^*(\phi(b_0))]$.

---

## 3. Neuro-Symbolic Methods

### 3.1 Admissible-Heuristic LAO\*
We construct a fast, provably admissible lower bound $h(s) \le V^*(s)$ by precomputing per-target upper-bound hit probabilities $p_{\max}(a, i)$ across all regular, catalysed, essence, and 3-choice desecration pools, and bounding remaining cost via minimum cost-per-probability ratio across unsatisfied goal clauses (accounting for free reveals on already-paid unrevealed bones). LAO\* expands only fringe states reachable under the current greedy policy envelope $G_\pi$, running exact SCC policy backups until $G_\pi$ has zero unexpanded fringe nodes.

### 3.2 Price-Conditioned Late-Milestone Refinement
Instead of allocating state-multiplying dimensions globally from state 0, we run a 2-pass refinement:
1. **Pass 1 (Coarse Solve):** Solve LAO\* with state-multiplying lock/finisher dimensions stripped to obtain coarse value estimates $V_{\text{coarse}}(s)$.
2. **Pass 2 (Price-Conditioned Pruning & Gating):** Drop any late mechanic $m$ globally when $\max_{s} V_{\text{coarse}}(s) \le \alpha \cdot p_t(m)$, and gate individual expensive actions at state $s$ whenever $\alpha \cdot c(a; p_t) > V_{\text{coarse}}(s)$. Because $p_t(m)$ is read from live `poe.ninja` prices, the solver automatically prunes mechanics like *Omen of Light* (`20.0d`) or *Chaos Whittling* (`17.8d` in late-league inflation) on mid-tier crafts while retaining them on mirror-tier wands and amulets.

### 3.3 Certified Top-$K$ Neural Action Steering & Policy-RAG
- **Model A (`SteeringModel`, 34.9 KB JSON):** A lightweight price- and pool-conditioned neural ranker trained on `(state, action, Q*)` groups across economy regimes. Inside `Steered-LAO*`, we expand only the top-$K$ ranked actions ($K=8$) plus a safety floor (cheapest basic orb + restart). Because Bellman backups remain exact over the steered subgraph, **`Steered-LAO*` can never hallucinate an optimistically biased EV**.
- **Policy-RAG Warm-Start:** Each solved craft is embedded by structural & economic signature; when market prices change, retrieving the closest indexed policy warm-starts Howard PI via backward-BFS cycle repair, preserving exact optimality ($|\Delta V^*| \le 10^{-7}$).

### 3.4 Relational Concrete-vs-Abstract Residual Value Modeling (Kumo Schema)
Abstracting $>10^{12}$ concrete 6-mod items into `CraftState` introduces a concrete-vs-abstract gap driven by specific mod-group blocking weights and exact low-ilvl Whittling tie-breaks. We export a 5-file relational schema (`crafts`, `currency_prices`, `mdp_rollouts`, `rollout_mods`, `kumo_manifest`) designed for direct ingestion into **NVIDIA Kumo Engine** (and standard tabular/relational baselines) to predict the concrete residual:
$$\widehat{\Delta V}(x) = \mathbb{E}\big[V_{\text{concrete}}(x) - V_{\text{MDP}}(\phi(x)) \mid x\big].$$

---

## 4. Experimental Evaluation

All experiments use deterministic `ModPool` ordering, full 18,770-mod PoE2 RePoE data, and live `Conquerors of Wraeclast` `poe.ninja` prices (`1 div = 20.0c | 356.9ex`, 198 items). All artifacts reside in [`research/results/v1/`](results/v1/).

### 4.1 Solver Scaling & Optimality Ablation (`bench-solvers`)

Table 1 compares all 7 strategies at a `6,000`-state cap against a `30,000`-state goal-pruned BFS oracle across 8 representative PoE2 1.0 crafts (`2-mod`, `3-mod`, `4-mod`, `Precursor Tablet`, and `at_least` goals).

| Strategy | Mean EV Gap vs. 30k Oracle | Median EV Gap | Mean States | Mean Edges | Mean Solve (ms) | Cap Hits (/8) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bfs_capped` (6k) | `+122.09%` | `+0.64%` | `3,930` | `70,395` | `1,570` | `5` |
| `bfs_pruned` (6k) | `+103.33%` | `+0.00%` | `3,600` | `62,789` | `1,185` | `4` |
| `lao_star` (6k) | `+10.43%` | `+0.00%` | `3,859` | `58,305` | `4,600` | `5` |
| `lao_star_pruned` (6k) | `+1.90%` | `+0.00%` | `3,545` | `52,637` | `2,452` | `4` |
| **`late_refinement` (6k)** | **`+0.83%`** | **`+0.00%`** | **`2,817`** | **`35,392`** | `2,589` | **`3`** |
| **`steered_lao_star` (6k)** | **`-2.57%`** | `+0.04%` | `3,538` | **`20,887`** | **`2,190`** | `4` |
| `bfs_oracle` (30k) | `+0.00%` | `+0.00%` | `15,600` | `266,338` | `6,077` | `4` |

Per-craft highlights:
- **`goal_ring_life_rarity_res` (4-mod `at_least` Ring):** `BFS (6k)` suffers catastrophic truncation (`+895.95%` EV error). `Steered-LAO* (6k)` drops the gap to **`+0.83%`** (`18.60d` vs `18.44d`) with **`19.6×` fewer edges** (`16,797` vs `328,518`) and **`3.4×` faster solve time** (`5.57 s` vs `18.92 s`).
- **`poe2_solar_amulet_3skills_spirit`:** `Late Refinement (6k)` prunes `OmenOfLight` globally, cutting graph edges by **`227×`** (`2,847` vs `646,629`) and achieving **`-2.80%` lower EV** (`121.81d` vs `125.32d`) than the 30k BFS oracle.
- **`goal_800_pdps_mace`:** `LAO*`, `Late Refinement`, and `Steered-LAO*` (6k) all beat the 30k BFS oracle by **`-23.2%`** (`32.97d` vs `42.90d`) because BFS exhausts 30k states on shallow dead-end branches before reaching the endgame weapon transitions.
- **Zero-Shot LOCO Action Steering (`steering_loco.json`):** Across 8 Leave-One-Craft-Out folds (`10,590` state-action groups), the `34.9 KB` model achieves **`95.23%` Top-8 recall**, **`88.58%` Top-6 recall**, **`70.17%` Top-3 recall**, and **`3.04`** mean optimal rank out of 30–50 legal actions on completely unseen item bases.

![Solver Scaling and LOCO Steering](results/v1/figures/fig1_solver_scaling.png)

### 4.2 Price-Conditioned Late-Milestone Pareto Sweep (`bench-pareto`)

Sweeping $\alpha \in \{1.0, 1.5, 2.5, 4.0\}$ across 3 economy regimes (`day2_league_start`, `week2_live`, `late_league_inflation`) at a tight `2,500`-state cap shows that $\alpha \in [1.5, 2.5]$ achieves near-zero median optimality gap (`0.00%`–`0.03%`) while gating `600`–`1,250` expensive actions per craft. Under `late_league_inflation` (`Omen of Light` at `59.2d`, `Whittling` at `17.8d`), raising $\alpha = 4.0$ on `goal_800_pdps_mace` prunes both dimensions and beats the `15k`-state oracle by **`-36.44%`** (`32.93d` vs `51.81d`).

![Price-Conditioned Pareto Frontier](results/v1/figures/fig2_pareto_frontier.png)

### 4.3 Human-vs-MDP Crafting Regret Audit (`bench-regret`)

We encode 6 canonical PoE2 community strategies—both fixed rule policies (`Pure Chaos Spam`, `Reddit Exalt+Desecrate`, `Over-Splurge Whale`) and constrained sub-MDPs (`Budget Basic Orbs Only`, `Sunk-Cost (No Restart)`, `Greedy Fracture Rush`)—and evaluate exact Bellman cost plus **1,000 concrete RePoE Monte Carlo rollouts** per craft:

| Community Strategy | Evaluation Mode | Applicable Crafts | Median Regret (Div) | Median Regret (%) | Max Regret (Div) |
| --- | --- | ---: | ---: | ---: | ---: |
| `Greedy Fracture Rush` | Constrained Sub-MDP | 2 | `+0.03d` | `+0.1%` | `+0.04d` |
| `Sunk-Cost (No Restart)` | Constrained Sub-MDP | 8 (3 unreachable!) | `+0.00d` | `+0.0%` | `∞` (max finite `+272.7d`) |
| `Pure Chaos Spam` | Fixed Rule Policy | 8 | **`+467.3d`** | **`+1,037%`** | `+108,560d` |
| `Budget Basic Orbs Only` | Constrained Sub-MDP | 8 | **`+1,054.0d`** | **`+1,863%`** | `+47,677d` |
| `Reddit Exalt+Desecrate` | Fixed Rule Policy | 8 | **`+1,735.0d`** | **`+4,952%`** | `+200,025d` |
| `Over-Splurge Whale` | Fixed Rule Policy | 7 | **`+3,773.7d`** | **`+4,989%`** | `+7,587d` |

Across all 38 applicable finite rows, **median human regret is `+507.7 div` (`+1,797%`)**, and refusing to abandon/restart bricked bases (`Sunk-Cost`) makes **3 of 8 crafts mathematically unreachable** (infinite expected cost). Concrete 1,000-rollout RePoE simulation closely validates the analytical regret magnitudes across all 8 crafts (Figure 3b).

![Human-vs-MDP Crafting Regret](results/v1/figures/fig3_human_regret.png)

### 4.4 Relational Concrete-vs-Abstract Residual Modeling (`poe2-craftbench-kumo-v1`) & Policy-RAG

We export **`1,956,327` concrete crafting steps** and **`6,021,491` modifier rows** across `3,075` completed episodes (`8` crafts × `500` requested rollouts) into 4 Snappy Parquet tables (`106.5 MB` total vs. `798.5 MB` CSV, `7.5×` compression) ready for raw NVIDIA Kumo Engine ingestion.

Evaluating on a strict zero-leakage **80/20 episode split** (`episode_id % 5 == 0`, `2,456` train / `619` test episodes; `423,205` train / `109,850` test sampled steps with aggregated relational modifier features):

| Model | Held-Out RMSE (div) | RMSE Δ | Held-Out MAE (div) | Rel MAE (%) | Mean Bias (div) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw Abstract MDP (`V_MDP`) | `68.61` | `0.00%` | `42.28` | `75.92%` | `+1.84` |
| Linear Ridge Residual (`λ=10`) | `67.59` | `-1.48%` | `42.29` | `76.13%` | **`+1.08`** (`-41%`) |
| **MLP (64×32 ReLU) Residual** | **`67.47`** | **`-1.65%`** | `42.13` | `75.80%` | `+1.35` |
| LightGBM L2 (Relational) | `67.68` | `-1.35%` | `42.25` | `76.14%` | `+1.22` |
| **LightGBM Huber (Relational)** | `68.56` | `-0.07%` | **`41.71`** (`-1.35%`) | **`74.20%`** (`-2.26%`) | `+4.08` |

**Three key scientific insights from the residual & RAG experiments:**
1. **Dominance of exact symbolic priors under geometric noise:** Because single-episode crafting costs follow heavy-tailed geometric/phase-type distributions (`std ≈ mean`, raw `Rel MAE = 75.9%`), the exact abstract MDP already captures >98% of predictable variance globally—yet **per-craft systematic abstraction bias is large and cleanly removable**: residual models slash bias by **95%** on `Solar Amulet` (`+14.65d → +0.76d`), **70%** on `Siphoning Wand` (`-22.55d → -6.80d`, `-5.19%` MAE), **46%** on `Gemini Bow` (`+12.73d → +6.92d`), and cut RMSE by **`85.2%`** on `Ring 100 Life + Rarity + Res` (`19.30d → 2.87d`) and **`97.5%`** on `800 pDPS Mace` (`31.78d → 0.79d`).
2. **Concrete mod-group weight blocking drives the abstraction gap:** On the full 1.96M-step Rust Ridge fit, `#1 concrete_blocked_weight_s_frac (-10.37 d/SD)` and `#2 concrete_blocked_weight_p_frac (-9.56 d/SD)` are the strongest predictors of `V_concrete - V_MDP`. Sample-efficiency ablations show residual learners require $\ge 25,000$ concrete steps to outperform the raw MDP prior (overfitting below `5,000` steps).
3. **Cross-Economy vs. Cross-Craft Policy-RAG (Honest Negative Result):** Warm-starting Howard PI from a solved policy across shifted market regimes (`Week-2 Live` → `Day-2` / `Late Inflation`, $n=16$) cuts iterations by **`37.4%`** (`8.69 → 5.44` sweeps) for **`1.62×` mean speedup** (up to `2.23×`) at exact optimality (`max |ΔEV| = 1.13×10⁻⁷`). Conversely, naive **cross-craft** state-policy transfer ($n=8$) slows convergence (`-14.9%`, `0.93×`), demonstrating why cross-craft generalization requires **action-ranking priors (Model A Steering, `95.2%` Top-8 LOCO recall)** rather than raw state-action copying.

![Concrete Residual Models and Policy-RAG Speedup](results/v1/figures/fig4_kumo_residual_and_rag.png)

---

## 5. Limitations & Ongoing Work (Papers 1 & 3)

- **Temporal Market Data for Optimal Stopping (Paper 1) & Market Efficiency (Paper 3):** The present results establish the exact SSP oracle, neuro-symbolic search acceleration, human regret audit, and Paper 2's zero-scraping relational residual benchmark. Our polite multi-segment market collector (`research/collector.py`, tracking `clean_base`, `magic_base`, `fractured_base`, and `finished_rare` listings alongside hourly `poe.ninja` prices) is ready to collect 14–28 days of temporal snapshots for evaluating the **Optimizer's Curse** in Kumo-predicted resale stopping and empirical player risk-aversion premia ($M(x,t)$ vs. $C^*_{\text{EV}}, C^*_{\text{p90}}$).
- **Kumo Engine End-to-End Comparison:** The exported 4-table Parquet bundle (`research/results/v1/kumo_bundle/*.parquet`) directly supports native **Kumo Relational Foundation Model (RFM)** training over `(mdp_rollouts ↔ rollout_mods ↔ crafts ↔ currency_prices)` via PQL `PREDICT mdp_rollouts.residual_div`, enabling a direct head-to-head comparison against our flattened Ridge/MLP/LightGBM baselines.

---

## 6. Reproducibility

All experiments are deterministically reproducible via the compiled Rust binary and Python analysis script:
```bash
./target/release/exile-craft-mdp --prices data/live/prices.json train-steering --cap 6000 --json > research/results/v1/steering_loco.json
./target/release/exile-craft-mdp --prices data/live/prices.json bench-solvers --cap 6000 --oracle-cap 30000 --out research/results/v1/bench_solvers.json
./target/release/exile-craft-mdp --prices data/live/prices.json bench-pareto --cap 2500 --oracle-cap 15000 --out research/results/v1/bench_pareto.json
./target/release/exile-craft-mdp --prices data/live/prices.json bench-rag --cap 4000 --out research/results/v1/bench_rag.json
./target/release/exile-craft-mdp --prices data/live/prices.json bench-regret --cap 6000 --concrete-rollouts 1000 --out research/results/v1/bench_regret.json
./target/release/exile-craft-mdp --prices data/live/prices.json export-kumo --out-dir research/results/v1/kumo_bundle --rollouts 500 --cap 6000 --seed 42
research/.venv/bin/python research/run_analysis.py
```
