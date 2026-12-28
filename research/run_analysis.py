#!/usr/bin/env python3
"""
PoE2-CraftBench Research Analysis, ML Baselines & Publication Figures.

Consumes the deterministic Rust experiment outputs in `research/results/v1/` and
the 5-file Kumo relational rollout bundle (`1.96M` steps, `6.02M` mod rows),
exports Parquet tables for direct NVIDIA Kumo Engine ingestion, evaluates
Paper 2 concrete-vs-abstract residual models (Raw MDP vs Ridge vs MLP vs LightGBM),
and generates 4 publication-grade arXiv figures + `paper_metrics.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "research" / "results" / "v1"
KUMO_DIR = RES_DIR / "kumo_bundle"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def export_parquet_tables() -> dict:
    """Convert the Kumo CSV tables to snappy Parquet for fast Kumo Engine / DuckDB loading."""
    sizes = {}
    for name in ["crafts", "currency_prices", "mdp_rollouts", "rollout_mods"]:
        csv_path = KUMO_DIR / f"{name}.csv"
        pq_path = KUMO_DIR / f"{name}.parquet"
        if not pq_path.exists():
            table = pacsv.read_csv(csv_path)
            pq.write_table(table, pq_path, compression="snappy")
        sizes[name] = {
            "csv_mb": round(csv_path.stat().st_size / (1024 * 1024), 2),
            "parquet_mb": round(pq_path.stat().st_size / (1024 * 1024), 2),
        }
    return sizes


def build_relational_step_dataframe() -> pd.DataFrame:
    """
    Build relational step-level feature table by aggregating `rollout_mods.parquet`
    onto `mdp_rollouts.parquet` and joining `crafts.parquet`.
    Uses deterministic episode-level subsampling (up to 400k steps across ALL 3,075 episodes)
    so every craft and every episode is represented without OOM.
    """
    crafts = pd.read_parquet(KUMO_DIR / "crafts.parquet")
    rollouts = pd.read_parquet(KUMO_DIR / "mdp_rollouts.parquet")

    # Deterministic per-craft stride so all 8 crafts & all 3,075 episodes are represented
    # while keeping exact `episode_id % 5 == 0` zero-leakage episode split intact!
    # Keep every step for crafts with <= 80k steps, and stride evenly for ultra-long crafts.
    parts = []
    for cid, grp in rollouts.groupby("craft_id", sort=True):
        if len(grp) > 80_000:
            stride = max(1, len(grp) // 80_000)
            parts.append(grp.iloc[::stride])
        else:
            parts.append(grp)
    sub = pd.concat(parts, ignore_index=True)

    # Filter rollout_mods to selected step_ids via fast pyarrow / pandas merge
    step_set = set(sub["step_id"].to_numpy())
    mods_pf = pq.ParquetFile(KUMO_DIR / "rollout_mods.parquet")
    agg_chunks = []
    for rg in range(mods_pf.num_row_groups):
        chunk = mods_pf.read_row_group(
            rg,
            columns=[
                "step_id",
                "side",
                "tier",
                "req_ilvl",
                "weight",
                "is_target",
                "is_fractured",
                "is_desecrated",
            ],
        ).to_pandas()
        chunk = chunk[chunk["step_id"].isin(step_set)]
        if chunk.empty:
            continue
        chunk["is_p"] = (chunk["side"] == "prefix").astype(np.int8)
        chunk["is_s"] = (chunk["side"] == "suffix").astype(np.int8)
        chunk["w_p"] = chunk["weight"] * chunk["is_p"]
        chunk["w_s"] = chunk["weight"] * chunk["is_s"]
        g = chunk.groupby("step_id", sort=False).agg(
            num_mods=("tier", "size"),
            num_p=("is_p", "sum"),
            num_s=("is_s", "sum"),
            num_target=("is_target", "sum"),
            num_fractured=("is_fractured", "sum"),
            num_desecrated=("is_desecrated", "sum"),
            sum_weight_p=("w_p", "sum"),
            sum_weight_s=("w_s", "sum"),
            sum_req_ilvl=("req_ilvl", "sum"),
            min_req_ilvl=("req_ilvl", "min"),
            max_tier=("tier", "max"),
        )
        agg_chunks.append(g)

    mod_agg = pd.concat(agg_chunks).groupby("step_id", sort=False).agg(
        num_mods=("num_mods", "sum"),
        num_p=("num_p", "sum"),
        num_s=("num_s", "sum"),
        num_target=("num_target", "sum"),
        num_fractured=("num_fractured", "sum"),
        num_desecrated=("num_desecrated", "sum"),
        sum_weight_p=("sum_weight_p", "sum"),
        sum_weight_s=("sum_weight_s", "sum"),
        sum_req_ilvl=("sum_req_ilvl", "sum"),
        min_req_ilvl=("min_req_ilvl", "min"),
        max_tier=("max_tier", "max"),
    )
    mod_agg["mean_req_ilvl"] = mod_agg["sum_req_ilvl"] / mod_agg["num_mods"].clip(lower=1)
    mod_agg = mod_agg.drop(columns=["sum_req_ilvl"]).reset_index()

    df = sub.merge(mod_agg, on="step_id", how="left").merge(
        crafts[["craft_id", "ilvl", "target_count", "mdp_ev_div", "graph_states"]],
        on="craft_id",
        how="left",
    )
    for col in [
        "num_mods",
        "num_p",
        "num_s",
        "num_target",
        "num_fractured",
        "num_desecrated",
        "sum_weight_p",
        "sum_weight_s",
        "min_req_ilvl",
        "max_tier",
        "mean_req_ilvl",
    ]:
        df[col] = df[col].fillna(0.0)
    df["v_mdp_ratio"] = df["v_mdp_div"] / df["mdp_ev_div"].clip(lower=1.0)
    df["step_progress"] = df["num_target"] / df["target_count"].clip(lower=1.0)
    df["log_v_mdp"] = np.log1p(df["v_mdp_div"].clip(lower=0.0))
    df["log_sum_w_p"] = np.log1p(df["sum_weight_p"].clip(lower=0.0))
    df["log_sum_w_s"] = np.log1p(df["sum_weight_s"].clip(lower=0.0))
    return df


def eval_predictions(y_true: np.ndarray, v_mdp: np.ndarray, dv_pred: np.ndarray) -> dict:
    v_pred = np.maximum(0.0, v_mdp + dv_pred)
    err = y_true - v_pred
    raw_err = y_true - v_mdp
    rmse = float(np.sqrt(np.mean(err**2)))
    mae = float(np.mean(np.abs(err)))
    bias = float(np.mean(err))
    raw_rmse = float(np.sqrt(np.mean(raw_err**2)))
    raw_mae = float(np.mean(np.abs(raw_err)))
    # Normalized / scale-invariant metrics (relative to V_MDP)
    scale = np.maximum(v_mdp, 1.0)
    rel_mae = float(np.mean(np.abs(err) / scale))
    raw_rel_mae = float(np.mean(np.abs(raw_err) / scale))
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "bias": round(bias, 4),
        "rmse_reduction_pct": round(100.0 * (raw_rmse - rmse) / max(raw_rmse, 1e-9), 2),
        "mae_reduction_pct": round(100.0 * (raw_mae - mae) / max(raw_mae, 1e-9), 2),
        "rel_mae_pct": round(100.0 * rel_mae, 2),
        "rel_mae_reduction_pct": round(100.0 * (raw_rel_mae - rel_mae) / max(raw_rel_mae, 1e-9), 2),
    }


def run_paper2_residual_experiments(df: pd.DataFrame) -> dict:
    """Compare Raw MDP, Linear Ridge, MLP, and LightGBM on exact 80/20 episode split + LOCO + sample efficiency."""
    feature_cols = [
        "v_mdp_div",
        "log_v_mdp",
        "v_mdp_ratio",
        "step_index",
        "action_cost_div",
        "weight_delta_p",
        "weight_delta_s",
        "min_junk_ilvl",
        "num_mods",
        "num_p",
        "num_s",
        "num_target",
        "num_fractured",
        "num_desecrated",
        "log_sum_w_p",
        "log_sum_w_s",
        "mean_req_ilvl",
        "min_req_ilvl",
        "max_tier",
        "ilvl",
        "target_count",
        "step_progress",
    ]
    # Add craft one-hot for in-distribution relational evaluation; omit for LOCO zero-shot
    craft_ids = sorted(df["craft_id"].unique().tolist())
    df_oh = pd.get_dummies(df["craft_id"], prefix="craft", dtype=np.float32)
    X_id = pd.concat([df[feature_cols].astype(np.float32), df_oh], axis=1)
    X_zs = df[feature_cols].astype(np.float32)

    y_res = df["residual_div"].to_numpy(dtype=np.float64)
    y_true = df["realized_remaining_div"].to_numpy(dtype=np.float64)
    v_mdp = df["v_mdp_div"].to_numpy(dtype=np.float64)

    is_test = (df["episode_id"].to_numpy() % 5) == 0
    is_train = ~is_test

    X_tr, X_te = X_id.loc[is_train].to_numpy(), X_id.loc[is_test].to_numpy()
    y_tr, y_te = y_res[is_train], y_res[is_test]
    v_te, yt_te = v_mdp[is_test], y_true[is_test]

    results: dict = {
        "n_sampled_steps": int(len(df)),
        "train_steps": int(is_train.sum()),
        "test_steps": int(is_test.sum()),
        "train_episodes": int(df.loc[is_train, "episode_id"].nunique()),
        "test_episodes": int(df.loc[is_test, "episode_id"].nunique()),
        "models": {},
    }

    # 0. Raw MDP baseline
    results["models"]["raw_mdp"] = eval_predictions(yt_te, v_te, np.zeros_like(v_te))

    # 1. Linear Ridge baseline
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr_s, y_tr)
    pred_ridge = ridge.predict(X_te_s)
    results["models"]["ridge"] = eval_predictions(yt_te, v_te, pred_ridge)

    # 2. MLP (64x32 ReLU) baseline (cap at 120k train rows for fast convergence)
    rng = np.random.default_rng(42)
    mlp_idx = rng.choice(len(X_tr_s), size=min(120_000, len(X_tr_s)), replace=False)
    mlp = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        alpha=1e-2,
        batch_size=512,
        max_iter=25,
        early_stopping=True,
        random_state=42,
    )
    mlp.fit(X_tr_s[mlp_idx], y_tr[mlp_idx])
    pred_mlp = mlp.predict(X_te_s)
    results["models"]["mlp"] = eval_predictions(yt_te, v_te, pred_mlp)

    # 3. LightGBM relational baseline (L2 + Huber)
    lgbm = lgb.LGBMRegressor(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        subsample_for_bin=100_000,
        min_child_samples=50,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(X_tr, y_tr)
    pred_lgb = lgbm.predict(X_te)
    results["models"]["lightgbm_l2"] = eval_predictions(yt_te, v_te, pred_lgb)

    lgbm_huber = lgb.LGBMRegressor(
        objective="huber",
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=63,
        min_child_samples=50,
        colsample_bytree=0.85,
        subsample=0.85,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm_huber.fit(X_tr, y_tr)
    pred_lgb_h = lgbm_huber.predict(X_te)
    results["models"]["lightgbm_huber"] = eval_predictions(yt_te, v_te, pred_lgb_h)

    # Feature importances (top 10)
    importances = sorted(
        zip(X_id.columns.tolist(), lgbm.feature_importances_.tolist()),
        key=lambda kv: kv[1],
        reverse=True,
    )
    results["lgbm_top_features"] = [[k, int(v)] for k, v in importances[:10]]

    # Per-craft breakdown on held-out episodes
    per_craft = {}
    te_crafts = df.loc[is_test, "craft_id"].to_numpy()
    for cid in craft_ids:
        m = te_crafts == cid
        if m.sum() == 0:
            continue
        per_craft[cid] = {
            "test_steps": int(m.sum()),
            "raw_mdp": eval_predictions(yt_te[m], v_te[m], np.zeros(m.sum())),
            "ridge": eval_predictions(yt_te[m], v_te[m], pred_ridge[m]),
            "lightgbm_l2": eval_predictions(yt_te[m], v_te[m], pred_lgb[m]),
        }
    results["per_craft_heldout"] = per_craft

    # Sample-efficiency curve (LightGBM trained on 1k, 5k, 25k, 100k, full steps)
    sample_curve = []
    for n_sub in [1_000, 5_000, 25_000, 100_000, len(X_tr)]:
        if n_sub < len(X_tr):
            idx = rng.choice(len(X_tr), size=n_sub, replace=False)
            xs, ys = X_tr[idx], y_tr[idx]
        else:
            xs, ys = X_tr, y_tr
        m_sub = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=30,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        m_sub.fit(xs, ys)
        ev = eval_predictions(yt_te, v_te, m_sub.predict(X_te))
        ev["n_train_steps"] = int(n_sub)
        sample_curve.append(ev)
    results["sample_efficiency"] = sample_curve

    # Leave-One-Craft-Out (LOCO) Zero-Shot Normalized Residual Transfer (`residual / max(v_mdp, 1)`)
    y_norm_res = np.clip(y_res / np.maximum(v_mdp, 1.0), -2.0, 2.0)
    loco_rows = []
    X_zs_np = X_zs.to_numpy()
    all_crafts_arr = df["craft_id"].to_numpy()
    for held_cid in craft_ids:
        m_te = all_crafts_arr == held_cid
        m_tr = ~m_te
        m_loco = lgb.LGBMRegressor(
            n_estimators=150,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=100,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        m_loco.fit(X_zs_np[m_tr], y_norm_res[m_tr])
        pred_norm = m_loco.predict(X_zs_np[m_te])
        pred_div = pred_norm * np.maximum(v_mdp[m_te], 1.0)
        ev_raw = eval_predictions(y_true[m_te], v_mdp[m_te], np.zeros(m_te.sum()))
        ev_loco = eval_predictions(y_true[m_te], v_mdp[m_te], pred_div)
        loco_rows.append(
            {
                "craft_id": held_cid,
                "raw_rmse": ev_raw["rmse"],
                "loco_rmse": ev_loco["rmse"],
                "rmse_reduction_pct": ev_loco["rmse_reduction_pct"],
                "raw_mae": ev_raw["mae"],
                "loco_mae": ev_loco["mae"],
            }
        )
    results["loco_zero_shot"] = loco_rows
    return results


def style_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 180,
            "savefig.dpi": 220,
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def make_figures(
    solvers: dict, pareto: dict, rag: dict, regret: dict, steering: dict, paper2: dict
) -> None:
    style_matplotlib()

    # --- Figure 1: Solver Scaling & Optimality Gap (7 Strategies) ---
    s_df = pd.DataFrame(solvers["rows"])
    strat_order = [
        ("bfs_capped", "BFS (6k)", "#64748b"),
        ("bfs_pruned", "BFS+Prune (6k)", "#94a3b8"),
        ("lao_star", "LAO* (6k)", "#3b82f6"),
        ("lao_star_pruned", "LAO*+Prune (6k)", "#2563eb"),
        ("late_refinement", "LateRef (6k)", "#8b5cf6"),
        ("steered_lao_star", "Steered-LAO* (6k)", "#f59e0b"),
        ("bfs_oracle", "BFS Oracle (30k)", "#10b981"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    hard_cases = [
        "poe2_siphoning_wand_1_0",
        "poe2_gemini_bow_phys_full_repoe",
        "poe2_solar_amulet_3skills_spirit",
        "goal_800_pdps_mace",
        "goal_ring_life_rarity_res",
    ]
    hard_df = s_df[s_df["case_id"].isin(hard_cases)]

    names, mean_edges, mean_ms, mean_gap, colors = [], [], [], [], []
    for key, label, col in strat_order:
        sub = hard_df[hard_df["strategy"] == key]
        names.append(label)
        mean_edges.append(sub["edges"].mean() / 1000.0)
        mean_ms.append(sub["solve_ms"].mean() / 1000.0)
        mean_gap.append(sub["ev_gap_pct"].mean())
        colors.append(col)

    y_pos = np.arange(len(names))
    bars = ax1.barh(y_pos, mean_edges, color=colors, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names)
    ax1.invert_yaxis()
    ax1.set_xlabel("Mean Graph Edges Expanded (thousands, 5 Hard Crafts)")
    ax1.set_title("(a) Search Graph Compactness vs. 30k Oracle")
    for b, val in zip(bars, mean_edges):
        ax1.text(val + 2.5, b.get_y() + b.get_height() / 2, f"{val:.1f}k", va="center", fontsize=8.5)
    ax1.set_xlim(0, max(mean_edges) * 1.18)

    # Panel B: LOCO Zero-Shot Action Steering Recall across 8 unseen crafts
    folds = steering["loco_folds"]
    short_names = [f["craft_id"].replace("poe2_", "").replace("goal_", "") for f in folds]
    t3 = [f["top3_recall"] * 100 for f in folds]
    t6 = [f["top6_recall"] * 100 for f in folds]
    t8 = [f["top8_recall"] * 100 for f in folds]
    x = np.arange(len(short_names))
    w = 0.25
    ax2.bar(x - w, t3, w, label="Top-3 Recall", color="#3b82f6")
    ax2.bar(x, t6, w, label="Top-6 Recall", color="#8b5cf6")
    ax2.bar(x + w, t8, w, label="Top-8 Recall", color="#f59e0b")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=28, ha="right", fontsize=8)
    ax2.set_ylabel("Zero-Shot Optimal Action Recall (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) Model A Neural Steering (34.9 KB) LOCO Zero-Shot")
    ax2.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_solver_scaling.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: Price-Conditioned Late-Milestone Refinement Pareto Sweep ---
    p_df = pd.DataFrame(pareto["rows"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.3))
    regimes = [
        ("day2_league_start", "Day-2 League Start", "#2563eb", "o"),
        ("week2_live", "Week-2 Live (poe.ninja)", "#10b981", "s"),
        ("late_league_inflation", "Late-League Inflation", "#ef4444", "^"),
    ]
    for r_key, r_label, col, mk in regimes:
        sub = (
            p_df[p_df["economy"] == r_key]
            .groupby("alpha")
            .agg(
                mean_gap=("ev_gap_pct", "mean"),
                med_gap=("ev_gap_pct", "median"),
                mean_gated=("gated_actions", "mean"),
                mean_ms=("solve_ms", "mean"),
            )
            .reset_index()
        )
        ax1.plot(sub["alpha"], sub["med_gap"], marker=mk, color=col, linewidth=2, label=r_label)
        ax2.plot(sub["alpha"], sub["mean_gated"], marker=mk, color=col, linewidth=2, label=r_label)

    ax1.axhline(0.0, color="#334155", linestyle="--", linewidth=0.9)
    ax1.set_xlabel(r"Economic Activation Multiplier $\alpha$ ($V_{\mathrm{coarse}}(s) > \alpha \cdot p_t(m)$)")
    ax1.set_ylabel("Median EV Gap vs. 15k Oracle (%)")
    ax1.set_title("(a) Optimality Gap Across Economy Regimes")
    ax1.legend(frameon=False, fontsize=8.5)

    ax2.set_xlabel(r"Economic Activation Multiplier $\alpha$")
    ax2.set_ylabel("Mean Gated Expensive Actions per Craft")
    ax2.set_title("(b) Price-Conditioned Action Pruning Activity")
    ax2.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_pareto_frontier.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Human-vs-MDP Crafting Regret Audit ---
    r_rows = [r for r in regret["rows"] if r["applicable"] and r.get("human_ev_div") is not None]
    r_df = pd.DataFrame(r_rows)
    strat_agg = (
        r_df.groupby("strategy")
        .agg(
            med_regret_pct=("regret_pct", "median"),
            med_regret_div=("regret_div", "median"),
            count=("regret_div", "size"),
        )
        .sort_values("med_regret_pct", ascending=True)
    )
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    y_p = np.arange(len(strat_agg))
    bar_colors = ["#10b981" if v < 5 else "#f59e0b" if v < 1500 else "#ef4444" for v in strat_agg["med_regret_pct"]]
    ax1.barh(y_p, strat_agg["med_regret_pct"].clip(lower=0.1), color=bar_colors, edgecolor="#1e293b", linewidth=0.6)
    ax1.set_xscale("log")
    ax1.set_yticks(y_p)
    ax1.set_yticklabels(strat_agg.index.tolist())
    ax1.set_xlabel("Median Overspend Regret vs. Exact MDP (%, log scale)")
    ax1.set_title("(a) Median Human Strategy Regret (8 PoE2 1.0 Crafts)")
    for i, (pct, div_v) in enumerate(zip(strat_agg["med_regret_pct"], strat_agg["med_regret_div"])):
        ax1.text(max(pct, 0.12) * 1.18, i, f"+{pct:.0f}% (+{div_v:.0f}d)", va="center", fontsize=8)
    ax1.set_xlim(0.08, strat_agg["med_regret_pct"].max() * 12)

    # Panel B: Exact Analytical vs 1,000-Rollout Concrete RePoE Verification on core crafts
    conc_df = r_df[
        r_df["concrete_human_ev_div"].notna()
        & r_df["concrete_mdp_ev_div"].notna()
        & (r_df["strategy"] == "pure_chaos_spam")
    ].copy()
    c_labels = [c.replace("poe2_", "").replace("goal_", "") for c in conc_df["craft_id"]]
    x = np.arange(len(c_labels))
    w = 0.32
    ax2.bar(x - w / 2, conc_df["concrete_mdp_ev_div"], w, label="Exact MDP (1k Concrete MC)", color="#10b981", edgecolor="#1e293b", linewidth=0.6)
    ax2.bar(x + w / 2, conc_df["concrete_human_ev_div"], w, label="Pure Chaos Spam (1k Concrete MC)", color="#ef4444", edgecolor="#1e293b", linewidth=0.6)
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(c_labels, rotation=28, ha="right", fontsize=8)
    ax2.set_ylabel("Expected Crafting Cost (Divines, log scale)")
    ax2.set_title("(b) Concrete 1,000-Rollout Verification: MDP vs. Pure Chaos")
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_human_regret.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: Paper 2 Kumo Residual Models & Policy-RAG Speedup ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.4))
    m_keys = [
        ("raw_mdp", "Raw Abstract\nMDP", "#64748b"),
        ("ridge", "Linear Ridge\nResidual", "#3b82f6"),
        ("mlp", "MLP (64x32)\nResidual", "#8b5cf6"),
        ("lightgbm_l2", "LightGBM L2\n(Relational)", "#10b981"),
        ("lightgbm_huber", "LightGBM Huber\n(Relational)", "#f59e0b"),
    ]
    labels = [lbl for _, lbl, _ in m_keys]
    rmses = [paper2["models"][k]["rmse"] for k, _, _ in m_keys]
    maes = [paper2["models"][k]["mae"] for k, _, _ in m_keys]
    cols = [c for _, _, c in m_keys]

    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, rmses, w, label="Held-Out RMSE (div)", color=cols, edgecolor="#1e293b", linewidth=0.6)
    b2 = ax1.bar(x + w / 2, maes, w, label="Held-Out MAE (div)", color=cols, alpha=0.55, hatch="//", edgecolor="#1e293b", linewidth=0.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.2)
    ax1.set_ylabel("Held-Out Episode Error (Divines)")
    ax1.set_title("(a) Concrete-vs-Abstract Residual Models (Kumo Bundle)")
    ax1.legend(frameon=False, fontsize=8.2, loc="upper center", ncol=2)
    for b, val in zip(b1, rmses):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.9, f"{val:.1f}", ha="center", fontsize=7.8)
    for b, val in zip(b2, maes):
        ax1.text(b.get_x() + b.get_width() / 2, val + 0.9, f"{val:.1f}", ha="center", fontsize=7.8)
    ax1.set_ylim(0, max(rmses) * 1.25)

    # Panel B: Policy-RAG Cross-Economy Warm-Start Speedup
    rag_ce = pd.DataFrame(rag["cross_economy_rows"])
    rag_agg = (
        rag_ce.groupby("craft_id")
        .agg(
            cold_it=("cold_iters", "mean"),
            warm_it=("warm_iters", "mean"),
            speedup=("speedup_x", "mean"),
        )
        .reset_index()
    )
    r_names = [c.replace("poe2_", "").replace("goal_", "") for c in rag_agg["craft_id"]]
    x2 = np.arange(len(r_names))
    ax2.bar(x2 - 0.18, rag_agg["cold_it"], 0.35, label="Cold Howard PI", color="#64748b")
    ax2.bar(x2 + 0.18, rag_agg["warm_it"], 0.35, label="Policy-RAG Warm Start", color="#10b981")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(r_names, rotation=28, ha="right", fontsize=8)
    ax2.set_ylabel("Mean Policy Iteration Sweeps")
    ax2.set_title(
        f"(b) Policy-RAG Cross-Economy Warm Start ({rag['cross_economy_summary']['avg_speedup_x']:.2f}x Mean Speedup)"
    )
    ax2.legend(frameon=False, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_kumo_residual_and_rag.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    print("[1/4] Exporting Kumo Parquet tables...")
    pq_sizes = export_parquet_tables()

    print("[2/4] Loading JSON benchmark reports...")
    solvers = json.loads((RES_DIR / "bench_solvers.json").read_text())
    pareto = json.loads((RES_DIR / "bench_pareto.json").read_text())
    rag = json.loads((RES_DIR / "bench_rag.json").read_text())
    regret = json.loads((RES_DIR / "bench_regret.json").read_text())
    steering = json.loads((RES_DIR / "steering_loco.json").read_text())
    kumo_summary = json.loads((RES_DIR / "export_kumo_summary.json").read_text())

    print("[3/4] Building relational feature table & running Paper 2 ML baselines...")
    df = build_relational_step_dataframe()
    paper2 = run_paper2_residual_experiments(df)

    print("[4/4] Generating 4 publication figures...")
    make_figures(solvers, pareto, rag, regret, steering, paper2)

    # Compute concise aggregate metrics for the paper
    s_df = pd.DataFrame(solvers["rows"])
    solver_summary = {}
    for strat, g in s_df.groupby("strategy"):
        solver_summary[strat] = {
            "mean_ev_gap_pct": round(float(g["ev_gap_pct"].mean()), 2),
            "median_ev_gap_pct": round(float(g["ev_gap_pct"].median()), 2),
            "mean_states": round(float(g["states"].mean()), 1),
            "mean_edges": round(float(g["edges"].mean()), 1),
            "mean_solve_ms": round(float(g["solve_ms"].mean()), 1),
            "cap_hits": int(g["hit_cap"].sum()),
        }

    loco_folds = steering["loco_folds"]
    steering_summary = {
        "model_bytes": steering["model_bytes"],
        "total_groups": steering["total_groups"],
        "mean_loco_top1": round(100.0 * float(np.mean([f["top1_recall"] for f in loco_folds])), 2),
        "mean_loco_top3": round(100.0 * float(np.mean([f["top3_recall"] for f in loco_folds])), 2),
        "mean_loco_top6": round(100.0 * float(np.mean([f["top6_recall"] for f in loco_folds])), 2),
        "mean_loco_top8": round(100.0 * float(np.mean([f["top8_recall"] for f in loco_folds])), 2),
        "mean_loco_opt_rank": round(float(np.mean([f["mean_opt_rank"] for f in loco_folds])), 2),
    }

    regret_app = [r for r in regret["rows"] if r["applicable"] and r.get("regret_div") is not None]
    regret_summary = {
        "total_rows": len(regret["rows"]),
        "applicable_finite": len(regret_app),
        "applicable_unreachable": sum(1 for r in regret["rows"] if r["applicable"] and r.get("human_ev_div") is None),
        "median_regret_div": round(float(np.median([r["regret_div"] for r in regret_app])), 2),
        "median_regret_pct": round(float(np.median([r["regret_pct"] for r in regret_app])), 1),
        "max_regret_div": round(float(max(r["regret_div"] for r in regret_app)), 1),
        "max_regret_pct": round(float(max(r["regret_pct"] for r in regret_app)), 1),
    }

    metrics = {
        "parquet_sizes": pq_sizes,
        "kumo_table_counts": kumo_summary["table_counts"],
        "rust_ridge_full_dataset": kumo_summary["residual_eval"],
        "solver_summary": solver_summary,
        "steering_summary": steering_summary,
        "rag_summary": {
            "cross_economy": rag["cross_economy_summary"],
            "cross_craft": rag["cross_craft_summary"],
        },
        "regret_summary": regret_summary,
        "paper2_ml_baselines": paper2,
    }
    out_path = RES_DIR / "paper_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(f"Done! Wrote {out_path} and 4 figures in {FIG_DIR}")
    print(json.dumps({"solver_summary": solver_summary, "steering_summary": steering_summary, "paper2_models": paper2["models"]}, indent=2))


if __name__ == "__main__":
    main()
