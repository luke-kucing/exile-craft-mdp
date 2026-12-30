import { useEffect, useRef, useState } from "react";
import { TrendingUp, Play, Square, ExternalLink } from "lucide-react";
import { api, formatMulti, formatShort, isTauriDesktop } from "../api/client";
import { wasmSolveCraft } from "../api/wasmClient";
import type { ComputeMode, PresetSummary, PriceSnapshot, ProfitScanRow } from "../types";

interface Props {
  presets: PresetSummary[];
  prices: PriceSnapshot | null;
  priceVersion?: number;
  computeMode: ComputeMode;
  onOpenInPlanner: (presetId: string) => void;
}

export function ProfitScannerTab({
  presets,
  prices,
  priceVersion = 0,
  computeMode,
  onOpenInPlanner,
}: Props) {
  const poe2Presets = presets.filter((p) => p.game === "poe2");
  const [selectedIds, setSelectedIds] = useState<Record<string, boolean>>({});
  const [sellPrices, setSellPrices] = useState<Record<string, number>>({});
  const [maxStates, setMaxStates] = useState(8000);
  const [rows, setRows] = useState<ProfitScanRow[]>([]);
  const [scanning, setScanning] = useState(false);
  const [wasCancelled, setWasCancelled] = useState(false);
  const [scannedPriceVersion, setScannedPriceVersion] = useState<number>(0);
  const [completedCount, setCompletedCount] = useState(0);
  const [totalCount, setTotalCount] = useState(0);
  const [elapsedMs, setElapsedMs] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const cancelRef = useRef(false);
  const abortRef = useRef<AbortController | null>(null);

  useEffect(() => {
    if (poe2Presets.length === 0) return;
    setSelectedIds((prev) => {
      if (Object.keys(prev).length > 0) return prev;
      const init: Record<string, boolean> = {};
      for (const p of poe2Presets) {
        init[p.id] =
          p.id.includes("gloves_haunted") ||
          p.id.includes("gloves_katla_ignite") ||
          p.id.includes("vile_robe_es") ||
          p.id.includes("siphoning_wand_1_0") ||
          p.id.includes("heavy_trap_ilvl80") ||
          p.id.includes("gemini_bow") ||
          p.id.includes("solar_amulet") ||
          p.id.includes("catalyst_ring_flip") ||
          p.id.includes("es_helmet_ancestral_tiara") ||
          p.id.includes("evasion_chest_corsair_coat") ||
          p.id.includes("_tablet_");
      }
      return init;
    });
    setSellPrices((prev) => {
      if (Object.keys(prev).length > 0) return prev;
      const init: Record<string, number> = {};
      for (const p of poe2Presets) {
        init[p.id] = Number(p.suggested_sell_price.toFixed(2));
      }
      return init;
    });
  }, [presets]);

  const sortRows = (list: ProfitScanRow[]) =>
    [...list].sort((a, b) => {
      if (!!a.error !== !!b.error) return a.error ? 1 : -1;
      return b.expected_profit - a.expected_profit;
    });

  const handleCancel = () => {
    cancelRef.current = true;
    setWasCancelled(true);
    abortRef.current?.abort();
    if (isTauriDesktop()) {
      void api.cancelProfitScan();
    }
  };

  const runScan = async () => {
    const selected = poe2Presets.filter((p) => selectedIds[p.id]);
    if (selected.length === 0) {
      setError("Select at least one craft above to run a profit scan.");
      return;
    }

    cancelRef.current = false;
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setWasCancelled(false);
    setScannedPriceVersion(priceVersion);
    setScanning(true);
    setError(null);
    setRows([]);
    setCompletedCount(0);
    setTotalCount(selected.length);
    setElapsedMs(0);

    const tStart = performance.now();
    const timer = window.setInterval(() => {
      setElapsedMs(performance.now() - tStart);
    }, 200);

    const concurrency = computeMode === "wasm" ? 1 : Math.min(4, selected.length);
    let nextIdx = 0;

    const runOne = async (p: PresetSummary): Promise<ProfitScanRow> => {
      const sell = Number((sellPrices[p.id] ?? p.suggested_sell_price).toFixed(2));
      if (computeMode === "wasm") {
        const t0 = performance.now();
        try {
          const sol = await wasmSolveCraft({
            spec: p.spec,
            repoe_dir: p.repoe_dir,
            budget: sell,
            max_states_override: Math.min(p.spec.risk?.max_states ?? maxStates, maxStates),
            max_policy_rows: 4,
            include_analytics: false,
            prices_override: prices?.prices,
          });
          const totalEv = sol.optimal_total_ev;
          const profit = sell - totalEv;
          const roi = totalEv > 1e-9 ? (100 * profit) / totalEv : 0;
          return {
            preset_id: p.id,
            title: p.title,
            base_item: p.base_item,
            ilvl: p.ilvl,
            goal: sol.goal,
            optimal_entry: sol.optimal_entry,
            buy_cost: sol.optimal_buy_cost,
            craft_ev: sol.optimal_craft_ev,
            total_ev: totalEv,
            total_ev_formatted: formatMulti(totalEv, prices),
            sell_price: sell,
            expected_profit: profit,
            expected_profit_formatted: formatMulti(profit, prices),
            roi_pct: roi,
            p50_cost: sol.optimal_buy_cost + sol.risk_neutral.p50,
            p90_cost: sol.optimal_buy_cost + sol.risk_neutral.p90,
            prob_within_sell_price: sol.risk_neutral.prob_within_budget ?? 0,
            first_action: sol.entries[0]?.first_action ?? "GOAL",
            solve_ms: performance.now() - t0,
            warnings: sol.warnings,
          };
        } catch (e) {
          return {
            preset_id: p.id,
            title: p.title,
            base_item: p.base_item,
            ilvl: p.ilvl,
            goal: "",
            optimal_entry: "—",
            buy_cost: 0,
            craft_ev: 0,
            total_ev: 0,
            total_ev_formatted: "—",
            sell_price: sell,
            expected_profit: -1e9,
            expected_profit_formatted: "—",
            roi_pct: 0,
            p50_cost: 0,
            p90_cost: 0,
            prob_within_sell_price: 0,
            first_action: "—",
            solve_ms: performance.now() - t0,
            warnings: [],
            error: e instanceof Error ? e.message : String(e),
          };
        }
      } else {
        const resp = await api.profitScan({
          targets: [{ preset_id: p.id, sell_price: sell }],
          max_states: maxStates,
          signal: controller.signal,
        });
        return resp.rows[0];
      }
    };

    try {
      const workers = Array.from({ length: concurrency }, async () => {
        while (!cancelRef.current) {
          const i = nextIdx++;
          if (i >= selected.length) break;
          const p = selected[i];
          try {
            const row = await runOne(p);
            if (cancelRef.current) break;
            if (row) {
              setRows((prev) => sortRows([...prev, row]));
            }
            setCompletedCount((c) => c + 1);
          } catch (err) {
            if (
              cancelRef.current ||
              (err instanceof DOMException && err.name === "AbortError")
            ) {
              break;
            }
            throw err;
          }
        }
      });
      await Promise.all(workers);
    } catch (e) {
      if (!cancelRef.current) {
        setError(e instanceof Error ? e.message : String(e));
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      window.clearInterval(timer);
      setElapsedMs(performance.now() - tStart);
      setScanning(false);
    }
  };

  const pct = totalCount > 0 ? Math.round((completedCount / totalCount) * 100) : 0;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="card card-gold">
        <div className="card-header">
          <h3 className="card-title">
            <TrendingUp size={15} color="var(--gold)" /> Multi-Base Profit Scanner (
            {computeMode === "wasm" ? "Client WASM Worker" : "Parallel Server"})
          </h3>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontSize: 12, color: "var(--muted)" }}>Max States/Craft:</span>
            <input
              type="number"
              style={{ width: 88, padding: "5px 8px" }}
              value={maxStates}
              onChange={(e) => setMaxStates(Number(e.target.value) || 8000)}
            />
            <button
              className="btn btn-sm"
              disabled={scanning}
              onClick={() => {
                const all: Record<string, boolean> = {};
                for (const p of poe2Presets) all[p.id] = true;
                setSelectedIds(all);
              }}
            >
              Select All
            </button>
            {scanning ? (
              <button className="btn btn-danger" onClick={handleCancel}>
                <Square size={13} /> Cancel ({completedCount}/{totalCount})
              </button>
            ) : (
              <button className="btn btn-primary" onClick={runScan}>
                <Play size={14} /> Run Profit Scan
              </button>
            )}
          </div>
        </div>

        {(scanning || (totalCount > 0 && completedCount > 0)) && (
          <div style={{ marginBottom: 10 }}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                fontSize: 11.5,
                color: "var(--muted)",
                marginBottom: 4,
              }}
            >
              <span>
                {scanning
                  ? `Scanning ${completedCount} of ${totalCount} crafts (${pct}%)…`
                  : wasCancelled
                    ? `Cancelled after ${completedCount} of ${totalCount} crafts`
                    : `Completed ${completedCount} of ${totalCount} crafts`}
              </span>
              <span className="num">{(elapsedMs / 1000).toFixed(1)}s</span>
            </div>
            <div className="bar-track" style={{ height: 6 }}>
              <div className="bar-fill" style={{ width: `${pct}%` }} />
            </div>
          </div>
        )}

        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fill, minmax(290px, 1fr))",
            gap: 8,
            maxHeight: 220,
            overflowY: "auto",
            paddingRight: 4,
          }}
        >
          {poe2Presets.map((p) => (
            <div
              key={p.id}
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 8,
                padding: "6px 9px",
                borderRadius: 7,
                background: selectedIds[p.id] ? "rgba(212, 168, 83, 0.09)" : "var(--bg-card)",
                border: `1px solid ${selectedIds[p.id] ? "var(--border-gold)" : "var(--border)"}`,
              }}
            >
              <label
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 7,
                  cursor: "pointer",
                  fontSize: 12,
                  flex: 1,
                }}
              >
                <input
                  type="checkbox"
                  checked={!!selectedIds[p.id]}
                  onChange={(e) =>
                    setSelectedIds((prev) => ({ ...prev, [p.id]: e.target.checked }))
                  }
                />
                <span>
                  <strong>{p.title}</strong>
                  <div style={{ fontSize: 11, color: "var(--muted)" }}>
                    {p.base_item} · ilvl {p.ilvl}
                  </div>
                </span>
              </label>
              <div style={{ display: "flex", alignItems: "center", gap: 4 }}>
                <span style={{ fontSize: 11, color: "var(--muted)" }}>Sell:</span>
                <input
                  type="number"
                  step="0.5"
                  style={{ width: 64, padding: "4px 6px", fontSize: 12 }}
                  value={sellPrices[p.id] ?? Number(p.suggested_sell_price.toFixed(2))}
                  onChange={(e) =>
                    setSellPrices((prev) => ({
                      ...prev,
                      [p.id]: Number(e.target.value) || 0,
                    }))
                  }
                />
                <span style={{ fontSize: 11, color: "var(--muted)" }}>d</span>
              </div>
            </div>
          ))}
        </div>
      </div>

      {error && <div className="err-box">{error}</div>}

      {scanning && rows.length === 0 && (
        <div className="card" style={{ padding: 24, textAlign: "center", color: "var(--muted)" }}>
          <div style={{ fontSize: 14, fontWeight: 600, color: "var(--text)", marginBottom: 4 }}>
            Solving {totalCount} selected craft{totalCount === 1 ? "" : "s"}…
          </div>
          <div style={{ fontSize: 12 }}>
            Results stream in live as each craft finishes ({(elapsedMs / 1000).toFixed(1)}s elapsed).
          </div>
        </div>
      )}

      {rows.length > 0 && !scanning && priceVersion !== scannedPriceVersion && (
        <div
          className="warn-box"
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
          }}
        >
          <span>Live prices changed since this profit scan ran — EVs and ROI below may be stale.</span>
          <button className="btn btn-sm btn-primary" onClick={runScan}>
            <Play size={12} /> Re-scan Now
          </button>
        </div>
      )}

      {rows.length > 0 && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              Profit Ranking ({rows.length}
              {scanning || wasCancelled ? `/${totalCount}` : ""} crafts)
            </h3>
            <span
              className="num"
              style={{
                fontSize: 12,
                color: wasCancelled && !scanning ? "var(--warn)" : "var(--good)",
              }}
            >
              {scanning
                ? "Updating live…"
                : wasCancelled
                  ? `Cancelled after ${rows.length}/${totalCount} (${(elapsedMs / 1000).toFixed(2)}s)`
                  : `Completed in ${(elapsedMs / 1000).toFixed(2)}s`}
            </span>
          </div>

          <table className="data-table">
            <thead>
              <tr>
                <th>Craft</th>
                <th>Best Entry</th>
                <th>Total EV</th>
                <th>Sell Price</th>
                <th>Exp. Profit</th>
                <th>ROI</th>
                <th>p50 / p90</th>
                <th>P(Profit)</th>
                <th>First Click</th>
                <th></th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, idx) => {
                const profitable = !r.error && r.expected_profit > 0;
                return (
                  <tr key={r.preset_id} className={idx === 0 && profitable ? "best-row" : ""}>
                    <td>
                      <div style={{ fontWeight: 600 }}>{r.title}</div>
                      <div style={{ fontSize: 11, color: "var(--muted)" }}>{r.goal || r.error}</div>
                    </td>
                    <td style={{ fontSize: 12 }}>{r.optimal_entry}</td>
                    <td className="num">{r.error ? "err" : formatMulti(r.total_ev, prices)}</td>
                    <td className="num">{r.sell_price.toFixed(1)}d</td>
                    <td
                      className="num"
                      style={{
                        fontWeight: 700,
                        color: r.error
                          ? "var(--muted)"
                          : profitable
                            ? "var(--good)"
                            : "var(--bad)",
                      }}
                    >
                      {r.error
                        ? "—"
                        : `${r.expected_profit >= 0 ? "+" : ""}${r.expected_profit.toFixed(2)}d`}
                    </td>
                    <td
                      className="num"
                      style={{ color: profitable ? "var(--good)" : "var(--bad)" }}
                    >
                      {r.error ? "—" : `${r.roi_pct >= 0 ? "+" : ""}${r.roi_pct.toFixed(0)}%`}
                    </td>
                    <td className="num" style={{ fontSize: 12, color: "var(--muted)" }}>
                      {r.error
                        ? "—"
                        : `${formatShort(r.p50_cost, prices)} / ${formatShort(r.p90_cost, prices)}`}
                    </td>
                    <td className="num">
                      {r.error ? "—" : `${(r.prob_within_sell_price * 100).toFixed(0)}%`}
                    </td>
                    <td style={{ fontSize: 12 }}>{r.first_action}</td>
                    <td>
                      <button
                        className="btn btn-sm"
                        onClick={() => onOpenInPlanner(r.preset_id)}
                        title="Inspect in Visual Craft Planner"
                      >
                        <ExternalLink size={12} />
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
