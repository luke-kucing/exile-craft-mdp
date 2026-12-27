import { useEffect, useState } from "react";
import { TrendingUp, Play, ExternalLink } from "lucide-react";
import { api, formatMulti, formatShort } from "../api/client";
import type { PresetSummary, PriceSnapshot, ProfitScanResponse } from "../types";

interface Props {
  presets: PresetSummary[];
  prices: PriceSnapshot | null;
  onOpenInPlanner: (presetId: string) => void;
}

export function ProfitScannerTab({ presets, prices, onOpenInPlanner }: Props) {
  const poe2Presets = presets.filter((p) => p.game === "poe2");
  const [selectedIds, setSelectedIds] = useState<Record<string, boolean>>({});
  const [sellPrices, setSellPrices] = useState<Record<string, number>>({});
  const [maxStates, setMaxStates] = useState(12000);
  const [scanResult, setScanResult] = useState<ProfitScanResponse | null>(null);
  const [scanning, setScanning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (poe2Presets.length === 0) return;
    setSelectedIds((prev) => {
      if (Object.keys(prev).length > 0) return prev;
      const init: Record<string, boolean> = {};
      for (const p of poe2Presets) {
        // Default select the fast, curated PoE2 1.0 crafts
        init[p.id] =
          p.id.includes("gloves_haunted") ||
          p.id.includes("gloves_katla_ignite") ||
          p.id.includes("vile_robe_es") ||
          p.id.includes("siphoning_wand_1_0") ||
          p.id.includes("heavy_trap_ilvl80") ||
          p.id.includes("gemini_bow") ||
          p.id.includes("solar_amulet") ||
          p.id.includes("_tablet_");
      }
      return init;
    });
    setSellPrices((prev) => {
      if (Object.keys(prev).length > 0) return prev;
      const init: Record<string, number> = {};
      for (const p of poe2Presets) {
        init[p.id] = p.suggested_sell_price;
      }
      return init;
    });
  }, [presets]);

  const runScan = async () => {
    const targets = poe2Presets
      .filter((p) => selectedIds[p.id])
      .map((p) => ({
        preset_id: p.id,
        sell_price: sellPrices[p.id] ?? p.suggested_sell_price,
      }));
    if (targets.length === 0) return;

    setScanning(true);
    setError(null);
    try {
      const resp = await api.profitScan({ targets, max_states: maxStates });
      setScanResult(resp);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setScanning(false);
    }
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div className="card card-gold">
        <div className="card-header">
          <h3 className="card-title">
            <TrendingUp size={15} color="var(--gold)" /> Multi-Base Profit Scanner (Rayon Parallel)
          </h3>
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ fontSize: 12, color: "var(--muted)" }}>Max States/Craft:</span>
            <input
              type="number"
              style={{ width: 88, padding: "5px 8px" }}
              value={maxStates}
              onChange={(e) => setMaxStates(Number(e.target.value) || 12000)}
            />
            <button
              className="btn btn-sm"
              onClick={() => {
                const all: Record<string, boolean> = {};
                for (const p of poe2Presets) all[p.id] = true;
                setSelectedIds(all);
              }}
            >
              Select All
            </button>
            <button className="btn btn-primary" disabled={scanning} onClick={runScan}>
              <Play size={14} />
              {scanning ? "Scanning in Parallel..." : "Run Profit Scan"}
            </button>
          </div>
        </div>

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
                  value={sellPrices[p.id] ?? p.suggested_sell_price}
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

      {scanResult && (
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Profit Ranking ({scanResult.rows.length} crafts)</h3>
            <span className="num" style={{ fontSize: 12, color: "var(--good)" }}>
              Completed in {(scanResult.total_ms / 1000).toFixed(2)}s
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
              {scanResult.rows.map((r, idx) => {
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
