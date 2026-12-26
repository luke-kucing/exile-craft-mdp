import { useState } from "react";
import { RefreshCw, X } from "lucide-react";
import type { PriceSnapshot } from "../types";

interface Props {
  prices: PriceSnapshot;
  syncing: boolean;
  league: string;
  onLeagueChange: (league: string) => void;
  onSync: () => void;
  onUpdatePrice: (key: string, value: number) => Promise<void>;
  onClose: () => void;
}

export function PricesModal({
  prices,
  syncing,
  league,
  onLeagueChange,
  onSync,
  onUpdatePrice,
  onClose,
}: Props) {
  const [search, setSearch] = useState("");
  const [editing, setEditing] = useState<Record<string, string>>({});

  const fallbackSet = new Set(prices.fallback_keys);
  const entries = Object.entries(prices.prices).filter(([k]) =>
    k.toLowerCase().includes(search.trim().toLowerCase())
  );

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(0,0,0,0.68)",
        zIndex: 50,
        display: "flex",
        justifyContent: "flex-end",
      }}
      onClick={onClose}
    >
      <div
        className="card"
        style={{
          width: 520,
          maxWidth: "95vw",
          height: "100vh",
          borderRadius: 0,
          display: "flex",
          flexDirection: "column",
          gap: 10,
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="card-header" style={{ marginBottom: 0 }}>
          <h3 className="card-title">Live Economy & Price Overrides ({entries.length})</h3>
          <button className="btn btn-sm" onClick={onClose}>
            <X size={14} />
          </button>
        </div>

        <div style={{ fontSize: 12, color: "var(--muted)" }}>
          Source: <strong style={{ color: "var(--gold-bright)" }}>{prices.source_label}</strong>
          {prices.chaos_per_div && prices.exalt_per_div && (
            <span className="num" style={{ marginLeft: 8 }}>
              (1 div = {prices.chaos_per_div.toFixed(1)}c | {prices.exalt_per_div.toFixed(1)}ex)
            </span>
          )}
        </div>

        <div style={{ display: "flex", gap: 8 }}>
          <input
            style={{ flex: 1 }}
            value={league}
            onChange={(e) => onLeagueChange(e.target.value)}
            placeholder="League name..."
          />
          <button className="btn btn-primary" disabled={syncing} onClick={onSync}>
            <RefreshCw size={13} />
            {syncing ? "Syncing..." : "Sync poe.ninja"}
          </button>
        </div>

        <input
          placeholder="Filter currency / omen / essence / forgemark..."
          value={search}
          onChange={(e) => setSearch(e.target.value)}
        />

        <div style={{ flex: 1, overflowY: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Item Key</th>
                <th>Price ({prices.unit})</th>
                <th>≈ Chaos</th>
                <th>Source</th>
              </tr>
            </thead>
            <tbody>
              {entries.map(([k, v]) => {
                const draft = editing[k];
                const isFb = fallbackSet.has(k);
                return (
                  <tr key={k}>
                    <td className="num" style={{ fontSize: 12 }}>
                      {k}
                    </td>
                    <td>
                      <input
                        type="number"
                        step="0.01"
                        style={{ width: 88, padding: "3px 6px", fontSize: 12 }}
                        value={draft ?? v}
                        onChange={(e) => setEditing((prev) => ({ ...prev, [k]: e.target.value }))}
                        onBlur={async () => {
                          if (draft === undefined) return;
                          const num = parseFloat(draft);
                          if (Number.isFinite(num) && num >= 0 && num !== v) {
                            await onUpdatePrice(k, num);
                          }
                          setEditing((prev) => {
                            const next = { ...prev };
                            delete next[k];
                            return next;
                          });
                        }}
                      />
                    </td>
                    <td className="num" style={{ color: "var(--muted)", fontSize: 12 }}>
                      {prices.chaos_per_div ? `${(v * prices.chaos_per_div).toFixed(1)}c` : "—"}
                    </td>
                    <td>
                      <span className={`badge ${isFb ? "badge-suffix" : "badge-desecrated"}`}>
                        {isFb ? "fallback" : "live"}
                      </span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
