import { StrictMode, useEffect, useState } from "react";
import { createRoot } from "react-dom/client";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { Clipboard, EyeOff, Lock, Sparkles, Unlock } from "lucide-react";
import "./styles.css";
import { api, formatMulti, formatShort, isTauriDesktop } from "./api/client";
import type { NextResponse, PresetSummary, PriceSnapshot } from "./types";

function OverlayHud() {
  const [presets, setPresets] = useState<PresetSummary[]>([]);
  const [activePresetId, setActivePresetId] = useState<string>("");
  const [prices, setPrices] = useState<PriceSnapshot | null>(null);
  const [result, setResult] = useState<NextResponse | null>(null);
  const [status, setStatus] = useState<string>("Press Ctrl+C on an item in PoE2 (or Cmd/Ctrl+Shift+E)");
  const [locked, setLocked] = useState(false);

  const activePreset = presets.find((p) => p.id === activePresetId) ?? presets[0];

  useEffect(() => {
    Promise.all([api.getPresets(), api.getPrices(), api.getOverlayStatus()]).then(
      ([pList, pr, ov]) => {
        setPresets(pList);
        setPrices(pr);
        const preferred =
          ov?.active_preset_id ||
          pList.find((p) => p.id.includes("gloves_haunted"))?.id ||
          pList[0]?.id ||
          "";
        setActivePresetId(preferred);
      }
    );
  }, []);

  const analyzeText = async (text: string, presetOverride?: PresetSummary) => {
    const p = presetOverride ?? activePreset;
    if (!p || !text.trim()) return;
    setStatus("Solving...");
    try {
      const resp = await api.adviseNext({
        spec: p.spec,
        repoe_dir: p.repoe_dir,
        item_text: text,
      });
      setResult(resp);
      setStatus(`Solved in ${resp.solve_ms.toFixed(0)} ms`);
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    let unClip: (() => void) | undefined;
    let unPreset: (() => void) | undefined;

    api.onClipboardItem((txt) => {
      void analyzeText(txt);
    }).then((fn) => {
      unClip = fn;
    });

    api.onActivePresetChanged((pid) => {
      setActivePresetId(pid);
    }).then((fn) => {
      unPreset = fn;
    });

    return () => {
      if (unClip) unClip();
      if (unPreset) unPreset();
    };
  }, [activePresetId, presets]);

  const handleReadClipboard = async () => {
    try {
      const txt = await api.readClipboard();
      await analyzeText(txt);
    } catch (e) {
      setStatus(e instanceof Error ? e.message : String(e));
    }
  };

  const handleHide = async () => {
    if (isTauriDesktop()) {
      await getCurrentWindow().hide();
    }
  };

  const toggleClickthrough = async () => {
    const next = !locked;
    setLocked(next);
    await api.setOverlayClickthrough(next);
  };

  const startDrag = () => {
    if (isTauriDesktop()) {
      void getCurrentWindow().startDragging();
    }
  };

  return (
    <div className="overlay-hud">
      <div className="overlay-titlebar" onMouseDown={startDrag}>
        <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 700, fontSize: 12.5, color: "var(--gold-bright)" }}>
          <Sparkles size={13} /> ExileCraft HUD
        </div>
        <div style={{ display: "flex", gap: 5 }} onMouseDown={(e) => e.stopPropagation()}>
          <button
            className="btn btn-sm"
            onClick={handleReadClipboard}
            title="Read current clipboard"
          >
            <Clipboard size={11} />
          </button>
          <button
            className={`btn btn-sm ${locked ? "btn-primary" : ""}`}
            onClick={toggleClickthrough}
            title="Toggle click-through lock (Cmd/Ctrl+Shift+D to toggle HUD)"
          >
            {locked ? <Lock size={11} /> : <Unlock size={11} />}
          </button>
          <button className="btn btn-sm" onClick={handleHide} title="Hide Overlay (Cmd/Ctrl+Shift+D)">
            <EyeOff size={11} />
          </button>
        </div>
      </div>

      <div className="overlay-content">
        <select
          style={{ width: "100%", fontSize: 12, padding: "5px 8px" }}
          value={activePreset?.id ?? ""}
          onChange={(e) => setActivePresetId(e.target.value)}
        >
          {presets.map((p) => (
            <option key={p.id} value={p.id}>
              {p.title} ({p.base_item})
            </option>
          ))}
        </select>

        <div style={{ fontSize: 11, color: "var(--muted)" }}>{status}</div>

        {result && (
          <>
            <div
              style={{
                background: "rgba(212, 168, 83, 0.14)",
                border: "1px solid var(--border-gold)",
                borderRadius: 8,
                padding: "8px 10px",
              }}
            >
              <div style={{ fontSize: 10.5, textTransform: "uppercase", color: "var(--muted)" }}>
                Best Next Click
              </div>
              <div style={{ fontSize: 15, fontWeight: 700, color: "var(--gold-bright)", marginTop: 2 }}>
                {result.advice[0]?.action_name ?? "GOAL"}
              </div>
              <div className="num" style={{ fontSize: 11.5, color: "var(--text)", marginTop: 2 }}>
                Rem EV: {formatMulti(result.advice[0]?.expected_total_remaining_cost ?? 0, prices)}
              </div>
              <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 3 }}>
                {result.advice[0]?.notes}
              </div>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
              {result.advice.slice(1, 5).map((a, idx) => (
                <div
                  key={idx}
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    alignItems: "center",
                    padding: "5px 8px",
                    borderRadius: 6,
                    background: "rgba(255,255,255,0.04)",
                    fontSize: 12,
                  }}
                >
                  <span>
                    <strong style={{ color: "var(--muted)", marginRight: 5 }}>#{idx + 2}</strong>
                    {a.action_name}
                  </span>
                  <span className="num" style={{ color: "var(--muted)" }}>
                    {formatShort(a.expected_total_remaining_cost, prices)}
                  </span>
                </div>
              ))}
            </div>

            <div
              style={{
                borderTop: "1px solid var(--border)",
                paddingTop: 6,
                display: "flex",
                flexDirection: "column",
                gap: 4,
              }}
            >
              <div style={{ fontSize: 11, color: "var(--muted)" }}>
                {result.item.base_name} (ilvl {result.item.ilvl}) · {result.item.mods.length} mods
              </div>
              {result.item.mods.map((m, i) => (
                <div key={i} style={{ display: "flex", justifyContent: "space-between", fontSize: 11.5 }}>
                  <span
                    style={{
                      color: m.fractured
                        ? "var(--fractured)"
                        : m.desecrated
                          ? "var(--desecrated)"
                          : m.primary_group.startsWith("Bloodforged")
                            ? "var(--bloodforged)"
                            : "var(--text)",
                    }}
                  >
                    [{m.side === "prefix" ? "P" : "S"}] {m.primary_group}
                  </span>
                  <span className="num" style={{ color: "var(--muted)" }}>
                    T{m.tier}
                  </span>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

createRoot(document.getElementById("overlay-root")!).render(
  <StrictMode>
    <OverlayHud />
  </StrictMode>
);
