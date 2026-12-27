import { useEffect, useState } from "react";
import { Clipboard, Play, Sparkles, Radio, AlertTriangle } from "lucide-react";
import { api, formatMulti, formatShort, isTauriDesktop } from "../api/client";
import type { CraftSpec, NextResponse, PresetSummary, PriceSnapshot } from "../types";
import { PoEItemCard } from "./PoEItemCard";

const SAMPLE_GLOVES = `Item Class: Gloves
Rarity: Rare
Bramble Fist
Sirenscale Gloves
--------
Item Level: 81
--------
+45 to maximum Life
+22% to Fire Resistance
24% increased Ignite Magnitude
18% increased Attack Speed (desecrated)
+32 to Dexterity
Haunted by Tormented Spirits (fractured)`;

const SAMPLE_TRAP = `Item Class: Traps
Rarity: Rare
Viper Snare
Heavy Trap
--------
Item Level: 82
--------
165% increased Physical Damage
Adds 24 to 48 Physical Damage
+3 to Level of all Trap Skills
+18% to Cold Resistance
+31 to Intelligence`;

const SAMPLE_BOW = `Item Class: Bows
Rarity: Rare
Storm Wing
Gemini Bow
--------
Item Level: 82
--------
168% increased Physical Damage
Adds 28 to 54 Physical Damage
24% increased Attack Speed
+34 to Dexterity`;

const SAMPLE_CHEST = `Item Class: Body Armours
Rarity: Rare
Aether Shroud
Vile Robe
--------
Item Level: 84
--------
+112 to maximum Energy Shield
98% increased Energy Shield
+38% to Fire Resistance
+41 to Intelligence`;

const ALL_SAMPLES = new Set([SAMPLE_GLOVES, SAMPLE_TRAP, SAMPLE_BOW, SAMPLE_CHEST]);

function sampleForBase(baseItem: string): string | null {
  const b = baseItem.toLowerCase();
  if (b.includes("glove")) return SAMPLE_GLOVES;
  if (b.includes("trap")) return SAMPLE_TRAP;
  if (b.includes("bow")) return SAMPLE_BOW;
  if (b.includes("robe") || b.includes("garb") || b.includes("raiment")) return SAMPLE_CHEST;
  return null;
}

interface Props {
  presets: PresetSummary[];
  activePresetId: string;
  onSelectPreset: (id: string) => void;
  customSpec?: { title: string; spec: CraftSpec; repoe_dir?: string } | null;
  prices: PriceSnapshot | null;
  clipboardWatch: boolean;
  onToggleClipboardWatch: (enabled: boolean) => void;
}

export function LiveCompanionTab({
  presets,
  activePresetId,
  onSelectPreset,
  customSpec,
  prices,
  clipboardWatch,
  onToggleClipboardWatch,
}: Props) {
  const [useCustom, setUseCustom] = useState(false);
  const [itemText, setItemText] = useState(SAMPLE_GLOVES);
  const [result, setResult] = useState<NextResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const activePreset = presets.find((p) => p.id === activePresetId) ?? presets[0];

  const activeSpec: CraftSpec | undefined = useCustom && customSpec ? customSpec.spec : activePreset?.spec;
  const activeRepoeDir = useCustom && customSpec ? customSpec.repoe_dir : activePreset?.repoe_dir;

  // When switching target craft profile while showing a built-in sample, auto-load the matching base sample!
  useEffect(() => {
    if (!activeSpec) return;
    if (ALL_SAMPLES.has(itemText)) {
      const matching = sampleForBase(activeSpec.base_item);
      if (matching && matching !== itemText) {
        setItemText(matching);
        setResult(null);
        setError(null);
      }
    }
  }, [activeSpec?.base_item]);

  // Auto-detect pasted item's base and switch preset if the active preset does NOT already match!
  const autoMatchPresetForText = (txt: string): PresetSummary | undefined => {
    const lo = txt.toLowerCase();
    if (activePreset) {
      const curCore = activePreset.base_item.split("(")[0].trim().toLowerCase();
      if (curCore.length >= 4 && lo.includes(curCore)) {
        return undefined;
      }
    }
    const candidates = presets.filter((p) => {
      const core = p.base_item.split("(")[0].trim().toLowerCase();
      return core.length >= 4 && lo.includes(core);
    });
    const matched =
      candidates.find((p) => p.id.includes("full_repoe")) ?? candidates[0];
    if (matched && matched.id !== activePreset?.id) {
      setUseCustom(false);
      onSelectPreset(matched.id);
      return matched;
    }
    return undefined;
  };

  const analyze = async (textOverride?: string) => {
    const txt = (textOverride ?? itemText).trim();
    if (!txt) return;
    const autoPreset = !useCustom ? autoMatchPresetForText(txt) : undefined;
    const specToUse = autoPreset ? autoPreset.spec : activeSpec;
    const dirToUse = autoPreset ? autoPreset.repoe_dir : activeRepoeDir;
    if (!specToUse) return;
    setLoading(true);
    setError(null);
    try {
      const resp = await api.adviseNext({
        spec: specToUse,
        repoe_dir: dirToUse,
        item_text: txt,
      });
      setResult(resp);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    api.onClipboardItem((clipText) => {
      setItemText(clipText);
      void analyze(clipText);
    }).then((fn) => {
      unlisten = fn;
    });
    return () => {
      if (unlisten) unlisten();
    };
  }, [activePresetId, useCustom, customSpec]);

  const handleReadClipboard = async () => {
    try {
      const txt = await api.readClipboard();
      if (txt.trim()) {
        setItemText(txt);
        await analyze(txt);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const bestEv = result?.advice[0]?.expected_total_remaining_cost ?? 0;

  return (
    <div className="grid-2">
      {/* Left column: Target Craft + Clipboard Input */}
      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="card card-gold">
          <div className="card-header">
            <h3 className="card-title">
              <Sparkles size={15} color="var(--gold)" /> Target Craft Profile
            </h3>
            {isTauriDesktop() && (
              <button
                className={`btn btn-sm ${clipboardWatch ? "btn-primary" : ""}`}
                onClick={() => onToggleClipboardWatch(!clipboardWatch)}
                title="Automatically analyze whenever you press Ctrl+C on an item in PoE2"
              >
                <Radio size={13} />
                {clipboardWatch ? "Auto Ctrl+C ON" : "Auto Ctrl+C OFF"}
              </button>
            )}
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <select
              value={useCustom && customSpec ? "__custom__" : activePreset?.id ?? ""}
              onChange={(e) => {
                if (e.target.value === "__custom__") {
                  setUseCustom(true);
                } else {
                  setUseCustom(false);
                  onSelectPreset(e.target.value);
                }
              }}
            >
              {customSpec && (
                <option value="__custom__">★ Planner Custom: {customSpec.title}</option>
              )}
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  [{p.game.toUpperCase()}] {p.title} ({p.base_item} ilvl {p.ilvl})
                </option>
              ))}
            </select>

            {activeSpec && (
              <div
                style={{
                  fontSize: 12,
                  color: "var(--muted)",
                  background: "var(--bg-card)",
                  padding: "7px 10px",
                  borderRadius: 7,
                  border: "1px solid var(--border)",
                }}
              >
                <div>
                  <strong style={{ color: "var(--text)" }}>{activeSpec.base_item}</strong> · ilvl{" "}
                  <span className="num">{activeSpec.ilvl}</span>
                </div>
                <div style={{ marginTop: 3 }}>
                  Targets:{" "}
                  {activeSpec.goal.all_of
                    .map((t) => `${t.group} (≤T${t.tier_max})`)
                    .join(" + ")}
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <Clipboard size={15} color="var(--gold)" /> Paste In-Game Item (Ctrl+C)
            </h3>
            <div style={{ display: "flex", gap: 6 }}>
              <button className="btn btn-sm" onClick={handleReadClipboard}>
                Paste Clipboard
              </button>
              <button
                className="btn btn-sm"
                onClick={() => {
                  setItemText(SAMPLE_BOW);
                  const bowPreset =
                    presets.find((p) => p.id.includes("gemini_bow") && p.id.includes("full_repoe")) ??
                    presets.find((p) => p.id.includes("gemini_bow"));
                  if (bowPreset) {
                    setUseCustom(false);
                    onSelectPreset(bowPreset.id);
                  }
                }}
              >
                Sample Bow
              </button>
              <button
                className="btn btn-sm"
                onClick={() => {
                  setItemText(SAMPLE_GLOVES);
                  const glovesPreset = presets.find((p) => p.id.includes("gloves_haunted"));
                  if (glovesPreset) {
                    setUseCustom(false);
                    onSelectPreset(glovesPreset.id);
                  }
                }}
              >
                Sample Gloves
              </button>
              <button
                className="btn btn-sm"
                onClick={() => {
                  setItemText(SAMPLE_TRAP);
                  const trapPreset = presets.find((p) => p.id.includes("heavy_trap_ilvl80"));
                  if (trapPreset) {
                    setUseCustom(false);
                    onSelectPreset(trapPreset.id);
                  }
                }}
              >
                Sample Trap
              </button>
            </div>
          </div>

          <textarea
            className="code-area"
            rows={13}
            value={itemText}
            onChange={(e) => setItemText(e.target.value)}
            placeholder="Hover an item in PoE2, press Ctrl+C, then paste here (or enable Auto Ctrl+C in desktop mode)..."
          />

          <div style={{ display: "flex", justifyContent: "space-between", marginTop: 10 }}>
            <span style={{ fontSize: 11.5, color: "var(--muted)" }}>
              Supports PoE2 Fractured, Desecrated, Bloodforged, Crafted & Corrupted tags
            </span>
            <button
              className="btn btn-primary"
              disabled={loading || !activeSpec}
              onClick={() => analyze()}
            >
              <Play size={14} />
              {loading ? "Solving..." : "Advise Next Click"}
            </button>
          </div>
        </div>
      </div>

      {/* Right column: Parsed Item + Exact Next-Action Recommendations */}
      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        {error && <div className="err-box">{error}</div>}

        {!result ? (
          <div className="card" style={{ padding: 36, textAlign: "center", color: "var(--muted)" }}>
            <div style={{ fontSize: 15, fontWeight: 600, color: "var(--text)", marginBottom: 6 }}>
              Ready for Live Crafting Guidance
            </div>
            <div>
              Click <strong>Advise Next Click</strong> with a pasted PoE2 item to see exact 1-step
              lookahead EV across every legal orb, omen, bone, forgemark, bloodvial, and essence.
            </div>
          </div>
        ) : (
          <>
            {result.warnings.length > 0 && (
              <div className="warn-box">
                <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 700 }}>
                  <AlertTriangle size={14} /> Price / Pool Warnings
                </div>
                {result.warnings.map((w, i) => (
                  <div key={i}>• {w}</div>
                ))}
              </div>
            )}

            <div className="kpi-row" style={{ marginBottom: 0 }}>
              <div className="kpi" style={{ borderColor: "var(--border-gold)" }}>
                <div className="kpi-label">Best Next Click</div>
                <div className="kpi-value" style={{ fontSize: 16 }}>
                  {result.advice[0]?.action_name ?? "GOAL REACHED"}
                </div>
                <div className="kpi-sub">
                  Orb cost: {formatShort(result.advice[0]?.immediate_cost ?? 0, prices)}
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Expected Remaining Cost</div>
                <div className="kpi-value num">
                  {formatShort(result.advice[0]?.expected_total_remaining_cost ?? result.abstract_policy_value, prices)}
                </div>
                <div className="kpi-sub num">
                  {formatMulti(
                    result.advice[0]?.expected_total_remaining_cost ?? result.abstract_policy_value,
                    prices
                  )}
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Solver Latency</div>
                <div className="kpi-value num" style={{ color: "var(--good)" }}>
                  {result.solve_ms.toFixed(0)} ms
                </div>
                <div className="kpi-sub">Exact concrete 1-step lookahead</div>
              </div>
            </div>

            <PoEItemCard item={result.item} abstractLabel={result.abstract_state_label} />

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Ranked Legal Next Actions</h3>
                <span style={{ fontSize: 11.5, color: "var(--muted)" }}>
                  Sorted by lowest total remaining EV
                </span>
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Action</th>
                    <th>Click Cost</th>
                    <th>Total Rem. EV</th>
                    <th>vs Best</th>
                    <th>Exact Mechanics</th>
                  </tr>
                </thead>
                <tbody>
                  {result.advice.slice(0, 12).map((a, idx) => {
                    const delta = a.expected_total_remaining_cost - bestEv;
                    return (
                      <tr key={`${a.action_name}-${idx}`} className={idx === 0 ? "best-row" : ""}>
                        <td className="num" style={{ color: idx === 0 ? "var(--gold-bright)" : "var(--muted)" }}>
                          {idx === 0 ? "★ 1" : idx + 1}
                        </td>
                        <td style={{ fontWeight: idx === 0 ? 700 : 500 }}>{a.action_name}</td>
                        <td className="num">{formatShort(a.immediate_cost, prices)}</td>
                        <td className="num" style={{ fontWeight: 600, color: idx === 0 ? "var(--gold-bright)" : "var(--text)" }}>
                          {formatMulti(a.expected_total_remaining_cost, prices)}
                        </td>
                        <td
                          className="num"
                          style={{ color: delta < 0.005 ? "var(--good)" : "var(--bad)" }}
                        >
                          {delta < 0.005 ? "OPT" : `+${delta.toFixed(2)}d`}
                        </td>
                        <td style={{ color: "var(--muted)", fontSize: 12 }}>{a.notes}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
