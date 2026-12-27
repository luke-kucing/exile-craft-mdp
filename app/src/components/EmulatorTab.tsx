import { useEffect, useMemo, useState } from "react";
import {
  FlaskConical,
  Undo2,
  RotateCcw,
  Zap,
  FastForward,
  CheckCircle2,
  Sparkles,
  RefreshCw,
} from "lucide-react";
import { api, formatMulti, formatShort } from "../api/client";
import type {
  ConcreteMod,
  CraftSpec,
  EmulateResponse,
  NextActionAdvice,
  PresetSummary,
  PriceSnapshot,
} from "../types";
import { formatModGroup } from "../utils/modFormat";
import { PoEItemCard } from "./PoEItemCard";

interface HistoryEntry {
  step: number;
  action: string;
  cost: number;
  diff: string;
  remainingEv: number;
}

interface UndoSnapshot {
  state: EmulateResponse;
  spentCraft: number;
  actionCounts: Record<string, number>;
  history: HistoryEntry[];
}

interface Props {
  presets: PresetSummary[];
  activePresetId: string;
  onSelectPreset: (id: string) => void;
  customSpec?: { title: string; spec: CraftSpec; repoe_dir?: string; nonce?: number } | null;
  prices: PriceSnapshot | null;
}

function classifyAction(name: string): string {
  if (name.startsWith("Restart") || name.startsWith("Abandon") || name.includes("Restart Base")) {
    return "Restart Base";
  }
  if (name.includes("Desecrate") || name.includes("Ancient") || name.includes("Veiled") || name.includes("Omen of Light")) {
    return "Abyss / Desecrate";
  }
  if (name.includes("Essence")) return "Essences";
  if (name.includes("Sinistral") || name.includes("Dextral") || name.includes("Whittling") || name.includes("Greater Exaltation") || name.includes("Homogenising") || name.includes("Catalysing")) {
    return "Omens";
  }
  if (name.includes("Greater") || name.includes("Perfect")) return "Greater & Perfect Orbs";
  return "Basic Orbs";
}

export function EmulatorTab({
  presets,
  activePresetId,
  onSelectPreset,
  customSpec,
  prices,
}: Props) {
  const [useCustom, setUseCustom] = useState(false);
  const [buyInIdx, setBuyInIdx] = useState(0);
  const [emu, setEmu] = useState<EmulateResponse | null>(null);
  const [initialEv, setInitialEv] = useState<number>(0);
  const [spentCraft, setSpentCraft] = useState<number>(0);
  const [actionCounts, setActionCounts] = useState<Record<string, number>>({});
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [undoStack, setUndoStack] = useState<UndoSnapshot[]>([]);
  const [busy, setBusy] = useState(false);
  const [justReset, setJustReset] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [paletteFilter, setPaletteFilter] = useState<string>("All");

  const activePreset = presets.find((p) => p.id === activePresetId) ?? presets[0];
  const activeSpec: CraftSpec | undefined = useCustom && customSpec ? customSpec.spec : activePreset?.spec;
  const activeRepoeDir = useCustom && customSpec ? customSpec.repoe_dir : activePreset?.repoe_dir;

  // Switch to custom spec whenever Planner sends one
  useEffect(() => {
    if (customSpec) {
      setUseCustom(true);
      setBuyInIdx(0);
    }
  }, [customSpec?.nonce]);

  // Reset emulator whenever spec or buy-in base changes
  const initEmulator = async (
    specToUse: CraftSpec,
    repoeDirToUse: string | undefined,
    idx: number,
    showResetToast = false
  ) => {
    const safeIdx = Math.min(idx, Math.max(0, specToUse.buy_in_bases.length - 1));
    setBusy(true);
    setError(null);
    setJustReset(false);
    setPaletteFilter("All");
    try {
      const resp = await api.emulateInit({
        spec: specToUse,
        repoe_dir: repoeDirToUse,
        buy_in_index: safeIdx,
      });
      setEmu(resp);
      setInitialEv(resp.remaining_ev);
      setSpentCraft(0);
      setActionCounts({});
      setHistory([
        {
          step: 0,
          action: "Base Loaded",
          cost: resp.buy_cost,
          diff: resp.summary_diff,
          remainingEv: resp.remaining_ev,
        },
      ]);
      setUndoStack([]);
      if (showResetToast) {
        setJustReset(true);
        window.setTimeout(() => setJustReset(false), 1200);
      }
    } catch (e) {
      setEmu(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  useEffect(() => {
    if (!activeSpec) return;
    const safeIdx = Math.min(buyInIdx, Math.max(0, activeSpec.buy_in_bases.length - 1));
    if (safeIdx !== buyInIdx) {
      setBuyInIdx(safeIdx);
      return;
    }
    void initEmulator(activeSpec, activeRepoeDir, safeIdx);
  }, [activePreset?.id, useCustom, customSpec?.nonce, buyInIdx]);

  // Ctrl+Z / Cmd+Z undo shortcut
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      if ((ev.metaKey || ev.ctrlKey) && ev.key.toLowerCase() === "z" && !ev.shiftKey) {
        if (undoStack.length > 0 && !busy) {
          ev.preventDefault();
          handleUndo();
        }
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [undoStack, busy]);

  const pushUndo = () => {
    if (!emu) return;
    setUndoStack((prev) => [
      ...prev.slice(-29),
      {
        state: structuredClone(emu),
        spentCraft,
        actionCounts: { ...actionCounts },
        history: [...history],
      },
    ]);
  };

  const handleUndo = () => {
    if (undoStack.length === 0) return;
    const last = undoStack[undoStack.length - 1];
    setEmu(last.state);
    setSpentCraft(last.spentCraft);
    setActionCounts(last.actionCounts);
    setHistory(last.history);
    setUndoStack((prev) => prev.slice(0, -1));
    setError(null);
  };

  const applyAction = async (actionName: string) => {
    if (!activeSpec || !emu || busy) return;
    pushUndo();
    setBusy(true);
    setError(null);
    try {
      const resp = await api.emulateStep({
        spec: activeSpec,
        repoe_dir: activeRepoeDir,
        buy_in_index: buyInIdx,
        item: emu.item,
        action_name: actionName,
        interactive_reveal: true,
      });
      setEmu(resp);
      setSpentCraft((s) => s + resp.action_cost);
      setActionCounts((prev) => ({ ...prev, [actionName]: (prev[actionName] ?? 0) + 1 }));
      setHistory((prev) => [
        {
          step: prev.length,
          action: actionName,
          cost: resp.action_cost,
          diff: resp.summary_diff,
          remainingEv: resp.remaining_ev,
        },
        ...prev.slice(0, 39),
      ]);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handlePickReveal = async (modData: ConcreteMod) => {
    if (!activeSpec || !emu || !emu.pending_reveal || busy) return;
    setBusy(true);
    setError(null);
    try {
      const resp = await api.emulateStep({
        spec: activeSpec,
        repoe_dir: activeRepoeDir,
        buy_in_index: buyInIdx,
        item: emu.item,
        action_name: emu.pending_reveal.action_name,
        reveal_pick: modData,
      });
      setEmu(resp);
      setHistory((prev) => [
        {
          step: prev.length,
          action: "Well of Souls Pick",
          cost: 0,
          diff: resp.summary_diff,
          remainingEv: resp.remaining_ev,
        },
        ...prev.slice(0, 39),
      ]);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleRerollEchoes = async () => {
    if (!activeSpec || !emu || !emu.pending_reveal || busy) return;
    setBusy(true);
    setError(null);
    try {
      const resp = await api.emulateStep({
        spec: activeSpec,
        repoe_dir: activeRepoeDir,
        buy_in_index: buyInIdx,
        item: emu.item,
        action_name: emu.pending_reveal.action_name,
        reroll_echoes: true,
        reveal_side: emu.pending_reveal.side,
        reveal_floor_ilvl: emu.pending_reveal.floor_ilvl,
      });
      setEmu(resp);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleAutoRun = async () => {
    if (!activeSpec || !emu || busy) return;
    pushUndo();
    setBusy(true);
    setError(null);
    try {
      const res = await api.emulateAutoRun({
        spec: activeSpec,
        repoe_dir: activeRepoeDir,
        buy_in_index: buyInIdx,
        item: emu.item,
        max_steps: 400,
      });
      setEmu({
        ...emu,
        item: res.item,
        is_goal: res.reached_goal,
        remaining_ev: res.remaining_ev,
        remaining_ev_formatted: formatMulti(res.remaining_ev, prices),
        pending_reveal: null,
        solve_ms: res.solve_ms,
        advice: res.advice,
      });
      setSpentCraft((s) => s + res.craft_spent);
      setActionCounts((prev) => {
        const next = { ...prev };
        for (const [k, v] of Object.entries(res.action_counts)) {
          next[k] = (next[k] ?? 0) + v;
        }
        return next;
      });
      setHistory((prev) => [
        {
          step: prev.length + res.steps_taken,
          action: `Auto-Run (${res.steps_taken} clicks${res.resets > 0 ? `, ${res.resets} resets` : ""})`,
          cost: res.craft_spent,
          diff: res.reached_goal
            ? `Craft Completed! Total spent this run: ${formatShort(res.craft_spent, prices)}`
            : `Stopped after ${res.steps_taken} clicks (${formatShort(res.remaining_ev, prices)} EV left)`,
          remainingEv: res.remaining_ev,
        },
        ...res.recent_log
          .slice()
          .reverse()
          .slice(0, 12)
          .map((line, i) => ({
            step: prev.length + res.steps_taken - i - 1,
            action: "Auto",
            cost: 0,
            diff: line,
            remainingEv: res.remaining_ev,
          })),
        ...prev.slice(0, 15),
      ]);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const bestAction: NextActionAdvice | undefined = emu?.advice[0];
  const paletteCategories = useMemo(() => {
    if (!emu) return ["All"];
    const cats = new Set<string>();
    for (const a of emu.advice) cats.add(classifyAction(a.action_name));
    return ["All", ...Array.from(cats)];
  }, [emu?.advice]);

  // Never leave the orb palette blank if the active filter category disappears (e.g. after Abandon/Restart)
  useEffect(() => {
    if (paletteFilter !== "All" && !paletteCategories.includes(paletteFilter)) {
      setPaletteFilter("All");
    }
  }, [paletteFilter, paletteCategories]);

  const effectiveFilter =
    paletteFilter === "All" || paletteCategories.includes(paletteFilter) ? paletteFilter : "All";

  const visibleAdvice = useMemo(() => {
    if (!emu) return [];
    if (effectiveFilter === "All") return emu.advice;
    return emu.advice.filter((a) => classifyAction(a.action_name) === effectiveFilter);
  }, [emu?.advice, effectiveFilter]);

  const totalSpentIncludingBase = (emu?.buy_cost ?? 0) + spentCraft;
  const paceDelta = initialEv - (spentCraft + (emu?.remaining_ev ?? 0));

  return (
    <div className="grid-2">
      {/* Left Column: Setup + Virtual Item + Well of Souls + Roll Log */}
      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="card card-gold">
          <div className="card-header">
            <h3 className="card-title">
              <FlaskConical size={15} color="var(--gold)" /> Craft Emulator Sandbox
            </h3>
            <span className="badge badge-tier-1">Real PoE2 Weights</span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <label style={{ fontSize: 11.5, color: "var(--muted)" }}>Target Craft Profile</label>
            <select
              value={useCustom && customSpec ? "__custom__" : activePreset?.id ?? ""}
              onChange={(e) => {
                if (e.target.value === "__custom__") {
                  setUseCustom(true);
                } else {
                  setUseCustom(false);
                  setBuyInIdx(0);
                  onSelectPreset(e.target.value);
                }
              }}
            >
              {customSpec && (
                <option value="__custom__">★ Planner Custom: {customSpec.title}</option>
              )}
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  [{p.game.toUpperCase()}] {p.title}
                </option>
              ))}
            </select>

            {activeSpec && activeSpec.buy_in_bases.length > 0 && (
              <>
                <label style={{ fontSize: 11.5, color: "var(--muted)", marginTop: 2 }}>
                  Starting Base
                </label>
                <select
                  value={buyInIdx}
                  onChange={(e) => setBuyInIdx(Number(e.target.value))}
                >
                  {activeSpec.buy_in_bases.map((b, i) => (
                    <option key={`${b.name}-${i}`} value={i}>
                      {b.name} ({b.cost.toFixed(2)}d)
                    </option>
                  ))}
                </select>
              </>
            )}

            {activeSpec && (
              <div className="mod-pill-list" style={{ marginTop: 4 }}>
                <span style={{ fontSize: 11, color: "var(--muted)" }}>Goal:</span>
                {activeSpec.goal.all_of.map((t, i) => (
                  <span key={i} className="mod-pill" title={t.group}>
                    <span
                      className={`badge ${t.side === "suffix" ? "badge-suffix" : "badge-prefix"}`}
                      style={{ padding: "0 5px", fontSize: 10 }}
                    >
                      {t.side === "suffix" ? "S" : "P"}
                    </span>
                    {formatModGroup(t.group)} ≤T{t.tier_max}
                  </span>
                ))}
              </div>
            )}
          </div>
        </div>

        {error && <div className="err-box">{error}</div>}

        {/* Virtual PoE2 Item Card + Controls */}
        {emu && (
          <div className="card">
            <div className="card-header">
              <h3 className="card-title">Virtual Item</h3>
              <div style={{ display: "flex", gap: 6 }}>
                <button
                  className="btn btn-sm"
                  disabled={undoStack.length === 0 || busy}
                  onClick={handleUndo}
                  title="Undo last click (Ctrl+Z)"
                >
                  <Undo2 size={12} /> Undo
                </button>
                <button
                  className="btn btn-sm"
                  disabled={busy || !activeSpec}
                  onClick={() => activeSpec && void initEmulator(activeSpec, activeRepoeDir, buyInIdx, true)}
                  title="Reset to clean starting base"
                  style={justReset ? { borderColor: "var(--good)", color: "var(--good)" } : undefined}
                >
                  <RotateCcw size={12} /> {justReset ? "Reset!" : "Reset"}
                </button>
              </div>
            </div>

            {emu.is_goal && (
              <div
                style={{
                  display: "flex",
                  alignItems: "center",
                  gap: 8,
                  padding: "10px 12px",
                  borderRadius: 8,
                  marginBottom: 10,
                  background: "rgba(52, 211, 153, 0.14)",
                  border: "1px solid rgba(52, 211, 153, 0.45)",
                  color: "var(--good)",
                  fontWeight: 700,
                }}
              >
                <CheckCircle2 size={16} />
                Goal Complete! Total spent: {formatShort(totalSpentIncludingBase, prices)} (craft{" "}
                {formatShort(spentCraft, prices)} vs {formatShort(initialEv, prices)} EV)
              </div>
            )}

            <PoEItemCard item={emu.item} />

            {/* Interactive 3-Choice Well of Souls Reveal */}
            {emu.pending_reveal && (
              <div
                style={{
                  marginTop: 12,
                  padding: 12,
                  borderRadius: 9,
                  background: "rgba(74, 222, 128, 0.08)",
                  border: "1px solid rgba(74, 222, 128, 0.45)",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 8 }}>
                  <div style={{ fontWeight: 700, color: "var(--desecrated)", fontSize: 13 }}>
                    Well of Souls — Choose 1 of 3 {emu.pending_reveal.side === "prefix" ? "Prefixes" : "Suffixes"}
                  </div>
                  {emu.pending_reveal.can_reroll_echoes && (
                    <button className="btn btn-sm btn-primary" disabled={busy} onClick={handleRerollEchoes}>
                      <RefreshCw size={12} /> Reroll (Abyssal Echoes)
                    </button>
                  )}
                </div>
                <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                  {emu.pending_reveal.options.map((opt, i) => (
                    <button
                      key={`${opt.mod_data.mod_id}-${i}`}
                      className="btn"
                      disabled={busy}
                      onClick={() => void handlePickReveal(opt.mod_data)}
                      style={{
                        justifyContent: "space-between",
                        padding: "9px 11px",
                        borderColor: opt.is_best ? "var(--desecrated)" : "var(--border)",
                        background: opt.is_best ? "rgba(74, 222, 128, 0.12)" : "var(--bg-card)",
                      }}
                    >
                      <span style={{ display: "inline-flex", alignItems: "center", gap: 7 }}>
                        <span className="badge badge-desecrated">T{opt.mod_data.tier}</span>
                        <strong>{formatModGroup(opt.mod_data.primary_group)}</strong>
                        {opt.is_best && <span className="badge badge-tier-1">★ MDP Best Pick</span>}
                        {opt.is_goal_after && <span className="badge badge-desecrated">HITS GOAL!</span>}
                      </span>
                      <span className="num" style={{ fontSize: 12, color: "var(--gold-bright)" }}>
                        {opt.is_goal_after ? "0d left" : `${formatShort(opt.post_remaining_ev, prices)} left`}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {/* Quick Automation Controls */}
            <div style={{ display: "flex", gap: 8, marginTop: 12 }}>
              <button
                className="btn btn-primary"
                style={{ flex: 1 }}
                disabled={busy || emu.is_goal || !!emu.pending_reveal || !bestAction}
                onClick={() => bestAction && void applyAction(bestAction.action_name)}
              >
                <Zap size={14} /> Step 1 Best Move
              </button>
              <button
                className="btn"
                style={{ flex: 1 }}
                disabled={busy || emu.is_goal || !!emu.pending_reveal}
                onClick={handleAutoRun}
                title="Watch the MDP execute up to 400 real weighted rolls until Goal"
              >
                <FastForward size={14} /> Auto-Run Full Craft
              </button>
            </div>
          </div>
        )}

        {/* Currency Spend + Roll History */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Session Currency &amp; Roll Log</h3>
            <span className="num" style={{ fontSize: 12, color: "var(--gold-bright)", fontWeight: 700 }}>
              Spent: {formatShort(spentCraft, prices)} craft
            </span>
          </div>

          {Object.keys(actionCounts).length > 0 && (
            <div className="chip-grid" style={{ marginBottom: 10 }}>
              {Object.entries(actionCounts)
                .sort((a, b) => b[1] - a[1])
                .slice(0, 10)
                .map(([act, cnt]) => (
                  <span key={act} className="badge badge-tier num">
                    {cnt}× {act}
                  </span>
                ))}
            </div>
          )}

          <div
            style={{
              maxHeight: 220,
              overflowY: "auto",
              display: "flex",
              flexDirection: "column",
              gap: 5,
            }}
          >
            {history.map((h, i) => (
              <div
                key={i}
                style={{
                  fontSize: 11.5,
                  padding: "5px 8px",
                  borderRadius: 6,
                  background: "var(--bg-card)",
                  border: "1px solid var(--border)",
                  display: "flex",
                  justifyContent: "space-between",
                  gap: 8,
                }}
              >
                <div style={{ minWidth: 0 }}>
                  <strong style={{ color: "var(--text)" }}>{h.action}</strong>{" "}
                  <span style={{ color: "var(--muted)" }}>— {h.diff}</span>
                </div>
                {h.cost > 0 && (
                  <span className="num" style={{ color: "var(--gold)", flexShrink: 0 }}>
                    -{formatShort(h.cost, prices)}
                  </span>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Right Column: Live MDP Coach + Interactive Orb Palette */}
      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        {/* KPIs */}
        <div className="kpi-row" style={{ marginBottom: 0 }}>
          <div className="kpi" style={{ borderColor: "var(--border-gold)" }}>
            <div className="kpi-label">Spent So Far (Incl. Base)</div>
            <div className="kpi-value num">{formatShort(totalSpentIncludingBase, prices)}</div>
            <div className="kpi-sub num">
              Base {formatShort(emu?.buy_cost ?? 0, prices)} + Craft {formatShort(spentCraft, prices)}
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Remaining MDP EV</div>
            <div className="kpi-value num" style={{ color: emu?.is_goal ? "var(--good)" : "var(--gold-bright)" }}>
              {emu ? (emu.is_goal ? "0.00d" : formatShort(emu.remaining_ev, prices)) : "—"}
            </div>
            <div className="kpi-sub num">
              Initial craft EV: {formatShort(initialEv, prices)}
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Luck / Pace vs EV</div>
            <div
              className="kpi-value num"
              style={{
                fontSize: 16,
                color: paceDelta >= 0 ? "var(--good)" : "var(--bad)",
              }}
            >
              {paceDelta >= 0 ? `+${formatShort(paceDelta, prices)} ahead` : `-${formatShort(Math.abs(paceDelta), prices)} behind`}
            </div>
            <div className="kpi-sub num">
              {emu ? `${emu.solve_ms.toFixed(1)} ms${emu.cache_hit ? " · ⚡ Cached MDP" : ""}` : "Ready"}
            </div>
          </div>
        </div>

        {/* Live MDP Coach Banner */}
        {emu && !emu.is_goal && bestAction && (
          <div className="card card-gold">
            <div className="card-header">
              <h3 className="card-title">
                <Sparkles size={15} color="var(--gold)" /> Live MDP Coach Recommendation
              </h3>
              <span className="badge badge-tier-1">Optimal Move</span>
            </div>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
                gap: 12,
                flexWrap: "wrap",
              }}
            >
              <div>
                <div style={{ fontSize: 18, fontWeight: 700, color: "var(--gold-bright)" }}>
                  {bestAction.action_name}
                </div>
                <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 2 }}>
                  Click cost: <strong className="num">{formatShort(bestAction.immediate_cost, prices)}</strong> ·
                  Expected remaining total:{" "}
                  <strong className="num">{formatShort(bestAction.expected_total_remaining_cost, prices)}</strong>
                  {bestAction.notes ? ` · ${bestAction.notes}` : ""}
                </div>
              </div>
              <button
                className="btn btn-primary"
                disabled={busy || !!emu.pending_reveal}
                onClick={() => void applyAction(bestAction.action_name)}
              >
                <Zap size={14} /> Click {bestAction.action_name}
              </button>
            </div>
          </div>
        )}

        {/* Interactive Currency & Omen Palette */}
        <div className="card">
          <div className="card-header" style={{ flexWrap: "wrap" }}>
            <div>
              <h3 className="card-title">Interactive Orb &amp; Omen Palette</h3>
              <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 2 }}>
                Click any legal PoE2 orb, omen, essence, or desecration to roll it on your virtual item and compare against optimal EV.
              </div>
            </div>
            <div className="chip-grid">
              {paletteCategories.map((cat) => (
                <button
                  key={cat}
                  className={`chip ${effectiveFilter === cat ? "on" : ""}`}
                  style={{ padding: "2px 8px", fontSize: 11 }}
                  onClick={() => setPaletteFilter(cat)}
                >
                  {cat}
                </button>
              ))}
            </div>
          </div>

          {!emu || emu.is_goal ? (
            <div style={{ color: "var(--muted)", fontSize: 12.5, padding: "10px 0" }}>
              {emu?.is_goal
                ? "Item satisfies all target mods! Click Reset to practice another run."
                : "Loading emulator..."}
            </div>
          ) : emu.pending_reveal ? (
            <div style={{ color: "var(--desecrated)", fontSize: 12.5, padding: "10px 0" }}>
              Choose one of the 3 Well of Souls reveal options on the left to continue crafting.
            </div>
          ) : (
            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(auto-fill, minmax(235px, 1fr))",
                gap: 8,
              }}
            >
              {visibleAdvice.map((a, idx) => {
                const evDiff = bestAction
                  ? a.expected_total_remaining_cost - bestAction.expected_total_remaining_cost
                  : 0;
                const isBest = idx === 0 && paletteFilter === "All" || evDiff <= 0.001;
                return (
                  <button
                    key={a.action_name}
                    className="emu-orb-btn"
                    disabled={busy}
                    onClick={() => void applyAction(a.action_name)}
                    style={{
                      borderColor: isBest ? "var(--border-gold)" : undefined,
                      background: isBest ? "rgba(212, 168, 83, 0.1)" : undefined,
                    }}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6, width: "100%" }}>
                      <span style={{ fontWeight: 700, fontSize: 12.5, textAlign: "left", color: isBest ? "var(--gold-bright)" : "var(--text)" }}>
                        {a.action_name}
                      </span>
                      <span className="num" style={{ fontSize: 11.5, color: "var(--gold)", flexShrink: 0 }}>
                        {formatShort(a.immediate_cost, prices)}
                      </span>
                    </div>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", width: "100%", marginTop: 4, fontSize: 11 }}>
                      <span className="num" style={{ color: "var(--muted)" }}>
                        Rem EV: {formatShort(a.expected_total_remaining_cost, prices)}
                      </span>
                      <span
                        className="num"
                        style={{
                          fontWeight: 600,
                          color: isBest ? "var(--good)" : evDiff < 0.5 ? "var(--warn)" : "var(--bad)",
                        }}
                      >
                        {isBest ? "★ Optimal" : `+${formatShort(evDiff, prices)}`}
                      </span>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
