import { StrictMode, useEffect, useMemo, useRef, useState } from "react";
import { createRoot } from "react-dom/client";
import { getCurrentWindow } from "@tauri-apps/api/window";
import {
  ChevronDown,
  ChevronUp,
  Clipboard,
  ExternalLink,
  EyeOff,
  Lock,
  Play,
  Plus,
  Sparkles,
  Unlock,
  Wand2,
  X,
} from "lucide-react";
import "./styles.css";
import { api, formatMulti, formatShort, isTauriDesktop } from "./api/client";
import type {
  CraftSpec,
  InspectClipboardResponse,
  NextResponse,
  PresetSummary,
  PriceSnapshot,
  StateModTag,
  TargetClause,
} from "./types";

function clauseKey(c: TargetClause): string {
  return `${c.group}::${c.side ?? ""}`;
}

function summarizeGoal(spec: CraftSpec): string {
  const parts: string[] = spec.goal.all_of.map((c) => `${c.group} ≤T${c.tier_max}`);
  for (const g of spec.goal.at_least_groups ?? []) {
    parts.push(`Any ${g.k} of (${g.of.map((c) => c.group).join("/")})`);
  }
  return parts.length > 0 ? parts.join(" + ") : "No target mods selected yet";
}

function OverlayHud() {
  const [presets, setPresets] = useState<PresetSummary[]>([]);
  const [prices, setPrices] = useState<PriceSnapshot | null>(null);
  const [showPresets, setShowPresets] = useState(false);
  const [showModPicker, setShowModPicker] = useState(false);
  const [modQuery, setModQuery] = useState("");
  const [quickPrompt, setQuickPrompt] = useState("");
  const [clipboardText, setClipboardText] = useState("");
  const [inspected, setInspected] = useState<InspectClipboardResponse | null>(null);
  const [activeSpec, setActiveSpec] = useState<CraftSpec | null>(null);
  const [activeRepoeDir, setActiveRepoeDir] = useState<string | undefined>(undefined);
  const [result, setResult] = useState<NextResponse | null>(null);
  const [status, setStatus] = useState<string>(
    "Hover any PoE2 item and press Ctrl+C (or click Clipboard)"
  );
  const [solving, setSolving] = useState(false);
  const [tradeLoading, setTradeLoading] = useState(false);
  const [tradeHint, setTradeHint] = useState<string | null>(null);
  const [locked, setLocked] = useState(false);

  // Remember custom specs per base item so repeated Ctrl+C clicks after each orb re-advise instantly
  const savedSpecsByBaseRef = useRef<Record<string, { spec: CraftSpec; repoe_dir: string }>>({});
  const presetsRef = useRef<PresetSummary[]>([]);
  presetsRef.current = presets;

  useEffect(() => {
    Promise.all([api.getPresets(), api.getPrices()]).then(([pList, pr]) => {
      setPresets(pList);
      setPrices(pr);
    });
  }, []);

  const hasTargets = (spec: CraftSpec | null): boolean => {
    if (!spec) return false;
    return (
      spec.goal.all_of.length > 0 ||
      (spec.goal.at_least_groups?.some((g) => g.k > 0 && g.of.length > 0) ?? false)
    );
  };

  const runAdvice = async (text: string, spec: CraftSpec, repoeDir?: string) => {
    if (!text.trim()) return;
    if (!hasTargets(spec)) {
      setResult(null);
      setStatus("Item detected — type a Quick Goal or click + Target on mods below, then Solve");
      return;
    }
    setSolving(true);
    setTradeHint(null);
    setStatus("Solving optimal next click…");
    try {
      const resp = await api.adviseNext({
        spec,
        repoe_dir: repoeDir,
        item_text: text,
      });
      setResult(resp);
      setStatus(
        `${resp.cache_hit ? "⚡ Cached" : "Solved"} in ${resp.solve_ms < 10 ? resp.solve_ms.toFixed(1) : resp.solve_ms.toFixed(0)} ms`
      );
    } catch (e) {
      setResult(null);
      setStatus(e instanceof Error ? e.message : String(e));
    } finally {
      setSolving(false);
    }
  };

  const inspectAndAdvise = async (text: string) => {
    const trimmed = text.trim();
    if (!trimmed) return;
    setClipboardText(trimmed);
    setSolving(true);
    setTradeHint(null);
    setStatus("Detecting item base & mods…");
    try {
      const info = await api.inspectClipboardItem(trimmed);
      setInspected(info);

      const baseKey = info.base_item.toLowerCase();
      const remembered = savedSpecsByBaseRef.current[baseKey];
      let chosenSpec: CraftSpec;
      let chosenDir = info.repoe_dir;

      if (remembered) {
        chosenSpec = { ...remembered.spec, ilvl: info.ilvl };
        chosenDir = remembered.repoe_dir;
      } else {
        chosenSpec = info.default_spec;
        savedSpecsByBaseRef.current[baseKey] = { spec: chosenSpec, repoe_dir: chosenDir };
      }

      setActiveSpec(chosenSpec);
      setActiveRepoeDir(chosenDir);

      if (hasTargets(chosenSpec)) {
        await runAdvice(trimmed, chosenSpec, chosenDir);
      } else {
        setResult(null);
        setSolving(false);
        setStatus(
          `Detected ${info.base_item} (ilvl ${info.ilvl}) — pick target mods or enter a Quick Goal`
        );
      }
    } catch (e) {
      setSolving(false);
      setStatus(e instanceof Error ? e.message : String(e));
    }
  };

  useEffect(() => {
    let unClip: (() => void) | undefined;
    let unPreset: (() => void) | undefined;

    api
      .onClipboardItem((txt) => {
        void inspectAndAdvise(txt);
      })
      .then((fn) => {
        unClip = fn;
      });

    api
      .onActivePresetChanged((pid) => {
        const found = presetsRef.current.find((p) => p.id === pid);
        if (found) {
          savedSpecsByBaseRef.current[found.base_item.toLowerCase()] = {
            spec: found.spec,
            repoe_dir: found.repoe_dir,
          };
          setActiveSpec(found.spec);
          setActiveRepoeDir(found.repoe_dir);
        }
      })
      .then((fn) => {
        unPreset = fn;
      });

    return () => {
      if (unClip) unClip();
      if (unPreset) unPreset();
    };
  }, []);

  const updateCustomSpec = (nextSpec: CraftSpec, autoSolve = false) => {
    setActiveSpec(nextSpec);
    const key = (inspected?.base_item ?? nextSpec.base_item).toLowerCase();
    savedSpecsByBaseRef.current[key] = {
      spec: nextSpec,
      repoe_dir: activeRepoeDir ?? inspected?.repoe_dir ?? "data/live/repoe",
    };
    if (autoSolve && clipboardText.trim()) {
      void runAdvice(clipboardText, nextSpec, activeRepoeDir ?? inspected?.repoe_dir);
    }
  };

  const toggleTargetMod = (group: string, side?: "prefix" | "suffix", defaultTier = 2) => {
    if (!activeSpec) return;
    const exists = activeSpec.goal.all_of.some((c) => c.group === group);
    const nextAllOf = exists
      ? activeSpec.goal.all_of.filter((c) => c.group !== group)
      : [...activeSpec.goal.all_of, { group, side, tier_max: defaultTier }];
    updateCustomSpec(
      {
        ...activeSpec,
        goal: { ...activeSpec.goal, all_of: nextAllOf },
      },
      false
    );
  };

  const cycleTargetTier = (idx: number) => {
    if (!activeSpec) return;
    const nextAllOf = activeSpec.goal.all_of.map((c, i) => {
      if (i !== idx) return c;
      const nextTier = c.tier_max === 1 ? 2 : c.tier_max === 2 ? 3 : 1;
      return { ...c, tier_max: nextTier };
    });
    updateCustomSpec({ ...activeSpec, goal: { ...activeSpec.goal, all_of: nextAllOf } }, false);
  };

  const removeAtLeastGroup = (idx: number) => {
    if (!activeSpec) return;
    const nextGroups = (activeSpec.goal.at_least_groups ?? []).filter((_, i) => i !== idx);
    updateCustomSpec(
      { ...activeSpec, goal: { ...activeSpec.goal, at_least_groups: nextGroups } },
      false
    );
  };

  const handleCompileQuickGoal = async () => {
    const prompt = quickPrompt.trim();
    if (!prompt) return;
    setSolving(true);
    setStatus("Building custom craft goal…");
    try {
      const compiled = await api.compileNaturalGoal({
        prompt,
        current_base: inspected?.base_item ?? activeSpec?.base_item,
        ilvl: inspected?.ilvl ?? activeSpec?.ilvl ?? 82,
        method_mode: "auto",
      });
      const baseKey = (inspected?.base_item ?? compiled.spec.base_item).toLowerCase();
      const mergedSpec: CraftSpec = inspected
        ? { ...compiled.spec, base_item: inspected.base_item, ilvl: inspected.ilvl }
        : compiled.spec;
      savedSpecsByBaseRef.current[baseKey] = {
        spec: mergedSpec,
        repoe_dir: compiled.repoe_dir || inspected?.repoe_dir || "data/live/repoe",
      };
      setActiveSpec(mergedSpec);
      setActiveRepoeDir(compiled.repoe_dir || inspected?.repoe_dir);
      if (clipboardText.trim()) {
        await runAdvice(clipboardText, mergedSpec, compiled.repoe_dir || inspected?.repoe_dir);
      } else {
        setSolving(false);
        setStatus(`Built goal: ${compiled.title} — press Ctrl+C on an item to advise`);
      }
    } catch (e) {
      setSolving(false);
      setStatus(e instanceof Error ? e.message : String(e));
    }
  };

  const handleApplyPreset = (presetId: string) => {
    const p = presets.find((x) => x.id === presetId);
    if (!p) return;
    setShowPresets(false);
    const mergedSpec: CraftSpec =
      inspected && inspected.base_item.toLowerCase() === p.base_item.toLowerCase()
        ? { ...p.spec, ilvl: inspected.ilvl }
        : p.spec;
    setActiveSpec(mergedSpec);
    setActiveRepoeDir(p.repoe_dir);
    savedSpecsByBaseRef.current[mergedSpec.base_item.toLowerCase()] = {
      spec: mergedSpec,
      repoe_dir: p.repoe_dir,
    };
    if (clipboardText.trim()) {
      void runAdvice(clipboardText, mergedSpec, p.repoe_dir);
    } else {
      setStatus(`Loaded preset: ${p.title}`);
    }
  };

  const handleCheckTrade = async () => {
    if (!activeSpec) return;
    setTradeLoading(true);
    setTradeHint(null);
    try {
      const modTags: StateModTag[] = activeSpec.goal.all_of.map((c) => ({
        group: c.group,
        side: c.side ?? "prefix",
        tier_max: c.tier_max,
      }));
      const resp = await api.createTradeSearchLink({
        base_item: inspected?.base_item ?? activeSpec.base_item,
        ilvl: inspected?.ilvl ?? activeSpec.ilvl,
        mod_tags: modTags,
        spec: activeSpec,
        repoe_dir: activeRepoeDir,
      });
      const priceMsg = resp.cheapest_price
        ? `Trade floor: ${resp.cheapest_price} (${resp.total} listed)`
        : `${resp.total} listed on Trade`;
      setTradeHint(priceMsg);
      window.open(resp.url, "_blank", "noopener,noreferrer");
    } catch (e) {
      setTradeHint(e instanceof Error ? e.message : "Trade lookup unavailable");
    } finally {
      setTradeLoading(false);
    }
  };

  const handleReadClipboard = async () => {
    try {
      const txt = await api.readClipboard();
      await inspectAndAdvise(txt);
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

  const filteredModGroups = useMemo(() => {
    if (!inspected) return [];
    const q = modQuery.trim().toLowerCase();
    return inspected.mod_groups
      .filter((g) => !q || g.group.toLowerCase().includes(q) || g.side.includes(q))
      .slice(0, 24);
  }, [inspected, modQuery]);

  const targetGroupSet = useMemo(
    () => new Set(activeSpec?.goal.all_of.map((c) => c.group) ?? []),
    [activeSpec]
  );

  const bestEv = result?.advice[0]?.expected_total_remaining_cost ?? 0;
  const pCount = inspected?.item.mods.filter((m) => m.side === "prefix").length ?? 0;
  const sCount = inspected?.item.mods.filter((m) => m.side === "suffix").length ?? 0;
  const maxAffix = inspected?.is_tablet ? 2 : 3;

  return (
    <div className="overlay-hud">
      <div className="overlay-titlebar" onMouseDown={startDrag}>
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 6,
            fontWeight: 700,
            fontSize: 12.5,
            color: "var(--gold-bright)",
          }}
        >
          <Sparkles size={13} /> ExileCraft HUD
        </div>
        <div style={{ display: "flex", gap: 4 }} onMouseDown={(e) => e.stopPropagation()}>
          <button
            className={`btn btn-sm ${showPresets ? "btn-primary" : ""}`}
            onClick={() => setShowPresets((v) => !v)}
            title="Optional presets dropdown"
            style={{ fontSize: 11, padding: "2px 6px" }}
          >
            Presets {showPresets ? <ChevronUp size={10} /> : <ChevronDown size={10} />}
          </button>
          <button
            className="btn btn-sm btn-primary"
            onClick={handleReadClipboard}
            title="Inspect item from clipboard (or press Ctrl+C in PoE2)"
            style={{ fontSize: 11, padding: "2px 7px" }}
          >
            <Clipboard size={11} /> Read
          </button>
          <button
            className={`btn btn-sm ${locked ? "btn-primary" : ""}`}
            onClick={toggleClickthrough}
            title="Toggle click-through lock (Ctrl+Shift+D to toggle HUD)"
          >
            {locked ? <Lock size={11} /> : <Unlock size={11} />}
          </button>
          <button
            className="btn btn-sm"
            onClick={handleHide}
            title="Hide Overlay (Ctrl+Shift+D)"
          >
            <EyeOff size={11} />
          </button>
        </div>
      </div>

      <div className="overlay-content">
        {/* Optional collapsible Presets picker (hidden by default so HUD stays clean) */}
        {showPresets && (
          <div
            style={{
              background: "rgba(255,255,255,0.03)",
              border: "1px solid var(--border)",
              borderRadius: 7,
              padding: 7,
              display: "flex",
              flexDirection: "column",
              gap: 5,
            }}
          >
            <div style={{ fontSize: 10.5, color: "var(--muted)" }}>
              Optional Presets (or ignore &amp; build any custom goal below)
            </div>
            <select
              style={{ width: "100%", fontSize: 11.5, padding: "4px 7px" }}
              value=""
              onChange={(e) => {
                if (e.target.value) handleApplyPreset(e.target.value);
              }}
            >
              <option value="">Choose a preset…</option>
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  {p.title} ({p.base_item})
                </option>
              ))}
            </select>
          </div>
        )}

        {/* Detected Item Banner */}
        {inspected ? (
          <div
            style={{
              background: "rgba(255,255,255,0.035)",
              border: "1px solid var(--border)",
              borderRadius: 8,
              padding: "7px 9px",
            }}
          >
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <strong style={{ fontSize: 12.5, color: "var(--text)" }}>
                {inspected.base_item}
              </strong>
              <span style={{ fontSize: 11, color: "var(--muted)" }}>
                ilvl {inspected.ilvl} · {inspected.item.rarity} · {pCount}/{maxAffix}P {sCount}/
                {maxAffix}S
              </span>
            </div>
            {inspected.item.mods.length > 0 && (
              <div style={{ display: "flex", flexDirection: "column", gap: 3, marginTop: 6 }}>
                {inspected.item.mods.map((m, i) => {
                  const isTarget = targetGroupSet.has(m.primary_group);
                  return (
                    <div
                      key={`${m.mod_id}-${i}`}
                      style={{
                        display: "flex",
                        justifyContent: "space-between",
                        alignItems: "center",
                        fontSize: 11,
                        gap: 6,
                      }}
                    >
                      <span
                        style={{
                          overflow: "hidden",
                          textOverflow: "ellipsis",
                          whiteSpace: "nowrap",
                          color: m.fractured
                            ? "var(--fractured)"
                            : m.desecrated
                              ? "var(--desecrated)"
                              : "var(--text)",
                        }}
                      >
                        <strong style={{ color: m.side === "prefix" ? "var(--prefix)" : "var(--suffix)" }}>
                          [{m.side === "prefix" ? "P" : "S"}]
                        </strong>{" "}
                        {m.primary_group}{" "}
                        <span style={{ color: "var(--muted)" }}>T{m.tier}</span>
                      </span>
                      <button
                        className={`btn btn-sm ${isTarget ? "btn-primary" : ""}`}
                        style={{ fontSize: 10, padding: "1px 6px", flexShrink: 0 }}
                        onClick={() => toggleTargetMod(m.primary_group, m.side, Math.min(m.tier, 2))}
                        title="Keep this mod as a target in your custom craft goal"
                      >
                        {isTarget ? "✓ Target" : "+ Target"}
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        ) : (
          <div
            style={{
              background: "rgba(212, 168, 83, 0.08)",
              border: "1px dashed var(--border-gold)",
              borderRadius: 8,
              padding: "10px 12px",
              fontSize: 11.5,
              color: "var(--muted)",
            }}
          >
            Press <strong style={{ color: "var(--text)" }}>Ctrl+C</strong> on ANY PoE2 item in-game
            (ring, bow, wand, tablet, armour) to auto-detect it and build a custom craft target.
          </div>
        )}

        {/* Custom Goal Builder */}
        <div
          style={{
            background: "rgba(255,255,255,0.025)",
            border: "1px solid var(--border)",
            borderRadius: 8,
            padding: "7px 9px",
            display: "flex",
            flexDirection: "column",
            gap: 6,
          }}
        >
          <div style={{ display: "flex", gap: 5 }}>
            <input
              type="text"
              value={quickPrompt}
              onChange={(e) => setQuickPrompt(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") void handleCompileQuickGoal();
              }}
              placeholder={
                inspected?.is_tablet
                  ? 'Goal e.g. "pack size + additional abyss"'
                  : 'Goal e.g. "life rarity 75 res", "+5 lightning"'
              }
              style={{ flex: 1, fontSize: 11.5, padding: "4px 8px" }}
            />
            <button
              className="btn btn-sm"
              disabled={solving || !quickPrompt.trim()}
              onClick={() => void handleCompileQuickGoal()}
              title="Compile plain-English goal for this item"
              style={{ fontSize: 11, padding: "3px 7px" }}
            >
              <Wand2 size={11} /> Build
            </button>
          </div>

          {activeSpec && (
            <>
              <div style={{ display: "flex", flexWrap: "wrap", gap: 4, alignItems: "center" }}>
                {activeSpec.goal.all_of.map((c, idx) => (
                  <span
                    key={`${clauseKey(c)}-${idx}`}
                    className={`badge ${c.side === "suffix" ? "badge-suffix" : "badge-prefix"}`}
                    style={{ fontSize: 10.5, gap: 4 }}
                  >
                    <span>{c.group}</span>
                    <button
                      onClick={() => cycleTargetTier(idx)}
                      style={{
                        background: "transparent",
                        border: "none",
                        color: "inherit",
                        cursor: "pointer",
                        fontWeight: 700,
                        padding: 0,
                        fontSize: 10,
                      }}
                      title="Click to cycle tier (T1 / T2 / T3)"
                    >
                      ≤T{c.tier_max}
                    </button>
                    <button
                      onClick={() => toggleTargetMod(c.group, c.side)}
                      style={{
                        background: "transparent",
                        border: "none",
                        color: "inherit",
                        cursor: "pointer",
                        padding: 0,
                        display: "inline-flex",
                      }}
                      title="Remove target"
                    >
                      <X size={10} />
                    </button>
                  </span>
                ))}
                {(activeSpec.goal.at_least_groups ?? []).map((g, idx) => (
                  <span
                    key={`atleast-${idx}`}
                    className="badge badge-fractured"
                    style={{ fontSize: 10.5, gap: 4 }}
                  >
                    <span>
                      Any {g.k}: {g.of.map((o) => o.group).join("/")}
                    </span>
                    <button
                      onClick={() => removeAtLeastGroup(idx)}
                      style={{
                        background: "transparent",
                        border: "none",
                        color: "inherit",
                        cursor: "pointer",
                        padding: 0,
                        display: "inline-flex",
                      }}
                    >
                      <X size={10} />
                    </button>
                  </span>
                ))}

                {inspected && (
                  <button
                    className="btn btn-sm"
                    style={{ fontSize: 10.5, padding: "2px 6px" }}
                    onClick={() => setShowModPicker((v) => !v)}
                  >
                    <Plus size={10} /> {showModPicker ? "Close Mods" : "Add Mod"}
                  </button>
                )}
              </div>

              {showModPicker && inspected && (
                <div
                  style={{
                    borderTop: "1px solid var(--border)",
                    paddingTop: 6,
                    display: "flex",
                    flexDirection: "column",
                    gap: 4,
                  }}
                >
                  <input
                    type="text"
                    value={modQuery}
                    onChange={(e) => setModQuery(e.target.value)}
                    placeholder={`Search ${inspected.mod_groups.length} mods on ${inspected.base_item}…`}
                    style={{ width: "100%", fontSize: 11, padding: "4px 7px" }}
                  />
                  <div
                    style={{
                      maxHeight: 115,
                      overflowY: "auto",
                      display: "flex",
                      flexDirection: "column",
                      gap: 2,
                    }}
                  >
                    {filteredModGroups.map((g) => {
                      const picked = targetGroupSet.has(g.group);
                      return (
                        <button
                          key={`${g.side}-${g.group}`}
                          className="btn btn-sm"
                          style={{
                            justifyContent: "space-between",
                            fontSize: 11,
                            padding: "3px 7px",
                            background: picked ? "rgba(212,168,83,0.16)" : undefined,
                          }}
                          onClick={() => toggleTargetMod(g.group, g.side, 2)}
                        >
                          <span>
                            <strong
                              style={{
                                color: g.side === "prefix" ? "var(--prefix)" : "var(--suffix)",
                                marginRight: 5,
                              }}
                            >
                              {g.side === "prefix" ? "P" : "S"}
                            </strong>
                            {g.group}
                          </span>
                          <span style={{ color: "var(--muted)", fontSize: 10 }}>
                            {picked ? "✓ Added" : `${g.tiers.length}T`}
                          </span>
                        </button>
                      );
                    })}
                  </div>
                </div>
              )}

              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                <span
                  style={{
                    fontSize: 10.5,
                    color: "var(--muted)",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                  title={summarizeGoal(activeSpec)}
                >
                  {summarizeGoal(activeSpec)}
                </span>
                <button
                  className="btn btn-sm btn-primary"
                  disabled={solving || !clipboardText.trim() || !hasTargets(activeSpec)}
                  onClick={() =>
                    void runAdvice(
                      clipboardText,
                      activeSpec,
                      activeRepoeDir ?? inspected?.repoe_dir
                    )
                  }
                  style={{ fontSize: 11, padding: "3px 9px", flexShrink: 0 }}
                >
                  <Play size={10} /> {solving ? "Solving…" : "Solve"}
                </button>
              </div>
            </>
          )}
        </div>

        <div style={{ fontSize: 11, color: "var(--muted)" }}>{status}</div>

        {/* Advice Result */}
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
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                <span style={{ fontSize: 10.5, textTransform: "uppercase", color: "var(--muted)" }}>
                  Best Next Click
                </span>
                <button
                  className="btn btn-sm"
                  disabled={tradeLoading}
                  onClick={() => void handleCheckTrade()}
                  title="Check cheapest live buyout on PoE2 Trade before spending currency"
                  style={{ fontSize: 10.5, padding: "1px 6px" }}
                >
                  <ExternalLink size={10} /> {tradeLoading ? "Checking…" : "Check Trade"}
                </button>
              </div>
              <div
                style={{
                  fontSize: 15,
                  fontWeight: 700,
                  color: "var(--gold-bright)",
                  marginTop: 2,
                }}
              >
                {result.advice[0]?.action_name ?? "GOAL REACHED"}
              </div>
              <div className="num" style={{ fontSize: 11.5, color: "var(--text)", marginTop: 2 }}>
                Rem EV: {formatMulti(bestEv, prices)}
              </div>
              <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 3 }}>
                {result.advice[0]?.notes}
              </div>
              {tradeHint && (
                <div style={{ fontSize: 11, color: "var(--good)", marginTop: 4 }}>{tradeHint}</div>
              )}
              {bestEv >= 2.0 && !tradeHint && (
                <div style={{ fontSize: 10.5, color: "var(--warn)", marginTop: 4 }}>
                  High craft EV ({bestEv.toFixed(1)}d) — click Check Trade to verify buying isn&apos;t
                  cheaper.
                </div>
              )}
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: 4 }}>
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
                    fontSize: 11.5,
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
