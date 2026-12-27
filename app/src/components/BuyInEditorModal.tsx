import { useEffect, useMemo, useState } from "react";
import {
  Copy,
  Layers,
  Play,
  Plus,
  Search,
  Sparkles,
  Trash2,
  X,
} from "lucide-react";
import type {
  AffixSide,
  BaseModsResponse,
  BuyInBase,
  CraftSpec,
  InitialModSpec,
  ItemRarity,
  PriceSnapshot,
  TargetClause,
} from "../types";
import { formatModGroup } from "../utils/modFormat";

interface Props {
  open: boolean;
  onClose: () => void;
  spec: CraftSpec;
  baseMods: BaseModsResponse | null;
  prices: PriceSnapshot | null;
  onApplyAndSolve: (nextBuyIns: BuyInBase[]) => void;
}

function defaultBuyIn(baseItem: string): BuyInBase {
  return {
    name: `Clean Normal ${baseItem}`,
    cost: 0.1,
    rarity: "normal",
    initial_mods: [],
  };
}

function getChaosPerDiv(prices: PriceSnapshot | null): number | null {
  const rate =
    prices?.exchange_rates?.chaos_per_div ?? prices?.chaos_per_div ?? null;
  return rate && Number.isFinite(rate) && rate > 0 ? rate : null;
}

function getExaltPerDiv(prices: PriceSnapshot | null): number | null {
  const rate =
    prices?.exchange_rates?.exalt_per_div ?? prices?.exalt_per_div ?? null;
  return rate && Number.isFinite(rate) && rate > 0 ? rate : null;
}

function formatCostHint(costDiv: number, prices: PriceSnapshot | null): string | null {
  if (!Number.isFinite(costDiv) || costDiv <= 0) return null;
  const cPerDiv = getChaosPerDiv(prices);
  const exPerDiv = getExaltPerDiv(prices);
  const parts: string[] = [];
  if (cPerDiv) {
    const c = costDiv * cPerDiv;
    parts.push(`≈ ${c >= 10 ? Math.round(c).toLocaleString() : c.toFixed(1)}c`);
  }
  if (exPerDiv && (!cPerDiv || costDiv < 1)) {
    const ex = costDiv * exPerDiv;
    parts.push(`${ex >= 10 ? Math.round(ex).toLocaleString() : ex.toFixed(1)}ex`);
  }
  return parts.length > 0 ? parts.join(" · ") : null;
}

export function BuyInEditorModal({
  open,
  onClose,
  spec,
  baseMods,
  prices,
  onApplyAndSolve,
}: Props) {
  const [draft, setDraft] = useState<BuyInBase[]>([]);
  const [activeModPickerIdx, setActiveModPickerIdx] = useState<number | null>(null);
  const [pickerSearch, setPickerSearch] = useState("");
  const [pickerSide, setPickerSide] = useState<"all" | AffixSide>("all");

  useEffect(() => {
    if (!open) return;
    const initial =
      spec.buy_in_bases.length > 0
        ? structuredClone(spec.buy_in_bases)
        : [defaultBuyIn(spec.base_item)];
    setDraft(initial);
    setActiveModPickerIdx(null);
    setPickerSearch("");
    setPickerSide("all");
  }, [open, spec]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const goalTargets = useMemo<TargetClause[]>(() => {
    const list: TargetClause[] = [...spec.goal.all_of];
    for (const grp of spec.goal.at_least_groups ?? []) {
      for (const c of grp.of) {
        if (!list.some((x) => x.group === c.group && x.side === c.side)) {
          list.push(c);
        }
      }
    }
    return list;
  }, [spec.goal]);

  const firstGoal = goalTargets[0] ?? null;

  const filteredPool = useMemo(() => {
    if (!baseMods) return [];
    const q = pickerSearch.trim().toLowerCase();
    return baseMods.groups.filter((g) => {
      if (pickerSide !== "all" && g.side !== pickerSide) return false;
      if (!q) return true;
      return (
        g.group.toLowerCase().includes(q) ||
        formatModGroup(g.group).toLowerCase().includes(q) ||
        g.tags.some((t) => t.toLowerCase().includes(q)) ||
        g.tiers.some((t) => t.name.toLowerCase().includes(q))
      );
    });
  }, [baseMods, pickerSearch, pickerSide]);

  if (!open) return null;

  const updateBuyIn = (idx: number, patch: Partial<BuyInBase>) => {
    setDraft((prev) =>
      prev.map((item, i) => (i === idx ? { ...item, ...patch } : item))
    );
  };

  const duplicateBuyIn = (idx: number) => {
    setDraft((prev) => {
      const copy = structuredClone(prev[idx]);
      copy.name = `${copy.name} (Copy)`;
      const next = [...prev];
      next.splice(idx + 1, 0, copy);
      return next;
    });
  };

  const deleteBuyIn = (idx: number) => {
    if (draft.length <= 1) return;
    setDraft((prev) => prev.filter((_, i) => i !== idx));
    if (activeModPickerIdx === idx) {
      setActiveModPickerIdx(null);
    } else if (activeModPickerIdx !== null && activeModPickerIdx > idx) {
      setActiveModPickerIdx(activeModPickerIdx - 1);
    }
  };

  const addQuickCleanNormal = () => {
    setDraft((prev) => [...prev, defaultBuyIn(spec.base_item)]);
  };

  const addQuickFracturedGoal = () => {
    if (!firstGoal) return;
    const label = formatModGroup(firstGoal.group);
    setDraft((prev) => [
      ...prev,
      {
        name: `Fractured T1 ${label} ${spec.base_item}`,
        cost: 2.0,
        rarity: "rare",
        initial_mods: [
          {
            group: firstGoal.group,
            side: firstGoal.side ?? "prefix",
            tier_max: 1,
            fractured: true,
          },
        ],
      },
    ]);
  };

  const addQuickMagicGoal = () => {
    if (!firstGoal) return;
    const label = formatModGroup(firstGoal.group);
    setDraft((prev) => [
      ...prev,
      {
        name: `Magic T1 ${label} ${spec.base_item}`,
        cost: 0.4,
        rarity: "magic",
        initial_mods: [
          {
            group: firstGoal.group,
            side: firstGoal.side ?? "prefix",
            tier_max: 1,
          },
        ],
      },
    ]);
  };

  const addInitialMod = (
    buyInIdx: number,
    mod: {
      group: string;
      side?: AffixSide;
      tier_max?: number;
      fractured?: boolean;
      desecrated?: boolean;
      crafted?: boolean;
    }
  ) => {
    setDraft((prev) =>
      prev.map((item, i) => {
        if (i !== buyInIdx) return item;
        if (
          item.initial_mods.some(
            (m) => m.group === mod.group && (m.side ?? "prefix") === (mod.side ?? "prefix")
          )
        ) {
          return item;
        }
        const nextMod: InitialModSpec = {
          group: mod.group,
          side: mod.side ?? "prefix",
          tier_max: mod.tier_max ?? 1,
          ...(mod.fractured ? { fractured: true } : {}),
          ...(mod.desecrated ? { desecrated: true } : {}),
          ...(mod.crafted ? { crafted: true } : {}),
        };
        const nextMods = [...item.initial_mods, nextMod];
        let nextRarity: ItemRarity = item.rarity ?? "rare";
        if (nextRarity === "normal") {
          nextRarity =
            nextMod.fractured || nextMod.desecrated || nextMod.crafted || nextMods.length > 2
              ? "rare"
              : "magic";
        }
        return {
          ...item,
          rarity: nextRarity,
          initial_mods: nextMods,
        };
      })
    );
  };

  const updateInitialMod = (
    buyInIdx: number,
    modIdx: number,
    patch: Partial<InitialModSpec>
  ) => {
    setDraft((prev) =>
      prev.map((item, i) => {
        if (i !== buyInIdx) return item;
        return {
          ...item,
          initial_mods: item.initial_mods.map((m, mi) =>
            mi === modIdx ? { ...m, ...patch } : m
          ),
        };
      })
    );
  };

  const removeInitialMod = (buyInIdx: number, modIdx: number) => {
    setDraft((prev) =>
      prev.map((item, i) => {
        if (i !== buyInIdx) return item;
        return {
          ...item,
          initial_mods: item.initial_mods.filter((_, mi) => mi !== modIdx),
        };
      })
    );
  };

  const handleApply = () => {
    const cleaned = draft.map((b, i) => ({
      ...b,
      name: b.name.trim() || `Buy-In #${i + 1} (${spec.base_item})`,
      cost: Number.isFinite(b.cost) && b.cost >= 0 ? b.cost : 0,
      rarity: b.rarity ?? (b.initial_mods.length === 0 ? "normal" : "rare"),
      initial_mods: b.initial_mods.map((m) => ({
        group: m.group,
        side: m.side,
        tier_max: Math.max(1, Math.min(6, Math.round(m.tier_max || 1))),
        ...(m.fractured ? { fractured: true } : {}),
        ...(m.desecrated ? { desecrated: true } : {}),
        ...(m.crafted ? { crafted: true } : {}),
      })),
    }));
    onApplyAndSolve(cleaned.length > 0 ? cleaned : [defaultBuyIn(spec.base_item)]);
  };

  const cPerDiv = getChaosPerDiv(prices);

  return (
    <div
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
      style={{
        position: "fixed",
        inset: 0,
        zIndex: 100,
        background: "rgba(6, 8, 14, 0.78)",
        backdropFilter: "blur(4px)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        padding: 18,
      }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-label="Buy-In Bases Editor"
        style={{
          width: "min(920px, 100%)",
          maxHeight: "88vh",
          display: "flex",
          flexDirection: "column",
          background: "var(--bg-elev)",
          border: "1px solid var(--border-gold)",
          borderRadius: 12,
          boxShadow: "0 24px 64px rgba(0, 0, 0, 0.7)",
          overflow: "hidden",
        }}
      >
        {/* Modal Header */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
            padding: "13px 16px",
            borderBottom: "1px solid var(--border)",
            background: "linear-gradient(180deg, rgba(212, 168, 83, 0.1), transparent)",
          }}
        >
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
              <Layers size={16} color="var(--gold)" />
              <h3 style={{ margin: 0, fontSize: 15, fontWeight: 700, color: "var(--text)" }}>
                Visual Buy-In Bases Editor
              </h3>
              <span className="badge badge-tier-1 num">{draft.length}</span>
            </div>
            <div style={{ fontSize: 11.5, color: "var(--muted)", marginTop: 2 }}>
              Configure starting bases for <strong style={{ color: "var(--text)" }}>{spec.base_item}</strong> (ilvl {spec.ilvl})
              {cPerDiv ? ` · Live rate: ${Math.round(cPerDiv)}c = 1d` : ""}
            </div>
          </div>
          <button
            className="btn btn-sm"
            onClick={onClose}
            title="Close editor"
            style={{ padding: "5px 7px" }}
          >
            <X size={14} />
          </button>
        </div>

        {/* Quick Presets Row */}
        <div
          style={{
            padding: "10px 16px",
            borderBottom: "1px solid var(--border)",
            background: "rgba(13, 16, 24, 0.65)",
            display: "flex",
            alignItems: "center",
            gap: 8,
            flexWrap: "wrap",
          }}
        >
          <span
            style={{
              fontSize: 11,
              fontWeight: 700,
              textTransform: "uppercase",
              letterSpacing: "0.04em",
              color: "var(--muted)",
              display: "inline-flex",
              alignItems: "center",
              gap: 4,
            }}
          >
            <Sparkles size={12} color="var(--gold)" /> Quick Add:
          </span>
          <button className="btn btn-sm" onClick={addQuickCleanNormal}>
            <Plus size={12} /> Clean Normal Base (0.1d)
          </button>
          <button
            className="btn btn-sm"
            disabled={!firstGoal}
            onClick={addQuickFracturedGoal}
            style={
              firstGoal
                ? {
                    borderColor: "rgba(232, 194, 104, 0.45)",
                    color: "var(--fractured)",
                  }
                : undefined
            }
            title={
              firstGoal
                ? `Add a Rare base with Fractured T1 ${formatModGroup(firstGoal.group)}`
                : "Add at least one Goal Target first to use this quick preset"
            }
          >
            <Plus size={12} /> Fractured T1{" "}
            {firstGoal ? formatModGroup(firstGoal.group) : "[Goal Target]"}
          </button>
          <button
            className="btn btn-sm"
            disabled={!firstGoal}
            onClick={addQuickMagicGoal}
            style={
              firstGoal
                ? {
                    borderColor: "rgba(56, 189, 248, 0.4)",
                    color: "var(--crafted)",
                  }
                : undefined
            }
            title={
              firstGoal
                ? `Add a Magic base with T1 ${formatModGroup(firstGoal.group)}`
                : "Add at least one Goal Target first to use this quick preset"
            }
          >
            <Plus size={12} /> Magic T1{" "}
            {firstGoal ? formatModGroup(firstGoal.group) : "[Goal Target]"}
          </button>
        </div>

        {/* Scrollable Buy-In Base Cards */}
        <div
          style={{
            padding: 16,
            overflowY: "auto",
            display: "flex",
            flexDirection: "column",
            gap: 12,
            flex: 1,
          }}
        >
          {draft.map((buyIn, idx) => {
            const costHint = formatCostHint(buyIn.cost, prices);
            const isPickerOpen = activeModPickerIdx === idx;
            const availableGoalChips = goalTargets.filter(
              (gt) =>
                !buyIn.initial_mods.some(
                  (im) =>
                    im.group === gt.group &&
                    (im.side ?? "prefix") === (gt.side ?? "prefix")
                )
            );

            return (
              <div
                key={idx}
                style={{
                  background: "var(--bg-card)",
                  border: "1px solid var(--border)",
                  borderRadius: 10,
                  padding: 12,
                  display: "flex",
                  flexDirection: "column",
                  gap: 10,
                }}
              >
                {/* Buy-in core fields */}
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "minmax(0, 1fr) 138px 112px auto",
                    gap: 8,
                    alignItems: "end",
                  }}
                >
                  <div>
                    <label style={{ fontSize: 11, color: "var(--muted)", display: "block", marginBottom: 3 }}>
                      Buy-In Name #{idx + 1}
                    </label>
                    <input
                      type="text"
                      value={buyIn.name}
                      onChange={(e) => updateBuyIn(idx, { name: e.target.value })}
                      placeholder={`e.g. Fractured T1 ${spec.base_item}`}
                      style={{ width: "100%", padding: "6px 9px", fontSize: 12.5, fontWeight: 600 }}
                    />
                  </div>

                  <div>
                    <label
                      style={{
                        fontSize: 11,
                        color: "var(--muted)",
                        display: "flex",
                        justifyContent: "space-between",
                        marginBottom: 3,
                      }}
                    >
                      <span>Cost (div)</span>
                      {costHint && (
                        <span className="num" style={{ color: "var(--gold)", fontSize: 10.5 }}>
                          {costHint}
                        </span>
                      )}
                    </label>
                    <input
                      type="number"
                      step="0.05"
                      min="0"
                      value={Number.isFinite(buyIn.cost) ? buyIn.cost : 0}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        updateBuyIn(idx, { cost: Number.isFinite(v) ? v : 0 });
                      }}
                      className="num"
                      style={{ width: "100%", padding: "6px 8px", fontSize: 12.5, fontWeight: 600 }}
                    />
                  </div>

                  <div>
                    <label style={{ fontSize: 11, color: "var(--muted)", display: "block", marginBottom: 3 }}>
                      Rarity
                    </label>
                    <select
                      value={buyIn.rarity ?? (buyIn.initial_mods.length === 0 ? "normal" : "rare")}
                      onChange={(e) =>
                        updateBuyIn(idx, { rarity: e.target.value as ItemRarity })
                      }
                      style={{ width: "100%", padding: "6px 8px", fontSize: 12.5 }}
                    >
                      <option value="normal">Normal</option>
                      <option value="magic">Magic</option>
                      <option value="rare">Rare</option>
                    </select>
                  </div>

                  <div style={{ display: "flex", gap: 5, paddingBottom: 1 }}>
                    <button
                      className="btn btn-sm"
                      onClick={() => duplicateBuyIn(idx)}
                      title="Duplicate this buy-in base"
                      style={{ padding: "6px 8px" }}
                    >
                      <Copy size={13} />
                    </button>
                    <button
                      className="btn btn-sm btn-danger"
                      disabled={draft.length <= 1}
                      onClick={() => deleteBuyIn(idx)}
                      title={
                        draft.length <= 1
                          ? "At least one buy-in base is required"
                          : "Delete this buy-in base"
                      }
                      style={{ padding: "6px 8px" }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </div>
                </div>

                {/* Initial Mods Section */}
                <div
                  style={{
                    paddingTop: 8,
                    borderTop: "1px solid rgba(39, 48, 70, 0.65)",
                    display: "flex",
                    flexDirection: "column",
                    gap: 7,
                  }}
                >
                  <div
                    style={{
                      display: "flex",
                      alignItems: "center",
                      justifyContent: "space-between",
                      gap: 8,
                      flexWrap: "wrap",
                    }}
                  >
                    <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--muted)" }}>
                      Initial Mods on Base ({buyIn.initial_mods.length})
                    </span>
                    <button
                      className={`btn btn-sm ${isPickerOpen ? "btn-primary" : ""}`}
                      onClick={() => {
                        if (isPickerOpen) {
                          setActiveModPickerIdx(null);
                        } else {
                          setActiveModPickerIdx(idx);
                          setPickerSearch("");
                          setPickerSide("all");
                        }
                      }}
                    >
                      <Search size={11} />
                      {isPickerOpen ? "Close Mod Pool" : "Add from Mod Pool"}
                    </button>
                  </div>

                  {/* Active Initial Mods List */}
                  {buyIn.initial_mods.length === 0 ? (
                    <div style={{ fontSize: 11.5, color: "var(--muted)", fontStyle: "italic" }}>
                      No pre-rolled mods (clean base). Use a 1-click Goal Target button below or pick from the Mod Pool.
                    </div>
                  ) : (
                    <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
                      {buyIn.initial_mods.map((im, mIdx) => (
                        <div
                          key={`${im.group}-${mIdx}`}
                          style={{
                            display: "flex",
                            alignItems: "center",
                            justifyContent: "space-between",
                            gap: 8,
                            flexWrap: "wrap",
                            padding: "6px 9px",
                            borderRadius: 7,
                            background: "#101420",
                            border: im.fractured
                              ? "1px solid rgba(232, 194, 104, 0.45)"
                              : im.desecrated
                                ? "1px solid rgba(74, 222, 128, 0.4)"
                                : im.crafted
                                  ? "1px solid rgba(56, 189, 248, 0.4)"
                                  : "1px solid var(--border)",
                          }}
                        >
                          <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0, flex: 1 }}>
                            <span
                              className={`badge ${im.side === "suffix" ? "badge-suffix" : "badge-prefix"}`}
                              style={{ flexShrink: 0 }}
                            >
                              {im.side === "suffix" ? "S" : "P"}
                            </span>
                            <span
                              title={im.group}
                              style={{
                                fontWeight: 600,
                                fontSize: 12,
                                color: im.fractured
                                  ? "var(--fractured)"
                                  : im.desecrated
                                    ? "var(--desecrated)"
                                    : im.crafted
                                      ? "var(--crafted)"
                                      : "var(--text)",
                              }}
                            >
                              {formatModGroup(im.group)}
                            </span>
                          </div>

                          <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
                            <select
                              value={im.tier_max}
                              onChange={(e) =>
                                updateInitialMod(idx, mIdx, {
                                  tier_max: Number(e.target.value),
                                })
                              }
                              style={{ padding: "2px 6px", fontSize: 11.5 }}
                              title="Tier cap for this initial mod"
                            >
                              {[1, 2, 3, 4, 5].map((tier) => (
                                <option key={tier} value={tier}>
                                  T{tier}
                                </option>
                              ))}
                            </select>

                            <button
                              type="button"
                              className="chip"
                              onClick={() =>
                                updateInitialMod(idx, mIdx, {
                                  fractured: !im.fractured,
                                })
                              }
                              style={{
                                padding: "2px 7px",
                                fontSize: 10.5,
                                ...(im.fractured
                                  ? {
                                      background: "rgba(232, 194, 104, 0.18)",
                                      borderColor: "rgba(232, 194, 104, 0.55)",
                                      color: "var(--fractured)",
                                    }
                                  : {}),
                              }}
                            >
                              Fractured
                            </button>

                            <button
                              type="button"
                              className="chip"
                              onClick={() =>
                                updateInitialMod(idx, mIdx, {
                                  desecrated: !im.desecrated,
                                })
                              }
                              style={{
                                padding: "2px 7px",
                                fontSize: 10.5,
                                ...(im.desecrated
                                  ? {
                                      background: "rgba(74, 222, 128, 0.16)",
                                      borderColor: "rgba(74, 222, 128, 0.5)",
                                      color: "var(--desecrated)",
                                    }
                                  : {}),
                              }}
                            >
                              Desecrated
                            </button>

                            <button
                              type="button"
                              className="chip"
                              onClick={() =>
                                updateInitialMod(idx, mIdx, {
                                  crafted: !im.crafted,
                                })
                              }
                              style={{
                                padding: "2px 7px",
                                fontSize: 10.5,
                                ...(im.crafted
                                  ? {
                                      background: "rgba(56, 189, 248, 0.16)",
                                      borderColor: "rgba(56, 189, 248, 0.5)",
                                      color: "var(--crafted)",
                                    }
                                  : {}),
                              }}
                            >
                              Crafted
                            </button>

                            <button
                              type="button"
                              className="btn btn-sm btn-danger"
                              style={{ padding: "3px 6px" }}
                              onClick={() => removeInitialMod(idx, mIdx)}
                              title="Remove initial mod"
                            >
                              <Trash2 size={11} />
                            </button>
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {/* 1-Click Goal Target Quick Adds */}
                  {availableGoalChips.length > 0 && (
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 5,
                        flexWrap: "wrap",
                        marginTop: 2,
                      }}
                    >
                      <span style={{ fontSize: 10.5, color: "var(--muted)" }}>
                        1-click Goal Mods:
                      </span>
                      {availableGoalChips.map((gt, gIdx) => (
                        <span
                          key={`${gt.group}-${gIdx}`}
                          style={{ display: "inline-flex", gap: 3, alignItems: "center" }}
                        >
                          <button
                            type="button"
                            className="chip"
                            style={{ padding: "2px 7px", fontSize: 10.5 }}
                            onClick={() =>
                              addInitialMod(idx, {
                                group: gt.group,
                                side: gt.side,
                                tier_max: gt.tier_max,
                              })
                            }
                            title={`Add ${formatModGroup(gt.group)} (T${gt.tier_max}) as normal mod`}
                          >
                            + {formatModGroup(gt.group)} T{gt.tier_max}
                          </button>
                          <button
                            type="button"
                            className="chip"
                            style={{
                              padding: "2px 6px",
                              fontSize: 10,
                              borderColor: "rgba(232, 194, 104, 0.42)",
                              color: "var(--fractured)",
                            }}
                            onClick={() =>
                              addInitialMod(idx, {
                                group: gt.group,
                                side: gt.side,
                                tier_max: gt.tier_max,
                                fractured: true,
                              })
                            }
                            title={`Add Fractured T${gt.tier_max} ${formatModGroup(gt.group)} in 1 click`}
                          >
                            + Frac
                          </button>
                        </span>
                      ))}
                    </div>
                  )}

                  {/* Searchable Mod Pool Dropdown for this buy-in */}
                  {isPickerOpen && (
                    <div
                      style={{
                        marginTop: 4,
                        padding: 9,
                        borderRadius: 8,
                        background: "#0d1018",
                        border: "1px solid var(--border-gold)",
                      }}
                    >
                      <div style={{ display: "flex", gap: 6, marginBottom: 7, flexWrap: "wrap" }}>
                        <input
                          type="text"
                          autoFocus
                          placeholder="Search base mod pool (name, group, tag)..."
                          value={pickerSearch}
                          onChange={(e) => setPickerSearch(e.target.value)}
                          style={{ flex: 1, minWidth: 180, padding: "5px 8px", fontSize: 12 }}
                        />
                        {(["all", "prefix", "suffix"] as const).map((s) => (
                          <button
                            key={s}
                            type="button"
                            className={`chip ${pickerSide === s ? "on" : ""}`}
                            style={{ padding: "3px 8px", fontSize: 11, textTransform: "capitalize" }}
                            onClick={() => setPickerSide(s)}
                          >
                            {s}
                          </button>
                        ))}
                      </div>

                      {!baseMods ? (
                        <div style={{ fontSize: 11.5, color: "var(--muted)", padding: 6 }}>
                          Loading mod pool for {spec.base_item}...
                        </div>
                      ) : filteredPool.length === 0 ? (
                        <div style={{ fontSize: 11.5, color: "var(--muted)", padding: 6 }}>
                          No matching mods found.
                        </div>
                      ) : (
                        <div className="mod-picker-list" style={{ maxHeight: 190 }}>
                          {filteredPool.slice(0, 80).map((g) => {
                            const already = buyIn.initial_mods.some(
                              (im) => im.group === g.group && (im.side ?? "prefix") === g.side
                            );
                            return (
                              <div key={`${g.side}-${g.group}`} className="mod-picker-item">
                                <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0, flex: 1 }}>
                                  <span
                                    className={`badge ${g.side === "prefix" ? "badge-prefix" : "badge-suffix"}`}
                                    style={{ flexShrink: 0 }}
                                  >
                                    {g.side === "prefix" ? "P" : "S"}
                                  </span>
                                  <span
                                    title={g.group}
                                    style={{ fontSize: 12, fontWeight: 600, overflowWrap: "anywhere" }}
                                  >
                                    {formatModGroup(g.group)}
                                  </span>
                                  {g.is_desecrated && (
                                    <span className="badge badge-desecrated">Desec</span>
                                  )}
                                </div>
                                <div style={{ display: "flex", gap: 4, flexShrink: 0 }}>
                                  <button
                                    type="button"
                                    className="btn btn-sm"
                                    disabled={already}
                                    style={{ padding: "2px 7px", fontSize: 11 }}
                                    onClick={() =>
                                      addInitialMod(idx, {
                                        group: g.group,
                                        side: g.side,
                                        tier_max: 1,
                                        desecrated: g.is_desecrated,
                                      })
                                    }
                                  >
                                    {already ? "Added" : "+ T1"}
                                  </button>
                                  {!already && (
                                    <button
                                      type="button"
                                      className="btn btn-sm"
                                      style={{
                                        padding: "2px 7px",
                                        fontSize: 11,
                                        borderColor: "rgba(232, 194, 104, 0.45)",
                                        color: "var(--fractured)",
                                      }}
                                      onClick={() =>
                                        addInitialMod(idx, {
                                          group: g.group,
                                          side: g.side,
                                          tier_max: 1,
                                          fractured: true,
                                        })
                                      }
                                    >
                                      + Frac
                                    </button>
                                  )}
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        {/* Modal Footer */}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 10,
            padding: "11px 16px",
            borderTop: "1px solid var(--border)",
            background: "rgba(13, 16, 24, 0.85)",
          }}
        >
          <span style={{ fontSize: 11.5, color: "var(--muted)" }}>
            {draft.length} buy-in {draft.length === 1 ? "base" : "bases"} · MDP solver ranks every starting base by total EV.
          </span>
          <div style={{ display: "flex", gap: 8 }}>
            <button className="btn btn-sm" onClick={onClose}>
              Cancel
            </button>
            <button className="btn btn-primary" onClick={handleApply}>
              <Play size={13} /> Apply &amp; Re-Solve
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
