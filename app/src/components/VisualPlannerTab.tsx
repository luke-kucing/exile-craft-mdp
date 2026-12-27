import { useEffect, useMemo, useState } from "react";
import {
  Play,
  Plus,
  Trash2,
  Search,
  Code2,
  ArrowRight,
  Sliders,
  AlertTriangle,
} from "lucide-react";
import { api, formatMulti, formatShort } from "../api/client";
import type {
  AffixSide,
  BaseItemCatalogEntry,
  BaseModsResponse,
  CraftSpec,
  PresetSummary,
  PriceSnapshot,
  SolveResponse,
} from "../types";
import { RiskChart } from "./RiskChart";

const POE2_METHODS: { id: string; label: string; group: string }[] = [
  { id: "transmute_augment", label: "Transmute / Aug", group: "Magic" },
  { id: "greater_transmute_augment", label: "Greater Trans/Aug", group: "Magic" },
  { id: "perfect_transmute_augment", label: "Perfect Trans/Aug", group: "Magic" },
  { id: "regal", label: "Regal", group: "Magic" },
  { id: "greater_regal", label: "Greater Regal", group: "Magic" },
  { id: "perfect_regal", label: "Perfect Regal", group: "Magic" },
  { id: "alchemy", label: "Alchemy", group: "Rare" },
  { id: "normal_exalt", label: "Exalt", group: "Rare" },
  { id: "greater_exalt", label: "Greater Exalt", group: "Rare" },
  { id: "perfect_exalt", label: "Perfect Exalt", group: "Rare" },
  { id: "normal_chaos", label: "Chaos", group: "Rare" },
  { id: "greater_chaos", label: "Greater Chaos", group: "Rare" },
  { id: "perfect_chaos", label: "Perfect Chaos", group: "Rare" },
  { id: "annul", label: "Annul", group: "Rare" },
  { id: "sinistral_dextral_omens", label: "Sinistral / Dextral", group: "Omens" },
  { id: "greater_exaltation_omen", label: "Greater Exaltation (+2)", group: "Omens" },
  { id: "catalysing_exaltation", label: "Catalysing Exalt (Jewellery)", group: "Omens" },
  { id: "coronation_alchemy_omens", label: "Coronation / Alchemy Omens", group: "Omens" },
  { id: "chaos_whittling", label: "Omen of Whittling", group: "Omens" },
  { id: "fracturing_orb", label: "Fracturing Orb", group: "Special" },
  { id: "desecration", label: "Desecration (Rib/Jaw)", group: "Abyss" },
  { id: "ancient_desecration", label: "Ancient Bone (lvl 40)", group: "Abyss" },
  { id: "omen_of_abyssal_echoes", label: "Abyssal Echoes", group: "Abyss" },
  { id: "omen_of_light", label: "Omen of Light", group: "Abyss" },
  { id: "lich_desecration_omens", label: "Lich Omens (Liege/Sov/Blk)", group: "Abyss" },
  { id: "essence_of_the_abyss", label: "Essence of the Abyss", group: "Abyss" },
  { id: "essence_of_the_breach", label: "Essence of the Breach", group: "Essence" },
  { id: "forgemark", label: "Forgemark (≤64)", group: "1.0.0" },
  { id: "greater_forgemark", label: "Greater Forgemark", group: "1.0.0" },
  { id: "perfect_forgemark", label: "Perfect Forgemark", group: "1.0.0" },
  { id: "upgrading_forgemark", label: "Sanguar Upgrade (+1T)", group: "1.0.0c" },
  { id: "bloodvial_reforge", label: "Bloodvial Reforge", group: "1.0.0" },
  { id: "resistance_flux", label: "Resistance Flux", group: "1.0.0" },
  { id: "essence", label: "Essences", group: "Essence" },
  { id: "crystallisation_omens", label: "Crystallisation Omens", group: "Essence" },
  { id: "restart_from_base", label: "Restart from Base", group: "Control" },
];

const TABLET_LEGAL_METHODS = new Set([
  "transmute_augment",
  "regal",
  "alchemy",
  "normal_exalt",
  "normal_chaos",
  "annul",
  "sinistral_dextral_omens",
  "restart_from_base",
]);

interface Props {
  presets: PresetSummary[];
  bases: BaseItemCatalogEntry[];
  prices: PriceSnapshot | null;
  openRequest?: { presetId: string; nonce: number } | null;
  onSelectPreset?: (id: string) => void;
  onSendToCompanion: (title: string, spec: CraftSpec, repoeDir?: string) => void;
}

export function VisualPlannerTab({
  presets,
  bases,
  prices,
  openRequest,
  onSelectPreset,
  onSendToCompanion,
}: Props) {
  const [selectedPresetId, setSelectedPresetId] = useState<string>("");
  const [spec, setSpec] = useState<CraftSpec | null>(null);
  const [repoeDir, setRepoeDir] = useState<string | undefined>(undefined);
  const [craftTitle, setCraftTitle] = useState("Custom PoE2 Craft");
  const [baseMods, setBaseMods] = useState<BaseModsResponse | null>(null);
  const [baseCategory, setBaseCategory] = useState<"all" | "tablets" | "jewels" | "gear">("all");
  const [baseSearch, setBaseSearch] = useState("");
  const [modSearch, setModSearch] = useState("");
  const [modFilter, setModFilter] = useState<"all" | "prefix" | "suffix" | "desecrated" | "bloodforged">("all");
  const [budget, setBudget] = useState<string>("20");
  const [targetSellPrice, setTargetSellPrice] = useState<string>("");
  const [maxStates, setMaxStates] = useState<string>("8000");

  const [solution, setSolution] = useState<SolveResponse | null>(null);
  const [solving, setSolving] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [showToml, setShowToml] = useState(false);
  const [tomlText, setTomlText] = useState("");

  // Load initial preset once when presets arrive
  useEffect(() => {
    if (presets.length === 0 || spec !== null) return;
    const chosen =
      (openRequest && presets.find((p) => p.id === openRequest.presetId)) ||
      presets.find((p) => p.id.includes("gloves_haunted")) ||
      presets[0];
    if (chosen) {
      setSelectedPresetId(chosen.id);
      setSpec(structuredClone(chosen.spec));
      setRepoeDir(chosen.repoe_dir);
      setCraftTitle(chosen.title);
      setBudget(chosen.spec.risk?.budget ? String(chosen.spec.risk.budget) : "20");
      setMaxStates(chosen.spec.risk?.max_states ? String(Math.min(chosen.spec.risk.max_states, 10000)) : "8000");
    }
  }, [presets]);

  // Only swap Planner's active spec when explicitly requested via "Full Plan / Edit" or "Open in Planner"
  useEffect(() => {
    if (!openRequest || presets.length === 0) return;
    const chosen = presets.find((p) => p.id === openRequest.presetId);
    if (chosen) {
      setSelectedPresetId(chosen.id);
      setSpec(structuredClone(chosen.spec));
      setRepoeDir(chosen.repoe_dir);
      setCraftTitle(chosen.title);
      setBudget(chosen.spec.risk?.budget ? String(chosen.spec.risk.budget) : "20");
      setMaxStates(chosen.spec.risk?.max_states ? String(Math.min(chosen.spec.risk.max_states, 10000)) : "8000");
      setSolution(null);
      setError(null);
    }
  }, [openRequest?.nonce]);

  // Reload RePoE mod pool whenever base_item or ilvl changes
  useEffect(() => {
    if (!spec) return;
    let cancelled = false;
    api
      .inspectBaseMods(spec.base_item, spec.ilvl, repoeDir)
      .then((res) => {
        if (!cancelled) setBaseMods(res);
      })
      .catch((e) => {
        if (!cancelled) setError(String(e));
      });
    return () => {
      cancelled = true;
    };
  }, [spec?.base_item, spec?.ilvl, repoeDir]);

  const filteredBases = useMemo(() => {
    const q = baseSearch.trim().toLowerCase();
    return bases.filter((b) => {
      const isTablet = b.item_class === "TowerAugmentation" || b.tags.includes("tower_augment");
      const isJewel = b.item_class === "Jewel" || b.item_class === "AbyssJewel" || b.tags.includes("jewel");
      if (baseCategory === "tablets" && !isTablet) return false;
      if (baseCategory === "jewels" && !isJewel) return false;
      if (baseCategory === "gear" && (isTablet || isJewel)) return false;
      if (q && !b.name.toLowerCase().includes(q) && !b.item_class.toLowerCase().includes(q)) {
        return false;
      }
      return true;
    });
  }, [bases, baseCategory, baseSearch]);

  const isTabletBase = useMemo(() => {
    if (!spec) return false;
    const found = bases.find((b) => b.name === spec.base_item);
    return (
      spec.base_item.toLowerCase().includes("tablet") ||
      found?.item_class === "TowerAugmentation" ||
      !!found?.tags.includes("tower_augment")
    );
  }, [spec?.base_item, bases]);

  const visibleMethods = useMemo(
    () => (isTabletBase ? POE2_METHODS.filter((m) => TABLET_LEGAL_METHODS.has(m.id)) : POE2_METHODS),
    [isTabletBase]
  );

  const filteredGroups = useMemo(() => {
    if (!baseMods) return [];
    const q = modSearch.trim().toLowerCase();
    return baseMods.groups.filter((g) => {
      if (modFilter === "prefix" && g.side !== "prefix") return false;
      if (modFilter === "suffix" && g.side !== "suffix") return false;
      if (modFilter === "desecrated" && !g.is_desecrated) return false;
      if (modFilter === "bloodforged" && !g.is_bloodforged) return false;
      if (!q) return true;
      return (
        g.group.toLowerCase().includes(q) ||
        g.tags.some((t) => t.toLowerCase().includes(q)) ||
        g.tiers.some((t) => t.name.toLowerCase().includes(q))
      );
    });
  }, [baseMods, modSearch, modFilter]);

  if (!spec) {
    return <div className="card">Loading presets and RePoE catalog...</div>;
  }

  const loadPreset = (presetId: string) => {
    const p = presets.find((x) => x.id === presetId);
    if (!p) return;
    setSelectedPresetId(p.id);
    onSelectPreset?.(p.id);
    setSpec(structuredClone(p.spec));
    setRepoeDir(p.repoe_dir);
    setCraftTitle(p.title);
    setBudget(p.spec.risk?.budget ? String(p.spec.risk.budget) : "20");
    setMaxStates(p.spec.risk?.max_states ? String(Math.min(p.spec.risk.max_states, 10000)) : "8000");
    setSolution(null);
    setError(null);
  };

  const handleBaseChange = (baseName: string) => {
    const found = bases.find((b) => b.name === baseName);
    const nextIsTablet =
      baseName.toLowerCase().includes("tablet") ||
      found?.item_class === "TowerAugmentation" ||
      !!found?.tags.includes("tower_augment");
    setSelectedPresetId("");
    setRepoeDir(found?.repoe_dir);
    setSpec({
      ...spec,
      base_item: baseName,
      enabled_methods: nextIsTablet ? Array.from(TABLET_LEGAL_METHODS) : spec.enabled_methods,
      essences: nextIsTablet ? [] : spec.essences,
      goal: { ...spec.goal, all_of: [] },
      buy_in_bases: [
        {
          name: `Clean Normal ${baseName}`,
          cost: nextIsTablet ? 0.05 : 0.1,
          rarity: "normal",
          initial_mods: [],
        },
      ],
    });
    setCraftTitle(`Custom ${baseName}`);
    setSolution(null);
  };

  const addTarget = (group: string, side: AffixSide) => {
    if (spec.goal.all_of.some((t) => t.group === group && t.side === side)) return;
    setSpec({
      ...spec,
      goal: {
        ...spec.goal,
        all_of: [...spec.goal.all_of, { group, side, tier_max: 1 }],
      },
    });
  };

  const removeTarget = (idx: number) => {
    setSpec({
      ...spec,
      goal: {
        ...spec.goal,
        all_of: spec.goal.all_of.filter((_, i) => i !== idx),
      },
    });
  };

  const updateTargetTier = (idx: number, tierMax: number) => {
    const next = [...spec.goal.all_of];
    next[idx] = { ...next[idx], tier_max: tierMax };
    setSpec({ ...spec, goal: { ...spec.goal, all_of: next } });
  };

  const toggleMethod = (id: string) => {
    const has = spec.enabled_methods.includes(id);
    setSpec({
      ...spec,
      enabled_methods: has
        ? spec.enabled_methods.filter((m) => m !== id)
        : [...spec.enabled_methods, id],
    });
  };

  const toggleEssence = (name: string) => {
    const has = spec.essences.includes(name);
    setSpec({
      ...spec,
      essences: has ? spec.essences.filter((e) => e !== name) : [...spec.essences, name],
    });
  };

  const handleSolve = async () => {
    setSolving(true);
    setError(null);
    try {
      const bNum = parseFloat(budget);
      const capNum = parseInt(maxStates, 10);
      const resp = await api.solveCraft({
        spec,
        repoe_dir: repoeDir,
        budget: Number.isFinite(bNum) && bNum > 0 ? bNum : undefined,
        max_policy_rows: 24,
        include_analytics: true,
        max_states_override: Number.isFinite(capNum) && capNum >= 1000 ? capNum : undefined,
      });
      setSolution(resp);
      setTargetSellPrice((prev) =>
        prev && Number(prev) > 0 ? prev : (resp.optimal_total_ev * 1.25).toFixed(1)
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSolving(false);
    }
  };

  const openToml = async () => {
    try {
      const t = await api.specToToml(spec);
      setTomlText(t);
      setShowToml(true);
    } catch (e) {
      setError(String(e));
    }
  };

  const applyToml = async () => {
    try {
      const parsed = await api.specFromToml(tomlText);
      setSpec(parsed);
      setShowToml(false);
      setError(null);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="grid-planner">
      {/* Left Builder Column */}
      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="card card-gold">
          <div className="card-header">
            <h3 className="card-title">
              <Sliders size={15} color="var(--gold)" /> Craft Builder
            </h3>
            <div style={{ display: "flex", gap: 6 }}>
              <button
                className="btn btn-sm btn-primary"
                disabled={solving || spec.goal.all_of.length === 0}
                onClick={handleSolve}
                title="Solve full buy-in comparison, cost distribution, and step-by-step playbook"
              >
                <Play size={12} /> {solving ? "Solving..." : "Solve"}
              </button>
              <button className="btn btn-sm" onClick={openToml}>
                <Code2 size={13} /> TOML
              </button>
              <button
                className="btn btn-sm"
                onClick={() => onSendToCompanion(craftTitle, spec, repoeDir)}
                title="Use this exact craft spec in the Live Ctrl+C Companion"
              >
                Companion <ArrowRight size={12} />
              </button>
            </div>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
            <label style={{ fontSize: 11.5, color: "var(--muted)" }}>Load Preset</label>
            <select value={selectedPresetId} onChange={(e) => loadPreset(e.target.value)}>
              <option value="" disabled>
                Custom / choose a preset craft...
              </option>
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  [{p.game.toUpperCase()}] {p.title}
                </option>
              ))}
            </select>

            <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6, marginTop: 2 }}>
              <div style={{ display: "flex", gap: 4 }}>
                {(["all", "tablets", "gear", "jewels"] as const).map((cat) => (
                  <button
                    key={cat}
                    className={`chip ${baseCategory === cat ? "on" : ""}`}
                    style={{ padding: "2px 7px", fontSize: 10.5, textTransform: "capitalize" }}
                    onClick={() => {
                      setBaseCategory(cat);
                      if (cat === "tablets") {
                        const firstTab = bases.find(
                          (b) => b.item_class === "TowerAugmentation" || b.tags.includes("tower_augment")
                        );
                        if (firstTab && !isTabletBase) handleBaseChange(firstTab.name);
                      }
                    }}
                  >
                    {cat === "tablets" ? "Tablets (2P/2S)" : cat}
                  </button>
                ))}
              </div>
              <input
                type="text"
                placeholder="Filter bases..."
                value={baseSearch}
                onChange={(e) => setBaseSearch(e.target.value)}
                style={{ width: 135, padding: "3px 7px", fontSize: 11.5 }}
              />
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 86px 90px", gap: 8 }}>
              <div>
                <label style={{ fontSize: 11, color: "var(--muted)" }}>
                  Base Item ({filteredBases.length})
                </label>
                <select
                  style={{ width: "100%", marginTop: 2 }}
                  value={spec.base_item}
                  onChange={(e) => handleBaseChange(e.target.value)}
                >
                  {!filteredBases.slice(0, 400).some((b) => b.name === spec.base_item) && (
                    <option value={spec.base_item}>{spec.base_item}</option>
                  )}
                  {filteredBases.slice(0, 400).map((b) => (
                    <option key={b.name} value={b.name}>
                      {b.name} ({b.item_class})
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label style={{ fontSize: 11, color: "var(--muted)" }}>ilvl</label>
                <input
                  type="number"
                  min={1}
                  max={100}
                  style={{ width: "100%", marginTop: 2 }}
                  value={spec.ilvl}
                  onChange={(e) => setSpec({ ...spec, ilvl: Number(e.target.value) || 82 })}
                />
              </div>
              <div>
                <label style={{ fontSize: 11, color: "var(--muted)" }}>Budget (d)</label>
                <input
                  type="number"
                  step="0.5"
                  style={{ width: "100%", marginTop: 2 }}
                  value={budget}
                  onChange={(e) => setBudget(e.target.value)}
                />
              </div>
            </div>
          </div>
        </div>

        {/* Active Target Clauses */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">Goal Targets ({spec.goal.all_of.length})</h3>
            <span style={{ fontSize: 11, color: "var(--muted)" }}>All required</span>
          </div>
          {spec.goal.all_of.length === 0 ? (
            <div style={{ fontSize: 12, color: "var(--muted)" }}>
              Pick target mods from the RePoE Mod Pool below.
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
              {spec.goal.all_of.map((t, idx) => (
                <div
                  key={`${t.group}-${idx}`}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                    padding: "6px 8px",
                    background: "var(--bg-card)",
                    borderRadius: 7,
                    border: "1px solid var(--border)",
                  }}
                >
                  <div style={{ display: "flex", alignItems: "center", gap: 6, minWidth: 0, flex: 1 }}>
                    <span
                      className={`badge ${t.side === "suffix" ? "badge-suffix" : "badge-prefix"}`}
                      style={{ flexShrink: 0 }}
                    >
                      {t.side === "suffix" ? "S" : "P"}
                    </span>
                    <span
                      title={t.group}
                      style={{
                        fontWeight: 600,
                        fontSize: 12.5,
                        minWidth: 0,
                        overflowWrap: "anywhere",
                        wordBreak: "break-word",
                      }}
                    >
                      {t.group}
                    </span>
                  </div>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, flexShrink: 0 }}>
                    <select
                      value={t.tier_max}
                      onChange={(e) => updateTargetTier(idx, Number(e.target.value))}
                      style={{ padding: "3px 6px", fontSize: 12 }}
                    >
                      {[1, 2, 3, 4, 5, 6].map((tier) => (
                        <option key={tier} value={tier}>
                          ≤ T{tier}
                        </option>
                      ))}
                    </select>
                    <button
                      className="btn btn-sm btn-danger"
                      onClick={() => removeTarget(idx)}
                      title="Remove target"
                    >
                      <Trash2 size={12} />
                    </button>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* RePoE Mod Pool Browser */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              <Search size={14} color="var(--gold)" /> RePoE Mod Pool ({filteredGroups.length})
            </h3>
            <div style={{ display: "flex", gap: 4 }}>
              {(["all", "prefix", "suffix", "desecrated", "bloodforged"] as const).map((f) => (
                <button
                  key={f}
                  className={`chip ${modFilter === f ? "on" : ""}`}
                  style={{ padding: "2px 6px", fontSize: 10.5 }}
                  onClick={() => setModFilter(f)}
                >
                  {f}
                </button>
              ))}
            </div>
          </div>

          <input
            type="text"
            placeholder="Search mod group, name, or tag..."
            value={modSearch}
            onChange={(e) => setModSearch(e.target.value)}
            style={{ width: "100%", marginBottom: 8 }}
          />

          <div className="mod-picker-list">
            {filteredGroups.map((g) => (
              <div key={`${g.side}-${g.group}`} className="mod-picker-item">
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap", minWidth: 0 }}>
                    <span
                      className={`badge ${g.side === "prefix" ? "badge-prefix" : "badge-suffix"}`}
                      style={{ flexShrink: 0 }}
                    >
                      {g.side === "prefix" ? "P" : "S"}
                    </span>
                    <span
                      title={g.group}
                      style={{
                        fontWeight: 600,
                        fontSize: 12,
                        minWidth: 0,
                        overflowWrap: "anywhere",
                        wordBreak: "break-word",
                      }}
                    >
                      {g.group}
                    </span>
                    {g.is_desecrated && <span className="badge badge-desecrated">Desecrated</span>}
                    {g.is_bloodforged && <span className="badge badge-bloodforged">Bloodforged</span>}
                  </div>
                  <div style={{ fontSize: 11, color: "var(--muted)", marginTop: 2 }}>
                    {g.tiers.length} tier(s) · T1 req {g.tiers[0]?.required_level ?? 0} · w={g.total_weight}
                  </div>
                </div>
                <button
                  className="btn btn-sm"
                  style={{ flexShrink: 0 }}
                  onClick={() => addTarget(g.group, g.side)}
                  title="Add as required goal mod"
                >
                  <Plus size={12} /> Add
                </button>
              </div>
            ))}
          </div>
        </div>

        {/* Methods & Buy-in Bases */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              Enabled Crafting Methods{" "}
              {isTabletBase && <span className="badge badge-crafted" style={{ marginLeft: 4 }}>2P / 2S Tablet</span>}
            </h3>
            <span style={{ fontSize: 11, color: "var(--muted)" }}>
              {spec.enabled_methods.length} active
            </span>
          </div>
          <div className="chip-grid">
            {visibleMethods.map((m) => (
              <button
                key={m.id}
                className={`chip ${spec.enabled_methods.includes(m.id) ? "on" : ""}`}
                onClick={() => toggleMethod(m.id)}
              >
                {m.label}
              </button>
            ))}
          </div>

          {!isTabletBase && baseMods && baseMods.essences.length > 0 && (
            <div style={{ marginTop: 12 }}>
              <div style={{ fontSize: 12, fontWeight: 600, marginBottom: 6 }}>
                Essences ({spec.essences.length} selected)
              </div>
              <div className="chip-grid">
                {baseMods.essences.slice(0, 14).map((ess) => (
                  <button
                    key={ess}
                    className={`chip ${spec.essences.includes(ess) ? "on" : ""}`}
                    onClick={() => toggleEssence(ess)}
                  >
                    {ess}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div style={{ marginTop: 14, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span style={{ fontSize: 11.5, color: "var(--muted)" }}>State Cap:</span>
              <input
                type="number"
                style={{ width: 88, padding: "4px 7px", fontSize: 12 }}
                value={maxStates}
                onChange={(e) => setMaxStates(e.target.value)}
              />
            </div>
            <button
              className="btn btn-primary"
              disabled={solving || spec.goal.all_of.length === 0}
              onClick={handleSolve}
            >
              <Play size={14} />
              {solving ? "Solving MDP..." : "Solve Optimal Policy"}
            </button>
          </div>
        </div>
      </div>

      {/* Right Results Column */}
      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        {error && <div className="err-box">{error}</div>}

        {showToml && (
          <div className="card card-gold">
            <div className="card-header">
              <h3 className="card-title">CraftSpec TOML</h3>
              <div style={{ display: "flex", gap: 6 }}>
                <button className="btn btn-sm btn-primary" onClick={applyToml}>
                  Apply TOML
                </button>
                <button className="btn btn-sm" onClick={() => setShowToml(false)}>
                  Close
                </button>
              </div>
            </div>
            <textarea
              className="code-area"
              rows={16}
              value={tomlText}
              onChange={(e) => setTomlText(e.target.value)}
            />
          </div>
        )}

        {!solution ? (
          <div className="card" style={{ padding: 40, textAlign: "center", color: "var(--muted)" }}>
            <div style={{ fontSize: 15, fontWeight: 600, color: "var(--text)", marginBottom: 6 }}>
              Visual MDP Craft Planner
            </div>
            <div>
              Configure your base, pick target mods from the RePoE catalog, toggle PoE2 1.0.0
              crafting mechanics, and click <strong>Solve Optimal Policy</strong> to compute exact
              EV, buy-in comparison, currency shopping list, and step-by-step playbook.
            </div>
          </div>
        ) : (
          <>
            {solution.warnings.length > 0 && (
              <div className="warn-box">
                <div style={{ display: "flex", alignItems: "center", gap: 6, fontWeight: 700 }}>
                  <AlertTriangle size={14} /> Price Warnings
                </div>
                {solution.warnings.map((w, i) => (
                  <div key={i}>• {w}</div>
                ))}
              </div>
            )}

            <div className="kpi-row" style={{ marginBottom: 0 }}>
              <div className="kpi" style={{ borderColor: "var(--border-gold)" }}>
                <div className="kpi-label">Optimal Total EV</div>
                <div className="kpi-value num">{formatShort(solution.optimal_total_ev, prices)}</div>
                <div className="kpi-sub num">{formatMulti(solution.optimal_total_ev, prices)}</div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Best Starting Base</div>
                <div className="kpi-value" style={{ fontSize: 14.5, color: "var(--text)" }}>
                  {solution.optimal_entry}
                </div>
                <div className="kpi-sub num">
                  Buy {solution.optimal_buy_cost.toFixed(2)}d + Craft{" "}
                  {solution.optimal_craft_ev.toFixed(2)}d
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Median / p90</div>
                <div className="kpi-value num" style={{ fontSize: 16 }}>
                  {formatShort(solution.optimal_buy_cost + solution.risk_neutral.p50, prices)} /{" "}
                  {formatShort(solution.optimal_buy_cost + solution.risk_neutral.p90, prices)}
                </div>
                <div className="kpi-sub num">
                  Avg {solution.expected_steps?.toFixed(1) ?? solution.risk_neutral.avg_steps.toFixed(1)}{" "}
                  steps · {solution.risk_neutral.avg_resets.toFixed(2)} resets
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Solve Time</div>
                <div className="kpi-value num" style={{ color: "var(--good)" }}>
                  {solution.solve_ms.toFixed(0)} ms
                </div>
                <div className="kpi-sub">{solution.goal}</div>
              </div>
            </div>

            {/* Buy-in Comparison */}
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Buy-In Entry Comparison</h3>
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Starting Base</th>
                    <th>Buy Cost</th>
                    <th>Craft EV</th>
                    <th>Total EV</th>
                    <th>States</th>
                    <th>First Action</th>
                  </tr>
                </thead>
                <tbody>
                  {solution.entries.map((e, i) => (
                    <tr key={e.name} className={i === 0 ? "best-row" : ""}>
                      <td style={{ fontWeight: i === 0 ? 700 : 500 }}>{e.name}</td>
                      <td className="num">{e.buy_cost.toFixed(2)}d</td>
                      <td className="num">{e.craft_ev.toFixed(2)}d</td>
                      <td className="num" style={{ color: i === 0 ? "var(--gold-bright)" : "var(--text)" }}>
                        {formatMulti(e.total_ev, prices)}
                      </td>
                      <td className="num" style={{ color: "var(--muted)" }}>
                        {e.states.toLocaleString()}
                      </td>
                      <td>{e.first_action}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Completed-Side Flip & Undervalued Buy-In Arbitrage (#3) */}
            {(solution.side_analysis || solution.flip_opportunities.length > 0) && (
              <div className="card card-gold">
                <div className="card-header">
                  <h3 className="card-title">Completed-Side Flip & Undervalued Buy-In Arbitrage</h3>
                  <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                    <span style={{ fontSize: 11.5, color: "var(--muted)" }}>Target Sell (d):</span>
                    <input
                      type="number"
                      step="0.5"
                      style={{ width: 76, padding: "3px 7px", fontSize: 12 }}
                      value={targetSellPrice}
                      onChange={(e) => setTargetSellPrice(e.target.value)}
                    />
                  </div>
                </div>

                {solution.side_analysis && (
                  <div
                    style={{
                      padding: "8px 10px",
                      borderRadius: 7,
                      background: "rgba(212, 168, 83, 0.09)",
                      border: "1px solid var(--border-gold)",
                      marginBottom: 10,
                      fontSize: 12,
                    }}
                  >
                    <div style={{ fontWeight: 700, color: "var(--gold-bright)" }}>
                      {solution.side_analysis.recommended_buy_side}
                    </div>
                    <div style={{ color: "var(--text)", marginTop: 2 }}>
                      {solution.side_analysis.summary}
                    </div>
                    <div style={{ color: "var(--muted)", marginTop: 3, fontSize: 11.5 }} className="num">
                      Finish Prefixes EV: <strong>{formatShort(solution.side_analysis.finish_prefixes_ev, prices)}</strong> ·
                      Finish Suffixes EV: <strong>{formatShort(solution.side_analysis.finish_suffixes_ev, prices)}</strong>
                    </div>
                  </div>
                )}

                {solution.flip_opportunities.length > 0 && (
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Partial Trade2 Base State</th>
                        <th>Rem. Craft EV</th>
                        <th>Beats Scratch Below</th>
                        <th>Max Buy @ Sell Price</th>
                        <th>Best Next Click</th>
                      </tr>
                    </thead>
                    <tbody>
                      {solution.flip_opportunities.slice(0, 8).map((f, idx) => {
                        const sellNum = parseFloat(targetSellPrice);
                        const maxPayAtSell = Number.isFinite(sellNum)
                          ? sellNum - f.remaining_craft_ev
                          : NaN;
                        return (
                          <tr key={`${f.state_label}-${idx}`}>
                            <td className="num" style={{ fontSize: 11.5 }}>
                              {f.has_fractured_target && (
                                <span className="badge badge-fractured" style={{ marginRight: 5 }}>
                                  Frac
                                </span>
                              )}
                              {f.state_label}
                            </td>
                            <td className="num">{formatShort(f.remaining_craft_ev, prices)}</td>
                            <td className="num" style={{ color: "var(--gold-bright)" }}>
                              &lt; {formatShort(f.max_buy_price_at_breakeven, prices)}
                            </td>
                            <td
                              className="num"
                              style={{
                                fontWeight: 600,
                                color:
                                  Number.isFinite(maxPayAtSell) && maxPayAtSell > 0
                                    ? "var(--good)"
                                    : "var(--bad)",
                              }}
                            >
                              {Number.isFinite(maxPayAtSell)
                                ? maxPayAtSell > 0
                                  ? `≤ ${formatShort(maxPayAtSell, prices)}`
                                  : "Unprofitable"
                                : "—"}
                            </td>
                            <td style={{ fontSize: 12 }}>{f.best_first_action}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                )}
              </div>
            )}

            {/* Risk Distribution + Shopping List */}
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Cost Distribution & Shopping List</h3>
              </div>
              <RiskChart
                buyCost={solution.optimal_buy_cost}
                riskNeutral={solution.risk_neutral}
                riskAverse={solution.risk_averse}
                budgetSafe={solution.budget_safe}
                budget={solution.budget}
                budgetDpProb={solution.budget_dp_survival_prob}
                shoppingList={solution.shopping_list}
                milestones={solution.cost_by_milestone}
                prices={prices}
              />
            </div>

            {/* Policy Playbook */}
            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Optimal Policy Playbook</h3>
                <span style={{ fontSize: 11.5, color: "var(--muted)" }}>
                  Top {solution.playbook.length} reachable milestone states
                </span>
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Hits</th>
                    <th>State</th>
                    <th>Rem. EV</th>
                    <th>Optimal Action</th>
                    <th>Notes</th>
                  </tr>
                </thead>
                <tbody>
                  {solution.playbook.map((row, idx) => (
                    <tr key={idx}>
                      <td className="num">{row.milestone_hits}</td>
                      <td className="num" style={{ fontSize: 11.5 }}>{row.state_label}</td>
                      <td className="num" style={{ color: "var(--gold-bright)" }}>
                        {formatShort(row.remaining_ev, prices)}
                      </td>
                      <td style={{ fontWeight: 600 }}>{row.action_name}</td>
                      <td style={{ color: "var(--muted)", fontSize: 12 }}>{row.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </div>
    </div>
  );
}
