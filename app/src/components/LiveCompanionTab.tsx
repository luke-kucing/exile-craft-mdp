import { useEffect, useState } from "react";
import { Clipboard, Play, Sparkles, Radio, AlertTriangle, Sliders, FilePlus2 } from "lucide-react";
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
21% increased Attack Speed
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

const SAMPLE_AMULET = `Item Class: Amulets
Rarity: Rare
Solstice Pendant
Solar Amulet
--------
Item Level: 82
--------
+48 to Spirit
+3 to Level of all Spell Skills
+115 to maximum Life
+38% to Fire Resistance`;

const SAMPLE_WAND = `Item Class: Wands
Rarity: Rare
Tempest Spire
Siphoning Wand
--------
Item Level: 82
--------
+3 to Level of all Lightning Spell Skills
88% increased Spell Damage
16% increased Cast Speed
+31 to Intelligence`;

const SAMPLE_BREACH_RING = `Item Class: Rings
Rarity: Rare
Rift Band
Breach Ring
--------
Item Level: 82
--------
+118 to maximum Mana
14% increased Cast Speed
+36% to Fire Resistance`;

const SAMPLE_AMETHYST_RING = `Item Class: Rings
Rarity: Rare
Dusk Loop
Amethyst Ring
--------
Item Level: 84
--------
+72 to maximum Life
+42% to Fire Resistance
+38% to Cold Resistance`;

const SAMPLE_BREACH_TABLET = `Item Class: TowerAugmentation
Rarity: Rare
Wraeclast Decree
Breach Tablet
--------
Uses Remaining: 10
Item Level: 82
--------
Adds a Breach to a Map (implicit)
--------
10% increased Rarity of Items found in your Maps
6% increased Pack Size
12% increased Breach Monster Density`;

const SAMPLE_DELIRIUM_TABLET = `Item Class: TowerAugmentation
Rarity: Rare
Shattered Decree
Delirium Tablet
--------
Uses Remaining: 10
Item Level: 82
--------
Adds a Mirror of Delirium to a Map (implicit)
--------
6% increased Pack Size
24% increased Simulacrum Splinter stack size`;

const SAMPLE_RITUAL_TABLET = `Item Class: TowerAugmentation
Rarity: Rare
Crimson Decree
Ritual Tablet
--------
Uses Remaining: 10
Item Level: 82
--------
Adds Ritual Altars to a Map (implicit)
--------
10% increased Rarity of Items found in your Maps
Reroll Favours at Ritual Altars 2 additional times`;

const SAMPLE_ABYSS_TABLET = `Item Class: TowerAugmentation
Rarity: Rare
Chasm Decree
Abyss Tablet
--------
Uses Remaining: 10
Item Level: 82
--------
Adds an Abyss to a Map (implicit)
--------
6% increased Pack Size
Area contains 1 additional Abyss`;

function formatBuyInModAsGameLine(
  group: string,
  tierMax: number,
  tags: string
): string {
  const isT1 = tierMax <= 1;
  switch (group) {
    case "BloodforgedHaunted":
      return `Haunted by Tormented Spirits${tags}`;
    case "FireResistance":
      return `+${isT1 ? 42 : 28}% to Fire Resistance${tags}`;
    case "ColdResistance":
      return `+${isT1 ? 42 : 28}% to Cold Resistance${tags}`;
    case "LightningResistance":
      return `+${isT1 ? 42 : 28}% to Lightning Resistance${tags}`;
    case "ChaosResistance":
      return `+${isT1 ? 26 : 16}% to Chaos Resistance${tags}`;
    case "IncreasedLife":
      return `+${isT1 ? 90 : 55} to maximum Life${tags}`;
    case "IncreasedMana":
      return `+${isT1 ? 82 : 45} to maximum Mana${tags}`;
    case "DefencesPercent":
      return `${isT1 ? 92 : 60}% increased Energy Shield${tags}`;
    case "BaseLocalDefences":
      return `+${isT1 ? 52 : 30} to maximum Energy Shield${tags}`;
    case "LocalPhysicalDamagePercent":
      return `${isT1 ? 165 : 140}% increased Physical Damage${tags}`;
    case "LocalAddedPhysicalDamage":
      return `Adds ${isT1 ? 35 : 24} to ${isT1 ? 65 : 44} Physical Damage${tags}`;
    case "PhysicalDamage":
      return `Adds ${isT1 ? 18 : 12} to ${isT1 ? 32 : 22} Physical Damage${tags}`;
    case "IncreasedAttackSpeed":
      return `${isT1 ? 15 : 10}% increased Attack Speed${tags}`;
    case "CastSpeed":
      return `${isT1 ? 22 : 16}% increased Cast Speed${tags}`;
    case "ItemFoundRarityIncrease":
    case "ItemFoundRarityIncreasePrefix":
      return `${isT1 ? 22 : 14}% increased Rarity of Items found${tags}`;
    case "LightningSpellLevel":
      return `+${isT1 ? 5 : 4} to Level of all Lightning Spell Skills${tags}`;
    case "SpellSkillLevel":
      return `+${isT1 ? 3 : 2} to Level of all Spell Skills${tags}`;
    case "TrapSkillLevel":
      return `+${isT1 ? 4 : 3} to Level of all Trap Skills${tags}`;
    case "IgniteMagnitude":
      return `${isT1 ? 42 : 28}% increased Ignite Magnitude${tags}`;
    case "AilmentMagnitude":
      return `${isT1 ? 29 : 22}% increased Magnitude of Ailments you inflict${tags}`;
    case "IncreasedAccuracy":
      return `+${isT1 ? 280 : 120} to Accuracy Rating${tags}`;
    case "Intelligence":
      return `+${isT1 ? 30 : 18} to Intelligence${tags}`;
    case "Dexterity":
      return `+${isT1 ? 30 : 18} to Dexterity${tags}`;
    case "Strength":
      return `+${isT1 ? 30 : 18} to Strength${tags}`;
    default:
      return `${group}T${tierMax}${tags}`;
  }
}

function cleanBaseForSpec(spec: CraftSpec): string {
  const cleanName = spec.base_item.split("(")[0].trim();
  const hasNormalPipeline =
    spec.enabled_methods.includes("transmute_augment") ||
    spec.enabled_methods.includes("greater_transmute_augment") ||
    spec.enabled_methods.includes("perfect_transmute_augment") ||
    spec.enabled_methods.includes("alchemy");
  if (hasNormalPipeline) {
    return `Rarity: Normal\n${cleanName}\n--------\nItem Level: ${spec.ilvl}`;
  }
  const starter = spec.buy_in_bases[0];
  if (starter && starter.initial_mods.length > 0) {
    const rarityLabel =
      starter.rarity === "magic" ? "Magic" : starter.rarity === "normal" ? "Normal" : "Rare";
    const lines = starter.initial_mods.map((m) => {
      const tags = [
        m.fractured ? " (fractured)" : "",
        m.desecrated ? " (desecrated)" : "",
        m.crafted ? " (crafted)" : "",
      ].join("");
      return formatBuyInModAsGameLine(m.group, m.tier_max, tags);
    });
    return `Rarity: ${rarityLabel}\n${cleanName}\n--------\nItem Level: ${spec.ilvl}\n--------\n${lines.join("\n")}`;
  }
  return `Rarity: Normal\n${cleanName}\n--------\nItem Level: ${spec.ilvl}`;
}

function sampleForSpec(spec: CraftSpec): string {
  const b = spec.base_item.toLowerCase();
  if (b.includes("glove")) return SAMPLE_GLOVES;
  if (b.includes("trap")) return SAMPLE_TRAP;
  if (b.includes("bow")) return SAMPLE_BOW;
  if (b.includes("robe") || b.includes("garb") || b.includes("raiment")) return SAMPLE_CHEST;
  if (b.includes("solar amulet")) return SAMPLE_AMULET;
  if (b.includes("wand")) return SAMPLE_WAND;
  if (b.includes("breach ring")) return SAMPLE_BREACH_RING;
  if (b.includes("amethyst ring")) return SAMPLE_AMETHYST_RING;
  if (b.includes("breach tablet")) return SAMPLE_BREACH_TABLET;
  if (b.includes("delirium tablet")) return SAMPLE_DELIRIUM_TABLET;
  if (b.includes("ritual tablet")) return SAMPLE_RITUAL_TABLET;
  if (b.includes("abyss tablet")) return SAMPLE_ABYSS_TABLET;
  return cleanBaseForSpec(spec);
}

function itemMatchesSpecBase(text: string, baseItem: string): boolean {
  const core = baseItem.split("(")[0].trim().toLowerCase();
  if (!core) return true;
  return text.toLowerCase().includes(core);
}

interface Props {
  presets: PresetSummary[];
  activePresetId: string;
  onSelectPreset: (id: string) => void;
  onOpenInPlanner: (presetId: string) => void;
  customSpec?: { title: string; spec: CraftSpec; repoe_dir?: string; nonce?: number } | null;
  prices: PriceSnapshot | null;
  clipboardWatch: boolean;
  onToggleClipboardWatch: (enabled: boolean) => void;
}

export function LiveCompanionTab({
  presets,
  activePresetId,
  onSelectPreset,
  onOpenInPlanner,
  customSpec,
  prices,
  clipboardWatch,
  onToggleClipboardWatch,
}: Props) {
  const [useCustom, setUseCustom] = useState(false);
  const [itemText, setItemText] = useState(SAMPLE_GLOVES);
  const [isAutoSample, setIsAutoSample] = useState(true);
  const [result, setResult] = useState<NextResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showRawState, setShowRawState] = useState(false);

  const activePreset = presets.find((p) => p.id === activePresetId) ?? presets[0];

  const activeSpec: CraftSpec | undefined = useCustom && customSpec ? customSpec.spec : activePreset?.spec;
  const activeRepoeDir = useCustom && customSpec ? customSpec.repoe_dir : activePreset?.repoe_dir;

  // When a custom spec is sent from Visual Planner, switch to it automatically!
  useEffect(() => {
    if (customSpec) {
      setUseCustom(true);
      setItemText(sampleForSpec(customSpec.spec));
      setIsAutoSample(true);
      setResult(null);
      setError(null);
    }
  }, [customSpec]);

  // Whenever the Target Craft Profile changes, clear stale results and auto-load a matching sample
  // if the textarea holds an auto-loaded sample (or is empty).
  useEffect(() => {
    if (!activeSpec) return;
    setResult(null);
    setError(null);
    if (isAutoSample || !itemText.trim()) {
      setItemText(sampleForSpec(activeSpec));
      setIsAutoSample(true);
    }
  }, [activePreset?.id, useCustom, activeSpec?.base_item, activeSpec?.ilvl]);

  // Auto-detect pasted item's base ONLY when user pastes / captures clipboard (never hijacks dropdown!).
  const autoMatchPresetForPaste = (txt: string): PresetSummary | undefined => {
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

  const analyze = async (textOverride?: string, fromClipboardPaste = false) => {
    const txt = (textOverride ?? itemText).trim();
    if (!txt) return;
    const autoPreset =
      fromClipboardPaste && !useCustom ? autoMatchPresetForPaste(txt) : undefined;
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
      setResult(null);
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    let unlisten: (() => void) | undefined;
    api.onClipboardItem((clipText) => {
      setItemText(clipText);
      setIsAutoSample(false);
      void analyze(clipText, true);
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
        setIsAutoSample(false);
        await analyze(txt, true);
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
  };

  const loadCleanBase = async () => {
    if (!activeSpec) return;
    const txt = cleanBaseForSpec(activeSpec);
    setItemText(txt);
    setIsAutoSample(true);
    await analyze(txt, false);
  };

  const loadMatchingSample = async () => {
    if (!activeSpec) return;
    const txt = sampleForSpec(activeSpec);
    setItemText(txt);
    setIsAutoSample(true);
    await analyze(txt, false);
  };

  const baseMismatchWarning =
    activeSpec && itemText.trim().length > 0 && !itemMatchesSpecBase(itemText, activeSpec.base_item);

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
              style={{ width: "100%" }}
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
                  padding: "8px 10px",
                  borderRadius: 7,
                  border: "1px solid var(--border)",
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                  <div>
                    <strong style={{ color: "var(--text)" }}>{activeSpec.base_item}</strong> · ilvl{" "}
                    <span className="num">{activeSpec.ilvl}</span> ·{" "}
                    <span>{activeSpec.enabled_methods.length} methods</span>
                    {activeSpec.base_item.toLowerCase().includes("tablet") && (
                      <span className="badge badge-crafted" style={{ marginLeft: 6 }}>
                        2P / 2S Tablet
                      </span>
                    )}
                  </div>
                  {activePreset && !useCustom && (
                    <button
                      className="btn btn-sm"
                      onClick={() => onOpenInPlanner(activePreset.id)}
                      title="Open this exact craft profile in the Visual Planner to edit targets or solve the full buy-in playbook"
                    >
                      <Sliders size={12} /> Full Plan / Edit
                    </button>
                  )}
                </div>
                <div style={{ marginTop: 4 }}>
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
              <Clipboard size={15} color="var(--gold)" /> Current Item
            </h3>
            <div style={{ display: "flex", gap: 6, flexWrap: "nowrap" }}>
              <button className="btn btn-sm" onClick={handleReadClipboard}>
                Paste Clipboard
              </button>
              <button
                className="btn btn-sm"
                disabled={loading || !activeSpec}
                onClick={loadCleanBase}
                title="Start from a blank base item for the selected Target Craft Profile and get Step 1 advice"
              >
                <FilePlus2 size={12} /> Clean Base
              </button>
              <button
                className="btn btn-sm"
                disabled={loading || !activeSpec}
                onClick={loadMatchingSample}
                title="Load a mid-craft sample item matching the selected Target Craft Profile"
              >
                Load Sample
              </button>
            </div>
          </div>

          {baseMismatchWarning && activeSpec && (
            <div className="warn-box" style={{ marginBottom: 8, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
              <span>
                Pasted item doesn&apos;t look like <strong>{activeSpec.base_item}</strong>.
              </span>
              <button className="btn btn-sm" onClick={loadMatchingSample}>
                Switch to {activeSpec.base_item.split("(")[0].trim()} Sample
              </button>
            </div>
          )}

          <textarea
            className="code-area"
            rows={13}
            value={itemText}
            onChange={(e) => {
              setItemText(e.target.value);
              setIsAutoSample(false);
            }}
            onPaste={(e) => {
              const pasted = e.clipboardData.getData("text");
              if (pasted.trim()) {
                setIsAutoSample(false);
                if (!useCustom) autoMatchPresetForPaste(pasted);
              }
            }}
            placeholder="Hover an item in PoE2, press Ctrl+C, then paste here — or click Clean Base / Load Sample above..."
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
                  {result.solve_ms < 10 ? result.solve_ms.toFixed(1) : result.solve_ms.toFixed(0)} ms
                </div>
                <div className="kpi-sub">
                  {result.cache_hit ? "⚡ Cached MDP (<10ms lookahead)" : "Exact concrete 1-step lookahead"}
                </div>
              </div>
            </div>

            <PoEItemCard
              item={result.item}
              abstractLabel={showRawState ? result.abstract_state_label : undefined}
            />

            <div className="card">
              <div className="card-header">
                <h3 className="card-title">Ranked Legal Next Actions</h3>
                <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                  <label
                    style={{
                      display: "inline-flex",
                      alignItems: "center",
                      gap: 5,
                      fontSize: 11.5,
                      color: "var(--muted)",
                      cursor: "pointer",
                      userSelect: "none",
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={showRawState}
                      onChange={(e) => setShowRawState(e.target.checked)}
                    />
                    Raw solver IDs
                  </label>
                  <span style={{ fontSize: 11.5, color: "var(--muted)" }}>
                    Sorted by lowest total remaining EV
                  </span>
                </div>
              </div>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Action</th>
                    <th>Click Cost ({prices?.chaos_per_div ? "c" : "d"})</th>
                    <th>Total Rem. EV</th>
                    <th>vs Best</th>
                    <th>Exact Mechanics</th>
                  </tr>
                </thead>
                <tbody>
                  {result.advice.slice(0, 12).map((a, idx) => {
                    const delta = a.expected_total_remaining_cost - bestEv;
                    const cpd = prices?.chaos_per_div;
                    const uniformClickCost = cpd
                      ? `${(a.immediate_cost * cpd).toFixed(1)}c`
                      : `${a.immediate_cost.toFixed(2)}d`;
                    return (
                      <tr key={`${a.action_name}-${idx}`} className={idx === 0 ? "best-row" : ""}>
                        <td className="num" style={{ color: idx === 0 ? "var(--gold-bright)" : "var(--muted)" }}>
                          {idx === 0 ? "★ 1" : idx + 1}
                        </td>
                        <td style={{ fontWeight: idx === 0 ? 700 : 500 }}>{a.action_name}</td>
                        <td className="num" title={formatMulti(a.immediate_cost, prices)}>
                          {uniformClickCost}
                        </td>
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
