import { useEffect, useMemo, useState } from "react";
import {
  Clipboard,
  Play,
  Sparkles,
  Radio,
  AlertTriangle,
  Sliders,
  FilePlus2,
  Wand2,
  Plus,
  X,
  ExternalLink,
} from "lucide-react";
import { api, formatMulti, formatShort, isTauriDesktop } from "../api/client";
import type {
  CraftSpec,
  InspectClipboardResponse,
  NextResponse,
  PresetSummary,
  PriceSnapshot,
  StateModTag,
} from "../types";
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
  const [detectedSpec, setDetectedSpec] = useState<{
    title: string;
    spec: CraftSpec;
    repoe_dir: string;
    inspected: InspectClipboardResponse;
  } | null>(null);
  const [quickPrompt, setQuickPrompt] = useState("");
  const [showAddMod, setShowAddMod] = useState(false);
  const [modSearch, setModSearch] = useState("");
  const [tradeStatus, setTradeStatus] = useState<string | null>(null);
  const [itemText, setItemText] = useState(SAMPLE_GLOVES);
  const [isAutoSample, setIsAutoSample] = useState(true);
  const [result, setResult] = useState<NextResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showRawState, setShowRawState] = useState(false);

  const activePreset = presets.find((p) => p.id === activePresetId) ?? presets[0];

  const activeSpec: CraftSpec | undefined = detectedSpec
    ? detectedSpec.spec
    : useCustom && customSpec
      ? customSpec.spec
      : activePreset?.spec;
  const activeRepoeDir = detectedSpec
    ? detectedSpec.repoe_dir
    : useCustom && customSpec
      ? customSpec.repoe_dir
      : activePreset?.repoe_dir;

  // When a custom spec is sent from Visual Planner, switch to it automatically!
  useEffect(() => {
    if (customSpec) {
      setDetectedSpec(null);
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
    if (!activeSpec || detectedSpec) return;
    setResult(null);
    setError(null);
    if (isAutoSample || !itemText.trim()) {
      setItemText(sampleForSpec(activeSpec));
      setIsAutoSample(true);
    }
  }, [activePreset?.id, useCustom, activeSpec?.base_item, activeSpec?.ilvl, detectedSpec]);

  // Auto-detect ANY pasted item using full RePoE (never throws base mismatch errors!)
  const inspectAndBuildForPaste = async (txt: string): Promise<{ spec: CraftSpec; repoe_dir: string } | null> => {
    try {
      const info = await api.inspectClipboardItem(txt);
      // If current active spec already matches the pasted item's base, keep user's target mods!
      if (
        activeSpec &&
        activeSpec.base_item.split("(")[0].trim().toLowerCase() === info.base_item.toLowerCase()
      ) {
        const updated = { ...activeSpec, ilvl: info.ilvl };
        setDetectedSpec({
          title: `Custom: ${info.base_item} (ilvl ${info.ilvl})`,
          spec: updated,
          repoe_dir: activeRepoeDir ?? info.repoe_dir,
          inspected: info,
        });
        return { spec: updated, repoe_dir: activeRepoeDir ?? info.repoe_dir };
      }
      setDetectedSpec({
        title: `Auto-Detected: ${info.base_item} (ilvl ${info.ilvl})`,
        spec: info.default_spec,
        repoe_dir: info.repoe_dir,
        inspected: info,
      });
      return { spec: info.default_spec, repoe_dir: info.repoe_dir };
    } catch {
      return null;
    }
  };

  const analyze = async (
    textOverride?: string,
    fromClipboardPaste = false,
    specOverride?: CraftSpec,
    dirOverride?: string
  ) => {
    const txt = (textOverride ?? itemText).trim();
    if (!txt) return;
    setLoading(true);
    setError(null);
    setTradeStatus(null);
    try {
      let specToUse = specOverride ?? activeSpec;
      let dirToUse = dirOverride ?? activeRepoeDir;
      if (
        !specOverride &&
        (fromClipboardPaste || (specToUse && !itemMatchesSpecBase(txt, specToUse.base_item)))
      ) {
        const detected = await inspectAndBuildForPaste(txt);
        if (detected) {
          specToUse = detected.spec;
          dirToUse = detected.repoe_dir;
        }
      }
      if (!specToUse) return;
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

  const handleCompileQuickGoal = async () => {
    const prompt = quickPrompt.trim();
    if (!prompt) return;
    setLoading(true);
    setError(null);
    try {
      const baseHint = detectedSpec?.inspected.base_item ?? activeSpec?.base_item;
      const ilvlHint = detectedSpec?.inspected.ilvl ?? activeSpec?.ilvl ?? 82;
      const compiled = await api.compileNaturalGoal({
        prompt,
        current_base: baseHint,
        ilvl: ilvlHint,
        method_mode: "auto",
      });
      const mergedSpec = detectedSpec
        ? {
            ...compiled.spec,
            base_item: detectedSpec.inspected.base_item,
            ilvl: detectedSpec.inspected.ilvl,
          }
        : compiled.spec;
      if (detectedSpec) {
        setDetectedSpec({
          ...detectedSpec,
          title: `Custom: ${compiled.title}`,
          spec: mergedSpec,
          repoe_dir: compiled.repoe_dir || detectedSpec.repoe_dir,
        });
      } else {
        const info = itemText.trim() ? await api.inspectClipboardItem(itemText).catch(() => null) : null;
        if (info) {
          setDetectedSpec({
            title: `Custom: ${compiled.title}`,
            spec: { ...compiled.spec, base_item: info.base_item, ilvl: info.ilvl },
            repoe_dir: compiled.repoe_dir || info.repoe_dir,
            inspected: info,
          });
        }
      }
      await analyze(itemText, false, mergedSpec, compiled.repoe_dir || activeRepoeDir);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setLoading(false);
    }
  };

  const updateDetectedTarget = (updater: (spec: CraftSpec) => CraftSpec) => {
    if (!detectedSpec) return;
    const nextSpec = updater(detectedSpec.spec);
    setDetectedSpec({ ...detectedSpec, spec: nextSpec });
  };

  const handleCheckTrade = async () => {
    if (!activeSpec) return;
    setTradeStatus("Checking PoE2 Trade…");
    try {
      const modTags: StateModTag[] = activeSpec.goal.all_of.map((c) => ({
        group: c.group,
        side: c.side ?? "prefix",
        tier_max: c.tier_max,
      }));
      const resp = await api.createTradeSearchLink({
        base_item: activeSpec.base_item,
        ilvl: activeSpec.ilvl,
        mod_tags: modTags,
        spec: activeSpec,
        repoe_dir: activeRepoeDir,
      });
      setTradeStatus(
        resp.cheapest_price
          ? `Market floor: ${resp.cheapest_price} (${resp.total} listed)`
          : `${resp.total} listed on Trade`
      );
      window.open(resp.url, "_blank", "noopener,noreferrer");
    } catch (e) {
      setTradeStatus(e instanceof Error ? e.message : "Trade lookup failed");
    }
  };

  const filteredDetectedMods = useMemo(() => {
    if (!detectedSpec) return [];
    const q = modSearch.trim().toLowerCase();
    return detectedSpec.inspected.mod_groups
      .filter((g) => !q || g.group.toLowerCase().includes(q) || g.side.includes(q))
      .slice(0, 24);
  }, [detectedSpec, modSearch]);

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
            <div style={{ display: "flex", gap: 6 }}>
              <input
                type="text"
                value={quickPrompt}
                onChange={(e) => setQuickPrompt(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleCompileQuickGoal();
                }}
                placeholder='Custom goal for pasted item (e.g. "life rarity 75 res", "pack size additional abyss")'
                style={{ flex: 1, fontSize: 12.5 }}
              />
              <button
                className="btn btn-sm btn-primary"
                disabled={loading || !quickPrompt.trim()}
                onClick={() => void handleCompileQuickGoal()}
              >
                <Wand2 size={13} /> Build Goal
              </button>
            </div>

            <select
              style={{ width: "100%" }}
              value={
                detectedSpec
                  ? "__detected__"
                  : useCustom && customSpec
                    ? "__custom__"
                    : activePreset?.id ?? ""
              }
              onChange={(e) => {
                if (e.target.value === "__detected__") {
                  return;
                }
                setDetectedSpec(null);
                if (e.target.value === "__custom__") {
                  setUseCustom(true);
                } else {
                  setUseCustom(false);
                  onSelectPreset(e.target.value);
                }
              }}
            >
              {detectedSpec && (
                <option value="__detected__">⚡ {detectedSpec.title}</option>
              )}
              {customSpec && (
                <option value="__custom__">★ Planner Custom: {customSpec.title}</option>
              )}
              {presets.map((p) => (
                <option key={p.id} value={p.id}>
                  Preset: [{p.game.toUpperCase()}] {p.title} ({p.base_item} ilvl {p.ilvl})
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
                  {activePreset && !useCustom && !detectedSpec && (
                    <button
                      className="btn btn-sm"
                      onClick={() => onOpenInPlanner(activePreset.id)}
                      title="Open this exact craft profile in the Visual Planner to edit targets or solve the full buy-in playbook"
                    >
                      <Sliders size={12} /> Full Plan / Edit
                    </button>
                  )}
                </div>
                <div style={{ marginTop: 6, display: "flex", flexWrap: "wrap", gap: 5, alignItems: "center" }}>
                  {activeSpec.goal.all_of.map((t, idx) => (
                    <span
                      key={`${t.group}-${idx}`}
                      className={`badge ${t.side === "suffix" ? "badge-suffix" : "badge-prefix"}`}
                      style={{ gap: 4 }}
                    >
                      <span>{t.group}</span>
                      {detectedSpec ? (
                        <>
                          <button
                            onClick={() =>
                              updateDetectedTarget((sp) => ({
                                ...sp,
                                goal: {
                                  ...sp.goal,
                                  all_of: sp.goal.all_of.map((c, i) =>
                                    i === idx
                                      ? { ...c, tier_max: c.tier_max === 1 ? 2 : c.tier_max === 2 ? 3 : 1 }
                                      : c
                                  ),
                                },
                              }))
                            }
                            style={{
                              background: "transparent",
                              border: "none",
                              color: "inherit",
                              cursor: "pointer",
                              fontWeight: 700,
                              padding: 0,
                              fontSize: 11,
                            }}
                            title="Click to cycle tier (T1 / T2 / T3)"
                          >
                            ≤T{t.tier_max}
                          </button>
                          <button
                            onClick={() =>
                              updateDetectedTarget((sp) => ({
                                ...sp,
                                goal: {
                                  ...sp.goal,
                                  all_of: sp.goal.all_of.filter((_, i) => i !== idx),
                                },
                              }))
                            }
                            style={{
                              background: "transparent",
                              border: "none",
                              color: "inherit",
                              cursor: "pointer",
                              padding: 0,
                              display: "inline-flex",
                            }}
                            title="Remove target mod"
                          >
                            <X size={11} />
                          </button>
                        </>
                      ) : (
                        <span>≤T{t.tier_max}</span>
                      )}
                    </span>
                  ))}
                  {(activeSpec.goal.at_least_groups ?? []).map((g, idx) => (
                    <span key={`ag-${idx}`} className="badge badge-fractured">
                      Any {g.k}: {g.of.map((o) => o.group).join(" / ")}
                    </span>
                  ))}
                  {detectedSpec && (
                    <button
                      className="btn btn-sm"
                      style={{ fontSize: 11, padding: "2px 7px" }}
                      onClick={() => setShowAddMod((v) => !v)}
                    >
                      <Plus size={11} /> {showAddMod ? "Close Mods" : "Add Mod"}
                    </button>
                  )}
                </div>
                {detectedSpec && showAddMod && (
                  <div style={{ marginTop: 8, display: "flex", flexDirection: "column", gap: 5 }}>
                    <input
                      type="text"
                      value={modSearch}
                      onChange={(e) => setModSearch(e.target.value)}
                      placeholder={`Filter ${detectedSpec.inspected.mod_groups.length} eligible mods…`}
                      style={{ width: "100%", fontSize: 12, padding: "4px 8px" }}
                    />
                    <div
                      style={{
                        maxHeight: 140,
                        overflowY: "auto",
                        display: "flex",
                        flexDirection: "column",
                        gap: 3,
                      }}
                    >
                      {filteredDetectedMods.map((g) => {
                        const picked = detectedSpec.spec.goal.all_of.some((c) => c.group === g.group);
                        return (
                          <button
                            key={`${g.side}-${g.group}`}
                            className="btn btn-sm"
                            style={{ justifyContent: "space-between", fontSize: 11.5 }}
                            onClick={() =>
                              updateDetectedTarget((sp) => ({
                                ...sp,
                                goal: {
                                  ...sp.goal,
                                  all_of: picked
                                    ? sp.goal.all_of.filter((c) => c.group !== g.group)
                                    : [...sp.goal.all_of, { group: g.group, side: g.side, tier_max: 2 }],
                                },
                              }))
                            }
                          >
                            <span>
                              <strong
                                style={{
                                  color: g.side === "prefix" ? "var(--prefix)" : "var(--suffix)",
                                  marginRight: 6,
                                }}
                              >
                                {g.side === "prefix" ? "P" : "S"}
                              </strong>
                              {g.group}
                            </span>
                            <span style={{ color: "var(--muted)" }}>
                              {picked ? "✓ Target" : `${g.tiers.length} tiers`}
                            </span>
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}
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
                void inspectAndBuildForPaste(pasted);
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
                <div
                  className="kpi-label"
                  style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}
                >
                  <span>Expected Remaining Cost</span>
                  <button
                    className="btn btn-sm"
                    style={{ fontSize: 10.5, padding: "1px 6px" }}
                    onClick={() => void handleCheckTrade()}
                    title="Compare remaining craft EV against live PoE2 Trade listings"
                  >
                    <ExternalLink size={10} /> Trade
                  </button>
                </div>
                <div className="kpi-value num">
                  {formatShort(result.advice[0]?.expected_total_remaining_cost ?? result.abstract_policy_value, prices)}
                </div>
                <div className="kpi-sub num">
                  {tradeStatus ??
                    formatMulti(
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
