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
  BookOpen,
  ShoppingBag,
  BarChart3,
  Zap,
  ChevronDown,
  ChevronRight,
  ArrowDown,
  CheckCircle2,
  FlaskConical,
  ExternalLink,
  Wand2,
  Layers,
} from "lucide-react";
import { api, formatMulti, formatShort, isTauriDesktop } from "../api/client";
import { wasmSolveCraft } from "../api/wasmClient";
import type {
  AffixSide,
  BaseItemCatalogEntry,
  BaseModsResponse,
  BuyInBase,
  BuyInEntrySummary,
  ComputeMode,
  CraftSpec,
  FlipOpportunityRow,
  PlaybookRow,
  PresetSummary,
  PriceSnapshot,
  SavedCustomCraft,
  SolveResponse,
  SolverMode,
  StateModTag,
  TradeSearchResponse,
} from "../types";
import { formatModGroup, matchesModSearch } from "../utils/modFormat";
import { BuyInEditorModal } from "./BuyInEditorModal";
import { RiskChart } from "./RiskChart";
import { SavedCraftsBar } from "./SavedCraftsBar";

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

const METHOD_PRESETS: Record<"auto" | "budget" | "full", string[]> = {
  auto: [
    "transmute_augment",
    "greater_transmute_augment",
    "perfect_transmute_augment",
    "regal",
    "greater_regal",
    "perfect_regal",
    "alchemy",
    "normal_exalt",
    "greater_exalt",
    "perfect_exalt",
    "normal_chaos",
    "greater_chaos",
    "perfect_chaos",
    "annul",
    "sinistral_dextral_omens",
    "chaos_whittling",
    "fracturing_orb",
    "desecration",
    "omen_of_abyssal_echoes",
    "omen_of_light",
    "essence",
    "crystallisation_omens",
    "restart_from_base",
  ],
  budget: [
    "transmute_augment",
    "greater_transmute_augment",
    "regal",
    "greater_regal",
    "alchemy",
    "normal_exalt",
    "greater_exalt",
    "normal_chaos",
    "greater_chaos",
    "annul",
    "desecration",
    "essence",
    "restart_from_base",
  ],
  full: [
    "transmute_augment",
    "greater_transmute_augment",
    "perfect_transmute_augment",
    "regal",
    "greater_regal",
    "perfect_regal",
    "alchemy",
    "normal_exalt",
    "greater_exalt",
    "perfect_exalt",
    "normal_chaos",
    "greater_chaos",
    "perfect_chaos",
    "annul",
    "sinistral_dextral_omens",
    "chaos_whittling",
    "fracturing_orb",
    "desecration",
    "omen_of_abyssal_echoes",
    "omen_of_light",
    "essence",
    "crystallisation_omens",
    "greater_forgemark",
    "upgrading_forgemark",
    "bloodvial_reforge",
    "restart_from_base",
  ],
};

const QUICK_GOAL_EXAMPLES = [
  "800 pdps mace",
  "600 pdps bow",
  "ring with 100 life rarity 75 ele res",
  "700 es chest",
  "solar amulet +3 spell spirit",
];

interface Props {
  presets: PresetSummary[];
  bases: BaseItemCatalogEntry[];
  prices: PriceSnapshot | null;
  priceVersion?: number;
  computeMode?: ComputeMode;
  openRequest?: { presetId: string; nonce: number } | null;
  onSelectPreset?: (id: string) => void;
  onSendToCompanion: (title: string, spec: CraftSpec, repoeDir?: string) => void;
  onSendToEmulator?: (title: string, spec: CraftSpec, repoeDir?: string) => void;
}

export function VisualPlannerTab({
  presets,
  bases,
  prices,
  priceVersion = 0,
  computeMode = "server",
  openRequest,
  onSelectPreset,
  onSendToCompanion,
  onSendToEmulator,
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
  const [tagFilter, setTagFilter] = useState<string>("");
  const [budget, setBudget] = useState<string>("20");
  const [targetSellPrice, setTargetSellPrice] = useState<string>("");
  const [maxStates, setMaxStates] = useState<string>("8000");

  const [solution, setSolution] = useState<SolveResponse | null>(null);
  const [solvedPriceVersion, setSolvedPriceVersion] = useState<number>(0);
  const [solving, setSolving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [resultsTab, setResultsTab] = useState<"playbook" | "snipes" | "cost">("playbook");
  const [showRawStates, setShowRawStates] = useState(false);
  const [tradeLinks, setTradeLinks] = useState<Record<string, TradeSearchResponse>>({});
  const [tradeLoadingKey, setTradeLoadingKey] = useState<string | null>(null);
  const [quickGoalText, setQuickGoalText] = useState("");
  const [goalNote, setGoalNote] = useState<string | null>(null);
  const [compilingGoal, setCompilingGoal] = useState(false);
  const [methodMode, setMethodMode] = useState<"auto" | "budget" | "full">("auto");
  const [solverMode, setSolverMode] = useState<SolverMode>("auto");
  const [showAdvancedMethods, setShowAdvancedMethods] = useState(false);

  const [showToml, setShowToml] = useState(false);
  const [tomlText, setTomlText] = useState("");
  const [showBuyInEditor, setShowBuyInEditor] = useState(false);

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
      setTargetSellPrice(
        chosen.suggested_sell_price > 0
          ? String(Number(chosen.suggested_sell_price.toFixed(2)))
          : ""
      );
      setMaxStates(chosen.spec.risk?.max_states ? String(Math.min(chosen.spec.risk.max_states, 20000)) : "8000");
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
      setTargetSellPrice(
        chosen.suggested_sell_price > 0
          ? String(Number(chosen.suggested_sell_price.toFixed(2)))
          : ""
      );
      setMaxStates(chosen.spec.risk?.max_states ? String(Math.min(chosen.spec.risk.max_states, 20000)) : "8000");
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

  const currentBaseEntry = useMemo(() => {
    if (!spec) return undefined;
    const core = spec.base_item.split("(")[0].trim();
    return (
      bases.find((b) => b.name === spec.base_item) ||
      bases.find((b) => b.name === core)
    );
  }, [spec?.base_item, bases]);

  const sameClassBases = useMemo(() => {
    if (!currentBaseEntry) return [];
    const list = bases
      .filter(
        (b) =>
          b.item_class === currentBaseEntry.item_class &&
          !b.name.startsWith("Runeforged ") &&
          !b.name.startsWith("Runemastered ")
      )
      .sort((a, b) => {
        const lvlDiff = (b.req_level ?? 0) - (a.req_level ?? 0);
        if (Math.abs(lvlDiff) >= 6) return lvlDiff;
        return (b.base_power_score ?? 0) - (a.base_power_score ?? 0);
      })
      .slice(0, 8);
    if (!list.some((b) => b.name === currentBaseEntry.name)) {
      return [currentBaseEntry, ...list.slice(0, 7)];
    }
    return list;
  }, [bases, currentBaseEntry]);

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

  const sideWeightTotals = useMemo(() => {
    if (!baseMods) return { prefix: 0, suffix: 0 };
    let prefix = 0;
    let suffix = 0;
    for (const g of baseMods.groups) {
      if (g.is_desecrated || g.is_bloodforged || g.is_essence_only) continue;
      if (g.side === "prefix") prefix += g.total_weight;
      else suffix += g.total_weight;
    }
    return { prefix, suffix };
  }, [baseMods]);

  const topModTags = useMemo(() => {
    if (!baseMods) return [];
    const counts = new Map<string, number>();
    for (const g of baseMods.groups) {
      for (const t of g.tags) {
        if (t === "default" || t.length < 3) continue;
        counts.set(t, (counts.get(t) ?? 0) + 1);
      }
    }
    return Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1])
      .slice(0, 8)
      .map(([t]) => t);
  }, [baseMods]);

  const filteredGroups = useMemo(() => {
    if (!baseMods) return [];
    const q = modSearch.trim().toLowerCase();
    return baseMods.groups.filter((g) => {
      if (modFilter === "prefix" && g.side !== "prefix") return false;
      if (modFilter === "suffix" && g.side !== "suffix") return false;
      if (modFilter === "desecrated" && !g.is_desecrated) return false;
      if (modFilter === "bloodforged" && !g.is_bloodforged) return false;
      if (tagFilter && !g.tags.includes(tagFilter)) return false;
      if (!q) return true;
      return matchesModSearch(g, q);
    });
  }, [baseMods, modSearch, modFilter, tagFilter]);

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
    setTargetSellPrice(
      p.suggested_sell_price > 0 ? String(Number(p.suggested_sell_price.toFixed(2))) : ""
    );
    setMaxStates(p.spec.risk?.max_states ? String(Math.min(p.spec.risk.max_states, 20000)) : "8000");
    setSolution(null);
    setError(null);
  };

  const handleBaseChange = (baseName: string) => {
    const found = bases.find((b) => b.name === baseName);
    const prevBase = currentBaseEntry;
    const sameClass =
      !!found && !!prevBase && found.item_class === prevBase.item_class;
    const nextIsTablet =
      baseName.toLowerCase().includes("tablet") ||
      found?.item_class === "TowerAugmentation" ||
      !!found?.tags.includes("tower_augment");
    setSelectedPresetId("");
    setRepoeDir(found?.repoe_dir);
    setTargetSellPrice("");
    if (sameClass) {
      // Preserve Goal Targets, methods, essences & buy-in initial mods when switching within the same class!
      const oldName = spec.base_item;
      setSpec({
        ...spec,
        base_item: baseName,
        buy_in_bases: spec.buy_in_bases.map((b) => ({
          ...b,
          name: b.name.includes(oldName) ? b.name.replace(oldName, baseName) : b.name,
        })),
      });
      setCraftTitle((prev) => (prev.includes(oldName) ? prev.replace(oldName, baseName) : `Custom ${baseName}`));
    } else {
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
    }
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

  const removeAtLeastGroup = (idx: number) => {
    setSpec({
      ...spec,
      goal: {
        ...spec.goal,
        at_least_groups: (spec.goal.at_least_groups ?? []).filter((_, i) => i !== idx),
      },
    });
  };

  const applyMethodMode = (mode: "auto" | "budget" | "full") => {
    setMethodMode(mode);
    setSpec({
      ...spec,
      enabled_methods: isTabletBase
        ? Array.from(TABLET_LEGAL_METHODS)
        : [...METHOD_PRESETS[mode]],
    });
  };

  const handleCompileGoal = async (promptOverride?: string, autoSolve = true) => {
    const text = (promptOverride ?? quickGoalText).trim();
    if (!text) return;
    if (promptOverride) setQuickGoalText(promptOverride);
    setCompilingGoal(true);
    setError(null);
    try {
      const compiled = await api.compileNaturalGoal({
        prompt: text,
        current_base: spec.base_item,
        ilvl: spec.ilvl,
        method_mode: methodMode,
      });
      setSelectedPresetId("");
      setSpec(compiled.spec);
      setRepoeDir(compiled.repoe_dir);
      setCraftTitle(compiled.title);
      setGoalNote(`${compiled.explanation}${compiled.estimated_output ? ` → ${compiled.estimated_output}` : ""}`);
      setSolution(null);
      setTradeLinks({});
      if (autoSolve) {
        setSolving(true);
        try {
          const bNum = parseFloat(budget);
          const capNum = parseInt(maxStates, 10);
          const solveParams = {
            spec: compiled.spec,
            repoe_dir: compiled.repoe_dir,
            budget: Number.isFinite(bNum) && bNum > 0 ? bNum : undefined,
            max_policy_rows: 24,
            include_analytics: true,
            max_states_override: Number.isFinite(capNum) && capNum >= 1000 ? capNum : undefined,
            solver_mode: solverMode,
          };
          const resp =
            computeMode === "wasm"
              ? await wasmSolveCraft({ ...solveParams, prices_override: prices?.prices })
              : await api.solveCraft(solveParams);
          setSolution(resp);
          setTargetSellPrice((resp.optimal_total_ev * 1.25).toFixed(1));
        } finally {
          setSolving(false);
        }
      }
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setCompilingGoal(false);
    }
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

  const runSolve = async (
    capOverride?: number,
    specOverride?: CraftSpec,
    repoeDirOverride?: string,
    budgetOverride?: string,
    maxStatesOverride?: string
  ) => {
    const activeSpec = specOverride ?? spec;
    const activeRepoeDir = repoeDirOverride !== undefined ? repoeDirOverride : repoeDir;
    setSolving(true);
    setError(null);
    try {
      const bNum = parseFloat(budgetOverride ?? budget);
      const capNum = capOverride ?? parseInt(maxStatesOverride ?? maxStates, 10);
      const solveParams = {
        spec: activeSpec,
        repoe_dir: activeRepoeDir,
        budget: Number.isFinite(bNum) && bNum > 0 ? bNum : undefined,
        max_policy_rows: 24,
        include_analytics: true,
        max_states_override: Number.isFinite(capNum) && capNum >= 1000 ? capNum : undefined,
        solver_mode: solverMode,
      };
      const resp =
        computeMode === "wasm"
          ? await wasmSolveCraft({ ...solveParams, prices_override: prices?.prices })
          : await api.solveCraft(solveParams);
      setSolution(resp);
      setSolvedPriceVersion(priceVersion);
      setTradeLinks({});
      setTargetSellPrice((prev) =>
        prev && Number(prev) > 0 ? prev : (resp.optimal_total_ev * 1.25).toFixed(1)
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setSolving(false);
    }
  };

  const handleSolve = () => runSolve();

  const handleRaiseCapAndSolve = (newCap: number) => {
    setMaxStates(String(newCap));
    void runSolve(newCap);
  };

  const handleApplyBuyIns = (nextBuyIns: BuyInBase[]) => {
    const nextSpec: CraftSpec = {
      ...spec,
      buy_in_bases: nextBuyIns,
    };
    setSpec(nextSpec);
    setShowBuyInEditor(false);
    setTradeLinks({});
    const hasGoal =
      nextSpec.goal.all_of.length > 0 ||
      (nextSpec.goal.at_least_groups?.length ?? 0) > 0;
    if (hasGoal) {
      void runSolve(undefined, nextSpec);
    }
  };

  const handleLoadSavedCraft = (craft: SavedCustomCraft) => {
    const cloned = structuredClone(craft.spec);
    const core = cloned.base_item.split("(")[0].trim();
    const matchedBase =
      bases.find((b) => b.name === cloned.base_item) ||
      bases.find((b) => b.name === core);
    const nextRepoeDir = matchedBase?.repoe_dir ?? repoeDir;
    const nextBudget = cloned.risk?.budget ? String(cloned.risk.budget) : budget;
    const nextMaxStates = cloned.risk?.max_states
      ? String(Math.min(cloned.risk.max_states, 10000))
      : maxStates;

    setSelectedPresetId("");
    setSpec(cloned);
    setRepoeDir(nextRepoeDir);
    setCraftTitle(craft.name);
    setBudget(nextBudget);
    setMaxStates(nextMaxStates);
    setGoalNote(null);
    setTradeLinks({});
    setError(null);

    const hasGoal =
      cloned.goal.all_of.length > 0 ||
      (cloned.goal.at_least_groups?.length ?? 0) > 0;
    if (hasGoal) {
      void runSolve(undefined, cloned, nextRepoeDir, nextBudget, nextMaxStates);
    } else {
      setSolution(null);
    }
  };

  const openTradeForSnipe = async (key: string, f: FlipOpportunityRow, applyPriceCap: boolean) => {
    if (!spec) return;
    const win = isTauriDesktop() ? null : window.open("about:blank", "_blank");
    setTradeLoadingKey(key);
    setError(null);
    try {
      const openP = Math.max(0, (f.max_p ?? 3) - (f.filled_p ?? 0));
      const openS = Math.max(0, (f.max_s ?? 3) - (f.filled_s ?? 0));
      const resp = await api.createTradeSearchLink({
        base_item: spec.base_item,
        ilvl: spec.ilvl,
        league: prices?.exchange_rates?.league,
        mod_tags: f.mod_tags ?? [],
        min_open_prefixes: openP > 0 ? 1 : 0,
        min_open_suffixes: openS > 0 ? 1 : 0,
        max_price_div: applyPriceCap ? f.max_buy_price_at_breakeven : undefined,
        instant_buyout_only: true,
        uncorrupted_only: true,
        spec,
        repoe_dir: repoeDir,
      });
      setTradeLinks((prev) => ({ ...prev, [key]: resp }));
      if (isTauriDesktop()) {
        await api.openExternalUrl(resp.url);
      } else if (win) {
        win.location.href = resp.url;
      } else {
        await api.openExternalUrl(resp.url);
      }
    } catch (e) {
      if (win) win.close();
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setTradeLoadingKey(null);
    }
  };

  const openTradeForBuyIn = async (key: string, baseName: string) => {
    if (!spec) return;
    const buyIn = spec.buy_in_bases.find((b) => b.name === baseName);
    const modTags: StateModTag[] = (buyIn?.initial_mods ?? []).map((im) => ({
      group: im.group,
      side: im.side ?? "prefix",
      tier_max: im.tier_max,
      fractured: !!im.fractured,
      desecrated: !!im.desecrated,
      crafted: !!im.crafted,
      blocked: false,
    }));
    const win = isTauriDesktop() ? null : window.open("about:blank", "_blank");
    setTradeLoadingKey(key);
    setError(null);
    try {
      const resp = await api.createTradeSearchLink({
        base_item: spec.base_item,
        ilvl: spec.ilvl,
        league: prices?.exchange_rates?.league,
        mod_tags: modTags,
        instant_buyout_only: true,
        uncorrupted_only: true,
        spec,
        repoe_dir: repoeDir,
      });
      setTradeLinks((prev) => ({ ...prev, [key]: resp }));
      if (isTauriDesktop()) {
        await api.openExternalUrl(resp.url);
      } else if (win) {
        win.location.href = resp.url;
      } else {
        await api.openExternalUrl(resp.url);
      }
    } catch (e) {
      if (win) win.close();
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setTradeLoadingKey(null);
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
                disabled={
                  solving ||
                  (spec.goal.all_of.length === 0 && (spec.goal.at_least_groups?.length ?? 0) === 0)
                }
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
            {/* Plain-English Quick Goal Builder */}
            <div
              style={{
                padding: "9px 10px",
                borderRadius: 8,
                background: "rgba(212, 168, 83, 0.08)",
                border: "1px solid var(--border-gold)",
                marginBottom: 2,
              }}
            >
              <div style={{ display: "flex", alignItems: "center", gap: 5, fontSize: 11.5, fontWeight: 700, color: "var(--gold-bright)", marginBottom: 5 }}>
                <Wand2 size={13} /> Quick Goal (Plain English)
              </div>
              <div style={{ display: "flex", gap: 6 }}>
                <input
                  type="text"
                  placeholder='e.g. "800 pdps mace", "ring 100 life rarity 75 ele res"'
                  value={quickGoalText}
                  onChange={(e) => setQuickGoalText(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") void handleCompileGoal();
                  }}
                  style={{ flex: 1, fontSize: 12, padding: "5px 8px" }}
                />
                <button
                  className="btn btn-sm btn-primary"
                  disabled={compilingGoal || solving || !quickGoalText.trim()}
                  onClick={() => void handleCompileGoal()}
                >
                  {compilingGoal ? "..." : "Go"}
                </button>
              </div>
              <div className="chip-grid" style={{ marginTop: 6 }}>
                {QUICK_GOAL_EXAMPLES.map((ex) => (
                  <button
                    key={ex}
                    className="chip"
                    style={{ padding: "1px 6px", fontSize: 10.5 }}
                    disabled={compilingGoal || solving}
                    onClick={() => void handleCompileGoal(ex, true)}
                  >
                    {ex}
                  </button>
                ))}
              </div>
              {goalNote && (
                <div style={{ marginTop: 6, fontSize: 11, color: "var(--good)" }}>
                  ✓ {goalNote}
                </div>
              )}
            </div>

            <label style={{ fontSize: 11.5, color: "var(--muted)" }}>Or Load Preset</label>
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

            <SavedCraftsBar
              spec={spec}
              onLoadCraft={handleLoadSavedCraft}
              onError={(msg) => setError(msg)}
            />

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

            {/* Selected Base Stats & Implicits + Same-Class Base Switcher */}
            {currentBaseEntry && (currentBaseEntry.base_stats_summary || (currentBaseEntry.implicits && currentBaseEntry.implicits.length > 0)) && (
              <div
                style={{
                  padding: "8px 10px",
                  borderRadius: 8,
                  background: "var(--bg-card)",
                  border: "1px solid var(--border)",
                  fontSize: 11.5,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 6 }}>
                  <strong style={{ color: "var(--text)" }}>{currentBaseEntry.name}</strong>
                  {currentBaseEntry.req_level ? (
                    <span className="num" style={{ color: "var(--muted)", fontSize: 11 }}>
                      Req lvl {currentBaseEntry.req_level}
                    </span>
                  ) : null}
                </div>
                {currentBaseEntry.base_stats_summary && (
                  <div className="num" style={{ color: "var(--gold-bright)", marginTop: 2 }}>
                    {currentBaseEntry.base_stats_summary}
                  </div>
                )}
                {currentBaseEntry.implicits && currentBaseEntry.implicits.length > 0 ? (
                  <div style={{ color: "var(--crafted)", marginTop: 3 }}>
                    {currentBaseEntry.implicits.map((imp, idx) => (
                      <div key={idx}>• {imp}</div>
                    ))}
                  </div>
                ) : (
                  <div style={{ color: "var(--muted)", marginTop: 2, fontSize: 11 }}>
                    No implicit modifier (pure base stats)
                  </div>
                )}

                {sameClassBases.length > 1 && (
                  <div style={{ marginTop: 7, paddingTop: 6, borderTop: "1px solid var(--border)" }}>
                    <div style={{ fontSize: 10.5, color: "var(--muted)", marginBottom: 4 }}>
                      Switch {currentBaseEntry.item_class} base (keeps your Goal Targets):
                    </div>
                    <div className="chip-grid">
                      {sameClassBases.map((b) => {
                        const isSelected = b.name === spec.base_item;
                        return (
                          <button
                            key={b.name}
                            className={`chip ${isSelected ? "on" : ""}`}
                            style={{ padding: "2px 8px", fontSize: 11 }}
                            onClick={() => handleBaseChange(b.name)}
                            title={`${b.name}${b.base_stats_summary ? ` — ${b.base_stats_summary}` : ""}${b.implicits?.length ? ` | Implicit: ${b.implicits.join(", ")}` : ""}`}
                          >
                            {b.name}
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

        {/* Active Target Clauses */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              Goal Targets (
              {spec.goal.all_of.length +
                (spec.goal.at_least_groups ?? []).reduce((acc, g) => acc + g.k, 0)}
              )
            </h3>
            <span style={{ fontSize: 11, color: "var(--muted)" }}>All required</span>
          </div>
          {spec.goal.all_of.length === 0 && (spec.goal.at_least_groups?.length ?? 0) === 0 ? (
            <div style={{ fontSize: 12, color: "var(--muted)" }}>
              Type a plain-English goal above or pick target mods from the RePoE Mod Pool below.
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
                      {formatModGroup(t.group)}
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

              {(spec.goal.at_least_groups ?? []).map((grp, gIdx) => (
                <div
                  key={`atleast-${gIdx}`}
                  style={{
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 8,
                    padding: "6px 8px",
                    background: "rgba(56, 189, 248, 0.08)",
                    borderRadius: 7,
                    border: "1px solid rgba(56, 189, 248, 0.3)",
                  }}
                >
                  <div style={{ minWidth: 0, flex: 1 }}>
                    <span className="badge badge-crafted" style={{ marginRight: 6 }}>
                      Any {grp.k} of {grp.of.length}
                    </span>
                    <span style={{ fontSize: 12, fontWeight: 600 }}>
                      {grp.of.map((c) => `${formatModGroup(c.group)} ≤T${c.tier_max}`).join(" · ")}
                    </span>
                  </div>
                  <button
                    className="btn btn-sm btn-danger"
                    style={{ flexShrink: 0 }}
                    onClick={() => removeAtLeastGroup(gIdx)}
                    title="Remove group target"
                  >
                    <Trash2 size={12} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Buy-In Bases Quick Summary & Editor Trigger */}
        <div className="card">
          <div className="card-header" style={{ marginBottom: 8 }}>
            <h3 className="card-title">
              <Layers size={14} color="var(--gold)" /> Buy-In Bases ({spec.buy_in_bases.length})
            </h3>
            <button
              className="btn btn-sm"
              onClick={() => setShowBuyInEditor(true)}
              title="Add, edit, or duplicate starting bases and pre-rolled/fractured mods"
            >
              <Layers size={12} /> Edit Buy-Ins ({spec.buy_in_bases.length})
            </button>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
            {spec.buy_in_bases.map((b, bIdx) => (
              <div
                key={`${b.name}-${bIdx}`}
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 8,
                  padding: "5px 8px",
                  borderRadius: 7,
                  background: "var(--bg-card)",
                  border: "1px solid var(--border)",
                  fontSize: 11.5,
                }}
              >
                <div style={{ minWidth: 0, flex: 1 }}>
                  <div
                    style={{
                      fontWeight: 600,
                      color: "var(--text)",
                      whiteSpace: "nowrap",
                      overflow: "hidden",
                      textOverflow: "ellipsis",
                    }}
                    title={b.name}
                  >
                    {b.name}
                  </div>
                  {b.initial_mods.length > 0 && (
                    <div style={{ fontSize: 10.5, color: "var(--muted)", marginTop: 1 }}>
                      {b.initial_mods
                        .map(
                          (im) =>
                            `${im.fractured ? "Frac " : ""}${formatModGroup(im.group)} T${im.tier_max}`
                        )
                        .join(" · ")}
                    </div>
                  )}
                </div>
                <span className="badge badge-tier num" style={{ flexShrink: 0 }}>
                  {b.cost.toFixed(2)}d
                </span>
              </div>
            ))}
          </div>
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
            style={{ width: "100%", marginBottom: 6 }}
          />

          {topModTags.length > 0 && (
            <div className="chip-grid" style={{ marginBottom: 8 }}>
              {tagFilter && (
                <button
                  className="chip on"
                  style={{ padding: "1px 6px", fontSize: 10.5 }}
                  onClick={() => setTagFilter("")}
                >
                  × {tagFilter}
                </button>
              )}
              {topModTags
                .filter((t) => t !== tagFilter)
                .map((t) => (
                  <button
                    key={t}
                    className="chip"
                    style={{ padding: "1px 6px", fontSize: 10.5 }}
                    onClick={() => setTagFilter(t)}
                  >
                    #{t}
                  </button>
                ))}
            </div>
          )}

          <div className="mod-picker-list">
            {filteredGroups.map((g) => {
              const sideTotal = g.side === "prefix" ? sideWeightTotals.prefix : sideWeightTotals.suffix;
              const isNormalPool = !g.is_desecrated && !g.is_bloodforged && !g.is_essence_only && sideTotal > 0;
              const rollPct = isNormalPool ? (100 * g.total_weight) / sideTotal : null;
              const t1Weight = g.tiers[0]?.weight ?? 0;
              const t1Pct = isNormalPool && t1Weight > 0 ? (100 * t1Weight) / sideTotal : null;
              return (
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
                        {formatModGroup(g.group)}
                      </span>
                      {g.is_desecrated && <span className="badge badge-desecrated">Desecrated</span>}
                      {g.is_bloodforged && <span className="badge badge-bloodforged">Bloodforged</span>}
                    </div>
                    <div className="num" style={{ fontSize: 11, color: "var(--muted)", marginTop: 2 }}>
                      {g.tiers.length}T · T1 req {g.tiers[0]?.required_level ?? 0} · w={g.total_weight}
                      {rollPct !== null && (
                        <>
                          {" "}· <span style={{ color: "var(--text)" }}>{rollPct.toFixed(1)}%</span>
                          {t1Pct !== null && (
                            <span style={{ color: "var(--gold)" }}> (T1 {t1Pct < 0.1 ? t1Pct.toFixed(3) : t1Pct.toFixed(2)}%)</span>
                          )}
                        </>
                      )}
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
              );
            })}
          </div>
        </div>

        {/* Crafting Strategy Mode (1-Click Presets + Collapsible Advanced Drawer) */}
        <div className="card">
          <div className="card-header">
            <h3 className="card-title">
              Crafting Tools{" "}
              {isTabletBase && <span className="badge badge-crafted" style={{ marginLeft: 4 }}>2P / 2S Tablet</span>}
            </h3>
            <span style={{ fontSize: 11, color: "var(--muted)" }}>
              Solver auto-picks cheapest
            </span>
          </div>

          {!isTabletBase ? (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 6, marginBottom: 8 }}>
              <button
                className={`chip ${methodMode === "auto" ? "on" : ""}`}
                style={{ padding: "6px 7px", textAlign: "center" }}
                onClick={() => applyMethodMode("auto")}
                title="Recommended: all standard PoE2 1.0 orbs, Omens, Desecration, Fracturing Orb & Essences — solver automatically ignores overpriced ones"
              >
                <div style={{ fontWeight: 700, fontSize: 11.5 }}>Auto / Endgame</div>
                <div style={{ fontSize: 10, opacity: 0.78 }}>Recommended</div>
              </button>
              <button
                className={`chip ${methodMode === "budget" ? "on" : ""}`}
                style={{ padding: "6px 7px", textAlign: "center" }}
                onClick={() => applyMethodMode("budget")}
                title="Simple cheap crafting: basic & greater orbs + Desecration + Essences (no multi-divine Omens)"
              >
                <div style={{ fontWeight: 700, fontSize: 11.5 }}>Budget / Simple</div>
                <div style={{ fontSize: 10, opacity: 0.78 }}>No div Omens</div>
              </button>
              <button
                className={`chip ${methodMode === "full" ? "on" : ""}`}
                style={{ padding: "6px 7px", textAlign: "center" }}
                onClick={() => applyMethodMode("full")}
                title="Includes PoE2 1.0 Conquerors mechanics: Forgemarks, Sanguar Upgrade, Bloodvial Reforge"
              >
                <div style={{ fontWeight: 700, fontSize: 11.5 }}>Full 1.0</div>
                <div style={{ fontSize: 10, opacity: 0.78 }}>+ Forgemarks</div>
              </button>
            </div>
          ) : (
            <div style={{ fontSize: 11.5, color: "var(--muted)", marginBottom: 8 }}>
              Precursor Tablets automatically restrict to legal 2P/2S Tablet orbs.
            </div>
          )}

          <button
            className="recovery-toggle"
            style={{
              border: "1px solid var(--border)",
              borderRadius: 7,
              marginBottom: showAdvancedMethods ? 8 : 0,
            }}
            onClick={() => setShowAdvancedMethods((v) => !v)}
          >
            <span style={{ display: "inline-flex", alignItems: "center", gap: 5 }}>
              {showAdvancedMethods ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
              Advanced: Customize individual orbs &amp; essences ({spec.enabled_methods.length} methods
              {spec.essences.length > 0 ? `, ${spec.essences.length} essences` : ""})
            </span>
          </button>

          {showAdvancedMethods && (
            <div>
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
                <div style={{ marginTop: 10 }}>
                  <div style={{ fontSize: 11.5, fontWeight: 600, marginBottom: 5 }}>
                    Compatible Essences for {spec.base_item} ({spec.essences.length} active)
                  </div>
                  <div className="chip-grid" style={{ maxHeight: 130, overflowY: "auto" }}>
                    {baseMods.essences.map((ess) => (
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

              <div
                style={{
                  marginTop: 10,
                  paddingTop: 8,
                  borderTop: "1px solid var(--border)",
                  display: "flex",
                  alignItems: "center",
                  gap: 6,
                  flexWrap: "wrap",
                }}
              >
                <span style={{ fontSize: 11.5, color: "var(--muted)", fontWeight: 600 }}>
                  Solver:
                </span>
                {(
                  [
                    {
                      id: "auto",
                      label: "Auto",
                      tip: "Late-Ref for 3+ target or capped PoE2 crafts; exact BFS for small crafts",
                    },
                    {
                      id: "late_refinement",
                      label: "Late-Ref",
                      tip: "Phase 2: Price-Conditioned Late-Milestone Refinement (coarse-to-fine LAO*)",
                    },
                    {
                      id: "lao_star",
                      label: "LAO*",
                      tip: "Phase 1: Always run Heuristic-Steered LAO* SSP solver",
                    },
                    {
                      id: "bfs",
                      label: "BFS",
                      tip: "Always run breadth-first graph expansion + Policy Iteration",
                    },
                  ] as const
                ).map((opt) => (
                  <button
                    key={opt.id}
                    className={`chip ${solverMode === opt.id ? "on" : ""}`}
                    style={{ padding: "2px 8px", fontSize: 11 }}
                    title={opt.tip}
                    onClick={() => setSolverMode(opt.id)}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          )}

          <div style={{ marginTop: 12, display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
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
              disabled={
                solving ||
                (spec.goal.all_of.length === 0 && (spec.goal.at_least_groups?.length ?? 0) === 0)
              }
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
              {solving ? `Solving ${spec.base_item}…` : "Visual MDP Craft Planner"}
            </div>
            <div>
              {solving ? (
                <>
                  Running exact Stochastic Shortest Path optimization (
                  <strong>{computeMode === "wasm" ? "Client WASM Web Worker" : "Late-Ref / LAO*"}</strong>
                  ) across {spec.buy_in_bases.length} buy-in base
                  {spec.buy_in_bases.length === 1 ? "" : "s"}…
                </>
              ) : (
                <>
                  Configure your base, pick target mods from the RePoE catalog, toggle PoE2 1.0.0
                  crafting mechanics, and click <strong>Solve Optimal Policy</strong> to compute exact
                  EV, buy-in comparison, currency shopping list, and step-by-step playbook.
                </>
              )}
            </div>
          </div>
        ) : (
          <>
            {priceVersion !== solvedPriceVersion && (
              <div
                className="warn-box"
                style={{
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 10,
                }}
              >
                <span>
                  Live prices changed since this craft was solved — costs below may be stale.
                </span>
                <button className="btn btn-sm btn-primary" disabled={solving} onClick={handleSolve}>
                  <Play size={12} /> Re-solve Now
                </button>
              </div>
            )}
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
                <div
                  className="kpi-label"
                  style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 6 }}
                >
                  <span>Optimal Total EV</span>
                  {solution.entries[0]?.state_capped && (
                    <button
                      type="button"
                      className="badge"
                      disabled={solving}
                      onClick={() =>
                        handleRaiseCapAndSolve(Math.max(25000, solution.entries[0].states * 2))
                      }
                      style={{
                        fontSize: 10,
                        padding: "1px 6px",
                        fontWeight: 700,
                        cursor: "pointer",
                        background: "rgba(251, 191, 36, 0.16)",
                        borderColor: "rgba(251, 191, 36, 0.55)",
                        color: "var(--warn)",
                      }}
                      title={`State graph hit the ${solution.entries[0].states.toLocaleString()}-state cap — EV may be an upper bound. Click to re-solve with a higher state cap.`}
                    >
                      ⚠ Capped · Raise Cap
                    </button>
                  )}
                </div>
                <div className="kpi-value num">{formatShort(solution.optimal_total_ev, prices)}</div>
                <div className="kpi-sub num">
                  {formatMulti(solution.optimal_total_ev, prices)}
                  {solution.entries[0]?.state_capped && (
                    <span style={{ color: "var(--warn)", marginLeft: 6 }}>
                      (hit {solution.entries[0].states.toLocaleString()}-state cap)
                    </span>
                  )}
                </div>
              </div>
              <div className="kpi">
                <div className="kpi-label">Best Starting Base</div>
                <div
                  className="kpi-value"
                  style={{ fontSize: 14, color: "var(--text)", overflowWrap: "anywhere", lineHeight: 1.3 }}
                >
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
                <div
                  className="kpi-value num"
                  style={{
                    color: "var(--good)",
                    display: "flex",
                    alignItems: "center",
                    gap: 6,
                    flexWrap: "wrap",
                  }}
                >
                  <span>{solution.solve_ms.toFixed(0)} ms</span>
                  {solution.compute_backend === "wasm" && (
                    <span
                      className="badge num"
                      style={{
                        fontSize: 10,
                        padding: "1px 6px",
                        fontWeight: 700,
                        background: "rgba(52, 211, 153, 0.16)",
                        borderColor: "rgba(52, 211, 153, 0.45)",
                        color: "var(--good)",
                      }}
                      title="Solved 100% locally in your browser Web Worker via Rust WebAssembly (zero server compute)"
                    >
                      Client WASM
                    </span>
                  )}
                  {(() => {
                    const activeEntry: BuyInEntrySummary | undefined = solution.entries[0];
                    if (!activeEntry) return null;
                    const isLateRef = activeEntry.solver_engine === "late_refinement";
                    const isLao = activeEntry.solver_engine === "lao_star";
                    const engineTag = isLateRef ? "Smart Search" : isLao ? "LAO*" : "Exact BFS";
                    const label =
                      (isLateRef || isLao) && activeEntry.envelope_states != null
                        ? `${engineTag} · ${activeEntry.states.toLocaleString()} states`
                        : `${engineTag} · ${activeEntry.states.toLocaleString()} states`;
                    const title = isLateRef
                      ? `Phase 2 Price-Conditioned Late-Milestone Refinement (${(activeEntry.expanded_states ?? activeEntry.states).toLocaleString()} expanded, ${activeEntry.envelope_states?.toLocaleString() ?? "?"} optimal envelope, ${activeEntry.states.toLocaleString()} closed graph states)`
                      : isLao
                        ? `Heuristic-Steered LAO* SSP solver (${(activeEntry.expanded_states ?? activeEntry.states).toLocaleString()} expanded, ${activeEntry.envelope_states?.toLocaleString() ?? "?"} optimal envelope, ${activeEntry.states.toLocaleString()} closed graph states)`
                        : `Exact BFS + Policy Iteration (${activeEntry.states.toLocaleString()} states)`;
                    return (
                      <span
                        className={`badge num ${
                          isLateRef ? "" : isLao ? "badge-crafted" : "badge-tier"
                        }`}
                        style={{
                          fontSize: 10,
                          padding: "1px 6px",
                          fontWeight: 600,
                          ...(isLateRef
                            ? {
                                background: "rgba(167, 139, 250, 0.16)",
                                borderColor: "rgba(167, 139, 250, 0.42)",
                                color: "#c4b5fd",
                              }
                            : {}),
                        }}
                        title={title}
                      >
                        {label}
                      </span>
                    );
                  })()}
                </div>
                <div className="kpi-sub" title={solution.pruned_methods?.join(" | ") || solution.goal}>
                  {solution.pruned_methods && solution.pruned_methods.length > 0 ? (
                    <span style={{ color: "var(--crafted)" }}>
                      Skipped {solution.pruned_methods.length} unprofitable method
                      {solution.pruned_methods.length === 1 ? "" : "s"} (hover for details)
                    </span>
                  ) : (
                    spec.goal.all_of
                      .map((t) => `${formatModGroup(t.group)} ≤T${t.tier_max}`)
                      .join(" + ") || solution.goal
                  )}
                </div>
              </div>
            </div>

            {/* Sub-Tabs for Clean, Scannable Results */}
            <div className="subtabs">
              <button
                className={`subtab-btn ${resultsTab === "playbook" ? "active" : ""}`}
                onClick={() => setResultsTab("playbook")}
              >
                <BookOpen size={14} />
                Crafting Playbook
                <span className="subtab-count">{solution.playbook.length}</span>
              </button>
              <button
                className={`subtab-btn ${resultsTab === "snipes" ? "active" : ""}`}
                onClick={() => setResultsTab("snipes")}
              >
                <ShoppingBag size={14} />
                Trade Snipes &amp; Buy-Ins
                <span className="subtab-count">{solution.flip_opportunities.length}</span>
              </button>
              <button
                className={`subtab-btn ${resultsTab === "cost" ? "active" : ""}`}
                onClick={() => setResultsTab("cost")}
              >
                <BarChart3 size={14} />
                Cost &amp; Shopping List
              </button>
            </div>

            {/* TAB 1: STEP-BY-STEP CRAFTING PLAYBOOK */}
            {resultsTab === "playbook" && (
              <div className="card card-gold">
                <div className="card-header">
                  <div>
                    <h3 className="card-title">
                      <BookOpen size={15} color="var(--gold)" /> Step-by-Step Crafting Playbook
                    </h3>
                    <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 2 }}>
                      Match your item&apos;s current mods &amp; affix slots on the left, then click the highlighted action.
                    </div>
                  </div>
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
                      checked={showRawStates}
                      onChange={(e) => setShowRawStates(e.target.checked)}
                    />
                    Raw solver IDs
                  </label>
                </div>

                {/* Start Here Callout */}
                <div className="playbook-start-banner">
                  <div>
                    <div
                      style={{
                        fontSize: 11,
                        textTransform: "uppercase",
                        letterSpacing: "0.05em",
                        color: "var(--gold)",
                        fontWeight: 700,
                      }}
                    >
                      Start Here · Optimal Route
                    </div>
                    <div style={{ fontSize: 13.5, marginTop: 2 }}>
                      Start on <strong>{solution.optimal_entry}</strong>
                      {solution.entries[0]?.first_action && (
                        <>
                          {" "}→ First click:{" "}
                          <strong style={{ color: "var(--gold-bright)" }}>
                            {solution.entries[0].first_action}
                          </strong>
                        </>
                      )}
                    </div>
                    <div style={{ fontSize: 11.5, color: "var(--muted)", marginTop: 3 }}>
                      Avg{" "}
                      <strong className="num" style={{ color: "var(--text)" }}>
                        {(solution.expected_steps ?? solution.risk_neutral.avg_steps).toFixed(0)} total clicks
                      </strong>{" "}
                      across misses &amp; recovery plays (expected total:{" "}
                      <strong className="num" style={{ color: "var(--gold-bright)" }}>
                        {formatShort(solution.optimal_total_ev, prices)}
                      </strong>
                      ). Main path below traces the clean hit-by-hit route.
                    </div>
                  </div>
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {onSendToEmulator && (
                      <button
                        className="btn btn-sm"
                        onClick={() => onSendToEmulator(craftTitle, spec, repoeDir)}
                        title="Test this craft in the interactive Craft Emulator sandbox with live MDP Coach"
                      >
                        <FlaskConical size={12} /> Test in Emulator
                      </button>
                    )}
                    <button
                      className="btn btn-sm btn-primary"
                      onClick={() => onSendToCompanion(craftTitle, spec, repoeDir)}
                      title="Craft live with Ctrl+C item paste for instant exact next-click advice"
                    >
                      <Zap size={12} /> Craft Live (Ctrl+C)
                    </button>
                  </div>
                </div>

                {/* Phase-Grouped Steps */}
                <PlaybookPhases
                  rows={solution.playbook}
                  totalTargets={
                    spec.goal.all_of.length +
                    (spec.goal.at_least_groups ?? []).reduce((acc, g) => acc + g.k, 0)
                  }
                  prices={prices}
                  showRawStates={showRawStates}
                />
              </div>
            )}

            {/* TAB 2: TRADE SNIPES, FLIPS & BUY-IN COMPARISON */}
            {resultsTab === "snipes" && (
              <>
                <div className="card card-gold">
                  <div className="card-header" style={{ alignItems: "flex-start" }}>
                    <div>
                      <h3 className="card-title">
                        <ShoppingBag size={15} color="var(--gold)" /> PoE2 Trade Base Snipes &amp; Flips
                      </h3>
                      <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 2 }}>
                        Skip the hard early rolls by buying a half-finished base on PoE2 Trade. Enter your expected
                        sell price to see the max you can pay and still profit.
                      </div>
                    </div>
                    <div
                      style={{
                        display: "flex",
                        alignItems: "center",
                        gap: 7,
                        flexShrink: 0,
                        background: "var(--bg-card)",
                        padding: "5px 9px",
                        borderRadius: 8,
                        border: "1px solid var(--border)",
                      }}
                    >
                      <span style={{ fontSize: 11.5, color: "var(--muted)" }}>Expected Sell (d):</span>
                      <input
                        type="number"
                        step="0.5"
                        style={{ width: 74, padding: "3px 7px", fontSize: 12.5, fontWeight: 700 }}
                        value={targetSellPrice}
                        onChange={(e) => setTargetSellPrice(e.target.value)}
                      />
                    </div>
                  </div>

                  {/* Side-Difficulty Verdict */}
                  {solution.side_analysis && (() => {
                    const sa = solution.side_analysis;
                    const maxEv = Math.max(sa.finish_prefixes_ev, sa.finish_suffixes_ev, 0.01);
                    const pPct = Math.round((sa.finish_prefixes_ev / maxEv) * 100);
                    const sPct = Math.round((sa.finish_suffixes_ev / maxEv) * 100);
                    return (
                      <div
                        style={{
                          padding: "11px 13px",
                          borderRadius: 9,
                          background: "rgba(212, 168, 83, 0.08)",
                          border: "1px solid var(--border-gold)",
                          marginBottom: 12,
                        }}
                      >
                        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8, flexWrap: "wrap" }}>
                          <span style={{ fontWeight: 700, fontSize: 13.5, color: "var(--gold-bright)" }}>
                            {sa.recommended_buy_side}
                          </span>
                          <span className="badge badge-tier-1">
                            {sa.harder_side === "Balanced"
                              ? "Balanced sides"
                              : `${sa.harder_side} ${sa.difficulty_ratio.toFixed(1)}× harder`}
                          </span>
                        </div>
                        <div style={{ color: "var(--text)", fontSize: 12.5, marginTop: 4 }}>
                          {sa.summary}
                        </div>
                        <div className="side-compare-grid">
                          <div className="side-compare-box">
                            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 5 }}>
                              <span style={{ color: "var(--muted)" }}>If you buy Suffixes &amp; craft Prefixes</span>
                              <strong className="num">{formatShort(sa.finish_prefixes_ev, prices)}</strong>
                            </div>
                            <div className="bar-track">
                              <div className="bar-fill" style={{ width: `${pPct}%`, background: "var(--prefix)" }} />
                            </div>
                          </div>
                          <div className="side-compare-box">
                            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12, marginBottom: 5 }}>
                              <span style={{ color: "var(--muted)" }}>If you buy Prefixes &amp; craft Suffixes</span>
                              <strong className="num">{formatShort(sa.finish_suffixes_ev, prices)}</strong>
                            </div>
                            <div className="bar-track">
                              <div className="bar-fill" style={{ width: `${sPct}%`, background: "var(--suffix)" }} />
                            </div>
                          </div>
                        </div>
                      </div>
                    );
                  })()}

                  {/* Trade Snipe Cards */}
                  {solution.flip_opportunities.length === 0 ? (
                    <div style={{ fontSize: 12.5, color: "var(--muted)", padding: "8px 0" }}>
                      No intermediate partial bases beat your current starting base by more than 0.05d.
                    </div>
                  ) : (
                    <div style={{ display: "flex", flexDirection: "column", gap: 9 }}>
                      {solution.flip_opportunities.slice(0, 6).map((f, idx) => {
                        const sellNum = parseFloat(targetSellPrice);
                        const maxPayAtSell = Number.isFinite(sellNum)
                          ? sellNum - f.remaining_craft_ev
                          : NaN;
                        const openP = (f.max_p ?? 3) - (f.filled_p ?? 0);
                        const openS = (f.max_s ?? 3) - (f.filled_s ?? 0);
                        return (
                          <div key={`${f.state_label}-${idx}`} className="snipe-card">
                            {/* Left: What to search on Trade */}
                            <div style={{ minWidth: 0 }}>
                              <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 6, flexWrap: "wrap" }}>
                                <span
                                  className={`badge ${
                                    f.has_fractured_target ? "badge-fractured" : "badge-tier-1"
                                  }`}
                                >
                                  {f.category_badge || `${f.hits} Target${f.hits === 1 ? "" : "s"}`}
                                </span>
                                <span style={{ fontSize: 11.5, color: "var(--muted)" }}>
                                  Search PoE2 Trade for:
                                </span>
                              </div>
                              <StateModPills
                                modTags={f.mod_tags}
                                statusFlags={f.status_flags}
                                filledP={f.filled_p}
                                maxP={f.max_p}
                                filledS={f.filled_s}
                                maxS={f.max_s}
                                fallbackLabel={f.state_label}
                                showSlotRequirement
                                openP={openP}
                                openS={openS}
                              />
                            </div>

                            {/* Middle: Clear Price Limits */}
                            <div className="snipe-price-grid">
                              <div
                                className="snipe-metric"
                                title={`Cheaper than crafting from scratch (${formatShort(solution.optimal_total_ev, prices)} total EV)`}
                              >
                                <div className="snipe-metric-label">Beats Scratch</div>
                                <div className="snipe-metric-val num" style={{ color: "var(--gold-bright)" }}>
                                  &lt; {formatShort(f.max_buy_price_at_breakeven, prices)}
                                </div>
                              </div>
                              <div
                                className="snipe-metric"
                                title={`Target sell (${targetSellPrice || "?"}d) minus remaining craft EV (${formatShort(f.remaining_craft_ev, prices)})`}
                              >
                                <div className="snipe-metric-label">Max Buy @ {targetSellPrice || "?"}d</div>
                                <div
                                  className="snipe-metric-val num"
                                  style={{
                                    color:
                                      Number.isFinite(maxPayAtSell) && maxPayAtSell > 0
                                        ? "var(--good)"
                                        : "var(--bad)",
                                  }}
                                >
                                  {Number.isFinite(maxPayAtSell)
                                    ? maxPayAtSell > 0
                                      ? `≤ ${formatShort(maxPayAtSell, prices)}`
                                      : "No Margin"
                                    : "—"}
                                </div>
                              </div>
                            </div>

                            {/* Right: Finish EV + Next Click + Direct PoE2 Trade Link */}
                            <div style={{ fontSize: 12, textAlign: "right", display: "flex", flexDirection: "column", alignItems: "flex-end", gap: 6 }}>
                              <div>
                                <div style={{ color: "var(--muted)", fontSize: 11 }}>
                                  Cost to finish:{" "}
                                  <strong className="num" style={{ color: "var(--text)" }}>
                                    {formatShort(f.remaining_craft_ev, prices)}
                                  </strong>
                                </div>
                                <div style={{ marginTop: 2, fontWeight: 600, color: "var(--gold-bright)" }}>
                                  → {f.best_first_action}
                                </div>
                              </div>

                              <div style={{ display: "flex", gap: 5, flexWrap: "wrap", justifyContent: "flex-end" }}>
                                <button
                                  className="btn btn-sm btn-primary"
                                  disabled={tradeLoadingKey !== null}
                                  onClick={() => void openTradeForSnipe(`snipe-cap-${idx}`, f, true)}
                                  title="Open live PoE2 Trade2 search filtered to this base, mods, open slots, and buyout below breakeven"
                                >
                                  <ExternalLink size={11} />
                                  {tradeLoadingKey === `snipe-cap-${idx}`
                                    ? "Opening..."
                                    : `Trade < ${formatShort(f.max_buy_price_at_breakeven, prices)}`}
                                </button>
                                <button
                                  className="btn btn-sm"
                                  disabled={tradeLoadingKey !== null}
                                  onClick={() => void openTradeForSnipe(`snipe-all-${idx}`, f, false)}
                                  title="Open PoE2 Trade2 search for all matching Instant Buyout listings (no price cap)"
                                >
                                  All ↗
                                </button>
                              </div>

                              {(tradeLinks[`snipe-cap-${idx}`] || tradeLinks[`snipe-all-${idx}`]) && (() => {
                                const tl = tradeLinks[`snipe-cap-${idx}`] ?? tradeLinks[`snipe-all-${idx}`];
                                const tooltipParts = [
                                  tl.mapped_filters.join(" · "),
                                  tl.raw_lowest_price ? `Raw lowest: ${tl.raw_lowest_price}` : "",
                                  tl.sample_prices?.length ? `Samples: ${tl.sample_prices.join(", ")}` : "",
                                ].filter(Boolean);
                                return (
                                  <div style={{ display: "flex", flexDirection: "column", alignItems: "flex-end", gap: 3 }}>
                                    <a
                                      href={tl.url}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="badge badge-desecrated num"
                                      style={{ textDecoration: "none", cursor: "pointer" }}
                                      title={tooltipParts.join("\n")}
                                      onClick={(e) => {
                                        if (isTauriDesktop()) {
                                          e.preventDefault();
                                          void api.openExternalUrl(tl.url);
                                        }
                                      }}
                                    >
                                      {tl.total} listed{tl.cheapest_price ? ` · min ${tl.cheapest_price}` : ""} ↗
                                    </a>
                                    {tl.price_fixer_warning && (
                                      <span
                                        className="badge"
                                        style={{
                                          background: "rgba(251, 191, 36, 0.14)",
                                          borderColor: "rgba(251, 191, 36, 0.42)",
                                          color: "var(--warn)",
                                          fontSize: 10,
                                          padding: "1px 6px",
                                        }}
                                        title={`${tl.price_fixer_warning}${tl.raw_lowest_price ? ` (raw lowball: ${tl.raw_lowest_price})` : ""}`}
                                      >
                                        ⚠ outlier skipped
                                      </span>
                                    )}
                                  </div>
                                );
                              })()}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>

                {/* Buy-in Comparison */}
                <div className="card">
                  <div className="card-header">
                    <div>
                      <h3 className="card-title">Configured Buy-In Bases Comparison</h3>
                      <div style={{ fontSize: 12, color: "var(--muted)", marginTop: 2 }}>
                        Direct EV comparison of every starting base configured in this craft profile.
                      </div>
                    </div>
                    <button
                      className="btn btn-sm"
                      onClick={() => setShowBuyInEditor(true)}
                      title="Open visual editor to modify buy-in costs, rarities, and fractured/pre-rolled mods"
                    >
                      <Layers size={12} /> Edit Buy-Ins ({spec.buy_in_bases.length})
                    </button>
                  </div>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Starting Base</th>
                        <th>Buy Cost</th>
                        <th>Craft EV</th>
                        <th>Total EV</th>
                        <th>Graph Size</th>
                        <th>First Action</th>
                      </tr>
                    </thead>
                    <tbody>
                      {solution.entries.map((e, i) => (
                        <tr key={e.name} className={i === 0 ? "best-row" : ""}>
                          <td style={{ fontWeight: i === 0 ? 700 : 500 }}>
                            <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap" }}>
                              <span>{e.name}</span>
                              {i === 0 && (
                                <span className="badge badge-tier-1">
                                  Best EV
                                </span>
                              )}
                              <button
                                className="btn btn-sm"
                                style={{ padding: "2px 7px", fontSize: 10.5 }}
                                disabled={tradeLoadingKey !== null}
                                onClick={() => void openTradeForBuyIn(`buyin-${i}`, e.name)}
                                title="Search this exact starting base on PoE2 Trade2 (Instant Buyout)"
                              >
                                <ExternalLink size={10} />
                                {tradeLoadingKey === `buyin-${i}` ? "..." : "Trade"}
                              </button>
                              {tradeLinks[`buyin-${i}`] && (() => {
                                const tl = tradeLinks[`buyin-${i}`];
                                const tooltipParts = [
                                  tl.mapped_filters.join(" · "),
                                  tl.raw_lowest_price ? `Raw lowest: ${tl.raw_lowest_price}` : "",
                                  tl.sample_prices?.length ? `Samples: ${tl.sample_prices.join(", ")}` : "",
                                ].filter(Boolean);
                                return (
                                  <>
                                    <a
                                      href={tl.url}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="badge badge-desecrated num"
                                      style={{ textDecoration: "none", fontSize: 10.5, cursor: "pointer" }}
                                      title={tooltipParts.join("\n")}
                                      onClick={(e) => {
                                        if (isTauriDesktop()) {
                                          e.preventDefault();
                                          void api.openExternalUrl(tl.url);
                                        }
                                      }}
                                    >
                                      {tl.total} listed
                                      {tl.cheapest_price ? ` · ${tl.cheapest_price}` : ""} ↗
                                    </a>
                                    {tl.price_fixer_warning && (
                                      <span
                                        className="badge"
                                        style={{
                                          background: "rgba(251, 191, 36, 0.14)",
                                          borderColor: "rgba(251, 191, 36, 0.42)",
                                          color: "var(--warn)",
                                          fontSize: 10,
                                          padding: "1px 6px",
                                        }}
                                        title={`${tl.price_fixer_warning}${tl.raw_lowest_price ? ` (raw lowball: ${tl.raw_lowest_price})` : ""}`}
                                      >
                                        ⚠ outlier skipped
                                      </span>
                                    )}
                                  </>
                                );
                              })()}
                            </div>
                          </td>
                          <td className="num">{e.buy_cost.toFixed(2)}d</td>
                          <td className="num">{e.craft_ev.toFixed(2)}d</td>
                          <td className="num" style={{ color: i === 0 ? "var(--gold-bright)" : "var(--text)" }}>
                            {formatMulti(e.total_ev, prices)}
                          </td>
                          <td className="num" style={{ color: "var(--muted)" }}>
                            {(() => {
                              const isLateRef = e.solver_engine === "late_refinement";
                              const isLao = e.solver_engine === "lao_star";
                              const engineTag = isLateRef ? "Late-Ref" : isLao ? "LAO*" : "BFS";
                              return (
                                <>
                                  <span
                                    className={`badge ${
                                      isLateRef ? "" : isLao ? "badge-crafted" : "badge-tier"
                                    }`}
                                    style={{
                                      marginRight: 6,
                                      fontSize: 10,
                                      padding: "1px 5px",
                                      ...(isLateRef
                                        ? {
                                            background: "rgba(167, 139, 250, 0.16)",
                                            borderColor: "rgba(167, 139, 250, 0.42)",
                                            color: "#c4b5fd",
                                          }
                                        : {}),
                                    }}
                                    title={
                                      isLateRef || isLao
                                        ? `${engineTag} (${(e.expanded_states ?? e.states).toLocaleString()} expanded · ${e.envelope_states?.toLocaleString() ?? "?"} env / ${e.states.toLocaleString()} states)`
                                        : `BFS (${e.states.toLocaleString()} states)`
                                    }
                                  >
                                    {engineTag}
                                  </span>
                                  {(isLateRef || isLao) && e.envelope_states != null
                                    ? `${e.envelope_states.toLocaleString()} env / ${e.states.toLocaleString()}`
                                    : e.states.toLocaleString()}
                                </>
                              );
                            })()}
                            {e.state_capped && (
                              <button
                                className="badge"
                                style={{
                                  marginLeft: 6,
                                  background: "rgba(251, 191, 36, 0.16)",
                                  borderColor: "rgba(251, 191, 36, 0.45)",
                                  color: "var(--warn)",
                                  cursor: "pointer",
                                }}
                                onClick={() => handleRaiseCapAndSolve(Math.max(25000, e.states * 3))}
                                title="This entry hit the State Cap before exploring deeper branches (like self-fracturing). Click to raise State Cap and re-solve."
                              >
                                Capped · Raise
                              </button>
                            )}
                          </td>
                          <td>{e.first_action}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </>
            )}

            {/* TAB 3: COST DISTRIBUTION & SHOPPING LIST */}
            {resultsTab === "cost" && (
              <div className="card">
                <div className="card-header">
                  <h3 className="card-title">Cost Distribution &amp; Shopping List</h3>
                </div>
                <RiskChart
                  buyCost={solution.optimal_buy_cost}
                  exactCraftEv={solution.optimal_craft_ev}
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
            )}
          </>
        )}
      </div>
      <BuyInEditorModal
        open={showBuyInEditor}
        onClose={() => setShowBuyInEditor(false)}
        spec={spec}
        baseMods={baseMods}
        prices={prices}
        onApplyAndSolve={handleApplyBuyIns}
      />
    </div>
  );
}

function StateModPills({
  modTags,
  statusFlags,
  filledP,
  maxP,
  filledS,
  maxS,
  rarity,
  fallbackLabel,
  showSlotRequirement,
  openP,
  openS,
}: {
  modTags?: StateModTag[];
  statusFlags?: string[];
  filledP?: number;
  maxP?: number;
  filledS?: number;
  maxS?: number;
  rarity?: string;
  fallbackLabel: string;
  showSlotRequirement?: boolean;
  openP?: number;
  openS?: number;
}) {
  const hasStructured = modTags !== undefined && filledP !== undefined && filledS !== undefined;
  if (!hasStructured) {
    return <div className="num" style={{ fontSize: 11.5 }}>{fallbackLabel}</div>;
  }

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
      <div className="mod-pill-list">
        {rarity && rarity !== "Rare" && (
          <span className="badge badge-crafted">{rarity}</span>
        )}
        {modTags.length === 0 ? (
          <span style={{ fontSize: 12, color: "var(--muted)", fontStyle: "italic" }}>
            No target mods hit yet
          </span>
        ) : (
          modTags.map((m, idx) => (
            <span
              key={`${m.group}-${idx}`}
              className={`mod-pill ${
                m.blocked
                  ? "blocked"
                  : m.fractured
                    ? "fractured"
                    : m.desecrated
                      ? "desecrated"
                      : ""
              }`}
              title={m.group}
            >
              <span
                className={`badge ${m.side === "suffix" ? "badge-suffix" : "badge-prefix"}`}
                style={{ padding: "0 5px", fontSize: 10 }}
              >
                {m.side === "suffix" ? "S" : "P"}
              </span>
              {m.blocked ? (
                <span>Wrong tier: {formatModGroup(m.group)}</span>
              ) : (
                <span>
                  {formatModGroup(m.group)} ≤T{m.tier_max}
                </span>
              )}
              {m.fractured && (
                <span style={{ fontSize: 10, opacity: 0.9 }}>· Frac</span>
              )}
              {m.desecrated && (
                <span style={{ fontSize: 10, opacity: 0.9 }}>· Desec</span>
              )}
              {m.crafted && (
                <span style={{ fontSize: 10, opacity: 0.9 }}>· Craft</span>
              )}
            </span>
          ))
        )}

        {showSlotRequirement ? (
          <>
            {(openP ?? 0) > 0 && (
              <span className="badge badge-prefix">Open Prefix</span>
            )}
            {(openS ?? 0) > 0 && (
              <span className="badge badge-suffix">Open Suffix</span>
            )}
          </>
        ) : (
          <span className="badge badge-tier num">
            {filledP}/{maxP ?? 3}P · {filledS}/{maxS ?? 3}S
          </span>
        )}
      </div>

      {statusFlags && statusFlags.length > 0 && (
        <div style={{ fontSize: 11.5, color: "var(--muted)" }}>
          {statusFlags.join(" · ")}
        </div>
      )}
    </div>
  );
}

function PlaybookPhases({
  rows,
  totalTargets,
  prices,
  showRawStates,
}: {
  rows: PlaybookRow[];
  totalTargets: number;
  prices: PriceSnapshot | null;
  showRawStates: boolean;
}) {
  const [expandedPhases, setExpandedPhases] = useState<Record<number, boolean>>({});

  const grouped = useMemo(() => {
    const map = new Map<number, PlaybookRow[]>();
    for (const r of rows) {
      const list = map.get(r.milestone_hits) ?? [];
      list.push(r);
      map.set(r.milestone_hits, list);
    }
    return Array.from(map.entries())
      .sort((a, b) => a[0] - b[0])
      .map(([hits, phaseRows]) => {
        const startIdx = phaseRows.findIndex((r) => r.is_start);
        const mainRow = startIdx >= 0 ? phaseRows[startIdx] : phaseRows[0];
        const recoveryRows = phaseRows.filter((r) => r !== mainRow);
        return { hits, mainRow, recoveryRows };
      });
  }, [rows]);

  if (grouped.length === 0) {
    return <div style={{ color: "var(--muted)", fontSize: 12.5 }}>No reachable crafting steps found.</div>;
  }

  const togglePhase = (hits: number) => {
    setExpandedPhases((prev) => ({ ...prev, [hits]: !prev[hits] }));
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
      {grouped.map(({ hits, mainRow, recoveryRows }, phaseIdx) => {
        const isExpanded = !!expandedPhases[hits];
        const nextPhase = grouped[phaseIdx + 1];
        return (
          <div key={hits}>
            <div className="phase-block">
              <div className="phase-header">
                <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                  <span className="badge badge-tier-1">Step {phaseIdx + 1}</span>
                  <span>
                    {hits === 0
                      ? `0 of ${totalTargets} Targets Hit — Roll Your First Target`
                      : `${hits} of ${totalTargets} Target${hits === 1 ? "" : "s"} Hit`}
                  </span>
                </div>
                <span className="num" style={{ fontSize: 12, color: "var(--gold-bright)", fontWeight: 700 }}>
                  {formatShort(mainRow.remaining_ev, prices)} avg left
                </span>
              </div>

              {/* Main Happy-Path Row */}
              <div className={`step-row ${mainRow.is_start ? "start-row" : ""}`}>
                <div style={{ minWidth: 0 }}>
                  <div
                    style={{
                      fontSize: 10.5,
                      fontWeight: 700,
                      textTransform: "uppercase",
                      letterSpacing: "0.04em",
                      color: mainRow.is_start ? "var(--gold)" : "var(--good)",
                      marginBottom: 4,
                    }}
                  >
                    {mainRow.is_start ? "Starting State" : "Clean Main Path"}
                  </div>
                  <StateModPills
                    modTags={mainRow.mod_tags}
                    statusFlags={mainRow.status_flags}
                    filledP={mainRow.filled_p}
                    maxP={mainRow.max_p}
                    filledS={mainRow.filled_s}
                    maxS={mainRow.max_s}
                    rarity={mainRow.rarity}
                    fallbackLabel={mainRow.state_label}
                  />
                  {showRawStates && (
                    <div className="num" style={{ fontSize: 10.5, color: "var(--muted)", marginTop: 4 }}>
                      {mainRow.state_label}
                    </div>
                  )}
                </div>

                <div>
                  <div className="step-action-pill">{mainRow.action_name}</div>
                  <div style={{ fontSize: 11.5, color: "var(--muted)", marginTop: 4 }}>
                    {mainRow.note}
                  </div>
                </div>

                <div style={{ textAlign: "right" }}>
                  <div style={{ fontSize: 10.5, color: "var(--muted)", textTransform: "uppercase" }}>
                    Avg Left
                  </div>
                  <div className="num" style={{ fontSize: 15, fontWeight: 700, color: "var(--gold-bright)" }}>
                    {formatShort(mainRow.remaining_ev, prices)}
                  </div>
                </div>
              </div>

              {/* Collapsible Recovery / Miss Branches Drawer */}
              {recoveryRows.length > 0 && (
                <div className="recovery-drawer">
                  <button
                    className="recovery-toggle"
                    onClick={() => togglePhase(hits)}
                  >
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                      {isExpanded ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                      <span>
                        If an orb misses, fills junk, or rolls a wrong tier ({recoveryRows.length} recovery{" "}
                        {recoveryRows.length === 1 ? "play" : "plays"})
                      </span>
                    </span>
                    <span style={{ fontSize: 11, color: "var(--muted)" }}>
                      {isExpanded ? "Hide" : "Show recovery steps"}
                    </span>
                  </button>

                  {isExpanded && (
                    <div>
                      <div className="recovery-hint">
                        Only use these if your craft detours into junk mods or a lower-tier blocked mod (which adds
                        cleanup cost compared to the clean main path above).
                      </div>
                      {recoveryRows.map((row, idx) => {
                        const delta = row.remaining_ev - mainRow.remaining_ev;
                        return (
                          <div key={idx} className="step-row recovery-row">
                            <div style={{ minWidth: 0 }}>
                              <StateModPills
                                modTags={row.mod_tags}
                                statusFlags={row.status_flags}
                                filledP={row.filled_p}
                                maxP={row.max_p}
                                filledS={row.filled_s}
                                maxS={row.max_s}
                                rarity={row.rarity}
                                fallbackLabel={row.state_label}
                              />
                              {showRawStates && (
                                <div className="num" style={{ fontSize: 10.5, color: "var(--muted)", marginTop: 4 }}>
                                  {row.state_label}
                                </div>
                              )}
                            </div>

                            <div>
                              <div className="step-action-pill recovery-pill">{row.action_name}</div>
                              <div style={{ fontSize: 11.5, color: "var(--muted)", marginTop: 4 }}>
                                {row.note}
                              </div>
                            </div>

                            <div style={{ textAlign: "right" }}>
                              <div className="num" style={{ fontSize: 13.5, fontWeight: 700, color: "var(--text)" }}>
                                {formatShort(row.remaining_ev, prices)}
                              </div>
                              {delta > 0.01 && (
                                <div className="num" style={{ fontSize: 10.5, color: "var(--warn)" }}>
                                  +{formatShort(delta, prices)} cleanup
                                </div>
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

            {/* Downward Progress Connector */}
            <div className="phase-connector">
              {nextPhase ? (
                <>
                  <ArrowDown size={13} color="var(--good)" />
                  <span>
                    Hit target #{nextPhase.hits} → Avg Left drops to{" "}
                    <strong className="num" style={{ color: "var(--good)" }}>
                      {formatShort(nextPhase.mainRow.remaining_ev, prices)}
                    </strong>
                  </span>
                </>
              ) : (
                <>
                  <CheckCircle2 size={13} color="var(--good)" />
                  <span style={{ color: "var(--good)", fontWeight: 600 }}>
                    Hit final target → Craft Complete (0d left)
                  </span>
                </>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
}
