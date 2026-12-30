import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  BaseItemCatalogEntry,
  BaseModsResponse,
  CompileGoalResponse,
  ConcreteItem,
  ConcreteMod,
  CraftSpec,
  EmulateAutoRunResponse,
  EmulateResponse,
  GameMode,
  InspectClipboardResponse,
  NextResponse,
  OverlayStatus,
  PresetSummary,
  PriceSnapshot,
  ProfitScanResponse,
  ProfitScanTarget,
  SolveResponse,
  SolverMode,
  StateModTag,
  TradeSearchResponse,
} from "../types";

export function isTauriDesktop(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

async function httpJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  const data = await resp.json();
  if (!resp.ok) {
    throw new Error(data?.error || `HTTP ${resp.status}`);
  }
  return data as T;
}

export const api = {
  async getPresets(): Promise<PresetSummary[]> {
    if (isTauriDesktop()) return invoke<PresetSummary[]>("get_presets");
    return httpJson<PresetSummary[]>("/api/presets");
  },

  async getBases(): Promise<BaseItemCatalogEntry[]> {
    if (isTauriDesktop()) return invoke<BaseItemCatalogEntry[]>("get_bases");
    return httpJson<BaseItemCatalogEntry[]>("/api/bases");
  },

  async inspectBaseMods(
    base_item: string,
    ilvl: number,
    repoe_dir?: string
  ): Promise<BaseModsResponse> {
    if (isTauriDesktop()) {
      return invoke<BaseModsResponse>("inspect_base_mods", {
        baseItem: base_item,
        ilvl,
        repoeDir: repoe_dir ?? null,
      });
    }
    return httpJson<BaseModsResponse>("/api/base-mods", {
      method: "POST",
      body: JSON.stringify({ base_item, ilvl, repoe_dir }),
    });
  },

  async getPrices(): Promise<PriceSnapshot> {
    if (isTauriDesktop()) return invoke<PriceSnapshot>("get_prices");
    return httpJson<PriceSnapshot>("/api/prices");
  },

  async updatePrice(key: string, value: number): Promise<PriceSnapshot> {
    if (isTauriDesktop()) return invoke<PriceSnapshot>("update_price", { key, value });
    return httpJson<PriceSnapshot>("/api/prices/update", {
      method: "POST",
      body: JSON.stringify({ key, value }),
    });
  },

  async syncLivePrices(params: {
    game: GameMode;
    league: string;
    price_source?: string;
    force?: boolean;
  }): Promise<PriceSnapshot> {
    const req = {
      game: params.game,
      league: params.league,
      price_source: params.price_source ?? "auto",
      force: params.force ?? true,
    };
    if (isTauriDesktop()) return invoke<PriceSnapshot>("sync_live_prices", { req });
    return httpJson<PriceSnapshot>("/api/prices/sync", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  async solveCraft(params: {
    spec: CraftSpec;
    repoe_dir?: string;
    budget?: number;
    max_policy_rows?: number;
    include_analytics?: boolean;
    max_states_override?: number;
    solver_mode?: SolverMode;
  }): Promise<SolveResponse> {
    const req = {
      spec: params.spec,
      repoe_dir: params.repoe_dir ?? null,
      budget: params.budget ?? null,
      max_policy_rows: params.max_policy_rows ?? 24,
      include_analytics: params.include_analytics ?? true,
      max_states_override: params.max_states_override ?? null,
      solver_mode: params.solver_mode ?? "auto",
    };
    if (isTauriDesktop()) return invoke<SolveResponse>("solve_craft", { req });
    return httpJson<SolveResponse>("/api/solve", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  async adviseNext(params: {
    spec: CraftSpec;
    repoe_dir?: string;
    item_text: string;
  }): Promise<NextResponse> {
    const req = {
      spec: params.spec,
      repoe_dir: params.repoe_dir ?? null,
      item_text: params.item_text,
    };
    if (isTauriDesktop()) return invoke<NextResponse>("advise_next", { req });
    return httpJson<NextResponse>("/api/next", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  async inspectClipboardItem(item_text: string): Promise<InspectClipboardResponse> {
    const req = { item_text };
    if (isTauriDesktop()) return invoke<InspectClipboardResponse>("inspect_clipboard_item", { req });
    return httpJson<InspectClipboardResponse>("/api/clipboard/inspect", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  async emulateInit(params: {
    spec: CraftSpec;
    repoe_dir?: string;
    buy_in_index?: number;
    item_override?: ConcreteItem;
  }): Promise<EmulateResponse> {
    const req = {
      spec: params.spec,
      repoe_dir: params.repoe_dir ?? null,
      buy_in_index: params.buy_in_index ?? 0,
      item_override: params.item_override ?? null,
    };
    if (isTauriDesktop()) return invoke<EmulateResponse>("emulate_init", { req });
    return httpJson<EmulateResponse>("/api/emulate/init", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  async emulateStep(params: {
    spec: CraftSpec;
    repoe_dir?: string;
    buy_in_index?: number;
    item: ConcreteItem;
    action_name: string;
    interactive_reveal?: boolean;
    reveal_pick?: ConcreteMod;
    reroll_echoes?: boolean;
    reveal_side?: "prefix" | "suffix";
    reveal_floor_ilvl?: number;
  }): Promise<EmulateResponse> {
    const req = {
      spec: params.spec,
      repoe_dir: params.repoe_dir ?? null,
      buy_in_index: params.buy_in_index ?? 0,
      item: params.item,
      action_name: params.action_name,
      interactive_reveal: params.interactive_reveal ?? true,
      reveal_pick: params.reveal_pick ?? null,
      reroll_echoes: params.reroll_echoes ?? false,
      reveal_side: params.reveal_side ?? null,
      reveal_floor_ilvl: params.reveal_floor_ilvl ?? null,
    };
    if (isTauriDesktop()) return invoke<EmulateResponse>("emulate_step", { req });
    return httpJson<EmulateResponse>("/api/emulate/step", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  async emulateAutoRun(params: {
    spec: CraftSpec;
    repoe_dir?: string;
    buy_in_index?: number;
    item: ConcreteItem;
    max_steps?: number;
  }): Promise<EmulateAutoRunResponse> {
    const req = {
      spec: params.spec,
      repoe_dir: params.repoe_dir ?? null,
      buy_in_index: params.buy_in_index ?? 0,
      item: params.item,
      max_steps: params.max_steps ?? 400,
    };
    if (isTauriDesktop()) return invoke<EmulateAutoRunResponse>("emulate_auto_run", { req });
    return httpJson<EmulateAutoRunResponse>("/api/emulate/auto-run", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  async createTradeSearchLink(params: {
    base_item: string;
    ilvl: number;
    league?: string;
    mod_tags: StateModTag[];
    min_open_prefixes?: number;
    min_open_suffixes?: number;
    max_price_div?: number;
    instant_buyout_only?: boolean;
    uncorrupted_only?: boolean;
    spec?: CraftSpec;
    repoe_dir?: string;
  }): Promise<TradeSearchResponse> {
    const req = {
      base_item: params.base_item,
      ilvl: params.ilvl,
      league: params.league ?? null,
      mod_tags: params.mod_tags,
      min_open_prefixes: params.min_open_prefixes ?? 0,
      min_open_suffixes: params.min_open_suffixes ?? 0,
      max_price_div: params.max_price_div ?? null,
      instant_buyout_only: params.instant_buyout_only ?? true,
      uncorrupted_only: params.uncorrupted_only ?? true,
      spec: params.spec ?? null,
      repoe_dir: params.repoe_dir ?? null,
    };
    if (isTauriDesktop()) return invoke<TradeSearchResponse>("create_trade_search_link", { req });
    return httpJson<TradeSearchResponse>("/api/trade/search-link", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  async compileNaturalGoal(params: {
    prompt: string;
    current_base?: string;
    ilvl?: number;
    method_mode?: "auto" | "budget" | "full";
  }): Promise<CompileGoalResponse> {
    const req = {
      prompt: params.prompt,
      current_base: params.current_base ?? null,
      ilvl: params.ilvl ?? null,
      method_mode: params.method_mode ?? "auto",
    };
    if (isTauriDesktop()) return invoke<CompileGoalResponse>("compile_natural_goal", { req });
    return httpJson<CompileGoalResponse>("/api/goal/compile", {
      method: "POST",
      body: JSON.stringify(req),
    });
  },

  async profitScan(params: {
    targets: ProfitScanTarget[];
    max_states?: number;
    signal?: AbortSignal;
  }): Promise<ProfitScanResponse> {
    const req = {
      targets: params.targets,
      max_states: params.max_states ?? 12000,
    };
    if (isTauriDesktop()) return invoke<ProfitScanResponse>("profit_scan", { req });
    return httpJson<ProfitScanResponse>("/api/profit-scan", {
      method: "POST",
      body: JSON.stringify(req),
      signal: params.signal,
    });
  },

  async cancelProfitScan(): Promise<void> {
    if (!isTauriDesktop()) return;
    return invoke<void>("cancel_profit_scan");
  },

  async specToToml(spec: CraftSpec): Promise<string> {
    if (isTauriDesktop()) return invoke<string>("spec_to_toml", { spec });
    const res = await httpJson<{ toml: string }>("/api/spec/to-toml", {
      method: "POST",
      body: JSON.stringify(spec),
    });
    return res.toml;
  },

  async specFromToml(toml: string): Promise<CraftSpec> {
    if (isTauriDesktop()) return invoke<CraftSpec>("spec_from_toml", { toml });
    return httpJson<CraftSpec>("/api/spec/from-toml", {
      method: "POST",
      body: JSON.stringify({ toml }),
    });
  },

  // Desktop / Overlay controls
  async toggleOverlay(): Promise<boolean> {
    if (!isTauriDesktop()) return false;
    return invoke<boolean>("toggle_overlay");
  },

  async setOverlayClickthrough(ignore: boolean): Promise<void> {
    if (!isTauriDesktop()) return;
    return invoke<void>("set_overlay_clickthrough", { ignore });
  },

  async setActivePreset(presetId: string): Promise<void> {
    if (!isTauriDesktop()) return;
    return invoke<void>("set_active_preset", { presetId });
  },

  async setClipboardWatch(enabled: boolean): Promise<boolean> {
    if (!isTauriDesktop()) return false;
    return invoke<boolean>("set_clipboard_watch", { enabled });
  },

  async getOverlayStatus(): Promise<OverlayStatus | null> {
    if (!isTauriDesktop()) return null;
    return invoke<OverlayStatus>("get_overlay_status");
  },

  async readClipboard(): Promise<string> {
    if (isTauriDesktop()) return invoke<string>("read_system_clipboard");
    if (navigator.clipboard?.readText) {
      return navigator.clipboard.readText();
    }
    throw new Error("Clipboard read unavailable in this browser context");
  },

  async openExternalUrl(url: string): Promise<void> {
    if (isTauriDesktop()) {
      await invoke<void>("open_external_url", { url });
      return;
    }
    window.open(url, "_blank", "noopener,noreferrer");
  },

  async onClipboardItem(cb: (text: string) => void): Promise<UnlistenFn> {
    if (!isTauriDesktop()) return () => {};
    return listen<string>("clipboard-item", (event) => cb(event.payload));
  },

  async onActivePresetChanged(cb: (presetId: string) => void): Promise<UnlistenFn> {
    if (!isTauriDesktop()) return () => {};
    return listen<string>("active-preset-changed", (event) => cb(event.payload));
  },
};

export function formatMulti(amount: number, prices: PriceSnapshot | null): string {
  if (!Number.isFinite(amount)) return "∞";
  const unit = prices?.unit ?? "div";
  const sign = amount < 0 ? "-" : "";
  const abs = Math.abs(amount);
  const cRate = prices?.chaos_per_div;
  const exRate = prices?.exalt_per_div;
  if (unit === "div" && cRate && exRate) {
    if (abs < 1.0 && abs > 0) {
      return `${sign}${abs.toFixed(3)}d (~${(abs * cRate).toFixed(1)}c / ~${Math.round(abs * exRate)}ex)`;
    }
    return `${sign}${abs.toFixed(2)}d (~${Math.round(abs * cRate)}c / ~${Math.round(abs * exRate)}ex)`;
  }
  return `${sign}${abs.toFixed(2)}${unit}`;
}

export function formatShort(amount: number, prices: PriceSnapshot | null): string {
  if (!Number.isFinite(amount)) return "∞";
  const cRate = prices?.chaos_per_div;
  if (Math.abs(amount) < 0.2 && Math.abs(amount) > 0 && cRate) {
    return `${(amount * cRate).toFixed(1)}c`;
  }
  return `${amount.toFixed(2)}d`;
}
