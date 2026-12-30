import { useEffect, useRef, useState } from "react";
import {
  Sparkles,
  Sliders,
  TrendingUp,
  RefreshCw,
  Layers,
  Coins,
  FlaskConical,
  Cpu,
  Download,
} from "lucide-react";
import { getVersion } from "@tauri-apps/api/app";
import { check, type Update } from "@tauri-apps/plugin-updater";
import { relaunch } from "@tauri-apps/plugin-process";
import { api, isTauriDesktop } from "./api/client";
import { isWasmComputeEnabled, setWasmComputeEnabled, wasmWarmup } from "./api/wasmClient";
import type {
  BaseItemCatalogEntry,
  ComputeMode,
  CraftSpec,
  OverlayStatus,
  PresetSummary,
  PriceSnapshot,
} from "./types";
import { LiveCompanionTab } from "./components/LiveCompanionTab";
import { VisualPlannerTab } from "./components/VisualPlannerTab";
import { EmulatorTab } from "./components/EmulatorTab";
import { ProfitScannerTab } from "./components/ProfitScannerTab";
import { PricesModal } from "./components/PricesModal";

type TabId = "companion" | "planner" | "emulator" | "scanner";

export function App() {
  const [tab, setTab] = useState<TabId>("companion");
  const [presets, setPresets] = useState<PresetSummary[]>([]);
  const [bases, setBases] = useState<BaseItemCatalogEntry[]>([]);
  const [prices, setPrices] = useState<PriceSnapshot | null>(null);
  const [activePresetId, setActivePresetId] = useState<string>("");
  const [plannerRequest, setPlannerRequest] = useState<{ presetId: string; nonce: number } | null>(null);
  const [customSpec, setCustomSpec] = useState<{
    title: string;
    spec: CraftSpec;
    repoe_dir?: string;
    nonce: number;
  } | null>(null);

  const [league, setLeague] = useState("Conquerors of Wraeclast");
  const [syncing, setSyncing] = useState(false);
  const [syncToast, setSyncToast] = useState<string | null>(null);
  const [priceVersion, setPriceVersion] = useState(0);
  const [showPrices, setShowPrices] = useState(false);
  const [overlayStatus, setOverlayStatus] = useState<OverlayStatus | null>(null);
  const [bootError, setBootError] = useState<string | null>(null);
  const [appVersion, setAppVersion] = useState<string | null>(null);
  const [availableUpdate, setAvailableUpdate] = useState<Update | null>(null);
  const [updateStatus, setUpdateStatus] = useState<string | null>(null);
  const [updating, setUpdating] = useState(false);
  const updateCheckedRef = useRef(false);
  const [computeMode, setComputeMode] = useState<ComputeMode>(() =>
    isWasmComputeEnabled() ? "wasm" : "server"
  );

  const handleComputeModeChange = (mode: ComputeMode) => {
    setComputeMode(mode);
    setWasmComputeEnabled(mode === "wasm");
    if (mode === "wasm") {
      void wasmWarmup();
    }
  };

  useEffect(() => {
    Promise.all([api.getPresets(), api.getBases(), api.getPrices(), api.getOverlayStatus()])
      .then(([pList, bList, pr, ov]) => {
        setPresets(pList);
        setBases(bList);
        setPrices(pr);
        setOverlayStatus(ov);
        const preferred =
          pList.find((p) => p.id.includes("gloves_haunted"))?.id ?? pList[0]?.id ?? "";
        setActivePresetId(preferred);
        if (preferred) {
          void api.setActivePreset(preferred);
        }
      })
      .catch((e) => setBootError(e instanceof Error ? e.message : String(e)));
  }, []);

  const handleSelectPreset = (id: string) => {
    setActivePresetId(id);
    void api.setActivePreset(id);
  };

  const handleSyncPrices = async () => {
    setSyncing(true);
    setBootError(null);
    try {
      const updated = await api.syncLivePrices({
        game: "poe2",
        league,
        price_source: "auto",
        force: true,
      });
      setPrices(updated);
      setPriceVersion((v) => v + 1);
      const rateNote = updated.chaos_per_div ? `1d = ${updated.chaos_per_div.toFixed(1)}c` : "Updated";
      setSyncToast(`Synced (${rateNote})`);
      window.setTimeout(() => setSyncToast(null), 4000);
    } catch (e) {
      setBootError(e instanceof Error ? e.message : String(e));
    } finally {
      setSyncing(false);
    }
  };

  const handleToggleOverlay = async () => {
    try {
      const visible = await api.toggleOverlay();
      setOverlayStatus((prev) => (prev ? { ...prev, visible } : prev));
    } catch (e) {
      setBootError(String(e));
    }
  };

  const handleCheckUpdates = async (silent = false) => {
    if (!isTauriDesktop() || updating) return;
    if (!silent) setUpdateStatus("Checking…");
    try {
      const update = await check();
      if (update) {
        setAvailableUpdate(update);
        setUpdateStatus(null);
      } else {
        setAvailableUpdate(null);
        if (!silent) {
          setUpdateStatus("Up to date");
          window.setTimeout(() => setUpdateStatus(null), 3500);
        }
      }
    } catch (e) {
      if (!silent) {
        setUpdateStatus(e instanceof Error ? "Check failed" : "Check failed");
        window.setTimeout(() => setUpdateStatus(null), 3500);
      }
    }
  };

  const handleInstallUpdate = async () => {
    if (!availableUpdate || updating) return;
    setUpdating(true);
    setUpdateStatus("Downloading…");
    try {
      let downloaded = 0;
      let total = 0;
      await availableUpdate.downloadAndInstall((event) => {
        if (event.event === "Started") {
          total = event.data.contentLength ?? 0;
        } else if (event.event === "Progress") {
          downloaded += event.data.chunkLength;
          if (total > 0) {
            const pct = Math.min(100, Math.round((downloaded / total) * 100));
            setUpdateStatus(`Updating ${pct}%…`);
          }
        } else if (event.event === "Finished") {
          setUpdateStatus("Installing…");
        }
      });
      await relaunch();
    } catch (e) {
      setUpdating(false);
      setUpdateStatus(null);
      setBootError(`Update failed: ${e instanceof Error ? e.message : String(e)}`);
    }
  };

  useEffect(() => {
    if (isTauriDesktop() && !updateCheckedRef.current) {
      updateCheckedRef.current = true;
      void getVersion()
        .then((v) => setAppVersion(v))
        .catch(() => {});
      void handleCheckUpdates(true);
    }
  }, []);

  const handleToggleClipboardWatch = async (enabled: boolean) => {
    const watching = await api.setClipboardWatch(enabled);
    setOverlayStatus((prev) => (prev ? { ...prev, watching_clipboard: watching } : prev));
  };

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark" />
          <div>
            <div className="brand-title">ExileCraft Studio</div>
            <div className="brand-sub">
              PoE2 & PoE1 Exact MDP Optimizer · {isTauriDesktop() ? "Desktop + Overlay" : "Web Mode"}
            </div>
          </div>
        </div>

        <nav className="tabs">
          <button
            className={`tab-btn ${tab === "companion" ? "active" : ""}`}
            onClick={() => setTab("companion")}
          >
            <Sparkles size={14} /> Live Companion
          </button>
          <button
            className={`tab-btn ${tab === "planner" ? "active" : ""}`}
            onClick={() => setTab("planner")}
          >
            <Sliders size={14} /> Visual Planner
          </button>
          <button
            className={`tab-btn ${tab === "emulator" ? "active" : ""}`}
            onClick={() => setTab("emulator")}
          >
            <FlaskConical size={14} /> Craft Emulator
          </button>
          <button
            className={`tab-btn ${tab === "scanner" ? "active" : ""}`}
            onClick={() => setTab("scanner")}
          >
            <TrendingUp size={14} /> Profit Scanner
          </button>
        </nav>

        <div className="rate-bar">
          <div
            className="rate-pill"
            style={{ gap: 4, padding: "3px 6px" }}
            title={
              isTauriDesktop()
                ? "Native: multi-threaded Rust on your CPU (fastest). WASM: single-threaded in-browser WebAssembly worker."
                : "Server: multi-threaded backend Rust solver (fastest). WASM: client-side WebAssembly Web Worker (zero server CPU load)."
            }
          >
            <Cpu size={13} color={computeMode === "wasm" ? "var(--good)" : "var(--muted)"} />
            <span style={{ fontSize: 11, color: "var(--muted)", marginRight: 2 }}>Compute:</span>
            <button
              type="button"
              className={`chip ${computeMode === "server" ? "on" : ""}`}
              style={{ padding: "2px 7px", fontSize: 11 }}
              onClick={() => handleComputeModeChange("server")}
            >
              {isTauriDesktop() ? "Native" : "Server"}
            </button>
            <button
              type="button"
              className={`chip ${computeMode === "wasm" ? "on" : ""}`}
              style={{
                padding: "2px 7px",
                fontSize: 11,
                ...(computeMode === "wasm"
                  ? {
                      borderColor: "rgba(52, 211, 153, 0.5)",
                      background: "rgba(52, 211, 153, 0.16)",
                      color: "var(--good)",
                    }
                  : {}),
              }}
              onClick={() => handleComputeModeChange("wasm")}
            >
              WASM
            </button>
          </div>

          {prices && (
            <button
              className="rate-pill"
              style={{ cursor: "pointer", color: "var(--text)" }}
              onClick={() => setShowPrices(true)}
              title="Inspect or override currency/omen prices"
            >
              <Coins size={14} color="var(--gold)" />
              <span className="num">
                1d ={" "}
                <strong style={{ color: "var(--gold-bright)" }}>
                  {prices.chaos_per_div ? `${prices.chaos_per_div.toFixed(1)}c` : "?"}
                </strong>{" "}
                |{" "}
                <strong style={{ color: "var(--gold-bright)" }}>
                  {prices.exalt_per_div ? `${prices.exalt_per_div.toFixed(0)}ex` : "?"}
                </strong>
              </span>
            </button>
          )}

          <button
            className="btn btn-sm"
            disabled={syncing}
            onClick={handleSyncPrices}
            style={syncToast ? { borderColor: "var(--good)", color: "var(--good)" } : undefined}
          >
            <RefreshCw size={13} />
            {syncing ? "Syncing..." : syncToast ?? "Sync poe.ninja"}
          </button>

          {isTauriDesktop() && (
            <>
              <button
                className={`btn btn-sm ${overlayStatus?.visible ? "btn-primary" : ""}`}
                onClick={handleToggleOverlay}
                title="Toggle transparent always-on-top PoE2 HUD (Cmd/Ctrl+Shift+D)"
              >
                <Layers size={13} />
                {overlayStatus?.visible ? "Overlay ON" : "Overlay HUD"}
              </button>
              {availableUpdate ? (
                <button
                  className="btn btn-sm btn-primary"
                  disabled={updating}
                  onClick={() => void handleInstallUpdate()}
                  title={`Download and install ExileCraft Studio v${availableUpdate.version} in place`}
                >
                  <Download size={13} />
                  {updating
                    ? updateStatus ?? "Updating…"
                    : `Update v${availableUpdate.version}`}
                </button>
              ) : (
                <button
                  className="btn btn-sm"
                  disabled={updating}
                  onClick={() => void handleCheckUpdates(false)}
                  title="Check GitHub Releases for a newer version of ExileCraft Studio"
                  style={
                    updateStatus === "Up to date"
                      ? { borderColor: "var(--good)", color: "var(--good)" }
                      : undefined
                  }
                >
                  <Download size={13} />
                  {updateStatus ?? (appVersion ? `v${appVersion}` : "Updates")}
                </button>
              )}
            </>
          )}
        </div>
      </header>

      <main className="content">
        {bootError && <div className="err-box">{bootError}</div>}

        <div style={{ display: tab === "companion" ? "block" : "none" }}>
          <LiveCompanionTab
            presets={presets}
            activePresetId={activePresetId}
            onSelectPreset={handleSelectPreset}
            onOpenInPlanner={(presetId) => {
              setPlannerRequest({ presetId, nonce: Date.now() });
              setTab("planner");
            }}
            customSpec={customSpec}
            prices={prices}
            clipboardWatch={overlayStatus?.watching_clipboard ?? false}
            onToggleClipboardWatch={handleToggleClipboardWatch}
          />
        </div>

        <div style={{ display: tab === "planner" ? "block" : "none" }}>
          <VisualPlannerTab
            presets={presets}
            bases={bases}
            prices={prices}
            priceVersion={priceVersion}
            computeMode={computeMode}
            openRequest={plannerRequest}
            onSelectPreset={handleSelectPreset}
            onSendToCompanion={(title, spec, repoeDir) => {
              setCustomSpec({ title, spec, repoe_dir: repoeDir, nonce: Date.now() });
              setTab("companion");
            }}
            onSendToEmulator={(title, spec, repoeDir) => {
              setCustomSpec({ title, spec, repoe_dir: repoeDir, nonce: Date.now() });
              setTab("emulator");
            }}
          />
        </div>

        <div style={{ display: tab === "emulator" ? "block" : "none" }}>
          <EmulatorTab
            presets={presets}
            activePresetId={activePresetId}
            onSelectPreset={handleSelectPreset}
            customSpec={customSpec}
            prices={prices}
          />
        </div>

        <div style={{ display: tab === "scanner" ? "block" : "none" }}>
          <ProfitScannerTab
            presets={presets}
            prices={prices}
            priceVersion={priceVersion}
            computeMode={computeMode}
            onOpenInPlanner={(presetId) => {
              setPlannerRequest({ presetId, nonce: Date.now() });
              setTab("planner");
            }}
          />
        </div>
      </main>

      {showPrices && prices && (
        <PricesModal
          prices={prices}
          syncing={syncing}
          league={league}
          onLeagueChange={setLeague}
          onSync={handleSyncPrices}
          onUpdatePrice={async (k, v) => {
            const next = await api.updatePrice(k, v);
            setPrices(next);
            setPriceVersion((ver) => ver + 1);
          }}
          onClose={() => setShowPrices(false)}
        />
      )}
    </div>
  );
}
