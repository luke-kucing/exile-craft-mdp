import { useEffect, useRef, useState } from "react";
import {
  Bookmark,
  Check,
  ChevronDown,
  Download,
  Save,
  Trash2,
  Upload,
} from "lucide-react";
import type { CraftSpec, SavedCustomCraft } from "../types";
import { formatModGroup } from "../utils/modFormat";

const STORAGE_KEY = "exilecraft_saved_crafts_v1";

interface Props {
  spec: CraftSpec;
  onLoadCraft: (craft: SavedCustomCraft) => void;
  onError?: (msg: string) => void;
}

function readSavedCrafts(): SavedCustomCraft[] {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (x): x is SavedCustomCraft =>
        !!x &&
        typeof x.id === "string" &&
        typeof x.name === "string" &&
        typeof x.savedAt === "string" &&
        !!x.spec &&
        typeof x.spec.base_item === "string" &&
        !!x.spec.goal
    );
  } catch {
    return [];
  }
}

function writeSavedCrafts(list: SavedCustomCraft[]) {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(list));
  } catch {
    // ignore storage quota errors
  }
}

function defaultCraftName(spec: CraftSpec): string {
  const targets = spec.goal.all_of
    .slice(0, 2)
    .map((t) => formatModGroup(t.group));
  const extra =
    spec.goal.all_of.length > 2
      ? ` +${spec.goal.all_of.length - 2}`
      : (spec.goal.at_least_groups?.length ?? 0) > 0
        ? ` +${spec.goal.at_least_groups!.length} grp`
        : "";
  const summary =
    targets.length > 0
      ? `${targets.join(" + ")}${extra}`
      : "Custom";
  return `${spec.base_item} (${summary})`;
}

function isValidCraftSpec(obj: unknown): obj is CraftSpec {
  if (!obj || typeof obj !== "object") return false;
  const s = obj as Partial<CraftSpec>;
  return (
    typeof s.base_item === "string" &&
    s.base_item.trim().length > 0 &&
    typeof s.ilvl === "number" &&
    !!s.goal &&
    Array.isArray(s.goal.all_of) &&
    Array.isArray(s.buy_in_bases)
  );
}

export function SavedCraftsBar({ spec, onLoadCraft, onError }: Props) {
  const [savedCrafts, setSavedCrafts] = useState<SavedCustomCraft[]>(() =>
    readSavedCrafts()
  );
  const [showSaveInput, setShowSaveInput] = useState(false);
  const [saveName, setSaveName] = useState("");
  const [justSaved, setJustSaved] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!menuOpen && !showSaveInput) return;
    const onDocClick = (e: MouseEvent) => {
      if (
        containerRef.current &&
        !containerRef.current.contains(e.target as Node)
      ) {
        setMenuOpen(false);
      }
    };
    window.addEventListener("mousedown", onDocClick);
    return () => window.removeEventListener("mousedown", onDocClick);
  }, [menuOpen, showSaveInput]);

  const openSavePopover = () => {
    setMenuOpen(false);
    setSaveName(defaultCraftName(spec));
    setShowSaveInput((v) => !v);
  };

  const commitSave = () => {
    const trimmed = saveName.trim() || defaultCraftName(spec);
    const entry: SavedCustomCraft = {
      id: `craft_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
      name: trimmed,
      savedAt: new Date().toISOString(),
      spec: structuredClone(spec),
    };
    const next = [entry, ...savedCrafts];
    setSavedCrafts(next);
    writeSavedCrafts(next);
    setShowSaveInput(false);
    setJustSaved(true);
    window.setTimeout(() => setJustSaved(false), 1600);
  };

  const deleteCraft = (id: string) => {
    const next = savedCrafts.filter((c) => c.id !== id);
    setSavedCrafts(next);
    writeSavedCrafts(next);
    if (next.length === 0) setMenuOpen(false);
  };

  const handleExportJson = () => {
    const craftName = defaultCraftName(spec);
    const payload: SavedCustomCraft = {
      id: `export_${Date.now()}`,
      name: craftName,
      savedAt: new Date().toISOString(),
      spec: structuredClone(spec),
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: "application/json",
    });
    const url = URL.createObjectURL(blob);
    const slug = spec.base_item
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, "-")
      .replace(/^-|-$/g, "");
    const a = document.createElement("a");
    a.href = url;
    a.download = `exilecraft-${slug || "craft"}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = "";
    if (!file) return;
    try {
      const text = await file.text();
      const parsed = JSON.parse(text);

      // Accept: SavedCustomCraft[], single SavedCustomCraft, or raw CraftSpec
      if (Array.isArray(parsed)) {
        const valid = parsed.filter(
          (x): x is SavedCustomCraft =>
            !!x && typeof x.name === "string" && isValidCraftSpec(x.spec)
        );
        if (valid.length === 0) {
          throw new Error("JSON array contains no valid ExileCraft specs.");
        }
        const normalized = valid.map((c, idx) => ({
          id: c.id || `import_${Date.now()}_${idx}`,
          name: c.name,
          savedAt: c.savedAt || new Date().toISOString(),
          spec: c.spec,
        }));
        const next = [...normalized, ...savedCrafts];
        setSavedCrafts(next);
        writeSavedCrafts(next);
        onLoadCraft(normalized[0]);
        return;
      }

      if (parsed && typeof parsed === "object" && isValidCraftSpec(parsed.spec)) {
        const entry: SavedCustomCraft = {
          id: `import_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          name:
            typeof parsed.name === "string" && parsed.name.trim()
              ? parsed.name.trim()
              : defaultCraftName(parsed.spec),
          savedAt:
            typeof parsed.savedAt === "string"
              ? parsed.savedAt
              : new Date().toISOString(),
          spec: parsed.spec,
        };
        const next = [entry, ...savedCrafts];
        setSavedCrafts(next);
        writeSavedCrafts(next);
        onLoadCraft(entry);
        return;
      }

      if (isValidCraftSpec(parsed)) {
        const entry: SavedCustomCraft = {
          id: `import_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
          name: defaultCraftName(parsed),
          savedAt: new Date().toISOString(),
          spec: parsed,
        };
        const next = [entry, ...savedCrafts];
        setSavedCrafts(next);
        writeSavedCrafts(next);
        onLoadCraft(entry);
        return;
      }

      throw new Error("Invalid craft JSON: expected CraftSpec or SavedCustomCraft.");
    } catch (err) {
      onError?.(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div
      ref={containerRef}
      style={{
        display: "flex",
        flexDirection: "column",
        gap: 6,
        position: "relative",
      }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: 5,
          flexWrap: "wrap",
        }}
      >
        <button
          type="button"
          className="btn btn-sm"
          onClick={openSavePopover}
          style={
            justSaved
              ? {
                  borderColor: "rgba(52, 211, 153, 0.5)",
                  color: "var(--good)",
                }
              : undefined
          }
          title="Save current craft spec locally in browser storage"
        >
          {justSaved ? <Check size={12} /> : <Save size={12} />}
          {justSaved ? "Saved!" : "Save Craft"}
        </button>

        {savedCrafts.length > 0 && (
          <div style={{ position: "relative" }}>
            <button
              type="button"
              className={`btn btn-sm ${menuOpen ? "btn-primary" : ""}`}
              onClick={() => {
                setShowSaveInput(false);
                setMenuOpen((v) => !v);
              }}
              title="Load or delete your saved custom crafts"
            >
              <Bookmark size={12} />
              My Saved Crafts
              <span
                className="badge badge-tier-1 num"
                style={{ padding: "0 5px", fontSize: 10 }}
              >
                {savedCrafts.length}
              </span>
              <ChevronDown size={11} />
            </button>

            {menuOpen && (
              <div
                style={{
                  position: "absolute",
                  top: "calc(100% + 5px)",
                  left: 0,
                  zIndex: 45,
                  width: 340,
                  maxWidth: "85vw",
                  maxHeight: 280,
                  overflowY: "auto",
                  background: "var(--bg-elev)",
                  border: "1px solid var(--border-gold)",
                  borderRadius: 9,
                  boxShadow: "0 14px 36px rgba(0, 0, 0, 0.65)",
                  padding: 6,
                  display: "flex",
                  flexDirection: "column",
                  gap: 4,
                }}
              >
                {savedCrafts.map((craft) => {
                  const dateStr = (() => {
                    try {
                      return new Date(craft.savedAt).toLocaleDateString(
                        undefined,
                        { month: "short", day: "numeric" }
                      );
                    } catch {
                      return "";
                    }
                  })();
                  return (
                    <div
                      key={craft.id}
                      style={{
                        display: "flex",
                        alignItems: "center",
                        justifyContent: "space-between",
                        gap: 6,
                        padding: "6px 8px",
                        borderRadius: 7,
                        background: "var(--bg-card)",
                        border: "1px solid var(--border)",
                      }}
                    >
                      <button
                        type="button"
                        onClick={() => {
                          setMenuOpen(false);
                          onLoadCraft(craft);
                        }}
                        style={{
                          flex: 1,
                          minWidth: 0,
                          textAlign: "left",
                          background: "transparent",
                          border: "none",
                          padding: 0,
                          cursor: "pointer",
                          color: "var(--text)",
                        }}
                        title={`Load "${craft.name}" and solve`}
                      >
                        <div
                          style={{
                            fontSize: 12,
                            fontWeight: 600,
                            whiteSpace: "nowrap",
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                          }}
                        >
                          {craft.name}
                        </div>
                        <div
                          className="num"
                          style={{
                            fontSize: 10.5,
                            color: "var(--muted)",
                            marginTop: 1,
                          }}
                        >
                          {craft.spec.base_item} · ilvl {craft.spec.ilvl} ·{" "}
                          {craft.spec.buy_in_bases.length} buy-in
                          {craft.spec.buy_in_bases.length === 1 ? "" : "s"}
                          {dateStr ? ` · ${dateStr}` : ""}
                        </div>
                      </button>
                      <button
                        type="button"
                        className="btn btn-sm btn-danger"
                        style={{ padding: "3px 6px", flexShrink: 0 }}
                        onClick={() => deleteCraft(craft.id)}
                        title="Delete saved craft"
                      >
                        <Trash2 size={11} />
                      </button>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        )}

        <button
          type="button"
          className="btn btn-sm"
          onClick={handleExportJson}
          title="Export current craft as a shareable JSON file"
        >
          <Download size={11} /> Export JSON
        </button>

        <button
          type="button"
          className="btn btn-sm"
          onClick={() => fileInputRef.current?.click()}
          title="Import a craft JSON file"
        >
          <Upload size={11} /> Import JSON
        </button>

        <input
          ref={fileInputRef}
          type="file"
          accept=".json,application/json"
          onChange={(e) => void handleImportFile(e)}
          style={{ display: "none" }}
        />
      </div>

      {showSaveInput && (
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 6,
            padding: "6px 8px",
            borderRadius: 8,
            background: "var(--bg-card)",
            border: "1px solid var(--border-gold)",
          }}
        >
          <input
            type="text"
            autoFocus
            value={saveName}
            onChange={(e) => setSaveName(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") commitSave();
              if (e.key === "Escape") setShowSaveInput(false);
            }}
            placeholder="Custom craft name..."
            style={{ flex: 1, fontSize: 12, padding: "4px 8px" }}
          />
          <button
            type="button"
            className="btn btn-sm btn-primary"
            onClick={commitSave}
          >
            Save
          </button>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => setShowSaveInput(false)}
          >
            Cancel
          </button>
        </div>
      )}
    </div>
  );
}
