import type { ConcreteItem } from "../types";

interface Props {
  item: ConcreteItem;
  abstractLabel?: string;
}

export function PoEItemCard({ item, abstractLabel }: Props) {
  const prefixes = item.mods.filter((m) => m.side === "prefix");
  const suffixes = item.mods.filter((m) => m.side === "suffix");

  return (
    <div className="poe-card">
      <div className="poe-card-head">
        <div className="poe-card-name">{item.base_name}</div>
        <div className="poe-card-meta">
          <span style={{ textTransform: "capitalize" }}>{item.rarity}</span> · ilvl{" "}
          <span className="num">{item.ilvl}</span> ·{" "}
          <span className="num">
            {prefixes.length}P / {suffixes.length}S
          </span>
          {item.corrupted && (
            <span className="badge badge-bloodforged" style={{ marginLeft: 6 }}>
              CORRUPTED
            </span>
          )}
          {item.mirrored && (
            <span className="badge badge-crafted" style={{ marginLeft: 6 }}>
              MIRRORED
            </span>
          )}
        </div>
      </div>

      <div className="poe-card-mods">
        {item.mods.length === 0 && (
          <div style={{ color: "var(--muted)", textAlign: "center", padding: "8px 0" }}>
            No explicit modifiers parsed (clean base)
          </div>
        )}
        {item.mods.map((m, idx) => {
          const isBloodforged = m.primary_group.startsWith("Bloodforged");
          const cls = isBloodforged
            ? "bloodforged"
            : m.fractured
              ? "fractured"
              : m.desecrated
                ? "desecrated"
                : m.crafted
                  ? "crafted"
                  : "";
          return (
            <div key={`${m.mod_id}-${idx}`} className={`poe-mod-row ${cls}`}>
              <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
                <div style={{ fontWeight: 600, fontSize: 12.5 }}>
                  {m.primary_group}
                  <span style={{ color: "var(--muted)", fontWeight: 400, marginLeft: 6 }}>
                    ({m.mod_id})
                  </span>
                </div>
                <div style={{ display: "flex", gap: 5, flexWrap: "wrap" }}>
                  <span className={`badge ${m.side === "prefix" ? "badge-prefix" : "badge-suffix"}`}>
                    {m.side === "prefix" ? "P" : "S"}
                  </span>
                  <span className={`badge ${m.tier === 1 ? "badge-tier-1" : "badge-tier"} num`}>
                    T{m.tier} · req {m.required_level}
                  </span>
                  {m.fractured && <span className="badge badge-fractured">Fractured</span>}
                  {m.desecrated && <span className="badge badge-desecrated">Desecrated</span>}
                  {m.crafted && <span className="badge badge-crafted">Crafted</span>}
                  {isBloodforged && <span className="badge badge-bloodforged">Bloodforged</span>}
                </div>
              </div>
            </div>
          );
        })}

        {item.unrecognized_lines && item.unrecognized_lines.length > 0 && (
          <div className="warn-box" style={{ marginTop: 4, marginBottom: 0 }}>
            <strong>Unrecognized lines ({item.unrecognized_lines.length}):</strong>
            <div style={{ marginTop: 3, fontSize: 11.5 }}>
              {item.unrecognized_lines.map((l, i) => (
                <div key={i}>• {l}</div>
              ))}
            </div>
          </div>
        )}

        {abstractLabel && (
          <div
            style={{
              marginTop: 4,
              paddingTop: 6,
              borderTop: "1px solid var(--border)",
              fontSize: 11.5,
              color: "var(--muted)",
            }}
          >
            MDP State: <span className="num" style={{ color: "var(--text)" }}>{abstractLabel}</span>
          </div>
        )}
      </div>
    </div>
  );
}
