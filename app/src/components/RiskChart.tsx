import type { ActionUsage, MilestoneSpendRow, PolicyProfile, PriceSnapshot } from "../types";
import { formatShort } from "../api/client";

interface Props {
  buyCost: number;
  exactCraftEv?: number;
  riskNeutral: PolicyProfile;
  riskAverse: PolicyProfile;
  budgetSafe?: PolicyProfile;
  budget?: number;
  budgetDpProb?: number;
  shoppingList: ActionUsage[];
  milestones: MilestoneSpendRow[];
  prices: PriceSnapshot | null;
}

export function RiskChart({
  buyCost,
  exactCraftEv,
  riskNeutral,
  riskAverse,
  budgetSafe,
  budget,
  budgetDpProb,
  shoppingList,
  milestones,
  prices,
}: Props) {
  const maxVal = Math.max(
    riskNeutral.p99 + buyCost,
    riskAverse.p99 + buyCost,
    (budgetSafe?.p99 ?? 0) + buyCost,
    1
  );

  const rows = [
    {
      label: "Risk-Neutral (min EV)",
      prof: riskNeutral,
      accent: "#d4a853",
      exactTotal: exactCraftEv !== undefined ? buyCost + exactCraftEv : undefined,
      isBudgetCapped: false,
    },
    {
      label: "Risk-Averse (lower variance)",
      prof: riskAverse,
      accent: "#38bdf8",
      exactTotal: undefined,
      isBudgetCapped: false,
    },
    ...(budgetSafe
      ? [
          {
            label: `Budget-Safe (≤${budget?.toFixed(1)}d · stops if broke)`,
            prof: budgetSafe,
            accent: "#4ade80",
            exactTotal: undefined,
            isBudgetCapped: true,
          },
        ]
      : []),
  ];

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
      <div>
        <div style={{ fontSize: 12, color: "var(--muted)", marginBottom: 8 }}>
          Total Cost Distribution (including {buyCost.toFixed(2)}d base buy-in · 10,000 Monte Carlo
          rollouts) — Median / Mean (±SE) / p90 / p99
        </div>
        <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          {rows.map((r) => {
            const p50 = buyCost + r.prof.p50;
            const mean = r.exactTotal ?? buyCost + r.prof.mean;
            const se = r.prof.std_dev / 100; // 10,000 Monte Carlo rollouts -> sqrt(10000) = 100
            const p90 = buyCost + r.prof.p90;
            const p99 = buyCost + r.prof.p99;
            return (
              <div key={r.label}>
                <div
                  style={{
                    display: "flex",
                    justifyContent: "space-between",
                    flexWrap: "wrap",
                    gap: 6,
                    fontSize: 12,
                    marginBottom: 4,
                  }}
                >
                  <span style={{ fontWeight: 600 }}>{r.label}</span>
                  <span className="num" style={{ color: "var(--muted)" }}>
                    p50 <strong style={{ color: "var(--text)" }}>{p50.toFixed(2)}d</strong> ·{" "}
                    {r.isBudgetCapped ? "avg spend (incl. aborts)" : r.exactTotal !== undefined ? "exact EV" : "MC mean"}{" "}
                    <strong style={{ color: r.accent }}>{mean.toFixed(2)}d</strong>
                    {!r.exactTotal && se >= 0.01 && (
                      <span style={{ fontSize: 11, opacity: 0.8 }}> (±{se.toFixed(2)}d)</span>
                    )}{" "}
                    · p90 {p90.toFixed(2)}d · p99 {p99.toFixed(2)}d
                    {r.prof.prob_within_budget !== undefined && (
                      <>
                        {" "}
                        · P(finish ≤B){" "}
                        <strong style={{ color: "var(--good)" }}>
                          {(r.prof.prob_within_budget * 100).toFixed(1)}%
                        </strong>
                      </>
                    )}
                  </span>
                </div>
                <div className="bar-track" style={{ height: 12 }}>
                  {/* p99 tail */}
                  <div
                    style={{
                      position: "absolute",
                      left: 0,
                      width: `${Math.min(100, (p99 / maxVal) * 100)}%`,
                      height: "100%",
                      background: `${r.accent}28`,
                    }}
                  />
                  {/* p90 */}
                  <div
                    style={{
                      position: "absolute",
                      left: 0,
                      width: `${Math.min(100, (p90 / maxVal) * 100)}%`,
                      height: "100%",
                      background: `${r.accent}55`,
                    }}
                  />
                  {/* p50 */}
                  <div
                    style={{
                      position: "absolute",
                      left: 0,
                      width: `${Math.min(100, (p50 / maxVal) * 100)}%`,
                      height: "100%",
                      background: r.accent,
                    }}
                  />
                  {/* Budget marker */}
                  {budget && budget <= maxVal && (
                    <div
                      title={`Budget: ${budget}d`}
                      style={{
                        position: "absolute",
                        left: `${(budget / maxVal) * 100}%`,
                        top: 0,
                        bottom: 0,
                        width: 2,
                        background: "#f43f5e",
                      }}
                    />
                  )}
                </div>
              </div>
            );
          })}
        </div>
        {budgetDpProb !== undefined && (
          <div style={{ fontSize: 11.5, color: "var(--good)", marginTop: 6 }}>
            Exact Budget-Survival DP finish probability: <span className="num">{(budgetDpProb * 100).toFixed(1)}%</span>
            <span style={{ color: "var(--muted)", marginLeft: 8 }}>
              (Budget-Safe stops crafting once budget B is exhausted, so its avg spend includes incomplete runs.)
            </span>
          </div>
        )}
      </div>

      {(shoppingList.length > 0 || milestones.length > 0) && (
        <div
          style={{
            display: "grid",
            gridTemplateColumns: "repeat(auto-fit, minmax(290px, 1fr))",
            gap: 14,
          }}
        >
          {shoppingList.length > 0 && (
            <div>
              <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6 }}>
                Expected Currency Shopping List
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {shoppingList.slice(0, 8).map((u) => (
                  <div key={u.action_name}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                      <span>{u.action_name}</span>
                      <span className="num" style={{ color: "var(--muted)" }}>
                        {u.expected_uses.toFixed(1)}× ·{" "}
                        <strong style={{ color: "var(--gold-bright)" }}>
                          {formatShort(u.expected_spend, prices)}
                        </strong>{" "}
                        ({u.share_of_cost_pct.toFixed(1)}%)
                      </span>
                    </div>
                    <div className="bar-track" style={{ marginTop: 3 }}>
                      <div
                        className="bar-fill"
                        style={{ width: `${Math.min(100, u.share_of_cost_pct)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {milestones.length > 0 && (
            <div>
              <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 6 }}>
                Spend by Target Milestone
              </div>
              <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                {milestones.map((m) => (
                  <div key={m.hits}>
                    <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                      <span>
                        {m.hits} / {m.total_targets} targets hit
                      </span>
                      <span className="num" style={{ color: "var(--muted)" }}>
                        {m.expected_visits.toFixed(1)} steps ·{" "}
                        <strong style={{ color: "var(--text)" }}>
                          {formatShort(m.expected_spend, prices)}
                        </strong>{" "}
                        ({m.share_pct.toFixed(1)}%)
                      </span>
                    </div>
                    <div className="bar-track" style={{ marginTop: 3 }}>
                      <div
                        className="bar-fill"
                        style={{
                          width: `${Math.min(100, m.share_pct)}%`,
                          background: "linear-gradient(90deg, #38bdf8, #818cf8)",
                        }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
