"use client";

import { Failed, Loading } from "@/components/Status";
import { type Backtest, num, rs, useData } from "@/lib/data";

const MODELS: Record<string, string> = {
  lgbm: "LightGBM",
  timesfm3_ctx90: "TimesFM 3.0, 90 days",
  timesfm3: "TimesFM 3.0, 28 days",
  timesfm25_ctx90: "TimesFM 2.5, 90 days",
  timesfm25: "TimesFM 2.5, 28 days",
  day_before: "Same block yesterday",
  mean_7d: "7-day average",
  last_week: "Same day last week",
};
const STRATEGIES: Record<string, string> = {
  perfect: "Perfect foresight",
  lgbm: "LightGBM forecast",
  timesfm3_ctx90: "TimesFM 3.0 forecast",
  day_before: "Yesterday's prices",
  fixed: "Fixed: charge 13-15h, discharge 19-21h",
};
const PERIODS = [
  { key: "test", title: "Test year: Dec 2025 to Nov 2026 (frozen, scored once)" },
  { key: "val", title: "Validation year: Dec 2024 to Nov 2025 (used for tuning)" },
];

const n = (v: string | number) => Number(v);

export default function BacktestPage() {
  const { data, error } = useData<Backtest>("backtest.json");
  if (error) return <Failed error={error} />;
  if (!data) return <Loading />;

  return (
    <>
      <section className="hero">
        <p className="eyebrow">Backtest</p>
        <h1>Two years replayed day by day</h1>
        <p className="muted">
          Each month the models were retrained on earlier days only, then forecast every block with the weather forecast
          a trader had at the time. Every choice was made on the validation year; the test year was scored once at the
          end.
        </p>
      </section>

      {PERIODS.map(({ key, title }) => {
        const board = data.leaderboard.filter((r) => r.period === key).sort((a, b) => n(a.mae) - n(b.mae));
        const battery = data.battery.filter((r) => r.period === key).sort((a, b) => n(b.profit_rs) - n(a.profit_rs));
        const sig = data.signals.find((r) => r.period === key);
        return (
          <section className="card" key={key}>
            <h2>{title}</h2>
            <h3>Forecast error (Rs/MWh, lower is better)</h3>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>MAE</th>
                    <th>RMSE</th>
                    <th>Evening peak MAE</th>
                    <th>Cap-block MAE</th>
                    <th>sMAPE</th>
                    <th>Inside P10-P90</th>
                  </tr>
                </thead>
                <tbody>
                  {board.map((r) => (
                    <tr key={String(r.model)} className={r.model === "lgbm" ? "best" : undefined}>
                      <td>{MODELS[String(r.model)] ?? r.model}</td>
                      <td>{num(n(r.mae))}</td>
                      <td>{num(n(r.rmse))}</td>
                      <td>{num(n(r.mae_peak))}</td>
                      <td>{num(n(r.mae_cap_blocks))}</td>
                      <td>{n(r.smape).toFixed(1)}%</td>
                      <td>{(n(r.coverage_80) * 100).toFixed(0)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <h3>Battery: 1 MWh, 0.5 MW, 90% round trip, one cycle a day</h3>
            <div className="scroll">
              <table>
                <thead>
                  <tr>
                    <th>Plans each day with</th>
                    <th>Profit per day</th>
                    <th>Share of perfect foresight</th>
                    <th>vs yesterday's prices (year)</th>
                  </tr>
                </thead>
                <tbody>
                  {battery.map((r) => (
                    <tr key={String(r.strategy)} className={r.strategy === "lgbm" ? "best" : undefined}>
                      <td>{STRATEGIES[String(r.strategy)] ?? r.strategy}</td>
                      <td>{rs(n(r.profit_per_day_rs))}</td>
                      <td>
                        <span className="meter">
                          <span style={{ width: `${n(r.capture_pct)}%` }} />
                        </span>{" "}
                        {n(r.capture_pct).toFixed(1)}%
                      </td>
                      <td>{r.strategy === "day_before" ? "-" : `${n(r.vs_day_before_rs) >= 0 ? "+" : "-"}${rs(Math.abs(n(r.vs_day_before_rs)))}`}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {sig && (
              <p className="small">
                <strong>Signals:</strong> {n(sig.signals_per_day).toFixed(1)} a day, {(n(sig.hit_rate) * 100).toFixed(0)}% right,
                average move {rs(n(sig.mean_edge_rs_mwh))}/MWh in the signalled direction. The forecast gets the direction
                of the change from yesterday right in {(n(sig.directional_accuracy) * 100).toFixed(0)}% of all hours.
              </p>
            )}
          </section>
        );
      })}
    </>
  );
}
