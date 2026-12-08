"use client";

import BandChart from "@/components/BandChart";
import { Failed, Loading } from "@/components/Status";
import { type Track, longDate, pct, rs, useData } from "@/lib/data";

export default function TrackRecord() {
  const { data, error } = useData<Track>("track.json");
  if (error) return <Failed error={error} />;
  if (!data) return <Loading />;

  const s = data.summary;
  const all = data.days;
  const days = all.filter((d) => d.on_time !== false); // the chart and averages use on-time forecasts only
  const late = s.late_days ?? 0;
  return (
    <>
      <section className="hero">
        <p className="eyebrow">Live track record</p>
        <h1>Forecasts against the prices that cleared</h1>
        <p className="muted">
          Each forecast is scored once IEX publishes the prices. Only forecasts finished before bids closed (12:00 IST
          the day before) count; late ones are listed but left out of the averages.
          {data.first_day && ` Live since ${longDate(data.first_day)}.`}
        </p>
      </section>

      {all.length === 0 ? (
        <section className="card pad">
          <p>
            Nothing scored yet: the first live forecast is scored once its delivery day's prices are published, on
            the afternoon before.
          </p>
        </section>
      ) : (
        <>
          <div className="stats">
            <div className="stat">
              <span className="num">{s.days}</span>
              <span className="muted">on-time days scored{late ? ` (+${late} late)` : ""}</span>
            </div>
            <div className="stat">
              <span className="num">{rs(s.mae)}</span>
              <span className="muted">average error (MAE), LightGBM</span>
            </div>
            <div className="stat">
              <span className="num">{rs(s.mae_day_before)}</span>
              <span className="muted">MAE of "tomorrow = today"</span>
            </div>
            <div className="stat">
              <span className="num">{pct(s.coverage)}</span>
              <span className="muted">of prices inside P10-P90 (target 80%)</span>
            </div>
          </div>

          {data.last && (
            <section className="card">
              <h2>
                {longDate(data.last.date)}: forecast vs actual (Rs/MWh)
                {data.last.on_time === false && <span className="tag wait"> late</span>}
              </h2>
              <BandChart
                labels={data.last.blocks.map((r) => r.time)}
                ticks={12}
                band={{ label: "P10-P90", lo: data.last.blocks.map((r) => r.p10), hi: data.last.blocks.map((r) => r.p90) }}
                lines={[
                  { label: "Forecast (P50)", values: data.last.blocks.map((r) => r.p50), color: "var(--accent)" },
                  { label: "Actual", values: data.last.blocks.map((r) => r.actual), color: "var(--fg)", width: 1.5 },
                ]}
                format={(v) => rs(v)}
              />
            </section>
          )}

          {days.length > 1 && (
            <section className="card">
              <h2>Daily average error (Rs/MWh)</h2>
              <BandChart
                labels={days.map((d) => d.delivery_date)}
                ticks={Math.max(1, Math.ceil(days.length / 8))}
                lines={[
                  { label: '"Tomorrow = today"', values: days.map((d) => d.mae_day_before), color: "var(--muted)", dashed: true },
                  { label: "LightGBM", values: days.map((d) => d.mae), color: "var(--accent)" },
                ]}
                format={(v) => rs(v)}
                height={240}
              />
            </section>
          )}

          <section className="card">
            <h2>Every scored day</h2>
            <table>
              <thead>
                <tr>
                  <th>Delivery day</th>
                  <th>MAE</th>
                  <th>"Tomorrow = today"</th>
                  <th>Inside P10-P90</th>
                </tr>
              </thead>
              <tbody>
                {[...all].reverse().map((d) => (
                  <tr key={d.delivery_date} className={d.on_time === false ? "late" : undefined}>
                    <td>
                      {longDate(d.delivery_date)}
                      {d.on_time === false && <span className="tag wait"> late</span>}
                    </td>
                    <td>{rs(d.mae)}</td>
                    <td>{rs(d.mae_day_before)}</td>
                    <td>{pct(d.coverage)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </>
  );
}
