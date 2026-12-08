"use client";

import BandChart from "@/components/BandChart";
import SignalStrip from "@/components/SignalStrip";
import { Failed, Loading } from "@/components/Status";
import { type Latest, longDate, rs, spans, useData } from "@/lib/data";

const istTime = (iso: string) =>
  new Date(iso).toLocaleString("en-GB", { timeZone: "Asia/Kolkata", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });

/** "made 7 Dec, 05:52 IST, 6 h before bids closed" or "... after bids closed (late)". */
function timing(made: string, deadline?: string): string {
  if (!deadline) return `made ${istTime(made)} IST`;
  const hours = (new Date(deadline).getTime() - new Date(made).getTime()) / 3.6e6;
  return hours >= 0
    ? `made ${istTime(made)} IST, ${hours >= 1 ? `${Math.floor(hours)} h` : `${Math.round(hours * 60)} min`} before bids closed at ${istTime(deadline)}`
    : `made ${istTime(made)} IST, after bids closed at ${istTime(deadline)}: late, so left out of the track record`;
}

const signed = (v: number | null | undefined, unit: string, digits = 1) =>
  v == null ? "" : ` (${v >= 0 ? "+" : ""}${v.toFixed(digits)}${unit} on last week)`;

export default function Tomorrow() {
  const { data, error } = useData<Latest>("latest.json");
  if (error) return <Failed error={error} />;
  if (!data) return <Loading />;

  const change = Math.round((data.day_mean / data.yesterday_mean - 1) * 100) / 100 || 0; // no "-0%"
  const b = data.battery;
  const w = data.weather;
  const counts = { rise: 0, fall: 0, wait: 0 };
  data.hours.forEach((h) => counts[h.signal]++);

  return (
    <>
      <section className="hero">
        <p className="eyebrow">Forecast for delivery on</p>
        <h1>{longDate(data.delivery_date)}</h1>
        <p className="muted">
          Average {rs(data.day_mean)}/MWh, {change >= 0 ? "+" : ""}
          {(change * 100).toFixed(0)}% on yesterday · {timing(data.made_at, data.deadline)}
        </p>
      </section>

      <section className="card brief">
        <h2>The agent's brief</h2>
        {data.brief.map((line) => (
          <p key={line}>{line}</p>
        ))}
      </section>

      <section className="card">
        <h2>Price for each 15-minute block (Rs/MWh)</h2>
        <BandChart
          labels={data.blocks.map((r) => r.time)}
          ticks={12}
          band={{ label: "P10-P90", lo: data.blocks.map((r) => r.p10), hi: data.blocks.map((r) => r.p90) }}
          lines={[
            { label: "Yesterday", values: data.blocks.map((r) => r.yesterday), color: "var(--muted)", dashed: true, width: 1.5 },
            { label: "Forecast (P50)", values: data.blocks.map((r) => r.p50), color: "var(--accent)" },
          ]}
          format={(v) => rs(v)}
        />
        <p className="muted small">
          The shaded band is where the price should land 8 times out of 10 (P10 to P90). On the frozen test year it
          held 80% of prices.
        </p>
      </section>

      <div className="grid2">
        <section className="card">
          <h2>Hourly signals</h2>
          <SignalStrip hours={data.hours} />
          <p className="small">
            <span className="tag rise">▲ rise {counts.rise}</span> <span className="tag fall">▼ fall {counts.fall}</span>{" "}
            <span className="tag wait">no strong signal {counts.wait}</span>
          </p>
          <p className="muted small">
            A signal needs the forecast to be more than {(data.threshold * 100).toFixed(0)}% away from yesterday's price
            for the hour, with the whole P10-P90 band on that side. On the test year 93% of signals were right.
          </p>
        </section>

        <section className="card">
          <h2>Battery plan (1 MWh, 0.5 MW)</h2>
          {b.charge_hours.length ? (
            <dl className="facts">
              <dt>Charge</dt>
              <dd>{spans(b.charge_hours)}</dd>
              <dt>Discharge</dt>
              <dd>{spans(b.discharge_hours)}</dd>
              <dt>Forecast gain</dt>
              <dd>{rs(b.forecast_value_rs)} for the cycle</dd>
            </dl>
          ) : (
            <p>Sit out: the forecast spread does not cover the 10% storage loss.</p>
          )}
          <p className="muted small">
            One cycle a day, planned from the forecast and paid at the prices that clear. On the test year this earned
            98.6% of what perfect foresight would have.
          </p>
        </section>
      </div>

      <div className="grid2">
        <section className="card">
          <h2>What moves the forecast</h2>
          <ul className="drivers">
            {data.drivers.map((d) => (
              <li key={d.feature}>
                <span>{d.label}</span>
                <span className={d.effect_rs_mwh >= 0 ? "up" : "down"}>
                  {d.effect_rs_mwh >= 0 ? "+" : "-"}
                  {rs(Math.abs(d.effect_rs_mwh))}
                </span>
              </li>
            ))}
          </ul>
          <p className="muted small">SHAP values: how far each input pushes the day's forecast from an average block.</p>
        </section>

        <section className="card">
          <h2>Weather outlook</h2>
          <dl className="facts">
            <dt>Top temperature</dt>
            <dd>
              {w.temp_max_c == null ? "-" : `${Number(w.temp_max_c).toFixed(0)} °C`}
              {signed(w.temp_max_c_vs_last_week as number | null, " °C")}
            </dd>
            <dt>Average temperature</dt>
            <dd>
              {w.temp_mean_c == null ? "-" : `${Number(w.temp_mean_c).toFixed(0)} °C`}
              {signed(w.temp_mean_c_vs_last_week as number | null, " °C")}
            </dd>
            <dt>Sunshine</dt>
            <dd>
              {w.sunshine_vs_last_week == null
                ? "-"
                : `${Number(w.sunshine_vs_last_week) >= 0 ? "+" : ""}${Number(w.sunshine_vs_last_week).toFixed(0)}% on last week`}
            </dd>
            <dt>Cloud cover</dt>
            <dd>
              {w.cloud_pct == null ? "-" : `${Number(w.cloud_pct).toFixed(0)}%`}
              {signed(w.cloud_pct_vs_last_week as number | null, " pts", 0)}
            </dd>
          </dl>
          <p className="muted small">Average over 8 big cities and 3 solar and wind sites, from Open-Meteo's latest run.</p>
        </section>
      </div>
    </>
  );
}
