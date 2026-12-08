"use client";

import { useEffect, useState } from "react";

/** Where the JSON files live. In production: the `live` branch, which the daily
 * GitHub job updates each morning. For a local preview set
 * NEXT_PUBLIC_DATA_URL=/data and run `python -m src.live.daily --out web/public/data`. */
export const DATA_URL = (
  process.env.NEXT_PUBLIC_DATA_URL ?? "https://raw.githubusercontent.com/Codeaholic10/IEX-pred/live"
).replace(/\/$/, "");

export type Block = { block: number; time: string; p10: number; p50: number; p90: number; yesterday: number | null };
export type Hour = {
  hour: number;
  signal: "rise" | "fall" | "wait";
  confidence: "high" | "low";
  move_pct: number;
  p50: number;
  yesterday: number;
};
export type Driver = { feature: string; label: string; effect_rs_mwh: number };
export type Latest = {
  made_at: string;
  deadline?: string; // when bids for delivery_date close (UTC)
  on_time?: boolean;
  delivery_date: string;
  model: string;
  brief: string[];
  day_mean: number;
  yesterday_mean: number;
  blocks: Block[];
  hours: Hour[];
  threshold: number;
  battery: { charge_hours: number[]; discharge_hours: number[]; forecast_value_rs: number };
  weather: Record<string, number | string | null>;
  drivers: Driver[];
};
export type TrackDay = { delivery_date: string; mae: number; mae_day_before: number; coverage: number; on_time?: boolean };
export type Track = {
  first_day: string | null;
  days: TrackDay[];
  summary: { days: number; late_days?: number; mae: number | null; mae_day_before: number | null; coverage: number | null };
  last: {
    date: string;
    on_time?: boolean;
    blocks: { time: string; p10: number; p50: number; p90: number; actual: number }[];
  } | null;
};
export type Backtest = {
  leaderboard: Record<string, string | number>[];
  battery: Record<string, string | number>[];
  signals: Record<string, string | number>[];
};

export function useData<T>(name: string): { data?: T; error?: string } {
  const [state, setState] = useState<{ data?: T; error?: string }>({});
  useEffect(() => {
    let alive = true;
    fetch(`${DATA_URL}/${name}`, { cache: "no-store" })
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`${name}: HTTP ${r.status}`))))
      .then((data: T) => alive && setState({ data }))
      .catch((e: Error) => alive && setState({ error: e.message }));
    return () => {
      alive = false;
    };
  }, [name]);
  return state;
}

export const rs = (x: number | null | undefined, digits = 0) =>
  x == null ? "-" : `Rs ${x.toLocaleString("en-IN", { maximumFractionDigits: digits, minimumFractionDigits: digits })}`;

export const pct = (x: number | null | undefined, digits = 0) => (x == null ? "-" : `${(x * 100).toFixed(digits)}%`);

/** 1078.9 -> "1,079" (Indian digit grouping). */
export const num = (x: number | null | undefined, digits = 0) =>
  x == null ? "-" : x.toLocaleString("en-IN", { maximumFractionDigits: digits, minimumFractionDigits: digits });

export const hh = (h: number) => `${String(h % 24).padStart(2, "0")}:00`;

/** "2026-12-06" -> "Sun 6 Dec 2026" */
export const longDate = (iso: string) =>
  new Date(`${iso}T00:00:00`).toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", year: "numeric" });

/** Consecutive hours as spans: [13, 14, 19, 20] -> "13:00-15:00, 19:00-21:00" */
export function spans(hours: number[]): string {
  const runs: [number, number][] = [];
  for (const h of [...hours].sort((a, b) => a - b)) {
    const last = runs[runs.length - 1];
    if (last && last[1] === h) last[1] = h + 1;
    else runs.push([h, h + 1]);
  }
  return runs.map(([a, b]) => `${hh(a)}-${hh(b)}`).join(", ");
}
