"use client";

import { useEffect, useRef, useState } from "react";

export type Line = { label: string; values: (number | null)[]; color: string; dashed?: boolean; width?: number };
type Props = {
  labels: string[]; // one per point, shown on hover
  ticks: number; // label every n-th point on the x axis
  lines: Line[];
  band?: { label: string; lo: number[]; hi: number[] };
  format: (v: number) => string;
  height?: number;
};

const M = { l: 56, r: 12, t: 12, b: 26 };

/** Drawing width in SVG units: narrower on phones, so labels stay readable when scaled down. */
function useWidth(): number {
  const [w, setW] = useState(800);
  useEffect(() => {
    const m = window.matchMedia("(max-width: 600px)");
    const update = () => setW(m.matches ? 420 : 800);
    update();
    m.addEventListener("change", update);
    return () => m.removeEventListener("change", update);
  }, []);
  return w;
}

function niceMax(v: number): [number, number] {
  for (const step of [100, 200, 250, 500, 1000, 2000, 2500, 5000, 10000]) {
    if (v / step <= 6) return [Math.ceil(v / step) * step, step];
  }
  return [v, v];
}

/** A line chart with an optional shaded band (P10-P90) and a hover read-out. */
export default function BandChart({ labels, ticks, lines, band, format, height = 300 }: Props) {
  const [hover, setHover] = useState<number | null>(null);
  const svg = useRef<SVGSVGElement>(null);
  const W = useWidth();
  const n = labels.length;
  const all = [...lines.flatMap((l) => l.values), ...(band?.hi ?? [])].filter((v): v is number => v != null);
  const [top, step] = niceMax(Math.max(1, ...all));
  const x = (i: number) => M.l + (i * (W - M.l - M.r)) / Math.max(1, n - 1);
  const y = (v: number) => height - M.b - (v / top) * (height - M.t - M.b);
  const path = (vals: (number | null)[]) =>
    vals.map((v, i) => (v == null ? "" : `${i && vals[i - 1] != null ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`)).join("");

  const onMove = (e: React.PointerEvent<SVGSVGElement>) => {
    const r = svg.current!.getBoundingClientRect();
    const px = ((e.clientX - r.left) / r.width) * W;
    const i = Math.round(((px - M.l) / (W - M.l - M.r)) * (n - 1));
    setHover(i >= 0 && i < n ? i : null);
  };

  return (
    <div className="chart">
      <svg ref={svg} viewBox={`0 0 ${W} ${height}`} onPointerMove={onMove} onPointerDown={onMove}
           onPointerLeave={() => setHover(null)} role="img">
        {Array.from({ length: Math.round(top / step) + 1 }, (_, k) => k * step).map((v) => (
          <g key={v}>
            <line x1={M.l} x2={W - M.r} y1={y(v)} y2={y(v)} className="grid" />
            <text x={M.l - 6} y={y(v) + 4} className="axis" textAnchor="end">
              {v >= 1000 ? `${v / 1000}k` : v}
            </text>
          </g>
        ))}
        {labels.map((l, i) =>
          i % ticks === 0 ? (
            <text key={i} x={x(i)} y={height - 6} className="axis" textAnchor="middle">
              {l}
            </text>
          ) : null,
        )}
        {band && (
          <path
            className="band"
            d={`${band.hi.map((v, i) => `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`).join("")}${band.lo
              .map((v, i) => `L${x(n - 1 - i).toFixed(1)},${y(band.lo[n - 1 - i]).toFixed(1)}`)
              .join("")}Z`}
          />
        )}
        {lines.map((l) => (
          <path key={l.label} d={path(l.values)} fill="none" stroke={l.color} strokeWidth={l.width ?? 2}
                strokeDasharray={l.dashed ? "5 4" : undefined} />
        ))}
        {hover != null && <line x1={x(hover)} x2={x(hover)} y1={M.t} y2={height - M.b} className="cursor" />}
      </svg>
      <div className="readout">
        {hover == null ? (
          <span className="muted">Hover or tap the chart for values</span>
        ) : (
          <>
            <strong>{labels[hover]}</strong>
            {lines.map((l) => (
              <span key={l.label}>
                <i style={{ background: l.color }} /> {l.label}: {l.values[hover] == null ? "-" : format(l.values[hover]!)}
              </span>
            ))}
            {band && (
              <span>
                <i className="swatch-band" /> {band.label}: {format(band.lo[hover])} to {format(band.hi[hover])}
              </span>
            )}
          </>
        )}
      </div>
    </div>
  );
}
