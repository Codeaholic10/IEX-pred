import type { Hour } from "@/lib/data";
import { hh } from "@/lib/data";

const ARROW = { rise: "▲", fall: "▼", wait: "" } as const;

/** 24 cells, one per hour: green for rise, red for fall, grey for "no strong signal". */
export default function SignalStrip({ hours }: { hours: Hour[] }) {
  return (
    <div className="strip">
      {hours.map((h) => (
        <div
          key={h.hour}
          className={`cell ${h.signal}`}
          title={`${hh(h.hour)}: ${h.signal === "wait" ? "no strong signal" : h.signal} (${h.move_pct > 0 ? "+" : ""}${h.move_pct.toFixed(0)}% vs yesterday, ${h.confidence} confidence)`}
        >
          <span className="arrow">{ARROW[h.signal]}</span>
          <span className="hr">{h.hour % 3 === 0 ? String(h.hour).padStart(2, "0") : ""}</span>
        </div>
      ))}
    </div>
  );
}
