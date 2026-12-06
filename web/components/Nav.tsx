"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

const PAGES = [
  { href: "/", label: "Tomorrow" },
  { href: "/track/", label: "Track record" },
  { href: "/backtest/", label: "Backtest" },
];

export default function Nav() {
  const path = usePathname();
  return (
    <nav>
      {PAGES.map((p) => (
        <Link key={p.href} href={p.href} className={path === p.href ? "active" : undefined}>
          {p.label}
        </Link>
      ))}
    </nav>
  );
}
