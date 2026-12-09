import type { Metadata } from "next";
import Link from "next/link";

import Nav from "@/components/Nav";
import "./globals.css";

export const metadata: Metadata = {
  title: "IEX price forecast",
  description:
    "Tomorrow's IEX Day-Ahead Market price for every 15-minute block, with an uncertainty band, trading signals and a battery plan.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>
        <header className="top">
          <div className="wrap bar">
            <Link href="/" className="brand">
              IEX day-ahead forecast
            </Link>
            <Nav />
          </div>
        </header>
        <main className="wrap">{children}</main>
        <footer className="wrap foot">
          LightGBM retrained before every forecast on IEX Day-Ahead Market prices since April 2022 and Open-Meteo
          weather forecasts. A research project, not trading advice.{" "}
          <a href="https://github.com/Codeaholic10/IEX-pred/blob/main/docs/writeup.md">How it was built</a> ·{" "}
          <a href="https://github.com/Codeaholic10/IEX-pred">Code on GitHub</a>
        </footer>
      </body>
    </html>
  );
}
