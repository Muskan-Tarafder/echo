import type { Metadata } from "next";
import { Bricolage_Grotesque, Public_Sans, Noto_Sans_Devanagari } from "next/font/google";
import Link from "next/link";
import "./globals.css";

const display = Bricolage_Grotesque({ subsets: ["latin"], variable: "--font-display" });
const body = Public_Sans({ subsets: ["latin"], variable: "--font-body" });
const deva = Noto_Sans_Devanagari({ subsets: ["devanagari"], variable: "--font-deva" });

export const metadata: Metadata = {
  title: "Echo: hears what's real",
  description:
    "Echo reads multilingual, code-switched phone audio and flags cloned voices, edited recordings and fake backgrounds.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${body.variable} ${deva.variable}`}>
      <body>
        <header className="top">
          <Link href="/" className="brand">Echo</Link>
          <nav>
            <Link href="/console/">Console</Link>
            <Link href="/attack-lab/">Attack lab</Link>
            <Link href="/about/">About</Link>
          </nav>
        </header>
        <main>{children}</main>
        <footer className="foot">
          <p>
            The scenes on this site are precomputed examples built from generated, placeholder
            audio. No real calls are used.
          </p>
        </footer>
      </body>
    </html>
  );
}
