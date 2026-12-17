import type { Metadata } from "next";
import { Bricolage_Grotesque, Public_Sans, Noto_Sans_Devanagari } from "next/font/google";
import Nav from "@/components/Nav";
import { SettingProvider } from "@/components/SettingContext";
import "./globals.css";

const display = Bricolage_Grotesque({ subsets: ["latin"], variable: "--font-display" });
const body = Public_Sans({ subsets: ["latin"], variable: "--font-body" });
const deva = Noto_Sans_Devanagari({ subsets: ["devanagari"], variable: "--font-deva" });

export const metadata: Metadata = {
  title: "Echo: which parts of a call to doubt",
  description:
    "Echo reads Hindi and English phone calls and flags cloned voices, edited recordings and backgrounds that don't fit, with the evidence for each.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${display.variable} ${body.variable} ${deva.variable}`}>
      <body>
        <SettingProvider>
          <Nav />
          <main>{children}</main>
        <footer className="foot">
          <p>
            The scenes on this site are precomputed examples. The voices are generated and no real
            calls are used.
          </p>
        </footer>
        </SettingProvider>
      </body>
    </html>
  );
}
