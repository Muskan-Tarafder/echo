"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";

const LINKS = [
  { href: "/console/", label: "Console" },
  { href: "/attack-lab/", label: "Attack lab" },
  { href: "/about/", label: "About" },
];

export default function Nav() {
  const path = usePathname();
  return (
    <header className="top">
      <div className="top-in">
        <Link href="/" className="brand">Echo</Link>
        <nav>
          {LINKS.map((l) => (
            <Link key={l.href} href={l.href} aria-current={path === l.href ? "page" : undefined}>
              {l.label}
            </Link>
          ))}
        </nav>
      </div>
    </header>
  );
}
