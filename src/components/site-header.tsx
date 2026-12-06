"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";

import { cn } from "cn";

const LINKS = [
  { href: "/", label: "Studio" },
  { href: "/train", label: "Train" },
];

export function SiteHeader() {
  const pathname = usePathname();

  return (
    <header className="sticky top-0 z-20 border-b border-border/80 bg-background/80 backdrop-blur-md">
      <div className="mx-auto flex h-16 w-full max-w-6xl items-center justify-between gap-4 px-4 lg:px-8">
        <Link href="/" className="flex items-center gap-3">
          <span className="relative grid size-8 place-items-center rounded-full bg-card ring-1 ring-border">
            <span className="firefly-glow size-2.5 rounded-full bg-primary shadow-[0_0_16px_var(--primary)]" />
          </span>
          <span className="font-heading text-xl tracking-tight text-foreground">ProxyFirefly</span>
        </Link>
        <nav className="flex items-center gap-1 rounded-full bg-card p-1 ring-1 ring-border">
          {LINKS.map((link) => {
            const active = pathname === link.href;
            return (
              <Link
                key={link.href}
                href={link.href}
                className={cn(
                  "rounded-full px-3 py-1.5 text-sm text-muted-foreground transition-colors",
                  active && "bg-primary text-primary-foreground",
                )}
                aria-current={active ? "page" : undefined}
              >
                {link.label}
              </Link>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
