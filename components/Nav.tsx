"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { BRAND } from "@/lib/brand";

type Item = { href: string; label: string; num?: string };
type Track = {
  key: string;
  button: string;
  accent: string;
  intro: Item;
  chapters: Item[];
  extras?: { heading: string; items: Item[] };
};

const TRACKS: Track[] = [
  {
    key: "kid",
    button: "the kid — LLM",
    accent: "text-zinc-900",
    intro: { href: "/", label: "Track overview" },
    chapters: [
      { href: "/task", label: "Pick a task", num: "01" },
      { href: "/tokens", label: "Build a vocabulary", num: "02" },
      { href: "/embeddings", label: "Give each letter meaning", num: "03" },
      { href: "/position", label: "Tell it where things are", num: "04" },
      { href: "/attention", label: "Let positions look at each other", num: "05" },
      { href: "/block", label: "Wrap it in a block, stack four", num: "06" },
      { href: "/prediction", label: "Project back to letters", num: "07" },
      { href: "/training", label: "Watch it learn", num: "08" },
      { href: "/process", label: "Behind the scenes", num: "09" },
      { href: "/playground", label: "Now you try", num: "10" },
    ],
    extras: {
      heading: "Labs",
      items: [
        { href: "/atlas", label: "Atlas — all in one picture" },
        { href: "/sparse", label: "Sparse-attention lab" },
      ],
    },
  },
  {
    key: "intern",
    button: "the intern — agents",
    accent: "text-emerald-800",
    intro: { href: "/agents", label: "Track overview" },
    chapters: [
      { href: "/agents/oracle", label: "One phone call", num: "01" },
      { href: "/agents/tools", label: "Give it hands", num: "02" },
      { href: "/agents/loop", label: "The loop is the agent", num: "03" },
      { href: "/agents/context", label: "The attention span", num: "04" },
      { href: "/agents/memory", label: "Remember me tomorrow", num: "05" },
      { href: "/agents/subagents", label: "Coworkers", num: "06" },
      { href: "/agents/personal", label: "Your intern", num: "07" },
    ],
  },
  {
    key: "storyteller",
    button: "the storyteller — TinyStories",
    accent: "text-violet-800",
    intro: { href: "/stories", label: "Track overview" },
    chapters: [
      { href: "/stories/sampling", label: "Choosing the next word", num: "01" },
      { href: "/stories/cache", label: "Stop re-reading the story", num: "02" },
      { href: "/stories/bigger", label: "A bigger kid, a bigger pile", num: "03" },
      { href: "/stories/speculative", label: "The small kid drafts", num: "04" },
    ],
  },
];

export function Nav() {
  const pathname = usePathname();
  const [open, setOpen] = useState<string | null>(null);
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const onDown = (e: MouseEvent) => {
      if (ref.current && !ref.current.contains(e.target as Node)) setOpen(null);
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setOpen(null);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, []);

  useEffect(() => setOpen(null), [pathname]);

  const trackOf = (p: string) =>
    p === "/agents" || p.startsWith("/agents/")
      ? "intern"
      : p === "/stories" || p.startsWith("/stories/")
        ? "storyteller"
        : p === "/"
          ? null
          : "kid";
  const active = trackOf(pathname ?? "/");

  return (
    <nav className="border-b border-zinc-200 bg-white relative z-50" ref={ref}>
      <div className="mx-auto max-w-6xl px-6 py-4 flex flex-wrap items-center gap-x-6 gap-y-2">
        <Link href="/" className="font-bold text-lg tracking-tight whitespace-nowrap">
          {BRAND.name}
          <span className="text-zinc-400">.school</span>
        </Link>
        <div className="flex flex-wrap items-center gap-2">
          {TRACKS.map((t) => {
            const isOpen = open === t.key;
            const isActive = active === t.key;
            const current = [t.intro, ...t.chapters, ...(t.extras?.items ?? [])].find(
              (c) => c.href === pathname,
            );
            return (
              <div key={t.key} className="relative">
                <button
                  onClick={() => setOpen(isOpen ? null : t.key)}
                  aria-expanded={isOpen}
                  className={`px-3 py-1.5 rounded-lg text-sm font-mono border transition-colors ${
                    isActive
                      ? "border-zinc-300 bg-zinc-50 " + t.accent
                      : "border-transparent text-zinc-500 hover:text-zinc-900 hover:border-zinc-200"
                  }`}
                >
                  {t.button}
                  {current?.num && (
                    <span className="ml-2 text-zinc-400">{current.num}/{String(t.chapters.length).padStart(2, "0")}</span>
                  )}
                  <span className="ml-1.5 text-zinc-400">{isOpen ? "▴" : "▾"}</span>
                </button>
                {isOpen && (
                  <div className="absolute left-0 top-full mt-2 w-80 max-w-[calc(100vw-2rem)] rounded-xl border border-zinc-200 bg-white shadow-lg p-2">
                    <Link
                      href={t.intro.href}
                      className={`block px-3 py-2 rounded-lg text-sm font-semibold hover:bg-zinc-50 ${t.accent}`}
                    >
                      {t.intro.label}
                    </Link>
                    <div className="my-1 border-t border-zinc-100" />
                    {t.chapters.map((c) => (
                      <Link
                        key={c.href}
                        href={c.href}
                        className={`flex items-baseline gap-3 px-3 py-1.5 rounded-lg text-sm hover:bg-zinc-50 ${
                          pathname === c.href
                            ? "bg-zinc-50 font-semibold " + t.accent
                            : "text-zinc-700"
                        }`}
                      >
                        <span className="font-mono text-xs text-zinc-300 tabular-nums">{c.num}</span>
                        {c.label}
                      </Link>
                    ))}
                    {t.extras && (
                      <>
                        <div className="mt-1 pt-1 border-t border-zinc-100 px-3 py-1 text-[11px] font-mono uppercase tracking-wider text-zinc-400">
                          {t.extras.heading}
                        </div>
                        {t.extras.items.map((c) => (
                          <Link
                            key={c.href}
                            href={c.href}
                            className={`flex items-baseline gap-3 px-3 py-1.5 rounded-lg text-sm hover:bg-zinc-50 ${
                              pathname === c.href ? "bg-zinc-50 font-semibold" : "text-zinc-700"
                            }`}
                          >
                            <span className="font-mono text-xs text-zinc-300">★</span>
                            {c.label}
                          </Link>
                        ))}
                      </>
                    )}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </nav>
  );
}
