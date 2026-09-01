"use client";
import { useEffect, useState } from "react";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";
import { NextChapter } from "@/components/NextChapter";

type Ev =
  | { kind: "call"; step: number; tokens: number; wants: string; result: string }
  | { kind: "compact"; over: number; budget: number; before?: number; after?: number }
  | { kind: "answer"; step: number; tokens: number; text: string }
  | { kind: "leash" };
type Run = { task: string; events: Ev[] };
type Data = { stage4: Run; thrash: Run };

const COMPACT_SNIPPET = `def compact(transcript):
    """Squash the middle of the transcript into a short recap.

    keep VERBATIM:  the original task (turn 0) + the last 3 turns
    summarize:      everything in between — one oracle call, then
                    the recap REPLACES those turns forever
    """
    head, middle, tail = transcript[:1], transcript[1:-3], transcript[-3:]
    if not middle:
        return transcript          # nothing squashable yet

    middle_text = "\\n\\n".join(f"{s}: {t}" for s, t in middle)
    recap, _ = oracle(
        "Summarize this work-in-progress into <=8 tight bullets an assistant "
        "needs to CONTINUE the job. Say explicitly which files were already "
        "read IN FULL, and keep the key facts learned from each:\\n\\n"
        + middle_text,
        system=NOTETAKER,
    )
    return head + [("Recap of earlier work (already done — do not redo it)",
                    recap)] + tail`;

const BUDGET_SNIPPET = `# We estimate the NEXT call's size (≈4 chars/token) and compact
# BEFORE making it — pay the toll at the gate, not after crossing.
estimate = len(render(transcript)) // 4
if estimate > TOKEN_BUDGET:
    transcript = compact(transcript)`;

function fileOf(wants: string): string {
  const m = wants.match(/([0-9]{2}_[a-z_]+\.py)/);
  return m ? m[1] : "…";
}

function RunLane({ run, budget, healthy }: { run: Run; budget: number; healthy: boolean }) {
  const calls = run.events.filter((e) => e.kind === "call" || e.kind === "answer") as Extract<
    Ev,
    { kind: "call" } | { kind: "answer" }
  >[];
  const max = Math.max(...calls.map((c) => c.tokens), budget);
  return (
    <div>
      <div className="flex items-end gap-1.5 overflow-x-auto pb-1" style={{ minHeight: "120px" }}>
        {run.events.map((e, i) => {
          if (e.kind === "compact")
            return (
              <div key={i} className="flex flex-col items-center self-end pb-0.5 shrink-0" title="compaction">
                <span className="text-amber-600 text-sm">✂</span>
              </div>
            );
          if (e.kind === "leash")
            return (
              <div key={i} className="self-end shrink-0 rounded-md border border-red-200 bg-red-50 px-2 py-1 text-[11px] font-mono text-red-700">
                hit MAX_STEPS
              </div>
            );
          const h = Math.max(6, (e.tokens / max) * 84);
          const isAnswer = e.kind === "answer";
          return (
            <div key={i} className="flex flex-col items-center gap-0.5 shrink-0">
              <span className="text-[9px] font-mono text-zinc-400 tabular-nums">
                {(e.tokens / 1000).toFixed(1)}k
              </span>
              <div
                className={`w-6 rounded-t ${isAnswer ? "bg-emerald-600" : healthy ? "bg-zinc-400" : "bg-zinc-400"}`}
                style={{ height: `${h}px` }}
                title={`step ${e.step} · ${e.tokens.toLocaleString()} tok`}
              />
              <span className="text-[9px] font-mono text-zinc-400">
                {isAnswer ? "✓" : fileOf((e as { wants: string }).wants).slice(0, 2)}
              </span>
            </div>
          );
        })}
      </div>
      <div className="relative mt-1 border-t border-dashed border-amber-300">
        <span className="absolute right-0 -top-4 text-[10px] font-mono text-amber-600">
          budget {budget.toLocaleString()}
        </span>
      </div>
    </div>
  );
}

export default function ContextPage() {
  const [data, setData] = useState<Data | null>(null);
  const [which, setWhich] = useState<"healthy" | "thrash">("healthy");

  useEffect(() => {
    fetch("/data/agents/journey.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  const run = data ? (which === "healthy" ? data.stage4 : data.thrash) : null;
  const compactions = run?.events.filter((e) => e.kind === "compact").length ?? 0;
  const answer = run?.events.find((e) => e.kind === "answer") as
    | Extract<Ev, { kind: "answer" }>
    | undefined;

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="04" slug="context" title="The attention span">
          <p>
            You&apos;ve watched the token meter climb in every chapter so far.
            That line only goes up: the transcript is replayed into every call,
            and tool results — whole files — pile in fast. Left alone, the
            intern gets slow, then expensive, then overflows the context window
            and dies mid-thought. Every real harness fixes this the same way:
            when the notebook gets fat, <strong>rewrite history</strong>.
          </p>
        </ChapterHeader>

        <h2 className="text-xl font-semibold mt-10 mb-3">Compaction is lossy on purpose</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          Keep the task and the recent turns verbatim; squash everything in
          between into a short recap written by one extra model call. The recap{" "}
          <em>replaces</em>{" "}those turns forever. The intern will remember it
          read three files; it will no longer remember every line of them.
          Memory that fits beats memory that&apos;s complete. (Claude Code
          calls this auto-compaction — same trade.)
        </p>
        <Code caption="Rewriting history" source="tiny-agent/04_context.py">
          {COMPACT_SNIPPET}
        </Code>
        <Code caption="When to fire — before the next call, not after" source="tiny-agent/04_context.py">
          {BUDGET_SNIPPET}
        </Code>

        <h2 className="text-xl font-semibold mt-10 mb-3">
          Same task, two budgets — one survives
        </h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          Both runs below are real recordings of the same task (&quot;read
          three files, explain how they build on each other&quot;). The only
          difference is the budget. We hit the second one by accident while
          building this stage — it&apos;s the most instructive bug of the whole
          project:
        </p>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 my-6">
          <div className="flex gap-2 mb-5">
            <button
              onClick={() => setWhich("healthy")}
              className={`px-3 py-1.5 rounded-lg text-sm font-mono border transition-colors ${
                which === "healthy"
                  ? "bg-emerald-700 text-white border-emerald-700"
                  : "border-zinc-300 text-zinc-600 hover:border-zinc-500"
              }`}
            >
              budget 4,000 — fits the job
            </button>
            <button
              onClick={() => setWhich("thrash")}
              className={`px-3 py-1.5 rounded-lg text-sm font-mono border transition-colors ${
                which === "thrash"
                  ? "bg-amber-600 text-white border-amber-600"
                  : "border-zinc-300 text-zinc-600 hover:border-zinc-500"
              }`}
            >
              budget 2,500 — the doom loop
            </button>
          </div>

          {run ? (
            <>
              <RunLane run={run} budget={which === "healthy" ? 4000 : 2500} healthy={which === "healthy"} />
              <p className="text-sm text-zinc-600 mt-6">
                {which === "healthy" ? (
                  <>
                    Climb, climb, climb, <span className="text-amber-600">✂ one compaction</span>{" "}
                    (21,410 → 16,167 chars), then the answer on step 4 without
                    re-reading anything — the recap held.
                  </>
                ) : (
                  <>
                    The budget is <em>smaller than the working set</em>{" "}— the
                    recap keeps squashing content the intern still needs, so it
                    re-reads the same three files forever: {compactions}{" "}
                    compactions, every re-read re-tripping the budget, until the{" "}
                    <span className="font-mono text-red-600">MAX_STEPS</span>{" "}
                    leash yanks. Watch the bar labels: 01 → 02 → 03 → 01 → 02 →
                    03…
                  </>
                )}
              </p>
              {which === "healthy" && answer && (
                <details className="mt-4">
                  <summary className="text-sm text-zinc-500 cursor-pointer">
                    the answer it gave after compaction (real)
                  </summary>
                  <div className="mt-2 rounded-lg bg-zinc-50 border border-zinc-200 p-3 text-sm whitespace-pre-wrap">
                    {answer.text}
                  </div>
                </details>
              )}
            </>
          ) : (
            <p className="text-sm text-zinc-400">…loading the real recordings</p>
          )}
        </div>

        <p className="text-zinc-700 leading-relaxed">
          The rule that falls out: <strong>your budget must exceed the
          working set</strong>, or the agent thrashes — summarize harder, or
          keep the bulk out of the transcript entirely. That second option is
          chapter 06. But first: everything in this chapter dies when the
          process exits. The intern still won&apos;t know you tomorrow.
        </p>

        <NextChapter href="/agents/memory" num="05" title="Remember me tomorrow" />
      </main>
    </>
  );
}
