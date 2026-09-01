"use client";
import { useEffect, useState } from "react";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";
import { NextChapter } from "@/components/NextChapter";

type HelperStep = { step: number; tokens: number; wants?: string; answered?: boolean };
type Ev =
  | { kind: "call"; step: number; tokens: number; wants: string }
  | { kind: "helper"; steps: HelperStep[]; peak: number }
  | { kind: "answer"; tokens: number; text: string };
type Data = { stage6: { task: string; events: Ev[] } };

const DELEGATE_SNIPPET = `if call["tool"] == "delegate":
    # The new branch: the "tool" is a whole fresh agent. Nothing
    # of the parent's transcript crosses this line — only the task
    # text goes down, only the final answer comes back up.
    result = run_agent(call["args"]["task"], depth + 1)
else:
    result = run_tool(call)

transcript.append(("Tool result", result))`;

const MENU_SNIPPET = `- delegate: hand ONE self-contained subtask to a helper who
  starts with a FRESH EMPTY transcript (they know nothing you know — put
  everything needed in the task text). args: {"task": string}. The helper
  has bash and read_file. Their final answer comes back as your tool
  result. Use it for reading-heavy subtasks so YOUR transcript stays small.`;

export default function SubagentsPage() {
  const [data, setData] = useState<Data | null>(null);
  const [cursor, setCursor] = useState(1);

  useEffect(() => {
    fetch("/data/agents/journey.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  const events = data?.stage6.events ?? [];
  const shown = events.slice(0, cursor);
  const done = cursor >= events.length;

  const parentPeak = Math.max(
    ...events.filter((e): e is Extract<Ev, { kind: "call" | "answer" }> => e.kind !== "helper").map((e) => e.tokens),
    0,
  );
  const helperPeaks = events
    .filter((e): e is Extract<Ev, { kind: "helper" }> => e.kind === "helper")
    .map((e) => e.peak);

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="06" slug="subagents" title="Coworkers">
          <p>
            Chapter 04 fought context bloat by summarizing history after the
            damage was done. There&apos;s a slicker defense: don&apos;t let the
            bulk into your transcript in the first place. Hand the messy
            subtask to a <strong>helper with a fresh, empty transcript</strong>{" "}
            who does the dirty reading and sends back only the conclusion. The
            twist that makes it cheap: spawning a helper is{" "}
            <em>just another tool</em>{" "}— and the tool&apos;s implementation is
            the same agent loop, called recursively.
          </p>
        </ChapterHeader>

        <h2 className="text-xl font-semibold mt-10 mb-3">One menu line, one branch</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">delegate</code>{" "}
          sits in the system-prompt menu right next to{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">bash</code>. Note
          the phrase doing the heavy lifting: <em>they know nothing you
          know</em>{" "}— a fresh transcript means the task text must carry
          everything:
        </p>
        <Code caption="The menu line" source="tiny-agent/06_subagents.py">
          {MENU_SNIPPET}
        </Code>
        <Code caption="The entire implementation — ~10 new lines" source="tiny-agent/06_subagents.py">
          {DELEGATE_SNIPPET}
        </Code>
        <p className="text-zinc-700 leading-relaxed mb-4">
          (Helpers get the same menu <em>minus</em>{" "}delegate — a depth-1 org
          chart. Give helpers helpers and you&apos;ll invent middle
          management.) This is exactly Claude Code&apos;s Agent tool: parent
          stays skinny, children eat the files, only conclusions flow up.
        </p>

        <h2 className="text-xl font-semibold mt-10 mb-3">Watch the org chart run</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          The real recording: the intern is told to summarize two files{" "}
          <em>without reading them itself</em>. Step through and watch what
          crosses the line between lanes — and what doesn&apos;t:
        </p>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 my-6">
          <div className="font-mono text-[13px] mb-4">
            <span className="text-emerald-700 font-semibold">task&gt;</span>{" "}
            {data?.stage6.task ?? "…loading the real recording"}
          </div>

          <div className="space-y-3">
            {shown.map((e, i) => {
              if (e.kind === "call")
                return (
                  <div key={i} className="rounded-lg border border-zinc-200 p-3">
                    <div className="text-xs uppercase tracking-wider text-zinc-500 mb-1 font-mono">
                      parent · step {e.step} · {e.tokens.toLocaleString()} tok
                    </div>
                    <div className="font-mono text-[12.5px] text-zinc-800 break-all">
                      {e.wants.length > 160 ? e.wants.slice(0, 160) + " …" : e.wants}
                    </div>
                  </div>
                );
              if (e.kind === "helper")
                return (
                  <div key={i} className="ml-6 rounded-lg border border-violet-200 bg-violet-50 p-3">
                    <div className="text-xs uppercase tracking-wider text-violet-700 mb-2 font-mono">
                      helper spawned — fresh, empty transcript
                    </div>
                    <div className="space-y-1.5">
                      {e.steps.map((s, j) => (
                        <div key={j} className="font-mono text-[12px] text-violet-900">
                          [step {s.step} · {s.tokens.toLocaleString()} tok]{" "}
                          {s.answered
                            ? "answers — one sentence goes back up"
                            : s.wants && s.wants.length > 110
                              ? s.wants.slice(0, 110) + " …"
                              : s.wants}
                        </div>
                      ))}
                    </div>
                    <div className="mt-2 text-xs text-violet-700 font-mono">
                      peak context: {e.peak.toLocaleString()} tok — it swallowed the file so the parent didn&apos;t have to
                    </div>
                  </div>
                );
              return (
                <div key={i} className="rounded-lg border border-emerald-200 bg-emerald-50 p-3">
                  <div className="text-xs uppercase tracking-wider text-emerald-700 mb-1 font-mono">
                    parent answers · {e.tokens.toLocaleString()} tok
                  </div>
                  <div className="text-sm whitespace-pre-wrap">{e.text}</div>
                </div>
              );
            })}
          </div>

          {!done && data && (
            <button
              onClick={() => setCursor((c) => c + 1)}
              className="mt-4 px-4 py-2 rounded-lg bg-zinc-900 text-white text-sm font-mono hover:bg-zinc-700 transition-colors"
            >
              step
            </button>
          )}

          {done && data && (
            <div className="mt-5 pt-4 border-t border-zinc-100">
              <div className="text-xs uppercase tracking-wider text-zinc-500 mb-2">
                the economics, from this run
              </div>
              <div className="flex items-end gap-6">
                <div className="text-center">
                  <div className="text-2xl font-mono font-semibold text-zinc-800">
                    {parentPeak.toLocaleString()}
                  </div>
                  <div className="text-xs text-zinc-500">parent peak (tok)</div>
                </div>
                {helperPeaks.map((p, i) => (
                  <div key={i} className="text-center">
                    <div className="text-2xl font-mono font-semibold text-violet-700">
                      {p.toLocaleString()}
                    </div>
                    <div className="text-xs text-zinc-500">helper {i + 1} peak</div>
                  </div>
                ))}
              </div>
              <p className="text-sm text-zinc-500 mt-3">
                The helpers peaked at ~3.5× the parent — they ate whole files.
                The parent&apos;s transcript only ever held task text and
                conclusions. That&apos;s the entire economics of subagents:
                context isolation, bought for one recursive call.
              </p>
            </div>
          )}
        </div>

        <p className="text-zinc-700 leading-relaxed">
          The intern now has a notebook, hands, initiative, an attention span,
          a memory, and coworkers. One chapter left: put it all in one file,
          give it a point of view, and meet the thing you&apos;ve actually been
          building.
        </p>

        <NextChapter href="/agents/personal" num="07" title="Your intern" />
      </main>
    </>
  );
}
