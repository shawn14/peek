"use client";
import { useEffect, useRef, useState } from "react";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";
import { NextChapter } from "@/components/NextChapter";
import { TokenMeter } from "@/components/Tape";

type Step =
  | { kind: "tool"; step: number; tokens: number; wants: string; result: string }
  | { kind: "answer"; step: number; tokens: number; text: string };
type Task = { task: string; steps: Step[] };
type Data = { stage3: { tasks: Task[] } };

const LOOP_SNIPPET = `def run_agent(task: str) -> str:
    transcript = [("User", task)]

    for step in range(1, MAX_STEPS + 1):
        raw, tokens = oracle(render(transcript))   # replay world, get move
        reply, call = clip_at_tool_call(raw)
        transcript.append(("Assistant", reply))

        if call is None:                           # plain words = done
            return reply

        if not approve(call):                      # the permission gate
            transcript.append(("Tool result", "User declined this tool call."))
            continue

        result = run_tool(call)                    # do the thing
        transcript.append(("Tool result", result)) # feed it back, go again

    return "(hit MAX_STEPS — the leash did its job)"`;

export default function LoopPage() {
  const [data, setData] = useState<Data | null>(null);
  const [taskIdx, setTaskIdx] = useState(0);
  const [cursor, setCursor] = useState(0); // how many steps revealed
  const [playing, setPlaying] = useState(false);
  const timer = useRef<ReturnType<typeof setInterval> | null>(null);

  useEffect(() => {
    fetch("/data/agents/journey.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  const task = data?.stage3.tasks[taskIdx];
  const steps = task?.steps ?? [];
  const shown = steps.slice(0, cursor);
  const done = cursor >= steps.length;

  useEffect(() => {
    if (playing && !done) {
      timer.current = setInterval(() => setCursor((c) => c + 1), 1400);
    }
    return () => {
      if (timer.current) clearInterval(timer.current);
    };
  }, [playing, done]);

  useEffect(() => {
    if (done) setPlaying(false);
  }, [done]);

  const reset = (idx: number) => {
    setTaskIdx(idx);
    setCursor(0);
    setPlaying(false);
  };

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="03" slug="loop" title="The loop is the agent">
          <p>
            In chapter 02 you carried tool results back to the model by hand.
            These fifteen lines automate you away — and they are the entire
            secret of every agent product you have ever used:{" "}
            <em>
              while the model keeps asking for tools, run the tool, feed the
              result back, call the model again.
            </em>{" "}
            Claude Code is this loop. Everything else — permissions, memory,
            subagents — is bolted onto it.
          </p>
        </ChapterHeader>

        <Code caption="The whole genre" source="tiny-agent/03_loop.py">
          {LOOP_SNIPPET}
        </Code>

        <p className="text-zinc-700 leading-relaxed mb-4">
          Three details worth noticing before you run it. The exit condition is{" "}
          <strong>plain words</strong> — the loop ends when the model stops
          asking, not when code decides it&apos;s done.{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">MAX_STEPS</code>{" "}
          is a leash: a confused model plus a loop is an infinite bill. And{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">approve()</code>{" "}
          sits exactly between parse and run — that one function <em>is</em>{" "}
          every permission system you&apos;ve ever clicked through
          (&quot;dangerously skip permissions&quot; is{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">return True</code>).
        </p>

        <h2 className="text-xl font-semibold mt-10 mb-3">Run the recording</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          The same seed question, third chapter in a row — but this time nobody
          helps. Every step below is the real run: real commands, real output,
          real token counts.
        </p>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 my-6">
          <div className="flex flex-wrap items-center gap-2 mb-4">
            {data?.stage3.tasks.map((t, i) => (
              <button
                key={i}
                onClick={() => reset(i)}
                className={`px-3 py-1.5 rounded-lg text-xs font-mono border transition-colors ${
                  taskIdx === i
                    ? "bg-zinc-900 text-white border-zinc-900"
                    : "border-zinc-300 text-zinc-600 hover:border-zinc-500"
                }`}
              >
                task {i + 1}
              </button>
            ))}
            <div className="flex-1" />
            <button
              onClick={() => (done ? (setCursor(0), setPlaying(true)) : setPlaying((p) => !p))}
              disabled={!data}
              className="px-4 py-1.5 rounded-lg bg-emerald-700 text-white text-sm font-mono hover:bg-emerald-600 transition-colors disabled:opacity-40"
            >
              {done ? "↺ replay" : playing ? "pause" : "▶ play"}
            </button>
            <button
              onClick={() => setCursor((c) => Math.min(c + 1, steps.length))}
              disabled={!data || done}
              className="px-4 py-1.5 rounded-lg border border-zinc-300 text-sm font-mono text-zinc-700 hover:border-zinc-500 transition-colors disabled:opacity-40"
            >
              step
            </button>
          </div>

          <div className="font-mono text-[13px] mb-4">
            <span className="text-emerald-700 font-semibold">task&gt;</span>{" "}
            {task?.task ?? "…loading the real recording"}
          </div>

          <div className="space-y-3">
            {shown.map((s, i) =>
              s.kind === "tool" ? (
                <div key={i} className="rounded-lg border border-zinc-200 p-3">
                  <div className="text-xs uppercase tracking-wider text-violet-700 mb-1 font-mono">
                    step {s.step} · {s.tokens.toLocaleString()} tok · the model asks
                  </div>
                  <div className="font-mono text-[12.5px] text-zinc-800 break-all">
                    {s.wants}
                  </div>
                  {s.result && (
                    <div className="mt-2 font-mono text-[12px] text-zinc-500 whitespace-pre-wrap border-t border-zinc-100 pt-2">
                      → {s.result.length > 260 ? s.result.slice(0, 260) + " …" : s.result}
                    </div>
                  )}
                </div>
              ) : (
                <div key={i} className="rounded-lg border border-emerald-200 bg-emerald-50 p-3">
                  <div className="text-xs uppercase tracking-wider text-emerald-700 mb-1 font-mono">
                    step {s.step} · {s.tokens.toLocaleString()} tok · plain words — the loop exits
                  </div>
                  <div className="text-sm whitespace-pre-wrap">{s.text}</div>
                </div>
              ),
            )}
          </div>

          {shown.length > 0 && (
            <div className="mt-5 pt-4 border-t border-zinc-100">
              <TokenMeter
                values={shown.map((s) => s.tokens)}
                max={Math.max(...steps.map((s) => s.tokens))}
                label="context size per call — the transcript is replayed every step"
              />
            </div>
          )}
        </div>

        <p className="text-zinc-700 leading-relaxed">
          Watch the meter, not just the answer. Every step re-sends the whole
          transcript, and tool results — entire files — pile in fast. On task 1
          the third call already carries{" "}
          {data?.stage3.tasks[0]?.steps.at(-1)?.tokens.toLocaleString() ?? "…"}{" "}
          tokens. Left alone, this line grows until the agent gets slow, then
          expensive, then dies mid-thought. Giving the intern an attention span
          is the next chapter — including the doom loop we hit for real while
          building it.
        </p>

        <NextChapter
          href="/agents"
          num="04"
          title="The attention span — coming next on the track"
        />
      </main>
    </>
  );
}
