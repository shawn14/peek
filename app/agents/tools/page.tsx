"use client";
import { useEffect, useState } from "react";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";
import { NextChapter } from "@/components/NextChapter";

type Ev =
  | { kind: "order"; text: string; call: unknown; tokens: number }
  | { kind: "result"; text: string }
  | { kind: "clip"; chars: number }
  | { kind: "answer"; text: string; tokens: number };
type Data = { stage2: { events: Ev[] } };

const MENU_SNIPPET = `SYSTEM = """You are the intern, a sharp, concise personal assistant with tools.

To use a tool, reply with ONLY a fenced block like this and nothing else:
\`\`\`tool
{"tool": "bash", "args": {"command": "ls -la"}}
\`\`\`

Available tools:
- bash: run a shell command. args: {"command": string}
- read_file: read a text file. args: {"path": string}

Rules: one tool call per reply. After a tool call you will receive a
message starting with "Tool result:". When you have enough information
to answer the user, reply in plain text with NO tool block."""`;

const RUN_TOOL_SNIPPET = `def run_tool(call: dict) -> str:
    """Actually do the thing. The model has no powers — THIS code does."""
    name = call.get("tool")
    args = call.get("args") or call            # schema drift tolerance
    try:
        if name == "bash":
            out = subprocess.run(args["command"], shell=True,
                                 capture_output=True, text=True, timeout=30)
            return (out.stdout + out.stderr).strip() or "(no output)"
        if name == "read_file":
            return open(args["path"]).read()
        return f"error: unknown tool '{name}'"
    except Exception as e:                     # errors feed BACK to the model
        return f"error: {type(e).__name__}: {e}"`;

export default function ToolsPage() {
  const [data, setData] = useState<Data | null>(null);
  const [revealed, setRevealed] = useState(1);

  useEffect(() => {
    fetch("/data/agents/journey.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  const events = data?.stage2.events ?? [];
  const shown = events.slice(0, revealed);
  const next = events[revealed];
  const done = revealed >= events.length;

  const nextLabel =
    next?.kind === "result"
      ? "Run it — you are the executor"
      : next?.kind === "clip"
        ? "Look closer at that reply…"
        : next?.kind === "order"
          ? "Hand the result back"
          : "Hand the result back";

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="02" slug="tools" title="Give it hands">
          <p>
            Here is the biggest piece of agent magic, demystified: a{" "}
            <strong>tool call is just text</strong>. We put a menu in the system
            prompt; the model writes a JSON order slip; our code parses the slip
            and actually does the thing. No API feature, no framework — the
            modern <code className="bg-zinc-100 px-1.5 py-0.5 rounded">tool_use</code>{" "}
            API formalizes exactly this dance.
          </p>
        </ChapterHeader>

        <h2 className="text-xl font-semibold mt-10 mb-3">The menu is a paragraph</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          The only difference between chapter 01&apos;s handless intern and this
          one is the system prompt. We describe a format and a menu. That&apos;s
          the entire installation of &quot;tool support&quot;:
        </p>
        <Code caption="The whole trick" source="tiny-agent/02_tools.py">
          {MENU_SNIPPET}
        </Code>

        <h2 className="text-xl font-semibold mt-10 mb-3">
          You fill the orders
        </h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          This chapter deliberately has no loop. The intern places orders;{" "}
          <em>you</em>{" "}are the code that fills them. Below is the real recorded
          exchange — same seed question the goldfish couldn&apos;t touch. Step
          through it and feel the round-trip you&apos;ll automate in chapter 03:
        </p>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 my-6 space-y-4">
          {shown.map((e, i) => {
            if (e.kind === "order")
              return (
                <div key={i}>
                  <div className="text-xs uppercase tracking-wider text-zinc-500 mb-1">
                    the intern places an order · {e.tokens} input tokens
                  </div>
                  <pre className="rounded-lg bg-zinc-900 text-zinc-100 text-[12.5px] font-mono overflow-x-auto p-3 whitespace-pre-wrap">
                    {e.text}
                  </pre>
                </div>
              );
            if (e.kind === "result")
              return (
                <div key={i}>
                  <div className="text-xs uppercase tracking-wider text-emerald-700 mb-1">
                    you ran it — real output, fed back into the transcript
                  </div>
                  <pre className="rounded-lg border border-emerald-200 bg-emerald-50 text-emerald-950 text-[12.5px] font-mono overflow-x-auto p-3">
                    {e.text.length > 500 ? e.text.slice(0, 500) + " …" : e.text}
                  </pre>
                </div>
              );
            if (e.kind === "clip")
              return (
                <div
                  key={i}
                  className="rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900"
                >
                  ✂ <strong>The screenplay problem, caught live:</strong>{" "}the
                  intern wrote {e.chars.toLocaleString()} characters <em>past</em>{" "}
                  its tool call — play-acting the tool&apos;s reply and its own
                  next answer, because our transcript is just a screenplay and
                  nothing stops the model from writing everyone&apos;s lines. We
                  clip the reply at the first tool call. Real APIs prevent this
                  with stop sequences.
                </div>
              );
            return (
              <div key={i}>
                <div className="text-xs uppercase tracking-wider text-zinc-500 mb-1">
                  the intern answers · plain text, no tool block · {e.tokens}{" "}
                  input tokens
                </div>
                <div className="rounded-lg bg-zinc-50 border border-zinc-200 p-3 text-sm whitespace-pre-wrap">
                  {e.text}
                </div>
              </div>
            );
          })}
          {!done && data && (
            <button
              onClick={() => setRevealed((r) => r + 1)}
              className="px-4 py-2 rounded-lg bg-zinc-900 text-white text-sm font-mono hover:bg-zinc-700 transition-colors"
            >
              {nextLabel}
            </button>
          )}
          {done && (
            <p className="text-sm text-zinc-500">
              Order → run → feed back → order → run → feed back → answer. You
              were the loop. Being the loop gets old fast — which is the entire
              motivation for the next chapter.
            </p>
          )}
          {!data && <p className="text-sm text-zinc-400">…loading the real recording</p>}
        </div>

        <h2 className="text-xl font-semibold mt-10 mb-3">
          The dispatcher survives the model
        </h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          Two survival rules, both learned from real model behavior in this
          run: be liberal in what you accept (the model drifts from your JSON
          schema when it feels like it), and never crash on a bad call — an
          error becomes a <em>string fed back into the transcript</em>, and the
          model reads it and self-corrects. To an agent, errors are just more
          conversation:
        </p>
        <Code caption="Hands, with reflexes" source="tiny-agent/02_tools.py">
          {RUN_TOOL_SNIPPET}
        </Code>

        <NextChapter href="/agents/loop" num="03" title="The loop is the agent" />
      </main>
    </>
  );
}
