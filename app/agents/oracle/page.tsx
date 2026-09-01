"use client";
import { useEffect, useState } from "react";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";
import { NextChapter } from "@/components/NextChapter";
import { TokenMeter } from "@/components/Tape";

type Turn = { you: string; intern: string; tokens: number };
type Data = {
  stage1: { goldfish: string[]; turns: Turn[] };
};

const ORACLE_SNIPPET = `def oracle(prompt: str) -> tuple[str, int]:
    """ONE stateless model call. This is the entire black box of the project."""
    cmd = [
        "claude", "-p",
        "--model", MODEL,
        "--output-format", "json",        # dict with "result" + "usage"
        "--system-prompt", SYSTEM,
        "--strict-mcp-config",            # no MCP servers
        "--setting-sources", "",          # no user settings/plugins/skills
        "--disallowed-tools", "*",        # no built-in tools — no hands
        "--no-session-persistence",       # no saved sessions — we own state
    ]
    out = subprocess.run(cmd, input=prompt, capture_output=True, text=True)
    r = json.loads(out.stdout)
    return r["result"], r["usage"]["input_tokens"]`;

const SAY_SNIPPET = `def render(transcript) -> str:
    """Flatten the whole conversation into ONE prompt string."""
    lines = [f"{speaker}: {text}" for speaker, text in transcript]
    return "\\n\\n".join(lines) + "\\n\\nAssistant:"

def say(transcript, user_text):
    transcript.append(("User", user_text))      # 1. their line goes in
    reply, tokens = oracle(render(transcript))  # 2. replay the world
    transcript.append(("Assistant", reply))     # 3. its line goes in too
    return reply, tokens`;

export default function OraclePage() {
  const [data, setData] = useState<Data | null>(null);
  const [notebook, setNotebook] = useState(false);

  useEffect(() => {
    fetch("/data/agents/journey.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  const goldfish2 = data?.stage1.goldfish[1] ?? "";
  const turns = data?.stage1.turns ?? [];

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="01" slug="oracle" title="One phone call">
          <p>
            Strip away every product feature and an LLM is a{" "}
            <strong>stateless function</strong>: text in, text out. It keeps
            nothing between calls. ChatGPT &quot;remembering&quot; your
            conversation was never the model — it&apos;s code around the model,
            replaying the whole conversation into every single call. In this
            chapter we make that call, watch it forget, and build the fix.
          </p>
        </ChapterHeader>

        <h2 className="text-xl font-semibold mt-10 mb-3">The bare call</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          No API key, no SDK. The <code className="bg-zinc-100 px-1.5 py-0.5 rounded">claude</code>{" "}
          CLI in print mode <em>is</em>{" "}a raw model call — once you strip its
          harness off. Every flag below removes a layer Claude Code normally
          adds (unstripped, a one-word reply hauls ~19,000 tokens of context;
          stripped, a few hundred — the harness tax, measured):
        </p>
        <Code caption="The whole black box" source="tiny-agent/01_oracle.py">
          {ORACLE_SNIPPET}
        </Code>

        <h2 className="text-xl font-semibold mt-10 mb-3">Watch it forget</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          Two back-to-back calls from the real run. Tell it your name; ask for
          it back. Then flip the notebook on and see the same model with a
          transcript replayed into the call.
        </p>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 my-6">
          <div className="flex items-center gap-3 mb-4">
            <button
              onClick={() => setNotebook(false)}
              className={`px-3 py-1.5 rounded-lg text-sm font-mono border transition-colors ${
                !notebook
                  ? "bg-zinc-900 text-white border-zinc-900"
                  : "border-zinc-300 text-zinc-600 hover:border-zinc-500"
              }`}
            >
              call 2, no notebook
            </button>
            <button
              onClick={() => setNotebook(true)}
              className={`px-3 py-1.5 rounded-lg text-sm font-mono border transition-colors ${
                notebook
                  ? "bg-emerald-700 text-white border-emerald-700"
                  : "border-zinc-300 text-zinc-600 hover:border-zinc-500"
              }`}
            >
              call 2, notebook replayed
            </button>
          </div>
          <div className="font-mono text-[13px] leading-relaxed space-y-3">
            <div>
              <span className="text-emerald-700 font-semibold">you&gt;</span>{" "}
              My name is Shawn and my favorite ticker is NVDA. Got it?
            </div>
            <div>
              <span className="text-emerald-700 font-semibold">you&gt;</span>{" "}
              What&apos;s my name and my favorite ticker?
            </div>
            <div className="rounded-lg bg-zinc-50 border border-zinc-200 p-3 whitespace-pre-wrap">
              <span className="text-zinc-900 font-semibold">intern&gt;</span>{" "}
              {data
                ? notebook
                  ? turns[1]?.intern
                  : goldfish2
                : "…loading the real recording"}
            </div>
            <p className="font-sans text-sm text-zinc-500">
              {notebook
                ? "Same goldfish — but say() replayed both turns into the call, so “memory” appears. It cost " +
                  (turns[1]?.tokens ?? "—") +
                  " input tokens instead of ~10, because the past gets re-sent."
                : "The model kept nothing. It never saw call 1 — that conversation no longer exists anywhere."}
            </p>
          </div>
        </div>

        <h2 className="text-xl font-semibold mt-10 mb-3">The notebook</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          The fix behind every chat product ever shipped: keep a transcript,
          and replay the <em>entire</em>{" "}conversation into every call. Whoever
          owns the transcript owns the agent&apos;s identity and memory — and
          from here on, that&apos;s us:
        </p>
        <Code caption="The heart of stage 1" source="tiny-agent/01_oracle.py">
          {SAY_SNIPPET}
        </Code>

        <p className="text-zinc-700 leading-relaxed mb-4">
          There&apos;s a bill for this trick. Watch the input-token count of the
          three recorded turns — every turn re-sends all the turns before it:
        </p>
        {turns.length > 0 && (
          <div className="rounded-xl border border-zinc-200 bg-white p-5 my-6">
            <TokenMeter
              values={turns.map((t) => t.tokens)}
              label="input tokens per turn (real run)"
            />
            <p className="text-sm text-zinc-500 mt-3">
              265 → 311 → 347. Harmless here; fatal at hour three. Chapter 04
              exists because this line only goes up.
            </p>
          </div>
        )}

        <p className="text-zinc-700 leading-relaxed">
          One more thing from the recording: on turn 3 we asked the intern
          which file in the folder is largest. It remembered our name — and
          could not answer. A transcript gives it a past, not hands. That&apos;s
          the next chapter.
        </p>

        <NextChapter href="/agents/tools" num="02" title="Give it hands" />
      </main>
    </>
  );
}
