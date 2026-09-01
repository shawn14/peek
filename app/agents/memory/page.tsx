"use client";
import { useEffect, useState } from "react";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";
import { NextChapter } from "@/components/NextChapter";

type Turn = { you: string; intern: string; tokens: number };
type Data = { stage5: { a: Turn[]; memory: string[]; b: Turn[] } };

const RECALL_SNIPPET = `def recall() -> str:
    """The way in: memory is just text pasted into the system prompt."""
    if not os.path.exists(MEMORY_FILE):
        return BASE_SYSTEM
    memory = open(MEMORY_FILE).read().strip()
    return (BASE_SYSTEM
            + "\\n\\nWhat you remember about this user from past sessions:\\n"
            + memory)`;

const REMEMBER_SNIPPET = `def remember(transcript):
    """The way out: distill the session into facts worth keeping."""
    existing = open(MEMORY_FILE).read() if os.path.exists(MEMORY_FILE) else "(none)"
    session = "\\n\\n".join(f"{s}: {t}" for s, t in transcript)
    notes, _ = oracle(
        "Existing notes about the user:\\n" + existing +
        "\\n\\nTranscript of the session that just ended:\\n" + session +
        "\\n\\nRewrite the notes: merge in anything from this session worth "
        "keeping for FUTURE sessions (stable facts, preferences, ongoing "
        "projects). Update stale facts, drop chatter. Max 8 bullets. "
        "Output only the bullets.",
        system=NOTETAKER,
    )
    with open(MEMORY_FILE, "w") as f:
        f.write(notes + "\\n")`;

export default function MemoryPage() {
  const [data, setData] = useState<Data | null>(null);
  const [phase, setPhase] = useState(0); // 0=session A, 1=restart, 2=session B

  useEffect(() => {
    fetch("/data/agents/journey.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  const s5 = data?.stage5;

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="05" slug="memory" title="Remember me tomorrow">
          <p>
            Chapter 01 gave the intern a notebook for one conversation. Kill
            the process and the notebook burns. Every &quot;the AI knows
            me&quot; feature — ChatGPT memory, Claude&apos;s memory files —
            is the same two-step trick bolted around the stateless oracle:{" "}
            <strong>on the way out</strong>, distill the transcript into a few
            durable facts and write them to a file;{" "}
            <strong>on the way in</strong>, paste that file into the system
            prompt. Long-term memory is a text file and a summarization call.
          </p>
        </ChapterHeader>

        <Code caption="The way in" source="tiny-agent/05_memory.py">
          {RECALL_SNIPPET}
        </Code>
        <Code caption="The way out — the POLICY is the memory system" source="tiny-agent/05_memory.py">
          {REMEMBER_SNIPPET}
        </Code>
        <p className="text-zinc-700 leading-relaxed mb-4">
          The interesting engineering is entirely inside that prompt: keep too
          much and the file drowns in trivia; keep too little and the intern
          stays a stranger. Note it says <em>rewrite and merge</em>, not
          append — stale facts get updated, dead ones dropped. A memory that
          only grows is a different kind of doom loop.
        </p>

        <h2 className="text-xl font-semibold mt-10 mb-3">
          Kill the process, keep the person
        </h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          The real recording, in three acts. Session B starts with a{" "}
          <em>fresh, empty transcript</em>{" "}— as if you&apos;d rebooted the
          machine. Only the file survives.
        </p>

        <div className="rounded-xl border border-zinc-200 bg-white p-5 my-6">
          <div className="flex flex-wrap gap-2 mb-5">
            {["session A", "the restart", "session B — next day"].map((label, i) => (
              <button
                key={i}
                onClick={() => setPhase(i)}
                className={`px-3 py-1.5 rounded-lg text-sm font-mono border transition-colors ${
                  phase === i
                    ? "bg-zinc-900 text-white border-zinc-900"
                    : "border-zinc-300 text-zinc-600 hover:border-zinc-500"
                }`}
              >
                {i + 1}. {label}
              </button>
            ))}
          </div>

          {!s5 && <p className="text-sm text-zinc-400">…loading the real recording</p>}

          {s5 && phase === 0 && (
            <div className="space-y-3 font-mono text-[13px]">
              {s5.a.map((t, i) => (
                <div key={i}>
                  <div className="text-emerald-700 font-semibold">you&gt; {t.you}</div>
                  <div className="mt-1 rounded-lg bg-zinc-50 border border-zinc-200 p-3 whitespace-pre-wrap">
                    {t.intern}
                  </div>
                  <div className="text-[11px] text-zinc-400 mt-0.5">
                    [{t.tokens} input tokens]
                  </div>
                </div>
              ))}
              <p className="font-sans text-sm text-zinc-500">
                A normal chapter-01 conversation. Now the process exits — and{" "}
                <code className="bg-zinc-100 px-1 rounded">remember()</code>{" "}
                runs once on the way out.
              </p>
            </div>
          )}

          {s5 && phase === 1 && (
            <div>
              <p className="text-sm text-zinc-500 mb-3">
                The transcript is <strong>gone</strong>, everywhere. This file is
                the only thing that survives — plain markdown you can read and
                edit:
              </p>
              <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-4 font-mono text-[13px]">
                <div className="text-[11px] uppercase tracking-wider text-emerald-700 mb-2">
                  intern_memory.md
                </div>
                {s5.memory.map((l, i) => (
                  <div
                    key={i}
                    className={l.includes("stockalarm.io") ? "bg-amber-100 -mx-1 px-1 rounded" : ""}
                  >
                    {l}
                  </div>
                ))}
              </div>
              <div className="mt-3 rounded-lg border border-amber-200 bg-amber-50 p-3 text-sm text-amber-900">
                Look at the highlighted line. <strong>Nobody typed that
                email.</strong>{" "}The &quot;bare&quot; CLI still whispers the
                logged-in account to the model, and the note-taker dutifully
                filed it. Hidden context is real context — an agent&apos;s
                memory keeps what the model <em>saw</em>, not what you{" "}
                <em>said</em>.
              </div>
            </div>
          )}

          {s5 && phase === 2 && (
            <div className="space-y-3 font-mono text-[13px]">
              {s5.b.map((t, i) => (
                <div key={i}>
                  <div className="text-emerald-700 font-semibold">you&gt; {t.you}</div>
                  <div className="mt-1 rounded-lg bg-zinc-50 border border-zinc-200 p-3 whitespace-pre-wrap">
                    {t.intern}
                  </div>
                  <div className="text-[11px] text-zinc-400 mt-0.5">
                    [{t.tokens} input tokens — the whole past costs less than one file read]
                  </div>
                </div>
              ))}
              <p className="font-sans text-sm text-zinc-500">
                Same goldfish. No transcript survived. It knows you anyway —
                because memory was never in the model. It&apos;s a file you
                control: edit it, and you edit what the intern believes.
              </p>
            </div>
          )}
        </div>

        <p className="text-zinc-700 leading-relaxed">
          Notice what memory does <em>not</em>{" "}solve: a single long session
          still bloats (chapter 04), and reading ten big files still floods
          the transcript no matter how well you compact. The third defense is
          to keep the bulk out entirely — send someone else to do the reading.
        </p>

        <NextChapter href="/agents/subagents" num="06" title="Coworkers" />
      </main>
    </>
  );
}
