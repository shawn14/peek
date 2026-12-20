"use client";
import { useEffect, useMemo, useState } from "react";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";
import { NextChapter } from "@/components/NextChapter";

type Prompt = { text: string; scores: number[] };
type Sample = { label: string; temperature: number; top_k: number | null; text: string };
type Data = {
  vocab: string[];
  prompts: Prompt[];
  sample_opening: string;
  samples: Sample[];
};

const PICK_SNIPPET = `def pick(scores, temperature=0.8, top_k=None, top_p=None):
    """Choose the next token from the kid's scores."""
    if temperature < 1e-6:
        return int(scores.argmax())
    scores = scores / temperature
    if top_k:
        scores = keep_top_k(scores, top_k)
    if top_p:
        scores = keep_top_p(scores, top_p)
    return int(torch.multinomial(F.softmax(scores, dim=-1), 1))`;

const TOP_K_SNIPPET = `def keep_top_k(scores, k):
    """Only the k likeliest tokens stay in the running."""
    kth_best = scores.topk(k).values[-1]
    return scores.masked_fill(scores < kth_best, float("-inf"))`;

const TOP_P_SNIPPET = `def keep_top_p(scores, p):
    """Keep the smallest set of tokens whose chances add up to p."""
    # Sort the chances from largest to smallest, add them up as you go,
    # and drop every token that comes after the running total reached p.
    # The token that CROSSES p stays in, so one always survives.
    ...`;

const ROWS = 14;

type Row = { id: number; token: string; before: number; after: number };

// The same order of operations as pick() in step3_model.py:
// temperature, then top-k, then top-p, then roll the dice.
function adjust(scores: number[], vocab: string[], temperature: number, topK: number, topP: number) {
  const max = Math.max(...scores);
  const raw = scores.map((s) => Math.exp((s - max) / temperature));
  const z = raw.reduce((a, b) => a + b, 0);
  const order = scores.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const before = order.map((i) => raw[i] / z);

  let kept = before.length;
  if (topK > 0) kept = Math.min(kept, topK);
  if (topP < 1) {
    const zk = before.slice(0, kept).reduce((a, b) => a + b, 0);
    let running = 0;
    for (let i = 0; i < kept; i++) {
      running += before[i] / zk;
      if (running >= topP) {
        kept = i + 1; // the token that crosses p stays in
        break;
      }
    }
  }
  const zKept = before.slice(0, kept).reduce((a, b) => a + b, 0);
  const rows: Row[] = order.map((id, i) => ({
    id,
    token: vocab[id],
    before: before[i],
    after: i < kept ? before[i] / zKept : 0,
  }));
  return { rows, kept };
}

const show = (t: string) => t.replace(/ /g, "·");
const pct = (x: number) => (x >= 0.0995 ? (x * 100).toFixed(0) : x >= 0.00095 ? (x * 100).toFixed(1) : "<0.1") + "%";

export default function SamplingPage() {
  const [data, setData] = useState<Data | null>(null);
  const [which, setWhich] = useState(0);
  const [temperature, setTemperature] = useState(0.7);
  const [topK, setTopK] = useState(0);
  const [topP, setTopP] = useState(1);
  const [picks, setPicks] = useState<string[]>([]);

  useEffect(() => {
    fetch("/data/stories/story.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  const prompt = data?.prompts[which];
  const view = useMemo(
    () => (data && prompt ? adjust(prompt.scores, data.vocab, temperature, topK, topP) : null),
    [data, prompt, temperature, topK, topP],
  );

  const tail = view ? view.rows.slice(20).reduce((a, r) => a + r.after, 0) : 0;
  const widest = view ? Math.max(view.rows[0].after, 0.0001) : 1;

  const roll = () => {
    if (!view) return;
    let r = Math.random();
    for (const row of view.rows) {
      r -= row.after;
      if (r <= 0) {
        setPicks((p) => [row.token, ...p].slice(0, 12));
        return;
      }
    }
  };

  const reset = (i: number) => {
    setWhich(i);
    setPicks([]);
  };

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="01" slug="sampling" title="Choosing the next word">
          <p>
            The kid never chooses a word. It reads the story so far and hands
            back <strong>a score for every one of its 2,048 tokens</strong>. A
            few lines of ordinary code turn those scores into chances and roll
            the dice. Those lines are where &ldquo;temperature&rdquo;,
            &ldquo;top-k&rdquo; and &ldquo;top-p&rdquo; live: the same three
            dials every chatbot API exposes.
          </p>
        </ChapterHeader>

        <h2 className="text-xl font-bold tracking-tight mb-3">Its real scores, your dials</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          Pick an opening. The bars are the trained kid&apos;s actual chances
          for the next token, most likely first.
        </p>

        <div className="flex flex-wrap gap-2 mb-6">
          {data?.prompts.map((p, i) => (
            <button
              key={p.text}
              onClick={() => reset(i)}
              aria-pressed={i === which}
              className={`px-3 py-1.5 rounded-lg text-sm border transition-colors text-left ${
                i === which
                  ? "border-violet-700 bg-violet-700 text-white"
                  : "border-zinc-200 text-zinc-600 hover:border-zinc-400"
              }`}
            >
              {p.text} …
            </button>
          ))}
        </div>

        <div className="grid sm:grid-cols-3 gap-x-6 gap-y-4 mb-6">
          <label className="block">
            <span className="flex justify-between text-sm font-mono text-zinc-600 mb-1">
              <span>temperature</span>
              <span className="tabular-nums">{temperature.toFixed(2)}</span>
            </span>
            <input
              type="range"
              min={0.1}
              max={2}
              step={0.05}
              value={temperature}
              onChange={(e) => setTemperature(Number(e.target.value))}
              className="w-full accent-violet-700"
            />
            <span className="text-xs text-zinc-500">low = safe, high = adventurous</span>
          </label>
          <label className="block">
            <span className="flex justify-between text-sm font-mono text-zinc-600 mb-1">
              <span>top-k</span>
              <span className="tabular-nums">{topK === 0 ? "off" : topK}</span>
            </span>
            <input
              type="range"
              min={0}
              max={50}
              step={1}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full accent-violet-700"
            />
            <span className="text-xs text-zinc-500">keep only the k likeliest</span>
          </label>
          <label className="block">
            <span className="flex justify-between text-sm font-mono text-zinc-600 mb-1">
              <span>top-p</span>
              <span className="tabular-nums">{topP >= 1 ? "off" : topP.toFixed(2)}</span>
            </span>
            <input
              type="range"
              min={0.5}
              max={1}
              step={0.01}
              value={topP}
              onChange={(e) => setTopP(Number(e.target.value))}
              className="w-full accent-violet-700"
            />
            <span className="text-xs text-zinc-500">keep until chances add up to p</span>
          </label>
        </div>

        {view && prompt ? (
          <>
            <p className="text-sm font-mono text-zinc-600 mb-3">
              <strong className="text-zinc-900">{view.kept.toLocaleString("en-US")}</strong> of 2,048 tokens
              still in the running · chance of landing outside the 20 favourites:{" "}
              <strong className={tail > 0.1 ? "text-amber-700" : "text-zinc-900"}>{pct(tail)}</strong>
            </p>
            <div className="rounded-lg border border-zinc-200 p-4 mb-4">
              {view.rows.slice(0, ROWS).map((r) => (
                <div key={r.id} className="flex items-center gap-3 py-0.5">
                  <code
                    className={`w-24 shrink-0 font-mono text-sm truncate ${
                      r.after > 0 ? "text-zinc-900" : "text-zinc-300 line-through"
                    }`}
                  >
                    {show(r.token)}
                  </code>
                  <div className="flex-1 h-4">
                    <div
                      className="h-4 rounded-sm bg-violet-600"
                      style={{ width: `${(r.after / widest) * 100}%` }}
                    />
                  </div>
                  <span className="w-12 text-right font-mono text-xs tabular-nums text-zinc-500">
                    {r.after > 0 ? pct(r.after) : "out"}
                  </span>
                </div>
              ))}
              <p className="mt-2 text-xs text-zinc-400 font-mono">
                · marks a space · showing the {ROWS} likeliest of 2,048
              </p>
            </div>

            <div className="flex flex-wrap items-baseline gap-x-4 gap-y-2 mb-12">
              <button
                onClick={roll}
                className="px-4 py-2 rounded-lg bg-violet-700 text-white text-sm font-semibold hover:bg-violet-800 transition-colors"
              >
                Roll the dice
              </button>
              {picks.length > 0 ? (
                <p className="text-zinc-700">
                  <span className="text-zinc-400">{prompt.text}</span>
                  <strong>{picks[0]}</strong>
                  {picks.length > 1 && (
                    <span className="ml-3 text-sm text-zinc-400 font-mono">
                      before that: {picks.slice(1).map(show).join(" ")}
                    </span>
                  )}
                </p>
              ) : (
                <span className="text-sm text-zinc-500">
                  Each roll picks one token with exactly the chances shown.
                </span>
              )}
            </div>
          </>
        ) : (
          <p className="mb-12 text-zinc-400 font-mono text-sm">loading the kid&apos;s scores…</p>
        )}

        <h2 className="text-xl font-bold tracking-tight mb-3">What to try</h2>
        <ul className="list-disc pl-5 space-y-2 text-zinc-700 leading-relaxed mb-12">
          <li>
            Drag <strong>temperature</strong> to 2.0 with the other dials off. The bars flatten
            and the chance of an odd token climbs. Over a 200-token story, one of those odd
            tokens gets picked, and the plot derails.
          </li>
          <li>
            Leave temperature high and set <strong>top-k</strong> to 20. The long tail is
            cut off, so the kid can still surprise you, but only with a word that made sense.
          </li>
          <li>
            Switch between the openings with <strong>top-p</strong> at 0.90. Count how many
            tokens survive each time. Top-k always keeps k; top-p keeps few when the kid is
            sure and many when it is torn.
          </li>
        </ul>

        <h2 className="text-xl font-bold tracking-tight mb-3">The same story, four settings</h2>
        <p className="text-zinc-700 leading-relaxed mb-5">
          These are stories the kid wrote from{" "}
          <em>{data?.sample_opening ?? "Once upon a time"}</em>, with the dice seeded the same
          way each time so only the settings differ.
        </p>
        <div className="space-y-6 mb-12">
          {data?.samples.map((s) => (
            <div key={s.label}>
              <p className="text-sm font-mono text-violet-800 mb-1">
                temperature {s.temperature.toFixed(1)}
                {s.top_k ? ` · top-k ${s.top_k}` : ""}
                <span className="text-zinc-400"> · {s.label}</span>
              </p>
              <p className="text-lg leading-relaxed text-zinc-900 font-serif">{s.text}</p>
            </div>
          ))}
        </div>

        <h2 className="text-xl font-bold tracking-tight mb-3">The code</h2>
        <p className="text-zinc-700 leading-relaxed">
          All of it is in <code className="bg-zinc-100 px-1.5 py-0.5 rounded">step3_model.py</code>.
          Temperature is one division. Top-k is two lines.
        </p>
        <Code caption="roll the dice" source="step3_model.py">{PICK_SNIPPET}</Code>
        <Code caption="top-k" source="step3_model.py">{TOP_K_SNIPPET}</Code>

        <h2 className="text-xl font-bold tracking-tight mt-10 mb-3">The one thing you write</h2>
        <p className="text-zinc-700 leading-relaxed">
          Top-p is left open in the file. The sliders above already show what it should do;
          writing it is five to eight lines with{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">torch.sort</code> and{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">torch.cumsum</code>. Until you do,{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">--top-p</code> stops with a message
          saying so.
        </p>
        <Code caption="your turn" source="step3_model.py">{TOP_P_SNIPPET}</Code>
        <NextChapter href="/stories/cache" num="02" title="Stop re-reading the story" />
      </main>
    </>
  );
}
