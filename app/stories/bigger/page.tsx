"use client";
import { useEffect, useState } from "react";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";
import { NextChapter } from "@/components/NextChapter";

type Checkpoint = { step: number; seconds: number; loss: number; text: string };
type Run = {
  steps: number;
  weights: number;
  finished: boolean;
  pile_tokens: number | null;
  checkpoints: Checkpoint[];
};
type Config = { D: number; M: number; V: number; N: number; heads: number };
type Sample = { label: string; temperature: number; top_k: number | null; text: string };
type Data = {
  weights: number;
  config: Config;
  runs: Run[];
  samples: Sample[];
  small_pile_tokens: number;
  big: { weights: number; config: Config; run: Run; samples: Sample[] } | null;
};

const SIZES_SNIPPET = `KID = dict(D=128, M=384, V=2048, N=4, heads=4)
# The big kid: the same code with every dial turned up. Twice as wide and
# twice as deep is about six times the weights, and about six times the
# wait. Train it with:  python3 step4_pretrain.py --big --steps 10000
BIG_KID = dict(D=256, M=768, V=2048, N=8, heads=8)`;

const n = (x: number) => x.toLocaleString("en-US");
const mins = (s: number) => (s < 90 ? `${s}s` : `${Math.round(s / 60)} min`);

export default function BiggerPage() {
  const [data, setData] = useState<Data | null>(null);
  const [at, setAt] = useState(0);

  useEffect(() => {
    fetch("/data/stories/story.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  const small = data?.runs.find((r) => r.finished && r.weights === data.weights);
  const big = data?.big ?? null;

  if (!data || !small || !big) {
    return (
      <>
        <Nav />
        <main className="mx-auto max-w-3xl px-6 py-16">
          <p className="text-zinc-400 font-mono text-sm">loading the recordings…</p>
        </main>
      </>
    );
  }

  const smallEnd = small.checkpoints[small.checkpoints.length - 1];
  const bigEnd = big.run.checkpoints[big.run.checkpoints.length - 1];
  const smallPile = small.pile_tokens ?? data.small_pile_tokens;
  const bigPile = big.run.pile_tokens ?? 0;
  const steps = big.run.checkpoints.map((c) => c.step);
  const step = steps[at];
  const smallAt = small.checkpoints.find((c) => c.step === step);
  const bigAt = big.run.checkpoints[at];

  const rows: [string, string, string][] = [
    ["weights", n(data.weights), n(big.weights)],
    ["blocks", String(data.config.N), String(big.config.N)],
    ["numbers per token", String(data.config.D), String(big.config.D)],
    ["tokens to read", n(smallPile), n(bigPile)],
    ["training steps", n(small.steps), n(big.run.steps)],
    ["time on the laptop", mins(smallEnd.seconds), mins(bigEnd.seconds)],
    ["loss on unseen stories", smallEnd.loss.toFixed(2), bigEnd.loss.toFixed(2)],
    [
      "torn between about",
      `${Math.round(Math.exp(smallEnd.loss))} tokens`,
      `${Math.round(Math.exp(bigEnd.loss))} tokens`,
    ],
  ];

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="03" slug="bigger" title="A bigger kid, a bigger pile">
          <p>
            Much of the progress in language models has come from the same two moves:{" "}
            <strong>more weights</strong> and <strong>more text</strong>. The code barely
            changes. Here both moves are made once, on a laptop, and the results set side by
            side.
          </p>
        </ChapterHeader>

        <h2 className="text-xl font-bold tracking-tight mb-3">One line of difference</h2>
        <p className="text-zinc-700 leading-relaxed">
          The big kid is the same file with four numbers changed.
        </p>
        <Code caption="two sizes" source="step3_model.py">{SIZES_SNIPPET}</Code>

        <h2 className="text-xl font-bold tracking-tight mt-10 mb-3">Side by side</h2>
        <div className="overflow-x-auto mb-4">
          <table className="w-full text-sm tabular-nums">
            <thead>
              <tr className="text-left text-zinc-500 border-b border-zinc-200 font-mono">
                <th className="py-1.5 pr-4 font-normal"></th>
                <th className="py-1.5 pr-4 font-normal text-right">the kid</th>
                <th className="py-1.5 font-normal text-right text-violet-800">the big kid</th>
              </tr>
            </thead>
            <tbody>
              {rows.map(([label, a, b]) => (
                <tr key={label} className="border-b border-zinc-100">
                  <td className="py-1.5 pr-4 text-zinc-700">{label}</td>
                  <td className="py-1.5 pr-4 text-right font-mono text-zinc-800">{a}</td>
                  <td className="py-1.5 text-right font-mono text-zinc-900 font-semibold">{b}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-zinc-700 leading-relaxed mb-12">
          Both are tested on the same hidden stories, which neither has read. The big
          kid&apos;s run was{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">
            python3 step4_pretrain.py --big --more --steps 10000
          </code>
          .
        </p>

        <h2 className="text-xl font-bold tracking-tight mb-3">Watch them learn together</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          The same opening at the same checkpoints. The small kid stops at step{" "}
          {n(small.steps)}; the big kid keeps going.
        </p>
        <div className="flex flex-wrap gap-2 mb-5">
          {steps.map((s, i) => (
            <button
              key={s}
              onClick={() => setAt(i)}
              aria-pressed={i === at}
              className={`px-3 py-1.5 rounded-lg text-sm font-mono border transition-colors ${
                i === at
                  ? "border-violet-700 bg-violet-700 text-white"
                  : "border-zinc-200 text-zinc-600 hover:border-zinc-400"
              }`}
            >
              step {n(s)}
            </button>
          ))}
        </div>
        <div className="space-y-6 mb-12">
          <div>
            <p className="text-sm font-mono text-zinc-500 mb-1">
              the kid{smallAt ? ` · loss ${smallAt.loss.toFixed(2)}` : " · finished training before this step"}
            </p>
            {smallAt && (
              <p className="text-lg leading-relaxed text-zinc-700 font-serif">{smallAt.text}</p>
            )}
          </div>
          <div>
            <p className="text-sm font-mono text-violet-800 mb-1">
              the big kid · loss {bigAt.loss.toFixed(2)} · {mins(bigAt.seconds)} in
            </p>
            <p className="text-lg leading-relaxed text-zinc-900 font-serif">{bigAt.text}</p>
          </div>
        </div>

        <h2 className="text-xl font-bold tracking-tight mb-3">The finished stories</h2>
        <p className="text-zinc-700 leading-relaxed mb-5">
          Same opening, same dice, same settings. Only the kid differs.
        </p>
        <div className="space-y-8 mb-12">
          {big.samples.map((b, i) => {
            const s = data.samples[i];
            return (
              <div key={b.label}>
                <p className="text-sm font-mono text-zinc-500 mb-2">
                  temperature {b.temperature.toFixed(1)}
                  {b.top_k ? ` · top-k ${b.top_k}` : ""} · {b.label}
                </p>
                <p className="text-sm font-mono text-zinc-400">the kid</p>
                <p className="text-lg leading-relaxed text-zinc-700 font-serif mb-3">{s?.text}</p>
                <p className="text-sm font-mono text-violet-800">the big kid</p>
                <p className="text-lg leading-relaxed text-zinc-900 font-serif">{b.text}</p>
              </div>
            );
          })}
        </div>

        <h2 className="text-xl font-bold tracking-tight mb-3">What this does not show</h2>
        <p className="text-zinc-700 leading-relaxed mb-3">
          Two things changed at once: the kid got bigger <em>and</em> it read more. This
          comparison cannot say how much each one helped. Separating them takes two more
          runs: the small kid on the big pile, and the big kid on the small pile.
        </p>
        <p className="text-zinc-700 leading-relaxed">
          The second of those is the one to watch. A kid with more weights than it has
          text to learn from can start memorising the stories instead of learning to write.
          The sign would be its score on the hidden stories getting worse while its score on
          the ones it has read keeps improving. That run has not been done here.
        </p>

        <NextChapter href="/stories/speculative" num="04" title="The small kid drafts, the big kid checks" />
      </main>
    </>
  );
}
