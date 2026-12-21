"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { Nav } from "@/components/Nav";

type Checkpoint = { step: number; seconds: number; loss: number; text: string };
type Run = { steps: number; weights: number; finished: boolean; checkpoints: Checkpoint[] };
type Data = {
  weights: number;
  config: { D: number; M: number; V: number; N: number; heads: number };
  runs: Run[];
};

const STEPS = [
  ["step1_data.py", "Download bedtime stories and hide 5% of them for testing."],
  ["step2_tokenizer.py", "Learn 2,048 word-pieces, so the kid reads “ dragon” as one token, not six letters."],
  ["step3_model.py", "Build the kid: Llama's design, shrunk to fit a laptop."],
  ["step4_pretrain.py", "Teach one skill: guess the next token."],
  ["step5_generate.py", "Let it write, and choose how much risk it takes."],
  ["step6_posttrain.py", "Teach it to answer a request instead of continuing it."],
  ["step7_chat.py", "Talk to it."],
];

const CHAPTERS = [
  {
    n: 1,
    href: "/stories/sampling",
    title: "Choosing the next word",
    body: "The kid never picks a word. It hands back a score for all 2,048 tokens and something else rolls the dice. Slide temperature, top-k and top-p over its real scores and watch which words stay in the running.",
  },
  {
    n: 2,
    href: "/stories/cache",
    title: "Stop re-reading the story",
    body: "For every new token the kid re-reads the whole story. A notebook of what it already worked out cuts the work more than a hundredfold and writes the identical story. See why the laptop's clock barely notices.",
  },
  {
    n: 3,
    href: "/stories/bigger",
    title: "A bigger kid, a bigger pile",
    body: "The same code with four numbers turned up and about ten times the stories to read. Both kids' recordings side by side, checkpoint by checkpoint, and what the comparison cannot tell you.",
  },
  {
    n: 4,
    href: "/stories/speculative",
    title: "The small kid drafts, the big kid checks",
    body: "The small kid guesses a few words ahead and the big kid checks them all in one pass. The story never changes; whether it saves time depends on how cheap the drafter is. Slide it and see where our two kids land.",
  },
];

export default function StoriesHome() {
  const [data, setData] = useState<Data | null>(null);
  const [at, setAt] = useState(0);

  useEffect(() => {
    fetch("/data/stories/story.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  // The recorded run of the kid this track is about (same weight count, finished).
  const run = data?.runs.find((r) => r.finished && r.weights === data.weights);
  const marks = run?.checkpoints ?? [];
  const mark = marks[at];
  const n = (x: number) => x.toLocaleString("en-US");

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <h1 className="text-5xl font-bold tracking-tight leading-tight mb-6">
          Raise a storyteller,
          <br />
          <span className="text-zinc-500">one bedtime story at a time.</span>
        </h1>

        <div className="space-y-5 mb-12">
          <p className="text-lg text-zinc-700 leading-relaxed">
            The first track raises <strong>the kid</strong> on Shakespeare, one
            letter at a time. This track grows the same idea one size up, into
            the shape real models use: it reads <strong>word-pieces</strong>{" "}
            instead of letters, it is built like Meta&apos;s Llama, and it
            learns from TinyStories, short tales written in the words a small
            child knows.
          </p>
          <p className="text-lg text-zinc-700 leading-relaxed">
            It has{" "}
            <strong>{data ? n(data.weights) : "about 1.4 million"} weights</strong>
            {data && (
              <>
                {" "}in {data.config.N} blocks, each token a list of {data.config.D} numbers
              </>
            )}
            , and it trains on a laptop in about ten minutes. Everything on
            these pages is read from the files that run left behind.
          </p>
        </div>

        <h2 className="text-2xl font-bold tracking-tight mb-2">Watch it learn</h2>
        <p className="text-zinc-700 leading-relaxed mb-5">
          At each checkpoint the kid finishes the same opening,{" "}
          <em>Once upon a time</em>. Step through the recording.
        </p>

        {mark ? (
          <div className="mb-12">
            <div className="flex flex-wrap gap-2 mb-4">
              {marks.map((m, i) => (
                <button
                  key={m.step}
                  onClick={() => setAt(i)}
                  aria-pressed={i === at}
                  className={`px-3 py-1.5 rounded-lg text-sm font-mono border transition-colors ${
                    i === at
                      ? "border-violet-700 bg-violet-700 text-white"
                      : "border-zinc-200 text-zinc-600 hover:border-zinc-400"
                  }`}
                >
                  step {n(m.step)}
                </button>
              ))}
            </div>
            <p className="text-sm font-mono text-zinc-500 mb-2">
              {mark.seconds}s in · loss on unseen stories {mark.loss.toFixed(2)} · torn between about{" "}
              {n(Math.round(Math.exp(mark.loss)))} tokens each time
            </p>
            <p className="text-xl leading-relaxed text-zinc-900 font-serif">{mark.text}</p>
          </div>
        ) : (
          <p className="mb-12 text-zinc-400 font-mono text-sm">loading the recording…</p>
        )}

        <h2 className="text-2xl font-bold tracking-tight mb-2">Seven files, run in order</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          Each step is one Python file you can read top to bottom.
        </p>
        <ol className="mb-12 space-y-2">
          {STEPS.map(([file, what]) => (
            <li key={file} className="flex flex-col sm:flex-row sm:items-baseline sm:gap-4">
              <code className="font-mono text-sm text-violet-800 sm:w-48 shrink-0">{file}</code>
              <span className="text-zinc-700 leading-relaxed">{what}</span>
            </li>
          ))}
        </ol>

        <h2 className="text-2xl font-bold tracking-tight mb-4">Lessons</h2>
        <div className="space-y-3">
          {CHAPTERS.map((s) => (
            <Link
              key={s.n}
              href={s.href}
              className="block group rounded-xl border border-zinc-200 bg-white p-5 hover:border-zinc-400 transition-colors"
            >
              <div className="flex items-baseline gap-4">
                <span className="text-zinc-300 font-mono text-sm tabular-nums">
                  {String(s.n).padStart(2, "0")}
                </span>
                <h2 className="font-semibold text-xl group-hover:underline underline-offset-4">
                  {s.title}
                </h2>
              </div>
              <p className="text-zinc-600 mt-2 ml-9 leading-relaxed">{s.body}</p>
            </Link>
          ))}
        </div>
      </main>
    </>
  );
}
