"use client";
import { useEffect, useRef, useState } from "react";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";

type Row = {
  draft: number;
  big_passes: number;
  drafted: number;
  kept: number;
  seconds: number;
  seconds_alone: number;
  identical: boolean;
};
type Round = { drafts: string[]; kept: string[] };
type Rec = {
  opening: string;
  device: string;
  small_weights: number;
  big_weights: number;
  identical: boolean;
  new_tokens: number;
  seconds_big_alone: number;
  seconds_small_alone: number;
  rows: Row[];
  small_pass_ms: number;
  big_pass_ms: number[];
  rounds: Round[];
};
type Data = { speculative: Rec[] };

const ROUND_SNIPPET = `# 1. The small kid drafts k tokens, one cheap pass each.
drafts, last = [], ids[-1]
for j in range(k):
    last = int(read_one(small, last, len(ids) - 1 + j, small_book).argmax())
    drafts.append(last)
# 2. The big kid reads the last real token plus every draft, in ONE pass.
rows = read_many(big, [ids[-1]] + drafts, len(ids) - 1, big_book)
big_picks = rows.argmax(dim=-1).tolist()
# 3. Keep what the big kid agrees with.
kept = accept(drafts, big_picks)
ids += kept`;

const chip = (d: string) => (d === "cpu" ? "the CPU" : "the graphics chip");
const fmt = (x: number, d = 2) => x.toFixed(d);

// Tokens per round when each draft is kept with chance a, k drafts per round:
// 1 + a + a² + … + a^k  (the +1 is the big kid's own word, always earned).
const perRound = (a: number, k: number) => (a >= 0.9999 ? k + 1 : (1 - Math.pow(a, k + 1)) / (1 - a));
// Time per round, in big-kid steps: k drafter steps plus one checking pass.
const speedup = (r: number, a: number, k: number) => perRound(a, k) / (k * r + 1);

// The drafter's cost runs on a log scale: from 1/100 of the big kid to the same cost.
const toR = (v: number) => Math.pow(10, v);
const fromR = (r: number) => Math.log10(r);

function measured(rec: Rec) {
  const r = rec.small_pass_ms / rec.big_pass_ms[0];
  const one = rec.rows.find((x) => x.draft === 1);
  const a = one && one.drafted ? one.kept / one.drafted : 0.7;
  const best = rec.rows.reduce((b, x) => (x.seconds < b.seconds ? x : b), rec.rows[0]);
  // The fairest "alone" time: the fastest of every alone run on this chip.
  const base = Math.min(...rec.rows.map((x) => x.seconds_alone));
  return { r, a, best, base };
}

function Chart({ r, a, k }: { r: number; a: number; k: number }) {
  // Drawn at the box's real width, so the labels stay readable on a phone.
  const box = useRef<HTMLDivElement>(null);
  const [W, setW] = useState(640);
  useEffect(() => {
    const el = box.current;
    if (!el) return;
    const ro = new ResizeObserver(() => setW(Math.max(260, el.clientWidth - 24)));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  const ks = [1, 2, 3, 4, 5, 6, 7, 8];
  const vals = ks.map((x) => speedup(r, a, x));
  const top = Math.max(2, Math.ceil(Math.max(...vals) * 2) / 2);
  const H = 220, L = 44, R = 12, T = 14, B = 34;
  const x = (i: number) => L + ((i - 1) / 7) * (W - L - R);
  const y = (v: number) => T + (1 - v / top) * (H - T - B);
  const ticks = [0, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 8].filter((t) => t <= top);
  return (
    <div ref={box} className="rounded-lg border border-zinc-200 p-3 mb-3">
      <svg viewBox={`0 0 ${W} ${H}`} className="w-full h-auto" role="img" aria-label="speed-up for each number of drafts">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={L} x2={W - R} y1={y(t)} y2={y(t)} stroke={t === 1 ? "#a1a1aa" : "#f4f4f5"} strokeDasharray={t === 1 ? "4 4" : undefined} />
            <text x={L - 8} y={y(t) + 4} textAnchor="end" className="fill-zinc-500" fontSize="12" fontFamily="ui-monospace, monospace">
              {t}×
            </text>
          </g>
        ))}
        <polyline fill="none" stroke="#6d28d9" strokeWidth="2.5" points={vals.map((v, i) => `${x(ks[i])},${y(v)}`).join(" ")} />
        {vals.map((v, i) => (
          <circle key={i} cx={x(ks[i])} cy={y(v)} r={ks[i] === k ? 6 : 3.5} fill={ks[i] === k ? "#6d28d9" : "#fff"} stroke="#6d28d9" strokeWidth="2" />
        ))}
        {ks.map((kk) => (
          <text key={kk} x={x(kk)} y={H - 12} textAnchor="middle" className="fill-zinc-500" fontSize="12" fontFamily="ui-monospace, monospace">
            {kk}
          </text>
        ))}
      </svg>
      <p className="text-xs font-mono text-zinc-500 text-center -mt-1">
        drafts per round · dashed line: the big kid alone
      </p>
    </div>
  );
}

function Slider(props: { label: string; value: string; min: number; max: number; step: number; v: number; set: (v: number) => void }) {
  return (
    <label className="block mb-4">
      <span className="flex justify-between text-sm font-mono text-zinc-600 mb-1">
        <span>{props.label}</span>
        <span className="tabular-nums">{props.value}</span>
      </span>
      <input
        type="range"
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.v}
        onChange={(e) => props.set(Number(e.target.value))}
        className="w-full accent-violet-700"
      />
    </label>
  );
}

export default function SpeculativePage() {
  const [data, setData] = useState<Data | null>(null);
  const [logR, setLogR] = useState(fromR(0.3));
  const [a, setA] = useState(0.73);
  const [k, setK] = useState(4);

  function place(rec: Rec) {
    const m = measured(rec);
    setLogR(fromR(Math.max(0.01, Math.min(1, m.r))));
    setA(Math.round(m.a * 100) / 100);
    setK(4);
  }

  useEffect(() => {
    fetch("/data/stories/story.json")
      .then((r) => r.json())
      .then((d: Data) => {
        setData(d);
        // Start the sliders where our kids actually sit, on the CPU (their faster chip).
        const start = d.speculative?.find((x) => x.device === "cpu") ?? d.speculative?.[0];
        if (start) place(start);
      });
  }, []);

  const recs = data?.speculative ?? [];
  const gpu = recs.find((x) => x.device !== "cpu");
  const r = toR(logR);
  const s = speedup(r, a, k);
  const bestK = [1, 2, 3, 4, 5, 6, 7, 8].reduce((b, x) => (speedup(r, a, x) > speedup(r, a, b) ? x : b), 1);
  const breakEven = (perRound(a, k) - 1) / k; // drafter cost at which this k just ties

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="04" slug="speculative" title="The small kid drafts, the big kid checks">
          <p>
            The big kid writes the better story, but every token costs it a full pass. The small
            kid is quicker and usually gets the easy words right. So let the small kid run ahead
            and <strong>draft</strong> a few tokens, then have the big kid read all of them in{" "}
            <strong>one</strong> pass and keep the ones it agrees with. This is{" "}
            <strong>speculative decoding</strong>. It never changes the story. Whether it saves
            time depends on one thing this page lets you slide.
          </p>
        </ChapterHeader>

        <h2 className="text-xl font-bold tracking-tight mb-3">One round</h2>
        <p className="text-zinc-700 leading-relaxed mb-3">
          One pass gives the big kid its own pick at every drafted spot. Keep the drafts up to
          the first place it disagrees, then take the big kid&apos;s word there. Nothing the big
          kid would not have written gets in.
        </p>
        <Code caption="one round" source="bonus_speculative.py">{ROUND_SNIPPET}</Code>

        <h2 className="text-xl font-bold tracking-tight mt-10 mb-3">Watch the rounds</h2>
        {gpu ? (
          <>
            <p className="text-zinc-700 leading-relaxed mb-4">
              The recorded story, four drafts a round, dice off.{" "}
              <span className="text-violet-700 font-semibold">Violet</span> words were drafted by
              the small kid and kept. <span className="text-amber-700 font-semibold underline">Amber</span>{" "}
              words came from the big kid&apos;s check.{" "}
              <span className="text-zinc-400 line-through">Grey</span> drafts were thrown away.
            </p>
            <p className="text-lg leading-loose font-serif text-zinc-900 mb-3">
              {gpu.opening}
              {gpu.rounds.slice(0, 30).map((round, i) => {
                const used = round.kept.length - 1;
                return (
                  <span key={i}>
                    {round.kept.slice(0, used).map((t, j) => (
                      <span key={j} className="text-violet-700">{t}</span>
                    ))}
                    <span className="text-amber-700 underline decoration-amber-300 underline-offset-4">{round.kept[used]}</span>
                    {round.drafts.slice(used).length > 0 && (
                      <span className="text-zinc-400 line-through text-sm font-sans mx-0.5">
                        {round.drafts.slice(used).join("")}
                      </span>
                    )}
                  </span>
                );
              })}
              <span className="text-zinc-400"> …</span>
            </p>
            <p className="text-zinc-700 leading-relaxed mb-12">
              {gpu.identical ? (
                <>
                  Written alone and written this way, the big kid&apos;s {gpu.new_tokens}-token
                  story came out <strong>identical, token for token</strong>, at every number of
                  drafts tried. The big kid needed{" "}
                  <strong>
                    {gpu.rows.find((x) => x.draft === 4)?.big_passes ?? "-"} passes instead of {gpu.new_tokens}
                  </strong>
                  .
                </>
              ) : (
                <strong className="text-amber-700">The two stories differed: the drafting code has a bug.</strong>
              )}
            </p>
          </>
        ) : (
          <p className="mb-12 text-zinc-400 font-mono text-sm">loading the recording…</p>
        )}

        <h2 className="text-xl font-bold tracking-tight mb-3">When does drafting pay?</h2>
        <p className="text-zinc-700 leading-relaxed mb-5">
          Count time in big-kid steps. A round costs <em>k</em> drafter steps plus one checking
          pass, and earns 1 + a + a² + … + a<sup>k</sup> tokens, where <em>a</em> is the chance
          each draft is kept. This assumes checking k + 1 tokens costs the same as checking one,
          the best case.
        </p>

        <Slider
          label="drafter's cost, as a share of one big-kid step"
          value={r >= 0.1 ? fmt(r) : `1/${Math.round(1 / r)}`}
          min={-2}
          max={0}
          step={0.01}
          v={logR}
          set={setLogR}
        />
        <Slider label="chance a draft is kept" value={fmt(a)} min={0.3} max={0.95} step={0.01} v={a} set={setA} />
        <Slider label="drafts per round" value={String(k)} min={1} max={8} step={1} v={k} set={setK} />

        <p className="text-zinc-900 leading-relaxed mb-4">
          <span className={`text-3xl font-bold tabular-nums ${s >= 1 ? "text-violet-800" : "text-amber-700"}`}>
            {fmt(s)}×
          </span>{" "}
          <span className="text-zinc-700">
            {s >= 1
              ? "faster than the big kid alone, in the best case"
              : "the big kid's speed: slower than writing alone, even in the best case"}
          </span>
        </p>
        <Chart r={r} a={a} k={k} />
        <p className="text-zinc-700 leading-relaxed mb-5">
          Each round earns {fmt(perRound(a, k))} tokens. At these settings {bestK} draft
          {bestK === 1 ? "" : "s"} per round would be best, and with {k} draft{k === 1 ? "" : "s"} the
          drafter breaks even only if it costs less than {fmt(breakEven)} of a big-kid step.
        </p>

        {recs.length > 0 && (
          <div className="flex flex-wrap gap-2 mb-12">
            {recs.map((rec) => (
              <button
                key={rec.device}
                onClick={() => place(rec)}
                className="px-3 py-1.5 rounded-lg text-sm font-mono border border-zinc-200 text-zinc-700 hover:border-violet-700"
              >
                set to our kids on {chip(rec.device)}
              </button>
            ))}
          </div>
        )}

        <h2 className="text-xl font-bold tracking-tight mb-3">What the laptop measured</h2>
        <p className="text-zinc-700 leading-relaxed mb-5">
          The same story on both chips. Each number of drafts took turns with the big kid
          writing alone, five times each, and the fastest run of each is shown. Speed is
          measured against the fastest of all 30 alone runs. The passes and kept drafts are
          exact; the seconds are whatever the laptop did while other programs were running.
        </p>
        {recs.map((rec) => {
          const m = measured(rec);
          const predicted = speedup(m.r, m.a, m.best.draft);
          const check = rec.big_pass_ms[m.best.draft] / rec.big_pass_ms[0];
          const passesS =
            (m.best.drafted * rec.small_pass_ms + m.best.big_passes * rec.big_pass_ms[m.best.draft]) / 1000;
          return (
            <div key={rec.device} className="mb-10">
              <p className="text-sm font-mono text-violet-800 mb-2">on {chip(rec.device)}</p>
              <div className="overflow-x-auto">
                <table className="w-full text-sm font-mono tabular-nums">
                  <thead>
                    <tr className="text-left text-zinc-500 border-b border-zinc-200">
                      <th className="py-1.5 pr-4 font-normal">drafts</th>
                      <th className="py-1.5 pr-4 font-normal text-right">big passes</th>
                      <th className="py-1.5 pr-4 font-normal text-right">drafts kept</th>
                      <th className="py-1.5 pr-4 font-normal text-right">seconds</th>
                      <th className="py-1.5 font-normal text-right">speed</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr className="border-b border-zinc-100 text-zinc-500">
                      <td className="py-1.5 pr-4">none</td>
                      <td className="py-1.5 pr-4 text-right">{rec.new_tokens}</td>
                      <td className="py-1.5 pr-4 text-right">-</td>
                      <td className="py-1.5 pr-4 text-right">{fmt(m.base)}s</td>
                      <td className="py-1.5 text-right">1.00×</td>
                    </tr>
                    {rec.rows.map((x) => (
                      <tr key={x.draft} className="border-b border-zinc-100 text-zinc-800">
                        <td className="py-1.5 pr-4">{x.draft}</td>
                        <td className="py-1.5 pr-4 text-right">{x.big_passes}</td>
                        <td className="py-1.5 pr-4 text-right">
                          {x.kept} of {x.drafted}
                        </td>
                        <td className="py-1.5 pr-4 text-right">{fmt(x.seconds)}s</td>
                        <td className={`py-1.5 text-right ${x.seconds < m.base ? "text-violet-800 font-semibold" : ""}`}>
                          {fmt(m.base / x.seconds)}×
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-3 text-zinc-700 leading-relaxed">
                Here one small-kid step costs {rec.small_pass_ms.toFixed(1)} ms and one big-kid
                step {rec.big_pass_ms[0].toFixed(1)} ms, so the drafter costs{" "}
                <strong>{fmt(m.r)}</strong> of the big kid, and {Math.round(m.a * 100)}% of single
                drafts were kept. For its quickest setting, {m.best.draft} draft
                {m.best.draft === 1 ? "" : "s"}, the slider&apos;s best case predicts {fmt(predicted)}×
                and the clock measured {fmt(m.base / m.best.seconds)}×. The slider assumes checking{" "}
                {m.best.draft + 1} tokens costs the same as checking one;{" "}
                {check <= 1.1 ? (
                  <>on this chip that held ({fmt(check)}×).</>
                ) : (
                  <>here it took {fmt(check)}× as long.</>
                )}{" "}
                {passesS < 0.8 * m.best.seconds ? (
                  <>
                    And the passes themselves explain only {fmt(passesS)}s of that run&apos;s{" "}
                    {fmt(m.best.seconds)}s. The rest went between passes: Python tearing out notebook
                    pages and waiting for the chip&apos;s answer after every draft.
                  </>
                ) : (
                  <>The passes themselves account for nearly all of that run&apos;s {fmt(m.best.seconds)}s.</>
                )}
              </p>
            </div>
          );
        })}

        <h2 className="text-xl font-bold tracking-tight mb-3">Why it doesn&apos;t pay here</h2>
        <p className="text-zinc-700 leading-relaxed mb-3">
          The trick needs a drafter that costs a small fraction of the checker. Our small kid
          has about a sixth of the big kid&apos;s weights, but on a laptop most of a step is
          fixed cost: handing the work to the chip and waiting for the answer. That cost is the
          same for both kids, so the small kid is not much cheaper, and it drafts several
          tokens for every pass the big kid saves.
        </p>
        <p className="text-zinc-700 leading-relaxed mb-12">
          Servers running large models are in the other corner of the slider. The checker is so
          big that one pass over a few extra tokens costs about the same as a pass over one, and
          the drafter can be many times cheaper. Slide the drafter&apos;s cost down to 1/20 with
          drafts kept 70% of the time and the same code is worth it.
        </p>

        <h2 className="text-xl font-bold tracking-tight mb-3">The one thing you write</h2>
        <p className="text-zinc-700 leading-relaxed">
          In <code className="bg-zinc-100 px-1.5 py-0.5 rounded">bonus_speculative.py</code>,{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">accept(drafts, big_picks)</code> is
          left open. It gets the small kid&apos;s drafts and the big kid&apos;s own pick at every
          spot, one more pick than drafts. Return the tokens that join the story: only ones the
          big kid would have written, and always at least one. The script then checks your rule
          itself: it prints &ldquo;Same story, token for token&rdquo;, or the spot where the two
          stories split.
        </p>
      </main>
    </>
  );
}
