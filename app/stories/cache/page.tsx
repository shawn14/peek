"use client";
import { useEffect, useState } from "react";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";
import { NextChapter } from "@/components/NextChapter";

type Row = {
  n: number;
  reads_reread: number;
  reads_notebook: number;
  seconds_reread: number;
  seconds_notebook: number;
};
type Rec = {
  big: boolean;
  weights: number;
  device: string;
  opening: string;
  prompt_tokens: number;
  identical: boolean;
  story: string;
  rows: Row[];
};
type Data = { cache: Rec[] };

const READ_ONE_SNIPPET = `def read_one(model, token, position, notebook):
    """Push ONE token through every block; return scores for the next token.

    notebook[i] holds the k and v of every earlier token at block i.
    """
    x = model.embed(torch.tensor([[token]], device=DEVICE))          # (1, 1, D)
    for i, layer in enumerate(model.layers):
        heads, D = layer.heads, x.shape[-1]
        split = lambda t: t.view(1, 1, heads, D // heads).transpose(1, 2)
        h = layer.attn_norm(x)
        Q = rotate_at(split(layer.q(h)), position)
        K = rotate_at(split(layer.k(h)), position)
        V = split(layer.v(h))
        # Write this token's k and v in the notebook, next to all the earlier ones.
        if notebook[i] is None:
            notebook[i] = (K, V)
        else:
            notebook[i] = (torch.cat((notebook[i][0], K), dim=2), torch.cat((notebook[i][1], V), dim=2))
        all_K, all_V = notebook[i]
        # No "hide the future" mask needed: the notebook only contains the past.
        scores = Q @ all_K.transpose(-2, -1) / math.sqrt(D // heads)
        blend = F.softmax(scores, dim=-1) @ all_V
        x = x + layer.o(blend.transpose(1, 2).reshape(1, 1, D))
        h = layer.ffn_norm(x)
        x = x + layer.down(F.silu(layer.gate(h)) * layer.up(h))
    return model.output(model.norm(x))[0, -1]`;

const n = (x: number) => x.toLocaleString("en-US");

export default function CachePage() {
  const [data, setData] = useState<Data | null>(null);
  const [len, setLen] = useState(64);

  useEffect(() => {
    fetch("/data/stories/story.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  const records = data?.cache ?? [];
  const first = records[0];
  const P = first?.prompt_tokens ?? 4;
  const maxLen = first ? first.rows[first.rows.length - 1].n : 251;

  // Exact counts, the same sums bonus_kv_cache.py prints.
  const reread = len * P + (len * (len - 1)) / 2;
  const once = P + len;
  const widest = maxLen * P + (maxLen * (maxLen - 1)) / 2;

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="02" slug="cache" title="Stop re-reading the story">
          <p>
            The kid writes one token at a time, and for <strong>every</strong> new token it
            re-reads the whole story from the first word. But a token may only look backwards,
            so nothing about the earlier tokens ever changes. A <strong>KV cache</strong>{" "}
            is a
            notebook: work out each token&apos;s <em>k</em> and <em>v</em> once, write them down,
            and from then on only the newest token goes through the blocks.
          </p>
        </ChapterHeader>

        <h2 className="text-xl font-bold tracking-tight mb-3">Count the work</h2>
        <p className="text-zinc-700 leading-relaxed mb-5">
          Slide the story length. The bars count how many tokens get pushed through the
          blocks to write that many new ones after a {P}-token opening. This is arithmetic,
          not a measurement.
        </p>

        <label className="block mb-5">
          <span className="flex justify-between text-sm font-mono text-zinc-600 mb-1">
            <span>new tokens written</span>
            <span className="tabular-nums">{len}</span>
          </span>
          <input
            type="range"
            min={1}
            max={maxLen}
            step={1}
            value={len}
            onChange={(e) => setLen(Number(e.target.value))}
            className="w-full accent-violet-700"
          />
        </label>

        <div className="rounded-lg border border-zinc-200 p-4 mb-3">
          {[
            { label: "re-reading", value: reread, color: "bg-amber-600" },
            { label: "notebook", value: once, color: "bg-violet-600" },
          ].map((b) => (
            <div key={b.label} className="flex items-center gap-3 py-1">
              <span className="w-24 shrink-0 font-mono text-sm text-zinc-700">{b.label}</span>
              <div className="flex-1 h-5">
                <div
                  className={`h-5 rounded-sm ${b.color}`}
                  style={{ width: `${Math.max(0.5, (b.value / widest) * 100)}%` }}
                />
              </div>
              <span className="w-16 text-right font-mono text-xs tabular-nums text-zinc-600">
                {n(b.value)}
              </span>
            </div>
          ))}
        </div>
        <p className="text-zinc-700 leading-relaxed mb-12">
          At {len} tokens, re-reading does{" "}
          <strong>{(reread / once).toFixed(1)}× the work</strong>. Double the story and the
          notebook&apos;s work doubles; re-reading&apos;s roughly quadruples.
        </p>

        <h2 className="text-xl font-bold tracking-tight mb-3">Same kid, same story</h2>
        {first ? (
          <>
            <p className="text-zinc-700 leading-relaxed mb-4">
              With the dice switched off, both ways of writing were run from{" "}
              <em>{first.opening}</em>.{" "}
              {first.identical ? (
                <>
                  They produced <strong>the identical story, token for token</strong>. The
                  notebook changes the cost, not the kid.
                </>
              ) : (
                <strong className="text-amber-700">The two stories differed: the cache has a bug.</strong>
              )}
            </p>
            <p className="text-lg leading-relaxed text-zinc-900 font-serif mb-12">{first.story}</p>
          </>
        ) : (
          <p className="mb-12 text-zinc-400 font-mono text-sm">loading the recording…</p>
        )}

        <h2 className="text-xl font-bold tracking-tight mb-3">What the laptop measured</h2>
        <p className="text-zinc-700 leading-relaxed mb-5">
          Work is exact. Time is whatever the machine did, best of three tries.
        </p>
        {records.map((rec) => {
          const last = rec.rows[rec.rows.length - 1];
          return (
            <div key={rec.weights} className="mb-8">
              <p className="text-sm font-mono text-violet-800 mb-2">
                {rec.big ? "the big kid" : "the kid"} · {n(rec.weights)} weights · on {rec.device}
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-sm font-mono tabular-nums">
                  <thead>
                    <tr className="text-left text-zinc-500 border-b border-zinc-200">
                      <th className="py-1.5 pr-4 font-normal">new tokens</th>
                      <th className="py-1.5 pr-4 font-normal text-right">work, re-reading</th>
                      <th className="py-1.5 pr-4 font-normal text-right">work, notebook</th>
                      <th className="py-1.5 pr-4 font-normal text-right">time, re-reading</th>
                      <th className="py-1.5 font-normal text-right">time, notebook</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rec.rows.map((r) => (
                      <tr key={r.n} className="border-b border-zinc-100 text-zinc-800">
                        <td className="py-1.5 pr-4">{r.n}</td>
                        <td className="py-1.5 pr-4 text-right">{n(r.reads_reread)}</td>
                        <td className="py-1.5 pr-4 text-right">{n(r.reads_notebook)}</td>
                        <td className="py-1.5 pr-4 text-right">{r.seconds_reread.toFixed(2)}s</td>
                        <td className="py-1.5 text-right">{r.seconds_notebook.toFixed(2)}s</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
              <p className="mt-2 text-zinc-700 leading-relaxed">
                At {last.n} tokens: {(last.reads_reread / last.reads_notebook).toFixed(0)}× less work,{" "}
                <strong>{(last.seconds_reread / last.seconds_notebook).toFixed(1)}× the speed</strong>.
              </p>
            </div>
          );
        })}

        <h2 className="text-xl font-bold tracking-tight mt-10 mb-3">Why the clock moves less than the work</h2>
        <p className="text-zinc-700 leading-relaxed mb-3">
          The work drops by a large factor and the clock by a small one. Both numbers are
          true. At the shortest length in the tables the notebook was no faster at all. On a model this small, most of each step is fixed cost: Python calling into
          the graphics chip, moving one tiny token across, and bringing the answer back. The
          notebook removes the part that grows with the story, and here that part was small
          to begin with.
        </p>
        <p className="text-zinc-700 leading-relaxed mb-3">
          Scale the same arithmetic up and it flips. A model with thousands of times more
          weights and a prompt of thousands of tokens spends nearly all its time in the part
          the notebook removes. That is why every chatbot server uses one, and why the first
          word of a reply is slow, when the whole prompt is read once, and the rest arrive
          quickly.
        </p>

        <h2 className="text-xl font-bold tracking-tight mt-10 mb-3">The code</h2>
        <p className="text-zinc-700 leading-relaxed">
          One function in{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">bonus_kv_cache.py</code>. It is
          the block from step 3 with one token instead of a window, and a list that grows.
        </p>
        <Code caption="one token in, the notebook remembers" source="bonus_kv_cache.py">
          {READ_ONE_SNIPPET}
        </Code>

        <NextChapter href="/stories/bigger" num="03" title="A bigger kid, a bigger pile" />
      </main>
    </>
  );
}
