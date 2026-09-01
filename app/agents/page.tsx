import Link from "next/link";
import { Nav } from "@/components/Nav";

const LIVE = [
  {
    n: 1,
    href: "/agents/oracle",
    title: "One phone call",
    body: "The model is a stateless function: text in, text out. It forgets your name between calls. Everything an agent is gets built around that one humbling fact.",
  },
  {
    n: 2,
    href: "/agents/tools",
    title: "Give it hands",
    body: "A \"tool call\" is just text the model was told to emit in a parseable shape, plus your code that runs it. No API feature. You'll fill the intern's orders by hand.",
  },
  {
    n: 3,
    href: "/agents/loop",
    title: "The loop is the agent",
    body: "While the model keeps asking for tools: run the tool, feed the result back, call again. Fifteen lines. That's Claude Code, Cursor — the entire genre.",
  },
];

const MORE = [
  { n: 4, href: "/agents/context", title: "The attention span", body: "Context grows every call until it hurts — then you rewrite history. Includes the doom loop we hit for real, replayable at both budgets." },
  { n: 5, href: "/agents/memory", title: "Remember me tomorrow", body: "Long-term memory is a text file and a summarization call. Kill the process, keep the person — and see what leaked in that nobody typed." },
  { n: 6, href: "/agents/subagents", title: "Coworkers", body: "A tool that spawns a fresh agent. The parent stays skinny; the helpers eat the files. Watch the org chart run." },
  { n: 7, href: "/agents/personal", title: "Your intern", body: "Persona + memory + the whole stack, clickable — and the reveal: our hand-rolled protocol next to the real API." },
];

export default function AgentsHome() {
  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <h1 className="text-5xl font-bold tracking-tight leading-tight mb-6">
          Build your own AI agent,
          <br />
          <span className="text-zinc-500">one intern-flavored step at a time.</span>
        </h1>

        <div className="space-y-5 mb-10">
          <p className="text-lg text-zinc-700 leading-relaxed">
            The rest of this site raises <strong>the kid</strong>{" "}— a tiny
            language model that learns to write Shakespeare. This track answers
            the next question: how does a model that can only complete text
            become something that <em>does things</em>{" "}— reads your files, runs
            commands, remembers you, delegates?
          </p>
          <p className="text-lg text-zinc-700 leading-relaxed">
            Meet <strong>the intern</strong>. It starts as a goldfish — a
            brilliant, stateless phone call — and we wrap it in plain Python,
            one capability at a time: a transcript, hands, a loop, an attention
            span, memory, coworkers. No framework, no SDK, no API key. Every
            trace you&apos;ll see is the unedited recording of a real run,
            including the failures.
          </p>
        </div>

        <div className="space-y-3">
          {LIVE.map((s) => (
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
          {MORE.map((s) => (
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

        <p className="mt-12 text-sm text-zinc-500">
          The model behind every trace is called through{" "}
          <code className="bg-zinc-100 px-1.5 py-0.5 rounded">claude -p</code>{" "}—
          a bare, stateless completion. The agent is the Python around it, and
          by the end of this track you&apos;ll have read all of it.
        </p>
      </main>
    </>
  );
}
