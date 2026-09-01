"use client";
import { useEffect, useState } from "react";
import Link from "next/link";
import { Nav } from "@/components/Nav";
import { ChapterHeader } from "@/components/ChapterHeader";
import { Code } from "@/components/Code";
import { NextChapter } from "@/components/NextChapter";

type Ev =
  | { kind: "call"; step: number; tokens: number; wants: string; result: string }
  | { kind: "compact"; over: number }
  | { kind: "answer"; step: number; tokens: number; text: string }
  | { kind: "leash" };
type Data = { stage7: { task: string; events: Ev[] } };

const LAYERS = [
  {
    id: "persona",
    num: "07",
    href: "/agents/personal",
    name: "Persona",
    role: "a point of view",
    note: "The one purely editorial layer in the stack. Everything else is mechanism; this paragraph is taste.",
    code: `PERSONA = """You are Shawn's intern — a sharp chief-of-staff for a founder
who runs many projects out of ~/projects. Be direct, lead with the
answer, prefer tight bullets, no filler. If you're unsure, look before
you guess: prefer running a quick command over speculating."""`,
  },
  {
    id: "memory",
    num: "05",
    href: "/agents/memory",
    name: "Memory",
    role: "knows you across restarts",
    note: "Shares intern_memory.md with chapter 05 — whatever you taught it there, it already knows here.",
    code: `def personal_system() -> str:
    system = PERSONA
    if os.path.exists(MEMORY_FILE):
        system += ("\\n\\nWhat you remember about Shawn from past sessions:\\n"
                   + open(MEMORY_FILE).read().strip())
    return system + "\\n" + TOOL_PROTOCOL`,
  },
  {
    id: "delegate",
    num: "06",
    href: "/agents/subagents",
    name: "Coworkers",
    role: "context isolation",
    code: `if call["tool"] == "delegate":
    result = run_agent(call["args"]["task"], depth + 1)`,
  },
  {
    id: "compaction",
    num: "04",
    href: "/agents/context",
    name: "Attention span",
    role: "survives long sessions",
    code: `if len(render(transcript)) // 4 > TOKEN_BUDGET:
    transcript = compact(transcript)`,
  },
  {
    id: "loop",
    num: "03",
    href: "/agents/loop",
    name: "The loop",
    role: "initiative",
    code: `for step in range(1, MAX_STEPS + 1):
    raw, tokens = oracle(render(transcript), system)
    reply, call = clip_at_tool_call(raw)
    transcript.append(("Assistant", reply))
    if call is None:
        return reply
    result = run_tool(call) if approve(call) else "User declined."
    transcript.append(("Tool result", result))`,
  },
  {
    id: "tools",
    num: "02",
    href: "/agents/tools",
    name: "Hands",
    role: "tool use as text",
    code: `for m in re.finditer(r"\`\`\`[a-z]*\\n(.*?)\`\`\`", reply, re.DOTALL):
    call = json.loads(m.group(1))       # the order slip
    if isinstance(call, dict) and "tool" in call:
        return reply[:m.end()], call    # clip the screenplay`,
  },
  {
    id: "transcript",
    num: "01",
    href: "/agents/oracle",
    name: "The transcript",
    role: "memory within a session",
    code: `def render(transcript) -> str:
    lines = [f"{speaker}: {text}" for speaker, text in transcript]
    return "\\n\\n".join(lines) + "\\n\\nAssistant:"`,
  },
  {
    id: "oracle",
    num: "—",
    href: "/agents/oracle",
    name: "The oracle",
    role: "the only black box",
    note: "One stateless model call. Everything above this row is plain Python you have now read.",
    code: `out = subprocess.run(["claude", "-p", ...], input=prompt, ...)
return r["result"], r["usage"]["input_tokens"]`,
  },
];

export default function PersonalPage() {
  const [data, setData] = useState<Data | null>(null);
  const [layer, setLayer] = useState("loop");

  useEffect(() => {
    fetch("/data/agents/journey.json")
      .then((r) => r.json())
      .then(setData);
  }, []);

  const sel = LAYERS.find((l) => l.id === layer)!;
  const answer = data?.stage7.events.find((e) => e.kind === "answer") as
    | Extract<Ev, { kind: "answer" }>
    | undefined;
  const calls = (data?.stage7.events.filter((e) => e.kind === "call") ?? []) as Extract<
    Ev,
    { kind: "call" }
  >[];

  return (
    <>
      <Nav />
      <main className="mx-auto max-w-3xl px-6 py-16">
        <ChapterHeader num="07" slug="personal" title="Your intern">
          <p>
            Graduation day. Nothing new is invented in this chapter — that&apos;s
            the point. Stack the six things you&apos;ve already watched, add
            one paragraph of personality, and the result <em>is</em>{" "}a
            personal agent. This is the chapter where you stop seeing products
            and start seeing stacks.
          </p>
        </ChapterHeader>

        <h2 className="text-xl font-semibold mt-10 mb-3">The stack — click a layer</h2>
        <div className="grid md:grid-cols-[240px_1fr] gap-4 my-6">
          <div className="space-y-1">
            {LAYERS.map((l) => (
              <button
                key={l.id}
                onClick={() => setLayer(l.id)}
                className={`w-full text-left px-3 py-2 rounded-lg border text-sm transition-colors ${
                  layer === l.id
                    ? "border-emerald-600 bg-emerald-50"
                    : "border-zinc-200 bg-white hover:border-zinc-400"
                }`}
              >
                <span className="font-mono text-xs text-zinc-400 mr-2">{l.num}</span>
                <span className="font-semibold">{l.name}</span>
                <span className="block ml-7 text-xs text-zinc-500">{l.role}</span>
              </button>
            ))}
          </div>
          <div>
            <pre className="rounded-lg bg-zinc-900 text-zinc-100 text-[12px] leading-relaxed font-mono overflow-x-auto p-4">
              <code>{sel.code}</code>
            </pre>
            {sel.note && <p className="text-sm text-zinc-600 mt-2">{sel.note}</p>}
            {sel.num !== "—" && (
              <Link href={sel.href} className="text-sm text-emerald-700 hover:underline">
                ↩ taught in chapter {sel.num}
              </Link>
            )}
          </div>
        </div>

        <h2 className="text-xl font-semibold mt-10 mb-3">The recorded graduation run</h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          The full stack, asked to compare the two projects behind this site.
          Memory loaded, persona on, tools out — {calls.length} calls, then the
          answer:
        </p>
        <div className="rounded-xl border border-zinc-200 bg-white p-5 my-6 space-y-3">
          {calls.map((c, i) => (
            <div key={i} className="font-mono text-[12.5px] text-zinc-600">
              <span className="text-violet-700">[step {c.step} · {c.tokens.toLocaleString()} tok]</span>{" "}
              {c.wants.length > 120 ? c.wants.slice(0, 120) + " …" : c.wants}
            </div>
          ))}
          {answer && (
            <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm whitespace-pre-wrap">
              {answer.text}
            </div>
          )}
          {!data && <p className="text-sm text-zinc-400">…loading the real recording</p>}
        </div>

        <h2 className="text-xl font-semibold mt-10 mb-3">
          The reveal — what you built vs. what the API ships
        </h2>
        <p className="text-zinc-700 leading-relaxed mb-4">
          Our fenced-JSON protocol was the 2022 way — and it&apos;s what the
          modern Messages API formalizes. Same dance, typed:
        </p>
        <div className="overflow-x-auto my-6">
          <table className="w-full text-sm border-collapse">
            <thead>
              <tr className="text-left">
                <th className="border-b-2 border-zinc-300 pb-2 pr-4 font-mono text-xs uppercase tracking-wider text-zinc-500">
                  our hand-rolled protocol
                </th>
                <th className="border-b-2 border-zinc-300 pb-2 font-mono text-xs uppercase tracking-wider text-zinc-500">
                  the real Messages API
                </th>
              </tr>
            </thead>
            <tbody className="align-top font-mono text-[12.5px]">
              {[
                ["tool menu written in the system prompt", "tools=[{name, description, input_schema}]"],
                ['```tool\n{"tool": "bash",\n "args": {"command": "ls"}}\n```', '{"type": "tool_use",\n "id": "toolu_abc123",\n "name": "bash",\n "input": {"command": "ls"}}'],
                ["clip_at_tool_call() cuts the screenplay problem after the fact", 'the server stops generation itself:\nstop_reason == "tool_use"'],
                ['transcript line:\n"Tool result: ..."', '{"type": "tool_result",\n "tool_use_id": "toolu_abc123",\n "content": "..."}'],
                ["render() replays (speaker, text)", "messages=[{role, content}, ...]"],
                ["our while-loop in run_agent()", "still YOUR while-loop —\nthe API never loops for you"],
              ].map(([a, b], i) => (
                <tr key={i}>
                  <td className="border-b border-zinc-100 py-2.5 pr-4 whitespace-pre-wrap">{a}</td>
                  <td className="border-b border-zinc-100 py-2.5 whitespace-pre-wrap text-zinc-600">{b}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="text-zinc-700 leading-relaxed mb-4">
          Trained-in structure instead of a prompt convention, typed blocks
          instead of regex, ids so parallel calls can&apos;t get crossed. But
          read the last row twice: <strong>the loop — the actual agent —
          remains your code, always.</strong>
        </p>

        <h2 className="text-xl font-semibold mt-10 mb-3">Run it yourself</h2>
        <Code caption="Zero API keys — the CLI is the model">
          {`cd tiny-agent
python3 07_personal.py          # the scripted graduation run
python3 07_personal.py chat     # your intern — it remembers you tomorrow`}
        </Code>

        <p className="text-zinc-700 leading-relaxed">
          That&apos;s the whole track: one stateless model call, a transcript,
          a parser, and a while-loop — layered seven times. The kid writes;
          the intern does. Same model, different Python.
        </p>

        <NextChapter href="/agents" num="↩" title="Back to the track" />
      </main>
    </>
  );
}
