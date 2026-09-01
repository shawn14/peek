#!/usr/bin/env python3
"""Import the tiny-agent recordings into peek's data files.

Reads the REAL run artifacts (never hand-copied):
  ~/projects/tiny-agent/journey.txt              — the 7-stage journey
  ~/projects/tiny-agent/traces/compaction-thrash.txt — the doom-loop exhibit

Writes public/data/agents/journey.json with, per stage: the raw tape lines,
every model call's context size, and structured events for the interactive
chapters (goldfish replies, tool round-trips, loop steps).

Run:  python3 scripts/import_agent_data.py
"""

import json
import os
import re

HOME = os.path.expanduser("~")
JOURNEY = f"{HOME}/projects/tiny-agent/journey.txt"
THRASH = f"{HOME}/projects/tiny-agent/traces/compaction-thrash.txt"
OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                       "public", "data", "agents")

CALL_RE = re.compile(r"\[step (\d+) · (\d+) tok(?:[^\]]*)\]")
INPUT_RE = re.compile(r"\[(\d+) input tokens")


def split_stages(path):
    stages, cur = [], None
    for raw in open(path):
        line = raw.rstrip("\n")
        m = re.match(r"█\s+STAGE (\d)/7 · (\S+) — (.*)", line)
        if m:
            cur = {"n": int(m.group(1)), "file": m.group(2),
                   "title": m.group(3), "lines": []}
            stages.append(cur)
        elif cur is not None and not line.startswith("█"):
            cur["lines"].append(line)
    return stages


def calls_of(lines):
    out = []
    for line in lines:
        helper = "│" in line[:8]
        m = CALL_RE.search(line) or INPUT_RE.search(line)
        if m:
            tok = int(m.group(2) if m.re is CALL_RE else m.group(1))
            out.append({"tokens": tok, "helper": helper})
    return out


def parse_stage1(lines):
    """Goldfish replies + the 3 chat turns with token counts."""
    goldfish, turns = [], []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("intern>") and len(goldfish) < 2 and not turns:
            goldfish.append(line[len("intern>"):].strip())
        m = re.match(r"you>\s+(.*)", line)
        if m:
            turn = {"you": m.group(1), "intern": "", "tokens": 0}
            i += 1
            while i < len(lines):
                nxt = lines[i]
                tm = INPUT_RE.search(nxt)
                if tm:
                    turn["tokens"] = int(tm.group(1))
                    break
                if nxt.startswith("intern>"):
                    turn["intern"] = nxt[len("intern>"):].strip()
                elif nxt.strip() and not nxt.startswith("you>"):
                    turn["intern"] += ("\n" if turn["intern"] else "") + nxt
                i += 1
            turns.append(turn)
        i += 1
    return {"goldfish": goldfish, "turns": turns}


def parse_stage2(lines):
    """Hand-carried tool round-trips: order -> result -> ... -> answer."""
    events = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("intern>"):
            block = [line[len("intern>"):].strip()]
            tokens = 0
            i += 1
            while i < len(lines):
                nxt = lines[i]
                tm = INPUT_RE.search(nxt)
                if tm:
                    tokens = int(tm.group(1))
                    break
                block.append(nxt)
                i += 1
            text = "\n".join(block).strip()
            call = None
            cm = re.search(r"```[a-z]*\n(\{.*?\})\n```", text, re.DOTALL)
            if cm:
                try:
                    call = json.loads(cm.group(1))
                except json.JSONDecodeError:
                    pass
            events.append({"kind": "order" if call else "answer",
                           "text": text, "call": call, "tokens": tokens})
        elif line.startswith("── tool result"):
            block = []
            i += 1
            while i < len(lines) and lines[i].strip():
                block.append(lines[i])
                i += 1
            events.append({"kind": "result", "text": "\n".join(block)})
        elif "✂ clipped" in line:
            m = re.search(r"clipped (\d+) chars", line)
            events.append({"kind": "clip", "chars": int(m.group(1)) if m else 0})
        i += 1
    return {"events": events}


def parse_stage3(lines):
    """The loop, as structured steps for the stepper. Two tasks recorded."""
    tasks, cur = [], None
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"you> (.*)", line)
        if m:
            cur = {"task": m.group(1), "steps": []}
            tasks.append(cur)
        elif cur is not None:
            m = re.match(r"\s*\[step (\d+) · (\d+) tok\] intern wants: (.*)", line)
            if m:
                step = {"kind": "tool", "step": int(m.group(1)),
                        "tokens": int(m.group(2)), "wants": m.group(3),
                        "result": ""}
                # gather the → result preview lines that follow
                j = i + 1
                while j < len(lines) and (
                        "auto-approved" in lines[j]
                        or lines[j].lstrip().startswith("→")
                        or (step["result"] and lines[j].strip()
                            and not lines[j].lstrip().startswith("[")
                            and not lines[j].startswith("you>"))):
                    if "auto-approved" not in lines[j]:
                        step["result"] += (lines[j].replace("→", "", 1).strip()
                                           if not step["result"]
                                           else "\n" + lines[j])
                    j += 1
                cur["steps"].append(step)
                i = j - 1
            m = re.match(r"\s*\[step (\d+) · (\d+) tok\] intern answers:", line)
            if m:
                block, j = [], i + 1
                while j < len(lines) and not lines[j].startswith("you>"):
                    if lines[j].startswith(("Third time", "Multi-step")):
                        break
                    block.append(lines[j])
                    j += 1
                cur["steps"].append({"kind": "answer", "step": int(m.group(1)),
                                     "tokens": int(m.group(2)),
                                     "text": "\n".join(block).strip()})
                i = j - 1
        i += 1
    return {"tasks": tasks}




COMPACT_RE = re.compile(r"⚠ (?:next call ≈)?([\d,]+) tokens? > ([\d,]+)")
CLIP_RE = re.compile(r"✂ transcript ([\d,]+) chars → ([\d,]+) chars")
WANTS_RE = re.compile(r"\[step (\d+) · (\d+) tok(?:[^\]]*)\] (?:intern )?wants: (.*)")
ANSW_RE = re.compile(r"\[step (\d+) · (\d+) tok(?:[^\]]*)\] (?:intern )?answers:")


def parse_loop_generic(lines):
    """Any loop-style stage (4, 7, thrash) -> ordered events."""
    events, task = [], ""
    i = 0
    while i < len(lines):
        line = lines[i]
        m = re.match(r"you> (.*)", line)
        if m and not task:
            task = m.group(1)
        m = WANTS_RE.search(line)
        if m and "│" not in line[:8]:
            ev = {"kind": "call", "step": int(m.group(1)),
                  "tokens": int(m.group(2)), "wants": m.group(3), "result": ""}
            j = i + 1
            while j < len(lines) and (lines[j].lstrip().startswith("→")
                                      or "auto-approved" in lines[j]):
                if "auto-approved" not in lines[j]:
                    ev["result"] = lines[j].replace("→", "", 1).strip()
                j += 1
            events.append(ev)
            i = j - 1
        m = COMPACT_RE.search(line)
        if m:
            events.append({"kind": "compact",
                           "over": int(m.group(1).replace(",", "")),
                           "budget": int(m.group(2).replace(",", ""))})
        m = CLIP_RE.search(line)
        if m and events and events[-1]["kind"] == "compact":
            events[-1]["before"] = int(m.group(1).replace(",", ""))
            events[-1]["after"] = int(m.group(2).replace(",", ""))
        m = ANSW_RE.search(line)
        if m and "│" not in line[:8]:
            block, j = [], i + 1
            while j < len(lines) and not lines[j].startswith("you>"):
                if re.match(r"^[A-Z]", lines[j]) and ("token" in lines[j].lower()
                                                     or lines[j].startswith(("The token", "Without", "Check ", "That's "))):
                    break
                block.append(lines[j])
                j += 1
            events.append({"kind": "answer", "step": int(m.group(1)),
                           "tokens": int(m.group(2)),
                           "text": "\n".join(block).strip()})
            i = j - 1
        if "hit MAX_STEPS" in line:
            events.append({"kind": "leash"})
        i += 1
    return {"task": task, "events": events}


def parse_stage5(lines):
    """Two sessions with a memory file between them."""
    section, memory = None, []
    a_lines, b_lines = [], []
    for line in lines:
        if line.startswith("━━ session A"):
            section = "A"; continue
        if line.startswith("━━ session B"):
            section = "B"; continue
        if line.startswith("── intern_memory.md"):
            section = "M"; continue
        if section == "M":
            if line.startswith("━━") or line.startswith("── "):
                section = None
            elif line.strip():
                memory.append(line)
            continue
        if section == "A":
            a_lines.append(line)
        elif section == "B":
            b_lines.append(line)

    def turns_of(ls):
        turns, i = [], 0
        while i < len(ls):
            m = re.match(r"you>\s+(.*)", ls[i])
            if m:
                t = {"you": m.group(1), "intern": "", "tokens": 0}
                i += 1
                while i < len(ls):
                    tm = INPUT_RE.search(ls[i])
                    if tm:
                        t["tokens"] = int(tm.group(1)); break
                    if ls[i].startswith("intern>"):
                        t["intern"] = ls[i][len("intern>"):].strip()
                    elif ls[i].strip():
                        t["intern"] += ("\n" if t["intern"] else "") + ls[i]
                    i += 1
                turns.append(t)
            i += 1
        return turns
    return {"a": turns_of(a_lines), "memory": memory, "b": turns_of(b_lines)}


def parse_stage6(lines):
    """Parent/helper lanes as ordered events."""
    events, task = [], ""
    helper = None
    for i, line in enumerate(lines):
        m = re.match(r"you> (.*)", line)
        if m and not task:
            task = m.group(1)
        if "┌─ helper spawned" in line:
            helper = {"kind": "helper", "steps": [], "peak": 0}
            events.append(helper)
            continue
        if "└─ helper done" in line:
            helper = None
            continue
        in_helper = "│" in line[:8]
        m = WANTS_RE.search(line)
        if m:
            step = {"step": int(m.group(1)), "tokens": int(m.group(2)),
                    "wants": m.group(3)}
            if in_helper and helper is not None:
                helper["steps"].append(step)
                helper["peak"] = max(helper["peak"], step["tokens"])
            else:
                events.append({"kind": "call", **step})
            continue
        m = ANSW_RE.search(line)
        if m:
            if in_helper and helper is not None:
                helper["steps"].append({"step": int(m.group(1)),
                                        "tokens": int(m.group(2)),
                                        "answered": True})
                helper["peak"] = max(helper["peak"], int(m.group(2)))
            else:
                block = []
                for nxt in lines[i + 1:]:
                    if nxt.startswith(("Check the token", "you>")):
                        break
                    block.append(nxt)
                events.append({"kind": "answer", "tokens": int(m.group(2)),
                               "text": "\n".join(block).strip()})
    return {"task": task, "events": events}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    stages = split_stages(JOURNEY)
    assert len(stages) == 7, f"expected 7 stages, got {len(stages)}"
    by_n = {s["n"]: s for s in stages}

    data = {
        "stages": [{"n": s["n"], "file": s["file"], "title": s["title"],
                    "lines": s["lines"], "calls": calls_of(s["lines"])}
                   for s in stages],
        "stage1": parse_stage1(by_n[1]["lines"]),
        "stage2": parse_stage2(by_n[2]["lines"]),
        "stage3": parse_stage3(by_n[3]["lines"]),
        "stage4": parse_loop_generic(by_n[4]["lines"]),
        "stage5": parse_stage5(by_n[5]["lines"]),
        "stage6": parse_stage6(by_n[6]["lines"]),
        "stage7": parse_loop_generic(by_n[7]["lines"]),
        "thrash": parse_loop_generic([l.rstrip("\n") for l in open(THRASH)])
                  if os.path.exists(THRASH) else None,
    }

    out = os.path.join(OUT_DIR, "journey.json")
    with open(out, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    s1, s2, s3 = data["stage1"], data["stage2"], data["stage3"]
    print(f"wrote {out} ({os.path.getsize(out):,} bytes)")
    print(f"stage1: {len(s1['goldfish'])} goldfish replies, {len(s1['turns'])} turns")
    print(f"stage2: {len(s2['events'])} events "
          f"({sum(1 for e in s2['events'] if e['kind']=='order')} orders)")
    print(f"stage3: {len(s3['tasks'])} tasks, "
          f"{sum(len(t['steps']) for t in s3['tasks'])} steps")
    print(f"stage4: {len(data['stage4']['events'])} events · "
          f"thrash: {len(data['thrash']['events']) if data['thrash'] else 0} events")
    print(f"stage5: {len(data['stage5']['a'])}+{len(data['stage5']['b'])} turns, "
          f"{len(data['stage5']['memory'])} memory lines")
    print(f"stage6: {len(data['stage6']['events'])} events · "
          f"stage7: {len(data['stage7']['events'])} events")


if __name__ == "__main__":
    main()
