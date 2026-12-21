#!/usr/bin/env python3
"""Import the tiny-llm-steps recordings into peek's data files.

Reads the REAL artifacts (never hand-copied) from ~/projects/tiny-llm-steps:
  out/pretrain_log.txt   every recorded pre-training run (checkpoints + samples)
  out/base.pt            the trained small kid, asked for its real next-token scores
  out/tokenizer.json     its vocabulary

Writes public/data/stories/story.json with:
  runs      each pre-training run in the log: sizes, checkpoints, sample text
  vocab     the kid's 2,048 tokens
  prompts   for a few fixed openings, the kid's real score for every token
  samples   stories the kid actually wrote at fixed sampling settings (seeded)
  cache     the KV-cache demo's recorded work counts and timings, if run
  speculative  the drafting demo's runs and pass costs, per chip, if run
  big       the big kid's finished run and its samples, once a long run has finished

Run:  python3 scripts/import_stories_data.py
"""
import json
import os
import re
import sys

HOME = os.path.expanduser("~")
SRC = f"{HOME}/projects/tiny-llm-steps"
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "public", "data", "stories", "story.json")

HEAD_RE = re.compile(r"PRE-TRAINING\s+steps=(\d+)\s+batch=(\d+)\s+context=(\d+)\s+weights=([\d,]+)\s+on (\S+)")
PILE_RE = re.compile(r"Reading pile: ([\d,]+) tokens")
STEP_RE = re.compile(r"Step\s+(\d+) \|\s*(\d+)s \| loss on unseen stories ([\d.]+)")

PROMPTS = ["Once upon a time, there was a little", "One day, a little girl named", "The dog was very"]
SETTINGS = [
    {"label": "always the likeliest token", "temperature": 0.0, "top_k": None},
    {"label": "a little risk", "temperature": 0.7, "top_k": None},
    {"label": "a lot of risk", "temperature": 1.5, "top_k": None},
    {"label": "a lot of risk, top-k 20", "temperature": 1.5, "top_k": 20},
]


def parse_runs(path):
    runs, cur, last = [], None, None
    for raw in open(path):
        line = raw.rstrip("\n")
        m = HEAD_RE.search(line)
        if m:
            cur = {"steps": int(m.group(1)), "batch": int(m.group(2)), "context": int(m.group(3)),
                   "weights": int(m.group(4).replace(",", "")), "device": m.group(5),
                   "pile_tokens": None, "checkpoints": []}
            runs.append(cur)
            last = None
            continue
        if cur is None:
            continue
        m = PILE_RE.search(line)
        if m:
            cur["pile_tokens"] = int(m.group(1).replace(",", ""))
            continue
        m = STEP_RE.search(line)
        if m:
            last = {"step": int(m.group(1)), "seconds": int(m.group(2)), "loss": float(m.group(3)), "text": ""}
            cur["checkpoints"].append(last)
        elif last is not None and line.startswith("    ") and not last["text"]:
            last["text"] = line.strip()
    for r in runs:      # a run is finished only if its last checkpoint is its final step
        r["finished"] = bool(r["checkpoints"]) and r["checkpoints"][-1]["step"] == r["steps"]
    return runs


def main():
    os.chdir(SRC)
    sys.path.insert(0, SRC)
    import torch
    from step2_tokenizer import EOT, Tokenizer
    from step3_model import BASE, DEVICE, generate, kit, load

    runs = parse_runs("out/pretrain_log.txt")
    tok = Tokenizer.load()
    kid = load(BASE)
    kid.eval()

    prompts = []
    with torch.no_grad():
        for text in PROMPTS:
            ids = tok.encode(text)
            scores = kid(torch.tensor([ids], device=DEVICE))[0, -1].float().cpu()
            prompts.append({"text": text, "scores": [round(x, 3) for x in scores.tolist()]})

    samples = []
    opening = "Once upon a time"
    for s in SETTINGS:
        torch.manual_seed(1)
        out = generate(kid, tok.encode(opening), 60, s["temperature"], stop=(EOT,), top_k=s["top_k"])
        samples.append({**s, "text": opening + tok.decode(out)})

    # The KV-cache demo's own record (written by bonus_kv_cache.py), if it has been run.
    cache = []
    for name in ("kv_cache.json", "kv_cache_big.json"):
        path = os.path.join("out", name)
        if os.path.exists(path):
            cache.append(json.load(open(path)))

    # The speculative-decoding demo's records (bonus_speculative.py), one per chip, if run.
    speculative = []
    for name in ("speculative.json", "speculative_cpu.json"):
        path = os.path.join("out", name)
        if os.path.exists(path):
            speculative.append(json.load(open(path)))

    # The big kid, only once a long run of it has FINISHED (a half-trained
    # checkpoint is not a result). Same opening, same seed, same settings.
    big = None
    big_path = kit(True)[1]
    if os.path.exists(big_path):
        big_kid = load(big_path)
        big_weights = sum(w.numel() for w in big_kid.parameters())
        done = [r for r in runs if r["finished"] and r["weights"] == big_weights and r["steps"] >= 5000]
        if done:
            big_samples = []
            for s in SETTINGS:
                torch.manual_seed(1)
                out = generate(big_kid, tok.encode(opening), 60, s["temperature"], stop=(EOT,), top_k=s["top_k"])
                big_samples.append({**s, "text": opening + tok.decode(out)})
            big = {"weights": big_weights, "config": big_kid.config, "run": done[-1], "samples": big_samples}

    small_tokens = int(torch.load("out/train_tokens.pt").numel())

    data = {
        "source": "tiny-llm-steps",
        "small_pile_tokens": small_tokens,
        "cache": cache,
        "speculative": speculative,
        "big": big,
        "weights": sum(w.numel() for w in kid.parameters()),
        "config": kid.config,
        "runs": runs,
        "vocab": tok.vocab,
        "prompts": prompts,
        "sample_opening": opening,
        "sample_seed": 1,
        "samples": samples,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(data, f)
    print("wrote %s (%d KB)" % (OUT, os.path.getsize(OUT) // 1024))
    print("  speculative records: %d" % len(speculative))
    print("  kv-cache records: %d   big kid: %s" % (len(cache), "included" if big else "not finished yet, left out"))
    for r in runs:
        print("  run: %d weights, %d steps, finished=%s, checkpoints=%d" % (
            r["weights"], r["steps"], r["finished"], len(r["checkpoints"])))


if __name__ == "__main__":
    main()
