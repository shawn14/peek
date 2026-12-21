#!/usr/bin/env bash
# peek guarded production deploy (brain rule 13): preflight -> build -> deploy -> verify
set -euo pipefail
cd "$(dirname "$0")"

echo "== preflight: re-import agent data from real recordings =="
python3 scripts/import_agent_data.py
python3 - <<'PY'
import json
d = json.load(open('public/data/agents/journey.json'))
assert len(d['stages']) == 7, 'expected 7 stages'
assert d['stage3']['tasks'], 'no loop tasks parsed'
assert d['stage1']['turns'], 'no oracle turns parsed'
print('data ok')
PY

echo "== preflight: re-import storyteller data from the real run files =="
python3 scripts/import_stories_data.py
python3 - <<'PY2'
import json
d = json.load(open('public/data/stories/story.json'))
assert len(d['vocab']) == 2048, 'expected the 2,048-token vocabulary'
assert len(d['prompts']) >= 3 and all(len(p['scores']) == 2048 for p in d['prompts']), 'missing next-token scores'
assert any(r['finished'] and r['weights'] == d['weights'] for r in d['runs']), 'no finished run for this kid'
assert len(d['samples']) == 4 and all(s['text'] for s in d['samples']), 'missing recorded samples'
assert len(d.get('cache') or []) == 2 and all(c['identical'] for c in d['cache']), 'missing or failed kv-cache recordings'
assert d.get('big') and d['big']['run']['finished'] and len(d['big']['samples']) == 4, 'missing the big kid recording'
assert len(d.get('speculative') or []) == 2 and all(r['identical'] and all(x['identical'] for x in r['rows']) for r in d['speculative']), 'missing or failed drafting recordings'
print('stories data ok')
PY2

echo "== build =="
bun run build

echo "== deploy =="
OUT=$(vercel --yes --prod 2>&1)
echo "$OUT" | grep -oE 'https://[a-z0-9.-]+\.vercel\.app' | tail -1

echo "== verify on the stable alias =="
for p in / /agents /agents/oracle /agents/tools /agents/loop /agents/context /agents/memory /agents/subagents /agents/personal; do
  curl -sf "https://peek-three-beta.vercel.app$p" | grep -qi "intern" \
    || { echo "FAIL $p"; exit 1; }
done
for p in /stories /stories/sampling /stories/cache /stories/bigger /stories/speculative; do
  curl -sf "https://peek-three-beta.vercel.app$p" | grep -qi "kid" \
    || { echo "FAIL $p"; exit 1; }
done
curl -sf "https://peek-three-beta.vercel.app/data/stories/story.json" | grep -q '"prompts"' \
  || { echo "FAIL story.json"; exit 1; }
echo "VERIFIED: https://peek-three-beta.vercel.app/agents and /stories"
