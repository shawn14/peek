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
echo "VERIFIED: https://peek-three-beta.vercel.app/agents"
