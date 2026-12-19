#!/usr/bin/env bash
# Runs a phase's "done when" check from the build plan against a running stack.
#
#   scripts/check-phase.sh 4 reference   # phase 4, against the finished stack in reference/
#   scripts/check-phase.sh 4             # phase 4, against your own build at the repo root
#   scripts/check-phase.sh all reference # every automatic check, phases 1 to 7
#
# Start the stack first (docker compose up -d --wait in that folder). Phases 6 and 8 need a
# person or a GPU, so they print what to check by hand instead.
set -euo pipefail

phase="${1:?usage: check-phase.sh <phase|all> [reference|root]}"
stack="${2:-root}"
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
case "$stack" in
  reference) dir="$repo_root/reference" ;;
  root) dir="$repo_root" ;;
  *) echo "stack must be reference or root" >&2; exit 2 ;;
esac
base_url="${BASE_URL:-http://127.0.0.1:8000}"
compose=(docker compose --project-directory "$dir")

pass() { echo "PASS phase $1: $2"; }
fail() { echo "FAIL phase $1: $2" >&2; exit 1; }

check_1() {
  local v
  v=$("${compose[@]}" exec -T db psql -U rag -d rag -tAc \
    "CREATE EXTENSION IF NOT EXISTS vector; SELECT extversion FROM pg_extension WHERE extname = 'vector';" | tail -n1)
  [ "$v" = "1.0.0" ] && pass 1 "pgvector $v" || fail 1 "pgvector reports '$v', expected 1.0.0"
}

check_2() {
  local body
  body=$(curl -fsS "$base_url/ready") || fail 2 "/ready did not answer"
  echo "$body" | grep -q '"status":"ready"' && pass 2 "/ready says ready" || fail 2 "/ready said $body"
}

check_3() {
  local code models
  code=$("${compose[@]}" ps -a --format '{{.Service}} {{.ExitCode}}' | awk '$1=="models"{print $2}')
  [ "$code" = "0" ] || fail 3 "models job exit code is '${code:-missing}', expected 0"
  models=$("${compose[@]}" exec -T ollama ollama list)
  echo "$models" | grep -q "^${EMBED_MODEL:-qwen3-embedding:0.6b}" || fail 3 "embedding model not pulled"
  echo "$models" | grep -q "^${ANSWER_MODEL:-qwen3.5:4b}" || fail 3 "answer model not pulled"
  pass 3 "models job exited 0 and both models are in the volume"
}

check_4() {
  local rows logs
  rows=$("${compose[@]}" exec -T db psql -U rag -d rag -tA -F ' ' -c \
    "SELECT slug, version, count(*) FROM labels JOIN chunks USING (set_id) GROUP BY 1, 2 ORDER BY 1;")
  echo "$rows"
  [ "$(echo "$rows" | grep -c .)" = "5" ] || fail 4 "expected five labels with chunks"
  logs=$("${compose[@]}" logs --no-color indexer)
  if echo "$logs" | grep -q "index is current"; then
    pass 4 "five labels indexed; the last indexer run found the index current"
  else
    [ "$(echo "$logs" | grep -c 'boxed warning check passed')" = "5" ] || fail 4 "boxed warning check did not pass for all five"
    pass 4 "five labels indexed; boxed warning check passed for all five"
  fi
}

check_5() {
  "$repo_root/scripts/smoke.sh" "$base_url" --require-answer || fail 5 "running example failed"
  local body
  body=$(curl -fsS "$base_url/ask" -H 'content-type: application/json' \
    -d '{"question": "What is the usual dose of Lipitor?"}')
  echo "$body" | grep -q '"status":"refused"' && pass 5 "a drug outside the five is refused" \
    || fail 5 "a drug outside the five was not refused: $body"
}

check_6() {
  echo "MANUAL phase 6: run 'docker compose up --watch', change the refusal message in answer.py,"
  echo "  save, and ask about an unknown drug: the new wording should show with no rebuild."
}

check_7() {
  if "${compose[@]}" exec -T db getent hosts dailymed.nlm.nih.gov >/dev/null 2>&1; then
    fail 7 "db can resolve dailymed.nlm.nih.gov; it should have no route out"
  fi
  pass 7 "db has no route to the internet"
}

check_8() {
  echo "MANUAL phase 8: with compose.gpu.yaml, 'docker compose exec ollama ollama ps' should"
  echo "  show the answer model on GPU while a question runs. Skip it with no NVIDIA card."
}

if [ "$phase" = "all" ]; then
  for p in 1 2 3 4 5 7; do "check_$p"; done
else
  "check_$phase"
fi
