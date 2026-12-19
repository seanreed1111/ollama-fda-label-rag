#!/usr/bin/env bash
# Asks a running stack the running example, "What should I do if a patient on Eliquis
# misses a dose?", and checks the reply.
#
#   scripts/smoke.sh http://127.0.0.1:8000                   # the shape of the reply
#   scripts/smoke.sh http://127.0.0.1:8000 --require-answer  # and that it answered
#
# Without --require-answer it checks only what code decides: HTTP 200, a status of
# answered or refused, and, if answered, a citation on every sentence, every one from the
# Eliquis label with its quote. That part is CI's hard gate. --require-answer also needs
# the model to have answered, which depends on the model's quality: CI runs it as a soft
# check, and check-phase.sh phase 5 runs it against your own stack.
set -euo pipefail

base_url="${1:-http://127.0.0.1:8000}"
require_answer="${2:-}"
eliquis_set_id="e9481622-7cc6-418a-acb6-c5450daae9b0"
question="What should I do if a patient on Eliquis misses a dose?"

reply=$(curl -fsS --max-time 900 "$base_url/ask" \
  -H 'content-type: application/json' \
  -d "{\"question\": \"$question\"}")
echo "$reply" | jq .

echo "$reply" | jq -e --arg set_id "$eliquis_set_id" '
  (.status == "answered" or .status == "refused")
  and (.sentences | type) == "array"
  and all(.sentences[]; (.citations | length) > 0)
  and all(.sentences[].citations[]; .set_id == $set_id and (.quote | length) > 0)
' >/dev/null || { echo "smoke: the reply is malformed or cites outside the Eliquis label" >&2; exit 1; }
echo "smoke: well-formed reply, status $(echo "$reply" | jq -r .status)"

if [ "$require_answer" = "--require-answer" ]; then
  echo "$reply" | jq -e '.status == "answered" and (.sentences | length) > 0' >/dev/null \
    || { echo "smoke: the model did not answer: $(echo "$reply" | jq -r .refusal)" >&2; exit 1; }
  echo "smoke: answered with $(echo "$reply" | jq '.sentences | length') cited sentences"
fi
