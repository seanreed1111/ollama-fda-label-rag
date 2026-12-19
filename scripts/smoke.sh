#!/usr/bin/env bash
# Asks a running stack the running example and checks the reply:
# at least one sentence, a citation on every sentence, and every citation from the
# Eliquis label. Used by CI for both stacks, and by check-phase.sh phase 5.
#
#   scripts/smoke.sh http://127.0.0.1:8000
set -euo pipefail

base_url="${1:-http://127.0.0.1:8000}"
eliquis_set_id="e9481622-7cc6-418a-acb6-c5450daae9b0"
question="What should I do if a patient on Eliquis misses a dose?"

reply=$(curl -fsS --max-time 900 "$base_url/ask" \
  -H 'content-type: application/json' \
  -d "{\"question\": \"$question\"}")
echo "$reply" | jq .

echo "$reply" | jq -e --arg set_id "$eliquis_set_id" '
  .status == "answered"
  and (.sentences | length) > 0
  and all(.sentences[]; (.citations | length) > 0)
  and all(.sentences[].citations[]; .set_id == $set_id)
' >/dev/null || { echo "smoke: the running example failed the checks above" >&2; exit 1; }
echo "smoke: answered with $(echo "$reply" | jq '.sentences | length') cited sentences"
