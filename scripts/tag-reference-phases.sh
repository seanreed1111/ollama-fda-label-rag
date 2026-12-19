#!/usr/bin/env bash
# Tags each "Reference phase N: ..." commit as reference-phase-0N, then you push the tags.
#
#   scripts/tag-reference-phases.sh && git push origin --tags
#
# Run it after merging with a merge commit (not a squash), so the phase commits stay in
# history. Existing tags are moved to the commit with the matching message.
set -euo pipefail

for n in $(seq 1 9); do
  sha=$(git log --all --format='%H %s' | awk -v n="$n" '$2=="Reference" && $3=="phase" && $4==n":" {print $1; exit}')
  if [ -z "$sha" ]; then echo "no commit for phase $n" >&2; exit 1; fi
  tag=$(printf 'reference-phase-%02d' "$n")
  git tag -f "$tag" "$sha" >/dev/null
  echo "$tag -> $(git log -1 --format='%h %s' "$sha")"
done
