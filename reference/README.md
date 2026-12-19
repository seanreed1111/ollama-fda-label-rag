# Finished version: building it yourself? Close this folder.

This folder holds the complete, working stack that the tutorial at the repo root builds up
phase by phase. It mirrors the root layout, so every file you write at the root has a twin at
the same path here.

- Each phase is one commit, tagged `reference-phase-01` through `reference-phase-09` by
  `scripts/tag-reference-phases.sh` (run it, then `git push origin --tags`). Fixes found once CI
  ran the real models (reply shape, citation lookup, embedding timeouts, label text cleanup)
  came after phase 9, so the newest commit here is the most complete version.
- Stuck on one phase and want a hint? `git diff reference-phase-04 reference-phase-05 -- reference/`
  shows only that phase's change, not the whole answer.
- Its Compose project is named `keyless-rag-reference`, so its containers and volumes never mix
  with yours. Both stacks publish port 8000: run `docker compose down` in one folder before
  `docker compose up` in the other.
- CI runs this stack on every push, so the target is always known to work.
