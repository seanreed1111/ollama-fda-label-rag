# Project Instructions for AI Agents

## The reference/ folder is off limits

Don't open, search, read or quote anything under `reference/` unless Sean asks for it by name.
It holds the finished version of the tutorial he is building at the repo root, and copying from
it would hand him the answer. If you're helping with a bug at the root, solve it from the root's
own code, the build plan and the docs of the tools involved.

## What this repo is

A tutorial repo for a keyless RAG stack run with Docker Compose: Postgres with pgvector, Ollama,
two one-shot jobs (model pull, index build) and an async FastAPI app answering questions about
five FDA drug labels with a citation on every sentence. Sean builds it at the root, phase by
phase, from the build plan "Keyless RAG Stack with Docker Compose on WSL: Build Plan".
Beads issues track the phases (`bd ready` shows the next one).

## Conventions

- Async FastAPI; httpx2 for every HTTP call.
- Settings through pydantic-settings with the `KEYLESS_RAG_` prefix. A two-choice setting is a
  boolean whose name reads true when the flag is true (`KEYLESS_RAG_REBUILDS_INDEX`), with false
  as the safe default and no negative names.
- Any fake password, secret or key in code or tests contains `FAKEFAKEFAKE`; gitleaks
  (`.gitleaks.toml`) skips those and nothing else.
- Workflows: actions pinned to full commit SHAs, `permissions: contents: read`,
  `persist-credentials: false`, never `pull_request_target`, matrix values reach `run:` only
  through `env:`.
- License: MIT.


<!-- BEGIN BEADS INTEGRATION v:1 profile:minimal hash:cdcea925 -->
## Beads Issue Tracker

This project uses **bd (beads)** for issue tracking. Run `bd prime` to see full workflow context and commands.

### Quick Reference

```bash
bd ready              # Find available work
bd show <id>          # View issue details
bd update <id> --claim  # Claim work
bd close <id>         # Complete work
```

### Rules

- Use `bd` for ALL task tracking — do NOT use TodoWrite, TaskCreate, or markdown TODO lists
- Run `bd prime` for detailed command reference and session close protocol
- Use `bd remember` for durable project facts — not per-tool memory files, which fragment across accounts; keep per-operator preferences in your harness's own memory

**Architecture in one line:** issues live in a local Dolt DB; sync uses `refs/dolt/data` on your git remote; `.beads/issues.jsonl` is a passive export. See https://github.com/gastownhall/beads/blob/main/docs/core-concepts/sync-concepts.md for details and anti-patterns.

## Agent Context Profiles

The managed Beads block is task-tracking guidance, not permission to override repository, user, or orchestrator instructions.

- **Conservative (default)**: Use `bd` for task tracking. Do not run git commits, git pushes, or Dolt remote sync unless explicitly asked. At handoff, report changed files, validation, and suggested next commands.
- **Minimal**: Keep tool instruction files as pointers to `bd prime`; use the same conservative git policy unless active instructions say otherwise.
- **Team-maintainer**: Only when the repository explicitly opts in, agents may close beads, run quality gates, commit, and push as part of session close. A current "do not commit" or "do not push" instruction still wins.

## Session Completion

This protocol applies when ending a Beads implementation workflow. It is subordinate to explicit user, repository, and orchestrator instructions.

1. **File issues for remaining work** - Create beads for anything that needs follow-up
2. **Run quality gates** (if code changed) - Tests, linters, builds
3. **Update issue status** - Close finished work, update in-progress items
4. **Handle git/sync by active profile**:
   ```bash
   # Conservative/minimal/default: report status and proposed commands; wait for approval.
   git status

   # Team-maintainer opt-in only, unless current instructions forbid it:
   git pull --rebase
   git push
   git status
   ```
5. **Hand off** - Summarize changes, validation, issue status, and any blocked sync/commit/push step

**Critical rules:**
- Explicit user or orchestrator instructions override this Beads block.
- Do not commit or push without clear authority from the active profile or the current user request.
- If a required sync or push is blocked, stop and report the exact command and error.
<!-- END BEADS INTEGRATION -->
