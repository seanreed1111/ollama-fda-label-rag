# Ollama FDA Label RAG

Ask questions about five FDA drug labels and get answers with a citation on every sentence, from one `docker compose up`, running on local models with no API keys.

## Why this exists

Most AI demos need a paid API key before anyone can try them, so most reviewers never do. This one runs on a laptop: clone it, start it, ask a question. Nothing to sign up for, nothing billed.

It's also careful. Drug labels are the kind of text where a confident wrong answer does harm, so every sentence it writes points to the label paragraph it came from, numbers and drug names are checked against that paragraph, and when the labels don't support an answer it says so instead of guessing.

The repo is also a tutorial: it builds the stack one container at a time, and a finished version lives in `reference/` for checking your work.

## Tech stack at a glance

| Piece | Version | Why it's here |
|---|---|---|
| Docker Compose | v2 features: healthchecks, `depends_on` conditions, `--wait`, `develop.watch` | One command starts five services in the right order, and waits until each is really ready |
| Postgres + pgvector | `pgvector/pgvector:1.0.0-pg18-trixie` | Chunks, label versions and vectors in one database; exact cosine search is milliseconds at this size |
| Ollama | `ollama/ollama:0.40.24` | One local model server for both embeddings and answers, no key needed |
| Embedding model | `qwen3-embedding:0.6b` | 1024 dimensions and a 32K context, so an 800-token label chunk fits easily |
| Answer model | `qwen3.5:4b` (CI uses `qwen3.5:2b`) | Small enough for a laptop CPU, and follows a JSON schema |
| Python | 3.14, built with uv 0.14.0 | Fast, locked installs (`uv.lock`) in a two-stage image |
| FastAPI | 0.168.3 | Async API with typed request and response models |
| httpx2 | 2.18.1 | Async HTTP for Ollama and DailyMed |
| psycopg / psycopg-pool / pgvector-python | 3.3.10 / 3.3.4 / 0.5.1 | Async Postgres with the vector type |
| pydantic / pydantic-settings | 2.14.4 / 2.16.4 | Validated models and `KEYLESS_RAG_*` settings |
| ruff / ty / pytest | 0.17.8 / 1.5.0 / 9.2.0 | Lint, types and tests |
| gitleaks / zizmor | 8.30.1 / 1.33.1 | Block committed secrets; audit the CI workflow itself |
| beads (`bd`) | 1.4.0 | One issue per tutorial phase, so `bd ready` shows what's next |

## How it works

```mermaid
flowchart LR
  you([your browser]) -->|127.0.0.1:8000| api["api: async FastAPI"]
  api -->|waits: healthy| db["db: Postgres 18 + pgvector 1.0.0"]
  api -->|waits: done| indexer(["indexer: one-shot"])
  api -.->|embed, cited answer| ollama["ollama 0.40.24"]
  indexer -->|waits: healthy| db
  indexer -->|waits: done| models(["models: one-shot pull"])
  indexer -.->|embed chunks| ollama
  indexer -.->|first run only| dailymed([DailyMed])
  models -->|waits: healthy| ollama
  db --- pgdata[(pgdata)]
  ollama --- om[(ollama-models)]
```

- **models** (one-shot) downloads the two models into a named volume, once.
- **indexer** (one-shot) downloads the five pinned label versions from DailyMed, checks each one's version and boxed warning against `labels.toml`, splits them into chunks (one per label section, tables never split), embeds them and stores them. On later starts it sees the index is current and exits in about a second.
- **api** answers `POST /ask`. For "What should I do if a patient on Eliquis misses a dose?" it finds the drug the question names, searches only Eliquis chunks, numbers the paragraphs of the best four passages, and asks the answer model for sentences that each list the paragraph IDs they rest on. Code copies the cited text from what was sent, checks every number and drug name against it, retries once if a check fails, and refuses on a second failure.

The vector store sits behind a small async `VectorStore` Protocol, with a Postgres adapter and an in-memory one used in tests; one shared contract test suite runs against both.

The five labels are Eliquis, Xarelto, Ozempic, Jardiance and Biktarvy. Four have boxed warnings; Jardiance has none. Eliquis and Xarelto read almost the same, which tests that search stays on the named drug.

## Quick start

On Linux, macOS, or Windows with Docker Desktop or Docker Engine in WSL:

```bash
git clone https://github.com/seanreed1111/ollama-fda-label-rag.git
cd ollama-fda-label-rag/reference
docker compose up -d --wait
curl -s localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What should I do if a patient on Eliquis misses a dose?"}'
```

The first start downloads several GB of models and builds the index; later starts skip both and work offline. On Windows, keep the clone in your WSL home directory (not under `/mnt/c`) and give WSL about 10 GB of memory in `.wslconfig`.

Measured on GitHub's 4-vCPU Linux runners, CPU only (not yet measured on WSL or with `qwen3.5:4b`):

| Step | Time |
|---|---|
| First `docker compose up --wait` | 12 to 27 minutes, almost all of it embedding |
| Embedding the five labels (518 chunks) | 9 to 25 minutes, depending on the runner |
| One answer with `qwen3.5:2b` | 23 to 168 seconds, longer when a failed check means a retry |

`docker compose down` stops it and keeps the models and index; `docker compose down -v` deletes them too.

**GPU (optional):** with an NVIDIA card, `docker compose -f compose.yaml -f compose.gpu.yaml up -d --wait` lets Ollama use it.

## Build it yourself

The tutorial builds the same stack at the repo root in ten phases, one service at a time, following the build plan "Keyless RAG Stack with Docker Compose on WSL: Build Plan". Each phase has a "done when" check:

```bash
scripts/check-phase.sh 4        # phase 4's check against your build at the root
bd ready                        # the next phase to build
```

`reference/` is the finished version, built one commit per phase and tagged `reference-phase-01` to `reference-phase-09` by `scripts/tag-reference-phases.sh`. Fixes found once CI ran the real models came after phase 9, so the latest commit is the most complete version. It's hidden from VS Code, ripgrep and AI coding agents so it doesn't give the answer away; `git diff reference-phase-04 reference-phase-05 -- reference/` shows a single phase if you want a hint.

## Testing and CI

```bash
cd reference
uv sync
uv run pytest                   # no network, no models
```

The vector store contract tests also run against a real Postgres when you start one with `docker compose -f compose.yaml -f compose.test.yaml up -d --wait db` and set `KEYLESS_RAG_TEST_DATABASE_URL` (see `compose.test.yaml`).

GitHub Actions runs four jobs on every pull request: ruff, ty and pytest (with the Postgres contract tests); gitleaks over the full history; zizmor over the workflow; and a full-stack job that starts all five services on a clean runner. Each runs for `reference/` and, once it exists, for your own build at the root.

The full-stack job separates bugs from model quality:

- **Hard gate, fails the job:** every service healthy, the index verified label by label, known questions retrieving the expected passage, the citation pipeline answering with a stand-in model (`keyless-rag gate`), and `/ask` returning a well-formed reply.
- **Soft check, never fails the job:** whether the small CI model answers the running example and the ten questions in `evals/smoke.yaml`. Results go to the job summary and a `model-quality` artifact.

## What it doesn't do

- It isn't medical advice. It only restates what five specific label versions say.
- Five labels only. A question that names none of them is refused.
- No reranker. The plan's optional phase 10 (a cross-encoder reranker) is left out: for the questions CI checks, search already ranks the right passage first (the Eliquis and Xarelto missed-dose questions find their own Missed Dose sections at a similarity of 0.80).
- Small models are uneven. With `qwen3.5:2b` in CI, 8 of the 10 smoke questions pass; the other two were refused or cited the wrong section.
- Chroma and FAISS adapters are designed in the build plan but not built.

## License

MIT, see [LICENSE](LICENSE). The FDA labels are downloaded from DailyMed at run time and are not stored in this repo.
