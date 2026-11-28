# agnes-engine: roadmap and progress (2026-11-27)

Plan agreed from the architecture brief (router-based RAG agent for MyUNNES),
adapted to this repo. Steps 0–3 are done; 4–6 are waiting on inputs or not
started.

## Decisions

- **Build on the existing code, no new platform.** The repo already had FastAPI,
  bge-m3 embeddings, a BM25 + vector hybrid merged with RRF, a reranker class and
  an eval script. The corpus is small (~120 KB, 176 FAQ entries, 192 chunks).
- **Skipped for now:** RAGFlow bake-off, ParadeDB, Docling, Langfuse, Postgres.
  Add Docling when real PDFs arrive, Postgres when per-user ACL or news needs it.
- **No OIDC on our side.** SSO happens between the client and MyUNNES-SSO. The
  client turns the token into profile fields and sends them as a structured
  `user` object.
- **Akademik MCP takes NIM/NIP as parameters** (no user token), so security
  rests on us:
  1. the profile comes as a structured `user` field, never as prompt text;
  2. only the client backend may call us (service API key);
  3. NIM/NIP is removed from the tool schemas the LLM sees, filled in from
     `user`, and calls with any other value are refused;
  4. Akademik accepts calls only from us (its own service key + network
     allowlist), and every tool call is logged.
  Remaining risk: a leaked client key exposes everyone. Upgrade path: the
  client forwards a signed JWT instead.
- **Dashboard** inside the FastAPI app (Jinja2), simple admin login. Request logs
  are kept for 1 year.

## Status

| # | Step | Status | Commit |
|---|---|---|---|
| 0 | Eval + request log | Done | `ae85cbc` |
| 1 | FAQ fast path | Done (no paraphrases yet) | `79516de` |
| 2 | API lockdown | Done | `5eb71c2` |
| 3 | User profile | Done | `d7c7da4` |
| 4 | RSS news | Done: operator-approved queue | `99f87e4` |
| 5 | MCP client to Akademik + Kepegawaian | Not started: servers not built yet; see `docs/akademik-mcp-scenarios.md` and `docs/kepegawaian-mcp-scenarios.md` | |
| 6 | Dashboard | Done (MCP page waits on step 5) | `1be9712` |

Also `4636fe5`: fixed a chunker property test that was already failing.
Tests: 684 passed, 1 known xfail.

### Step 0: request log and eval
- `src/api/requestlog.py`: one SQLite row per `/chat` and `/chat/stream`
  request in `data/requests.db` (question, answer, answered flag, lane, top
  score, sources, profile, latency, error). A daily task purges rows older than
  `REQUEST_LOG_RETENTION_DAYS` (365).
- `scripts/eval_retrieval.py`: new `rerank` method, `--reranker`, `--json`.
- BM25 baseline: **hit@4 76.2%, MRR 0.565** (42 questions).

### Step 1: FAQ fast path
- `src/retrieval/faq.py`: parses `### Question:` / `Answer:` blocks from
  `documents/unnes/*.txt` and matches on questions and paraphrases only. BM25
  picks 20 candidates, `BAAI/bge-reranker-v2-m3` scores them, and a score
  >= `FAQ_THRESHOLD` (0.5) returns the curated answer verbatim. Lower scores,
  follow-ups that need chat history, and matcher errors fall through to RAG.
- `documents/faq/abbreviations.json`: UKT/KRS/ALT/… and informal words.
- `scripts/eval_faq.py`: threshold sweep. Negatives that must never get an
  FAQ answer are in `tests/data/eval_faq_negatives.jsonl`. Runs are saved in
  `eval/runs/`.

| Reranker | Right entry ranked first | At threshold 0.5 |
|---|---|---|
| ms-marco-MiniLM (old, English) | 25/41 | 20 answered, 8 wrong at any threshold |
| bge-reranker-v2-m3 + abbreviations | **38/41** | **29 answered, 0 wrong** |

- `scripts/gen_paraphrases.py`: drafts paraphrases with the LLM. It drops any
  that match an eval question, and a test enforces that.
- Content issue: the FAQ still has a stale "Unit Layanan Terpadu" entry (ULT is
  now ALT).

### Step 2: API lockdown
- `X-API-Key` on every route except `/` and `/health`. `SERVICE_API_KEY`
  opens chat, stream, search and session delete. `ADMIN_API_KEY` opens all of
  those plus ingest, document listing and collection delete. An unset key locks
  its routes.
- MCP `ingest_document` only reads files under `MCP_INGEST_ROOT` (default
  `documents/`), after resolving symlinks and "..". Before this, ingest +
  search could read back `.env`.
- docker-compose: Chroma, MCP and Redis are bound to 127.0.0.1.

### Step 3: user profile
- `user` on `/chat` and `/chat/stream`: `id` (NIM/NIP), `name`, `role`,
  `prodi`, `unit`. Values are collapsed to one line and length-capped;
  unknown fields are ignored.
- Name, role, prodi and unit go into the prompt, with a rule that identity
  comes only from that block. The NIM/NIP is never put in the prompt.
- Each session is bound to the user who started it. Another user's
  `session_id` returns 404.

## To do

### Step 1 leftovers (need the campus network or VPN; LLM server 10.2.16.102)
- [ ] `python scripts/gen_paraphrases.py`, review `documents/faq/paraphrases.json`, commit.
- [ ] Re-run `python scripts/eval_faq.py` and re-tune `FAQ_THRESHOLD`.
- [ ] `python scripts/eval_retrieval.py --methods bm25,semantic,hybrid,rerank --json eval/runs/<date>.json`
      to get the semantic/hybrid baseline, then decide on `USE_RERANKER` for
      the RAG lane (the reranker isn't wired into RAG retrieval yet).
- [ ] Grow the golden set to 200+ real questions from tickets and the request log.
- [ ] Fix or remove the stale ULT FAQ entry.

### Step 4: RSS news
Done 2026-11-28 (`src/api/news.py`). The two unnes.ac.id feeds are polled every
30 min into a `news` table (dedup on URL and body hash). Because news
credibility is unsure, nothing is ingested until an operator approves it on
`/dashboard/news`. Approved items are ingested as markdown with title, url and
published_at in the frontmatter. stdlib XML + bs4, no feedparser/trafilatura
(the feeds carry full text in `content:encoded`).
- [ ] Recency boost in retrieval: add when old news starts winning over new.
- [ ] Removing an ingested article from the vector store (no "unpublish" yet).

### Step 5: MCP client to Akademik
- [ ] Needs: endpoint, transport, tool names/schemas, how Akademik authenticates
      us, and the GPU size. Tool calling needs a stronger model than gemma3,
      e.g. Qwen on vLLM.
- [ ] SDK `ClientSession` over streamable HTTP; NIM/NIP removed from the tool
      schemas and injected from `user`; read-only allowlist; every tool call
      written to `requests.tool_calls`; LangGraph loop with lanes as tools.

### Step 6: dashboard
Done 2026-11-28: `src/api/dashboard.py` + `src/api/templates/`, at `/dashboard`.
Set `DASHBOARD_USER`, `DASHBOARD_PASSWORD_HASH` (`python -m src.api.dashboard 'pw'`)
and `DASHBOARD_SECRET`. Gaps page is read-only (no "make FAQ entry" button yet).
- [x] FastAPI + Jinja2. Admin login (username + bcrypt hash in `.env`, session
      cookie). Identifiers masked by default.
- [ ] Pages: Overview (health, counts, FAQ-hit rate, "I don't know" rate,
      latency), Requests, Gaps (unanswered / low score → turn into an FAQ entry
      or add to the golden set), Knowledge (documents, FAQ, paraphrases),
      Eval (`eval/runs`), MCP (after step 5).

## Open questions
- **Does the chat widget call this API from browser JavaScript?** If so, the
  service key is visible to every user, and anyone could send any profile.
  Calls must go through the client's backend.

## Environment notes
- The LLM/embedding server (10.2.16.102) is only reachable on the campus network
  or VPN. Without it, semantic/hybrid evals hang.
- Local `.venv` is x86_64 Python under Rosetta on an arm64 Mac, so torch is
  capped at 2.2.2; needs `transformers<5` and `sentence-transformers<6`. The
  Docker image uses CPU torch and is unaffected (not rebuilt/tested yet). The
  first startup downloads the 2.3 GB reranker.
- Local `.env` (not in git) now has `RERANKER_MODEL=BAAI/bge-reranker-v2-m3`
  and generated `SERVICE_API_KEY` / `ADMIN_API_KEY`.
- Tests must never reach real admin routes (ingest, `DELETE /collection`).
  `tests/conftest.py` disables auth and the FAQ model, and isolates the request
  log.
