# Release notes: unpushed work as of 2026-11-29

Covers the commits on `master` after `origin/master`, from `4636fe5` to the
monthly archive commit `490b8dd`. Written before pushing, to plan the production deploy.

The production `.env` and the way the MyUNNES client calls us today were not
visible when this was written, so the production effects below come from
reading the code.

## Changes

| Commit | What it does |
|---|---|
| `4636fe5` | Fixes a failing chunker test (test only). |
| `ae85cbc` | Logs every `/chat` and `/chat/stream` request to SQLite (`data/requests.db`). Rows are deleted after 1 year (`REQUEST_LOG_RETENTION_DAYS`). |
| `79516de` | FAQ fast path: questions that closely match an FAQ entry get the curated answer word for word. Uses the multilingual reranker `BAAI/bge-reranker-v2-m3` (2.3 GB) and an abbreviation table (UKT, KRS, …). |
| `5eb71c2` | **Security:** `X-API-Key` required on every route except `/` and `/api/v1/health`. MCP `ingest_document` only reads files under `documents/`. Chroma, MCP and Redis ports bound to 127.0.0.1. |
| `d7c7da4` | Optional `user` profile on chat requests (`id`, `name`, `role`, `prodi`, `unit`). Name, role, prodi and unit go into the prompt; NIM/NIP never does. Each session belongs to the user who started it. |
| `1be9712` | Admin dashboard at `/dashboard`: Overview, Requests, Gaps, Knowledge, Eval. Jinja2 and bcrypt are now listed explicitly in the Dockerfile and `pyproject.toml`. |
| `490b8dd` | Monthly archive of the request log to `data/archive/requests-YYYY-MM.jsonl.gz`; rows are purged only after their month is archived. |
| `99f87e4` | RSS news queue. The two unnes.ac.id feeds are polled every 30 minutes. An operator approves each article on `/dashboard/news` before it's ingested. |
| `24e4302`, `f0b3f07`, `23ccbab` | Docs only: roadmap, and the Akademik and Kepegawaian MCP scenarios. |

Tests: 695 passed, 1 known xfail (`/search` ignores `use_mmr`).

## Production effect

### 🔴 Breaks production unless prepared

1. **API keys are required.** Every route except `/` and `/api/v1/health`
   returns 401 without `X-API-Key`.
   - If `SERVICE_API_KEY` or `ADMIN_API_KEY` is missing from the production
     `.env`, its routes are locked for everyone.
   - The MyUNNES client must send the header. If it calls us without a key
     today, chat stops working the moment the new code is deployed.
   - The healthcheck still passes, because it only calls the open routes. A
     broken deploy will look healthy.
2. **Chroma (8000), MCP (3000) and Redis (6379) listen only on 127.0.0.1.**
   Containers still reach each other over the internal Docker network.
   Anything that connects to those ports from another machine stops working,
   for example an MCP client elsewhere or a Chroma admin tool.

### 🟡 Changes behaviour or load; nothing goes down

3. **New reranker model.** It loads at startup, because `FAQ_ENABLED` defaults
   to true.
   - About 2.3 GB to download and roughly 2–3 GB of RAM.
   - Some CPU time on every chat (about 20 question pairs scored per request).
   - The model cache isn't on a volume, so it downloads again whenever the
     container is recreated.
   - If the model can't load (no internet, out of memory), the FAQ path turns
     itself off and logs `faq_disabled`. Chat keeps working.
4. **FAQ answers are verbatim.** Questions that closely match an FAQ entry get
   the curated text instead of an LLM answer.
5. **New stored personal data.** The request log (in the `rag-data` volume)
   stores questions, answers and the user profile, including NIM/NIP, for
   1 year. Each finished month is also written to
   `data/archive/requests-YYYY-MM.jsonl.gz`, and those files are **never
   deleted automatically**. Check both against UNNES data policy.
6. **Outbound requests to unnes.ac.id every 30 minutes.** If outbound internet
   is blocked, it only logs warnings. Nothing is ingested without approval.
   Set `NEWS_FEEDS=` to turn polling off.
7. **The dashboard is on the public API port (8080).** It stays locked until the
   `DASHBOARD_*` variables are set. After that, bcrypt's slowness is the only
   brake on password guessing, so restrict `/dashboard` to the VPN or internal
   network at the reverse proxy.
8. **Sessions belong to their user.**
   - A `session_id` that one user started returns 404 for another user.
   - An anonymous session can't be reused by a logged-in user, or the reverse.
9. **MCP `ingest_document` only reads files under `documents/`** (it used to
   read any path).

### 🟢 No production effect

Docs, eval scripts and results, tests, `documents/faq/*.json`, and the
optional `user` field. Old requests without `user` keep working.

## What to expect

### Accuracy

**FAQ-style questions (measured on 41 test questions plus 16 that must never
get an FAQ answer):**

| | Old reranker (ms-marco, English) | New (bge-reranker-v2-m3 + abbreviations) |
|---|---|---|
| Right FAQ entry ranked first | 25/41 | **38/41** |
| Answered word for word at threshold 0.5 | 20 | **29** |
| Wrong FAQ answers | 8 at every threshold | **0** |

- For those 29 questions the answer is the official text, so the LLM can't
  invent or garble details.
- The other 12 fall through to the normal LLM answer, as before.

**Everything else is unchanged so far.**
- Questions outside the FAQ use the same retrieval and LLM as before. The new
  reranker isn't used for them yet.
- The only baseline for that path is keyword search (BM25): the right document
  in the top 4 for **76.2%** of 42 questions, MRR 0.565. The other search
  methods weren't measured, because the LLM server is only reachable on the
  campus network.
- The test set is small. Expect real-world numbers to differ.

**Smaller changes:**
- Answers can use the user's name, role and prodi, when the client sends them.
- Approved news articles become answerable, with the source link and date
  attached.

### Latency (not benchmarked; expected direction only)

- **FAQ hits: much faster.** They skip the LLM. The cost is one reranker pass on
  CPU, from a fraction of a second to a couple of seconds depending on the
  server.
- **Other questions: a little slower.** The FAQ check runs first and adds that
  same reranker pass.
- **Startup: slower,** because the model loads, and it downloads again on each
  container recreate.
- The net effect depends on how many real questions match the FAQ. After a few
  days, check the FAQ-hit rate and p50/p95 latency on the dashboard Overview.
- Timings from the development Mac would be misleading (Python runs under
  Rosetta there). Measure on the production machine.

### Other changes you'll notice

- **Security:**
  - API keys are required.
  - One user can't read another user's conversation.
  - The MCP ingest tool can't read files like `.env`.
  - Internal ports are closed to outside connections.
- **Visibility:** the dashboard shows:
  - what people ask;
  - how often Agnes says "I don't know" (Gaps page);
  - FAQ-hit rate and latency.
- **News control:** nothing from the feeds reaches users without operator
  approval.

### Next steps that would improve accuracy

All need the campus network or VPN.

1. Generate FAQ paraphrases (`scripts/gen_paraphrases.py`), review them, and
   re-tune `FAQ_THRESHOLD` (`scripts/eval_faq.py`). This should raise the
   29 of 41.
2. Measure the other search methods
   (`scripts/eval_retrieval.py --methods bm25,semantic,hybrid,rerank`) and
   decide whether to use the reranker for non-FAQ answers too.
3. Grow the test set to 200+ real questions from the request log.

## Deployment checklist

### Before deploying

- [ ] Add to the production `.env`:
  - [ ] `SERVICE_API_KEY` and `ADMIN_API_KEY` (`openssl rand -hex 32` each).
  - [ ] `DASHBOARD_USER`, `DASHBOARD_PASSWORD_HASH` and `DASHBOARD_SECRET`.
    Make the hash with `python -m src.api.dashboard 'password'` and keep it in
    single quotes (it contains `$`). Make the secret with
    `openssl rand -hex 32`.
  - [ ] Optional: `FAQ_ENABLED=false` if the server is short on RAM or CPU.
  - [ ] Optional: `NEWS_FEEDS=` to turn off RSS polling.
- [ ] Check that nothing outside the host connects to ports 8000, 3000 or 6379.
- [ ] Update the MyUNNES client backend to send `X-API-Key: <SERVICE_API_KEY>`,
      from its server, never from browser JavaScript. Release it **together with
      this deploy, or before it**.
- [ ] Have the client send the `user` object (`id`, `name`, `role`, `prodi`,
      `unit`) if you want personalized answers.
- [ ] Restrict `/dashboard` to the VPN or internal network at the reverse proxy.
- [ ] Confirm the request log's 1-year retention, and the monthly archives kept
      with no end date, are OK under UNNES data policy (both hold NIM/NIP).

### Deploying

- [ ] `git pull` on the server.
- [ ] Rebuild, since there are new dependencies: `docker compose up -d --build`.
- [ ] Wait for the first start; the reranker downloads (about 2.3 GB) unless
      `FAQ_ENABLED=false`.

### After deploying

- [ ] `/api/v1/health` returns 200.
- [ ] `/api/v1/chat` with `X-API-Key` answers; without it, returns 401.
- [ ] Logs show `faq_ready` (or `faq_disabled` with the reason).
- [ ] An FAQ-type question, for example about UKT, gets the curated answer.
- [ ] You can log in to `/dashboard`, and new requests appear on Requests.
- [ ] `/dashboard/news` shows pending articles after the first poll, or after
      **Fetch feeds now**.
- [ ] On the 1st of next month, check that `/app/data/archive/` has last
      month's file (`docker compose exec rag-api ls data/archive`). Copy it out
      with `docker cp rag-api:/app/data/archive ./archive`.
- [ ] After a few days, check FAQ-hit rate, "I don't know" rate and p50/p95
      latency on the Overview page.

### Rollback

- [ ] Redeploy the previous commit (`git checkout <old commit>` and
      `docker compose up -d --build`). The request log and news tables in the
      `rag-data` volume are ignored by the old code, and chunks from approved
      news stay in Chroma.
