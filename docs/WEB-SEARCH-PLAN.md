# Plan: web search for the voice assistant through OpenRouter

Status: **built and live, 2026-12-11** (kit #26 S1, #27 S2; esp32-voice-assistant S3 + S4). The owner chose OpenRouter's web search.
**Don't touch the live voice setup** (the `xiaozhi-voice` / `llm-router` services, `settings.json`, the board) until the
owner says so: every step below ships disabled and is switched on in one final, reversible step.

## Why
The speaker answers from Granite (CPU) and Ministral 8B (OpenRouter) training data only. News, scores, prices, opening
hours and anything recent come back stale or made up. Weather is already handled by a tool (keyword intent → Open-Meteo).

## Decisions
- **One provider and one spending ledger:** OpenRouter's web search through the existing key and the existing `paid.py`
  and `ledger.py` ($5/day cap). No separate search account, so no Tavily key.
- **Searches never reach the CPU model.** A search turn goes to the paid model with search on. If paid isn't
  available (no key, over budget, OpenRouter down), the speaker says it can't look that up right now, and never guesses.
- **Search is triggered by keywords, not by a model,** like weather. The LLM still gets no tools.
- **Off by default;** the owner switches it on.

## OpenRouter facts (docs read 2026-12-11; re-verify at build time)
Pages: https://openrouter.ai/docs/features/web-search, https://openrouter.ai/docs/guides/features/server-tools/web-search.
- **Request:** the documented way is now a server tool, `tools: [{"type": "openrouter:web_search", ...}]`. The older
  `plugins: [{"id": "web", ...}]` and the `:online` model suffix are marked deprecated on the server-tools page.
  Parameters: `engine` (auto, native, exa, firecrawl, parallel, perplexity), `max_results` (default 5),
  `search_context_size` (low/medium/high), `allowed_domains` / `excluded_domains`, `user_location`.
  **To verify:** the exact server-tool shape on Chat Completions (the page shows the Responses API).
- **Price per search** (on top of model tokens):

  | Engine | Price | Latency |
  |---|---|---|
  | Parallel turbo/fast | $0.001 | ~200 ms |
  | Parallel basic/advanced | $0.005 | |
  | Perplexity | $0.005 | |
  | Exa instant/fast/auto | $0.007 (up to 10 results) | ~250 ms (instant), ~1 s (auto) |
  | Native | passed through from the provider; Ministral has no native search | |
- **Results:** `message.annotations` with `url_citation {url, title, content, start_index, end_index}`.
  **To verify:** whether annotations appear in streamed chunks.
- **Cost accounting:** `usage.server_tool_use_details.web_search_requests` counts the searches.
  **To verify:** whether `usage.cost` includes the search fee. Until that's proven, settle with
  `max(usage.cost, tokens cost + fee × searches)`.

## Budget
At an assumed 20 searches/day: Parallel ≈ $0.02/day, Exa ≈ $0.14/day; Ministral's tokens add about $0.0005/day.
Both fit easily under the $5/day cap shared with coding.

## Steps (one PR each, contract tests first, ship-pr workflow, at most 3 files per call)

### S0: verify the API with one approved live call (no code) — DONE 2026-12-11 (owner-approved, ~$0.03)
- **Request form:** all three forms work on Chat Completions with Ministral 8B. Only the `plugins: [{"id": "web"}]`
  form gave current answers (it tells the model the search date); the `openrouter:web_search` server tool answered
  "most recent Super Bowl" with 2024 pages. **Use the plugin form.**
- **Cost:** `usage.cost` includes the search fee, so settle on it.
- **Streaming:** irrelevant, because the router's paid path sends one chunk.
- **Engine:** Parallel `mode: fast` + 3 results costs ~$0.0014 per question in 1.3–1.5 s, with correct Super Bowl
  and Costco-hours answers. Exa `instant` costs $0.0071 and got the Costco day wrong. **Default: parallel/fast/3.**
- **Output format:** answers come back with markdown and `[site](url)` links, so the voice side must strip them.
- **Cost:** about 3 calls, under $0.03 total, recorded in the ledger as caller `test`. Needs the owner's OK for the spend.
- **Find out:**
  - the working request shape on Chat Completions (server tool vs plugin) with `mistralai/ministral-8b-2512`;
  - whether `usage.cost` includes the search fee;
  - whether streaming carries annotations;
  - real latency for Parallel vs Exa.
- Record the answers in this file. The rest of the plan follows them.

### S1: search in the adapter and the paid wrapper (`server/openrouter.py`, `server/paid.py` + tests)
- **Settings:** `PaidConfig` gets an optional search block from settings,
  `openrouter.web_search: {engine, max_results, fee_usd}`, with defaults `parallel`, 3 and 0.001.
  `fee_usd` is what the ledger reserves per search.
- **Request:** `build_body(..., web_search=None)` adds the verified search tool or plugin only when asked.
- **Response:** `parse_response` returns `citations` (url, title) and `searches` (count).
- **Ledger:** `call_paid(..., web_search=True)` reserves tokens plus `fee_usd × max_uses` (one search by default), then settles
  `max(usage.cost, token cost + fee × searches)`.
- **Tests:** mocked request body, citation parsing, reservation and settlement with and without the fee in `usage.cost`.
  No live calls.

### S2: search turns in the router (`server/router.py`, `server/router_rules.py` + tests)
- **Request field:** `"web_search": true` (chat only).
- **Routing:**
  - with paid available → `openrouter; reason=search`;
  - otherwise refuse with 503 `search-unavailable` (never the CPU, never the 27b).
- **Not affected:** the CJK guard isn't involved, since search turns don't go to the CPU.
- **Streaming:** works as for other paid turns (one content chunk). Citations are not spoken; the router keeps them in
  the log as a count only, with no URLs or text (same no-content logging rule).
- **System addendum:** a search turn appends to the system message: "Answer in one or two spoken sentences from the
  search results. Don't read out URLs or citations."
- **Tests:** routing with and without paid, the request reaching the paid fake with `web_search=True`, and the 503 path.

### S3: search intent in the voice server (esp32-voice-assistant: `server/providers/intent/keyword/matcher.py`, a new
`server/plugins/web_answer.py`, tests)
- **Matcher:** `match_search(text) -> {"query": str} | None`, checked **after** `match_weather`, so weather keeps winning.
  - Triggers: "search for/look up/google X", "what's the latest on X", "news about/on X", "who won (the) X",
    "what time does X open/close", "how much is/does X cost", "is X open". Plus "today / right now / this week" combined
    with a question about events or prices.
  - Not triggers: general-knowledge questions ("why is the sky blue"), small talk, anything the weather matcher takes.
- **Plugin:** `web_answer(query)` POSTs `{"messages": [...], "web_search": true}` to the router (non-streaming), strips
  markdown links, bare URLs and bracketed citations, and returns `Action.RESPONSE` with the spoken text. On 503 or
  an error it says: "Sorry, I can't look that up right now."
- **Tests:** a matcher table (hits and misses, including weather still winning) and the text cleaning.
  The router call is faked in tests.
- **Ships with** the intent's `functions` list unchanged, so nothing changes on the speaker yet.

### S4: switch on (owner's go only)
- **Changes:** add `web_answer` to `Intent.keyword.functions` in the voice config, set
  `openrouter.web_search` in settings, then restart `llm-router` and `xiaozhi-voice`.
- **Test with the text client:**
  - 10 search questions (news, a score, store hours, a price) and 10 non-search questions, to check they don't change;
  - weather, still answered by the tool;
  - time to first sentence and spend per search, read from the ledger.
- **Rollback:** remove `web_answer` from the functions list and restart `xiaozhi-voice`. The router and settings can stay.

## Risks
- **Latency:** search plus the model is about 1–2 s, against about 0.6 s for a plain paid turn. Acceptable for
  look-ups, but worth a short "Let me check." first if S4 measures more than about 2.5 s.
- **Wrong triggers:** a too-greedy matcher would send ordinary questions to paid search. Keep the trigger list tight
  and covered by miss-tests.
- **API drift:** the plugin form is deprecated, so build on the server tool if S0 confirms it works on Chat Completions.
- **Privacy:** search queries leave the house (OpenRouter plus the engine), unlike CPU turns. Only explicit search
  phrasing triggers it.
