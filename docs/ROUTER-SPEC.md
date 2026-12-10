# Router spec: CPU chat model, the shared 27b, OpenRouter

Status: **spec, owner decisions 2026-12-10.** Written in the llm-sim session for a Claude Code session in this repo to
build with the local model (ship-pr skill). The design and the measurements behind it are in llm-sim
`docs/local-model-routing-design.md`. This router builds on openrouter-pipeline's chunks W05 (provider), W06 (spending
ledger) and W07 (routing); it is their first concrete use.

## What is running (set up 2026-12-10)
| Tier | Where | Model tag | Notes |
|---|---|---|---|
| cpu | separate CPU-only Ollama, `127.0.0.1:11436` | `chat-cpu` (qwen3.5:4b, `num_ctx 8192`, `num_gpu 0`) | ~20 tok/s, 0.1 s first token, never unloads. Temporary process for now; a user service only after the owner's OK |
| gpu | main Ollama, `127.0.0.1:11434` | `qwen27-shared` (qwen3.8:27b, `num_ctx 262144`) | one request at a time (below); ~43 tok/s; 39 GB VRAM with a 174k prompt |
| openrouter | `https://openrouter.ai/api/v1` | from settings, unset until W08 | key only from `OPENROUTER_API_KEY`; $5/day cap shared with the ESP32 |

Measured facts the rules rest on:
- **The 27b serves one request at a time.** Ollama 0.40.6 logs "model architecture does not currently support
  parallel requests" for qwen3.5/3.8, so `OLLAMA_NUM_PARALLEL` does nothing. A chat turn sent during a 174k-token coding
  prompt waited 277 s.
- **The CPU model must not live in the main Ollama.** Loading the 27b at 262k (scheduler estimate 69.7 GiB > 63.6 GiB
  free) evicts every other model, CPU-only ones included.
- **Every 27b request uses the tag `qwen27-shared` and no `num_ctx` option.** A different tag or `num_ctx` reloads the
  model. The kit's settings switch to this tag in the same PR as R4.
- `chat-cpu` sorted 20/20 test turns into easy/hard at 0.4 s each (prompt below).

## Owner decisions
- Hard chat turns while the 27b is busy go to OpenRouter (not a second GPU model, not CPU-only).
- The router is written here, by the local model, from this spec. No LiteLLM.

## Chunks (each one PR; ≤3 files each)

### R1: the routing decision (pure) — `server/router_rules.py`, `server/test_router_rules.py`
```python
Tier = Literal["cpu", "gpu", "openrouter"]

@dataclass(frozen=True)
class RouterConfig:
    cpu_ctx: int = 8192
    gpu_ctx: int = 262144
    reply_reserve: int = 1024        # tokens kept free for the answer
    chat_first_token_s: float = 8.0  # gpu chat: no first token by then -> give up on gpu

@dataclass(frozen=True)
class RouteInput:
    source: Literal["chat", "coder"]
    est_tokens: int        # estimate_tokens(prompt text)
    label: Literal["easy", "hard"] | None   # None for coder
    gpu_busy: bool         # router has a gpu request in flight
    paid_ok: bool          # key set, model set, budget can reserve

@dataclass(frozen=True)
class Decision:
    tier: Tier | None      # None = refuse
    reason: str            # short code, see table

def estimate_tokens(text: str) -> int        # ceil(len(text) / 4); "" -> 0
def parse_label(reply: str) -> Literal["easy", "hard"]   # "hard" if "hard" in lower; elif "easy"; else "hard"
def choose_tier(inp: RouteInput, cfg: RouterConfig) -> Decision
def after_gpu_failure(inp: RouteInput, cfg: RouterConfig) -> Decision   # gpu timed out / errored
```
`choose_tier`, first rule that matches:

| # | when | tier | reason |
|---|---|---|---|
| 1 | `est_tokens + reply_reserve > gpu_ctx` and `paid_ok` | openrouter | `too-long` |
| 2 | `est_tokens + reply_reserve > gpu_ctx` | None | `too-long-no-paid` |
| 3 | source coder | gpu | `coder` (coder waits for the gpu; it never jumps queue to paid) |
| 4 | label easy and `est_tokens + reply_reserve <= cpu_ctx` | cpu | `easy` |
| 5 | not `gpu_busy` | gpu | `hard-idle` |
| 6 | `paid_ok` | openrouter | `hard-busy` |
| 7 | `est_tokens + reply_reserve <= cpu_ctx` | cpu | `hard-busy-no-paid` |
| 8 | otherwise | None | `busy-no-paid` |

`after_gpu_failure`: `paid_ok` → openrouter `gpu-failed`; chat that fits the cpu → cpu `gpu-failed-cpu`; else None
`gpu-failed-no-paid`. (The coder's own fallback stays in `escalation.py`/W07; this is for chat.)

Tests: every row, both edges of each `<=` (exactly at the limit and one over), empty text, `parse_label` on
`"Easy."`, `"HARD"`, `"easy or hard"` (→ hard), `""` (→ hard).

### R2: OpenRouter adapter + ledger — W05 and W06 as written in openrouter-pipeline
Verify the API from OpenRouter's official docs at build time. Until the ledger exists, `paid_ok` is always False and
the router still works (rows 2, 7, 8). No live paid call in tests.

### R3: the classifier and the backends — `server/router_backends.py`, test file
```python
CLASSIFY_SYSTEM = ("Classify the user's message for a home voice assistant. Reply with one word: easy or hard. "
    "easy = greetings, small talk, simple facts, timers, lights, weather, short answers. "
    "hard = reasoning, explanations, coding, planning, writing, multi-step or expert questions.")
```
- `classify(last_user_text, post) -> label`: one call to `chat-cpu` on :11436 with that system prompt, `think: false`,
  `temperature 0`, `num_predict 3`, then `parse_label`. Any error → `"hard"`.
- `call_ollama(base_url, model, messages, timeout_first_token_s, post)` for cpu and gpu; `post` is injected so tests
  fake it. GPU chat calls stream internally so the first-token time-out can fire.
- No message text in logs or metrics: lengths, tier, reason, timings only.

### R4: the HTTP server — `server/router.py`, test file; plus the kit settings switch to `qwen27-shared`
- `POST /v1/chat/completions` (OpenAI shape) on `127.0.0.1:11440`, stdlib `http.server` + `ThreadingHTTPServer`.
- Request field `"source"` (`chat` default, `coder`). The `model` field is ignored; the router picks.
- One in-flight counter for the gpu (a lock-guarded int); `gpu_busy = counter > 0`.
- Reply: OpenAI-style JSON, plus header `X-Router-Tier: <tier>; reason=<reason>`. Refusal (`tier None`) → 503 with the
  reason.
- Same history to every tier. One answer per turn: never both the cpu and another tier.
- Bind 127.0.0.1 only.

### R5: streaming (`"stream": true`, SSE passthrough) — the voice side needs the first sentence early.

## Not in scope here
- The ESP32 voice server's own changes (its repo, its session). It points at :11440 when R4 is merged.
- Making :11436 a service, and any change to `ollama.service`: owner's OK first.
- Removing the 122B: after R2 + W07 are live, ask before `ollama rm`.
