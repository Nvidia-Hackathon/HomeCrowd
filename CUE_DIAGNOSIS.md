# Cue "stuck on café" — diagnosis (2026-05-30)

## TL;DR

**Root cause: (a) extreme/over-timeout 30B latency that *wedges* Ollama, compounded by (d) an empty cache.**
Not CPU spillover, not a Cue code bug.

The café Cue calls the **30B reasoning model** (`nemotron-3-nano:30b`). On the full
Cue prompt it runs past the **300 s `NIM_TIMEOUT`** → httpx `ReadTimeout`. The Python
client gives up, **but Ollama keeps the 30B runner resident and spinning** (`ollama ps`
shows it stuck in **`Stopping...`**, GPU pinned at **91 % util / ~9 W**). While it's
wedged it monopolizes the GPU, so the **4B fallback also crawls** (24 tokens in 39 s).
The cache is empty (server was never prewarmed, and prewarm can't finish either), so
**every** café click pays `300 s timeout + slow 4B` ≈ **6+ minutes** → "stuck".

A live `/api/cue?business_id=cafe_roncesvalles` call **never returned** (`HTTP 000,
time=320.0s` — curl `--max-time 320` exceeded).

---

## Evidence

### 1. Slow vs hung vs error — it's *over-timeout + wedged*, effectively hung
Live café call (through the running `.venv-nvidia` server on :8000):
```
HTTP 000  time=320.001067s  size=0      # curl --max-time 320 exceeded → never completed
```
Server log for café Cue (`[Homecrowd][cue]`):
```
[Homecrowd][cue] model=nemotron-3-nano:30b failed (ReadTimeout: ) — trying next
[Homecrowd][perf] nemotron n=389 ms=76366.38 path=nemotron-mini:4b
[Homecrowd][cue] model=nemotron-mini:4b served tokens=1684+389
```
So: 30B **ReadTimeout** (hit the 300 s `NIM_TIMEOUT`) → fall back to 4B → 4B itself
takes **76 s for 389 tokens**. 300 s + 76 s > the 320 s client ceiling → no response.

### 2. Which model — confirmed at runtime
`/api/health`:
```
"cue_model":"nemotron-3-nano:30b","cue_fallback_model":"nemotron-mini:4b",
"on_gpu_venv":true,"gpu_core_live":true
```
Resolved `NEMOTRON_MODEL` = **`nemotron-3-nano:30b`** (the 30B primary). It is *not*
falling through to template — it falls through to the 4B and serves from there.

### 3. GPU vs CPU — NOT spillover; the 30B *wedges* the GPU
`ollama ps` (both resident on GPU, ~30 GB of 128 GB — no memory pressure):
```
nemotron-mini:4b      3.1 GB   100% GPU   CONTEXT 4096      4 minutes from now
nemotron-3-nano:30b   27  GB   100% GPU   CONTEXT 262144    Stopping...        <-- stuck
```
- The 30B runner (PID 897737, Ollama's **new `--ollama-engine`** for the
  `nemotron_h_moe` architecture) sits at **~81 % CPU continuously** while "Stopping...".
- GPU sampled during the wedge: **91 % util but only 9.4–9.7 W, 44 °C** — a stalled /
  memory-blocked GPU holding a kernel, not real compute.
- **`ollama stop nemotron-3-nano:30b` → GPU util 91 % → 6 %** instantly. That single
  action proves the 30B was the thing pinning the GPU.

### 4. How long the models actually take
| Scenario | tokens | time | ms/tok | note |
|---|---|---|---|---|
| 30B full Cue (concurrent demo load) | — | **>300 s** | — | `ReadTimeout`, then wedges |
| 30B full Cue (once, run alone) | 2814 | 133 s | 47 | PERF.md history — completes but far over budget |
| 30B short prompt, alone, GPU free | ~short | **15.7 s** | — | works fine for small requests |
| 4B, **while 30B wedged** | 24 | **39 s** | 1625 | GPU starved by the wedge |
| 4B, **GPU free** | 184 | **5.1 s** | 28 | normal/fast |

The 30B baseline of ~60–85 s in CLAUDE.md is optimistic; the measured full-Cue run is
**133 s** and under demo concurrency it exceeds **300 s** and wedges. It is also a
**31.6 B MoE *reasoning* model** (`thinking` capability) — it burns large hidden token
counts before the JSON, which is why the full plan is ~2800 tokens.

### 5. Cache / prewarm — not working for café
- `_CACHE` is a plain in-process dict; `/api/cue` only populates it **after** a
  successful generation. Café never completes, so it's **never cached** → every click
  regenerates from scratch.
- `scripts/prewarm_demo.sh` uses `curl --max-time 300` per call. Because the 30B path
  needs `300 s timeout + ~76 s` 4B, the prewarm curl **also times out** before the
  result is cached → prewarm can't rescue the demo while the 30B is primary.

### 6. Did recent edits touch the Cue/Nemotron path?
No. `_call_nim` / `_generate` are unchanged (verified in `cue.py`): the model is
env-driven (`NEMOTRON_MODEL`), `keep_alive="30m"`, `max_tokens=12288`,
`timeout=300`. Recent work touched the **cuOpt optimizer** (now the source of truth for
staffing/inventory numbers — visible as `[Homecrowd][optimize] solver=cuopt` and
`[Homecrowd][cue] ops_numbers source=cuopt`) and docs. The slowness is entirely the
**switch of `NEMOTRON_MODEL` to the 30B**, exactly as you suspected — not a code change.

---

## Fix (smallest first)

1. **Immediate unblock (done):** `ollama stop nemotron-3-nano:30b` — frees the wedged
   GPU (util 91 % → 6 %), so the 4B runs at full speed again. **But this recurs the
   moment Cue requests the 30B again**, so it is necessary, not sufficient.

2. **Durable demo fix — point Cue at the 4B (no Cue code edit):** the model is env-driven.
   In `scripts/run_app.sh` (or the environment) set:
   ```bash
   export NEMOTRON_MODEL="nemotron-mini:4b"
   ```
   The 4B does the full Cue in seconds and **never wedges**. Quality is preserved: the
   **cuOpt solver already supplies the real staffing/inventory numbers**
   (`_apply_ops_plan`), and the **deterministic per-day plan backfills** any thin day —
   the LLM only phrases. This is the documented "speed vs depth" switch in CLAUDE.md.

3. **Then prewarm:** restart the server with the new model and run
   `bash scripts/prewarm_demo.sh`. With the 4B, each business completes well under the
   300 s curl ceiling, so the café (and the other two) are cached → demo clicks are
   instant.

### If you insist on keeping the 30B for depth
Only viable if every Cue is **prewarmed strictly single-threaded** (no concurrent
Pulse/Signal/Cue) AND the timeout/wedge is handled:
- Raise `NIM_TIMEOUT` above the real worst case (e.g. 420 s) so the call doesn't abandon
  a still-running 30B (the abandonment is what leaves Ollama spinning).
- Reduce the loaded context: the 30B is held at **`CONTEXT 262144`** (256 K KV cache).
  Pinning it to a few-K context (via the Modelfile / `num_ctx`) would cut load + memory
  churn — but this needs a model/Ollama-side change, not a Cue edit.
- Even then, a live demo on this box should serve the 30B **from cache only**, never
  generate it on a click. The 4B is the pragmatic choice for interactivity.

**Recommendation:** set `NEMOTRON_MODEL=nemotron-mini:4b` for the demo + prewarm. Keep
`nemotron-3-nano:30b` as an option for offline depth, served from cache only.
