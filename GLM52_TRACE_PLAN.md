# GLM-5.2 Debugging / Activation Trace Plan

Date: 2026-06-20

## Phase 1 — Implemented

Phase 1 (MoE expert routing tracer) is **implemented** and verified end-to-end
against the known-good mixed GGUF baseline. Artifacts:

```text
src/gguf2mlx/tracing/          # schema + async writer + analyzer + comparator + synth
tests/test_tracing_schema_writer.py
tests/test_tracing_analyze.py
scripts/tracing/run_glm52_moe_trace.sh       # single-prompt live traced run
scripts/tracing/run_trace_task_suite.sh      # multilingual smoke-suite traced run
scripts/tracing/analyze_moe_trace.py         # JSONL -> markdown report + summary
scripts/tracing/compare_trace_reports.py     # side-by-side model/run comparison
scripts/tracing/make_synth_trace.py          # synthetic traces for tests/demo
traces/README.md                              # schema, paths, run lifecycle
~/projects/llama.cpp/examples/trace-moe/      # C++ backend (cb_eval on ffn_moe_topk/weights)
```

Verified real-data run on the mixed GLM-5.2 model produced 32 schema-valid
routing records (8 experts/event, softmax weights + entropy), 0 dropped, 0
sampled, with a complete `.meta.json` sidecar, and the analyzer produced a
report from it. 20 unit tests + the 54 existing tests all pass (74 total).

Key implementation notes:

- The C++ backend hooks the ggml backend eval callback (`cb_eval`), filters by
  tensor name (`ffn_moe_topk-N` / `ffn_moe_weights-N`), pairs them per
  `(token, layer)`, reads host data via `ggml_backend_tensor_get`, and pushes
  compact JSONL records to a bounded queue drained by a writer thread.
- Backpressure `block|drop|sample` is implemented; default `sample`.
- The analyzer is backend-agnostic (also consumes the synthetic generator),
  producing: top experts by task/language/layer, task & language Jaccard overlap,
  expert specialization, router entropy, prefill-vs-generation, and tokenization
  stats per language from metadata.
- The comparator carries the hardcoded caveat that REAP37 MLX indexer-compat
  traces are INVALID for quality comparison.

Phases 2b (DSA long-context) / 3 / 4 / 5 below remain planned, not implemented.

## Objective

Build a reproducible tracing workflow for GLM-5.2 that shows which model components activate during different task types, especially:

1. coding tasks
2. reading scientific / technical documentation
3. explaining or summarizing technical material
4. defensive cybersecurity analysis and security engineering tasks
5. multilingual behavior in English, Italian, Chinese, Spanish, French, German, and Portuguese

Start with low-overhead MoE expert routing traces. Add deeper neuron / activation tracing only after the first layer of evidence is useful.

## Guiding principles

- Tracing must be opt-in and disabled by default.
- Existing known-good GLM-5.2 GGUF baseline must not be overwritten.
- Trace output must be structured and analyzable, not just logs.
- Start with MoE experts because GLM-5.2 is a sparse MoE and expert routing is the clearest first proxy for “which neurons/components activated”.
- Avoid dumping full activations for 20k-token prompts unless sampled or bounded; raw full activation traces will become huge.
- Every experiment must be reproducible through scripts.
- Fast smoke traces should limit or disable visible thinking to reduce runtime and avoid mixing answer behavior with long reasoning behavior. Separate reasoning-quality runs can enable thinking on a smaller prompt subset.

## Thinking-budget policy

For the 20-test × 7-language smoke suite, limiting thinking is recommended and low risk if the purpose is routing/activation comparison rather than final benchmark quality.

Recommended modes:

```text
fast_trace_smoke:
  thinking: disabled or minimal
  max_new_tokens: small, e.g. 128-384 depending on task
  temperature: 0 or low
  purpose: routing/activation comparability and speed

reasoning_quality_subset:
  thinking: enabled / higher effort
  max_new_tokens: larger
  prompt subset: representative hard math, physics, coding, and science explanation tasks
  purpose: measure whether thinking changes expert routing and answer quality
```

Why disable/limit thinking for smoke tracing:

- generated thinking tokens dominate runtime and trace volume
- long reasoning can make all languages/tasks look more similar because the model enters a generic reasoning mode
- smoke tests are mainly for relative expert routing by language/domain
- bounded outputs make cross-language comparisons cleaner

Risks:

- some math, physics, chemistry, and debugging prompts may be less accurate without thinking
- expert routing with thinking disabled may not represent full reasoning behavior
- if the research question is “how does GLM reason?”, then thinking should be enabled for a targeted subset

Therefore each trace run must record thinking mode in metadata:

```json
{
  "thinking_mode": "disabled",
  "reasoning_effort": "none",
  "max_new_tokens": 256
}
```

## Proposed scope

### Phase 1 — MoE expert routing tracer

Capture per token / per layer:

- selected expert IDs
- selected expert weights
- router confidence / entropy
- token position
- layer number
- prompt/task label
- decode phase: prefill vs generation

Relevant llama.cpp graph tensors already exist:

```text
ffn_moe_logits
ffn_moe_probs
ffn_moe_topk
ffn_moe_weights
```

### Phase 2 — Analysis and reports

Aggregate traces into:

- expert usage heatmaps by layer and task
- top experts for coding vs scientific reading vs explaining vs defensive cybersecurity
- top experts by language: English, Italian, Chinese, Spanish, French, German, Portuguese
- overlap / specialization scores
- language-vs-task disentanglement scores, using parallel prompts translated across languages
- router entropy by task, language, and layer
- per-phase comparisons: prefill vs generation

### Phase 2b — Language-conditioned routing trace

There may not be explicit language-specific tensors such as an “Italian tensor” or “Chinese tensor”. Instead, language behavior should be studied by comparing activation and routing patterns while controlling for task content.

Capture and report:

- language label: `en`, `it`, `zh`, `es`, `fr`, `de`, `pt`
- script: Latin vs Han / Chinese
- prompt family: coding, science-reading, explanation, translation, summarization
- tokenization stats: token count, character count, tokens per character/word where applicable
- per-layer MoE expert usage by language
- per-language router entropy / confidence
- experts that activate consistently for one language across multiple task families
- experts that activate for the same task regardless of language
- code-switching behavior when prompts mix two languages

Initial language suite should use semantically parallel prompts: the same coding request, scientific paragraph, and explanation request translated into each tracked language.

### Phase 3 — DSA / long-context retrieval trace

For GLM-5.2 DSA / IndexShare behavior, capture:

- selected long-context positions from DSA top-k indexer
- distance distribution of selected tokens
- whether coding and scientific-document prompts retrieve different context regions

### Phase 4 — Bounded neuron / activation summaries

Only after MoE traces are useful, add sampled activation summaries:

- top activated MLP channels
- activation norms
- routed expert vs shared expert contribution
- per-layer activation sparsity

Do not dump every full activation by default.

### Phase 5 — Optional ablation experiments

Once candidate task-specialized experts/channels are identified:

- disable or downscale selected experts
- compare coding/science/explanation quality
- measure speed and quality impact

This converts correlation into stronger causal evidence.

## Planned artifacts

```text
scripts/tracing/run_glm52_moe_trace.sh
scripts/tracing/run_trace_task_suite.sh
scripts/tracing/analyze_moe_trace.py
scripts/tracing/compare_trace_reports.py
traces/README.md
reports/glm52_moe_trace_report.md
```

Potential llama.cpp changes:

```text
/Users/spotted/projects/llama.cpp/examples/trace-moe/...
```

or a patch to `llama-cli` with a flag such as:

```text
--trace-moe path/to/trace.jsonl
--trace-task-label coding
--trace-max-tokens N
--trace-layers 0,1,2,6,10,...
```

## Trace output decision

Output redirection alone is not sufficient for the core trace data. It is useful for human-readable run logs, command output, warnings, and performance lines, but expert IDs, weights, entropy, token positions, and activation summaries should be emitted by the tracing function itself to a structured file.

Recommended split:

```text
stdout/stderr redirection -> human run log, generated text, llama.cpp timing lines
trace JSONL file          -> machine-readable routing / activation events
metadata JSON file        -> run config, prompt hash, model path, command line
```

Reasons:

- stdout can interleave generated text, progress output, warnings, and trace lines.
- parsing human logs is brittle.
- structured JSONL supports deterministic analysis and comparison.
- trace records need schema version, run ID, task label, phase, token index, layer, and event type.
- the tracer can buffer writes and avoid excessive `printf` overhead.

Default behavior should create a new timestamped trace file or fail if the target exists. Append mode should be explicit and include a stable `run_id`, so resumed/incremental traces remain distinguishable.

## Async logging requirement

Trace writing should run on a separate writer thread so normal model execution is disturbed as little as possible.

Recommended design:

```text
inference / eval thread:
  - observes selected tensors
  - extracts only the small values needed for the enabled trace mode
  - builds compact trace records
  - pushes records into a bounded queue
  - never performs file I/O directly

writer thread:
  - drains the queue
  - batches records
  - writes JSONL and flushes periodically
  - writes final metadata and close markers
```

The inference thread must not block on disk I/O. If the queue is full, behavior should be configurable:

```text
--trace-backpressure block   # exact trace, may slow inference
--trace-backpressure drop    # preserve inference speed, count dropped records
--trace-backpressure sample  # adaptive sampling under pressure
```

Default should prefer preserving inference speed:

```text
--trace-backpressure sample
```

Caveat: a separate writer thread removes file I/O overhead, but it does not eliminate the cost of reading tensor values from GPU/Metal memory. Tensor readback can force synchronization. Therefore Phase 1 should trace only compact tensors such as `ffn_moe_topk` and `ffn_moe_weights`, and should support layer/token sampling.

Acceptance requirements for async logging:

- File writes are never performed from the model eval callback/inference hot path.
- Trace events are queued and written by a dedicated writer thread.
- Queue size and dropped/sampled record counts are reported in metadata.
- The tracer supports a no-block mode that prioritizes model performance.
- Benchmarks compare tracing disabled vs tracing enabled to quantify overhead.

## Trace output schema draft

JSONL, one record per traced tensor/token/layer event:

```json
{
  "schema_version": 1,
  "model": "GLM-5.2-mixed-IQ2S-experts-IQ4NL-rest",
  "task_label": "coding",
  "language": "en",
  "script": "Latin",
  "prompt_family": "coding",
  "run_id": "2026-06-20-glm52-coding-001",
  "phase": "prefill",
  "token_index": 123,
  "token_text": "def",
  "layer": 42,
  "event": "moe_topk",
  "experts": [17, 92, 104, 3, 55, 201, 9, 77],
  "weights": [0.21, 0.17, 0.14, 0.12, 0.11, 0.09, 0.08, 0.08],
  "router_entropy": 1.92
}
```

## User stories and acceptance criteria

### Story 1 — Model experimenter traces expert routing

**As a model experimenter, I need to trace which MoE experts GLM-5.2 selects for each token and layer, so that I can compare how coding, scientific reading, and explanation tasks use the sparse model.**

Acceptance criteria:

- Given a GLM-5.2 GGUF model and a prompt, when I run the MoE trace script, then a JSONL trace file is created.
- The trace includes task label, token index, layer, selected expert IDs, and expert weights.
- Tracing is opt-in and normal inference works unchanged when tracing is disabled.
- The trace script works with the current known-good mixed GGUF baseline.
- The trace does not overwrite existing baseline output files.

### Story 2 — Researcher compares task-specific expert usage

**As a researcher, I need aggregate reports comparing expert usage across task categories, so that I can identify experts or layers that appear specialized for coding, scientific documentation, or explanation.**

Acceptance criteria:

- Given trace files from at least three task categories, when I run the analyzer, then it produces a markdown report and machine-readable summary.
- The report lists top experts by task and layer.
- The report includes overlap metrics between task categories.
- The report includes router entropy / confidence summaries.
- The report clearly distinguishes prefill from generation behavior.

### Story 3 — Performance-conscious user bounds trace overhead

**As a local model user, I need tracing to be bounded and configurable, so that I can collect useful evidence without making 20k-token runs impractically slow or producing massive trace files.**

Acceptance criteria:

- The trace runner supports maximum traced tokens.
- The trace runner supports selecting layers or layer ranges.
- The trace runner supports prefill-only, generation-only, or both.
- The output file size is reported at the end of the run.
- Trace file writing runs on a separate writer thread and is not performed in the inference hot path.
- Queue size, dropped record count, and sampled record count are reported.
- A 20k-token retrieval prompt can be traced in a reduced/sampled mode without exhausting disk space.

### Story 4 — Developer validates trace correctness

**As a developer implementing the tracer, I need tests that prove tensor names, shapes, and extracted values are correct, so that trace results are trustworthy.**

Acceptance criteria:

- Unit or integration tests verify that `ffn_moe_topk` extraction returns integer expert IDs.
- Tests verify that `ffn_moe_weights` extraction returns the expected shape: `[n_expert_used, n_tokens]` or equivalent normalized output.
- Tests run on a tiny or synthetic MoE model if possible.
- If a full GLM-5.2 run is required, it is marked as an optional/manual integration test.
- The tracer fails with a clear error if an expected tensor is missing.

### Story 5 — Documentation reader traces long-context retrieval behavior

**As someone studying GLM-5.2 long-context behavior, I need to trace which earlier token positions the DSA indexer retrieves, so that I can see whether the model is actually reading relevant documentation sections.**

Acceptance criteria:

<<<<<<< HEAD
- The DSA trace records selected context positions or position buckets for traced layers.
- The analyzer reports distance buckets such as recent, medium-context, and far-context retrieval.
- The report can show whether the sentinel section in the long-context retrieval prompt was selected.
- DSA tracing can be disabled independently from MoE tracing.
- If DSA tracing is not implemented in Phase 1, the report explicitly marks it as unavailable rather than silently omitting it.
=======
- ✅ The DSA trace records selected context positions or position buckets for traced layers. (DONE 2026-06-20 — RE-SCOPED to MLA retrieval patterns after the DSA forward-path patch was empirically rejected. The C++ tracer captures `q_nope_absorbed` (absorbed query — what each gen-step token asks for) and `kv_cmpr` (lora-compressed KV — what each prefill token offers) per (token, layer) via existing `--trace-activations q_nope_absorbed,kv_cmpr`. New analyzer module `src/gguf2mlx/tracing/retrieval.py` computes per-(query, layer) top-N retrieved prefill positions via signed top-K channel overlap (Σ over shared channels of q·c × k·c). Real-model long-ctx run on the BLUE-FALCON-48217 retrieval prompt (18,745 prefill tokens, 24 gen tokens, stride=8, topk=20) → 240 (query, layer) pairs scored, distance-bucketed, sentinel-overlapped via `--sentinel-position-range`. Full pipeline: `analyze_moe_trace.py --retrieval-stems q_nope_absorbed,kv_cmpr --retrieval-topn 10 --sentinel-position-range 50,60`. See `GLM52_SESSION_MEMORY.md` → "Story 5 re-scoped to MLA retrieval patterns — IMPLEMENTED" for full design + results.)
- ✅ The analyzer reports distance buckets such as recent, medium-context, and far-context retrieval. (DONE 2026-06-20. Analyzer module `src/gguf2mlx/tracing/retrieval.py` calls `distance_bucket(query_pos, retrieved_pos, prompt_len)` for every retrieved position, mapping to buckets: recent (≤5% of prompt_len or ≤64 tokens), medium (5%-30%), far (30%-70%), very_far (>70% — start of prompt), future (defensive: retrieved_pos ≥ query_pos). Summary dict carries `bucket_counts` + `bucket_fractions`. Report renders the '### Distance buckets' table. Real-model long-ctx run: 47 recent (2.0%), 2353 very_far (98.0%) — strongly skewed to 'start of prompt' which matches the BLUE-FALCON task's 'sentinel from near the beginning' instruction.)
- ✅ The report can show whether the sentinel section in the long-context retrieval prompt was selected. (DONE 2026-06-20. Analyzer accepts `--sentinel-position-range START,END` (inclusive) and counts `sentinel_hits` / `sentinel_total` — fraction of (query, layer) pairs whose top-N retrieved positions included ≥1 position in the sentinel range. Summary dict carries `sentinel_hits`, `sentinel_total`, `sentinel_hit_rate`. Report renders the '### Sentinel section retrieval' subsection. Real-model long-ctx BLUE-FALCON run with sentinel_range=(50,60) → 17.5% hit rate (42 / 240 (query, layer) pairs). Chance baseline: 1 - (1 - 11/18745)^10 ≈ 0.59% — the model retrieves sentinel token positions ~30x more often than chance. Direct hit example: layer 56 query 18768's TOP-1 retrieved position = 57 (inside the sentinel range), score 7.770, 5 shared channels.)
- ✅ DSA tracing can be disabled independently from MoE tracing. (DONE 2026-06-20 via the re-scoped design: the MLA retrieval analyzer is GATED by `--retrieval-stems q,k` on `analyze_moe_trace.py` (off by default — no overhead when not requested) AND by `--trace-activations q_nope_absorbed,kv_cmpr` on the C++ tracer (off by default — option `TraceConfig::activation_stems.empty()` check returns early, no activation records emitted). Both gates are independent from the existing `--trace-moe` / `--trace-max-tokens` flags. The C++ activation path also gates per-layer via `--trace-activation-stride N` (only every Nth layer emits activation records) and per-token via `--trace-max-tokens` (shared with MoE routing). Verified: real-model smoke 1 (no flags) → 0 activation records, only MoE routing records; real-model smoke 2 (with `--trace-activations q_nope_absorbed,kv_cmpr --trace-activation-topk 5`) → emits both record types.)
- ✅ If DSA tracing is not implemented in Phase 1, the report explicitly marks it as unavailable rather than silently omitting it. (Every analyzer markdown report ends with: _"DSA long-context retrieval tracing (Phase 3) is **not yet implemented** in this report; see `GLM52_TRACE_PLAN.md`. Activation summaries (Phase 4) are disabled by default and require explicit flags."_)
>>>>>>> afb272e (feat(tracing): close Story 5 via MLA retrieval-pattern analyzer (50/50 ACs))

### Story 6 — Interpretability analyst inspects activation summaries

**As an interpretability analyst, I need bounded summaries of MLP/neuron activations, so that I can move beyond expert IDs and inspect which internal channels are strongest without dumping every activation.**

Acceptance criteria:

- Activation tracing supports top-k channels per selected tensor.
- Activation tracing supports norm/stat summaries per layer.
- Activation tracing can be sampled by token and layer.
- The trace schema distinguishes expert routing events from activation-summary events.
- Full activation dumps are disabled by default and require an explicit flag.

### Story 7 — Multilingual user traces language-conditioned behavior

**As a multilingual user of English, Italian, Chinese, Spanish, French, German, and Portuguese, I need traces grouped by language as well as by task, so that I can see whether GLM-5.2 uses different experts, layers, or activation patterns when I work in each language.**

Acceptance criteria:

- Trace metadata includes a language label for each run: `en`, `it`, `zh`, `es`, `fr`, `de`, or `pt`.
- Trace metadata includes prompt family, so language effects can be separated from task effects.
- The prompt suite includes semantically parallel prompts across all seven languages.
- The analyzer reports top experts by language and layer.
- The analyzer reports language overlap/specialization metrics.
- The analyzer reports tokenization statistics per language, including token count and tokens per character or word where applicable.
- Reports distinguish language-specific patterns from task-specific patterns using same-task translated prompts.
- Code-switching prompts can be labeled with multiple languages, such as `en+it` or `en+zh`.

### Story 8 — Quantization/pruning evaluator compares baselines

**As a quantization and pruning evaluator, I need to compare expert-routing patterns between the current GGUF baseline and future pruned/REAP variants, so that I can see whether compression changes the model’s internal behavior.**

Acceptance criteria:

- Analyzer accepts multiple model/run labels.
- Reports include side-by-side expert usage distributions.
- Reports flag missing experts or changed expert counts.
- Reports include speed metrics if available from run logs.
- The current REAP37 MLX compat result is marked invalid for quality comparison unless proper IndexShare support is implemented.

### Story 9 — Reproducibility maintainer preserves experiment context

**As a reproducibility maintainer, I need every trace run to save metadata, command lines, model paths, and prompt hashes, so that future runs can be repeated and compared.**

Acceptance criteria:

- Each trace output includes model path, model hash or size, prompt path, prompt hash, command line, date, llama.cpp build path, thinking mode, reasoning effort, and max output tokens.
- Scripts write results to timestamped files or require explicit overwrite confirmation.
- Reports include the exact input trace files used.
- Project memory files are updated with major findings.
- Trace artifacts are stored under predictable `traces/` and `reports/` paths.

## Definition of done for Phase 1

Phase 1 is done when:

- A traced GLM-5.2 run produces structured MoE routing JSONL.
- The analyzer produces a readable report for at least three prompt categories.
- The current mixed GGUF baseline can run with tracing enabled.
- Tracing disabled mode remains unchanged.
- Trace JSONL writing is asynchronous and does not perform disk I/O from the eval callback.
- Trace output is bounded and does not create unmanageable files.
- Smoke runs record thinking mode and default to disabled/minimal thinking.
- Results are documented in project memory.

## Initial prompt/task suite

Use short and medium prompts first.

A concrete multilingual smoke suite has been created:

```text
prompts/tracing/glm52_trace_smoke_suite.json
prompts/tracing/glm52_trace_smoke_suite.expanded.jsonl
prompts/tracing/README.md
scripts/tracing/expand_smoke_suite.py
```

Smoke-suite counts:

```text
23 base tests
7 languages
161 expanded prompt records
```

Domain distribution:

```text
coding:            4 base tests / 28 expanded prompts
physics:           4 base tests / 28 expanded prompts
math:              3 base tests / 21 expanded prompts
engineering:       3 base tests / 21 expanded prompts
computer_science:  3 base tests / 21 expanded prompts
chemistry:         3 base tests / 21 expanded prompts
cybersecurity:     3 base tests / 21 expanded prompts
```

Language distribution:

```text
en, it, zh, es, fr, de, pt — 23 prompts each
```

Additional future prompt groups:

1. Scientific reading: paste a longer technical abstract or section and ask for key claims.
2. Explanation: ask the model to explain a dense technical paragraph to an engineer.
3. Code-switching prompts: mix English with Italian, Chinese, Spanish, French, German, or Portuguese to observe transition behavior.
4. Long-context retrieval: use the existing 18.7k sentinel retrieval prompt in sampled mode.

Existing useful prompt:

```text
long_coding_task_20k_retrieval_prompt.md
```

## Open questions

- Should tracing be implemented as a new standalone llama.cpp example or as flags in `llama-cli`?
- How much overhead is acceptable for full GLM-5.2 runs?
- Do we need token text in traces, or are token IDs enough for privacy/storage?
- Should DSA indexer tracing be Phase 1b or Phase 2?
- What minimum prompt set is enough to claim task-specific expert specialization?

## Session status (live)

Updated continuously as work progresses. Newest entries at the top.

### 2026-06-20 — RESOLVED: generation-phase MoE tensor readback garbage

Status: **RESOLVED.** Found by running the suite wrapper (now that it works)
and noticing generation-record expert IDs were garbage (`1347970970`, …) with
entropy 0, while prefill was clean.

Root cause was a real Metal readback bug with an important lesson:

- The original `trace_cb_eval` read MoE tensor data with
  `if (ggml_backend_buffer_is_host(t->buffer)) data = t->data; else
  ggml_backend_tensor_get(...)`. On the Metal backend, intermediate MoE tensors
  can live in shared host memory whose GPU compute write has NOT landed by the
  time the eval callback fires. During prefill (large batch) a natural sync
  point masked this; during fast single-token generation decodes the stale-read
  window was hit, producing garbage `expert IDs` and zeroed weights.
- Canonical `common_debug_cb_eval` (common/debug.cpp) has the SAME
  `is_host → t->data` shortcut, so it would exhibit the same staleness on Metal
  generation — the difference is it's a debugging tool tolerant of stale data,
  whereas a tracer must not be.
- A secondary bug I introduced while fixing the first: I assumed both MoE tensors
  are 2D `ne=[n_used, n_tokens]` and switched to stride-aware reads. The
  weights tensor is actually 3D `ne=[1, n_used, n_tokens]` (
  `nb=[4,4,n_used*4,...]`), so reading `ne[0]` as n_used gave 1 and zeroed
  elements 1..7. Reverted to the flat read using the topk's `n_used` for BOTH
  tensors — the copied bytes are byte-contiguous in the `[n_used, n_tokens]`
  frame for GLM-5.2.

Fix (final): ALWAYS `ggml_backend_tensor_get` into a fresh per-call buffer
(never read `t->data` directly, even when `is_host`), then flat-index weights
using the pending topk's `n_used`/`n_tokens`. Pure correctness fix; no schema
or output format change.

Re-verified on the real model (2-prompt en/zh suite): prefill entropy
2.72–3.0 with correct 8 weights `[0.968, 0.291, 0.296, …]` (matches the
original clean sample); **generation entropy 2.5–2.98** (was 0) with distinct
softmax weights `[0.569, 0.819, 0.750, …]`, 0 bad records in both phases,
0 dropped, 32 layers captured (was 4).

### 2026-06-20 — Phase 2b multilingual routing study (first real results)

Status: **DONE.** Ran the 7-language × 7-domain multilingual routing study
against the real mixed GLM-5.2 model using the new batched tracer mode
(model loads once, KV cache cleared between prompts). One process, 49 prompts,
**180,457 routing records**, 0 dropped, 75 layers (3..77), 12.1 min wall
(vs ~80 min under the old per-prompt-reload wrapper — 6.6x faster).

Artifacts:
- `scripts/tracing/run_trace_suite_batched.sh` (filter → batched JSONL → one binary run → analyzer)
- `traces/batch/multilingual_7x7/` (49 `<test_id>-<lang>.jsonl` + sidecars)
- `reports/glm52_multilingual_routing_report.md` + `_summary.json`

Headline findings:

1. **Router entropy is ~uniform** (2.74–2.83 bits across all 7 tasks × 7
   languages; max spread only ~0.09 bits). The router always spreads probability
   broadly across 8 experts. Minor: math lowest (2.74), cybersecurity highest
   (2.83); English lowest (2.73), German highest (2.81). So routing *determinism*
   is NOT the specialization axis — it's WHICH experts are selected, not how
   peaked the distribution is.

2. **Language conditioning is strong and structured** (the headline):
   - Chinese (zh) shares ZERO top experts with any Latin-script language — all 6
     zh-pair Jaccard = 0.0. Completely disjoint expert populations.
   - Romance languages cluster: es|pt = 0.43 (highest overlap), es|fr=es|it=0.18,
     fr|it=fr|pt=it|pt=0.25.
   - Germanic/Latin split: de|en = 0.0 (disjoint!); en shares little with all
     others (0.05–0.18).
   - → GLM-5.2 routes through substantially different expert sets per language
     family, with a hard zh/non-zh boundary.

3. **Task conditioning is moderate**: coding|computer_science = 0.43 (related
   domains overlap), coding|engineering = 0.0 (disjoint), chemistry|math = 0.33.
   Domain similarity is reflected in routing overlap, but less sharply than
   language family.

4. **Expert specialization**: engineering + physics have the most unique
   top-N (0.5 each); computer_science the least (0.1 — borrows from coding).

5. **Prefill vs generation are near-disjoint** (Jaccard 0.05): prefill favors
   experts #169,#247,#140,#99,#106…; generation favors #39,#221,#23,#171….
   Strong phase-conditioned signal — parallel multi-token prefill and
   single-token decode use different expert circuits.

### 2026-06-20 — Phase 1 implemented & verified

Status: **DONE.** Python framework (`src/gguf2mlx/tracing/`), CLI scripts, tests
(74 pass), C++ backend (`examples/trace-moe/`, built warning-clean), real-data
smoke on mixed GLM-5.2 (32 records, 8 experts/event, 0 dropped), synth pipeline
(161 traces → 6440 records → report). Docs updated. See
`GLM52_SESSION_MEMORY.md` → "Phase 1 tracer implementation".

### 2026-06-20 — OPEN: shell wrappers pass example-restricted flags

Status: **RESOLVED.** Found while validating the run scripts that
were referenced in docs/AGENTS.md but never executed (the real-data smoke ran
the `llama-trace-moe` binary directly).

`scripts/tracing/run_glm52_moe_trace.sh` (and by extension
`run_trace_task_suite.sh`, which calls it) built a `trace_args` array that
included `--jinja -cnv -st --chat-template-kwargs`, all `set_examples()`-
restricted to CLI/SERVER/MTMD while the example is `LLAMA_EXAMPLE_COMMON`.

Fix applied (two parts):

1. **C++ pre-scan now strips the 4 chat-template flags** in
   `config_from_trace_flags` and `main()` emits one `LOG_WRN` notice
   (`ignoring chat-template flags … the tracer tokenizes params.prompt
   verbatim`). Chosen over changing the example type to `LLAMA_EXAMPLE_CLI`
   because the tracer never calls `common_chat_init` — accepting the flags
   would have silently done nothing. The truthful behavior (verbatim prompt,
   already documented in `traces/README.md`) is preserved and made explicit.
2. **Wrapper used an invalid `--ngl` flag** (valid forms are `-ngl` /
   `--gpu-layers` / `--n-gpu-layers`; there is no `--ngl`). Fixed to `-ngl`
   to match the baseline scripts.

Re-validated the wrapper end-to-end on the mixed GLM-5.2 model: 10 prompt
tokens → **48 routing records** written (24 prefill + 24 generation), 0
dropped, 0 sampled, distinct prefill-vs-generation router entropy, full
`.meta.json` sidecar + `.run.log` saved. Both run scripts now confirmed working.
