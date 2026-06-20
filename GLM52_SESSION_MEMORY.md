# GLM-5.2 / GLM-DSA Session Memory

Date: 2026-06-20 CEST
Project folder: `/Volumes/Data NVME/gguf2mlx`

## High-level summary

We completed two related tracks:

1. **`gguf2mlx` implementation work**: added experimental GLM-5.2 / `glm-dsa` conversion support, plus MLA fixes that also improve DeepSeek-family conversion.
2. **llama.cpp quantization work**: created and tested a custom mixed-precision GLM-5.2 GGUF quantization from Unsloth's `UD-IQ4_NL` source:
   - high precision for attention, shared experts, routers, embeddings, output, norms
   - low precision for routed expert MLP weights

Final custom quantized model:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/GLM-5.2-mixed-IQ2S-experts-IQ4NL-rest/
```

First shard to load:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/GLM-5.2-mixed-IQ2S-experts-IQ4NL-rest/GLM-5.2-mixed-00001-of-00009.gguf
```

---

## `gguf2mlx` repository work

### Files changed / added

```text
PLAN.md
README.md
pyproject.toml
src/gguf2mlx/gguf2mlx.py
src/gguf2mlx/data/glm_dsa_chat_template.jinja
tests/test_glm_dsa.py
tests/test_glm_dsa_e2e.py
GLM52_SESSION_MEMORY.md
```

### Implemented GLM-5.2 support

Added experimental support for:

```text
GGUF arch:   glm-dsa
HF type:     glm_moe_dsa
HF class:    GlmMoeDsaForCausalLM
```

Key additions in `src/gguf2mlx/gguf2mlx.py`:

- Added `"glm-dsa": "glm_moe_dsa"` to `ARCH_MAP`.
- Added `_build_glm_dsa_config()` for GLM-5.2 config generation.
- Added MLA-aware tensor mapping through `_map_mla_tensor_name()` and arch dispatch in `_map_tensor_name()`.
- Added support for:
  - MLA projections
  - split and combined `kv_b_proj` handling
  - DSA/lightning indexer tensors
  - IndexShare full/shared layer detection
  - shared experts
  - routed experts
  - router correction bias / `e_score_correction_bias`
  - MTP/NextN block tensors
- Added `_read_mla_dims()` and `_reconstruct_kv_b()`.
- Added `_plan_tensor_emit()` to support 0/1/many output tensors per GGUF tensor.
- Added per-expert split for GLM-DSA stacked routed experts:
  - `ffn_gate_exps`
  - `ffn_up_exps`
  - `ffn_down_exps`
- Added deepseek2/deepseek3 split `k_b` + `v_b` reconstruction into HF `kv_b_proj` with per-head interleave.
- Added `_detect_full_indexer_layers()`.
- Added GLM-DSA chat-template fallback and `generation_config.json` creation.
- Added explicit package data for `data/*.jinja` in `pyproject.toml`.

### Tests

Created:

```text
tests/test_glm_dsa.py
tests/test_glm_dsa_e2e.py
```

Test coverage includes:

- GLM-DSA tensor-name mapping
- DeepSeek MLA regression mapping
- `kv_b_proj` reconstruction math
- routed expert per-expert split
- shared experts and router mappings
- IndexShare full-layer detection
- GLM-DSA config fields and defaults
- GLM chat-template fallback
- synthetic end-to-end GGUF conversion

Final test result:

```text
54 passed, 9 warnings
```

Ruff:

- New test files are lint-clean.
- Remaining source lint warnings are pre-existing legacy issues in `gguf2mlx.py`.

### Important caveat

`gguf2mlx` still **dequantizes GGUF to float16/float32 safetensors**. It does **not** produce MLX-native 2-bit quantized output. For runnable 2-bit GLM-5.2, llama.cpp GGUF is the right path.

---

## Live llama.cpp / Unsloth findings

Initial assumption that GLM-5.2 was blocked upstream was outdated.

Verified current llama.cpp master now contains:

```python
@ModelBase.register("GlmMoeDsaForCausalLM")
class GlmMoeDsaModel(DeepseekV2Model):
    model_arch = gguf.MODEL_ARCH.GLM_DSA
```

Verified Hugging Face has live GLM-5.2 GGUF repos, especially:

```text
unsloth/GLM-5.2-GGUF
```

Available quant families include:

```text
BF16
Q8_0
UD-IQ1_M
UD-IQ1_S
UD-IQ2_M
UD-IQ2_XXS
UD-IQ3_S
UD-IQ3_XXS
UD-IQ4_NL
UD-IQ4_XS
UD-Q2_K_XL
UD-Q3_K_M
UD-Q4_K_M
UD-Q4_K_S
UD-Q5_K_M
UD-Q6_K
...
```

---

## Existing source GGUF used

User had a complete Unsloth 4-bit source model at:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/UD-IQ4_NL/
```

It contains 9 shards:

```text
GLM-5.2-UD-IQ4_NL-00001-of-00009.gguf
...
GLM-5.2-UD-IQ4_NL-00009-of-00009.gguf
```

Size:

```text
347 GB
```

Verified metadata:

```text
arch:        glm-dsa
block_count: 79
```

Verified routed expert tensor names in the real GGUF:

```text
blk.N.ffn_down_exps.weight
blk.N.ffn_gate_exps.weight
blk.N.ffn_up_exps.weight
```

Counts:

```text
228 routed expert tensors = 76 MoE/MTP layers × 3 tensors
```

The three fragments are collision-free:

```text
ffn_down_exps
ffn_gate_exps
ffn_up_exps
```

They do **not** collide with:

```text
ffn_*_shexp       # shared experts
ffn_gate_inp      # router
ffn_gate/up/down  # dense MLP
```

---

## Custom mixed quantization

### Target policy

Final agreed policy:

```text
High precision: attention, shared experts, router, embeddings, output, norms
Low precision:  bulk routed expert MLP weights
```

Implemented as:

```text
Base/default type: IQ4_NL
Routed experts:   IQ2_S
MTP blk.78 routed experts: IQ4_NL exception
```

Why blk.78 exception:

- blk.78 is the MTP/NextN block.
- Unsloth's imatrix does not contain blk.78 expert entries.
- llama.cpp refuses IQ2_S without an imatrix because output would be garbage.
- Therefore blk.78 routed expert tensors stay at IQ4_NL.
- This affects only 3 tensors out of 228 routed expert tensors.

### imatrix

Downloaded Unsloth's imatrix from:

```text
https://huggingface.co/unsloth/GLM-5.2-GGUF/resolve/main/imatrix_unsloth.gguf_file
```

Saved locally as:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/imatrix_unsloth.gguf
```

Verified:

```text
2004 imatrix tensors = 1002 entries × 2
covers normal routed expert tensors and non-expert tensors
missing blk.78 expert entries
```

### llama.cpp build and patch

Homebrew `llama.cpp` was installed as v9200, but it predates GLM-5.2 / `glm-dsa` support.

Built fresh llama.cpp from master at:

```text
~/projects/llama.cpp
```

Build directory:

```text
~/projects/llama.cpp/build-metal
```

Built tools:

```text
llama-quantize
llama-cli
llama-gguf-split
```

Patched local llama.cpp for known MTP quantization bug, matching llama.cpp issue #24379:

File:

```text
~/projects/llama.cpp/src/llama-quant.cpp
```

Patch:

```diff
- qs.n_ffn_down = qs.n_ffn_gate = qs.n_ffn_up = (int)qs.model.hparams.n_layer();
+ qs.n_ffn_down = qs.n_ffn_gate = qs.n_ffn_up = (int)qs.model.hparams.n_layer_all;
```

Reason:

- Quantizer used `n_layer()` = 78 as the valid MoE layer bound.
- GLM-5.2 has MTP block at `blk.78`.
- `n_layer_all` includes the MTP/NextN block.

### Scripts created

In:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/
```

Created:

```text
build_llamacpp.sh
quant_glm52_mixed.sh
glm52_tensor_types.txt
verify_glm52_mixed.py
quant_run.log
```

Current tensor rule file:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/glm52_tensor_types.txt
```

Contents:

```text
blk\.78\.ffn_down_exps=IQ4_NL
blk\.78\.ffn_gate_exps=IQ4_NL
blk\.78\.ffn_up_exps=IQ4_NL
ffn_gate_exps=IQ2_S
ffn_up_exps=IQ2_S
ffn_down_exps=IQ2_S
```

Important llama.cpp behavior:

- `--tensor-type-file` uses regex matching.
- First matching rule wins.
- Therefore blk.78 exceptions must appear before generic expert rules.

### Successful quantization run

Command script:

```bash
cd "/Volumes/Data NVME/GLM-5.2-GGUF"
./quant_glm52_mixed.sh
```

Output directory:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/GLM-5.2-mixed-IQ2S-experts-IQ4NL-rest/
```

Final output shards:

```text
GLM-5.2-mixed-00001-of-00009.gguf  9.0M
GLM-5.2-mixed-00002-of-00009.gguf  30G
GLM-5.2-mixed-00003-of-00009.gguf  31G
GLM-5.2-mixed-00004-of-00009.gguf  31G
GLM-5.2-mixed-00005-of-00009.gguf  31G
GLM-5.2-mixed-00006-of-00009.gguf  31G
GLM-5.2-mixed-00007-of-00009.gguf  31G
GLM-5.2-mixed-00008-of-00009.gguf  31G
GLM-5.2-mixed-00009-of-00009.gguf  16G
```

Final size:

```text
232 GB
```

Quantization log summary:

```text
source model size: 355388.74 MiB, 3.95 BPW
quant size:        237634.13 MiB, 2.64 BPW
wall time:         53m32s
```

### Verification

Verifier:

```bash
uv run --with gguf python "/Volumes/Data NVME/GLM-5.2-GGUF/verify_glm52_mixed.py" \
  "/Volumes/Data NVME/GLM-5.2-GGUF/GLM-5.2-mixed-IQ2S-experts-IQ4NL-rest"/*.gguf
```

Result:

```text
Total tensors scanned: 1809

Expert tensors:
  225  IQ2_S

MTP blk.78 expert tensors:
    3  IQ4_NL

Other tensors:
  950  IQ4_NL
  630  F32
    1  Q6_K

✓ Mapping verified: normal routed experts are 2-bit; blk.78 MTP experts are IQ4_NL; non-experts are not IQ2.
```

---

## Inference test

Built `llama-cli` from patched fresh llama.cpp.

Tested model with prompt:

```text
Write down a merge sort algo non recursive in Python
```

Command used the mixed model:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/GLM-5.2-mixed-IQ2S-experts-IQ4NL-rest/GLM-5.2-mixed-00001-of-00009.gguf
```

Observed performance with `ctx-size 4096`, full Metal offload:

```text
Prompt:     ~31.5 tok/s
Generation: ~20.2 tok/s
```

The model produced a correct iterative merge-sort implementation. We sanity-tested the generated function against Python `sorted()` on 6 cases:

```text
generated merge_sort passes 6 test cases
```

Note:

- The model still emitted visible `[Start thinking] ... [End thinking]` even with `enable_thinking=false` passed through chat-template kwargs.
- It still produced the final correct code afterward.
- This looks like a llama.cpp/chat-template behavior issue, not a quantization issue.

Output logs:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/test_merge_sort_output.txt
/Volumes/Data NVME/GLM-5.2-GGUF/test_merge_sort_output_no_thinking.txt
/Volumes/Data NVME/GLM-5.2-GGUF/test_merge_sort_output_long.txt
```

---

## Reproduction checklist

To reproduce the custom quantization:

```bash
cd "/Volumes/Data NVME/GLM-5.2-GGUF"
./build_llamacpp.sh
./quant_glm52_mixed.sh
uv run --with gguf python verify_glm52_mixed.py \
  "GLM-5.2-mixed-IQ2S-experts-IQ4NL-rest"/*.gguf
```

If rebuilding llama.cpp from scratch, remember to apply/keep the local MTP patch in:

```text
~/projects/llama.cpp/src/llama-quant.cpp
```

Otherwise quantization can fail on blk.78 with:

```text
Bad layer 78 for tensor blk.78.ffn_down_shexp.weight. Must be in [0, 78)
```

If using IQ2_* types, `--imatrix` is required. Without it, llama.cpp errors with:

```text
this quantization requires an importance matrix
```

---

## Current known-good artifacts

```text
# custom mixed model
/Volumes/Data NVME/GLM-5.2-GGUF/GLM-5.2-mixed-IQ2S-experts-IQ4NL-rest/

# first shard to load
/Volumes/Data NVME/GLM-5.2-GGUF/GLM-5.2-mixed-IQ2S-experts-IQ4NL-rest/GLM-5.2-mixed-00001-of-00009.gguf

# source model
/Volumes/Data NVME/GLM-5.2-GGUF/UD-IQ4_NL/

# imatrix
/Volumes/Data NVME/GLM-5.2-GGUF/imatrix_unsloth.gguf

# patched llama.cpp
/Users/spotted/projects/llama.cpp
```

---

## Baseline experiment scripts saved in project

Created project-local agent memory:

```text
AGENTS.md
```

Future agents should read `AGENTS.md` and `GLM52_SESSION_MEMORY.md` before GLM-5.2 work.

Created executable baseline scripts:

```text
scripts/baselines/glm52_merge_sort_baseline.sh
scripts/baselines/glm52_longctx_retrieval_baseline.sh
```

### Baseline script 1: merge sort short coding task

Run:

```bash
cd "/Volumes/Data NVME/gguf2mlx"
./scripts/baselines/glm52_merge_sort_baseline.sh
```

Default output:

```text
glm52_baseline_merge_sort_output.txt
```

Uses:

```text
ctx-size: 4096
predict:  1400
mode:     --jinja -cnv -st
prompt:   Write down a merge sort algo non recursive in Python...
```

Previously successful: generated correct iterative merge sort; manually sanity-tested against Python `sorted()` on 6 cases.

### Baseline script 2: ~20k-token long-context retrieval

Run:

```bash
cd "/Volumes/Data NVME/gguf2mlx"
./scripts/baselines/glm52_longctx_retrieval_baseline.sh
```

Default prompt:

```text
long_coding_task_20k_retrieval_prompt.md
```

Default output:

```text
glm52_baseline_longctx_retrieval_output.txt
```

Uses:

```text
ctx-size: 32768
predict:  700
mode:     --jinja -cnv -st
temp:     0.0
```

Expected answer:

```text
sentinel: BLUE-FALCON-48217
function: repair_event_stream
recursion_allowed: no
```

Previously successful with exact pre-template token count:

```text
18,745 tokens
```

Observed performance:

```text
Prompt:     76.9 tok/s
Generation: 11.4 tok/s
Wall time:  278.39s
Exit:       0
```

### Script override knobs

Both baseline scripts accept environment overrides:

```bash
MODEL=/path/to/model.gguf \
CLI=/path/to/llama-cli \
OUT=/path/to/output.txt \
./scripts/baselines/glm52_longctx_retrieval_baseline.sh
```

The long-context script also accepts:

```bash
PROMPT_FILE=/path/to/prompt.md \
TOK=/path/to/llama-tokenize \
./scripts/baselines/glm52_longctx_retrieval_baseline.sh
```

---

## REAP37 MLX experiment track added

Created separate REAP37 notes:

```text
REAP37_EXPERIMENTS.md
```

Target model:

```text
pipenetwork/GLM-5.2-REAP37-MLX-4bit
```

Target local folder:

```text
/Volumes/Data NVME/GLM-5.2-REAP37-MLX-4bit
```

Important facts:

```text
model_type:       glm_moe_dsa
n_routed_experts: 160
quantization:     4-bit affine, group_size 64
params:           ~472B
advertised size:  265 GB
library:          mlx
```

Created scripts:

```text
scripts/reap37/download_reap37_mlx.sh
scripts/reap37/verify_reap37_mlx.sh
scripts/reap37/run_reap37_merge_sort_baseline.sh
scripts/reap37/run_reap37_longctx_retrieval_baseline.sh
```

Purpose:

- Download REAP37 MLX into a separate folder.
- Run the same two baselines as the GGUF model.
- Compare speed and quality without overwriting current artifacts.

---

## GLM-5.2 tracing plan added

Created:

```text
GLM52_TRACE_PLAN.md
```

**Phase 1 is now implemented (not just planned).** See the "Phase 1 — Implemented"
section at the top of `GLM52_TRACE_PLAN.md` and the new "Phase 1 tracer
implementation" section below for the full artifact list and verification.

Purpose:

- Plan a GLM-5.2 debugging/interpretability tracer.
- Start with MoE expert routing traces for coding vs scientific reading vs explanation tasks.
- Add DSA long-context retrieval traces and bounded neuron activation summaries later.
- Includes user stories and acceptance criteria.

Key principle: trace MoE expert IDs/weights first; avoid full activation dumps by default.

### Trace logging performance decision

For GLM-5.2 tracing, trace JSONL writing should run on a separate writer thread. The inference/eval thread should enqueue compact trace records only and must not perform file I/O directly. Use a bounded queue with configurable backpressure:

```text
block  = exact trace, may slow inference
drop   = preserve speed, count dropped records
sample = adaptive sampling under pressure; preferred default
```

Caveat: async file writing does not remove GPU/Metal tensor readback synchronization cost, so Phase 1 should trace compact tensors only (`ffn_moe_topk`, `ffn_moe_weights`) and support token/layer sampling.

### Multilingual tracing requirement

Tracing should also support language-conditioned analysis for the user's main languages:

```text
English, Italian, Chinese, Spanish, French, German, Portuguese
```

Do not assume the model has explicit language-specific tensors. Instead, compare MoE routing / activation patterns across semantically parallel prompts translated into each language. Trace metadata should include:

```text
language: en | it | zh | es | fr | de | pt
script: Latin | Han | mixed
prompt_family: coding | science-reading | explanation | translation | summarization
```

Analyzer should report top experts by language, language-vs-task overlap, router entropy per language, tokenization statistics, and code-switching behavior such as `en+it` or `en+zh`.

### Multilingual trace smoke suite created

Created a multilingual smoke-test suite for tracing:

```text
prompts/tracing/glm52_trace_smoke_suite.json
prompts/tracing/glm52_trace_smoke_suite.expanded.jsonl
prompts/tracing/README.md
scripts/tracing/expand_smoke_suite.py
```

Counts:

```text
23 base tests
7 languages: en, it, zh, es, fr, de, pt
161 expanded prompt records
```

Domain distribution:

```text
coding:            4 base / 28 expanded
physics:           4 base / 28 expanded
math:              3 base / 21 expanded
engineering:       3 base / 21 expanded
computer_science:  3 base / 21 expanded
chemistry:         3 base / 21 expanded
cybersecurity:     3 base / 21 expanded
```

Use `scripts/tracing/expand_smoke_suite.py` to regenerate or filter the expanded JSONL by language/domain.

### Trace smoke thinking-budget decision

For the multilingual trace smoke suite, default to disabled/minimal thinking and bounded output tokens. This is acceptable because the smoke suite's primary purpose is comparing routing/activation patterns by language/domain, not maximum reasoning quality.

Use a separate smaller reasoning-quality subset with thinking enabled for hard math, physics, chemistry, coding, and science explanation prompts. Record thinking mode, reasoning effort, and max output tokens in trace metadata.

### Cybersecurity trace domain added

Updated the GLM-5.2 trace plan and multilingual smoke suite to include defensive cybersecurity. Added 3 base cybersecurity prompts translated across all 7 languages, increasing the suite to:

```text
23 base tests
161 expanded prompt records
```

Cybersecurity tasks are defensive/safety-oriented:

```text
cybersecurity_01_phishing_triage
cybersecurity_02_log_triage
cybersecurity_03_threat_modeling
```

The domain should be analyzed as `cybersecurity`, with task types such as defensive triage, defensive log analysis, and defensive design review.

## Phase 1 tracer implementation

Implemented the Phase 1 MoE expert-routing tracer referenced by
`GLM52_TRACE_PLAN.md`. The "done" items in this file (mixed GGUF, baselines,
REAP37, multilingual smoke suite) were all verified present and working first;
the tracer was the single genuine unimplemented piece the plan pointed at.

### Python framework (this repo)

```text
src/gguf2mlx/tracing/__init__.py
src/gguf2mlx/tracing/schema.py        # MoeRoutingRecord, RunMetadata, schema v1
src/gguf2mlx/tracing/writer.py        # bounded async JSONL writer + backpressure
src/gguf2mlx/tracing/analyze.py       # JSONL -> markdown report + summary JSON
src/gguf2mlx/tracing/compare.py       # side-by-side model/run comparison
src/gguf2mlx/tracing/synth.py         # deterministic synthetic trace generator
scripts/tracing/analyze_moe_trace.py
scripts/tracing/compare_trace_reports.py
scripts/tracing/make_synth_trace.py
scripts/tracing/run_glm52_moe_trace.sh        # single-prompt live traced run
scripts/tracing/run_trace_task_suite.sh       # multilingual smoke-suite traced run
traces/README.md
tests/test_tracing_schema_writer.py
tests/test_tracing_analyze.py
```

### C++ backend (patched llama.cpp tree)

```text
/Users/spotted/projects/llama.cpp/examples/trace-moe/trace-moe.cpp
/Users/spotted/projects/llama.cpp/examples/trace-moe/CMakeLists.txt
# registered in examples/CMakeLists.txt after eval-callback
# built: /Users/spotted/projects/llama.cpp/build-metal/bin/llama-trace-moe
```

The backend hooks the ggml backend eval callback (`cb_eval`), filters by tensor
name (`ffn_moe_topk-N` / `ffn_moe_weights-N` — the names llama.cpp's
`graph_get_cb` formats as `name-<layer>`), pairs them per `(token, layer)`,
reads host data via `ggml_backend_tensor_get`, and pushes compact JSONL records
to a bounded queue drained by a writer thread. `--trace-*` flags are pre-scanned
off argv before `common_params_parse` sees the standard llama-cli flags.

### Verification

- `python -m pytest -q` -> `74 passed, 9 warnings` (54 existing + 20 new tracing).
- End-to-end synth pipeline: 161 synthetic traces -> 6440 records -> analyzer
  report across 7 tasks / 7 languages, plus baseline-vs-reap37 comparison with
  the INVALID caveat firing.
- Real-data smoke on the mixed GLM-5.2 model (`-ngl 999`, prompt "Write a
  non-recursive merge sort in Python."):
  - prompt tokens = 10
  - 32 routing records written (trace_max_tokens=32 cap respected), 0 dropped,
    0 sampled, 83.51s wall
  - real expert routing: 8 experts/event, softmax weights + router entropy
  - complete `.meta.json` sidecar
  - analyzer produced a report from the real trace

### Known Phase 1 limitations

- No stable public llama.cpp API to read `n_expert_total`; that field is omitted
  (the `n_expert_used` per-event count IS captured: real GLM-5.2 = 8).
- Tracer tokenizes `params.prompt` verbatim (mirrors `examples/eval-callback`);
  it does not apply the chat template. For `--jinja -cnv` parity with
  `llama-cli`, pass a pre-templated prompt or rely on the run scripts.
- DSA long-context retrieval (Phase 3) and activation summaries (Phase 4) are
  NOT implemented; the analyzer reports this explicitly rather than silently
  omitting it.

## Phase 1 tracer — real-data readback bugs (resolved)

Two real bugs surfaced and were fixed while validating the run scripts against
the live mixed GLM-5.2 model. Recording here so future trace work doesn't
re-discover them.

### Bug 1: generation-phase stale readback (the important one)

The original `trace_cb_eval` read MoE tensor data with
`if (ggml_backend_buffer_is_host(t->buffer)) data = t->data; else ggml_backend_tensor_get(...)`.

On the Metal backend this is WRONG for intermediate tensors: `is_host` can be
true for shared host memory whose GPU compute write has not landed by the time
the eval callback fires. Prefill (large batch) has a natural sync point that
masked this; fast single-token generation decodes hit the stale window,
producing garbage expert IDs (e.g. `1347970970`) and zeroed weights (entropy 0).

Note: canonical `common_debug_cb_eval` (common/debug.cpp) has the identical
`is_host → t->data` shortcut, so it would show the same staleness on Metal
generation. The difference is it's a debugging tool tolerant of stale data;
a tracer must not be.

`Fix: ALWAYS ggml_backend_tensor_get into a fresh per-call buffer — never read
t->data directly, even when is_host is true.`

### Bug 2: weights tensor is 3D, not 2D

While fixing bug 1 I over-corrected by assuming both MoE tensors are 2D
`ne=[n_used, n_tokens]` and switched to stride-aware reads. The weights tensor
is actually `ne=[1, n_used, n_tokens]` with `nb=[4, 4, n_used*4, ...]` (a
degenerate dim0). Reading `ne[0]` as n_used gave 1, zeroing elements 1..7.

`Fix: keep the flat element read (idx = k + tok*n_used) using the pending
topk's n_used for BOTH tensors. The copied bytes are byte-contiguous in the
[n_used, n_tokens] frame for GLM-5.2 because the degenerate dim0 collapses
with dim1.`

### Verified result

2-prompt en/zh suite against the real model, after both fixes:
- prefill: 64 records, 0 bad, entropy 2.72–3.0, weights `[0.968, 0.291, 0.296, …]`
  (matches the original clean sample exactly).
- generation: 64 records, 0 bad (was 15+ garbage), entropy 2.5–2.98 (was 0),
  weights `[0.569, 0.819, 0.750, …]` — distinct softmax, all 8 present.
- 0 dropped, 0 sampled, 32 layers captured (was 4 before the readback fix).
