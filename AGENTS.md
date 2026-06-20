# Project Agent Memory: gguf2mlx / GLM-5.2

Always read and respect this file when working in this repository.

## Canonical session record

Detailed GLM-5.2 implementation, quantization, and testing notes are saved in:

```text
GLM52_SESSION_MEMORY.md
```

If a future task touches GLM-5.2, GLM-DSA, llama.cpp quantization, or the mixed GGUF model, read that file first.

## Known-good custom GLM-5.2 model

Use this mixed-precision GGUF as the current baseline model:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/GLM-5.2-mixed-IQ2S-experts-IQ4NL-rest/GLM-5.2-mixed-00001-of-00009.gguf
```

Quantization policy:

```text
normal routed expert MLPs: IQ2_S
blk.78 MTP routed experts: IQ4_NL exception
all non-experts:           IQ4_NL/F32/Q6_K high precision
```

Verified size:

```text
232 GB / 2.64 BPW
```

Verified tensor mapping:

```text
225 normal routed expert tensors: IQ2_S
3 blk.78 MTP expert tensors:      IQ4_NL
non-expert tensors:               no IQ2
```

## Patched llama.cpp

Use the local patched llama.cpp build, not Homebrew `llama.cpp` v9200:

```text
/Users/spotted/projects/llama.cpp/build-metal/bin/llama-cli
/Users/spotted/projects/llama.cpp/build-metal/bin/llama-quantize
```

Local patch applied in:

```text
/Users/spotted/projects/llama.cpp/src/llama-quant.cpp
```

Patch reason: llama.cpp issue #24379, MTP quantization bug. The quantizer must use `n_layer_all`, not `n_layer()`, for FFN/MoE tensor counters so `blk.78` is valid.

Patch:

```diff
- qs.n_ffn_down = qs.n_ffn_gate = qs.n_ffn_up = (int)qs.model.hparams.n_layer();
+ qs.n_ffn_down = qs.n_ffn_gate = qs.n_ffn_up = (int)qs.model.hparams.n_layer_all;
```

## Baseline experiments

The following two experiments are the current baselines for further tests.

### Baseline 1: short coding task

Script:

```text
scripts/baselines/glm52_merge_sort_baseline.sh
```

Purpose:

- Load the mixed GLM-5.2 GGUF.
- Ask: `Write down a merge sort algo non recursive in Python`.
- Save output.
- Extract/sanity-test the generated implementation manually if needed.

Previously observed:

```text
Prompt:     ~31.5 tok/s
Generation: ~20.2 tok/s
Output: correct iterative merge sort, passed 6 Python sanity cases
```

### Baseline 2: ~20k-token long-context retrieval

Script:

```text
scripts/baselines/glm52_longctx_retrieval_baseline.sh
```

Prompt file:

```text
long_coding_task_20k_retrieval_prompt.md
```

Exact pre-template token count:

```text
18,745 tokens
```

Expected answer:

```text
sentinel: BLUE-FALCON-48217
function: repair_event_stream
recursion_allowed: no
```

Previously observed:

```text
Prompt:     76.9 tok/s
Generation: 11.4 tok/s
Wall time:  278.39s
Exit:       0
```

## Generation-mode lessons

- Prefer chat mode for GLM-5.2:

```text
--jinja -cnv -st
```

- Raw `-no-cnv` mode with the long coding prompt produced a huge loop of repeated `>` prompts and should not be used as a quality signal.
- The GLM chat template may still emit visible `[Start thinking] ... [End thinking]` even when passing:

```text
--chat-template-kwargs '{"enable_thinking":false,"reasoning_effort":null}'
```

This appears to be a chat-template / llama.cpp behavior, not clear evidence of quantization failure.

## Repro commands

Quantization reproduction scripts live outside this repo in:

```text
/Volumes/Data NVME/GLM-5.2-GGUF/build_llamacpp.sh
/Volumes/Data NVME/GLM-5.2-GGUF/quant_glm52_mixed.sh
/Volumes/Data NVME/GLM-5.2-GGUF/verify_glm52_mixed.py
```

Do not use the older Homebrew `llama-quantize` for GLM-5.2 work.

## REAP37 MLX experiment track

If a task mentions REAP, REAP37, pipenetwork/GLM-5.2-REAP37-MLX-4bit, or CerebrasResearch/reap, read:

```text
REAP37_EXPERIMENTS.md
```

The REAP37 model is a separate **prebuilt MLX** artifact, not the current GGUF baseline:

```text
/Volumes/Data NVME/GLM-5.2-REAP37-MLX-4bit
```

Scripts:

```text
scripts/reap37/download_reap37_mlx.sh
scripts/reap37/verify_reap37_mlx.sh
scripts/reap37/run_reap37_merge_sort_baseline.sh
scripts/reap37/run_reap37_longctx_retrieval_baseline.sh
```

Use these scripts for REAP37 tests so results are reproducible and do not overwrite the GGUF baseline outputs.

### REAP37 status warning

Current REAP37 MLX status:

- Raw downloaded model fails to load in stock `mlx-lm` because `mlx-lm` lacks GLM-DSA IndexShare support.
- `GLM-5.2-REAP37-MLX-4bit-indexer-compat` duplicates missing indexer tensors so stock `mlx-lm` loads, but quality is invalid beyond tiny prompts.
- Short merge-sort works, but both ~4.9k and ~18.7k retrieval tests produce gibberish.
- Do not use the compat folder as a trusted quality baseline. Treat it as a speed/loading experiment only.
- Proper next step is implementing IndexShare in `mlx_lm.models.glm_moe_dsa` or using a proper REAP GGUF if one becomes available.

## GLM-5.2 tracing / interpretability plan

If a task mentions tracing, debugging activations, expert routing, neurons, interpretability, scientific-document understanding, or coding-vs-science activation comparison, read:

```text
GLM52_TRACE_PLAN.md
```

Initial tracing scope should be MoE expert routing first, not full activation dumps. Preserve the known-good GGUF baseline and write trace artifacts under predictable `traces/` and `reports/` paths.

**Phase 1 (MoE expert routing tracer) is IMPLEMENTED.** See `GLM52_TRACE_PLAN.md` (top section) and `GLM52_SESSION_MEMORY.md` ("Phase 1 tracer implementation"). The framework lives in `src/gguf2mlx/tracing/` (schema, async writer, analyzer, comparator, synth), with C++ backend `llama-trace-moe` built in the patched llama.cpp tree at `~/projects/llama.cpp/build-metal/bin/llama-trace-moe`. Run scripts: `scripts/tracing/run_glm52_moe_trace.sh` (single prompt) and `scripts/tracing/run_trace_task_suite.sh` (multilingual smoke suite). Analyze: `scripts/tracing/analyze_moe_trace.py` / `compare_trace_reports.py`. Phases 2b/3/4/5 remain planned.

### GLM-5.2 trace smoke suite

Trace prompt suite lives in:

```text
prompts/tracing/glm52_trace_smoke_suite.json
prompts/tracing/glm52_trace_smoke_suite.expanded.jsonl
prompts/tracing/README.md
scripts/tracing/expand_smoke_suite.py
```

It contains 23 base tests translated across English, Italian, Chinese, Spanish, French, German, and Portuguese, for 161 expanded prompt records. Domains: coding, physics, math, engineering, computer science, chemistry, cybersecurity.
