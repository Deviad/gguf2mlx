"""End-to-end test: build a tiny synthetic glm-dsa GGUF and run convert().

This is the synthetic-fixture strategy from PLAN.md Issue 3.1: it exercises the
full pipeline (config + tokenizer + weight extraction + tensor mapping + sharding
+ index generation) without depending on any upstream GGUF that doesn't exist yet.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from gguf import GGUFWriter

from gguf2mlx import gguf2mlx as m


def _add_meta(w, key, val):
    if isinstance(val, bool):
        w.add_bool(key, val)
    elif isinstance(val, int):
        w.add_uint32(key, val)
    elif isinstance(val, float):
        w.add_float32(key, val)
    elif isinstance(val, str):
        w.add_string(key, val)


def _add_tensor(w, name, shape):
    """Add a small F32 tensor filled with deterministic data."""
    arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    w.add_tensor(name, arr, raw_dtype=None)


def build_tiny_glm_dsa_gguf(path: Path) -> None:
    """Write a tiny 2-transformer-layer + 1-MTP-block glm-dsa GGUF.

    Layer 0: dense MLP + MLA + indexer (Full layer)
    Layer 1: sparse MoE + MLA (Shared layer, no indexer)
    Layer 2: MTP/NextN block (sparse-like + shared_head.norm)
    """
    w = GGUFWriter(str(path), "glm-dsa")

    hidden, n_heads, kv_lora, q_lora = 16, 4, 8, 8
    n_exp = 3
    vocab = 32

    # --- architecture metadata ---
    meta = {
        "general.name": "GLM-5.2-tiny",
        "glm-dsa.block_count": 3,            # 2 transformer + 1 MTP
        "glm-dsa.embedding_length": hidden,
        "glm-dsa.attention.head_count": n_heads,
        "glm-dsa.attention.qk_nope_head_dim": 3,
        "glm-dsa.attention.qk_rope_head_dim": 1,
        "glm-dsa.attention.value_length": 3,
        "glm-dsa.attention.q_lora_rank": q_lora,
        "glm-dsa.attention.kv_lora_rank": kv_lora,
        "glm-dsa.expert_count": n_exp,
        "glm-dsa.expert_shared_count": 1,
        "glm-dsa.expert_used_count": 2,
        "glm-dsa.expert_feed_forward_length": 6,
        "glm-dsa.feed_forward_length": 24,
        "glm-dsa.first_k_dense_replace": 1,
        "glm-dsa.attention.index_head_dim": 4,
        "glm-dsa.attention.index_head_count": 2,
        "glm-dsa.attention.index_top_k": 8,
    }
    for k, v in meta.items():
        _add_meta(w, k, v)

    # --- tokenizer metadata ---
    tokens = [f"t{i}" for i in range(vocab)]
    w.add_string("tokenizer.ggml.model", "gpt2")
    w.add_array("tokenizer.ggml.tokens", tokens)
    w.add_array("tokenizer.ggml.token_type", [1] * vocab)
    w.add_uint32("tokenizer.ggml.bos_token_id", 0)
    w.add_uint32("tokenizer.ggml.eos_token_id", 1)
    w.add_uint32("general.file_type", 1)  # F16

    # --- root tensors ---
    _add_tensor(w, "token_embd.weight", (vocab, hidden))
    _add_tensor(w, "output_norm.weight", (hidden,))
    _add_tensor(w, "output.weight", (vocab, hidden))

    def add_mla(bid):
        _add_tensor(w, f"blk.{bid}.attn_q_a.weight", (q_lora, hidden))
        _add_tensor(w, f"blk.{bid}.attn_q_a_norm.weight", (q_lora,))
        _add_tensor(w, f"blk.{bid}.attn_q_b.weight", (n_heads * 4, q_lora))
        _add_tensor(w, f"blk.{bid}.attn_kv_a_mqa.weight", (kv_lora + 1, hidden))
        _add_tensor(w, f"blk.{bid}.attn_kv_a_norm.weight", (kv_lora,))
        _add_tensor(w, f"blk.{bid}.attn_kv_b.weight", (n_heads * 6, kv_lora))  # combined
        _add_tensor(w, f"blk.{bid}.attn_out.weight", (hidden, n_heads * 4))

    def add_norms(bid):
        _add_tensor(w, f"blk.{bid}.attn_norm.weight", (hidden,))
        _add_tensor(w, f"blk.{bid}.ffn_norm.weight", (hidden,))

    # --- layer 0: dense + MLA + indexer (Full) ---
    add_norms(0)
    add_mla(0)
    _add_tensor(w, "blk.0.ffn_gate.weight", (24, hidden))
    _add_tensor(w, "blk.0.ffn_up.weight", (24, hidden))
    _add_tensor(w, "blk.0.ffn_down.weight", (hidden, 24))
    _add_tensor(w, "blk.0.indexer.attn_q_b.weight", (2 * 4, q_lora))
    _add_tensor(w, "blk.0.indexer.attn_k.weight", (4, hidden))
    _add_tensor(w, "blk.0.indexer.k_norm.weight", (4,))
    _add_tensor(w, "blk.0.indexer.k_norm.bias", (4,))
    _add_tensor(w, "blk.0.indexer.proj.weight", (2, 2))

    # --- layer 1: sparse MoE + MLA (Shared, no indexer) ---
    add_norms(1)
    add_mla(1)
    _add_tensor(w, "blk.1.ffn_gate_exps.weight", (n_exp, 6, hidden))   # stacked
    _add_tensor(w, "blk.1.ffn_up_exps.weight", (n_exp, 6, hidden))
    _add_tensor(w, "blk.1.ffn_down_exps.weight", (n_exp, hidden, 6))
    _add_tensor(w, "blk.1.ffn_gate_shexp.weight", (6, hidden))
    _add_tensor(w, "blk.1.ffn_up_shexp.weight", (6, hidden))
    _add_tensor(w, "blk.1.ffn_down_shexp.weight", (hidden, 6))
    _add_tensor(w, "blk.1.ffn_gate_inp.weight", (n_exp, hidden))
    _add_tensor(w, "blk.1.exp_probs_b", (n_exp,))

    # --- layer 2: MTP/NextN block (sparse-like + shared_head.norm) ---
    add_norms(2)
    add_mla(2)
    _add_tensor(w, "blk.2.ffn_gate_exps.weight", (n_exp, 6, hidden))
    _add_tensor(w, "blk.2.ffn_up_exps.weight", (n_exp, 6, hidden))
    _add_tensor(w, "blk.2.ffn_down_exps.weight", (n_exp, hidden, 6))
    _add_tensor(w, "blk.2.ffn_gate_shexp.weight", (6, hidden))
    _add_tensor(w, "blk.2.ffn_up_shexp.weight", (6, hidden))
    _add_tensor(w, "blk.2.ffn_down_shexp.weight", (hidden, 6))
    _add_tensor(w, "blk.2.ffn_gate_inp.weight", (n_exp, hidden))
    _add_tensor(w, "blk.2.exp_probs_b", (n_exp,))
    _add_tensor(w, "blk.2.nextn_shared_head_norm.weight", (hidden,))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    gguf_path = tmp_path_factory.mktemp("gguf") / "glm52-tiny.gguf"
    out_dir = tmp_path_factory.mktemp("out")
    build_tiny_glm_dsa_gguf(gguf_path)
    ok = m.convert(str(gguf_path), str(out_dir), dtype="float32")
    assert ok, "convert() returned False"
    return out_dir


def test_e2e_config_json(converted):
    cfg = json.loads((converted / "config.json").read_text())
    assert cfg["model_type"] == "glm_moe_dsa"
    assert cfg["architectures"] == ["GlmMoeDsaForCausalLM"]
    assert cfg["num_hidden_layers"] == 2          # 3 blocks - 1 MTP
    assert cfg["num_nextn_predict_layers"] == 1
    assert cfg["q_lora_rank"] == 8
    assert cfg["kv_lora_rank"] == 8
    assert cfg["num_experts"] == 3
    assert cfg["topk_method"] == "noaux_tc"
    assert cfg["rope_interleave"] is True


def test_e2e_generation_config(converted):
    gen = json.loads((converted / "generation_config.json").read_text())
    assert gen["eos_token_id"] == [154820, 154827, 154829]


def test_e2e_tokenizer_files(converted):
    assert (converted / "tokenizer.json").exists()
    assert (converted / "tokenizer_config.json").exists()
    # Canonical GLM chat template fallback
    tmpl = (converted / "chat_template.jinja").read_text()
    assert "[gMASK]" in tmpl


def test_e2e_safetensors_index_present(converted):
    idx = json.loads((converted / "model.safetensors.index.json").read_text())
    weight_map = idx["weight_map"]
    assert "lm_head.weight" in weight_map
    assert "model.embed_tokens.weight" in weight_map
    assert "model.norm.weight" in weight_map


def test_e2e_mla_tensor_names(converted):
    idx = json.loads((converted / "model.safetensors.index.json").read_text())
    keys = set(idx["weight_map"])
    for hf in [
        "model.layers.0.self_attn.q_a_proj.weight",
        "model.layers.0.self_attn.q_a_layernorm.weight",
        "model.layers.0.self_attn.q_b_proj.weight",
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
        "model.layers.0.self_attn.kv_a_layernorm.weight",
        "model.layers.0.self_attn.kv_b_proj.weight",   # combined
        "model.layers.0.self_attn.o_proj.weight",
    ]:
        assert hf in keys, f"missing MLA tensor: {hf}"


def test_e2e_indexer_on_full_layer_only(converted):
    """IndexShare invariant: layer 0 (Full) has indexer tensors; layer 1 (Shared) has none."""
    idx = json.loads((converted / "model.safetensors.index.json").read_text())
    keys = set(idx["weight_map"])
    # Full layer 0 owns the indexer submodule
    assert "model.layers.0.self_attn.indexer.wq_b.weight" in keys
    assert "model.layers.0.self_attn.indexer.wk.weight" in keys
    assert "model.layers.0.self_attn.indexer.weights_proj.weight" in keys
    assert "model.layers.0.self_attn.indexer.k_norm.weight" in keys
    assert "model.layers.0.self_attn.indexer.k_norm.bias" in keys
    # Shared layer 1 must NOT have any indexer tensors
    shared_leak = [k for k in keys if "model.layers.1.self_attn.indexer." in k]
    assert shared_leak == [], f"Shared layer 1 leaked indexer tensors: {shared_leak}"
    # F-layer detection helper agrees
    assert m._detect_full_indexer_layers(list(keys)) == [0]


def test_e2e_per_expert_split(converted):
    """Stacked ffn_*_exps must be split into per-expert mlp.experts.{e}.* tensors."""
    idx = json.loads((converted / "model.safetensors.index.json").read_text())
    keys = set(idx["weight_map"])
    for e in range(3):
        assert f"model.layers.1.mlp.experts.{e}.gate_proj.weight" in keys
        assert f"model.layers.1.mlp.experts.{e}.up_proj.weight" in keys
        assert f"model.layers.1.mlp.experts.{e}.down_proj.weight" in keys
    # No stacked switch_mlp leakage for glm-dsa
    assert not [k for k in keys if "switch_mlp" in k]


def test_e2e_shared_experts_and_gate(converted):
    idx = json.loads((converted / "model.safetensors.index.json").read_text())
    keys = set(idx["weight_map"])
    for hf in [
        "model.layers.1.mlp.shared_experts.gate_proj.weight",
        "model.layers.1.mlp.shared_experts.up_proj.weight",
        "model.layers.1.mlp.shared_experts.down_proj.weight",
        "model.layers.1.mlp.gate.weight",
        "model.layers.1.mlp.gate.e_score_correction_bias",
    ]:
        assert hf in keys, f"missing: {hf}"


def test_e2e_dense_mlp_on_first_layer(converted):
    idx = json.loads((converted / "model.safetensors.index.json").read_text())
    keys = set(idx["weight_map"])
    for hf in [
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
        "model.layers.0.mlp.down_proj.weight",
    ]:
        assert hf in keys, f"missing dense MLP tensor: {hf}"


def test_e2e_nextn_shared_head_norm(converted):
    idx = json.loads((converted / "model.safetensors.index.json").read_text())
    keys = set(idx["weight_map"])
    assert "model.layers.2.shared_head.norm.weight" in keys


def test_e2e_no_raw_gguf_name_leakage(converted):
    idx = json.loads((converted / "model.safetensors.index.json").read_text())
    leaked = [k for k in idx["weight_map"] if k.startswith("blk.") or ".attn_q_a." in k
              or ".ffn_gate_exps" in k or ".indexer.attn_" in k]
    assert leaked == [], f"raw GGUF names leaked into output: {leaked[:5]}"
