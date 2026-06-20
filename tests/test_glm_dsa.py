"""Unit tests for GLM-5.2 (glm-dsa) conversion and the MLA tensor-family fix.

These tests run without any real GGUF: they exercise the pure-Python mapping /
config / transform helpers directly, and use a stub reader for config building.
Covers PLAN.md Issues 2.1–2.9 and the regression fix for deepseek MLA.
"""
import numpy as np
import pytest

from gguf2mlx import gguf2mlx as m


# ---------------------------------------------------------------------------
# Minimal GGUFReader stub: only get_field() is used by the metadata helpers.
# ---------------------------------------------------------------------------

class _StubField:
    def __init__(self, val):
        self._val = val

    def contents(self):
        return self._val


class StubReader:
    """Just enough of GGUFReader for build_config / get_metadata_* to work."""

    def __init__(self, meta: dict):
        self._meta = meta

    def get_field(self, key):
        return _StubField(self._meta[key]) if key in self._meta else None


# ===========================================================================
# Issue 2.1 + 2.6: MLA / indexer tensor name mapping (glm-dsa)
# ===========================================================================

@pytest.mark.parametrize("gguf_name,expected", [
    # root
    ("token_embd.weight", "model.embed_tokens.weight"),
    ("output.weight", "lm_head.weight"),
    ("output_norm.weight", "model.norm.weight"),
    # MLA projections (combined kv_b form)
    ("blk.5.attn_q_a.weight", "model.layers.5.self_attn.q_a_proj.weight"),
    ("blk.5.attn_q_a_norm.weight", "model.layers.5.self_attn.q_a_layernorm.weight"),
    ("blk.5.attn_q_b.weight", "model.layers.5.self_attn.q_b_proj.weight"),
    ("blk.5.attn_kv_a_mqa.weight", "model.layers.5.self_attn.kv_a_proj_with_mqa.weight"),
    ("blk.5.attn_kv_a_norm.weight", "model.layers.5.self_attn.kv_a_layernorm.weight"),
    ("blk.5.attn_kv_b.weight", "model.layers.5.self_attn.kv_b_proj.weight"),
    ("blk.5.attn_out.weight", "model.layers.5.self_attn.o_proj.weight"),
    # DSA lightning indexer submodule
    ("blk.5.indexer.attn_q_b.weight", "model.layers.5.self_attn.indexer.wq_b.weight"),
    ("blk.5.indexer.attn_k.weight", "model.layers.5.self_attn.indexer.wk.weight"),
    ("blk.5.indexer.proj.weight", "model.layers.5.self_attn.indexer.weights_proj.weight"),
    ("blk.5.indexer.k_norm.weight", "model.layers.5.self_attn.indexer.k_norm.weight"),
    ("blk.5.indexer.k_norm.bias", "model.layers.5.self_attn.indexer.k_norm.bias"),
    # shared experts
    ("blk.5.ffn_gate_shexp.weight", "model.layers.5.mlp.shared_experts.gate_proj.weight"),
    ("blk.5.ffn_up_shexp.weight", "model.layers.5.mlp.shared_experts.up_proj.weight"),
    ("blk.5.ffn_down_shexp.weight", "model.layers.5.mlp.shared_experts.down_proj.weight"),
    # noaux_tc gate correction bias
    ("blk.5.exp_probs_b", "model.layers.5.mlp.gate.e_score_correction_bias"),
    # NextN / MTP shared head norm
    ("blk.78.nextn_shared_head_norm.weight", "model.layers.78.shared_head.norm.weight"),
])
def test_map_mla_glm_dsa(gguf_name, expected):
    assert m._map_tensor_name(gguf_name, "glm-dsa") == expected


def test_map_mla_falls_through_to_llama_for_shared_concepts():
    # Norms, dense FFN, and the router gate are owned by the llama mapper.
    assert m._map_tensor_name("blk.5.attn_norm.weight", "glm-dsa") == \
        "model.layers.5.input_layernorm.weight"
    assert m._map_tensor_name("blk.5.ffn_norm.weight", "glm-dsa") == \
        "model.layers.5.post_attention_layernorm.weight"
    assert m._map_tensor_name("blk.5.ffn_gate.weight", "glm-dsa") == \
        "model.layers.5.mlp.gate_proj.weight"
    assert m._map_tensor_name("blk.5.ffn_gate_inp.weight", "glm-dsa") == \
        "model.layers.5.mlp.gate.weight"


# ===========================================================================
# Issue 2.1 regression: deepseek MLA used to leak through unmapped
# ===========================================================================

def test_deepseek_mla_no_longer_leaks():
    # Before the arch-dispatch refactor these returned the raw gguf name.
    assert m._map_tensor_name("blk.0.attn_q_a.weight", "deepseek2") == \
        "model.layers.0.self_attn.q_a_proj.weight"
    assert m._map_tensor_name("blk.0.attn_kv_a_mqa.weight", "deepseek3") == \
        "model.layers.0.self_attn.kv_a_proj_with_mqa.weight"
    assert m._map_tensor_name("blk.0.attn_q_a_norm.weight", "deepseek3") == \
        "model.layers.0.self_attn.q_a_layernorm.weight"


# ===========================================================================
# Issue 2.2: kv_b reconstruction (split k_b/v_b -> combined kv_b_proj)
# ===========================================================================

def test_reconstruct_kv_b_per_head_interleave():
    n_heads, dk_nope, dv, kv_lora = 2, 3, 2, 4
    k_b = np.arange(n_heads * dk_nope * kv_lora, dtype=np.float32).reshape(
        n_heads * dk_nope, kv_lora)
    v_b = (np.arange(n_heads * dv * kv_lora, dtype=np.float32) + 1000).reshape(
        n_heads * dv, kv_lora)
    out = m._reconstruct_kv_b(k_b, v_b, n_heads, dk_nope, dv)
    assert out.shape == (n_heads * (dk_nope + dv), kv_lora)  # (10, 4)
    # head0: rows [0:3] = k_b[0:3], rows [3:5] = v_b[0:2]
    assert np.allclose(out[0:3], k_b[0:3])
    assert np.allclose(out[3:5], v_b[0:2])
    # head1: rows [5:8] = k_b[3:6], rows [8:10] = v_b[2:4]
    assert np.allclose(out[5:8], k_b[3:6])
    assert np.allclose(out[8:10], v_b[2:4])


def test_reconstruct_kv_b_rejects_bad_ndim():
    with pytest.raises(ValueError):
        m._reconstruct_kv_b(np.zeros((2, 3, 4)), np.zeros((2, 4)), 2, 3, 2)


def test_reconstruct_kv_b_rejects_kv_lora_mismatch():
    with pytest.raises(ValueError):
        m._reconstruct_kv_b(np.zeros((6, 4)), np.zeros((4, 5)), 2, 3, 2)


def test_plan_emit_kv_b_buffers_until_pair():
    dims = {"num_heads": 2, "qk_nope_head_dim": 3, "v_head_dim": 2}
    pending = {}
    k_b = np.ones((6, 4), dtype=np.float32)
    v_b = np.zeros((4, 4), dtype=np.float32)

    out1 = m._plan_tensor_emit("blk.1.attn_k_b.weight", k_b, "deepseek2", dims, pending)
    assert out1 == []                       # buffered
    assert "1" in pending and "k" in pending["1"]

    out2 = m._plan_tensor_emit("blk.1.attn_v_b.weight", v_b, "deepseek2", dims, pending)
    assert len(out2) == 1
    hf, arr = out2[0]
    assert hf == "model.layers.1.self_attn.kv_b_proj.weight"
    assert arr.shape == (10, 4)
    assert pending == {}                     # cleared after emit


def test_plan_emit_combined_kv_b_is_plain_rename():
    # glm-dsa primary form: combined attn_kv_b -> direct rename, no buffering.
    dims = {"num_heads": 2, "qk_nope_head_dim": 3, "v_head_dim": 2}
    arr = np.ones((10, 4), dtype=np.float32)
    out = m._plan_tensor_emit("blk.1.attn_kv_b.weight", arr, "glm-dsa", dims, {})
    assert out == [("model.layers.1.self_attn.kv_b_proj.weight", arr)]


# ===========================================================================
# Issue 2.3: glm-dsa per-expert split (stacked ffn_*_exps -> experts.{e}.*)
# ===========================================================================

def test_plan_emit_expert_split_glm_dsa():
    dims = {"num_heads": 2, "qk_nope_head_dim": 3, "v_head_dim": 2}
    arr = np.arange(3 * 5 * 7, dtype=np.float32).reshape(3, 5, 7)  # [n_exp, out, in]
    for kind in ("gate", "up", "down"):
        out = m._plan_tensor_emit(f"blk.4.ffn_{kind}_exps.weight", arr, "glm-dsa", dims, {})
        assert len(out) == 3
        for e in range(3):
            hf, a = out[e]
            assert hf == f"model.layers.4.mlp.experts.{e}.{kind}_proj.weight"
            assert a.shape == (5, 7)
            assert np.allclose(a, arr[e])


def test_plan_emit_expert_split_skips_deepseek():
    # deepseek keeps the mlx-lm stacked switch_mlp layout (existing behavior).
    dims = {"num_heads": 2, "qk_nope_head_dim": 3, "v_head_dim": 2}
    arr = np.arange(3 * 5 * 7, dtype=np.float32).reshape(3, 5, 7)
    out = m._plan_tensor_emit("blk.4.ffn_gate_exps.weight", arr, "deepseek2", dims, {})
    assert len(out) == 1
    assert "switch_mlp" in out[0][0]


def test_plan_emit_default_rename():
    dims = {"num_heads": 2, "qk_nope_head_dim": 3, "v_head_dim": 2}
    arr = np.ones((4, 4), dtype=np.float32)
    out = m._plan_tensor_emit("blk.2.attn_out.weight", arr, "glm-dsa", dims, {})
    assert out == [("model.layers.2.self_attn.o_proj.weight", arr)]


# ===========================================================================
# Issue 2.7: IndexShare Full-layer detection
# ===========================================================================

def test_detect_full_indexer_layers():
    keys = [
        "model.layers.0.self_attn.indexer.wq_b.weight",          # Full
        "model.layers.0.self_attn.indexer.wk.weight",
        "model.layers.1.self_attn.q_a_proj.weight",              # Shared (no indexer)
        "model.layers.4.self_attn.indexer.weights_proj.weight",  # Full
        "model.layers.5.self_attn.o_proj.weight",                # Shared
        "model.norm.weight",
    ]
    assert m._detect_full_indexer_layers(keys) == [0, 4]


def test_detect_full_indexer_layers_empty():
    assert m._detect_full_indexer_layers(["model.norm.weight"]) == []


# ===========================================================================
# Issue 2.9: build_config for glm-dsa (MLA + MoE + DSA + MTP)
# ===========================================================================

def _glm_meta():
    return {
        "general.architecture": "glm-dsa",
        "general.name": "GLM-5.2-test",
        "glm-dsa.block_count": 4,                 # 3 transformer + 1 MTP
        "glm-dsa.embedding_length": 64,
        "glm-dsa.attention.head_count": 8,
        "glm-dsa.attention.qk_nope_head_dim": 12,
        "glm-dsa.attention.qk_rope_head_dim": 4,
        "glm-dsa.attention.value_length": 12,
        "glm-dsa.attention.q_lora_rank": 32,
        "glm-dsa.attention.kv_lora_rank": 16,
        "glm-dsa.expert_count": 4,
        "glm-dsa.expert_shared_count": 1,
        "glm-dsa.expert_used_count": 2,
        "glm-dsa.expert_feed_forward_length": 24,
        "glm-dsa.feed_forward_length": 128,
        "glm-dsa.first_k_dense_replace": 1,
        "glm-dsa.attention.index_head_dim": 8,
        "glm-dsa.attention.index_head_count": 4,
        "glm-dsa.attention.index_top_k": 64,
        "llama.attention.layer_norm_rms_epsilon": 1e-6,
        "tokenizer.ggml.tokens": ["<pad>", "<s>", "</s>"] + [f"t{i}" for i in range(297)],
        "tokenizer.ggml.token_type": [0] * 300,
    }


def test_build_config_glm_dsa_block_arithmetic():
    cfg = m.build_config(StubReader(_glm_meta()), "glm-dsa")
    assert cfg["num_hidden_layers"] == 3            # 4 - 1 MTP
    assert cfg["num_nextn_predict_layers"] == 1


def test_build_config_glm_dsa_mla_fields():
    cfg = m.build_config(StubReader(_glm_meta()), "glm-dsa")
    assert cfg["q_lora_rank"] == 32
    assert cfg["kv_lora_rank"] == 16
    assert cfg["qk_nope_head_dim"] == 12
    assert cfg["qk_rope_head_dim"] == 4
    assert cfg["qk_head_dim"] == 16
    assert cfg["v_head_dim"] == 12
    assert cfg["head_dim"] == 12
    assert cfg["rope_interleave"] is True
    assert abs(cfg["partial_rotary_factor"] - 4 / 16) < 1e-9


def test_build_config_glm_dsa_moe_fields():
    cfg = m.build_config(StubReader(_glm_meta()), "glm-dsa")
    assert cfg["num_experts"] == 4
    assert cfg["num_experts_per_tok"] == 2
    assert cfg["n_shared_experts"] == 1
    assert cfg["moe_intermediate_size"] == 24
    assert cfg["intermediate_size"] == 128
    assert cfg["first_k_dense_replace"] == 1
    assert cfg["topk_method"] == "noaux_tc"
    assert cfg["scoring_func"] == "sigmoid"
    assert cfg["norm_topk_prob"] is True
    assert cfg["routed_scaling_factor"] == pytest.approx(2.5)


def test_build_config_glm_dsa_dsa_indexer_fields():
    cfg = m.build_config(StubReader(_glm_meta()), "glm-dsa")
    assert cfg["index_head_dim"] == 8
    assert cfg["index_n_heads"] == 4
    assert cfg["index_topk"] == 64
    assert cfg["index_share_for_mtp_iteration"] is False


def test_build_config_glm_dsa_type_resolution():
    cfg = m.build_config(StubReader(_glm_meta()), "glm-dsa")
    assert cfg["model_type"] == "glm_moe_dsa"
    assert cfg["architectures"] == ["GlmMoeDsaForCausalLM"]


def test_build_config_glm_dsa_defaults_when_metadata_absent():
    # Minimal meta — almost everything should fall back to published defaults.
    meta = {
        "general.architecture": "glm-dsa",
        "glm-dsa.block_count": 79,
        "tokenizer.ggml.tokens": ["<pad>", "<s>", "</s>"],
        "tokenizer.ggml.token_type": [0, 0, 0],
    }
    cfg = m.build_config(StubReader(meta), "glm-dsa")
    # 79 blocks - 1 MTP default = 78 transformer layers (published value)
    assert cfg["num_hidden_layers"] == 78
    assert cfg["num_nextn_predict_layers"] == 1
    assert cfg["q_lora_rank"] == 2048
    assert cfg["kv_lora_rank"] == 512
    assert cfg["num_experts"] == 256
    assert cfg["first_k_dense_replace"] == 3
    assert cfg["index_topk"] == 2048


# ===========================================================================
# Issue 2.10: chat template fallback for glm-dsa
# ===========================================================================

def test_get_chat_template_glm_dsa_fallback():
    tmpl = m._get_chat_template(StubReader({}), "glm-dsa")
    assert tmpl is not None
    assert "[gMASK]" in tmpl
    assert "<|user|>" in tmpl


def test_get_chat_template_prefers_metadata():
    meta = {"tokenizer.chat_template": "{{ custom }}"}
    tmpl = m._get_chat_template(StubReader(meta), "glm-dsa")
    assert tmpl == "{{ custom }}"


def test_get_chat_template_none_for_other_arch():
    assert m._get_chat_template(StubReader({}), "llama") is None
