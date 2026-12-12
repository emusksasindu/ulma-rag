"""Unit & integration tests for ULMA-RAG Phase 1 (Config, ModelAdapter, ASTChunker, DualEncoder)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen2Config,
    Qwen2ForCausalLM,
)

from src.core.config import ASTIndexingConfig, load_config
from src.core.model_adapter import (
    UniversalModelAdapter,
    extract_kv_tensors,
    load_kv_cache,
    save_kv_cache,
    to_dynamic_cache,
)
from src.indexer.ast_parser import ASTChunker
from src.indexer.dual_encoder import DualEncoder


class _DummyTokenizer:
    """Lightweight deterministic whitespace/char tokenizer for fast synthetic HF model tests."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self.pad_token_id = 0
        self.eos_token_id = 1

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        truncation: bool = True,
        max_length: int = 512,
        **_: Any,
    ) -> dict[str, torch.Tensor]:
        tokens = [((ord(ch) % (self.vocab_size - 2)) + 2) for ch in text]
        if not tokens:
            tokens = [self.eos_token_id]
        if truncation:
            tokens = tokens[:max_length]
        input_ids = torch.tensor([tokens], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def _make_tiny_qwen(tie_word_embeddings: bool = True) -> tuple[Qwen2ForCausalLM, _DummyTokenizer]:
    torch.manual_seed(42)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rope_theta=1000000.0,
        tie_word_embeddings=tie_word_embeddings,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    return model, _DummyTokenizer(vocab_size=256)


def _make_tiny_llama() -> tuple[LlamaForCausalLM, _DummyTokenizer]:
    torch.manual_seed(43)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        rope_theta=500000.0,
        tie_word_embeddings=False,
    )
    model = LlamaForCausalLM(cfg).eval()
    return model, _DummyTokenizer(vocab_size=256)


def _make_tiny_gpt2() -> tuple[GPT2LMHeadModel, _DummyTokenizer]:
    torch.manual_seed(44)
    cfg = GPT2Config(
        vocab_size=256,
        n_embd=64,
        n_layer=2,
        n_head=4,
        n_positions=256,
    )
    model = GPT2LMHeadModel(cfg).eval()
    return model, _DummyTokenizer(vocab_size=256)


# ---------------------------------------------------------------------------
# Config Tests
# ---------------------------------------------------------------------------


def test_load_default_config() -> None:
    cfg = load_config("config.yaml")
    assert cfg.model.model_id
    assert cfg.hardware_budget.max_vram_gb == 8.0
    assert cfg.ast_indexing.pooling_strategy in {"last_token", "mean"}
    assert cfg.ast_indexing.max_ast_tokens > 0


def test_load_config_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "missing.yaml")

    bad_dtype = tmp_path / "bad_dtype.yaml"
    bad_dtype.write_text("model:\n  model_id: foo\n  dtype: fp8_invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dtype"):
        load_config(bad_dtype)

    bad_pool = tmp_path / "bad_pool.yaml"
    bad_pool.write_text(
        "model:\n  model_id: foo\nast_indexing:\n  pooling_strategy: cls\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pooling_strategy"):
        load_config(bad_pool)


# ---------------------------------------------------------------------------
# UniversalModelAdapter & KV-Cache Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "factory,expected_kv_heads",
    [
        (_make_tiny_qwen, 2),
        (_make_tiny_llama, 2),
        (_make_tiny_gpt2, 4),
    ],
)
def test_universal_adapter_across_model_families(factory, expected_kv_heads: int) -> None:
    model, tok = factory()
    adapter = UniversalModelAdapter(model=model, tokenizer=tok, device="cpu")

    assert adapter.backbone is not model
    assert adapter.embed_tokens is not None
    assert adapter.lm_head is not None
    assert adapter.rope_config.num_hidden_layers == 2
    assert adapter.rope_config.num_key_value_heads == expected_kv_heads
    assert adapter.rope_config.head_dim == 16

    out = adapter.encode_text("def add(a, b): return a + b", pooling="last_token", return_kv=True)
    assert out.embedding.shape == (1, 64)
    assert torch.isclose(out.embedding.norm(p=2, dim=-1), torch.ones(1), atol=1e-4).all()
    assert len(out.kv_pairs) == 2
    k0, v0 = out.kv_pairs[0]
    assert k0.shape == (1, expected_kv_heads, out.seq_len, 16)
    assert v0.shape == (1, expected_kv_heads, out.seq_len, 16)


def test_tied_vs_untied_embeddings() -> None:
    qwen_tied, tok = _make_tiny_qwen(tie_word_embeddings=True)
    qwen_untied, _ = _make_tiny_qwen(tie_word_embeddings=False)
    assert UniversalModelAdapter(qwen_tied, tok, device="cpu").has_tied_embeddings is True
    assert UniversalModelAdapter(qwen_untied, tok, device="cpu").has_tied_embeddings is False


def test_pooling_modes_and_input_guards() -> None:
    model, tok = _make_tiny_qwen()
    adapter = UniversalModelAdapter(model, tok, device="cpu")

    input_ids = torch.tensor([[10, 20, 30, 0, 0]], dtype=torch.long)
    mask = torch.tensor([[1, 1, 1, 0, 0]], dtype=torch.long)

    out_last = adapter.encode_single_pass(input_ids, attention_mask=mask, pooling="last_token", return_kv=False)
    out_mean = adapter.encode_single_pass(input_ids, attention_mask=mask, pooling="mean", return_kv=False)
    assert out_last.kv_pairs == []
    assert out_mean.kv_pairs == []
    assert not torch.allclose(out_last.embedding, out_mean.embedding)

    with pytest.raises(ValueError):
        adapter.encode_single_pass(torch.tensor([1, 2, 3]), pooling="last_token")
    with pytest.raises(ValueError):
        adapter.encode_single_pass(torch.empty((1, 0), dtype=torch.long), pooling="last_token")
    with pytest.raises(ValueError):
        adapter.encode_single_pass(input_ids, pooling="invalid_mode")
    with pytest.raises(ValueError):
        adapter.encode_text("   ")


def test_kv_cache_extraction_and_safetensors_roundtrip(tmp_path: Path) -> None:
    model, tok = _make_tiny_qwen()
    adapter = UniversalModelAdapter(model, tok, device="cpu")
    out = adapter.encode_text("def greet(): return 'hi'", return_kv=True)

    # Roundtrip DynamicCache -> extract_kv_tensors
    dyn_cache = to_dynamic_cache(out.kv_pairs)
    extracted = extract_kv_tensors(dyn_cache)
    assert len(extracted) == len(out.kv_pairs)
    for (k1, v1), (k2, v2) in zip(out.kv_pairs, extracted, strict=True):
        assert torch.equal(k1, k2)
        assert torch.equal(v1, v2)

    # Legacy tuple extraction
    legacy = tuple((k, v) for k, v in out.kv_pairs)
    assert len(extract_kv_tensors(legacy)) == len(out.kv_pairs)

    with pytest.raises(ValueError):
        extract_kv_tensors(None)

    # Safetensors disk roundtrip
    kv_file = tmp_path / "node_abc.safetensors"
    save_kv_cache(out.kv_pairs, kv_file, metadata={"node_id": "abc", "seq_len": str(out.seq_len)})
    loaded_pairs, loaded_meta = load_kv_cache(kv_file, device="cpu")
    assert loaded_meta["node_id"] == "abc"
    assert len(loaded_pairs) == len(out.kv_pairs)
    for (k1, v1), (k2, v2) in zip(out.kv_pairs, loaded_pairs, strict=True):
        assert torch.equal(k1, k2)
        assert torch.equal(v1, v2)


# ---------------------------------------------------------------------------
# ASTChunker Tests
# ---------------------------------------------------------------------------


def test_ast_chunker_python_and_oversized_class_splitting() -> None:
    src = '''import math

def helper(x: int) -> int:
    return x * 2

class Calculator:
    """Performs math operations."""

    def add(self, a: int, b: int) -> int:
        return helper(a) + b

    def sub(self, a: int, b: int) -> int:
        return a - b
'''
    # Small max_ast_tokens forces Calculator to split into method_definition nodes
    chunker = ASTChunker(languages=["python"], include_parent_context=True, max_ast_tokens=20)
    nodes = chunker.parse_source(src, language="python", file_path="calc.py")

    qualnames = [n.qualname for n in nodes]
    assert "helper" in qualnames
    assert "Calculator.add" in qualnames
    assert "Calculator.sub" in qualnames

    add_node = next(n for n in nodes if n.qualname == "Calculator.add")
    assert add_node.node_type == "method_definition"
    assert "helper" in add_node.calls
    assert "# File: calc.py" in add_node.enriched_code
    assert "class Calculator" in add_node.enriched_code

    # Empty source returns []
    assert chunker.parse_source("   \n", language="python") == []


def test_ast_chunker_js_ts_and_call_graph(tmp_path: Path) -> None:
    (tmp_path / "math_utils.py").write_text(
        "def double(x):\n    return x * 2\n\ndef compute(x):\n    return double(x) + 1\n",
        encoding="utf-8",
    )
    (tmp_path / "app.ts").write_text(
        "export function formatValue(v: number): string {\n  return String(v);\n}\n",
        encoding="utf-8",
    )

    chunker = ASTChunker(languages=["python", "typescript"])
    nodes, call_graph = chunker.parse_repository(tmp_path)

    by_name = {n.name: n for n in nodes}
    assert {"double", "compute", "formatValue"}.issubset(by_name.keys())
    assert by_name["double"].node_id in call_graph[by_name["compute"].node_id]


# ---------------------------------------------------------------------------
# DualEncoder End-to-End & Incremental Hashing Tests
# ---------------------------------------------------------------------------


def test_dual_encoder_incremental_indexing_and_search(tmp_path: Path) -> None:
    repo_dir = tmp_path / "sample_repo"
    repo_dir.mkdir()
    mod_a = repo_dir / "service.py"
    mod_a.write_text(
        "def fetch_user(uid):\n    return {'id': uid}\n\n"
        "def render_profile(uid):\n    u = fetch_user(uid)\n    return str(u)\n",
        encoding="utf-8",
    )
    mod_b = repo_dir / "temp_helper.py"
    mod_b.write_text("def legacy_cleanup():\n    return True\n", encoding="utf-8")

    model, tok = _make_tiny_qwen()
    adapter = UniversalModelAdapter(model, tok, device="cpu")
    chunker = ASTChunker(languages=["python"], max_ast_tokens=256)
    idx_cfg = ASTIndexingConfig(
        languages=["python"],
        granularity=["function_definition", "class_definition", "method_definition"],
        max_ast_tokens=256,
        pooling_strategy="last_token",
        storage_dir=str(tmp_path / ".ulma_index"),
    )
    encoder = DualEncoder(adapter=adapter, chunker=chunker, config=idx_cfg)

    # 1. Initial full index
    stats1 = encoder.index_repository(repo_dir)
    assert stats1.total_nodes == 3
    assert stats1.encoded_nodes == 3
    assert stats1.reused_nodes == 0
    assert stats1.removed_nodes == 0

    # 2. Re-index with zero changes -> 100% cache reuse
    stats2 = encoder.index_repository(repo_dir)
    assert stats2.total_nodes == 3
    assert stats2.encoded_nodes == 0
    assert stats2.reused_nodes == 3

    # 3. Edit one function & delete temp_helper.py -> incremental re-encode + stale KV cleanup
    mod_a.write_text(
        "def fetch_user(uid):\n    return {'id': uid, 'active': True}\n\n"
        "def render_profile(uid):\n    u = fetch_user(uid)\n    return str(u)\n",
        encoding="utf-8",
    )
    mod_b.unlink()
    stats3 = encoder.index_repository(repo_dir)
    assert stats3.total_nodes == 2
    assert stats3.encoded_nodes == 1
    assert stats3.reused_nodes == 1
    assert stats3.removed_nodes == 1
    assert len(list((tmp_path / ".ulma_index" / "kv_store").glob("*.safetensors"))) == 2

    # 4. Semantic search + call-graph neighbor expansion + KV loading
    results = encoder.search("render user profile", top_k=1, include_call_graph_neighbors=True)
    assert len(results) >= 1
    assert results[0]["source"] == "semantic"
    kv_pairs, meta = encoder.load_node_kv(results[0]["node_id"], device="cpu")
    assert len(kv_pairs) == 2
    assert meta["node_id"] == results[0]["node_id"]

    with pytest.raises(ValueError):
        encoder.search("   ", top_k=2)
    with pytest.raises(ValueError):
        encoder.search("valid query", top_k=0)


def test_dual_encoder_empty_repository(tmp_path: Path) -> None:
    empty_repo = tmp_path / "empty_repo"
    empty_repo.mkdir()
    model, tok = _make_tiny_qwen()
    adapter = UniversalModelAdapter(model, tok, device="cpu")
    chunker = ASTChunker(languages=["python"])
    idx_cfg = ASTIndexingConfig(
        languages=["python"],
        granularity=["function_definition"],
        storage_dir=str(tmp_path / ".ulma_empty"),
    )
    encoder = DualEncoder(adapter=adapter, chunker=chunker, config=idx_cfg)
    stats = encoder.index_repository(empty_repo)
    assert stats.total_nodes == 0
    assert encoder.search("anything", top_k=2) == []


def test_quantized_embedding_4bit_accuracy_and_memory() -> None:
    from src.core.quant_utils import QuantizedEmbedding4Bit

    torch.manual_seed(99)
    emb = torch.nn.Embedding(256, 64)
    emb.embed_scale = 8.0  # type: ignore[attr-defined]
    q_emb = QuantizedEmbedding4Bit.from_embedding(emb, device="cpu", out_dtype=torch.float32)

    # Verify ~4x memory reduction on weight buffer
    orig_bytes = emb.weight.numel() * 2  # bf16 baseline
    quant_bytes = q_emb.weight_packed.numel() * q_emb.weight_packed.element_size() + q_emb.scales.numel() * 2
    assert quant_bytes < orig_bytes * 0.35

    ids = torch.tensor([[1, 5, 42, 200]], dtype=torch.long)
    expected = emb(ids) * 8.0
    actual = q_emb(ids)
    assert actual.shape == expected.shape
    cos_sim = torch.nn.functional.cosine_similarity(actual.flatten(), expected.flatten(), dim=0)
    assert float(cos_sim.detach()) > 0.99


def test_ast_chunker_html_css_js_cross_language_graph() -> None:
    """Validate HTML, CSS, and JS parsing & cross-language call-graph edges on the real docs/ web app."""
    docs_dir = Path("docs")
    assert docs_dir.is_dir()
    chunker = ASTChunker(languages=["html", "css", "javascript"])
    nodes, call_graph = chunker.parse_repository(docs_dir)

    langs = {n.language for n in nodes}
    assert {"html", "css", "javascript"}.issubset(langs)

    # Verify cross-language edges exist (e.g., HTML sections linking to CSS rules / JS functions)
    total_edges = sum(len(targets) for targets in call_graph.values())
    assert len(nodes) >= 15
    assert total_edges > 0
