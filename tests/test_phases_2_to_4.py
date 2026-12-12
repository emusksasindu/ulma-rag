"""Unit & integration tests for ULMA-RAG Phases 2, 3, and 4."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from benchmarks.baseline_text_rag import TextChunkRAGBaseline, chunk_text_fixed
from benchmarks.run_eval import run_synthetic_benchmark
from src.agents.discrete_coder import DiscreteCoder, extract_code_block
from src.agents.latent_planner import LatentPlanner
from src.agents.sandbox_verifier import SandboxVerifier
from src.core.config import (
    ASTIndexingConfig,
    HardwareBudgetConfig,
    ModelConfig,
    RetrievalConfig,
    ULMAConfig,
)
from src.core.model_adapter import RoPEConfig, UniversalModelAdapter
from src.core.rope_utils import (
    compute_rope_cos_sin,
    concat_kv_caches,
    estimate_kv_bytes,
    rotate_half,
    shift_key_positions,
)
from src.indexer.ast_parser import ASTChunker
from src.indexer.dual_encoder import DualEncoder
from src.pipeline import ULMAPipeline
from src.retrieval.kv_rag_engine import KVRAGEngine


class _SyntheticTokenizer:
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
        ids = torch.tensor([tokens], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        chars = []
        for tid in token_ids:
            if skip_special_tokens and tid in (0, 1):
                continue
            chars.append(chr(32 + (int(tid) % 95)))
        return "".join(chars)


def _make_adapter() -> UniversalModelAdapter:
    torch.manual_seed(7)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg).eval()
    return UniversalModelAdapter(model=model, tokenizer=_SyntheticTokenizer(), device="cpu")


def _apply_rope_direct(x: torch.Tensor, positions: torch.Tensor, cfg: RoPEConfig) -> torch.Tensor:
    cos, sin = compute_rope_cos_sin(positions, cfg, device=x.device, dtype=torch.float32)
    rotary_dim = cos.shape[-1]
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    x_rot = x[..., :rotary_dim].float()
    x_pass = x[..., rotary_dim:]
    rotated = (x_rot * cos) + (rotate_half(x_rot) * sin)
    rotated = rotated.to(x.dtype)
    return torch.cat((rotated, x_pass), dim=-1) if rotary_dim < x.shape[-1] else rotated


# ---------------------------------------------------------------------------
# Phase 2: RoPE Phase Shifting & KV-RAG Engine Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("partial_factor", [1.0, 0.5])
@pytest.mark.parametrize("scaling_type,scaling_factor", [(None, 1.0), ("linear", 2.0)])
def test_rope_shift_mathematical_identity(
    partial_factor: float,
    scaling_type: str | None,
    scaling_factor: float,
) -> None:
    """Verify R(theta, p + delta) * x == shift_key_positions(R(theta, p) * x, delta)."""
    torch.manual_seed(123)
    rope_cfg = RoPEConfig(
        rope_theta=10000.0,
        head_dim=16,
        partial_rotary_factor=partial_factor,
        scaling_type=scaling_type,
        scaling_factor=scaling_factor,
        num_key_value_heads=2,
        num_attention_heads=4,
        num_hidden_layers=2,
    )
    x = torch.randn(1, 2, 7, 16, dtype=torch.float32)
    pos_base = torch.arange(7, dtype=torch.float32)
    delta = 13

    k_at_0 = _apply_rope_direct(x, pos_base, rope_cfg)
    k_expected = _apply_rope_direct(x, pos_base + delta, rope_cfg)
    k_shifted = shift_key_positions(k_at_0, delta, rope_cfg)

    assert torch.allclose(k_shifted, k_expected, atol=1e-5, rtol=1e-5)
    assert torch.equal(shift_key_positions(k_at_0, 0, rope_cfg), k_at_0)


def test_concat_kv_caches_and_vram_budget_retrieval(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "alpha.py").write_text(
        "def compute_tax(amount):\n    return amount * 0.15\n\n"
        "def total_price(amount):\n    return amount + compute_tax(amount)\n",
        encoding="utf-8",
    )

    adapter = _make_adapter()
    chunker = ASTChunker(languages=["python"], max_ast_tokens=128)
    idx_cfg = ASTIndexingConfig(
        languages=["python"],
        granularity=["function_definition", "class_definition", "method_definition"],
        max_ast_tokens=128,
        storage_dir=str(tmp_path / ".ulma_index"),
    )
    encoder = DualEncoder(adapter=adapter, chunker=chunker, config=idx_cfg)
    encoder.index_repository(repo)

    # Normal retrieval with RoPE shifting enabled
    ret_cfg = RetrievalConfig(top_k_semantic=2, traverse_call_graph=True, rope_reindexing=True)
    hw_cfg = HardwareBudgetConfig(max_vram_gb=8.0, kv_cache_vram_limit_gb=3.0)
    engine = KVRAGEngine(encoder, adapter, ret_cfg, hw_cfg)

    ctx_shifted = engine.retrieve_and_merge("compute total price with tax", apply_rope_shift=True)
    ctx_unshifted = engine.retrieve_and_merge("compute total price with tax", apply_rope_shift=False)
    assert len(ctx_shifted.nodes) == 2
    assert ctx_shifted.total_seq_len > 0
    assert ctx_shifted.estimated_kv_bytes == estimate_kv_bytes(ctx_shifted.kv_pairs)
    assert not torch.allclose(ctx_shifted.kv_pairs[0][0], ctx_unshifted.kv_pairs[0][0])

    # Tiny VRAM budget forces engine to cap at top-1 node
    tiny_hw = HardwareBudgetConfig(max_vram_gb=8.0, kv_cache_vram_limit_gb=1e-9)
    capped_engine = KVRAGEngine(encoder, adapter, ret_cfg, tiny_hw)
    ctx_capped = capped_engine.retrieve_and_merge("compute total price")
    assert len(ctx_capped.nodes) == 1

    # concat_kv_caches error guards
    with pytest.raises(ValueError):
        concat_kv_caches([], adapter.rope_config)


# ---------------------------------------------------------------------------
# Phase 3: Latent Planner, Discrete Coder, Sandbox Verifier & Pipeline Tests
# ---------------------------------------------------------------------------


def test_latent_planner_and_discrete_coder(tmp_path: Path) -> None:
    adapter = _make_adapter()
    cache_path = tmp_path / "prompts" / "planner.safetensors"
    planner = LatentPlanner(
        adapter=adapter,
        system_prompt_cache_path=cache_path,
        communication_mode="hybrid",
        temperature=0.7,
        latent_steps=2,
    )

    plan = planner.plan("Write an add function")
    assert cache_path.exists()
    assert plan.steps_executed == 2
    assert plan.soft_embeddings.shape == (1, 2, 64)
    assert torch.isfinite(plan.soft_embeddings).all()
    assert plan.total_seq_len > 0

    coder_greedy = DiscreteCoder(adapter=adapter, temperature=0.0, max_new_tokens=8)
    out_greedy = coder_greedy.generate_code(plan)
    assert isinstance(out_greedy, str)

    coder_sample = DiscreteCoder(adapter=adapter, temperature=0.1, max_new_tokens=6)
    out_sample = coder_sample.generate_code(plan)
    assert isinstance(out_sample, str)

    assert extract_code_block("Here:\n```python\ndef f():\n    return 1\n```\n") == "def f():\n    return 1"


def test_sandbox_verifier_pass_fail_timeout_and_error_kv() -> None:
    verifier = SandboxVerifier(timeout_sec=2)
    adapter = _make_adapter()

    ok = verifier.verify_python_code("def add(a, b):\n    return a + b\n", "assert add(2, 3) == 5")
    assert ok.passed is True
    assert ok.returncode == 0
    assert ok.timed_out is False

    fail = verifier.verify_python_code("def add(a, b):\n    return a - b\n", "assert add(2, 3) == 5")
    assert fail.passed is False
    assert "AssertionError" in fail.traceback_text

    err_kv = verifier.encode_error_to_kv(adapter, fail)
    assert len(err_kv) == 2
    assert err_kv[0][0].shape[2] > 0

    timeout_res = verifier.verify_python_code("import time\ntime.sleep(5)\n")
    assert timeout_res.passed is False
    assert timeout_res.timed_out is True


def test_ulma_pipeline_end_to_end_with_retry_loop(tmp_path: Path) -> None:
    repo = tmp_path / "project"
    repo.mkdir()
    (repo / "ops.py").write_text("def square(x):\n    return x * x\n", encoding="utf-8")

    cfg = ULMAConfig(
        model=ModelConfig(model_id="tiny-qwen", device="cpu", dtype="float32"),
        hardware_budget=HardwareBudgetConfig(max_vram_gb=8.0, kv_cache_vram_limit_gb=3.0),
        ast_indexing=ASTIndexingConfig(
            languages=["python"],
            granularity=["function_definition"],
            max_ast_tokens=128,
            storage_dir=str(tmp_path / ".ulma_idx"),
        ),
        retrieval=RetrievalConfig(top_k_semantic=2, traverse_call_graph=True, rope_reindexing=True),
        raw={
            "latent_agents": {
                "communication_mode": "hybrid",
                "soft_embedding_temperature": 0.7,
                "latent_reasoning_steps": 2,
                "agents": {
                    "planner": {"system_prompt_cache": str(tmp_path / "planner.safetensors")},
                    "coder": {"temperature": 0.0, "max_new_tokens": 8},
                    "debugger": {"enabled": True, "max_self_correction_loops": 2, "sandbox_timeout_sec": 2},
                },
            }
        },
    )
    adapter = _make_adapter()
    pipeline = ULMAPipeline(config=cfg, adapter=adapter)

    stats = pipeline.index_repository(repo)
    assert stats.total_nodes == 1

    # Run with failing test to exercise the traceback-to-KV self-correction loop
    res = pipeline.solve("fix square", test_code="assert square(3) == 9", max_loops=2)
    assert res.attempts == 2
    assert res.verification is not None
    assert len(res.retrieved_nodes) == 1
    assert res.latent_steps == 4  # 2 attempts * 2 latent steps each


# ---------------------------------------------------------------------------
# Phase 4: Benchmark & Ablation Harness Tests
# ---------------------------------------------------------------------------


def test_baseline_and_synthetic_benchmark(tmp_path: Path) -> None:
    chunks = chunk_text_fixed("a" * 1000, chunk_chars=400, overlap_chars=50)
    assert len(chunks) >= 3

    report = run_synthetic_benchmark(tmp_dir=tmp_path / "bench")
    assert report["comparison"]["ulma_ttft_ms"] >= 0.0
    assert report["comparison"]["baseline_ttft_ms"] >= 0.0
    assert report["comparison"]["rope_shifted_norm_diff"] > 0.0
    assert "ablations" in report
    assert "ast_vs_text" in report["ablations"]
    assert "rope_shifted_vs_unshifted" in report["ablations"]
    assert "latent_vs_discrete" in report["ablations"]


def test_multihop_call_graph_and_communication_modes_and_eviction(tmp_path: Path) -> None:
    """Verify multi-hop BFS call graph, kv_cache/soft_embedding/hybrid modes, eviction, and prompt caches."""
    repo = tmp_path / "chain_repo"
    repo.mkdir()
    (repo / "chain.py").write_text(
        "def leaf(x):\n    return x + 1\n\n"
        "def middle(x):\n    return leaf(x) * 2\n\n"
        "def entry(x):\n    return middle(x) - 3\n",
        encoding="utf-8",
    )

    adapter = _make_adapter()
    chunker = ASTChunker(languages=["python"], max_ast_tokens=128)
    idx_cfg = ASTIndexingConfig(
        languages=["python"],
        granularity=["function_definition"],
        max_ast_tokens=128,
        storage_dir=str(tmp_path / ".ulma_chain"),
    )
    encoder = DualEncoder(adapter=adapter, chunker=chunker, config=idx_cfg)
    encoder.index_repository(repo)

    # 2-hop BFS from entry -> middle (hop 1) -> leaf (hop 2)
    res_2hop = encoder.search("entry", top_k=1, include_call_graph_neighbors=True, max_dependency_depth=2)
    assert len(res_2hop) >= 1
    with pytest.raises(ValueError):
        encoder.search("entry", top_k=1, max_dependency_depth=-1)

    ctx_kv = encoder.load_node_kv(res_2hop[0]["node_id"], device="cpu")[0]
    ctx_len = int(ctx_kv[0][0].shape[2])

    # 1. kv_cache mode (zero soft-embedding steps, keeps merged_kv)
    planner_kv = LatentPlanner(adapter=adapter, communication_mode="kv_cache", latent_steps=2)
    plan_kv = planner_kv.plan("update entry", context_kv=ctx_kv)
    assert plan_kv.steps_executed == 0
    assert plan_kv.soft_embeddings.shape[1] == 0
    assert len(plan_kv.merged_kv) == 2

    # 2. soft_embedding mode (returns empty merged_kv, Coder runs purely from soft_embeddings + cached prompt)
    coder_cache = tmp_path / "prompts" / "coder.pt"
    planner_soft = LatentPlanner(adapter=adapter, communication_mode="soft_embedding", latent_steps=2)
    plan_soft = planner_soft.plan("update entry", context_kv=ctx_kv)
    assert plan_soft.merged_kv == []
    assert plan_soft.evicted_raw_tokens == ctx_len
    assert plan_soft.soft_embeddings.shape == (1, 2, 64)

    coder = DiscreteCoder(adapter=adapter, temperature=0.0, max_new_tokens=6, system_prompt_cache_path=coder_cache)
    out_soft = coder.generate_code(plan_soft)
    assert isinstance(out_soft, str)
    assert (tmp_path / "prompts" / "coder.safetensors").exists()

    # 3. hybrid mode with evict_raw_code_kv_after_plan=True
    planner_evict = LatentPlanner(
        adapter=adapter,
        communication_mode="hybrid",
        latent_steps=2,
        evict_raw_code_kv_after_plan=True,
    )
    plan_evict = planner_evict.plan("update entry", context_kv=ctx_kv)
    assert plan_evict.evicted_raw_tokens == ctx_len
    assert len(plan_evict.merged_kv) == 2

    # 4. Debugger system prompt KV cache
    dbg_cache = tmp_path / "prompts" / "debugger.pt"
    verifier = SandboxVerifier(timeout_sec=2, system_prompt_cache_path=dbg_cache)
    fail = verifier.verify_python_code("def f():\n    return 0\n", "assert f() == 1")
    err_kv = verifier.encode_error_to_kv(adapter, fail)
    assert len(err_kv) == 2
    assert (tmp_path / "prompts" / "debugger.safetensors").exists()
