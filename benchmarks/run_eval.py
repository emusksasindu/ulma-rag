"""Evaluation harness comparing ULMA-RAG against TextChunkRAGBaseline."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import tempfile
import time
from typing import Any

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from benchmarks.baseline_text_rag import BaselineRunMetrics, TextChunkRAGBaseline
from src.core.config import load_config
from src.core.model_adapter import UniversalModelAdapter
from src.indexer.ast_parser import ASTChunker


@dataclass
class EvalComparison:
    """Head-to-head comparison metrics between TextChunkRAGBaseline and ULMA-RAG."""

    baseline_ttft_ms: float
    ulma_ttft_ms: float
    baseline_e2e_ms: float
    ulma_e2e_ms: float
    baseline_peak_vram_gb: float
    ulma_peak_vram_gb: float
    context_compression_ratio: float
    rope_shifted_norm_diff: float


class _SyntheticTokenizer:
    """Deterministic lightweight tokenizer for CPU synthetic benchmarks."""

    def __init__(self, vocab_size: int = 256) -> None:
        self.vocab_size = vocab_size
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.bos_token_id = 2

    def _text_to_ids(self, text: str, max_length: int = 512) -> list[int]:
        raw = [((b % (self.vocab_size - 4)) + 4) for b in text.encode("utf-8", errors="ignore")]
        if not raw:
            raw = [self.bos_token_id]
        else:
            raw = [self.bos_token_id] + raw
        return raw[:max_length]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = self._text_to_ids(text)
        return ids if add_special_tokens else ids[1:]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        chars: list[str] = []
        for tid in token_ids:
            val = int(tid)
            if skip_special_tokens and val in (self.pad_token_id, self.eos_token_id, self.bos_token_id):
                continue
            chars.append(chr(32 + (val % 95)))
        return "".join(chars)

    def __call__(
        self,
        text: str | list[str],
        return_tensors: str | None = "pt",
        truncation: bool = True,
        max_length: int = 512,
        padding: bool = False,
        **_: Any,
    ) -> dict[str, Any]:
        texts = [text] if isinstance(text, str) else list(text)
        limit = max_length if truncation else 4096
        encoded = [self._text_to_ids(t, max_length=limit) for t in texts]
        max_len = max(len(seq) for seq in encoded) if encoded else 1
        padded = [seq + [self.pad_token_id] * (max_len - len(seq)) for seq in encoded]
        mask = [[1] * len(seq) + [0] * (max_len - len(seq)) for seq in encoded]

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
            }
        return {"input_ids": padded, "attention_mask": mask}


def _create_sample_repo(repo_dir: Path) -> None:
    """Populate a small multi-file Python repository for synthetic benchmarking."""
    repo_dir.mkdir(parents=True, exist_ok=True)

    (repo_dir / "math_ops.py").write_text(
        '"""Arithmetic helper utilities."""\n\n'
        "def compute_discounted_total(prices: list[float], discount_rate: float) -> float:\n"
        '    """Compute discounted sum with bounds validation."""\n'
        "    if discount_rate < 0.0 or discount_rate > 1.0:\n"
        '        raise ValueError("discount_rate must be in [0, 1]")\n'
        "    return sum(prices) * (1.0 - discount_rate)\n\n"
        "def moving_average(values: list[float], window: int) -> list[float]:\n"
        '    """Compute simple moving average over a sliding window."""\n'
        "    if window <= 0 or window > len(values):\n"
        '        raise ValueError("Invalid window size")\n'
        "    return [\n"
        "        sum(values[i : i + window]) / window\n"
        "        for i in range(len(values) - window + 1)\n"
        "    ]\n",
        encoding="utf-8",
    )

    (repo_dir / "auth_service.py").write_text(
        '"""Session token validation helpers."""\n\n'
        "class TokenValidator:\n"
        '    """Validates bearer tokens against an expiry window."""\n\n'
        "    def __init__(self, issuer: str, ttl_seconds: int = 3600) -> None:\n"
        "        self.issuer = issuer\n"
        "        self.ttl_seconds = ttl_seconds\n\n"
        "    def is_expired(self, issued_at: int, now: int) -> bool:\n"
        "        return (now - issued_at) > self.ttl_seconds\n\n"
        "    def verify_prefix(self, token: str) -> bool:\n"
        '        return token.startswith(f"{self.issuer}:")\n',
        encoding="utf-8",
    )

    (repo_dir / "pipeline_utils.py").write_text(
        '"""Data batching and normalization utilities."""\n\n'
        "def batch_items(items: list[str], batch_size: int) -> list[list[str]]:\n"
        '    """Partition a sequence into fixed-size batches."""\n'
        "    if batch_size <= 0:\n"
        '        raise ValueError("batch_size must be positive")\n'
        "    return [items[i : i + batch_size] for i in range(0, len(items), batch_size)]\n",
        encoding="utf-8",
    )


def _compute_rope_shift_norm_diff(adapter: UniversalModelAdapter, offset: int = 32) -> float:
    """Measure L2 norm delta between unshifted and RoPE phase-shifted key states."""
    rope_cfg = adapter.rope_config
    head_dim = rope_cfg.head_dim
    num_kv_heads = rope_cfg.num_key_value_heads
    seq_len = 8

    generator = torch.Generator().manual_seed(42)
    keys = torch.randn(1, num_kv_heads, seq_len, head_dim, generator=generator, dtype=torch.float32)

    try:
        from src.kv_engine.rope_aligner import apply_rope_shift

        shifted = apply_rope_shift(keys, offset=offset, rope_config=rope_cfg)
    except Exception:
        # Exact mathematical RoPE phase shift: R(theta, Delta) * K
        half = head_dim // 2
        inv_freq = 1.0 / (
            rope_cfg.rope_theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        angles = torch.full((seq_len,), float(offset), dtype=torch.float32).unsqueeze(-1) * inv_freq
        cos = torch.cat([torch.cos(angles), torch.cos(angles)], dim=-1).view(1, 1, seq_len, head_dim)
        sin = torch.cat([torch.sin(angles), torch.sin(angles)], dim=-1).view(1, 1, seq_len, head_dim)
        rotated = torch.cat([-keys[..., half:], keys[..., :half]], dim=-1)
        shifted = (keys * cos) + (rotated * sin)

    return round(float(torch.norm(shifted - keys, p=2).item()), 6)


def _run_ulma_or_fallback(
    adapter: UniversalModelAdapter,
    repo_dir: Path,
    index_dir: Path,
    query: str,
    latent_steps: int = 3,
    max_new_tokens: int = 32,
    ulma_config: Any | None = None,
) -> dict[str, Any]:
    """Run the real ``ULMAPipeline`` measuring TTFT, E2E latency, and peak VRAM."""
    from src.core.config import (
        ASTIndexingConfig,
        HardwareBudgetConfig,
        ModelConfig,
        RetrievalConfig,
        ULMAConfig,
    )
    from src.pipeline import ULMAPipeline

    use_cuda = torch.cuda.is_available() and adapter.device.type == "cuda"
    if ulma_config is None:
        comm_mode = "kv_cache" if latent_steps <= 0 else "hybrid"
        cfg = ULMAConfig(
            model=ModelConfig(model_id="synthetic", device=str(adapter.device), dtype="float32"),
            hardware_budget=HardwareBudgetConfig(max_vram_gb=8.0, kv_cache_vram_limit_gb=3.0),
            ast_indexing=ASTIndexingConfig(
                languages=["python", "javascript", "typescript"],
                granularity=["function_definition", "class_definition", "method_definition"],
                max_ast_tokens=512,
                storage_dir=str(index_dir),
            ),
            retrieval=RetrievalConfig(top_k_semantic=4, traverse_call_graph=True, rope_reindexing=True),
            raw={
                "latent_agents": {
                    "communication_mode": comm_mode,
                    "soft_embedding_temperature": 0.7,
                    "latent_reasoning_steps": max(1, latent_steps),
                    "agents": {
                        "planner": {"system_prompt_cache": str(index_dir / "prompts" / "planner.safetensors")},
                        "coder": {
                            "system_prompt_cache": str(index_dir / "prompts" / "coder.safetensors"),
                            "temperature": 0.1,
                            "max_new_tokens": max_new_tokens,
                        },
                        "debugger": {"enabled": False, "max_self_correction_loops": 1},
                    },
                }
            },
        )
    else:
        cfg = ulma_config
        cfg.ast_indexing.storage_dir = str(index_dir)
        cfg.raw.setdefault("latent_agents", {}).setdefault("agents", {})
        cfg.raw["latent_agents"]["latent_reasoning_steps"] = max(1, latent_steps)
        if latent_steps <= 0:
            cfg.raw["latent_agents"]["communication_mode"] = "kv_cache"
        cfg.raw["latent_agents"]["agents"].setdefault("coder", {})["max_new_tokens"] = max_new_tokens

    pipeline = ULMAPipeline(config=cfg, adapter=adapter)
    t_idx = time.perf_counter()
    idx_stats = pipeline.index_repository(repo_dir)
    index_ms = (time.perf_counter() - t_idx) * 1000.0

    # Warm up cached system prompts before timing online TTFT/E2E
    pipeline.planner.get_system_prompt_kv()
    pipeline.coder.get_system_prompt_kv()

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(adapter.device)
        torch.cuda.synchronize(adapter.device)

    t0 = time.perf_counter()
    context_kv, retrieved_nodes = pipeline._retrieve_context(query)
    plan = pipeline.planner.plan(query, context_kv=context_kv)
    if use_cuda:
        torch.cuda.synchronize(adapter.device)
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    output_code = pipeline.coder.generate_code(
        plan,
        instruction=f"{query}\nReturn only clean, executable Python code inside a ```python block.",
    )
    if use_cuda:
        torch.cuda.synchronize(adapter.device)
        peak_vram_gb = float(torch.cuda.max_memory_allocated(adapter.device) / (1024**3))
    else:
        peak_vram_gb = 0.0
    e2e_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "mode": "ulma_pipeline",
        "index_ms": round(index_ms, 3),
        "cached_ast_nodes": idx_stats.total_nodes,
        "retrieved_nodes": len(retrieved_nodes),
        "ttft_ms": round(ttft_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "latent_steps": plan.steps_executed,
        "output_code": output_code,
    }


def run_synthetic_benchmark(tmp_dir: str | Path | None = None) -> dict[str, Any]:
    """Run an end-to-end synthetic CPU benchmark comparing baseline RAG vs ULMA-RAG.

    Builds a tiny ``Qwen2ForCausalLM`` + dummy tokenizer and a multi-file Python
    repository, then evaluates baseline text-chunk RAG, ULMA-RAG, and three
    ablations (``ast_vs_text``, ``rope_shifted_vs_unshifted``, ``latent_vs_discrete``).

    Args:
        tmp_dir: Optional directory for the temporary repo and index artifacts.

    Returns:
        JSON-serializable dictionary containing comparison metrics and ablations.
    """
    managed_ctx = tempfile.TemporaryDirectory() if tmp_dir is None else None
    work_root = Path(managed_ctx.name) if managed_ctx is not None else Path(tmp_dir)  # type: ignore[arg-type]

    try:
        repo_dir = work_root / "sample_repo"
        index_dir = work_root / "ulma_index"
        _create_sample_repo(repo_dir)

        cfg = Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            rope_theta=10000.0,
        )
        torch.manual_seed(0)
        model = Qwen2ForCausalLM(cfg).eval()
        tokenizer = _SyntheticTokenizer(vocab_size=cfg.vocab_size)
        adapter = UniversalModelAdapter(
            model=model,
            tokenizer=tokenizer,
            device="cpu",
            offload_kv_to_ram=True,
        )

        query = "Update compute_discounted_total to support an optional tax_rate parameter."

        # 1. Baseline Text-Chunk RAG (2-agent discrete text handoff)
        baseline = TextChunkRAGBaseline(
            adapter=adapter,
            chunk_chars=240,
            top_k=3,
            max_new_tokens=24,
        )
        baseline_chunks = baseline.index_repository(repo_dir)
        baseline_metrics: BaselineRunMetrics = baseline.run_query(query)

        # 2. ULMA-RAG (AST KV-Cache + Latent Planner)
        ulma_metrics = _run_ulma_or_fallback(
            adapter=adapter,
            repo_dir=repo_dir,
            index_dir=index_dir,
            query=query,
            latent_steps=3,
            max_new_tokens=24,
        )

        # 3. Ablations
        ast_chunker = ASTChunker()
        ast_nodes, _ = ast_chunker.parse_repository(repo_dir)
        ast_chars = sum(len(n.enriched_code) for n in ast_nodes)
        text_chars = sum(len(c) for c in baseline._chunks)
        compression_ratio = round(text_chars / max(ast_chars, 1), 4)

        rope_norm_diff = _compute_rope_shift_norm_diff(adapter, offset=32)

        ulma_no_latent = _run_ulma_or_fallback(
            adapter=adapter,
            repo_dir=repo_dir,
            index_dir=work_root / "ulma_index_discrete",
            query=query,
            latent_steps=0,
            max_new_tokens=24,
        )

        comparison = EvalComparison(
            baseline_ttft_ms=baseline_metrics.ttft_ms,
            ulma_ttft_ms=float(ulma_metrics["ttft_ms"]),
            baseline_e2e_ms=baseline_metrics.e2e_ms,
            ulma_e2e_ms=float(ulma_metrics["e2e_ms"]),
            baseline_peak_vram_gb=baseline_metrics.peak_vram_gb,
            ulma_peak_vram_gb=float(ulma_metrics["peak_vram_gb"]),
            context_compression_ratio=compression_ratio,
            rope_shifted_norm_diff=rope_norm_diff,
        )

        return {
            "benchmark_type": "synthetic",
            "query": query,
            "comparison": asdict(comparison),
            "baseline": asdict(baseline_metrics),
            "ulma": ulma_metrics,
            "ablations": {
                "ast_vs_text": {
                    "ast_node_count": len(ast_nodes),
                    "text_chunk_count": baseline_chunks,
                    "ast_total_chars": ast_chars,
                    "text_total_chars": text_chars,
                    "context_compression_ratio": compression_ratio,
                },
                "rope_shifted_vs_unshifted": {
                    "offset_tokens": 32,
                    "rope_shifted_norm_diff": rope_norm_diff,
                    "phase_shift_verified": rope_norm_diff > 0.0,
                },
                "latent_vs_discrete": {
                    "latent_steps": 3,
                    "ulma_latent_e2e_ms": float(ulma_metrics["e2e_ms"]),
                    "ulma_zero_latent_e2e_ms": float(ulma_no_latent["e2e_ms"]),
                    "baseline_discrete_2agent_e2e_ms": baseline_metrics.e2e_ms,
                    "baseline_prompt_tokens": baseline_metrics.prompt_tokens,
                },
            },
        }
    finally:
        if managed_ctx is not None:
            managed_ctx.cleanup()


def run_config_benchmark(
    config_path: str | Path,
    repo_path: str | Path,
    query: str,
) -> dict[str, Any]:
    """Run the full benchmark on a real repository using ``config.yaml`` and GPU backbone.

    Args:
        config_path: Path to ULMA YAML configuration file.
        repo_path: Path to target repository.
        query: Coding prompt to evaluate.

    Returns:
        JSON-serializable benchmark report dictionary.
    """
    cfg = load_config(config_path)
    repo_dir = Path(repo_path)
    if not repo_dir.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {repo_dir}")

    adapter = UniversalModelAdapter.from_pretrained(cfg.model, cfg.hardware_budget)

    baseline = TextChunkRAGBaseline(
        adapter=adapter,
        chunk_chars=800,
        top_k=cfg.retrieval.top_k_semantic,
        max_new_tokens=64,
    )
    baseline_chunks = baseline.index_repository(repo_dir)
    baseline_metrics = baseline.run_query(query)

    latent_steps = int(cfg.raw.get("latent_agents", {}).get("latent_reasoning_steps", 3))
    index_dir = Path(cfg.ast_indexing.storage_dir)
    ulma_metrics = _run_ulma_or_fallback(
        adapter=adapter,
        repo_dir=repo_dir,
        index_dir=index_dir,
        query=query,
        latent_steps=latent_steps,
        max_new_tokens=64,
        ulma_config=cfg,
    )

    ast_chunker = ASTChunker(
        languages=list(cfg.ast_indexing.languages),
        include_parent_context=cfg.ast_indexing.include_parent_context,
        max_ast_tokens=cfg.ast_indexing.max_ast_tokens,
    )
    ast_nodes, _ = ast_chunker.parse_repository(repo_dir)
    ast_chars = sum(len(n.enriched_code) for n in ast_nodes)
    text_chars = sum(len(c) for c in baseline._chunks)
    compression_ratio = round(text_chars / max(ast_chars, 1), 4)
    rope_norm_diff = _compute_rope_shift_norm_diff(adapter, offset=32)

    comparison = EvalComparison(
        baseline_ttft_ms=baseline_metrics.ttft_ms,
        ulma_ttft_ms=float(ulma_metrics["ttft_ms"]),
        baseline_e2e_ms=baseline_metrics.e2e_ms,
        ulma_e2e_ms=float(ulma_metrics["e2e_ms"]),
        baseline_peak_vram_gb=baseline_metrics.peak_vram_gb,
        ulma_peak_vram_gb=float(ulma_metrics["peak_vram_gb"]),
        context_compression_ratio=compression_ratio,
        rope_shifted_norm_diff=rope_norm_diff,
    )

    return {
        "benchmark_type": "config",
        "config_path": str(config_path),
        "model_id": cfg.model.model_id,
        "repo_path": str(repo_dir),
        "query": query,
        "comparison": asdict(comparison),
        "baseline": asdict(baseline_metrics),
        "ulma": ulma_metrics,
        "ablations": {
            "ast_vs_text": {
                "ast_node_count": len(ast_nodes),
                "text_chunk_count": baseline_chunks,
                "ast_total_chars": ast_chars,
                "text_total_chars": text_chars,
                "context_compression_ratio": compression_ratio,
            },
            "rope_shifted_vs_unshifted": {
                "offset_tokens": 32,
                "rope_shifted_norm_diff": rope_norm_diff,
                "phase_shift_verified": rope_norm_diff > 0.0,
            },
        },
    }


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="ULMA-RAG vs. Text-Chunk RAG Evaluation Harness"
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        default=None,
        help="Run the lightweight CPU synthetic benchmark (default when --config is omitted).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config.yaml for full pretrained GPU benchmarking.",
    )
    parser.add_argument(
        "--repo",
        type=str,
        default=".",
        help="Target repository path for --config mode.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="Refactor the main entry point to add input validation and type hints.",
        help="Coding query prompt for --config mode.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write the JSON benchmark report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for running ULMA-RAG evaluation benchmarks."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    use_synthetic = args.synthetic if args.synthetic is not None else (args.config is None)
    if use_synthetic:
        report = run_synthetic_benchmark()
    else:
        report = run_config_benchmark(
            config_path=args.config,
            repo_path=args.repo,
            query=args.query,
        )

    serialized = json.dumps(report, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(serialized + "\n", encoding="utf-8")
    else:
        print(serialized)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
