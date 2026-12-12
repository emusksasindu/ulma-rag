"""Complex multi-file repository benchmark: Baseline 2-Agent Text-RAG vs ULMA-RAG on identical 100% GPU 4-bit backbone."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.baseline_text_rag import TextChunkRAGBaseline
from benchmarks.run_eval import _compute_rope_shift_norm_diff, _run_ulma_or_fallback
from src.core.config import load_config
from src.core.model_adapter import UniversalModelAdapter
from src.indexer.ast_parser import ASTChunker

COMPLEX_QUERY = (
    "Design and implement an enhanced KVRAGEngine.retrieve_and_merge method in Python that: "
    "(1) performs multi-hop AST call-graph expansion up to max_dependency_depth, "
    "(2) enforces HardwareBudgetConfig.kv_cache_vram_limit_gb by prioritizing highest semantic score nodes first, "
    "(3) aligns hybrid sliding-window and full-attention KV-caches via per-layer RoPE phase shifting, and "
    "(4) skips corrupted or missing safetensors files gracefully while recording skipped node IDs."
)


def main() -> int:
    cfg = load_config(ROOT / "config.yaml")
    repo_dir = ROOT / "src"
    max_new_tokens = 192

    t_load = time.perf_counter()
    adapter = UniversalModelAdapter.from_pretrained(cfg.model, cfg.hardware_budget)
    load_sec = time.perf_counter() - t_load
    print(f"MODEL_READY ({cfg.model.model_id}, 100% GPU int4+QuantizedEmbedding4Bit) in {load_sec:.1f}s | VRAM={adapter.vram_stats()}", flush=True)

    # 1. Baseline 2-Agent Text-RAG (same 100% GPU quantized model!)
    baseline = TextChunkRAGBaseline(
        adapter=adapter,
        chunk_chars=800,
        top_k=cfg.retrieval.top_k_semantic,
        max_new_tokens=max_new_tokens,
    )
    t_bidx = time.perf_counter()
    baseline_chunks = baseline.index_repository(repo_dir)
    baseline_index_ms = (time.perf_counter() - t_bidx) * 1000.0
    baseline_metrics = baseline.run_query(COMPLEX_QUERY)
    print(
        f"BASELINE_DONE: index={baseline_index_ms:.1f}ms ({baseline_chunks} chunks) | "
        f"TTFT={baseline_metrics.ttft_ms:.1f}ms | E2E={baseline_metrics.e2e_ms:.1f}ms | "
        f"PeakVRAM={baseline_metrics.peak_vram_gb:.2f}GB",
        flush=True,
    )

    # 2. ULMA-RAG (same 100% GPU quantized model!)
    with tempfile.TemporaryDirectory(prefix="ulma_complex_bench_") as tmp:
        index_dir = Path(tmp) / ".ulma_index"
        ulma_metrics = _run_ulma_or_fallback(
            adapter=adapter,
            repo_dir=repo_dir,
            index_dir=index_dir,
            query=COMPLEX_QUERY,
            latent_steps=int(cfg.raw.get("latent_agents", {}).get("latent_reasoning_steps", 3)),
            max_new_tokens=max_new_tokens,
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

    report = {
        "benchmark_type": "complex_multifile",
        "model_id": cfg.model.model_id,
        "repo_path": str(repo_dir),
        "max_new_tokens": max_new_tokens,
        "query": COMPLEX_QUERY,
        "comparison": {
            "baseline_ttft_ms": baseline_metrics.ttft_ms,
            "ulma_ttft_ms": ulma_metrics["ttft_ms"],
            "ttft_speedup_x": round(baseline_metrics.ttft_ms / max(ulma_metrics["ttft_ms"], 1e-3), 2),
            "baseline_e2e_ms": baseline_metrics.e2e_ms,
            "ulma_e2e_ms": ulma_metrics["e2e_ms"],
            "e2e_speedup_x": round(baseline_metrics.e2e_ms / max(ulma_metrics["e2e_ms"], 1e-3), 2),
            "baseline_peak_vram_gb": baseline_metrics.peak_vram_gb,
            "ulma_peak_vram_gb": ulma_metrics["peak_vram_gb"],
            "context_compression_ratio": compression_ratio,
            "rope_shifted_norm_diff": rope_norm_diff,
        },
        "baseline": {
            "index_ms": round(baseline_index_ms, 3),
            "text_chunks": baseline_chunks,
            **asdict(baseline_metrics),
        },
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

    out_path = ROOT / "benchmark_complex_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"ULMA_DONE: index={ulma_metrics['index_ms']:.1f}ms ({ulma_metrics['cached_ast_nodes']} AST nodes) | "
        f"TTFT={ulma_metrics['ttft_ms']:.1f}ms | E2E={ulma_metrics['e2e_ms']:.1f}ms | "
        f"PeakVRAM={ulma_metrics['peak_vram_gb']:.2f}GB",
        flush=True,
    )
    print(f"SAVED: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
