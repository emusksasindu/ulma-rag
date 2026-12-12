"""End-to-end RTX 3050 GPU verification for ULMA-RAG with google/gemma-4-E2B-it."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import load_config
from src.core.model_adapter import UniversalModelAdapter
from src.pipeline import ULMAPipeline


def main() -> int:
    cfg = load_config(ROOT / "config.yaml")
    with tempfile.TemporaryDirectory(prefix="ulma_gemma4_e2e_") as tmp:
        tmp_path = Path(tmp)
        repo_dir = tmp_path / "sample_repo"
        repo_dir.mkdir()
        (repo_dir / "pricing.py").write_text(
            "def apply_discount(price: float, pct: float) -> float:\n"
            "    return price * (1.0 - pct / 100.0)\n\n"
            "def calculate_total(price: float, pct: float) -> float:\n"
            "    return apply_discount(price, pct)\n",
            encoding="utf-8",
        )

        # Point index & prompt caches to temporary directory
        cfg.ast_indexing.storage_dir = str(tmp_path / ".ulma_index")
        cfg.raw.setdefault("latent_agents", {}).setdefault("agents", {})
        cfg.raw["latent_agents"]["agents"].setdefault("planner", {})["system_prompt_cache"] = str(tmp_path / "planner.safetensors")
        cfg.raw["latent_agents"]["agents"].setdefault("coder", {})["system_prompt_cache"] = str(tmp_path / "coder.safetensors")
        cfg.raw["latent_agents"]["agents"].setdefault("coder", {})["max_new_tokens"] = 64
        cfg.raw["latent_agents"]["agents"].setdefault("debugger", {})["system_prompt_cache"] = str(tmp_path / "debugger.safetensors")
        cfg.raw["latent_agents"]["agents"].setdefault("debugger", {})["max_self_correction_loops"] = 1

        t0 = time.perf_counter()
        adapter = UniversalModelAdapter.from_pretrained(cfg.model, cfg.hardware_budget)
        load_sec = time.perf_counter() - t0
        print(f"MODEL_LOADED in {load_sec:.1f}s | VRAM={adapter.vram_stats()}", flush=True)

        pipeline = ULMAPipeline(config=cfg, adapter=adapter)
        idx_stats = pipeline.index_repository(repo_dir)
        print(f"INDEX_STATS: {idx_stats}", flush=True)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        res = pipeline.solve(
            query="Write a Python function calculate_total(price, pct, tax_rate=0.0) that applies discount via apply_discount and adds tax_rate.",
            test_code="assert abs(calculate_total(100.0, 10.0, 0.1) - 99.0) < 1e-6",
            max_loops=1,
        )
        peak_gb = (
            torch.cuda.max_memory_allocated() / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        print(
            f"SOLVE_DONE: elapsed={res.elapsed_sec:.2f}s | peak_vram_gb={peak_gb:.2f} | "
            f"retrieved={len(res.retrieved_nodes)} | latent_steps={res.latent_steps} | "
            f"verified={res.verification.passed if res.verification else None}",
            flush=True,
        )
        print("GENERATED_CODE_PREVIEW:\n" + res.code[:400], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
