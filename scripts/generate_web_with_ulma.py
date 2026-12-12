"""Run ULMA-RAG live on RTX 3050 (google/gemma-4-E2B-it) to generate an animated Tailwind CSS web page."""

from __future__ import annotations

import json
import os
import re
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

OUTPUT_DIR = Path(r"E:\ULMA RAG outputs")

WEB_PROMPT = (
    "Build a complete, standalone, visually stunning interactive HTML web page for the ULMA-RAG "
    "(Universal Latent-Space Multi-Agent AST-RAG Engine) research project using Tailwind CSS via CDN "
    "(<script src=\"https://cdn.tailwindcss.com\"></script>). "
    "Include smooth CSS & JavaScript animations on EVERY section: "
    "(1) an animated sticky glassmorphism navbar with a working dark/light theme toggle, "
    "(2) a hero section with animated gradient text, floating glow orbs, and animated KPI counters "
    "(10.35x faster TTFT, 3.08 GB Peak VRAM, 9.0x 4-Bit GPU PLE speedup, 2.17x AST index reduction), "
    "(3) an interactive animated 5-stage ULMA-RAG pipeline explorer (AST Dual-Encoder, RoPE KV-RAG, "
    "Latent Planner, Discrete Coder, Sandbox Verifier) with smooth transitions, "
    "(4) an interactive RTX 3050 Gemma-4-E2B-it benchmark visualizer with animated progress bars and hover cards, "
    "(5) scroll-reveal animations using IntersectionObserver on every section, and "
    "(6) a sleek animated footer crediting Kalugamage Don Sasindu Sandakalum. "
    "Return ONLY the complete valid <!DOCTYPE html> ... </html> file inside a single ```html code block."
)


def _extract_html(raw: str) -> str:
    match = re.search(r"```(?:html)?\s*(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    text = match.group(1).strip() if match else raw.strip()
    if "<!DOCTYPE html" not in text and "<html" not in text:
        return text
    idx = text.lower().find("<!doctype html")
    if idx == -1:
        idx = text.lower().find("<html")
    return text[idx:].strip()


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config(ROOT / "config.yaml")

    with tempfile.TemporaryDirectory(prefix="ulma_webgen_") as tmp:
        tmp_path = Path(tmp)
        cfg.ast_indexing.storage_dir = str(tmp_path / ".ulma_index")
        cfg.raw.setdefault("latent_agents", {}).setdefault("agents", {})
        cfg.raw["latent_agents"]["agents"].setdefault("planner", {})["system_prompt_cache"] = str(
            tmp_path / "planner.safetensors"
        )
        cfg.raw["latent_agents"]["agents"].setdefault("coder", {})["system_prompt_cache"] = str(
            tmp_path / "coder.safetensors"
        )
        cfg.raw["latent_agents"]["agents"]["coder"]["max_new_tokens"] = 1536
        cfg.raw["latent_agents"]["agents"]["coder"]["temperature"] = 0.2
        cfg.raw["latent_agents"]["agents"]["coder"]["repetition_penalty"] = 1.08

        t_load = time.perf_counter()
        adapter = UniversalModelAdapter.from_pretrained(cfg.model, cfg.hardware_budget)
        load_sec = time.perf_counter() - t_load
        print(f"MODEL_READY ({cfg.model.model_id}) in {load_sec:.1f}s | VRAM={adapter.vram_stats()}", flush=True)

        pipeline = ULMAPipeline(config=cfg, adapter=adapter)
        idx_stats = pipeline.index_repository(ROOT / "docs")
        print(f"INDEXED docs/: {idx_stats}", flush=True)

        pipeline.planner.get_system_prompt_kv()
        pipeline.coder.get_system_prompt_kv()

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(adapter.device)
            torch.cuda.synchronize(adapter.device)

        t0 = time.perf_counter()
        context_kv, retrieved_nodes = pipeline._retrieve_context(WEB_PROMPT)
        plan = pipeline.planner.plan(WEB_PROMPT, context_kv=context_kv)
        if torch.cuda.is_available():
            torch.cuda.synchronize(adapter.device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        raw_code = pipeline.coder.generate_code(plan, instruction=WEB_PROMPT)
        if torch.cuda.is_available():
            torch.cuda.synchronize(adapter.device)
            peak_vram_gb = float(torch.cuda.max_memory_allocated(adapter.device) / (1024**3))
        else:
            peak_vram_gb = 0.0
        e2e_sec = time.perf_counter() - t0

        html_out = _extract_html(raw_code)
        out_html = OUTPUT_DIR / "index.html"
        out_html.write_text(html_out, encoding="utf-8")

        meta = {
            "model_id": cfg.model.model_id,
            "indexed_docs_nodes": idx_stats.total_nodes,
            "retrieved_nodes": len(retrieved_nodes),
            "latent_steps": plan.steps_executed,
            "ttft_ms": round(ttft_ms, 2),
            "e2e_sec": round(e2e_sec, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "output_html": str(out_html),
            "output_chars": len(html_out),
            "complete_html_tag": "</html>" in html_out.lower(),
        }
        (OUTPUT_DIR / "ulma_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("GENERATION_META:", json.dumps(meta), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
