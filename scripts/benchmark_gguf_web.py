"""Complex Interactive Website Generation Benchmark on Custom llama.cpp GGUF Backend.

Runs the full ULMA-RAG native GGUF pipeline on RTX 3050 Vulkan:
1. Load GGUF model (gemma-4-E2B-it-Q4_K_M.gguf) with full GPU offload.
2. Parse `docs/` with the 5-language Tree-sitter AST + cross-language HTML/CSS/JS graph.
3. Encode top AST nodes via `LlamaCppLatentAdapter.encode_text` -> FAISS + `.kv` files.
4. Retrieve top-K AST nodes for a complex Tailwind + animated interactive web app prompt.
5. Stitch retrieved `.kv` caches (SWA-safe / RoPE-shifted) via `stitch_ast_kv_caches`.
6. Execute continuous latent reasoning steps via `llama_batch.embd` (`run_latent_steps`).
7. Generate the standalone interactive HTML5 + Tailwind CSS + JS page and validate it.
"""

from __future__ import annotations

import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from src.core.config import ModelConfig
from src.core.llama_cpp_adapter import LlamaCppLatentAdapter
from src.indexer.ast_parser import ASTChunker

DEFAULT_GGUF_PATH = Path(
    r"C:\Users\SasinduSandakalum\.lmstudio\models\lmstudio-community\gemma-4-E2B-it-GGUF\gemma-4-E2B-it-Q4_K_M.gguf"
)
DEFAULT_DOCS_DIR = Path(r"e:\Model Training\docs")
DEFAULT_OUTPUT_HTML = Path(r"E:\ULMA RAG outputs\index_gguf.html")
DEFAULT_REPORT_JSON = Path(r"e:\Model Training\benchmark_gguf_web_results.json")

COMPLEX_WEB_QUERY = (
    "Build a complete, standalone, modern interactive HTML5 webpage using Tailwind CSS CDN "
    "and vanilla JavaScript for ULMA-RAG (Universal Latent-Space Multi-Agent AST-RAG Engine). "
    "Include smooth CSS & scroll-reveal animations on every section: "
    "(1) an animated hero banner with glowing gradient orbs and live KPI counters "
    "(1.63s GGUF load, 38.6 tok/s Vulkan throughput, 10.35x TTFT speedup), "
    "(2) an interactive latency & speedup simulator with range sliders that dynamically updates charts/bars, "
    "(3) an interactive AST cross-language pipeline step explorer with clickable tabs, and "
    "(4) responsive glassmorphic feature cards with hover tilt/glow transitions."
)


def extract_html_document(raw_text: str) -> str:
    """Extract clean HTML from model output (stripping markdown fences if present)."""
    fenced = re.search(r"```(?:html)?\s*(<!DOCTYPE html[\s\S]*?</html>)\s*```", raw_text, re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    direct = re.search(r"(<!DOCTYPE html[\s\S]*?</html>)", raw_text, re.IGNORECASE)
    if direct:
        return direct.group(1).strip()
    # If output was truncated before </html>, still return from <!DOCTYPE html> onward
    start = re.search(r"<!DOCTYPE html", raw_text, re.IGNORECASE)
    if start:
        return raw_text[start.start():].strip()
    return raw_text.strip()


def validate_html_output(html: str) -> dict[str, Any]:
    """Check structural, styling, animation, and interactivity markers in generated HTML."""
    lower = html.lower()
    checks = {
        "has_doctype": "<!doctype html" in lower,
        "has_html_close": "</html>" in lower,
        "has_tailwind_cdn": "tailwindcss" in lower,
        "has_css_animations": ("@keyframes" in lower) or ("animate-" in lower) or ("transition" in lower),
        "has_javascript": "<script" in lower and "</script>" in lower,
        "has_interactive_controls": ("addeventlistener" in lower) or ("onclick" in lower) or ("oninput" in lower),
    }
    passed = sum(1 for v in checks.values() if v)
    return {
        "checks": checks,
        "checks_passed": passed,
        "checks_total": len(checks),
        "char_count": len(html),
        "line_count": len(html.splitlines()),
    }


def run_benchmark(
    gguf_path: Path = DEFAULT_GGUF_PATH,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    output_html: Path = DEFAULT_OUTPUT_HTML,
    report_json: Path = DEFAULT_REPORT_JSON,
    max_index_nodes: int = 12,
    top_k_nodes: int = 3,
    latent_steps: int = 3,
    max_new_tokens: int = 2560,
) -> dict[str, Any]:
    """Execute the end-to-end GGUF complex website generation benchmark."""
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF model not found: {gguf_path}")

    # 1. Model Load
    t_load_0 = time.perf_counter()
    cfg = ModelConfig(
        model_id="gemma-4-E2B-it-Q4_K_M",
        backend="llama_cpp",
        gguf_path=str(gguf_path),
        n_ctx=4096,
        n_gpu_layers=99,
    )
    adapter = LlamaCppLatentAdapter.from_gguf(cfg)
    load_sec = time.perf_counter() - t_load_0
    is_swa = adapter.lib.has_sliding_window_attention(adapter.model_ptr)

    try:
        # 2. Parse web codebase with 5-language AST + cross-language graph
        t_ast_0 = time.perf_counter()
        chunker = ASTChunker()
        nodes, edges = chunker.parse_repository(docs_dir)
        ast_parse_ms = (time.perf_counter() - t_ast_0) * 1000.0

        # Prioritize meaningful HTML/CSS/JS nodes with concise source for fast KV caching
        candidate_nodes = [n for n in nodes if 40 <= len(n.raw_code) <= 1200][:max_index_nodes]
        if not candidate_nodes:
            candidate_nodes = nodes[:max_index_nodes]

        # 3. Dual-encode AST nodes -> FAISS + .kv files
        kv_dir = Path(tempfile.mkdtemp(prefix="ulma_gguf_kv_"))
        embeddings: list[np.ndarray] = []
        kv_paths: list[Path] = []

        t_idx_0 = time.perf_counter()
        for idx, node in enumerate(candidate_nodes):
            kv_file = kv_dir / f"node_{idx}.kv"
            node_text = f"// {node.language} | {node.name}\n{node.raw_code[:800]}"
            enc = adapter.encode_text(node_text, kv_save_path=kv_file)
            emb = enc.embedding
            norm = float(np.linalg.norm(emb))
            emb_norm = (emb / norm) if norm > 1e-8 else emb
            embeddings.append(emb_norm.astype(np.float32))
            kv_paths.append(kv_file)
        index_sec = time.perf_counter() - t_idx_0

        emb_matrix = np.vstack(embeddings)
        dim = int(emb_matrix.shape[1])
        faiss_index = faiss.IndexFlatIP(dim)
        faiss_index.add(emb_matrix)

        # 4. Query encode & top-K retrieval
        t_e2e_0 = time.perf_counter()
        t_ret_0 = time.perf_counter()
        q_enc = adapter.encode_text(COMPLEX_WEB_QUERY, kv_save_path=None)
        q_emb = q_enc.embedding
        q_norm = float(np.linalg.norm(q_emb))
        q_vec = ((q_emb / q_norm) if q_norm > 1e-8 else q_emb).astype(np.float32).reshape(1, -1)
        k = min(top_k_nodes, len(candidate_nodes))
        scores, indices = faiss_index.search(q_vec, k)
        selected_indices = [int(i) for i in indices[0] if i >= 0]
        selected_kv_paths = [kv_paths[i] for i in selected_indices]
        selected_names = [candidate_nodes[i].name for i in selected_indices]
        retrieve_ms = (time.perf_counter() - t_ret_0) * 1000.0

        # 5. Stitch AST KV caches onto seq_id=0 (SWA-safe / RoPE-shifted)
        t_stitch_0 = time.perf_counter()
        stitched = adapter.stitch_ast_kv_caches(selected_kv_paths, apply_rope_shift=True)
        stitch_ms = (time.perf_counter() - t_stitch_0) * 1000.0

        # 6. Continuous Latent Reasoning via llama_batch.embd
        t_lat_0 = time.perf_counter()
        _latent_vec, latent_seq_len = adapter.run_latent_steps(
            query=f"\nUser Request: {COMPLEX_WEB_QUERY}\nPlan the HTML5 + Tailwind CSS + JS architecture.",
            latent_steps=latent_steps,
            temperature=0.6,
            top_k=32,
        )
        latent_ms = (time.perf_counter() - t_lat_0) * 1000.0

        # 7. Autoregressive Discrete Code Generation (measure TTFT & throughput)
        instruction = (
            "\n<start_of_turn>user\n"
            f"{COMPLEX_WEB_QUERY}\n"
            "Output ONLY a single complete, valid HTML5 document starting with <!DOCTYPE html> and ending with </html>. "
            "No markdown explanation outside the code.\n"
            "<end_of_turn>\n<start_of_turn>model\n"
        )
        t_gen_0 = time.perf_counter()
        raw_output = adapter.generate_from_active_kv(
            instruction=instruction,
            max_new_tokens=max_new_tokens,
            temperature=0.2,
            repetition_penalty=1.08,
        )
        gen_sec = time.perf_counter() - t_gen_0
        e2e_sec = time.perf_counter() - t_e2e_0

        # Estimate generated token count using the GGUF tokenizer
        gen_tokens = len(adapter.lib.tokenize(adapter.model_ptr, raw_output, add_special=False)) if raw_output.strip() else 0
        tok_per_sec = (gen_tokens / gen_sec) if gen_sec > 0 else 0.0

        clean_html = extract_html_document(raw_output)
        validation = validate_html_output(clean_html)

        output_html.parent.mkdir(parents=True, exist_ok=True)
        output_html.write_text(clean_html, encoding="utf-8")

        report: dict[str, Any] = {
            "backend": "llama_cpp_vulkan_native",
            "model": gguf_path.name,
            "is_swa_model": is_swa,
            "n_ctx": 4096,
            "n_gpu_layers": 99,
            "hardware": "NVIDIA GeForce RTX 3050 8GB (Vulkan0, FLASH_ATTN_EXT)",
            "ast_corpus": {
                "docs_dir": str(docs_dir),
                "total_ast_nodes": len(nodes),
                "total_cross_lang_edges": len(edges),
                "indexed_nodes": len(candidate_nodes),
                "ast_parse_ms": round(ast_parse_ms, 2),
                "index_total_sec": round(index_sec, 3),
                "avg_node_encode_ms": round((index_sec * 1000.0) / max(1, len(candidate_nodes)), 2),
            },
            "pipeline_timings": {
                "model_load_sec": round(load_sec, 3),
                "query_retrieve_ms": round(retrieve_ms, 2),
                "kv_stitch_ms": round(stitch_ms, 2),
                "latent_reasoning_ms": round(latent_ms, 2),
                "latent_steps": latent_steps,
                "stitched_nodes": stitched.loaded_nodes,
                "stitched_tokens": stitched.total_seq_len,
                "active_seq_len_after_latent": latent_seq_len,
                "generation_sec": round(gen_sec, 3),
                "generated_tokens": gen_tokens,
                "tokens_per_sec": round(tok_per_sec, 2),
                "e2e_query_to_html_sec": round(e2e_sec, 3),
            },
            "selected_ast_nodes": selected_names,
            "output_html_path": str(output_html),
            "validation": validation,
        }
        report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        adapter.close()


if __name__ == "__main__":
    result = run_benchmark()
    print(json.dumps(result, indent=2))
