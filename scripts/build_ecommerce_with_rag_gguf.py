"""Build a Complex Interactive E-Commerce Flagship Storefront via Native llama.cpp GGUF RAG.

Uses the expanded 9-file Web Design RAG Knowledge Base (`knowledge/web_design_rag/`):
- Background images + frosted glass blur + ambient animated orb layers + GPU parallax
- E-Commerce product cards (hover zoom, color swatches, badges, ratings, add-to-cart feedback)
- Responsive glassmorphic comparison table with status pills & sorting
- Live category filters, instant search, and slide-over animated Shopping Cart Drawer
- Unconstrained 16K per-sequence context (`max_new_tokens=None`, natural stop on `</html>`)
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

DEFAULT_GGUF_PATH = Path(
    r"C:\Users\SasinduSandakalum\.lmstudio\models\lmstudio-community\gemma-4-E2B-it-GGUF\gemma-4-E2B-it-Q4_K_M.gguf"
)
DEFAULT_KNOWLEDGE_DIR = Path(r"e:\Model Training\knowledge\web_design_rag")
DEFAULT_OUTPUT_HTML = Path(r"E:\ULMA RAG outputs\ulma_ecommerce_flagship.html")
DEFAULT_REPORT_JSON = Path(r"e:\Model Training\benchmark_gguf_ecommerce_results.json")

ECOMMERCE_REQUEST = (
    "Build a complete, standalone, ultra-modern Interactive E-Commerce Flagship Storefront webpage "
    "named 'AETHER LABS — Precision Tech Store' using Tailwind CSS CDN and vanilla JavaScript. "
    "Strictly apply the retrieved Web Design RAG Knowledge Base: "
    "(1) Full-bleed Hero section with a verified background image, GPU-accelerated parallax scrolling (`data-parallax`), "
    "animated glowing blur orbs floating behind a frosted glass hero card (`backdrop-blur-2xl`), and animated CTA buttons; "
    "(2) Sticky glassmorphic navbar with brand logo, instant live search input, and animated Shopping Cart button with bouncing badge count; "
    "(3) Interactive Product Catalog with category filter pills (All, Audio, Wearables, Workstation, Photography) and 6 rich product cards "
    "using the verified Unsplash product URLs, hover image zoom, floating badges, star ratings, clickable color swatches, price + strikethrough, and animated 'Add to Cart' buttons; "
    "(4) Responsive Glassmorphic Product Spec & Price Comparison Table with sticky header, Best Value highlighted column, animated In-Stock/Low-Stock status pills, and interactive Sort by Price / Rating buttons; "
    "(5) Working Slide-Over Animated Shopping Cart Drawer with item list, quantity +/- controls, remove button, live Free Shipping progress bar, Subtotal & Total calculation, and floating toast notifications; "
    "(6) Smooth IntersectionObserver scroll-reveal animations across every section and a sleek dark-glass footer."
)


def extract_html_document(raw_text: str) -> str:
    """Extract clean HTML document from model output (stripping markdown fences if present)."""
    fenced = re.search(r"```(?:html)?\s*(<!DOCTYPE html[\s\S]*?</html>)\s*```", raw_text, re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()
    direct = re.search(r"(<!DOCTYPE html[\s\S]*?</html>)", raw_text, re.IGNORECASE)
    if direct:
        return direct.group(1).strip()
    start = re.search(r"<!DOCTYPE html", raw_text, re.IGNORECASE)
    if start:
        return raw_text[start.start():].strip()
    return raw_text.strip()


def validate_ecommerce_html(html: str) -> dict[str, Any]:
    """Validate structure, parallax, blur, cards, tables, images, animations, and cart interactivity."""
    lower = html.lower()
    checks = {
        "has_doctype": "<!doctype html" in lower,
        "has_html_close": "</html>" in lower,
        "has_tailwind_cdn": "tailwindcss" in lower,
        "has_parallax": ("data-parallax" in lower) or ("scroll" in lower and "translate3d" in lower),
        "has_backdrop_blur": "backdrop-blur" in lower,
        "has_css_animations": ("@keyframes" in lower) or ("animate-" in lower) or ("transition" in lower),
        "has_verified_images": ("<img" in lower) and ("unsplash.com" in lower),
        "has_comparison_table": ("<table" in lower) and ("<thead" in lower) and ("<tbody" in lower),
        "has_shopping_cart_js": ("<script" in lower) and ("cart" in lower) and ("addeventlistener" in lower or "onclick" in lower),
    }
    passed = sum(1 for v in checks.values() if v)
    return {
        "checks": checks,
        "checks_passed": passed,
        "checks_total": len(checks),
        "char_count": len(html),
        "line_count": len(html.splitlines()),
    }


def run_ecommerce_rag_build(
    gguf_path: Path = DEFAULT_GGUF_PATH,
    knowledge_dir: Path = DEFAULT_KNOWLEDGE_DIR,
    output_html: Path = DEFAULT_OUTPUT_HTML,
    report_json: Path = DEFAULT_REPORT_JSON,
    n_ctx: int = 16384,
    top_k_docs: int = 6,
    latent_steps: int = 3,
) -> dict[str, Any]:
    """Index all 9 Web Design RAG docs, stitch top-K .kv caches, and generate full E-Commerce site."""
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF model not found: {gguf_path}")
    knowledge_files = sorted(p for p in knowledge_dir.iterdir() if p.is_file())
    if not knowledge_files:
        raise ValueError(f"No knowledge files found in {knowledge_dir}")

    # 1. Load GGUF model with 16K per-sequence context on RTX 3050 Vulkan0
    t_load_0 = time.perf_counter()
    cfg = ModelConfig(
        model_id="gemma-4-E2B-it-Q4_K_M",
        backend="llama_cpp",
        gguf_path=str(gguf_path),
        n_ctx=n_ctx,
        n_gpu_layers=99,
    )
    adapter = LlamaCppLatentAdapter.from_gguf(cfg)
    load_sec = time.perf_counter() - t_load_0
    is_swa = adapter.lib.has_sliding_window_attention(adapter.model_ptr)

    try:
        # 2. Index ALL 9 knowledge files -> FAISS + persisted .kv caches
        kv_dir = Path(tempfile.mkdtemp(prefix="ulma_ecom_rag_kv_"))
        embeddings: list[np.ndarray] = []
        kv_paths: list[Path] = []
        doc_names: list[str] = []

        t_idx_0 = time.perf_counter()
        for idx, kfile in enumerate(knowledge_files):
            content = kfile.read_text(encoding="utf-8")
            kv_file = kv_dir / f"knowledge_{idx}.kv"
            tagged_text = f"### DESIGN KNOWLEDGE: {kfile.name}\n{content}\n"
            enc = adapter.encode_text(tagged_text, kv_save_path=kv_file)
            emb = enc.embedding
            norm = float(np.linalg.norm(emb))
            emb_norm = (emb / norm) if norm > 1e-8 else emb
            embeddings.append(emb_norm.astype(np.float32))
            kv_paths.append(kv_file)
            doc_names.append(kfile.name)
        index_sec = time.perf_counter() - t_idx_0

        emb_matrix = np.vstack(embeddings)
        faiss_index = faiss.IndexFlatIP(int(emb_matrix.shape[1]))
        faiss_index.add(emb_matrix)

        # 3. Semantic Retrieval (Top-K most relevant design + e-commerce knowledge files)
        t_e2e_0 = time.perf_counter()
        t_ret_0 = time.perf_counter()
        q_enc = adapter.encode_text(ECOMMERCE_REQUEST, kv_save_path=None)
        q_emb = q_enc.embedding
        q_norm = float(np.linalg.norm(q_emb))
        q_vec = ((q_emb / q_norm) if q_norm > 1e-8 else q_emb).astype(np.float32).reshape(1, -1)
        k = min(top_k_docs, len(knowledge_files))
        _scores, indices = faiss_index.search(q_vec, k)
        selected_indices = [int(i) for i in indices[0] if i >= 0]
        selected_kv_paths = [kv_paths[i] for i in selected_indices]
        selected_names = [doc_names[i] for i in selected_indices]
        retrieve_ms = (time.perf_counter() - t_ret_0) * 1000.0

        # 4. SWA-Safe Multi-Doc KV Stitching
        t_stitch_0 = time.perf_counter()
        stitched = adapter.stitch_ast_kv_caches(selected_kv_paths, apply_rope_shift=True)
        stitch_ms = (time.perf_counter() - t_stitch_0) * 1000.0

        # 5. Continuous Latent Reasoning via llama_batch.embd
        t_lat_0 = time.perf_counter()
        _latent_vec, latent_seq_len = adapter.run_latent_steps(
            query=f"\nStorefront Brief: {ECOMMERCE_REQUEST}\nPlan parallax hero, 6 product cards, comparison table, and cart drawer.",
            latent_steps=latent_steps,
            temperature=0.6,
            top_k=32,
        )
        latent_ms = (time.perf_counter() - t_lat_0) * 1000.0

        # 6. Unconstrained Full-Context Generation (natural stop on </html> or EOG)
        instruction = (
            "\n<start_of_turn>user\n"
            f"{ECOMMERCE_REQUEST}\n"
            "Output ONLY the complete, valid, self-contained HTML5 document starting with <!DOCTYPE html> "
            "and ending with </html>. Include all CSS animations, parallax JS, product catalog JS, "
            "comparison table sorting JS, and interactive cart drawer JS with zero truncation.\n"
            "<end_of_turn>\n<start_of_turn>model\n"
        )
        t_gen_0 = time.perf_counter()
        raw_output = adapter.generate_from_active_kv(
            instruction=instruction,
            max_new_tokens=None,
            temperature=0.25,
            repetition_penalty=1.06,
            stop_strings=["</html>"],
        )
        gen_sec = time.perf_counter() - t_gen_0
        e2e_sec = time.perf_counter() - t_e2e_0

        gen_tokens = (
            len(adapter.lib.tokenize(adapter.model_ptr, raw_output, add_special=False))
            if raw_output.strip()
            else 0
        )
        tok_per_sec = (gen_tokens / gen_sec) if gen_sec > 0 else 0.0

        clean_html = extract_html_document(raw_output)
        validation = validate_ecommerce_html(clean_html)

        output_html.parent.mkdir(parents=True, exist_ok=True)
        output_html.write_text(clean_html, encoding="utf-8")

        report: dict[str, Any] = {
            "backend": "llama_cpp_vulkan_native",
            "model": gguf_path.name,
            "is_swa_model": is_swa,
            "n_ctx_per_seq": n_ctx,
            "max_new_tokens": "unconstrained (full remaining n_ctx, natural stop on </html> or EOG)",
            "n_gpu_layers": 99,
            "hardware": "NVIDIA GeForce RTX 3050 8GB (Vulkan0, FLASH_ATTN_EXT)",
            "knowledge_base": {
                "total_indexed_files": len(knowledge_files),
                "retrieved_files": selected_names,
                "index_total_sec": round(index_sec, 3),
            },
            "pipeline_timings": {
                "model_load_sec": round(load_sec, 3),
                "query_retrieve_ms": round(retrieve_ms, 2),
                "kv_stitch_ms": round(stitch_ms, 2),
                "latent_reasoning_ms": round(latent_ms, 2),
                "latent_steps": latent_steps,
                "stitched_knowledge_docs": stitched.loaded_nodes,
                "stitched_tokens": stitched.total_seq_len,
                "active_seq_len_after_latent": latent_seq_len,
                "generation_sec": round(gen_sec, 3),
                "generated_tokens": gen_tokens,
                "tokens_per_sec": round(tok_per_sec, 2),
                "e2e_query_to_website_sec": round(e2e_sec, 3),
            },
            "output_html_path": str(output_html),
            "validation": validation,
        }
        report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report
    finally:
        adapter.close()


if __name__ == "__main__":
    result = run_ecommerce_rag_build()
    print(json.dumps(result, indent=2))
