"""Generate a Complete Interactive Proposal Webpage via Native llama.cpp GGUF Backend.

Uses an expanded context window (`n_ctx=16384`, full RTX 3050 Vulkan GPU offload)
to index ULMA-RAG AST nodes, stitch multi-node `.kv` caches (SWA-safe), run
continuous latent reasoning via `llama_batch.embd`, and generate a complete,
untruncated interactive HTML5 + Tailwind CSS + JS proposal webpage.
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
DEFAULT_OUTPUT_HTML = Path(r"E:\ULMA RAG outputs\interactive_proposal_gguf.html")
DEFAULT_REPORT_JSON = Path(r"e:\Model Training\benchmark_gguf_proposal_results.json")

PROPOSAL_QUERY = (
    "Create a complete, standalone, publication-grade Interactive Project & Research Proposal webpage "
    "in a single HTML5 file using Tailwind CSS CDN and vanilla JavaScript for ULMA-RAG "
    "(Universal Latent-Space Multi-Agent AST-RAG Engine, by Kalugamage Don Sasindu Sandakalum). "
    "Make EVERY section visually rich, responsive, and smoothly animated (CSS keyframes + scroll-reveal). "
    "Include all 5 interactive sections: "
    "(1) Animated Hero & Executive Summary with glowing dark-glass aesthetic and live animated KPI counters "
    "(1.64s GGUF Load, 66.98 tok/s RTX 3050 Vulkan, 10.35x TTFT Speedup, 3.08 GB Peak VRAM); "
    "(2) Interactive Architecture Explorer with clickable tabs switching between AST Dual-Encoder, "
    "RoPE Phase-Shift KV Stitching, Native llama.cpp SWA-Safe C-API, and Latent Multi-Agent Handoffs; "
    "(3) Interactive ROI & Latency Simulator with range sliders (codebase size, retrieved AST nodes, GPU tier) "
    "that dynamically recalculates and animates Baseline Text-RAG vs ULMA-RAG TTFT/E2E bars; "
    "(4) Interactive Phase Roadmap & Milestones timeline with clickable phase cards showing deliverables and status; "
    "(5) Conclusion & Open-Source Call-to-Action linking to https://github.com/emusksasindu/ulma-rag with a "
    "working interactive 'Copy BibTeX Citation' button."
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


def validate_html_output(html: str) -> dict[str, Any]:
    """Validate structure, Tailwind CDN, animations, JS, and interactive controls."""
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


def run_proposal_generation(
    gguf_path: Path = DEFAULT_GGUF_PATH,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    output_html: Path = DEFAULT_OUTPUT_HTML,
    report_json: Path = DEFAULT_REPORT_JSON,
    n_ctx: int = 16384,
    max_index_nodes: int = 12,
    top_k_nodes: int = 3,
    latent_steps: int = 3,
    max_new_tokens: int = 6144,
) -> dict[str, Any]:
    """Run full-context GGUF ULMA-RAG pipeline to generate an interactive proposal webpage."""
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GGUF model not found: {gguf_path}")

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
        # 1. Parse web codebase AST
        t_ast_0 = time.perf_counter()
        chunker = ASTChunker()
        nodes, edges = chunker.parse_repository(docs_dir)
        ast_parse_ms = (time.perf_counter() - t_ast_0) * 1000.0

        candidate_nodes = [n for n in nodes if 40 <= len(n.raw_code) <= 1200][:max_index_nodes]
        if not candidate_nodes:
            candidate_nodes = nodes[:max_index_nodes]

        # 2. Dual-encode AST nodes -> FAISS + .kv files
        kv_dir = Path(tempfile.mkdtemp(prefix="ulma_gguf_prop_kv_"))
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
        faiss_index = faiss.IndexFlatIP(int(emb_matrix.shape[1]))
        faiss_index.add(emb_matrix)

        # 3. Query retrieval
        t_e2e_0 = time.perf_counter()
        t_ret_0 = time.perf_counter()
        q_enc = adapter.encode_text(PROPOSAL_QUERY, kv_save_path=None)
        q_emb = q_enc.embedding
        q_norm = float(np.linalg.norm(q_emb))
        q_vec = ((q_emb / q_norm) if q_norm > 1e-8 else q_emb).astype(np.float32).reshape(1, -1)
        k = min(top_k_nodes, len(candidate_nodes))
        _scores, indices = faiss_index.search(q_vec, k)
        selected_indices = [int(i) for i in indices[0] if i >= 0]
        selected_kv_paths = [kv_paths[i] for i in selected_indices]
        selected_names = [candidate_nodes[i].name for i in selected_indices]
        retrieve_ms = (time.perf_counter() - t_ret_0) * 1000.0

        # 4. SWA-safe KV stitching
        t_stitch_0 = time.perf_counter()
        stitched = adapter.stitch_ast_kv_caches(selected_kv_paths, apply_rope_shift=True)
        stitch_ms = (time.perf_counter() - t_stitch_0) * 1000.0

        # 5. Continuous Latent Reasoning via llama_batch.embd
        t_lat_0 = time.perf_counter()
        _latent_vec, latent_seq_len = adapter.run_latent_steps(
            query=f"\nProposal Brief: {PROPOSAL_QUERY}\nPlan all 5 interactive sections cleanly.",
            latent_steps=latent_steps,
            temperature=0.6,
            top_k=32,
        )
        latent_ms = (time.perf_counter() - t_lat_0) * 1000.0

        # 6. Full HTML5 Interactive Proposal Generation
        instruction = (
            "\n<start_of_turn>user\n"
            f"{PROPOSAL_QUERY}\n"
            "IMPORTANT: Write concise, clean, complete, bug-free code so the ENTIRE HTML5 document "
            "starts with <!DOCTYPE html> and finishes cleanly with </html> including all <script> handlers. "
            "Output ONLY the HTML code.\n"
            "<end_of_turn>\n<start_of_turn>model\n"
        )
        t_gen_0 = time.perf_counter()
        raw_output = adapter.generate_from_active_kv(
            instruction=instruction,
            max_new_tokens=max_new_tokens,
            temperature=0.25,
            repetition_penalty=1.08,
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
        validation = validate_html_output(clean_html)

        output_html.parent.mkdir(parents=True, exist_ok=True)
        output_html.write_text(clean_html, encoding="utf-8")

        report: dict[str, Any] = {
            "backend": "llama_cpp_vulkan_native",
            "model": gguf_path.name,
            "is_swa_model": is_swa,
            "n_ctx_per_seq": n_ctx,
            "n_gpu_layers": 99,
            "hardware": "NVIDIA GeForce RTX 3050 8GB (Vulkan0, FLASH_ATTN_EXT)",
            "ast_corpus": {
                "total_ast_nodes": len(nodes),
                "total_cross_lang_edges": len(edges),
                "indexed_nodes": len(candidate_nodes),
                "ast_parse_ms": round(ast_parse_ms, 2),
                "index_total_sec": round(index_sec, 3),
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
                "e2e_query_to_proposal_sec": round(e2e_sec, 3),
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
    result = run_proposal_generation()
    print(json.dumps(result, indent=2))
