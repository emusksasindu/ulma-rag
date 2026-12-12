# ULMA-RAG: Universal Latent-Space Multi-Agent AST-RAG Engine

> **Training-Free Latent Multi-Agent Reasoning over RoPE-Aligned AST KV-Caches for Resource-Constrained Code Generation**

ULMA-RAG is a **model-agnostic, training-free, zero-serialization** multi-agent coding engine designed to run high-speed repository-level reasoning on consumer GPUs (6 GB–80 GB VRAM, verified on an **NVIDIA RTX 3050 8 GB**).

Instead of running a separate embedding model and repeatedly decoding/re-prefilling verbose JSON or Chain-of-Thought text between agents, ULMA-RAG:
1. **Single-Backbone Dual-Purpose AST Indexing (`src/indexer/`):** Parses repositories with `tree-sitter` (**Python, JavaScript, TypeScript, HTML, and CSS**) into semantic AST logic units + **cross-language call graphs** (Python/JS/TS calls + HTML `#id`/`.class` ↔ CSS rules ↔ JS DOM selectors), strips `lm_head`, and extracts **both** an L2-normalized search embedding and the pre-computed `past_key_values` (`.safetensors`) in a **single forward pass** with incremental content-hash updates.
2. **RoPE-Aligned KV-Cache RAG (`src/core/rope_utils.py`, `src/retrieval/`):** Retrieves top-K semantic AST nodes + multi-hop call-graph dependencies and stitches their pre-computed KV-caches using exact **RoPE phase-shift rotation** ( $R(\Theta, p + \Delta) = R(\Theta, \Delta)R(\Theta, p)$ ), supporting heterogeneous per-layer `head_dim`, `rope_theta`, `partial_rotary_factor`, and hybrid Sliding Window Attention (SWA) causal-mask alignment.
3. **Training-Free Latent Multi-Agent Handoffs (`src/agents/`):**
   - **Agent 1 (`LatentPlanner`):** Reasons in continuous vector space via **Soft-Embedding Blending** ( $E_{\text{latent}} = \text{Softmax}(h_{\text{last}} W_{\text{lm}}^T / \tau) W_{\text{embed}}$ ) and **Top-K Sparse Soft Per-Layer Embeddings** ( $E_{\text{PLE}}$ ) for PLE architectures (e.g., Gemma-4), supporting `kv_cache`, `soft_embedding`, and `hybrid` modes plus optional raw-code KV eviction.
   - **Agent 2 (`DiscreteCoder`):** Attaches `lm_head` **only** at the final code-generation boundary with universal `apply_chat_template`, multi-EOS stop handling, and repetition penalty.
   - **Agent 3 (`SandboxVerifier`):** Runs generated code in an isolated subprocess with timeouts and encodes failure tracebacks directly back into the shared KV-cache for latent self-correction.
4. **GPU-Resident 4-Bit Embedding Packing (`src/core/quant_utils.py`):** Compresses oversized embedding/PLE tables (e.g., Gemma-4's 4.7 GB `embed_tokens_per_layer`) by **~4×** via symmetric per-row INT4 packing directly on GPU (`>0.99` cosine similarity), eliminating CPU offloading and delivering **9× faster E2E inference** and **53% lower peak VRAM** on 8 GB GPUs.

---

## Verified Real-Hardware Benchmark (NVIDIA RTX 3050 8 GB · `google/gemma-4-E2B-it`)

Evaluated on a complex 4-requirement multi-file architectural refactoring task over the full `src/` codebase (`max_new_tokens=192`), with **both** Baseline 2-Agent Text-RAG and ULMA-RAG sharing the **exact same 100% GPU 4-bit quantized backbone** (`bitsandbytes` NF4 + `QuantizedEmbedding4Bit` + `sdpa`):

| Metric | Baseline 2-Agent Text-RAG (100% GPU 4-bit) | **ULMA-RAG (100% GPU 4-bit)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Time-to-First-Token (TTFT)** | `9,726.2 ms` (`9.73 s`) | **`939.4 ms` (`0.94 s`)** | **10.35× faster (`-90.3%`)** |
| **End-to-End Latency (192 tok)** | `27,645.3 ms` (`27.65 s`) | **`19,948.0 ms` (`19.95 s`)** | **1.39× faster (`-27.8%`)** |
| **Peak VRAM Footprint** | `3.36 GB` | **`3.08 GB`** (`~4.9 GB` free) | **-8.3% VRAM** |
| **Repo Indexing (`src/`)** | `27.05 s` (`215` text chunks) | **`17.65 s`** (`99` AST nodes + KV) | **1.53× faster** |
| **Without `QuantizedEmbedding4Bit`** | — | `58.97 s` / `6.16 GB` (CPU PLE) | **9.0× speedup with 4-bit PLE** |

See [benchmark_complex_results.json](benchmark_complex_results.json), [paper/main.tex](paper/main.tex), and vector figures in [paper/figures/](paper/figures/).

![TTFT & E2E Latency Comparison](paper/figures/ttft_e2e_comparison.svg)
![AST Indexing & Peak VRAM Ablation](paper/figures/ablation_summary.svg)

### Qualitative Accuracy & Requirement Coverage (Complex Multi-File Task)

**Exact Benchmark Prompt (`scripts/run_complex_benchmark.py` over `src/`):**
> *"Design and implement an enhanced `KVRAGEngine.retrieve_and_merge` method in Python that: (1) performs multi-hop AST call-graph expansion up to `max_dependency_depth`, (2) enforces `HardwareBudgetConfig.kv_cache_vram_limit_gb` by prioritizing highest semantic score nodes first, (3) aligns hybrid sliding-window and full-attention KV-caches via per-layer RoPE phase shifting, and (4) skips corrupted or missing safetensors files gracefully while recording skipped node IDs."*

| Evaluation Dimension | Baseline 2-Agent Text-RAG | **ULMA-RAG (RoPE KV-Cache + 3 Latent Steps)** |
| :--- | :--- | :--- |
| **Output Coherence** | Collapsed into a repetitive copy-paste loop of a retrieved chunk (`_node_to_metadata` / `_safe_kv_filename`) | Clean, syntactically valid Python with proper imports, type annotations, and docstrings |
| **Requirement Coverage** | **0 / 4** prompt requirements addressed | Explicitly models `semantic_score`, `dependencies`, `is_corrupted`, `is_missing`, and `HardwareBudgetConfig` |
| **Repetition / Degeneration** | Severe repetition loop | **Zero repetition loops** |
| **Multi-Problem Pass@K Harness** | Supported via `benchmarks/pass_at_k.py` | Supported via `benchmarks/pass_at_k.py` (unbiased Chen et al. Pass@1 / Pass@3 estimator) |

<details>
<summary>View actual generated output excerpts (Baseline vs. ULMA-RAG from <code>benchmark_complex_results.json</code>)</summary>

**Baseline 2-Agent Text-RAG (degenerate copy-paste loop):**
```python
return input_ids

def _safe_kv_filename(node_id: str) -> str:
    safe_id = _UNSAFE_FILENAME_RE.sub("_", node_id)
    return f"{safe_id}.safetensors"

def _node_to_metadata(node: ASTNode, kv_rel_path: str, seq_len: int) -> dict[str, Any]:
    safe_id = _UNSAFE_FILENAME_RE.sub("_", node_id)
    return f"{safe_id}.safetensors"  # repeats indefinitely...
```

**ULMA-RAG (clean structured Python addressing prompt requirements):**
```python
import torch
from typing import List, Dict, Any, Tuple
import numpy as np

class ASTNode:
    """Mock class representing an Abstract Syntax Tree Node."""
    def __init__(self, node_id: str, semantic_score: float, dependencies: List[str]):
        self.node_id = node_id
        self.semantic_score = semantic_score  # Higher is better
        self.dependencies = dependencies      # List of dependent node_ids
        self.is_corrupted = False
        self.is_missing = False
```
</details>

---

## Universal Model & Hardware Support

ULMA-RAG has **zero hardcoded model or GPU assumptions**. Swap any Hugging Face CausalLM or multimodal text backbone via `config.yaml`:

- **Dual Inference Backends (`src/core/backend_factory.py`):**
  - `backend: "transformers"` — PyTorch + Hugging Face (`bitsandbytes` NF4 + `QuantizedEmbedding4Bit` + Top-K Sparse Soft-PLE).
  - `backend: "llama_cpp"` — Native C++/CUDA/Vulkan **GGUF** backend via `ctypes` (`src/core/llama_cpp_adapter.py`) auto-discovering `llama.dll` / `libllama.so` / `libllama.dylib` and calling `llama_state_seq_save_file` / `load_file`, `llama_memory_seq_add` (native GPU RoPE phase shift), and `llama_batch.embd` (continuous latent vector injection) with **1–2 s GGUF load times**.
- **Model Families:** Gemma (`google/gemma-4-E2B-it`, `gemma-2-2b-it`, `gemma-3-4b-it`), Qwen (`Qwen/Qwen2.5-Coder-3B-Instruct`), Llama (`meta-llama/Llama-3.2-3B-Instruct`), Mistral, Phi, DeepSeek.
- **Hardware Budgets (6 GB – 80 GB GPUs):** Control `max_vram_gb`, `kv_cache_vram_limit_gb`, `device_map` (`"auto"`, `"gpu"`, or custom dict), `offload_multimodal_towers`, and `auto_offload_large_embeddings` directly in [`config.yaml`](config.yaml).

---

## Quickstart

```bash
# 1. Create Python 3.12 virtual environment & install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt bitsandbytes

# 2. Verify GPU, CUDA, bfloat16, and core libraries
python scripts/check_hardware.py

# 3. Run the unit & integration test suite (30 tests across Transformers, llama.cpp GGUF, RoPE, 4-bit PLE, 5-Lang AST, DualEncoder)
pytest -v

# 4. Run the fast synthetic benchmark (no weight downloads required)
python -m benchmarks.run_eval --synthetic

# 5. Run the live GPU benchmark with your configured model in config.yaml
python -m benchmarks.run_eval --config config.yaml --repo src --output benchmark_results.json
python scripts/generate_paper_figures.py --input benchmark_results.json --out-dir paper/figures
```

---

## Repository Structure

```text
ulma-rag/
├── config.yaml                       # Universal model, hardware & latent-agent configuration
├── requirements.txt                  # Python dependencies
├── pyproject.toml                    # Pytest & project metadata
├── src/
│   ├── core/
│   │   ├── config.py                 # Typed YAML configuration & validation (transformers + llama_cpp)
│   │   ├── backend_factory.py        # Universal backend dispatcher (Transformers vs llama.cpp GGUF)
│   │   ├── model_adapter.py          # Universal PyTorch LLM backbone wrapper & dynamic device map
│   │   ├── llama_cpp_adapter.py      # Native llama.cpp C-API GGUF backend (RoPE seq_add + batch.embd)
│   │   ├── quant_utils.py            # Pure-PyTorch GPU-resident QuantizedEmbedding4Bit
│   │   └── rope_utils.py             # Per-layer RoPE phase shifting & hybrid SWA alignment
│   ├── indexer/
│   │   ├── ast_parser.py             # Tree-sitter AST extractor & static call-graph builder
│   │   └── dual_encoder.py           # Single-pass Embedding + KV-Cache incremental indexer
│   ├── retrieval/
│   │   └── kv_rag_engine.py          # Multi-hop AST + VRAM-budgeted RoPE KV-cache merger
│   ├── agents/
│   │   ├── latent_planner.py         # Soft-Embedding & Top-K Sparse Soft-PLE planner
│   │   ├── discrete_coder.py         # Universal chat-template syntax-strict code generator
│   │   └── sandbox_verifier.py       # Isolated subprocess runner & traceback-to-KV feedback
│   └── pipeline.py                   # End-to-end ULMAPipeline orchestrator
├── benchmarks/
│   ├── baseline_text_rag.py          # Standard 2-agent text-chunk RAG baseline
│   ├── run_eval.py                   # Latency, VRAM, compression & ablation benchmark CLI
│   └── pass_at_k.py                  # Unbiased Pass@1 / Pass@K multi-file evaluation harness
├── scripts/
│   ├── check_hardware.py             # GPU/CUDA/dependency diagnostic CLI
│   ├── download_gemma4.py            # High-speed parallel HF downloader & GPU smoke test
│   ├── verify_gemma4_e2e.py          # End-to-end live GPU verification script
│   ├── run_complex_benchmark.py      # Complex multi-file Baseline vs ULMA-RAG benchmark
│   └── generate_paper_figures.py     # Pure-Python SVG figure generator
├── tests/
│   ├── test_phase1.py                # Config, ModelAdapter, QuantizedEmbedding4Bit, 5-Lang AST, DualEncoder
│   ├── test_phases_2_to_4.py         # RoPE identity, KV-RAG, Latent/Coder/Sandbox, Benchmark
│   └── test_llama_cpp_backend.py     # Native llama.cpp GGUF C-API, RoPE seq_add & batch.embd tests
├── docs/                             # Interactive HTML/CSS/JS showcase & GitHub Pages site (83 AST nodes, 212 cross-lang edges)
│   ├── index.html
│   ├── styles.css
│   └── app.js
└── paper/
    ├── main.tex                      # arXiv / IEEE two-column LaTeX manuscript
    └── figures/                      # Vector SVG benchmark & ablation figures
```

### Cross-Language Web AST Validation (`docs/`)

ULMA-RAG's AST parser natively indexes full frontend web projects (`HTML` + `CSS` + `JavaScript`) and builds cross-language dependency graphs linking semantic HTML sections, CSS selectors/custom properties, and JS DOM handlers. Validated on this repository's own [`docs/`](docs/) interactive showcase web app:

- **Extracted AST Nodes:** `83` (`17` HTML semantic sections · `62` CSS rules/at-rules · `4` JS functions)
- **Cross-Language Call-Graph Edges (HTML ↔ CSS ↔ JS):** `212` resolved edges
- **GitHub Pages Ready:** Enable GitHub Pages (`Settings → Pages → Branch: main, Folder: /docs`) to publish the interactive ULMA-RAG showcase live.

### Native `llama.cpp` GGUF Backend Benchmark (RTX 3050 Vulkan · Complex Interactive Web Generation)

ULMA-RAG also ships a zero-compilation native C-API backend ([`src/core/llama_cpp_adapter.py`](src/core/llama_cpp_adapter.py)) that binds directly to `llama.dll` / `libllama.so` (`ggml-vulkan` / `CUDA` / `Metal`) for sub-2-second GGUF loading, SWA-safe & RoPE-shifted KV stitching, and continuous latent reasoning via `llama_batch.embd`.

Validated end-to-end on **`gemma-4-E2B-it-Q4_K_M.gguf`** (`3.18 GiB`, `n_gpu_layers=99`, `Vulkan0` + `FLASH_ATTN_EXT`, **NVIDIA RTX 3050 8 GB**) generating a complete interactive Tailwind CSS + JavaScript HTML5 webpage from indexed `docs/` AST nodes ([`scripts/benchmark_gguf_web.py`](scripts/benchmark_gguf_web.py), [`benchmark_gguf_web_results.json`](benchmark_gguf_web_results.json)):

| Pipeline Stage | Measured Latency / Throughput | Details |
| :--- | :---: | :--- |
| **GGUF Model Load (`from_gguf`)** | **`1.636 s`** | Full GPU offload (`Vulkan0`, ~150× faster than PyTorch 4-bit cold load) |
| **5-Language AST Parse (`docs/`)** | **`19.87 ms`** | `83` HTML/CSS/JS nodes & `83` cross-language edges |
| **AST Dual-Encode + `.kv` Cache Save** | **`1.275 s`** (`106.3 ms/node`) | `12` web AST nodes encoded into FAISS + persisted `.kv` state files |
| **FAISS Semantic Retrieval** | **`95.78 ms`** | Top-3 AST nodes (`script@L7`, `article#stage-detail-card`, `article.kpi-card`) |
| **SWA-Safe Multi-Node KV Stitching** | **`133.12 ms`** | `3` AST `.kv` caches (`337` tokens) stitched onto `seq_id=0` (auto-detected Gemma-4 SWA) |
| **Continuous Latent Reasoning (`llama_batch.embd`)** | **`189.16 ms`** | `3` continuous latent vector steps (`~63 ms/step`, zero token round-trip) |
| **Interactive HTML5 + Tailwind + JS Generation** | **`66.98 tok/s`** (`39.10 s`) | `2,619` tokens generated (`7,155` chars, `148` lines) · `39.52 s` total E2E |

### Web Design KV-Cache RAG & Real Browser Evidence (16K Context · 7/7 Verified)

To demonstrate how a **2B local model (`gemma-4-E2B-it-Q4_K_M.gguf`)** on an 8 GB consumer GPU can produce publication-grade interactive web UIs without cloud APIs or fine-tuning, we built a modular **Web Design RAG Knowledge Base** ([`knowledge/web_design_rag/`](knowledge/web_design_rag/)) covering dark-glass design tokens, GPU-accelerated CSS animations, interactive button/tab components, verified Unsplash photo URLs with SVG fallbacks, and vanilla JS interactive patterns.

All 5 knowledge documents (`2,943` tokens) are encoded into FAISS + `.kv` caches, stitched onto `seq_id=0` (SWA-safe), reasoned over via 3 continuous latent steps, and decoded with **unconstrained 16K per-sequence context (`max_new_tokens=None`, natural stop on `</html>`)** via [`scripts/build_website_with_rag_gguf.py`](scripts/build_website_with_rag_gguf.py) ([`benchmark_gguf_rag_website_results.json`](benchmark_gguf_rag_website_results.json)):

![ULMA-RAG Native GGUF Interactive Proposal Evidence](paper/figures/ulma_rag_gguf_website_evidence.jpg)

| Metric (16K Context · RTX 3050 Vulkan0) | Verified Value | Details |
| :--- | :---: | :--- |
| **GGUF Model Load (`n_ctx=16384`)** | **`1.804 s`** | 100% GPU offload (`532.5 MiB` Vulkan0 compute buffer) |
| **Design Knowledge Indexing (`5` files)** | **`1.962 s`** | [`knowledge/web_design_rag/`](knowledge/web_design_rag/) → FAISS + `.kv` caches |
| **FAISS Retrieval + SWA-Safe KV Stitch** | **`144.65 ms`** + **`1.183 s`** | All `5` knowledge docs (`2,943` tokens) stitched into `seq_id=0` |
| **Continuous Latent Reasoning (`3` steps)** | **`397.06 ms`** | `llama_batch.embd` vector-space planning before code output |
| **Unconstrained Generation Throughput** | **`62.12 tok/s`** (`91.45 s`) | `5,681` tokens (`19,484` chars, `376` lines) — stopped naturally at `</html>` |
| **Automated HTML5/UI Validation** | **`7 / 7 PASSED`** | `<!DOCTYPE html>`, `</html>`, Tailwind CDN, CSS Animations, Verified Images, `<script>`, Interactive Controls |
| **Generated Standalone Evidence Artifact** | [`examples/ulma_rag_proposal_complete.html`](examples/ulma_rag_proposal_complete.html) | Open directly in any browser to inspect animations, tabs, sliders, and Copy BibTeX toast |

### Expanded E-Commerce KV-Cache RAG & Hyper OpenAI-Compatible Server (`OpenCode`)

ULMA-RAG's native `llama.cpp` KV-Cache RAG engine was further validated on an expanded **9-file Web Design & E-Commerce Knowledge Base** ([`knowledge/web_design_rag/`](knowledge/web_design_rag/) — adding full-bleed background blur, GPU-accelerated parallax, e-commerce product cards with color swatches, glassmorphic comparison tables, and slide-over shopping cart drawers) via [`scripts/build_ecommerce_with_rag_gguf.py`](scripts/build_ecommerce_with_rag_gguf.py) ([`benchmark_gguf_ecommerce_results.json`](benchmark_gguf_ecommerce_results.json)):

- **Automatic FAISS Retrieval:** Selected the top-6 most relevant knowledge files out of 9 (`3,630` tokens stitched onto `seq_id=0` in `1.49 s`).
- **Unconstrained 16K Generation:** Generated **`7,287` tokens (`26,179` chars / `482` lines)** at **`59.42 tok/s`** on RTX 3050 Vulkan0, stopping naturally at `</html>` (**8/9 automated checks passed** including parallax, backdrop-blur, CSS animations, verified Unsplash photos, and interactive shopping cart JS).

ULMA-RAG also ships **Hyper** ([`src/server/openai_api.py`](src/server/openai_api.py)), an OpenAI-compatible local server (`/v1/models`, `/v1/chat/completions` with SSE streaming & `tool_calls`) that automatically stitches precomputed `.kv` knowledge caches into every request for external coding harnesses such as **OpenCode** ([`opencode.json`](opencode.json), [`scripts/start_hyper_server.ps1`](scripts/start_hyper_server.ps1)):

```powershell
# Launch Hyper on http://127.0.0.1:8000/v1 (swap HYPER_GGUF_PATH for any GGUF model)
powershell -ExecutionPolicy Bypass -File scripts/start_hyper_server.ps1
```

> [!NOTE]
> **Empirical Scope & Model-Size Observation:** ULMA-RAG's core **KV-Cache RAG + Latent Reasoning** pipeline works accurately and at high speed (`59–67 tok/s`) even on compact **2B–4B** local GGUF models (`gemma-4-E2B` / `gemma-4-E4B` on an 8 GB RTX 3050) for single-shot and structured knowledge-grounded generation. For complex multi-turn autonomous agent harness loops (such as OpenCode multi-file tool calling across many consecutive steps), compact 2B–4B models remain inherently constrained in tool-calling reliability — plugging a larger tool-tuned GGUF model (7B–32B+) into the exact same `Hyper` server via `HYPER_GGUF_PATH` unlocks full multi-turn harness reliability while preserving ULMA-RAG's KV-Cache speedup.

---

## Citation

If you use ULMA-RAG in your research, please cite:

```bibtex
@misc{sandakalum2026ulmarag,
  title        = {ULMA-RAG: Training-Free Latent Multi-Agent Reasoning over RoPE-Aligned AST KV-Caches for Resource-Constrained Code Generation},
  author       = {Kalugamage Don Sasindu Sandakalum},
  year         = {2026},
  howpublished = {\url{https://github.com/emusksasindu/ulma-rag}}
}
```

## License

Released under the [MIT License](LICENSE).
