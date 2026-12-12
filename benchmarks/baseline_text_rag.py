"""Fixed-size text-chunk RAG baseline with discrete 2-agent text handoff."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Any

import faiss
import numpy as np
import torch
import torch.nn.functional as F

from src.core.model_adapter import UniversalModelAdapter

_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".py", ".js", ".ts"})
_IGNORED_DIRS: frozenset[str] = frozenset(
    {".git", "__pycache__", "node_modules", ".venv", "venv", ".ulma_index", "dist", "build"}
)


def chunk_text_fixed(
    text: str,
    chunk_chars: int = 800,
    overlap_chars: int = 100,
) -> list[str]:
    """Split text into fixed-size character chunks with configurable overlap.

    Args:
        text: Input source code or document text.
        chunk_chars: Maximum character length of each chunk (must be > 0).
        overlap_chars: Number of overlapping characters between adjacent chunks
            (must satisfy ``0 <= overlap_chars < chunk_chars``).

    Returns:
        List of non-empty text chunks.
    """
    if chunk_chars <= 0:
        raise ValueError(f"chunk_chars must be > 0, got {chunk_chars}")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError(
            f"overlap_chars must satisfy 0 <= overlap_chars < chunk_chars, "
            f"got overlap_chars={overlap_chars}, chunk_chars={chunk_chars}"
        )
    if not text or not text.strip():
        return []

    step = chunk_chars - overlap_chars
    chunks: list[str] = []
    text_len = len(text)
    start = 0

    while start < text_len:
        end = min(start + chunk_chars, text_len)
        piece = text[start:end]
        if piece.strip():
            chunks.append(piece)
        if end >= text_len:
            break
        start += step

    return chunks


@dataclass
class BaselineRunMetrics:
    """Latency, memory, token, and output metrics for a baseline RAG query."""

    ttft_ms: float
    e2e_ms: float
    peak_vram_gb: float
    prompt_tokens: int
    generated_tokens: int
    output_code: str


class TextChunkRAGBaseline:
    """Standard text-chunk FAISS RAG with discrete 2-agent (Planner -> Coder) text handoff."""

    def __init__(
        self,
        adapter: UniversalModelAdapter,
        chunk_chars: int = 800,
        top_k: int = 4,
        max_new_tokens: int = 128,
    ) -> None:
        if chunk_chars <= 0:
            raise ValueError(f"chunk_chars must be > 0, got {chunk_chars}")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {max_new_tokens}")

        self.adapter = adapter
        self.chunk_chars = chunk_chars
        self.top_k = top_k
        self.max_new_tokens = max_new_tokens

        self._chunks: list[str] = []
        self._chunk_sources: list[str] = []
        self._index: faiss.IndexFlatIP | None = None
        self._dim: int = 0

    @property
    def num_chunks(self) -> int:
        """Return the number of indexed text chunks."""
        return len(self._chunks)

    def _embed_normalized(self, text: str) -> np.ndarray:
        """Compute an L2-normalized float32 embedding vector via the shared backbone."""
        out = self.adapter.encode_text(text, return_kv=False)
        emb = out.embedding.detach().float()
        if emb.ndim == 2:
            emb = emb[0]
        emb = F.normalize(emb, p=2, dim=-1)
        return emb.cpu().numpy().astype(np.float32, copy=False)

    def index_repository(self, root_dir: str | Path) -> int:
        """Read `.py`/`.js`/`.ts` files, split into fixed chunks, and index in FAISS.

        Args:
            root_dir: Repository root directory.

        Returns:
            Total number of indexed chunks.
        """
        root = Path(root_dir)
        if not root.is_dir():
            raise FileNotFoundError(f"Repository directory not found: {root}")

        chunks: list[str] = []
        sources: list[str] = []
        vectors: list[np.ndarray] = []

        for file_path in sorted(root.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
                continue
            if any(part in _IGNORED_DIRS for part in file_path.relative_to(root).parts):
                continue

            try:
                content = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            rel_path = file_path.relative_to(root).as_posix()
            file_chunks = chunk_text_fixed(content, chunk_chars=self.chunk_chars)
            for idx, chunk in enumerate(file_chunks):
                tagged = f"# File: {rel_path} (chunk {idx})\n{chunk}"
                vec = self._embed_normalized(tagged)
                chunks.append(tagged)
                sources.append(rel_path)
                vectors.append(vec)

        self._chunks = chunks
        self._chunk_sources = sources

        if not vectors:
            self._index = None
            self._dim = 0
            return 0

        matrix = np.stack(vectors, axis=0).astype(np.float32, copy=False)
        self._dim = int(matrix.shape[1])
        index = faiss.IndexFlatIP(self._dim)
        index.add(matrix)
        self._index = index
        return len(self._chunks)

    def _retrieve_chunks(self, query: str) -> list[str]:
        """Retrieve top-K text chunks from the FAISS index."""
        if self._index is None or not self._chunks:
            return []

        k = min(self.top_k, len(self._chunks))
        query_vec = self._embed_normalized(query).reshape(1, -1)
        _, indices = self._index.search(query_vec, k)
        retrieved: list[str] = []
        for idx in indices[0]:
            if 0 <= int(idx) < len(self._chunks):
                retrieved.append(self._chunks[int(idx)])
        return retrieved

    def _tokenize_prompt(self, prompt: str, max_length: int = 512) -> torch.Tensor:
        """Tokenize a prompt string into a ``[1, seq_len]`` token ID tensor on the model device."""
        encoded = self.adapter.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        input_ids = encoded["input_ids"]
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        return input_ids.to(self.adapter.device)

    def _decode_ids(self, token_ids: list[int]) -> str:
        """Decode generated token IDs into text, with safe fallback for dummy tokenizers."""
        if not token_ids:
            return ""
        decode_fn = getattr(self.adapter.tokenizer, "decode", None)
        if callable(decode_fn):
            try:
                return str(decode_fn(token_ids, skip_special_tokens=True))
            except TypeError:
                return str(decode_fn(token_ids))
        return " ".join(str(tid) for tid in token_ids)

    @torch.inference_mode()
    def _greedy_generate(
        self,
        prompt: str,
        max_new_tokens: int,
    ) -> tuple[str, int, int, float]:
        """Run greedy autoregressive decoding and return ``(text, prompt_len, gen_len, first_token_ms)``."""
        input_ids = self._tokenize_prompt(prompt)
        prompt_tokens = int(input_ids.shape[1])
        eos_token_id = getattr(self.adapter.tokenizer, "eos_token_id", None)

        generated: list[int] = []
        t_start = time.perf_counter()
        first_token_ms = 0.0

        outputs = self.adapter.model(
            input_ids=input_ids,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values
        next_token = int(torch.argmax(outputs.logits[:, -1, :], dim=-1).item())
        first_token_ms = (time.perf_counter() - t_start) * 1000.0
        generated.append(next_token)

        if eos_token_id is None or next_token != int(eos_token_id):
            for _ in range(max_new_tokens - 1):
                step_input = torch.tensor(
                    [[next_token]],
                    dtype=input_ids.dtype,
                    device=self.adapter.device,
                )
                outputs = self.adapter.model(
                    input_ids=step_input,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = outputs.past_key_values
                next_token = int(torch.argmax(outputs.logits[:, -1, :], dim=-1).item())
                generated.append(next_token)
                if eos_token_id is not None and next_token == int(eos_token_id):
                    break

        decoded = self._decode_ids(generated)
        return decoded, prompt_tokens, len(generated), first_token_ms

    def run_query(self, query: str) -> BaselineRunMetrics:
        """Execute a discrete 2-agent (Planner -> Coder) text-handoff RAG query.

        Args:
            query: Natural-language coding request.

        Returns:
            ``BaselineRunMetrics`` capturing TTFT, E2E latency, peak VRAM,
            token counts, and generated code output.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        use_cuda = torch.cuda.is_available() and self.adapter.device.type == "cuda"
        if use_cuda:
            torch.cuda.reset_peak_memory_stats(self.adapter.device)
            torch.cuda.synchronize(self.adapter.device)

        t0 = time.perf_counter()

        chunks = self._retrieve_chunks(query)
        context_block = "\n\n".join(chunks) if chunks else "# No context retrieved."

        # Agent 1: Discrete Planner generates a natural-language plan from raw chunks.
        planner_budget = max(16, self.max_new_tokens // 2)
        planner_prompt = (
            "You are a software architecture planner.\n"
            f"Context:\n{context_block}\n\n"
            f"Task: {query}\n"
            "Write a concise step-by-step implementation plan:\n"
        )
        plan_text, planner_prompt_tokens, planner_gen_tokens, _ = self._greedy_generate(
            planner_prompt,
            max_new_tokens=planner_budget,
        )

        # Agent 2: Discrete Coder re-ingests raw code chunks + serialized text plan.
        coder_prompt = (
            "You are a senior software engineer.\n"
            f"Context:\n{context_block}\n\n"
            f"Plan:\n{plan_text}\n\n"
            f"Task: {query}\n"
            "Implementation:\n"
        )
        t_before_coder = time.perf_counter()
        output_code, coder_prompt_tokens, coder_gen_tokens, coder_first_token_ms = (
            self._greedy_generate(
                coder_prompt,
                max_new_tokens=self.max_new_tokens,
            )
        )

        if use_cuda:
            torch.cuda.synchronize(self.adapter.device)
            peak_vram_gb = float(
                torch.cuda.max_memory_allocated(self.adapter.device) / (1024**3)
            )
        else:
            peak_vram_gb = 0.0

        e2e_ms = (time.perf_counter() - t0) * 1000.0
        # End-to-end TTFT for the user is retrieval + full discrete planner + coder prefill.
        ttft_ms = (t_before_coder - t0) * 1000.0 + coder_first_token_ms

        return BaselineRunMetrics(
            ttft_ms=round(ttft_ms, 3),
            e2e_ms=round(e2e_ms, 3),
            peak_vram_gb=round(peak_vram_gb, 6),
            prompt_tokens=planner_prompt_tokens + coder_prompt_tokens,
            generated_tokens=planner_gen_tokens + coder_gen_tokens,
            output_code=output_code,
        )
