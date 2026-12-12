"""Unit tests for the native llama.cpp GGUF latent-space adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from src.core.config import ModelConfig
from src.core.llama_cpp_adapter import (
    GGUFEncodeResult,
    GGUFStitchedContext,
    LlamaCppLatentAdapter,
    discover_llama_library,
)


class _MockLlamaCLibrary:
    """Deterministic in-memory stand-in for ``LlamaCLibrary``."""

    def __init__(
        self,
        n_embd: int = 8,
        n_vocab: int = 16,
        eos_id: int = 15,
        logits_schedule: list[np.ndarray] | None = None,
    ) -> None:
        self._n_embd = n_embd
        self._n_vocab = n_vocab
        self._eos_id = eos_id
        self._logits_schedule = list(logits_schedule) if logits_schedule is not None else []
        self._logits_cursor = 0

        self.cleared_seqs: list[int] = []
        self.rope_shifts: list[tuple[int, int, int, int]] = []
        self.copied_seqs: list[tuple[int, int, int, int]] = []
        self.saved_states: list[tuple[Path, int, list[int]]] = []
        self.loaded_states: list[tuple[Path, int, int]] = []
        self.decoded_tokens: list[tuple[list[int], int, int]] = []
        self.decoded_embeddings: list[tuple[np.ndarray, int, int]] = []
        self.freed_contexts: list[Any] = []
        self.freed_models: list[Any] = []

        self._saved_chunk_lengths: dict[Path, int] = {}
        self._step_counter = 0
        self._vocab_pieces: dict[int, str] = {
            1: "alpha",
            2: " beta",
            3: " gamma",
            4: " delta",
            eos_id: "<eos>",
        }

    def register_kv_file(self, path: Path, token_count: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"MOCK_LLAMA_KV")
        self._saved_chunk_lengths[path.resolve()] = token_count

    def tokenize(self, model_ptr: Any, text: str, add_special: bool = True) -> list[int]:
        _ = model_ptr
        words = text.strip().split()
        tokens = [1 + (abs(hash(w)) % (self._n_vocab - 2)) for w in words]
        if add_special:
            tokens = [0, *tokens]
        return tokens

    def detokenize_token(self, model_ptr: Any, token_id: int) -> str:
        _ = model_ptr
        return self._vocab_pieces.get(token_id, f"<tok:{token_id}>")

    def eos_token_id(self, model_ptr: Any) -> int:
        _ = model_ptr
        return self._eos_id

    def n_embd(self, model_ptr: Any) -> int:
        _ = model_ptr
        return self._n_embd

    def n_vocab(self, model_ptr: Any) -> int:
        _ = model_ptr
        return self._n_vocab

    def clear_seq(self, ctx_ptr: Any, seq_id: int) -> None:
        _ = ctx_ptr
        self.cleared_seqs.append(seq_id)

    def shift_seq_rope(self, ctx_ptr: Any, seq_id: int, p0: int, p1: int, delta: int) -> None:
        _ = ctx_ptr
        self.rope_shifts.append((seq_id, p0, p1, delta))

    def copy_seq(self, ctx_ptr: Any, src_seq: int, dst_seq: int, p0: int, p1: int) -> None:
        _ = ctx_ptr
        self.copied_seqs.append((src_seq, dst_seq, p0, p1))

    def save_seq_state(self, ctx_ptr: Any, path: Path, seq_id: int, tokens: list[int]) -> int:
        _ = ctx_ptr
        path.write_bytes(b"SAVED_KV_STATE")
        self._saved_chunk_lengths[path.resolve()] = len(tokens)
        self.saved_states.append((path, seq_id, list(tokens)))
        return 14

    def load_seq_state(self, ctx_ptr: Any, path: Path, dest_seq_id: int, max_tokens: int) -> int:
        _ = ctx_ptr
        self.loaded_states.append((path, dest_seq_id, max_tokens))
        return self._saved_chunk_lengths[path.resolve()]

    def decode_tokens(self, ctx_ptr: Any, tokens: list[int], pos_start: int, seq_id: int) -> None:
        _ = ctx_ptr
        self.decoded_tokens.append((list(tokens), pos_start, seq_id))
        self._step_counter += 1

    def decode_embedding(self, ctx_ptr: Any, embd: np.ndarray, pos: int, seq_id: int) -> None:
        _ = ctx_ptr
        self.decoded_embeddings.append((embd.copy(), pos, seq_id))
        self._step_counter += 1

    def get_last_embedding(self, ctx_ptr: Any, n_embd: int) -> np.ndarray:
        _ = ctx_ptr
        base = np.arange(1, n_embd + 1, dtype=np.float32) + float(self._step_counter)
        return base

    def get_last_logits(self, ctx_ptr: Any, n_vocab: int) -> np.ndarray:
        _ = ctx_ptr
        if self._logits_schedule:
            idx = min(self._logits_cursor, len(self._logits_schedule) - 1)
            self._logits_cursor += 1
            return self._logits_schedule[idx].astype(np.float32, copy=True)
        logits = np.linspace(-1.0, 2.0, n_vocab, dtype=np.float32)
        return logits

    def free_context(self, ctx_ptr: Any) -> None:
        self.freed_contexts.append(ctx_ptr)

    def free_model(self, model_ptr: Any) -> None:
        self.freed_models.append(model_ptr)


def test_discover_llama_library_and_missing_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify explicit path discovery, LLAMA_CPP_LIB env discovery, and FileNotFoundError."""
    explicit_lib = tmp_path / "explicit" / "llama.dll"
    explicit_lib.parent.mkdir(parents=True, exist_ok=True)
    explicit_lib.write_bytes(b"fake-dll")

    assert discover_llama_library(explicit_lib) == explicit_lib.resolve()

    env_lib = tmp_path / "env_dir" / "libllama.so"
    env_lib.parent.mkdir(parents=True, exist_ok=True)
    env_lib.write_bytes(b"fake-so")
    monkeypatch.setenv("LLAMA_CPP_LIB", str(env_lib))
    assert discover_llama_library() == env_lib.resolve()

    monkeypatch.delenv("LLAMA_CPP_LIB", raising=False)
    monkeypatch.setattr("src.core.llama_cpp_adapter.shutil.which", lambda _name: None)
    monkeypatch.setattr("src.core.llama_cpp_adapter.importlib.util.find_spec", lambda _name: None)

    with pytest.raises(FileNotFoundError, match="LLAMA_CPP_LIB"):
        discover_llama_library()

    with pytest.raises(FileNotFoundError, match="explicit path"):
        discover_llama_library(tmp_path / "does_not_exist" / "llama.dll")


def test_backend_factory_validation(tmp_path: Path) -> None:
    """Verify create_adapter rejects invalid backends and missing gguf_path."""
    from src.core.backend_factory import create_adapter

    bad_backend_cfg = ModelConfig(model_id="test-model", backend="unsupported_backend")
    with pytest.raises(ValueError, match="backend|Unsupported"):
        create_adapter(bad_backend_cfg)

    missing_gguf_cfg = ModelConfig(model_id="test-gguf", backend="llama_cpp", gguf_path=None)
    with pytest.raises(ValueError, match="gguf_path"):
        create_adapter(missing_gguf_cfg)

    nonexistent_gguf_cfg = ModelConfig(
        model_id="test-gguf",
        backend="llama_cpp",
        gguf_path=str(tmp_path / "missing_model.gguf"),
    )
    with pytest.raises(FileNotFoundError):
        create_adapter(nonexistent_gguf_cfg)


def test_llama_cpp_encode_and_kv_save(tmp_path: Path) -> None:
    """Verify encode_text produces L2-normalized float32 embeddings and persists KV state."""
    mock_lib = _MockLlamaCLibrary(n_embd=12, n_vocab=32)
    kv_target = tmp_path / "nested" / "kv" / "node_0.bin"

    with LlamaCppLatentAdapter(mock_lib, model_ptr="M", ctx_ptr="C", n_ctx=256) as adapter:
        result = adapter.encode_text("def add(a, b): return a + b", kv_save_path=kv_target)

        assert isinstance(result, GGUFEncodeResult)
        assert result.embedding.dtype == np.float32
        assert result.embedding.shape == (12,)
        assert np.isclose(float(np.linalg.norm(result.embedding)), 1.0, atol=1e-5)
        assert result.kv_path == kv_target
        assert kv_target.is_file()
        assert result.seq_len > 0
        assert len(mock_lib.saved_states) == 1
        saved_path, saved_seq_id, saved_tokens = mock_lib.saved_states[0]
        assert saved_path == kv_target
        assert saved_seq_id == 0
        assert len(saved_tokens) == result.seq_len

        with pytest.raises(ValueError, match="non-empty"):
            adapter.encode_text("   ")

    assert mock_lib.freed_contexts == ["C"]
    assert mock_lib.freed_models == ["M"]


def test_llama_cpp_rope_stitched_kv_offsets(tmp_path: Path) -> None:
    """Verify stitch_ast_kv_caches applies exact cumulative RoPE offsets or skips when disabled."""
    mock_lib = _MockLlamaCLibrary()
    kv1 = tmp_path / "node1.kv"
    kv2 = tmp_path / "node2.kv"
    kv3 = tmp_path / "node3.kv"
    mock_lib.register_kv_file(kv1, 5)
    mock_lib.register_kv_file(kv2, 7)
    mock_lib.register_kv_file(kv3, 4)

    adapter = LlamaCppLatentAdapter(mock_lib, model_ptr="M", ctx_ptr="C", n_ctx=128)
    stitched = adapter.stitch_ast_kv_caches([kv1, kv2, kv3], apply_rope_shift=True)

    assert isinstance(stitched, GGUFStitchedContext)
    assert stitched.total_seq_len == 16
    assert stitched.loaded_nodes == 3
    assert stitched.rope_shifts_applied == [(5, 0), (7, 5), (4, 12)]
    # Chunk 0 has offset 0 (no shift call); chunks 1 and 2 are shifted by 5 and 12.
    assert mock_lib.rope_shifts == [
        (1, 0, 7, 5),
        (1, 0, 4, 12),
    ]
    assert mock_lib.copied_seqs == [
        (1, 0, 0, 5),
        (1, 0, 5, 12),
        (1, 0, 12, 16),
    ]

    mock_lib.rope_shifts.clear()
    stitched_no_rope = adapter.stitch_ast_kv_caches([kv1, kv2, kv3], apply_rope_shift=False)
    assert stitched_no_rope.total_seq_len == 16
    assert stitched_no_rope.rope_shifts_applied == [(5, 0), (7, 0), (4, 0)]
    assert mock_lib.rope_shifts == []

    with pytest.raises(ValueError, match="non-empty"):
        adapter.stitch_ast_kv_caches([])

    with pytest.raises(FileNotFoundError):
        adapter.stitch_ast_kv_caches([tmp_path / "missing.kv"])


def test_llama_cpp_latent_steps_via_batch_embd() -> None:
    """Verify run_latent_steps injects continuous latent vectors via decode_embedding only."""
    mock_lib = _MockLlamaCLibrary(n_embd=10, n_vocab=24)
    adapter = LlamaCppLatentAdapter(mock_lib, model_ptr="M", ctx_ptr="C", n_ctx=128)

    latents, final_seq_len = adapter.run_latent_steps(
        query="trace authentication flow",
        latent_steps=4,
        temperature=0.7,
        top_k=8,
    )

    # Exactly one decode_tokens call for the query, zero during latent reasoning steps.
    assert len(mock_lib.decoded_tokens) == 1
    query_token_count = len(mock_lib.decoded_tokens[0][0])

    assert len(mock_lib.decoded_embeddings) == 4
    expected_positions = [query_token_count + i for i in range(4)]
    actual_positions = [pos for _, pos, _ in mock_lib.decoded_embeddings]
    assert actual_positions == expected_positions
    assert all(seq_id == 0 for _, _, seq_id in mock_lib.decoded_embeddings)

    assert latents.shape == (4, 10)
    assert latents.dtype == np.float32
    norms = np.linalg.norm(latents, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert final_seq_len == query_token_count + 4


def test_llama_cpp_generate_with_repetition_penalty_and_eos() -> None:
    """Verify autoregressive decoding applies repetition penalty and halts cleanly on EOS."""
    n_vocab = 16
    eos_id = 15

    # Step 0: token 1 has highest logit (4.0) vs token 2 (3.0) -> emits token 1 ("alpha")
    step0 = np.full(n_vocab, -10.0, dtype=np.float32)
    step0[1] = 4.0
    step0[2] = 3.0

    # Step 1: identical raw logits, but repetition_penalty=2.0 divides token 1 (4.0 -> 2.0),
    # so token 2 (3.0) wins -> emits token 2 (" beta")
    step1 = np.full(n_vocab, -10.0, dtype=np.float32)
    step1[1] = 4.0
    step1[2] = 3.0

    # Step 2: EOS wins -> stops immediately without emitting <eos>
    step2 = np.full(n_vocab, -10.0, dtype=np.float32)
    step2[eos_id] = 10.0

    mock_lib = _MockLlamaCLibrary(
        n_embd=8,
        n_vocab=n_vocab,
        eos_id=eos_id,
        logits_schedule=[step0, step1, step2],
    )
    adapter = LlamaCppLatentAdapter(mock_lib, model_ptr="M", ctx_ptr="C", n_ctx=128)

    output = adapter.generate_from_active_kv(
        instruction="Summarize:",
        max_new_tokens=10,
        temperature=0.0,
        repetition_penalty=2.0,
    )

    assert output == "alpha beta"
    # 1 instruction decode + 2 generated token decodes (EOS is not decoded)
    assert len(mock_lib.decoded_tokens) == 3
    assert mock_lib.decoded_tokens[1][0] == [1]
    assert mock_lib.decoded_tokens[2][0] == [2]

    with pytest.raises(ValueError, match="max_new_tokens"):
        adapter.generate_from_active_kv("hi", max_new_tokens=0)
    with pytest.raises(ValueError, match="temperature"):
        adapter.generate_from_active_kv("hi", temperature=-0.1)
    with pytest.raises(ValueError, match="repetition_penalty"):
        adapter.generate_from_active_kv("hi", repetition_penalty=0.5)


def test_llama_cpp_swa_multichunk_stitching(tmp_path: Path) -> None:
    """Verify hybrid SWA models (e.g. Gemma-4) load chunk 0 into seq_id=0 and append chunks 1+ without seq_cp."""

    class _SWAMockLib(_MockLlamaCLibrary):
        def has_sliding_window_attention(self, model_ptr: Any) -> bool:
            _ = model_ptr
            return True

        def load_seq_state_with_tokens(
            self, ctx_ptr: Any, path: Path, dest_seq_id: int, max_tokens: int
        ) -> tuple[int, list[int]]:
            count = self.load_seq_state(ctx_ptr, path, dest_seq_id, max_tokens)
            return count, list(range(10, 10 + count))

    mock_lib = _SWAMockLib()
    kv1 = tmp_path / "swa_node1.kv"
    kv2 = tmp_path / "swa_node2.kv"
    mock_lib.register_kv_file(kv1, 6)
    mock_lib.register_kv_file(kv2, 4)

    adapter = LlamaCppLatentAdapter(mock_lib, model_ptr="M", ctx_ptr="C", n_ctx=128)
    stitched = adapter.stitch_ast_kv_caches([kv1, kv2], apply_rope_shift=True)

    assert stitched.total_seq_len == 10
    assert stitched.loaded_nodes == 2
    assert stitched.rope_shifts_applied == [(6, 0), (4, 6)]
    # Zero copy_seq calls on SWA models (avoids GGML_ASSERT(is_full))
    assert mock_lib.copied_seqs == []
    # Chunk 0 loaded directly into seq_id=0; chunk 1 decoded onto seq_id=0 at pos_start=6
    assert mock_lib.loaded_states[0][1] == 0
    assert mock_lib.decoded_tokens == [([10, 11, 12, 13], 6, 0)]
