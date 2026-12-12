"""Native llama.cpp C-API adapter for GGUF latent-space reasoning and KV-cache stitching."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.core.config import HardwareBudgetConfig, ModelConfig


@dataclass(slots=True)
class GGUFEncodeResult:
    """Result of encoding a text segment through the GGUF llama.cpp backend."""

    embedding: np.ndarray
    kv_path: Path | None
    seq_len: int


@dataclass(slots=True)
class GGUFStitchedContext:
    """Summary of multi-node AST KV-cache stitching with optional RoPE position shifts."""

    total_seq_len: int
    loaded_nodes: int
    rope_shifts_applied: list[tuple[int, int]]


def _platform_library_names() -> tuple[str, ...]:
    """Return candidate shared-library filenames for the current operating system."""
    if sys.platform == "win32":
        return ("llama.dll",)
    if sys.platform == "darwin":
        return ("libllama.dylib",)
    return ("libllama.so",)


def _resolve_library_candidate(candidate: Path, lib_names: tuple[str, ...]) -> Path | None:
    """Resolve a file or directory candidate to an existing shared library path."""
    if candidate.is_file():
        return candidate.resolve()
    if candidate.is_dir():
        for name in lib_names:
            direct = candidate / name
            if direct.is_file():
                return direct.resolve()
            nested_lib = candidate / "lib" / name
            if nested_lib.is_file():
                return nested_lib.resolve()
    return None


def discover_llama_library(explicit_path: str | Path | None = None) -> Path:
    """Locate the native llama.cpp shared library across explicit, env, PATH, and package locations.

    Search order:
      1. ``explicit_path`` (if provided)
      2. ``LLAMA_CPP_LIB`` environment variable
      3. Sibling directory of ``llama-cli`` or ``llama-server`` on ``PATH``
      4. Installed ``llama_cpp`` Python package directory

    Raises:
        FileNotFoundError: If no native llama.cpp shared library can be found.
    """
    lib_names = _platform_library_names()
    checked: list[str] = []

    if explicit_path is not None:
        explicit = Path(explicit_path)
        resolved = _resolve_library_candidate(explicit, lib_names)
        if resolved is not None:
            return resolved
        checked.append(f"explicit_path={explicit}")
        raise FileNotFoundError(
            f"Native llama.cpp shared library not found at explicit path '{explicit}'. "
            f"Expected one of {lib_names}. Set LLAMA_CPP_LIB or install llama.cpp binaries "
            f"(e.g. `winget install ggml.llamacpp` / build llama.cpp with -DBUILD_SHARED_LIBS=ON)."
        )

    env_path = os.environ.get("LLAMA_CPP_LIB")
    if env_path:
        env_candidate = Path(env_path)
        resolved = _resolve_library_candidate(env_candidate, lib_names)
        if resolved is not None:
            return resolved
        checked.append(f"LLAMA_CPP_LIB={env_path}")

    for binary_name in ("llama-cli", "llama-server"):
        binary = shutil.which(binary_name)
        if binary is not None:
            bin_dir = Path(binary).resolve().parent
            resolved = _resolve_library_candidate(bin_dir, lib_names)
            if resolved is not None:
                return resolved
            parent_lib = _resolve_library_candidate(bin_dir.parent / "lib", lib_names)
            if parent_lib is not None:
                return parent_lib
            checked.append(f"{binary_name} sibling ({bin_dir})")

    spec = importlib.util.find_spec("llama_cpp")
    if spec is not None:
        search_roots: list[Path] = []
        if spec.submodule_search_locations:
            search_roots.extend(Path(loc) for loc in spec.submodule_search_locations)
        elif spec.origin is not None:
            search_roots.append(Path(spec.origin).resolve().parent)

        for root in search_roots:
            resolved = _resolve_library_candidate(root, lib_names)
            if resolved is not None:
                return resolved
            checked.append(f"llama_cpp package ({root})")

    checked_summary = ", ".join(checked) if checked else "none"
    raise FileNotFoundError(
        f"Could not locate native llama.cpp shared library ({', '.join(lib_names)}). "
        f"Checked: {checked_summary}. "
        f"Install llama.cpp with shared libraries enabled (`llama-cli` / `llama-server`), "
        f"install `llama-cpp-python`, or set the `LLAMA_CPP_LIB` environment variable to the "
        f"full path of {lib_names[0]}."
    )


class LlamaBatch(ctypes.Structure):
    """ctypes binding for ``struct llama_batch`` supporting both tokens and continuous embeddings."""

    _fields_ = [
        ("n_tokens", ctypes.c_int32),
        ("token", ctypes.POINTER(ctypes.c_int32)),
        ("embd", ctypes.POINTER(ctypes.c_float)),
        ("pos", ctypes.POINTER(ctypes.c_int32)),
        ("n_seq_id", ctypes.POINTER(ctypes.c_int32)),
        ("seq_id", ctypes.POINTER(ctypes.POINTER(ctypes.c_int32))),
        ("logits", ctypes.POINTER(ctypes.c_int8)),
    ]


class LlamaModelParams(ctypes.Structure):
    """ctypes binding for ``struct llama_model_params`` (modern llama.cpp ABI)."""

    _fields_ = [
        ("devices", ctypes.c_void_p),
        ("tensor_buft_overrides", ctypes.c_void_p),
        ("n_gpu_layers", ctypes.c_int32),
        ("split_mode", ctypes.c_int32),
        ("main_gpu", ctypes.c_int32),
        ("tensor_split", ctypes.POINTER(ctypes.c_float)),
        ("progress_callback", ctypes.c_void_p),
        ("progress_callback_user_data", ctypes.c_void_p),
        ("kv_overrides", ctypes.c_void_p),
        ("vocab_only", ctypes.c_bool),
        ("use_mmap", ctypes.c_bool),
        ("use_direct_io", ctypes.c_bool),
        ("use_mlock", ctypes.c_bool),
        ("check_tensors", ctypes.c_bool),
        ("use_extra_bufts", ctypes.c_bool),
        ("no_host", ctypes.c_bool),
        ("no_alloc", ctypes.c_bool),
        ("_reserved", ctypes.c_byte * 32),
    ]


class LlamaContextParams(ctypes.Structure):
    """ctypes binding for ``struct llama_context_params`` (minimal ABI-compatible prefix)."""

    _fields_ = [
        ("n_ctx", ctypes.c_uint32),
        ("n_batch", ctypes.c_uint32),
        ("n_ubatch", ctypes.c_uint32),
        ("n_seq_max", ctypes.c_uint32),
        ("n_threads", ctypes.c_int32),
        ("n_threads_batch", ctypes.c_int32),
        ("rope_scaling_type", ctypes.c_int32),
        ("pooling_type", ctypes.c_int32),
        ("attention_type", ctypes.c_int32),
        ("rope_freq_base", ctypes.c_float),
        ("rope_freq_scale", ctypes.c_float),
        ("yarn_ext_factor", ctypes.c_float),
        ("yarn_attn_factor", ctypes.c_float),
        ("yarn_beta_fast", ctypes.c_float),
        ("yarn_beta_slow", ctypes.c_float),
        ("yarn_orig_ctx", ctypes.c_uint32),
        ("defrag_thold", ctypes.c_float),
        ("cb_eval", ctypes.c_void_p),
        ("cb_eval_user_data", ctypes.c_void_p),
        ("type_k", ctypes.c_int32),
        ("type_v", ctypes.c_int32),
        ("abort_callback", ctypes.c_void_p),
        ("abort_callback_user_data", ctypes.c_void_p),
        ("embeddings", ctypes.c_bool),
        ("offload_kqv", ctypes.c_bool),
        ("no_perf", ctypes.c_bool),
        ("op_offload", ctypes.c_bool),
        ("swa_full", ctypes.c_bool),
        ("kv_unified", ctypes.c_bool),
        ("_reserved", ctypes.c_byte * 64),
    ]


class LlamaCLibrary:
    """Thin ctypes wrapper around the native llama.cpp C API."""

    def __init__(self, lib_path: str | Path) -> None:
        self.lib_path = Path(lib_path).resolve()
        if not self.lib_path.is_file():
            raise FileNotFoundError(f"llama.cpp shared library does not exist: {self.lib_path}")

        self._dll_dir_handle: Any = None
        if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
            self._dll_dir_handle = os.add_dll_directory(str(self.lib_path.parent))

        self._lib = ctypes.CDLL(str(self.lib_path))
        self._configure_signatures()

        # Load dynamic ggml GPU/CPU backend plugins (ggml-vulkan, ggml-cuda, ggml-cpu)
        ggml_name = "ggml.dll" if sys.platform == "win32" else (
            "libggml.dylib" if sys.platform == "darwin" else "libggml.so"
        )
        ggml_path = self.lib_path.parent / ggml_name
        if ggml_path.is_file():
            try:
                ggml_lib = ctypes.CDLL(str(ggml_path))
                load_from_path = getattr(ggml_lib, "ggml_backend_load_all_from_path", None)
                if load_from_path is not None:
                    load_from_path.argtypes = [ctypes.c_char_p]
                    load_from_path.restype = None
                    load_from_path(str(self.lib_path.parent).encode("utf-8"))
                else:
                    load_all = getattr(ggml_lib, "ggml_backend_load_all", None)
                    if load_all is not None:
                        load_all.argtypes = []
                        load_all.restype = None
                        load_all()
            except OSError:
                pass

        backend_init = self._get_optional_fn("llama_backend_init")
        if backend_init is not None:
            backend_init()

    def _get_optional_fn(self, name: str) -> Any | None:
        """Retrieve an optional exported C symbol if present in the loaded shared library."""
        return getattr(self._lib, name, None)

    def _get_required_fn(self, *names: str) -> Any:
        """Return the first available C symbol from ``names`` or raise ``AttributeError``."""
        for name in names:
            fn = getattr(self._lib, name, None)
            if fn is not None:
                return fn
        raise AttributeError(
            f"None of the expected llama.cpp C symbols {names} were found in {self.lib_path}"
        )

    def _configure_signatures(self) -> None:
        """Declare ctypes argtypes/restype for all used llama.cpp C-API functions."""
        fn = self._get_optional_fn("llama_model_default_params")
        if fn is not None:
            fn.argtypes = []
            fn.restype = LlamaModelParams

        fn = self._get_optional_fn("llama_context_default_params")
        if fn is not None:
            fn.argtypes = []
            fn.restype = LlamaContextParams

        for name in ("llama_model_load_from_file", "llama_load_model_from_file"):
            fn = self._get_optional_fn(name)
            if fn is not None:
                fn.argtypes = [ctypes.c_char_p, LlamaModelParams]
                fn.restype = ctypes.c_void_p

        for name in ("llama_init_from_model", "llama_new_context_with_model"):
            fn = self._get_optional_fn(name)
            if fn is not None:
                fn.argtypes = [ctypes.c_void_p, LlamaContextParams]
                fn.restype = ctypes.c_void_p

        for name in ("llama_model_free", "llama_free_model"):
            fn = self._get_optional_fn(name)
            if fn is not None:
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = None

        fn = self._get_optional_fn("llama_free")
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = None

        fn = self._get_optional_fn("llama_model_get_vocab")
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_void_p

        fn = self._get_optional_fn("llama_tokenize")
        if fn is not None:
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.c_bool,
                ctypes.c_bool,
            ]
            fn.restype = ctypes.c_int32

        fn = self._get_optional_fn("llama_token_to_piece")
        if fn is not None:
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int32,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_bool,
            ]
            fn.restype = ctypes.c_int32

        for name in ("llama_vocab_eos", "llama_token_eos"):
            fn = self._get_optional_fn(name)
            if fn is not None:
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = ctypes.c_int32

        for name in ("llama_model_n_embd", "llama_n_embd"):
            fn = self._get_optional_fn(name)
            if fn is not None:
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = ctypes.c_int32

        for name in ("llama_vocab_n_tokens", "llama_n_vocab"):
            fn = self._get_optional_fn(name)
            if fn is not None:
                fn.argtypes = [ctypes.c_void_p]
                fn.restype = ctypes.c_int32

        fn = self._get_optional_fn("llama_get_memory")
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.c_void_p

        for name in ("llama_memory_seq_rm", "llama_kv_cache_seq_rm"):
            fn = self._get_optional_fn(name)
            if fn is not None:
                fn.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
                fn.restype = ctypes.c_bool

        for name in ("llama_memory_seq_add", "llama_kv_cache_seq_add"):
            fn = self._get_optional_fn(name)
            if fn is not None:
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                ]
                fn.restype = None

        for name in ("llama_memory_seq_cp", "llama_kv_cache_seq_cp"):
            fn = self._get_optional_fn(name)
            if fn is not None:
                fn.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                    ctypes.c_int32,
                ]
                fn.restype = None

        fn = self._get_optional_fn("llama_state_seq_save_file")
        if fn is not None:
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_size_t,
            ]
            fn.restype = ctypes.c_size_t

        fn = self._get_optional_fn("llama_state_seq_load_file")
        if fn is not None:
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            fn.restype = ctypes.c_size_t

        fn = self._get_optional_fn("llama_decode")
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, LlamaBatch]
            fn.restype = ctypes.c_int32

        fn = self._get_optional_fn("llama_get_embeddings_ith")
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            fn.restype = ctypes.POINTER(ctypes.c_float)

        fn = self._get_optional_fn("llama_get_embeddings")
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.POINTER(ctypes.c_float)

        fn = self._get_optional_fn("llama_get_logits_ith")
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            fn.restype = ctypes.POINTER(ctypes.c_float)

        fn = self._get_optional_fn("llama_get_logits")
        if fn is not None:
            fn.argtypes = [ctypes.c_void_p]
            fn.restype = ctypes.POINTER(ctypes.c_float)

    def _vocab_or_model_handle(self, model_ptr: Any) -> Any:
        """Return ``llama_model_get_vocab(model)`` on newer llama.cpp builds, else ``model_ptr``."""
        get_vocab = self._get_optional_fn("llama_model_get_vocab")
        if get_vocab is not None:
            return get_vocab(model_ptr)
        return model_ptr

    def _memory_or_ctx_handle(self, ctx_ptr: Any, modern_name: str, legacy_name: str) -> tuple[Any, Any]:
        """Resolve modern ``llama_memory_*`` + ``llama_get_memory`` or legacy ``llama_kv_cache_*``."""
        modern_fn = self._get_optional_fn(modern_name)
        get_mem = self._get_optional_fn("llama_get_memory")
        if modern_fn is not None and get_mem is not None:
            return modern_fn, get_mem(ctx_ptr)
        legacy_fn = self._get_required_fn(legacy_name)
        return legacy_fn, ctx_ptr

    def load_model(self, gguf_path: Path, n_gpu_layers: int = -1) -> Any:
        """Load a GGUF model from disk and return an opaque ``llama_model*`` pointer."""
        path = Path(gguf_path)
        if not path.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {path}")

        default_params_fn = self._get_required_fn("llama_model_default_params")
        params = default_params_fn()
        params.n_gpu_layers = int(n_gpu_layers)

        load_fn = self._get_required_fn("llama_model_load_from_file", "llama_load_model_from_file")
        model_ptr = load_fn(str(path).encode("utf-8"), params)
        if not model_ptr:
            raise RuntimeError(f"llama.cpp failed to load GGUF model: {path}")
        return model_ptr

    def create_context(self, model_ptr: Any, n_ctx: int = 8192, embeddings: bool = True) -> Any:
        """Create a ``llama_context*`` for ``model_ptr`` with embedding extraction enabled."""
        if n_ctx <= 0:
            raise ValueError(f"n_ctx must be positive, got {n_ctx}")

        default_ctx_fn = self._get_required_fn("llama_context_default_params")
        params = default_ctx_fn()
        # Reserve n_ctx per sequence across n_seq_max=2 (seq_id=0 active + seq_id=1 staging)
        params.n_ctx = int(n_ctx) * 2
        params.n_batch = max(512, min(int(n_ctx), 2048))
        params.n_seq_max = 2

        init_fn = self._get_required_fn("llama_init_from_model", "llama_new_context_with_model")
        ctx_ptr = init_fn(model_ptr, params)
        if not ctx_ptr:
            raise RuntimeError("llama.cpp failed to initialize context from model")

        set_emb_fn = self._get_optional_fn("llama_set_embeddings")
        if set_emb_fn is not None:
            set_emb_fn.argtypes = [ctypes.c_void_p, ctypes.c_bool]
            set_emb_fn.restype = None
            set_emb_fn(ctx_ptr, bool(embeddings))
        return ctx_ptr

    def tokenize(self, model_ptr: Any, text: str, add_special: bool = True) -> list[int]:
        """Tokenize UTF-8 ``text`` into llama.cpp token IDs."""
        encoded = text.encode("utf-8")
        handle = self._vocab_or_model_handle(model_ptr)
        tokenize_fn = self._get_required_fn("llama_tokenize")

        max_tokens = max(len(encoded) + 16, 32)
        buf = (ctypes.c_int32 * max_tokens)()
        count = tokenize_fn(handle, encoded, len(encoded), buf, max_tokens, bool(add_special), True)
        if count < 0:
            needed = -count
            buf = (ctypes.c_int32 * needed)()
            count = tokenize_fn(handle, encoded, len(encoded), buf, needed, bool(add_special), True)
            if count < 0:
                raise RuntimeError(f"llama_tokenize failed with status {count}")
        return [int(buf[i]) for i in range(count)]

    def detokenize_token(self, model_ptr: Any, token_id: int) -> str:
        """Convert a single token ID back to its UTF-8 text piece."""
        handle = self._vocab_or_model_handle(model_ptr)
        piece_fn = self._get_required_fn("llama_token_to_piece")

        buf_size = 128
        buf = ctypes.create_string_buffer(buf_size)
        written = piece_fn(handle, int(token_id), buf, buf_size, 0, False)
        if written < 0:
            needed = -written + 1
            buf = ctypes.create_string_buffer(needed)
            written = piece_fn(handle, int(token_id), buf, needed, 0, False)
            if written < 0:
                raise RuntimeError(f"llama_token_to_piece failed for token {token_id}")
        return buf.raw[:written].decode("utf-8", errors="replace")

    def eos_token_id(self, model_ptr: Any) -> int:
        """Return the model's end-of-sequence token ID."""
        handle = self._vocab_or_model_handle(model_ptr)
        eos_fn = self._get_required_fn("llama_vocab_eos", "llama_token_eos")
        return int(eos_fn(handle))

    def is_eog_token(self, model_ptr: Any, token_id: int) -> bool:
        """Return True if ``token_id`` is any end-of-generation token (EOS, EOT, etc.)."""
        handle = self._vocab_or_model_handle(model_ptr)
        eog_fn = self._get_optional_fn("llama_vocab_is_eog") or self._get_optional_fn("llama_token_is_eog")
        if eog_fn is not None:
            eog_fn.argtypes = [ctypes.c_void_p, ctypes.c_int32]
            eog_fn.restype = ctypes.c_bool
            return bool(eog_fn(handle, int(token_id)))
        return int(token_id) == self.eos_token_id(model_ptr)

    def n_embd(self, model_ptr: Any) -> int:
        """Return the hidden embedding dimension of the model."""
        embd_fn = self._get_required_fn("llama_model_n_embd", "llama_n_embd")
        return int(embd_fn(model_ptr))

    def n_vocab(self, model_ptr: Any) -> int:
        """Return the vocabulary size of the model."""
        handle = self._vocab_or_model_handle(model_ptr)
        vocab_fn = self._get_required_fn("llama_vocab_n_tokens", "llama_n_vocab")
        return int(vocab_fn(handle))

    def clear_seq(self, ctx_ptr: Any, seq_id: int) -> None:
        """Remove all KV-cache entries belonging to ``seq_id``."""
        fn, handle = self._memory_or_ctx_handle(ctx_ptr, "llama_memory_seq_rm", "llama_kv_cache_seq_rm")
        fn(handle, int(seq_id), -1, -1)

    def shift_seq_rope(self, ctx_ptr: Any, seq_id: int, p0: int, p1: int, delta: int) -> None:
        """Apply an in-place RoPE position shift of ``delta`` to positions ``[p0, p1)``."""
        fn, handle = self._memory_or_ctx_handle(ctx_ptr, "llama_memory_seq_add", "llama_kv_cache_seq_add")
        fn(handle, int(seq_id), int(p0), int(p1), int(delta))

    def copy_seq(self, ctx_ptr: Any, src_seq: int, dst_seq: int, p0: int, p1: int) -> None:
        """Copy KV-cache entries in ``[p0, p1)`` from ``src_seq`` into ``dst_seq``."""
        fn, handle = self._memory_or_ctx_handle(ctx_ptr, "llama_memory_seq_cp", "llama_kv_cache_seq_cp")
        fn(handle, int(src_seq), int(dst_seq), int(p0), int(p1))

    def save_seq_state(self, ctx_ptr: Any, path: Path, seq_id: int, tokens: list[int]) -> int:
        """Persist KV-cache state for ``seq_id`` and its token list to ``path``."""
        save_fn = self._get_required_fn("llama_state_seq_save_file")
        n_tokens = len(tokens)
        token_arr = (ctypes.c_int32 * n_tokens)(*tokens)
        bytes_written = int(save_fn(ctx_ptr, str(path).encode("utf-8"), int(seq_id), token_arr, n_tokens))
        if bytes_written <= 0:
            raise RuntimeError(f"llama_state_seq_save_file failed to write KV state to {path}")
        return bytes_written

    def has_sliding_window_attention(self, model_ptr: Any) -> bool:
        """Return True if the GGUF model metadata declares Sliding Window Attention (SWA)."""
        if not model_ptr:
            return False
        count_fn = self._get_optional_fn("llama_model_meta_count")
        key_fn = self._get_optional_fn("llama_model_meta_key_by_index")
        if count_fn is None or key_fn is None:
            return False

        count_fn.argtypes = [ctypes.c_void_p]
        count_fn.restype = ctypes.c_int32
        key_fn.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
        key_fn.restype = ctypes.c_int32

        n_meta = int(count_fn(model_ptr))
        buf = ctypes.create_string_buffer(256)
        for idx in range(max(0, n_meta)):
            length = int(key_fn(model_ptr, idx, buf, len(buf)))
            if length > 0:
                key = buf.value.decode("utf-8", errors="ignore")
                if key.endswith(".attention.sliding_window"):
                    return True
        return False

    def load_seq_state_with_tokens(
        self,
        ctx_ptr: Any,
        path: Path,
        dest_seq_id: int,
        max_tokens: int,
    ) -> tuple[int, list[int]]:
        """Load persisted KV-cache state from ``path`` into ``dest_seq_id`` and return ``(count, tokens)``."""
        if max_tokens <= 0:
            raise ValueError(f"max_tokens must be positive, got {max_tokens}")
        load_fn = self._get_required_fn("llama_state_seq_load_file")
        token_arr = (ctypes.c_int32 * max_tokens)()
        token_count = ctypes.c_size_t(0)
        bytes_read = int(
            load_fn(
                ctx_ptr,
                str(path).encode("utf-8"),
                int(dest_seq_id),
                token_arr,
                int(max_tokens),
                ctypes.byref(token_count),
            )
        )
        if bytes_read <= 0:
            raise RuntimeError(f"llama_state_seq_load_file failed to read KV state from {path}")
        count = int(token_count.value)
        return count, [int(token_arr[i]) for i in range(count)]

    def load_seq_state(self, ctx_ptr: Any, path: Path, dest_seq_id: int, max_tokens: int) -> int:
        """Load persisted KV-cache state from ``path`` into ``dest_seq_id`` and return token count."""
        count, _ = self.load_seq_state_with_tokens(ctx_ptr, path, dest_seq_id, max_tokens)
        return count

    def decode_tokens(
        self,
        ctx_ptr: Any,
        tokens: list[int],
        pos_start: int,
        seq_id: int,
        max_batch_size: int = 512,
    ) -> None:
        """Decode discrete token IDs starting at ``pos_start`` on ``seq_id``, chunking by ``max_batch_size``."""
        if not tokens:
            raise ValueError("tokens must be non-empty for decode_tokens")

        decode_fn = self._get_required_fn("llama_decode")
        chunk_limit = max(1, int(max_batch_size))
        total = len(tokens)
        seq_id_val = (ctypes.c_int32 * 1)(int(seq_id))

        for start in range(0, total, chunk_limit):
            chunk = tokens[start : start + chunk_limit]
            n = len(chunk)
            is_final_chunk = (start + n) >= total
            token_arr = (ctypes.c_int32 * n)(*chunk)
            pos_arr = (ctypes.c_int32 * n)(*(pos_start + start + i for i in range(n)))
            n_seq_arr = (ctypes.c_int32 * n)(*([1] * n))
            seq_ptrs = (ctypes.POINTER(ctypes.c_int32) * n)(*([seq_id_val] * n))
            logits_flags = ([0] * (n - 1) + [1]) if is_final_chunk else ([0] * n)
            logits_arr = (ctypes.c_int8 * n)(*logits_flags)

            batch = LlamaBatch(
                n_tokens=n,
                token=token_arr,
                embd=None,
                pos=pos_arr,
                n_seq_id=n_seq_arr,
                seq_id=seq_ptrs,
                logits=logits_arr,
            )
            rc = int(decode_fn(ctx_ptr, batch))
            if rc != 0:
                raise RuntimeError(f"llama_decode (tokens) failed with error code {rc}")

    def decode_embedding(self, ctx_ptr: Any, embd: np.ndarray, pos: int, seq_id: int) -> None:
        """Inject a single continuous latent vector via ``llama_batch.embd`` at ``pos``."""
        vec = np.ascontiguousarray(embd, dtype=np.float32).reshape(-1)
        if vec.size == 0:
            raise ValueError("embd must be non-empty for decode_embedding")

        decode_fn = self._get_required_fn("llama_decode")
        pos_arr = (ctypes.c_int32 * 1)(int(pos))
        n_seq_arr = (ctypes.c_int32 * 1)(1)
        seq_id_val = (ctypes.c_int32 * 1)(int(seq_id))
        seq_ptrs = (ctypes.POINTER(ctypes.c_int32) * 1)(seq_id_val)
        logits_arr = (ctypes.c_int8 * 1)(1)

        batch = LlamaBatch(
            n_tokens=1,
            token=None,
            embd=vec.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            pos=pos_arr,
            n_seq_id=n_seq_arr,
            seq_id=seq_ptrs,
            logits=logits_arr,
        )
        rc = int(decode_fn(ctx_ptr, batch))
        if rc != 0:
            raise RuntimeError(f"llama_decode (embedding) failed with error code {rc}")

    def get_last_embedding(self, ctx_ptr: Any, n_embd: int) -> np.ndarray:
        """Extract the last decoded position's hidden embedding as a ``float32`` numpy array."""
        if n_embd <= 0:
            raise ValueError(f"n_embd must be positive, got {n_embd}")

        ptr = None
        embd_ith = self._get_optional_fn("llama_get_embeddings_ith")
        if embd_ith is not None:
            ptr = embd_ith(ctx_ptr, -1)
        if not ptr:
            embd_fn = self._get_required_fn("llama_get_embeddings")
            ptr = embd_fn(ctx_ptr)
        if not ptr:
            raise RuntimeError("llama.cpp returned null embedding pointer; ensure embeddings=True")

        arr = np.ctypeslib.as_array(ptr, shape=(n_embd,))
        return np.array(arr, dtype=np.float32, copy=True)

    def get_last_logits(self, ctx_ptr: Any, n_vocab: int) -> np.ndarray:
        """Extract the last decoded position's vocabulary logits as a ``float32`` numpy array."""
        if n_vocab <= 0:
            raise ValueError(f"n_vocab must be positive, got {n_vocab}")

        ptr = None
        logits_ith = self._get_optional_fn("llama_get_logits_ith")
        if logits_ith is not None:
            ptr = logits_ith(ctx_ptr, -1)
        if not ptr:
            logits_fn = self._get_required_fn("llama_get_logits")
            ptr = logits_fn(ctx_ptr)
        if not ptr:
            raise RuntimeError("llama.cpp returned null logits pointer")

        arr = np.ctypeslib.as_array(ptr, shape=(n_vocab,))
        return np.array(arr, dtype=np.float32, copy=True)

    def free_context(self, ctx_ptr: Any) -> None:
        """Release a ``llama_context*`` handle."""
        if ctx_ptr:
            free_fn = self._get_required_fn("llama_free")
            free_fn(ctx_ptr)

    def free_model(self, model_ptr: Any) -> None:
        """Release a ``llama_model*`` handle."""
        if model_ptr:
            free_fn = self._get_required_fn("llama_model_free", "llama_free_model")
            free_fn(model_ptr)


class LlamaCppLatentAdapter:
    """High-level GGUF latent-space reasoning and RoPE KV-cache stitching adapter."""

    def __init__(
        self,
        lib: Any,
        model_ptr: Any,
        ctx_ptr: Any,
        n_ctx: int = 8192,
        model_id: str = "gguf",
    ) -> None:
        if n_ctx <= 0:
            raise ValueError(f"n_ctx must be positive, got {n_ctx}")
        self.lib = lib
        self.model_ptr = model_ptr
        self.ctx_ptr = ctx_ptr
        self.n_ctx = int(n_ctx)
        self.model_id = model_id
        self._active_seq_len: int = 0
        self._closed: bool = False

    @classmethod
    def from_gguf(
        cls,
        model_config: ModelConfig,
        hardware_config: HardwareBudgetConfig | None = None,
    ) -> "LlamaCppLatentAdapter":
        """Load a GGUF model via native llama.cpp C library from ``ModelConfig``."""
        _ = hardware_config
        raw_gguf_path = getattr(model_config, "gguf_path", None)
        if not raw_gguf_path:
            raise ValueError("ModelConfig.gguf_path must be set when using the llama.cpp backend")

        gguf_path = Path(raw_gguf_path)
        if not gguf_path.is_file():
            raise FileNotFoundError(f"Configured GGUF model file does not exist: {gguf_path}")

        explicit_lib = getattr(model_config, "llama_lib_path", None)
        lib_path = discover_llama_library(explicit_lib)
        lib = LlamaCLibrary(lib_path)

        n_gpu_layers = int(getattr(model_config, "n_gpu_layers", -1))
        n_ctx = int(getattr(model_config, "n_ctx", 8192))

        model_ptr = lib.load_model(gguf_path, n_gpu_layers=n_gpu_layers)
        try:
            ctx_ptr = lib.create_context(model_ptr, n_ctx=n_ctx, embeddings=True)
        except Exception:
            lib.free_model(model_ptr)
            raise

        return cls(
            lib=lib,
            model_ptr=model_ptr,
            ctx_ptr=ctx_ptr,
            n_ctx=n_ctx,
            model_id=model_config.model_id,
        )

    def _ensure_open(self) -> None:
        """Raise ``RuntimeError`` if the adapter has already been closed."""
        if self._closed:
            raise RuntimeError("LlamaCppLatentAdapter is closed")

    def encode_text(
        self,
        text: str,
        kv_save_path: str | Path | None = None,
    ) -> GGUFEncodeResult:
        """Encode ``text``, return L2-normalized float32 embedding, and optionally save KV state."""
        self._ensure_open()
        if not text or not text.strip():
            raise ValueError("text must be a non-empty string")

        tokens = self.lib.tokenize(self.model_ptr, text, add_special=True)
        if not tokens:
            raise ValueError("Tokenizer produced zero tokens for non-empty input text")
        if len(tokens) > self.n_ctx:
            raise ValueError(
                f"Input token length ({len(tokens)}) exceeds context window n_ctx ({self.n_ctx})"
            )

        self.lib.clear_seq(self.ctx_ptr, 0)
        self.lib.decode_tokens(self.ctx_ptr, tokens, pos_start=0, seq_id=0)

        n_embd = self.lib.n_embd(self.model_ptr)
        raw_emb = np.asarray(self.lib.get_last_embedding(self.ctx_ptr, n_embd), dtype=np.float32)
        norm = float(np.linalg.norm(raw_emb))
        embedding = raw_emb / max(norm, 1e-12)

        saved_path: Path | None = None
        if kv_save_path is not None:
            saved_path = Path(kv_save_path)
            saved_path.parent.mkdir(parents=True, exist_ok=True)
            self.lib.save_seq_state(self.ctx_ptr, saved_path, seq_id=0, tokens=tokens)

        self._active_seq_len = len(tokens)
        return GGUFEncodeResult(
            embedding=embedding.astype(np.float32, copy=False),
            kv_path=saved_path,
            seq_len=len(tokens),
        )

    def stitch_ast_kv_caches(
        self,
        kv_paths: list[str | Path],
        apply_rope_shift: bool = True,
    ) -> GGUFStitchedContext:
        """Load and concatenate multiple saved AST-node KV states onto ``seq_id=0``."""
        self._ensure_open()
        if not kv_paths:
            raise ValueError("kv_paths must be a non-empty list of KV state file paths")

        resolved_paths = [Path(p) for p in kv_paths]
        missing = [str(p) for p in resolved_paths if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"KV state file(s) not found: {', '.join(missing)}")

        self.lib.clear_seq(self.ctx_ptr, 0)
        offset = 0
        rope_shifts_applied: list[tuple[int, int]] = []
        has_swa_fn = getattr(self.lib, "has_sliding_window_attention", None)
        is_swa_model = bool(has_swa_fn(self.model_ptr)) if callable(has_swa_fn) else False

        for idx, path in enumerate(resolved_paths):
            remaining = self.n_ctx - offset
            if remaining <= 0:
                raise ValueError(
                    f"Stitched KV caches exceeded context window n_ctx ({self.n_ctx})"
                )

            if is_swa_model:
                # Hybrid SWA models (e.g., Gemma-3/Gemma-4) forbid llama_memory_seq_cp()
                # on sliding-window layers. Load chunk 0 directly into seq_id=0 (zero
                # prefill) and append subsequent chunks onto seq_id=0 at pos_offset.
                if idx == 0:
                    chunk_len = int(
                        self.lib.load_seq_state(
                            self.ctx_ptr,
                            path,
                            dest_seq_id=0,
                            max_tokens=remaining,
                        )
                    )
                    if chunk_len <= 0:
                        raise RuntimeError(f"Loaded empty KV state ({chunk_len} tokens) from {path}")
                    if offset + chunk_len > self.n_ctx:
                        raise ValueError(
                            f"KV chunk of length {chunk_len} at offset {offset} exceeds n_ctx ({self.n_ctx})"
                        )
                    rope_shifts_applied.append((chunk_len, 0))
                    offset += chunk_len
                else:
                    self.lib.clear_seq(self.ctx_ptr, 1)
                    load_with_toks = getattr(self.lib, "load_seq_state_with_tokens", None)
                    if callable(load_with_toks):
                        chunk_len, chunk_tokens = load_with_toks(
                            self.ctx_ptr,
                            path,
                            dest_seq_id=1,
                            max_tokens=remaining,
                        )
                    else:
                        chunk_len = int(
                            self.lib.load_seq_state(
                                self.ctx_ptr,
                                path,
                                dest_seq_id=1,
                                max_tokens=remaining,
                            )
                        )
                        chunk_tokens = []
                    self.lib.clear_seq(self.ctx_ptr, 1)
                    if chunk_len <= 0:
                        raise RuntimeError(f"Loaded empty KV state ({chunk_len} tokens) from {path}")
                    if offset + chunk_len > self.n_ctx:
                        raise ValueError(
                            f"KV chunk of length {chunk_len} at offset {offset} exceeds n_ctx ({self.n_ctx})"
                        )
                    if chunk_tokens:
                        self.lib.decode_tokens(
                            self.ctx_ptr,
                            chunk_tokens,
                            pos_start=offset,
                            seq_id=0,
                        )
                    shift_delta = offset if apply_rope_shift else 0
                    rope_shifts_applied.append((chunk_len, shift_delta))
                    offset += chunk_len
            else:
                self.lib.clear_seq(self.ctx_ptr, 1)
                chunk_len = int(
                    self.lib.load_seq_state(
                        self.ctx_ptr,
                        path,
                        dest_seq_id=1,
                        max_tokens=remaining,
                    )
                )
                if chunk_len <= 0:
                    raise RuntimeError(f"Loaded empty KV state ({chunk_len} tokens) from {path}")
                if offset + chunk_len > self.n_ctx:
                    raise ValueError(
                        f"KV chunk of length {chunk_len} at offset {offset} exceeds n_ctx ({self.n_ctx})"
                    )

                shift_delta = offset if (apply_rope_shift and offset > 0) else 0
                if shift_delta > 0:
                    self.lib.shift_seq_rope(self.ctx_ptr, 1, 0, chunk_len, shift_delta)

                self.lib.copy_seq(self.ctx_ptr, 1, 0, shift_delta, shift_delta + chunk_len)
                self.lib.clear_seq(self.ctx_ptr, 1)

                rope_shifts_applied.append((chunk_len, shift_delta))
                offset += chunk_len

        self._active_seq_len = offset
        return GGUFStitchedContext(
            total_seq_len=offset,
            loaded_nodes=len(resolved_paths),
            rope_shifts_applied=rope_shifts_applied,
        )

    def run_latent_steps(
        self,
        query: str,
        latent_steps: int = 3,
        temperature: float = 0.7,
        top_k: int = 32,
    ) -> tuple[np.ndarray, int]:
        """Decode ``query`` then run continuous latent reasoning steps via ``llama_batch.embd``."""
        self._ensure_open()
        if not query or not query.strip():
            raise ValueError("query must be a non-empty string")
        if latent_steps < 0:
            raise ValueError(f"latent_steps must be >= 0, got {latent_steps}")
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        if top_k <= 0:
            raise ValueError(f"top_k must be > 0, got {top_k}")

        tokens = self.lib.tokenize(
            self.model_ptr,
            query,
            add_special=(self._active_seq_len == 0),
        )
        if not tokens:
            raise ValueError("Tokenizer produced zero tokens for query")
        if self._active_seq_len + len(tokens) + latent_steps > self.n_ctx:
            raise ValueError(
                f"Active sequence ({self._active_seq_len}) + query ({len(tokens)}) + "
                f"latent_steps ({latent_steps}) exceeds n_ctx ({self.n_ctx})"
            )

        self.lib.decode_tokens(self.ctx_ptr, tokens, pos_start=self._active_seq_len, seq_id=0)
        self._active_seq_len += len(tokens)

        n_embd = int(self.lib.n_embd(self.model_ptr))
        n_vocab = int(self.lib.n_vocab(self.model_ptr))
        if latent_steps == 0:
            return np.zeros((0, n_embd), dtype=np.float32), self._active_seq_len

        latent_vectors: list[np.ndarray] = []
        for _ in range(latent_steps):
            last_emb = np.asarray(
                self.lib.get_last_embedding(self.ctx_ptr, n_embd),
                dtype=np.float32,
            )
            logits = np.asarray(
                self.lib.get_last_logits(self.ctx_ptr, n_vocab),
                dtype=np.float32,
            )

            k = min(top_k, int(logits.shape[0]))
            if k < logits.shape[0]:
                top_indices = np.argpartition(logits, -k)[-k:]
                top_logits = logits[top_indices]
            else:
                top_logits = logits

            scaled = top_logits / float(temperature)
            shifted = scaled - float(np.max(scaled))
            exp_vals = np.exp(shifted)
            probs = exp_vals / max(float(np.sum(exp_vals)), 1e-12)
            confidence = float(np.max(probs))

            weighted = last_emb * (0.5 + 0.5 * confidence)
            norm = float(np.linalg.norm(weighted))
            latent_vec = (weighted / max(norm, 1e-12)).astype(np.float32, copy=False)

            self.lib.decode_embedding(
                self.ctx_ptr,
                latent_vec,
                pos=self._active_seq_len,
                seq_id=0,
            )
            self._active_seq_len += 1
            latent_vectors.append(latent_vec)

        return np.stack(latent_vectors, axis=0).astype(np.float32, copy=False), self._active_seq_len

    def generate_from_active_kv(
        self,
        instruction: str,
        max_new_tokens: int | None = 256,
        temperature: float = 0.1,
        repetition_penalty: float = 1.1,
        stop_strings: list[str] | None = None,
    ) -> str:
        """Autoregressively decode tokens from the active stitched/latent KV cache.

        When ``max_new_tokens`` is ``None``, generation runs freely up to the remaining
        context window (``self.n_ctx - self._active_seq_len``) until an EOG token or
        optional ``stop_strings`` match is reached.
        """
        self._ensure_open()
        if max_new_tokens is not None and max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {max_new_tokens}")
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0, got {temperature}")
        if repetition_penalty < 1.0:
            raise ValueError(f"repetition_penalty must be >= 1.0, got {repetition_penalty}")

        if instruction and instruction.strip():
            inst_tokens = self.lib.tokenize(
                self.model_ptr,
                instruction,
                add_special=(self._active_seq_len == 0),
            )
            if inst_tokens:
                if self._active_seq_len + len(inst_tokens) > self.n_ctx:
                    raise ValueError(
                        f"Instruction ({len(inst_tokens)} tokens) exceeds remaining n_ctx "
                        f"({self.n_ctx - self._active_seq_len})"
                    )
                self.lib.decode_tokens(
                    self.ctx_ptr,
                    inst_tokens,
                    pos_start=self._active_seq_len,
                    seq_id=0,
                )
                self._active_seq_len += len(inst_tokens)

        eos_id = int(self.lib.eos_token_id(self.model_ptr))
        is_eog_fn = getattr(self.lib, "is_eog_token", None)
        n_vocab = int(self.lib.n_vocab(self.model_ptr))
        rng = np.random.default_rng()

        generated_tokens: list[int] = []
        generated_pieces: list[str] = []
        seen_tokens: set[int] = set()
        active_stops = [s for s in (stop_strings or []) if s]
        max_stop_len = max((len(s) for s in active_stops), default=0)
        token_budget = (
            max(0, self.n_ctx - self._active_seq_len)
            if max_new_tokens is None
            else int(max_new_tokens)
        )

        for _ in range(token_budget):
            if self._active_seq_len >= self.n_ctx:
                break

            logits = np.asarray(
                self.lib.get_last_logits(self.ctx_ptr, n_vocab),
                dtype=np.float32,
            ).copy()

            if repetition_penalty > 1.0 and seen_tokens:
                for tid in seen_tokens:
                    if 0 <= tid < n_vocab:
                        if logits[tid] > 0.0:
                            logits[tid] /= float(repetition_penalty)
                        else:
                            logits[tid] *= float(repetition_penalty)

            if temperature == 0.0:
                next_token = int(np.argmax(logits))
            else:
                scaled = logits / float(temperature)
                shifted = scaled - float(np.max(scaled))
                exp_vals = np.exp(shifted)
                probs = exp_vals / max(float(np.sum(exp_vals)), 1e-12)
                next_token = int(rng.choice(n_vocab, p=probs))

            if next_token == eos_id or (callable(is_eog_fn) and bool(is_eog_fn(self.model_ptr, next_token))):
                break

            generated_tokens.append(next_token)
            seen_tokens.add(next_token)
            piece = self.lib.detokenize_token(self.model_ptr, next_token)
            generated_pieces.append(piece)

            if active_stops:
                tail = "".join(generated_pieces[-max(8, max_stop_len):])
                if any(s in tail for s in active_stops):
                    break

            self.lib.decode_tokens(
                self.ctx_ptr,
                [next_token],
                pos_start=self._active_seq_len,
                seq_id=0,
            )
            self._active_seq_len += 1

        return "".join(generated_pieces)

    def close(self) -> None:
        """Release native llama.cpp context and model handles."""
        if self._closed:
            return
        self._closed = True
        try:
            if self.ctx_ptr is not None:
                self.lib.free_context(self.ctx_ptr)
        finally:
            self.ctx_ptr = None
            if self.model_ptr is not None:
                self.lib.free_model(self.model_ptr)
                self.model_ptr = None

    def __enter__(self) -> "LlamaCppLatentAdapter":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
