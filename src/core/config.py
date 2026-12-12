"""Configuration schema and YAML loader for ULMA-Zero."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_DTYPES: frozenset[str] = frozenset({"bfloat16", "float16", "float32", "int4"})
VALID_POOLING_STRATEGIES: frozenset[str] = frozenset({"last_token", "mean"})
VALID_BACKENDS: frozenset[str] = frozenset({"transformers", "llama_cpp"})


@dataclass
class ModelConfig:
    """Configuration for loading and running the base causal LM."""

    model_id: str
    device: str = "cuda"
    dtype: str = "bfloat16"
    attn_implementation: str = "sdpa"
    trust_remote_code: bool = False
    backend: str = "transformers"
    gguf_path: str | None = None
    llama_lib_path: str | None = None
    n_gpu_layers: int = -1
    n_ctx: int = 8192


@dataclass
class HardwareBudgetConfig:
    """VRAM and RAM offloading constraints."""

    max_vram_gb: float = 8.0
    kv_cache_vram_limit_gb: float = 3.0
    offload_unused_kv_to_ram: bool = True
    keep_lm_head_on_gpu: bool = True
    device_map: str | dict[str, Any] = "auto"
    offload_multimodal_towers: bool = True
    auto_offload_large_embeddings: bool = True


@dataclass
class ASTIndexingConfig:
    """AST parsing, chunking, pooling, and vector index settings."""

    languages: list[str] = field(default_factory=lambda: ["python", "typescript", "javascript"])
    granularity: list[str] = field(default_factory=lambda: ["function", "class", "method"])
    include_parent_context: bool = True
    max_ast_tokens: int = 512
    pooling_strategy: str = "last_token"
    vector_db: str = "faiss"
    storage_dir: str = "./.ulma_index"


@dataclass
class RetrievalConfig:
    """Semantic retrieval, dependency traversal, and RoPE re-indexing settings."""

    top_k_semantic: int = 4
    traverse_call_graph: bool = True
    max_dependency_depth: int = 1
    rope_reindexing: bool = True


@dataclass
class ULMAConfig:
    """Top-level ULMA-Zero runtime configuration."""

    model: ModelConfig
    hardware_budget: HardwareBudgetConfig
    ast_indexing: ASTIndexingConfig
    retrieval: RetrievalConfig
    raw: dict[str, Any] = field(default_factory=dict)


def _require_mapping(data: Any, section_name: str) -> dict[str, Any]:
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config section '{section_name}' must be a mapping, got {type(data).__name__}")
    return data


def load_config(path: str | Path = "config.yaml") -> ULMAConfig:
    """Load and validate ULMA-Zero configuration from a YAML file.

    Args:
        path: Path to the YAML configuration file.

    Returns:
        Validated ``ULMAConfig`` instance.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the YAML structure or field values fail validation.
    """
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        parsed = yaml.safe_load(handle)

    if not isinstance(parsed, dict):
        raise ValueError(f"Configuration root must be a YAML mapping, got {type(parsed).__name__}")

    model_section = _require_mapping(parsed.get("model"), "model")
    model_id = model_section.get("model_id")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Config 'model.model_id' must be a non-empty string")

    raw_backend = model_section.get("backend", "transformers")
    backend = "transformers" if raw_backend is None else str(raw_backend).strip()

    raw_gguf_path = model_section.get("gguf_path")
    if raw_gguf_path is None:
        gguf_path: str | None = None
    elif isinstance(raw_gguf_path, str):
        gguf_path = raw_gguf_path.strip() or None
    else:
        raise ValueError("Config 'model.gguf_path' must be a string or null")

    raw_llama_lib_path = model_section.get("llama_lib_path")
    if raw_llama_lib_path is None:
        llama_lib_path: str | None = None
    elif isinstance(raw_llama_lib_path, str):
        llama_lib_path = raw_llama_lib_path.strip() or None
    else:
        raise ValueError("Config 'model.llama_lib_path' must be a string or null")

    raw_n_gpu_layers = model_section.get("n_gpu_layers", -1)
    if isinstance(raw_n_gpu_layers, bool):
        raise ValueError("Config 'model.n_gpu_layers' must be an integer")
    n_gpu_layers = int(raw_n_gpu_layers)

    raw_n_ctx = model_section.get("n_ctx", 8192)
    if isinstance(raw_n_ctx, bool):
        raise ValueError("Config 'model.n_ctx' must be an integer")
    n_ctx = int(raw_n_ctx)

    model_cfg = ModelConfig(
        model_id=model_id.strip(),
        device=str(model_section.get("device", "cuda")),
        dtype=str(model_section.get("dtype", "bfloat16")),
        attn_implementation=str(model_section.get("attn_implementation", "sdpa")),
        trust_remote_code=bool(model_section.get("trust_remote_code", False)),
        backend=backend,
        gguf_path=gguf_path,
        llama_lib_path=llama_lib_path,
        n_gpu_layers=n_gpu_layers,
        n_ctx=n_ctx,
    )

    hw_section = _require_mapping(parsed.get("hardware_budget"), "hardware_budget")
    raw_device_map = hw_section.get("device_map", "auto")
    if isinstance(raw_device_map, dict):
        validated_device_map: str | dict[str, Any] = dict(raw_device_map)
    elif isinstance(raw_device_map, str) and raw_device_map.strip().lower() in {"auto", "gpu"}:
        validated_device_map = raw_device_map.strip().lower()
    else:
        raise ValueError(
            "Config 'hardware_budget.device_map' must be 'auto', 'gpu', or a mapping"
        )

    hw_cfg = HardwareBudgetConfig(
        max_vram_gb=float(hw_section.get("max_vram_gb", 8.0)),
        kv_cache_vram_limit_gb=float(hw_section.get("kv_cache_vram_limit_gb", 3.0)),
        offload_unused_kv_to_ram=bool(hw_section.get("offload_unused_kv_to_ram", True)),
        keep_lm_head_on_gpu=bool(hw_section.get("keep_lm_head_on_gpu", True)),
        device_map=validated_device_map,
        offload_multimodal_towers=bool(hw_section.get("offload_multimodal_towers", True)),
        auto_offload_large_embeddings=bool(hw_section.get("auto_offload_large_embeddings", True)),
    )

    ast_section = _require_mapping(parsed.get("ast_indexing"), "ast_indexing")
    languages = ast_section.get("languages", ["python", "typescript", "javascript"])
    granularity = ast_section.get("granularity", ["function", "class", "method"])
    if not isinstance(languages, list) or not all(isinstance(lang, str) for lang in languages):
        raise ValueError("Config 'ast_indexing.languages' must be a list of strings")
    if not isinstance(granularity, list) or not all(isinstance(item, str) for item in granularity):
        raise ValueError("Config 'ast_indexing.granularity' must be a list of strings")

    ast_cfg = ASTIndexingConfig(
        languages=list(languages),
        granularity=list(granularity),
        include_parent_context=bool(ast_section.get("include_parent_context", True)),
        max_ast_tokens=int(ast_section.get("max_ast_tokens", 512)),
        pooling_strategy=str(ast_section.get("pooling_strategy", "last_token")),
        vector_db=str(ast_section.get("vector_db", "faiss")),
        storage_dir=str(ast_section.get("storage_dir", "./.ulma_index")),
    )

    ret_section = _require_mapping(parsed.get("retrieval"), "retrieval")
    ret_cfg = RetrievalConfig(
        top_k_semantic=int(ret_section.get("top_k_semantic", 4)),
        traverse_call_graph=bool(ret_section.get("traverse_call_graph", True)),
        max_dependency_depth=int(ret_section.get("max_dependency_depth", 1)),
        rope_reindexing=bool(ret_section.get("rope_reindexing", True)),
    )

    if model_cfg.backend not in VALID_BACKENDS:
        raise ValueError(
            f"Invalid model.backend '{model_cfg.backend}'; expected one of {sorted(VALID_BACKENDS)}"
        )
    if model_cfg.n_ctx <= 0:
        raise ValueError(f"model.n_ctx must be > 0, got {model_cfg.n_ctx}")
    if model_cfg.dtype not in VALID_DTYPES:
        raise ValueError(
            f"Invalid model.dtype '{model_cfg.dtype}'; expected one of {sorted(VALID_DTYPES)}"
        )
    if ast_cfg.pooling_strategy not in VALID_POOLING_STRATEGIES:
        raise ValueError(
            f"Invalid ast_indexing.pooling_strategy '{ast_cfg.pooling_strategy}'; "
            f"expected one of {sorted(VALID_POOLING_STRATEGIES)}"
        )
    if ast_cfg.max_ast_tokens <= 0:
        raise ValueError(f"ast_indexing.max_ast_tokens must be > 0, got {ast_cfg.max_ast_tokens}")
    if ret_cfg.top_k_semantic <= 0:
        raise ValueError(f"retrieval.top_k_semantic must be > 0, got {ret_cfg.top_k_semantic}")
    if hw_cfg.max_vram_gb <= 0:
        raise ValueError(f"hardware_budget.max_vram_gb must be > 0, got {hw_cfg.max_vram_gb}")
    if hw_cfg.kv_cache_vram_limit_gb <= 0:
        raise ValueError(
            f"hardware_budget.kv_cache_vram_limit_gb must be > 0, got {hw_cfg.kv_cache_vram_limit_gb}"
        )
    if ret_cfg.max_dependency_depth < 0:
        raise ValueError(
            f"retrieval.max_dependency_depth must be >= 0, got {ret_cfg.max_dependency_depth}"
        )

    return ULMAConfig(
        model=model_cfg,
        hardware_budget=hw_cfg,
        ast_indexing=ast_cfg,
        retrieval=ret_cfg,
        raw=parsed,
    )
