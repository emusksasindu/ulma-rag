"""Backend adapter factory for ULMA-Zero."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.core.config import HardwareBudgetConfig, ModelConfig


def create_adapter(
    model_config: ModelConfig,
    hardware_config: HardwareBudgetConfig | None = None,
) -> Any:
    """Create a model adapter instance for the configured backend.

    Args:
        model_config: Model configuration specifying the backend and weights.
        hardware_config: Optional hardware budget configuration.

    Returns:
        An initialized model adapter instance (``UniversalModelAdapter`` or
        ``LlamaCppLatentAdapter``).

    Raises:
        ValueError: If ``model_config.backend`` is unsupported or required
            backend fields (such as ``gguf_path``) are missing/empty.
        FileNotFoundError: If ``model_config.gguf_path`` does not point to an
            existing file when using the ``llama_cpp`` backend.
    """
    if model_config.backend == "transformers":
        from src.core.model_adapter import UniversalModelAdapter

        return UniversalModelAdapter.from_pretrained(model_config, hardware_config)
    elif model_config.backend == "llama_cpp":
        gguf_path = model_config.gguf_path
        if not isinstance(gguf_path, str) or not gguf_path.strip():
            raise ValueError(
                "Config 'model.gguf_path' must be a non-empty string when backend is 'llama_cpp'"
            )
        resolved_gguf = Path(gguf_path.strip())
        if not resolved_gguf.is_file():
            raise FileNotFoundError(f"GGUF model file not found: {resolved_gguf}")

        from src.core.llama_cpp_adapter import LlamaCppLatentAdapter

        return LlamaCppLatentAdapter.from_gguf(model_config, hardware_config)
    else:
        raise ValueError(f"Unsupported backend: {model_config.backend}")
