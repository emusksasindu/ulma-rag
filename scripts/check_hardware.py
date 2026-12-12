"""Hardware, library, and configuration diagnostics CLI."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.metadata
import platform
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def _check_library(module_name: str, dist_candidates: tuple[str, ...]) -> tuple[bool, str]:
    """Import a library and return (is_installed, version_string)."""
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        return False, f"NOT INSTALLED ({exc.__class__.__name__}: {exc})"

    version = getattr(mod, "__version__", None)
    if version:
        return True, str(version)

    for dist_name in dist_candidates:
        try:
            return True, importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            continue

    return True, "installed (version unknown)"


def _find_config_field(data: Any, key: str) -> Any:
    """Recursively locate a field by key in a nested dict/dataclass structure."""
    if isinstance(data, dict):
        if key in data:
            return data[key]
        for value in data.values():
            found = _find_config_field(value, key)
            if found is not None:
                return found
    return None


def main() -> int:
    """Print hardware, core dependency, and config.yaml diagnostics."""
    print("=== Hardware & Environment Diagnostics ===")
    print(f"Python version : {platform.python_version()} ({sys.executable})")

    core_ok = True

    # PyTorch & CUDA checks
    try:
        import torch

        print(f"PyTorch version: {torch.__version__}")
        cuda_available = torch.cuda.is_available()
        print(f"CUDA available : {cuda_available}")

        if cuda_available:
            device_idx = torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(device_idx)
            free_bytes, total_bytes = torch.cuda.mem_get_info(device_idx)
            total_gb = total_bytes / (1024**3)
            free_gb = free_bytes / (1024**3)
            bf16_supported = bool(torch.cuda.is_bf16_supported())
            print(f"GPU name       : {gpu_name}")
            print(f"VRAM total/free: {total_gb:.2f} GB / {free_gb:.2f} GB")
            print(f"bfloat16       : {bf16_supported}")
        else:
            print("GPU name       : N/A (CPU only)")
            print("VRAM total/free: N/A")
            print("bfloat16       : False (no CUDA device)")
    except Exception as exc:
        core_ok = False
        print(f"PyTorch version: NOT INSTALLED ({exc.__class__.__name__}: {exc})")
        print("CUDA available : False")
        print("GPU name       : N/A")
        print("VRAM total/free: N/A")
        print("bfloat16       : False")

    # Core library versions
    print("\n=== Core Libraries ===")
    libs = [
        ("transformers", ("transformers",)),
        ("safetensors", ("safetensors",)),
        ("faiss", ("faiss-cpu", "faiss-gpu", "faiss-gpu-cu12", "faiss")),
        ("tree_sitter", ("tree-sitter", "tree_sitter")),
    ]
    for mod_name, dists in libs:
        ok, ver = _check_library(mod_name, dists)
        if not ok:
            core_ok = False
        print(f"{mod_name:<15}: {ver}")

    # Config summary
    print("\n=== Config Summary (config.yaml) ===")
    config_path = _REPO_ROOT / "config.yaml"
    try:
        from src.core.config import ULMAConfig, load_config

        cfg: ULMAConfig = load_config(config_path)
        cfg_dict = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else vars(cfg)
        for field_name in (
            "model_id",
            "max_vram_gb",
            "kv_cache_vram_limit_gb",
            "pooling_strategy",
        ):
            val = _find_config_field(cfg_dict, field_name)
            print(f"{field_name:<23}: {val}")
    except Exception as exc:
        print(f"Failed to load {config_path}: {exc.__class__.__name__}: {exc}")

    return 0 if core_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
