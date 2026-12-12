"""Model-agnostic causal LM adapter and KV-cache serialization utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache

from src.core.config import HardwareBudgetConfig, ModelConfig
from src.core.quant_utils import QuantizedEmbedding4Bit


def _optimize_quantized_text_backbone_for_gpu(
    model: nn.Module,
    device: torch.device,
    compute_dtype: torch.dtype,
    hardware_config: HardwareBudgetConfig | None,
) -> None:
    """Compress CPU-offloaded large embedding tables (e.g. PLE) to 4-bit on GPU & enable SDPA."""
    allow_ple_compress = (
        bool(hardware_config.auto_offload_large_embeddings)
        if hardware_config is not None
        else True
    )
    allow_mm_opt = (
        bool(hardware_config.offload_multimodal_towers)
        if hardware_config is not None
        else True
    )

    inner = getattr(model, "model", None)
    lang_model = getattr(inner, "language_model", None) if isinstance(inner, nn.Module) else inner
    if not isinstance(lang_model, nn.Module):
        return

    if allow_ple_compress:
        ple_mod = getattr(lang_model, "embed_tokens_per_layer", None)
        if isinstance(ple_mod, nn.Module) and not isinstance(ple_mod, QuantizedEmbedding4Bit):
            ple_weight = getattr(ple_mod, "weight", None)
            needs_gpu_pack = (
                isinstance(ple_weight, torch.Tensor)
                and ple_weight.device.type != device.type
            )
            if needs_gpu_pack:
                try:
                    quant_ple = QuantizedEmbedding4Bit.from_embedding(
                        ple_mod,
                        device=device,
                        out_dtype=compute_dtype,
                    )
                    try:
                        from accelerate.hooks import remove_hook_from_module

                        remove_hook_from_module(ple_mod, recurse=True)
                    except Exception:
                        pass
                    setattr(lang_model, "embed_tokens_per_layer", quant_ple)
                    del ple_mod
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

    if allow_mm_opt:
        # Enable fast SDPA on the text backbone even if a multimodal audio tower required eager load
        lm_cfg = getattr(lang_model, "config", None)
        if lm_cfg is not None and getattr(lm_cfg, "_attn_implementation", None) == "eager":
            try:
                lm_cfg._attn_implementation = "sdpa"
            except Exception:
                pass

_LAYER_KEY_PATTERN = re.compile(r"^layer_(\d+)\.(k|v)$")
_VALID_POOLING: frozenset[str] = frozenset({"last_token", "mean"})


@dataclass
class RoPEConfig:
    """Rotary positional embedding and attention layout metadata."""

    rope_theta: float
    head_dim: int
    partial_rotary_factor: float
    scaling_type: str | None
    scaling_factor: float
    num_key_value_heads: int
    num_attention_heads: int
    num_hidden_layers: int
    layer_types: list[str] | None = None
    per_layer_rope: dict[int, tuple[float, int, float]] | None = None


@dataclass
class SinglePassOutput:
    """Result of a single backbone forward pass (pooled embedding + optional KV cache)."""

    embedding: torch.Tensor
    kv_pairs: list[tuple[torch.Tensor, torch.Tensor]]
    seq_len: int


def extract_kv_tensors(past_key_values: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Extract per-layer ``(key, value)`` tensor pairs from any HF cache representation.

    Supports:
        1. ``DynamicCache`` with ``.layers`` (each exposing ``.keys`` and ``.values``).
        2. ``DynamicCache`` with ``.key_cache`` and ``.value_cache`` lists.
        3. Legacy tuple/list of ``(k, v)`` pairs.

    Raises:
        ValueError: If ``past_key_values`` is ``None``, empty, or an unsupported format.
    """
    if past_key_values is None:
        raise ValueError("past_key_values is None")

    kv_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []

    layers = getattr(past_key_values, "layers", None)
    if layers is not None and isinstance(layers, (list, tuple)) and len(layers) > 0:
        for idx, layer in enumerate(layers):
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if keys is None or values is None:
                continue
            if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
                raise ValueError(f"Cache layer {idx} does not contain tensor .keys and .values")
            if keys.numel() == 0 or values.numel() == 0:
                continue
            kv_pairs.append((keys, values))
    elif hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        key_cache = past_key_values.key_cache
        value_cache = past_key_values.value_cache
        if len(key_cache) != len(value_cache):
            raise ValueError(
                f"Mismatched key_cache ({len(key_cache)}) and value_cache ({len(value_cache)}) lengths"
            )
        for idx, (keys, values) in enumerate(zip(key_cache, value_cache)):
            if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
                raise ValueError(f"Cache entry {idx} in key_cache/value_cache is not a Tensor")
            kv_pairs.append((keys, values))
    elif isinstance(past_key_values, (tuple, list)):
        for idx, entry in enumerate(past_key_values):
            if not isinstance(entry, (tuple, list)) or len(entry) < 2:
                raise ValueError(f"Legacy cache entry {idx} is not a (key, value) pair")
            keys, values = entry[0], entry[1]
            if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
                raise ValueError(f"Legacy cache entry {idx} does not contain Tensor key/value")
            kv_pairs.append((keys, values))
    else:
        raise ValueError(f"Unsupported past_key_values type: {type(past_key_values).__name__}")

    if not kv_pairs:
        raise ValueError("Extracted KV cache is empty")

    return kv_pairs


def to_dynamic_cache(kv_pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> DynamicCache:
    """Convert a list of ``(key, value)`` tensors into a Hugging Face ``DynamicCache``."""
    if not kv_pairs:
        raise ValueError("kv_pairs must be non-empty")

    cache = DynamicCache()
    for layer_idx, pair in enumerate(kv_pairs):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(f"kv_pairs[{layer_idx}] must be a (key, value) tuple")
        keys, values = pair
        if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
            raise ValueError(f"kv_pairs[{layer_idx}] elements must be torch.Tensor instances")
        cache.update(keys, values, layer_idx)

    return cache


def save_kv_cache(
    kv_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    path: str | Path,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Persist per-layer KV tensors to disk in Safetensors format."""
    if not kv_pairs:
        raise ValueError("kv_pairs must be non-empty")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tensors: dict[str, torch.Tensor] = {}
    for layer_idx, (keys, values) in enumerate(kv_pairs):
        tensors[f"layer_{layer_idx}.k"] = keys.detach().to("cpu").contiguous()
        tensors[f"layer_{layer_idx}.v"] = values.detach().to("cpu").contiguous()

    safe_meta = {str(k): str(v) for k, v in metadata.items()} if metadata is not None else None
    save_file(tensors, str(out_path), metadata=safe_meta)
    return out_path


def load_kv_cache(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, str]]:
    """Load per-layer KV tensors and metadata from a Safetensors file."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"KV cache file not found: {in_path}")

    device_str = str(device)
    layer_slots: dict[int, dict[str, str]] = {}

    with safe_open(str(in_path), framework="pt", device=device_str) as handle:
        metadata = dict(handle.metadata() or {})
        for key in handle.keys():
            match = _LAYER_KEY_PATTERN.match(key)
            if match is None:
                continue
            layer_idx = int(match.group(1))
            kind = match.group(2)
            layer_slots.setdefault(layer_idx, {})[kind] = key

        if not layer_slots:
            raise ValueError(f"No valid layer_{{i}}.k / layer_{{i}}.v tensors found in {in_path}")

        kv_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for layer_idx in sorted(layer_slots):
            slot = layer_slots[layer_idx]
            if "k" not in slot or "v" not in slot:
                raise ValueError(f"Incomplete KV pair for layer {layer_idx} in {in_path}")
            kv_pairs.append((handle.get_tensor(slot["k"]), handle.get_tensor(slot["v"])))

    return kv_pairs, metadata


def _resolve_device(requested_device: str) -> torch.device:
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested_device)


def _resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name == "bfloat16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            return torch.float16
        return torch.bfloat16
    if dtype_name == "float16":
        return torch.float16
    if dtype_name == "float32":
        return torch.float32
    if dtype_name == "int4":
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    raise ValueError(f"Unsupported dtype: {dtype_name}")


def _build_universal_device_map(
    model_id: str,
    hardware_config: HardwareBudgetConfig | None,
    trust_remote_code: bool = False,
) -> str | dict[str, Any]:
    """Build a model-agnostic device map from ``AutoConfig`` and hardware budget."""
    requested_map: str | dict[str, Any] = (
        hardware_config.device_map if hardware_config is not None else "auto"
    )
    if isinstance(requested_map, dict):
        return dict(requested_map)
    if requested_map == "gpu":
        return {"": 0}

    try:
        cfg = AutoConfig.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    except Exception:
        return {"": 0}

    has_vision = getattr(cfg, "vision_config", None) is not None
    has_audio = getattr(cfg, "audio_config", None) is not None
    is_multimodal = has_vision or has_audio

    has_nested_language_model = getattr(cfg, "text_config", None) is not None
    text_cfg = getattr(cfg, "text_config", cfg)

    ple_vocab = int(getattr(text_cfg, "vocab_size_per_layer_input", 0) or 0)
    ple_dim = int(getattr(text_cfg, "hidden_size_per_layer_input", 0) or 0)
    n_layers = int(getattr(text_cfg, "num_hidden_layers", 0) or 0)
    ple_gb = (ple_vocab * n_layers * ple_dim * 2) / (1024**3)

    if hardware_config is not None and hardware_config.max_vram_gb > 0:
        max_vram = float(hardware_config.max_vram_gb)
    else:
        max_vram = 8.0

    allow_ple_offload = (
        bool(hardware_config.auto_offload_large_embeddings)
        if hardware_config is not None
        else True
    )
    allow_mm_offload = (
        bool(hardware_config.offload_multimodal_towers)
        if hardware_config is not None
        else True
    )

    need_ple_offload = allow_ple_offload and ple_gb > (0.35 * max_vram)
    need_mm_offload = allow_mm_offload and is_multimodal

    if not need_mm_offload and not need_ple_offload:
        return {"": 0}

    device_map: dict[str, Any] = {}
    mm_offload_groups: tuple[tuple[bool, tuple[str, ...]], ...] = (
        (need_mm_offload and has_vision, ("model.vision_tower", "model.embed_vision")),
        (need_mm_offload and has_audio, ("model.audio_tower", "model.embed_audio")),
    )
    for should_offload, module_names in mm_offload_groups:
        if should_offload:
            for module_name in module_names:
                device_map[module_name] = "cpu"
        else:
            continue

    prefix = "model.language_model" if has_nested_language_model else "model"
    if need_ple_offload:
        device_map[f"{prefix}.embed_tokens_per_layer"] = "cpu"
        device_map[f"{prefix}.embed_tokens"] = 0
        device_map[f"{prefix}.per_layer_model_projection"] = 0
        device_map[f"{prefix}.per_layer_projection_norm"] = 0
        device_map[f"{prefix}.layers"] = 0
        device_map[f"{prefix}.norm"] = 0
    else:
        device_map[prefix] = 0

    device_map["lm_head"] = 0
    return device_map


def _extract_nested_rope_dict(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, dict):
        return {}
    if any(k in raw for k in ("rope_theta", "rope_type", "type", "factor", "partial_rotary_factor")):
        return raw
    for preferred in ("full_attention", "default", "sliding_attention"):
        sub = raw.get(preferred)
        if isinstance(sub, dict):
            return sub
    for val in raw.values():
        if isinstance(val, dict):
            return val
    return {}


class UniversalModelAdapter:
    """Architecture-agnostic wrapper around Hugging Face causal language models."""

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        device: str | torch.device | None = None,
        offload_kv_to_ram: bool = True,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.offload_kv_to_ram = offload_kv_to_ram

        if device is not None:
            self.device = torch.device(device)
        else:
            first_param = next(model.parameters(), None)
            self.device = first_param.device if first_param is not None else torch.device("cpu")

    @classmethod
    def from_pretrained(
        cls,
        model_config: ModelConfig,
        hardware_config: HardwareBudgetConfig | None = None,
    ) -> UniversalModelAdapter:
        """Instantiate an adapter from a ``ModelConfig`` and optional ``HardwareBudgetConfig``."""
        resolved_device = _resolve_device(model_config.device)
        resolved_dtype = _resolve_dtype(model_config.dtype, resolved_device)

        tokenizer = AutoTokenizer.from_pretrained(
            model_config.model_id,
            trust_remote_code=model_config.trust_remote_code,
        )
        if tokenizer.pad_token is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "attn_implementation": model_config.attn_implementation,
            "trust_remote_code": model_config.trust_remote_code,
        }
        is_quantized = False
        if model_config.dtype == "int4" and resolved_device.type == "cuda":
            from transformers import BitsAndBytesConfig

            compute_dtype = (
                torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16
            )
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute_dtype,
                bnb_4bit_use_double_quant=False,
                llm_int8_enable_fp32_cpu_offload=True,
            )
            load_kwargs["device_map"] = _build_universal_device_map(
                model_config.model_id,
                hardware_config,
                trust_remote_code=model_config.trust_remote_code,
            )
            is_quantized = True
        else:
            load_kwargs["dtype"] = resolved_dtype

        def _load_model(kwargs: dict[str, Any]) -> nn.Module:
            try:
                return AutoModelForCausalLM.from_pretrained(
                    model_config.model_id,
                    **kwargs,
                )
            except ValueError as first_exc:
                if "scaled_dot_product_attention" in str(first_exc) and kwargs.get("attn_implementation") != "eager":
                    eager_kwargs = dict(kwargs)
                    eager_kwargs["attn_implementation"] = "eager"
                    return _load_model(eager_kwargs)
                from transformers import AutoModelForImageTextToText

                return AutoModelForImageTextToText.from_pretrained(
                    model_config.model_id,
                    **kwargs,
                )

        model = _load_model(load_kwargs)

        if is_quantized and resolved_device.type == "cuda":
            _optimize_quantized_text_backbone_for_gpu(
                model=model,
                device=resolved_device,
                compute_dtype=compute_dtype,
                hardware_config=hardware_config,
            )
        elif not is_quantized:
            model = model.to(resolved_device)
        else:
            pass
        model.eval()

        offload_kv = hardware_config.offload_unused_kv_to_ram if hardware_config is not None else True
        return cls(
            model=model,
            tokenizer=tokenizer,
            device=resolved_device,
            offload_kv_to_ram=offload_kv,
        )

    @property
    def backbone(self) -> nn.Module:
        """Return the underlying transformer backbone without the LM head."""
        for attr in ("model", "transformer", "gpt_neox", "base_model"):
            candidate = getattr(self.model, attr, None)
            if (
                candidate is not None
                and isinstance(candidate, nn.Module)
                and candidate is not self.model
                and not hasattr(candidate, "lm_head")
            ):
                lang_model = getattr(candidate, "language_model", None)
                if isinstance(lang_model, nn.Module) and not hasattr(lang_model, "lm_head"):
                    return lang_model
                return candidate
        raise ValueError(
            f"Unable to resolve transformer backbone for model '{type(self.model).__name__}'"
        )

    @property
    def embed_tokens(self) -> nn.Module:
        """Return the model's input token embedding module."""
        get_input_emb = getattr(self.model, "get_input_embeddings", None)
        emb = get_input_emb() if callable(get_input_emb) else None
        if emb is None:
            raise ValueError(
                f"Model '{type(self.model).__name__}' does not expose input embeddings"
            )
        return emb

    @property
    def lm_head(self) -> nn.Module | None:
        """Return the output language-modeling head if available."""
        get_output_emb = getattr(self.model, "get_output_embeddings", None)
        head = get_output_emb() if callable(get_output_emb) else None
        if head is not None:
            return head
        return getattr(self.model, "lm_head", None)

    @property
    def has_tied_embeddings(self) -> bool:
        """Return whether input embeddings and output LM head share weights."""
        cfg = getattr(self.model, "config", None)
        if cfg is not None and bool(getattr(cfg, "tie_word_embeddings", False)):
            return True

        head = self.lm_head
        if head is None:
            return False

        try:
            emb_weight = self.embed_tokens.weight
            head_weight = head.weight
        except (AttributeError, ValueError):
            return False

        if not isinstance(emb_weight, torch.Tensor) or not isinstance(head_weight, torch.Tensor):
            return False
        return bool(emb_weight is head_weight or emb_weight.data_ptr() == head_weight.data_ptr())

    @property
    def rope_config(self) -> RoPEConfig:
        """Extract RoPE and attention geometry from ``model.config`` across HF architectures."""
        raw_cfg = getattr(self.model, "config", None)
        if raw_cfg is None:
            raise ValueError(f"Model '{type(self.model).__name__}' has no .config attribute")

        cfg = getattr(raw_cfg, "text_config", raw_cfg)

        num_attention_heads = int(
            getattr(cfg, "num_attention_heads", None)
            or getattr(cfg, "n_head", None)
            or 1
        )
        num_key_value_heads = int(
            getattr(cfg, "num_key_value_heads", None) or num_attention_heads
        )
        num_hidden_layers = int(
            getattr(cfg, "num_hidden_layers", None)
            or getattr(cfg, "n_layer", None)
            or 1
        )
        hidden_size = int(
            getattr(cfg, "hidden_size", None)
            or getattr(cfg, "n_embd", None)
            or (num_attention_heads * 64)
        )
        try:
            explicit_head_dim = getattr(cfg, "head_dim", None)
        except Exception:
            explicit_head_dim = None
            plc_view = getattr(cfg, "per_layer_config", None)
            if plc_view is not None:
                try:
                    explicit_head_dim = getattr(plc_view[0], "head_dim", None)
                except Exception:
                    explicit_head_dim = None
        head_dim = int(explicit_head_dim) if explicit_head_dim else (hidden_size // max(num_attention_heads, 1))

        rope_params = _extract_nested_rope_dict(getattr(cfg, "rope_parameters", None))
        rope_scaling = _extract_nested_rope_dict(getattr(cfg, "rope_scaling", None))

        theta_val = getattr(cfg, "rope_theta", None)
        if theta_val is None:
            theta_val = rope_params.get("rope_theta")
        if theta_val is None:
            theta_val = rope_scaling.get("rope_theta", 10000.0)
        rope_theta = float(theta_val)

        partial_val = getattr(cfg, "partial_rotary_factor", None)
        if partial_val is None:
            partial_val = rope_params.get("partial_rotary_factor", 1.0)
        partial_rotary_factor = float(partial_val)

        scaling_source = rope_scaling if rope_scaling else rope_params
        raw_scaling_type = scaling_source.get("rope_type") or scaling_source.get("type")
        scaling_type = str(raw_scaling_type) if raw_scaling_type is not None else None
        scaling_factor = float(scaling_source.get("factor", 1.0))

        raw_layer_types = getattr(cfg, "layer_types", None)
        layer_types = list(raw_layer_types) if raw_layer_types is not None else None

        # Extract per-layer RoPE geometry for hybrid architectures (e.g. Gemma-4)
        per_layer_rope: dict[int, tuple[float, int, float]] | None = None
        raw_rope_params = getattr(cfg, "rope_parameters", None)
        per_layer_cfg = getattr(cfg, "per_layer_config", None) or {}
        if layer_types and isinstance(raw_rope_params, dict):
            mapping: dict[int, tuple[float, int, float]] = {}
            for idx, ltype in enumerate(layer_types):
                lp = raw_rope_params.get(ltype)
                if isinstance(lp, dict):
                    l_theta = float(lp.get("rope_theta", rope_theta))
                    l_partial = float(lp.get("partial_rotary_factor", 1.0))
                else:
                    l_theta = rope_theta
                    l_partial = partial_rotary_factor
                plc: Any = {}
                if isinstance(per_layer_cfg, dict):
                    plc = per_layer_cfg.get(f"{idx:02d}") or per_layer_cfg.get(str(idx)) or {}
                elif hasattr(per_layer_cfg, "__getitem__"):
                    try:
                        plc = per_layer_cfg[idx]
                    except (KeyError, IndexError, TypeError):
                        plc = {}
                if isinstance(plc, dict):
                    l_head_dim = int(plc.get("head_dim", head_dim))
                else:
                    l_head_dim = int(getattr(plc, "head_dim", head_dim) or head_dim)
                mapping[idx] = (l_theta, l_head_dim, l_partial)
            if mapping:
                per_layer_rope = mapping

        return RoPEConfig(
            rope_theta=rope_theta,
            head_dim=head_dim,
            partial_rotary_factor=partial_rotary_factor,
            scaling_type=scaling_type,
            scaling_factor=scaling_factor,
            num_key_value_heads=num_key_value_heads,
            num_attention_heads=num_attention_heads,
            num_hidden_layers=num_hidden_layers,
            layer_types=layer_types,
            per_layer_rope=per_layer_rope,
        )

    def encode_single_pass(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        pooling: str = "last_token",
        return_kv: bool = True,
        offload_kv_to_cpu: bool | None = None,
    ) -> SinglePassOutput:
        """Run a single backbone forward pass to produce an L2-normalized embedding and KV cache."""
        if input_ids.ndim != 2 or input_ids.shape[1] <= 0:
            raise ValueError(
                f"input_ids must be a 2D tensor [B, T] with T > 0, got shape {tuple(input_ids.shape)}"
            )
        if pooling not in _VALID_POOLING:
            raise ValueError(f"Invalid pooling '{pooling}'; expected one of {sorted(_VALID_POOLING)}")

        ids = input_ids.to(self.device)
        mask = attention_mask.to(self.device) if attention_mask is not None else None

        with torch.inference_mode():
            outputs = self.backbone(
                input_ids=ids,
                attention_mask=mask,
                use_cache=return_kv,
                return_dict=True,
            )

        hidden: torch.Tensor = outputs.last_hidden_state

        if pooling == "last_token":
            if mask is not None:
                last_indices = (mask.long().sum(dim=1) - 1).clamp(min=0, max=hidden.shape[1] - 1)
                batch_indices = torch.arange(hidden.shape[0], device=hidden.device)
                pooled = hidden[batch_indices, last_indices]
            else:
                pooled = hidden[:, -1, :]
        else:
            if mask is not None:
                weights = mask.to(dtype=hidden.dtype).unsqueeze(-1)
                denom = weights.sum(dim=1).clamp(min=1.0)
                pooled = (hidden * weights).sum(dim=1) / denom
            else:
                pooled = hidden.mean(dim=1)

        embedding = F.normalize(pooled.float(), p=2, dim=-1, eps=1e-12)

        kv_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        if return_kv:
            raw_kv = extract_kv_tensors(outputs.past_key_values)
            should_offload = self.offload_kv_to_ram if offload_kv_to_cpu is None else offload_kv_to_cpu
            if should_offload:
                kv_pairs = [
                    (k.detach().to("cpu").contiguous(), v.detach().to("cpu").contiguous())
                    for k, v in raw_kv
                ]
            else:
                kv_pairs = [
                    (k.detach().contiguous(), v.detach().contiguous())
                    for k, v in raw_kv
                ]

        return SinglePassOutput(
            embedding=embedding,
            kv_pairs=kv_pairs,
            seq_len=int(ids.shape[1]),
        )

    def encode_text(
        self,
        text: str,
        max_length: int = 512,
        pooling: str = "last_token",
        return_kv: bool = True,
    ) -> SinglePassOutput:
        """Tokenize text and run ``encode_single_pass``."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        if max_length <= 0:
            raise ValueError(f"max_length must be > 0, got {max_length}")

        encoded = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
        )
        return self.encode_single_pass(
            input_ids=encoded["input_ids"],
            attention_mask=encoded.get("attention_mask"),
            pooling=pooling,
            return_kv=return_kv,
        )

    def vram_stats(self) -> dict[str, float]:
        """Return current CUDA VRAM usage statistics in gigabytes (0.0 on CPU)."""
        if self.device.type == "cuda" and torch.cuda.is_available():
            idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            bytes_per_gb = float(1024**3)
            return {
                "allocated_gb": torch.cuda.memory_allocated(idx) / bytes_per_gb,
                "reserved_gb": torch.cuda.memory_reserved(idx) / bytes_per_gb,
                "total_gb": torch.cuda.get_device_properties(idx).total_memory / bytes_per_gb,
            }
        return {"allocated_gb": 0.0, "reserved_gb": 0.0, "total_gb": 0.0}
