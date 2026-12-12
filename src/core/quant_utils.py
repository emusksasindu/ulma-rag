"""Universal pure-PyTorch 4-bit GPU-resident embedding quantization utilities.

Compresses oversized ``nn.Embedding`` tables (such as Per-Layer Embeddings in
Gemma-4 or large-vocabulary tables on consumer GPUs) by ~4x using symmetric
per-row INT4 packing so they fit 100% in GPU VRAM with zero CPU offload.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuantizedEmbedding4Bit(nn.Module):
    """Symmetric per-row INT4 packed embedding table (2 weights per uint8 byte).

    Quantizes each embedding row ``w`` to signed integers ``q in [-7, 7]`` with
    per-row scale ``s = max(|w|) / 7``, packed as ``q + 8 in [1, 15]`` into two
    4-bit nibbles per byte. Preserves optional ``embed_scale`` (e.g. Gemma
    scaled word embeddings).
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        weight_packed: torch.Tensor,
        scales: torch.Tensor,
        out_dtype: torch.dtype = torch.bfloat16,
        padding_idx: int | None = None,
        embed_scale: float | None = None,
    ) -> None:
        super().__init__()
        if num_embeddings <= 0 or embedding_dim <= 0:
            raise ValueError("num_embeddings and embedding_dim must be > 0")
        if embedding_dim % 2 != 0:
            raise ValueError(f"embedding_dim must be even for 4-bit packing, got {embedding_dim}")

        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.out_dtype = out_dtype
        self.padding_idx = padding_idx

        self.register_buffer("weight_packed", weight_packed, persistent=True)
        self.register_buffer("scales", scales, persistent=True)
        if embed_scale is not None:
            self.register_buffer(
                "embed_scale",
                torch.tensor(float(embed_scale), dtype=out_dtype, device=weight_packed.device),
                persistent=True,
            )
        else:
            self.embed_scale = None

    @classmethod
    def from_weight(
        cls,
        weight: torch.Tensor,
        device: str | torch.device = "cuda",
        out_dtype: torch.dtype = torch.bfloat16,
        padding_idx: int | None = None,
        embed_scale: float | None = None,
        chunk_rows: int = 8192,
    ) -> QuantizedEmbedding4Bit:
        """Stream-quantize a 2D embedding weight matrix to 4-bit packed tensors on ``device``."""
        if weight.ndim != 2:
            raise ValueError(f"Expected 2D embedding weight, got shape {tuple(weight.shape)}")
        num_embeddings, embedding_dim = int(weight.shape[0]), int(weight.shape[1])
        if embedding_dim % 2 != 0:
            raise ValueError(f"embedding_dim must be even for 4-bit packing, got {embedding_dim}")

        target_dev = torch.device(device)
        packed = torch.empty(
            (num_embeddings, embedding_dim // 2),
            dtype=torch.uint8,
            device=target_dev,
        )
        scales = torch.empty(
            (num_embeddings, 1),
            dtype=out_dtype,
            device=target_dev,
        )

        with torch.inference_mode():
            for start in range(0, num_embeddings, chunk_rows):
                end = min(start + chunk_rows, num_embeddings)
                # Compute quantization on target device in small chunks for speed & low peak RAM
                w_chunk = weight[start:end].to(device=target_dev, dtype=torch.float32)
                max_abs = w_chunk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                row_scale = max_abs / 7.0
                q = torch.round(w_chunk / row_scale).clamp(-7, 7).to(torch.int16) + 8
                q_u8 = q.to(torch.uint8)
                lo = q_u8[:, 0::2]
                hi = q_u8[:, 1::2]
                packed[start:end] = lo | (hi << 4)
                scales[start:end] = row_scale.to(dtype=out_dtype)

        return cls(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
            weight_packed=packed,
            scales=scales,
            out_dtype=out_dtype,
            padding_idx=padding_idx,
            embed_scale=embed_scale,
        )

    @classmethod
    def from_embedding(
        cls,
        embedding_module: nn.Module,
        device: str | torch.device = "cuda",
        out_dtype: torch.dtype = torch.bfloat16,
        chunk_rows: int = 8192,
    ) -> QuantizedEmbedding4Bit:
        """Convert an ``nn.Embedding`` (including HF scaled/offloaded embeddings) in-place."""
        weight = _resolve_real_embedding_weight(embedding_module)
        padding_idx = getattr(embedding_module, "padding_idx", None)
        raw_scale = getattr(embedding_module, "embed_scale", None)
        embed_scale: float | None = None
        if isinstance(raw_scale, torch.Tensor):
            if raw_scale.device.type != "meta":
                embed_scale = float(raw_scale.item())
        elif isinstance(raw_scale, (int, float)):
            embed_scale = float(raw_scale)

        return cls.from_weight(
            weight=weight,
            device=device,
            out_dtype=out_dtype,
            padding_idx=padding_idx,
            embed_scale=embed_scale,
            chunk_rows=chunk_rows,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Dequantize only the looked-up token rows on GPU."""
        ids = input_ids.to(device=self.weight_packed.device, dtype=torch.long)
        packed_rows = F.embedding(ids, self.weight_packed)
        row_scales = F.embedding(ids, self.scales)

        lo = (packed_rows & 0x0F).to(torch.int8) - 8
        hi = ((packed_rows >> 4) & 0x0F).to(torch.int8) - 8
        unpacked = torch.stack((lo, hi), dim=-1).flatten(-2)

        out = unpacked.to(dtype=self.out_dtype) * row_scales
        if self.embed_scale is not None:
            out = out * self.embed_scale
        return out


def _resolve_real_embedding_weight(module: nn.Module) -> torch.Tensor:
    """Extract the real CPU/GPU weight tensor even if Accelerate offloaded it to meta."""
    weight = getattr(module, "weight", None)
    if isinstance(weight, torch.Tensor) and weight.device.type != "meta":
        return weight

    hook: Any = getattr(module, "_hf_hook", None)
    weights_map = getattr(hook, "weights_map", None) if hook is not None else None
    if weights_map is not None:
        try:
            mapped = weights_map["weight"]
            if isinstance(mapped, torch.Tensor) and mapped.device.type != "meta":
                return mapped
        except (KeyError, TypeError):
            pass

    raise RuntimeError(
        f"Cannot resolve non-meta weight tensor from embedding module '{type(module).__name__}'."
    )
