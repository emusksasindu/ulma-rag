"""RoPE (Rotary Position Embedding) shifting and KV-cache concatenation utilities."""

from __future__ import annotations

import torch

from src.core.model_adapter import RoPEConfig


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the last dimension of ``x`` by splitting it in half and swapping with negation."""
    last_dim = x.shape[-1]
    if last_dim % 2 != 0:
        raise ValueError(f"rotate_half requires an even last dimension, got {last_dim}")
    half = last_dim // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def compute_rope_cos_sin(
    positions: torch.Tensor,
    rope_config: RoPEConfig,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RoPE cosine and sine tables of shape ``[seq_len, rotary_dim]``."""
    if positions.ndim != 1:
        raise ValueError(
            f"positions must be a 1D tensor of shape [seq_len], got shape {tuple(positions.shape)}"
        )

    rotary_dim = int(rope_config.head_dim * rope_config.partial_rotary_factor)
    if rotary_dim <= 0 or rotary_dim % 2 != 0:
        raise ValueError(
            f"rotary_dim must be a positive even integer, got {rotary_dim} "
            f"(head_dim={rope_config.head_dim}, partial_rotary_factor={rope_config.partial_rotary_factor})"
        )

    dev = torch.device(device) if device is not None else positions.device
    pos = positions.to(device=dev, dtype=torch.float32)

    inv_freq = 1.0 / (
        rope_config.rope_theta
        ** (torch.arange(0, rotary_dim, 2, device=dev, dtype=torch.float32) / rotary_dim)
    )

    if rope_config.scaling_type == "linear" and rope_config.scaling_factor > 0:
        pos = pos / rope_config.scaling_factor

    freqs = torch.outer(pos.float(), inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


def shift_key_positions(
    key: torch.Tensor,
    position_offset: int,
    rope_config: RoPEConfig,
) -> torch.Tensor:
    """Apply a relative RoPE rotation to a 4D key tensor ``[B, num_kv_heads, seq_len, head_dim]``."""
    if key.ndim != 4:
        raise ValueError(
            f"Expected 4D key tensor [B, num_kv_heads, seq_len, head_dim], got shape {tuple(key.shape)}"
        )

    if position_offset == 0:
        return key

    seq_len = key.shape[2]
    head_dim = key.shape[3]
    rotary_dim = int(rope_config.head_dim * rope_config.partial_rotary_factor)
    if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim > head_dim:
        raise ValueError(
            f"Invalid rotary_dim={rotary_dim} for key head_dim={head_dim}"
        )

    positions = torch.full(
        (seq_len,),
        float(position_offset),
        device=key.device,
        dtype=torch.float32,
    )
    cos, sin = compute_rope_cos_sin(
        positions,
        rope_config,
        device=key.device,
        dtype=torch.float32,
    )
    cos = cos.view(1, 1, seq_len, rotary_dim)
    sin = sin.view(1, 1, seq_len, rotary_dim)

    k_rot = key[..., :rotary_dim].float()
    k_shifted = ((k_rot * cos) + (rotate_half(k_rot) * sin)).to(dtype=key.dtype)

    if rotary_dim < head_dim:
        k_pass = key[..., rotary_dim:]
        return torch.cat((k_shifted, k_pass), dim=-1)
    return k_shifted


def concat_kv_caches(
    kv_chunks: list[list[tuple[torch.Tensor, torch.Tensor]]],
    rope_config: RoPEConfig,
    apply_rope_shift: bool = True,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Concatenate per-node KV caches along sequence dimension with optional RoPE shifting."""
    if not kv_chunks:
        raise ValueError("kv_chunks must be non-empty")

    num_layers = len(kv_chunks[0])
    if num_layers == 0:
        raise ValueError("Each KV chunk must contain at least one layer")

    for idx, chunk in enumerate(kv_chunks):
        if len(chunk) != num_layers:
            raise ValueError(
                f"KV chunk {idx} has {len(chunk)} layers, expected {num_layers}"
            )

    layer_keys: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    layer_values: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]
    layer_offsets: list[int] = [0] * num_layers
    target_device = kv_chunks[0][0][0].device

    for chunk in kv_chunks:
        min_chunk_len = min(int(k.shape[2]) for k, _ in chunk)
        for layer_idx, (k, v) in enumerate(chunk):
            if k.device != target_device:
                k = k.to(device=target_device)
            if v.device != target_device:
                v = v.to(device=target_device)
            if k.ndim != 4 or v.ndim != 4:
                raise ValueError(
                    f"Expected 4D K/V tensors at layer {layer_idx}, "
                    f"got K={tuple(k.shape)}, V={tuple(v.shape)}"
                )
            if int(k.shape[2]) > min_chunk_len:
                k = k[:, :, -min_chunk_len:, :]
                v = v[:, :, -min_chunk_len:, :]

            offset = layer_offsets[layer_idx]
            if apply_rope_shift and offset != 0:
                layer_rope = rope_config
                if rope_config.per_layer_rope and layer_idx in rope_config.per_layer_rope:
                    l_theta, l_head_dim, l_partial = rope_config.per_layer_rope[layer_idx]
                    layer_rope = RoPEConfig(
                        rope_theta=l_theta,
                        head_dim=int(k.shape[-1]) if int(k.shape[-1]) != l_head_dim else l_head_dim,
                        partial_rotary_factor=l_partial,
                        scaling_type=rope_config.scaling_type,
                        scaling_factor=rope_config.scaling_factor,
                        num_key_value_heads=rope_config.num_key_value_heads,
                        num_attention_heads=rope_config.num_attention_heads,
                        num_hidden_layers=rope_config.num_hidden_layers,
                        layer_types=rope_config.layer_types,
                    )
                elif int(k.shape[-1]) != rope_config.head_dim:
                    layer_rope = RoPEConfig(
                        rope_theta=rope_config.rope_theta,
                        head_dim=int(k.shape[-1]),
                        partial_rotary_factor=rope_config.partial_rotary_factor,
                        scaling_type=rope_config.scaling_type,
                        scaling_factor=rope_config.scaling_factor,
                        num_key_value_heads=rope_config.num_key_value_heads,
                        num_attention_heads=rope_config.num_attention_heads,
                        num_hidden_layers=rope_config.num_hidden_layers,
                        layer_types=rope_config.layer_types,
                    )
                else:
                    layer_rope = rope_config
                k_shifted = shift_key_positions(k, offset, layer_rope)
            else:
                k_shifted = k

            layer_keys[layer_idx].append(k_shifted)
            layer_values[layer_idx].append(v)
            layer_offsets[layer_idx] += int(k.shape[2])

    return [
        (torch.cat(layer_keys[layer_idx], dim=2), torch.cat(layer_values[layer_idx], dim=2))
        for layer_idx in range(num_layers)
    ]


def estimate_kv_bytes(kv_pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> int:
    """Estimate total memory footprint in bytes for a list of ``(key, value)`` tensors."""
    total_bytes = 0
    for k, v in kv_pairs:
        total_bytes += k.numel() * k.element_size() + v.numel() * v.element_size()
    return total_bytes
