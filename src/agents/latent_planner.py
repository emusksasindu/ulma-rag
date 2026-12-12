"""Latent Planner agent operating in continuous hidden/KV space without discrete decoding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.core.model_adapter import (
    UniversalModelAdapter,
    extract_kv_tensors,
    load_kv_cache,
    save_kv_cache,
    to_dynamic_cache,
)
from src.core.rope_utils import concat_kv_caches

DEFAULT_PLANNER_PROMPT = (
    "You are the ULMA Latent Architect. Analyze the retrieved repository context "
    "and user request in latent space, identify the exact interfaces and invariants, "
    "and prepare a complete, bug-free implementation plan."
)

VALID_COMMUNICATION_MODES: frozenset[str] = frozenset(
    {"kv_cache", "soft_embedding", "hybrid"}
)


@dataclass
class LatentPlan:
    """Output of latent-space planning passed directly to the DiscreteCoder."""

    merged_kv: list[tuple[torch.Tensor, torch.Tensor]]
    soft_embeddings: torch.Tensor
    total_seq_len: int
    steps_executed: int
    communication_mode: str
    evicted_raw_tokens: int = 0


class LatentPlanner:
    """Plans solutions in continuous latent space via KV-cache merging and soft embeddings."""

    def __init__(
        self,
        adapter: UniversalModelAdapter,
        system_prompt: str = DEFAULT_PLANNER_PROMPT,
        system_prompt_cache_path: str | Path | None = None,
        communication_mode: str = "hybrid",
        temperature: float = 0.7,
        latent_steps: int = 3,
        evict_raw_code_kv_after_plan: bool = False,
    ) -> None:
        if communication_mode not in VALID_COMMUNICATION_MODES:
            raise ValueError(
                f"Invalid communication_mode '{communication_mode}'. "
                f"Expected one of {sorted(VALID_COMMUNICATION_MODES)}."
            )
        if temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {temperature}.")
        if latent_steps < 1:
            raise ValueError(f"latent_steps must be >= 1, got {latent_steps}.")

        self.adapter = adapter
        self.system_prompt = system_prompt
        self.system_prompt_cache_path = (
            Path(system_prompt_cache_path)
            if system_prompt_cache_path is not None
            else None
        )
        self.communication_mode = communication_mode
        self.temperature = float(temperature)
        self.latent_steps = int(latent_steps)
        self.evict_raw_code_kv_after_plan = bool(evict_raw_code_kv_after_plan)
        self._cached_system_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    def get_system_prompt_kv(self) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Load cached system prompt KV-cache or encode and persist it on first use."""
        if self._cached_system_kv is not None:
            return self._cached_system_kv

        if (
            self.system_prompt_cache_path is not None
            and self.system_prompt_cache_path.exists()
        ):
            kv_pairs, _meta = load_kv_cache(self.system_prompt_cache_path)
            self._cached_system_kv = kv_pairs
            return kv_pairs

        encoded = self.adapter.encode_text(self.system_prompt, return_kv=True)
        kv_pairs = encoded.kv_pairs
        if not kv_pairs:
            raise RuntimeError("System prompt encoding returned an empty KV-cache.")

        if self.system_prompt_cache_path is not None:
            self.system_prompt_cache_path.parent.mkdir(parents=True, exist_ok=True)
            save_kv_cache(kv_pairs, self.system_prompt_cache_path)

        self._cached_system_kv = kv_pairs
        return kv_pairs

    def compute_soft_embedding(
        self,
        hidden_state: torch.Tensor,
        temperature: float | None = None,
    ) -> torch.Tensor:
        """Project a hidden state through lm_head -> Softmax(/tau) -> embed_tokens.weight.

        Returns a continuous soft embedding of shape ``[B, 1, hidden_size]``.
        """
        tau = self.temperature if temperature is None else float(temperature)
        if tau <= 0:
            raise ValueError(f"temperature must be > 0, got {tau}.")

        if hidden_state.ndim == 1:
            h = hidden_state.unsqueeze(0)
        elif hidden_state.ndim == 2:
            h = hidden_state
        elif hidden_state.ndim == 3:
            h = hidden_state[:, -1, :]
        else:
            raise ValueError(
                f"Expected hidden_state with 1, 2, or 3 dims, got shape {tuple(hidden_state.shape)}."
            )

        lm_head = self.adapter.lm_head
        embed_weight = self.adapter.embed_tokens.weight

        lm_weight = getattr(lm_head, "weight", None)
        if isinstance(lm_weight, torch.Tensor):
            h_in = h.to(device=lm_weight.device, dtype=lm_weight.dtype)
        else:
            h_in = h.to(device=self.adapter.device)

        logits = lm_head(h_in)
        probs = F.softmax(logits.float() / tau, dim=-1)

        if embed_weight.shape[0] > 65536:
            # Memory-efficient top-K sparse blend for large-vocab models (e.g. Gemma 262k)
            k = min(64, probs.shape[-1])
            top_probs, top_ids = torch.topk(probs, k=k, dim=-1)
            top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            top_vecs = self.adapter.embed_tokens(top_ids).float()
            soft_emb = torch.einsum("bk,bkh->bh", top_probs.to(top_vecs.device), top_vecs)
        else:
            embed_f32 = embed_weight.to(device=probs.device, dtype=torch.float32)
            soft_emb = torch.matmul(probs, embed_f32)
        return soft_emb.to(device=self.adapter.device, dtype=embed_weight.dtype).unsqueeze(1)

    def _compute_soft_embedding_with_ple(
        self,
        hidden_state: torch.Tensor,
        temperature: float | None = None,
        ple_top_k: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute soft embedding and optional Top-K Sparse Soft Per-Layer Embeddings (for PLE models like Gemma-4)."""
        tau = self.temperature if temperature is None else float(temperature)
        if tau <= 0:
            raise ValueError(f"temperature must be > 0, got {tau}.")

        h = hidden_state[:, -1, :] if hidden_state.ndim == 3 else (
            hidden_state.unsqueeze(0) if hidden_state.ndim == 1 else hidden_state
        )
        lm_head = self.adapter.lm_head
        embed_weight = self.adapter.embed_tokens.weight
        lm_weight = getattr(lm_head, "weight", None)
        h_in = (
            h.to(device=lm_weight.device, dtype=lm_weight.dtype)
            if isinstance(lm_weight, torch.Tensor)
            else h.to(device=self.adapter.device)
        )
        logits = lm_head(h_in)
        probs = F.softmax(logits.float() / tau, dim=-1)

        if embed_weight.shape[0] > 65536:
            k = min(64, probs.shape[-1])
            top_probs, top_ids = torch.topk(probs, k=k, dim=-1)
            top_probs = top_probs / top_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            top_vecs = self.adapter.embed_tokens(top_ids).float()
            soft_emb = torch.einsum("bk,bkh->bh", top_probs.to(top_vecs.device), top_vecs)
        else:
            embed_f32 = embed_weight.to(device=probs.device, dtype=torch.float32)
            soft_emb = torch.matmul(probs, embed_f32)
        soft_emb = soft_emb.to(device=self.adapter.device, dtype=embed_weight.dtype).unsqueeze(1)

        ple_embed = getattr(self.adapter.backbone, "embed_tokens_per_layer", None)
        ple_dim = int(getattr(self.adapter.backbone, "hidden_size_per_layer_input", 0) or 0)
        if ple_embed is None or ple_dim <= 0:
            return soft_emb, None

        k_ple = min(ple_top_k, probs.shape[-1])
        p_probs, p_ids = torch.topk(probs, k=k_ple, dim=-1)
        p_probs = p_probs / p_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        ple_vecs = ple_embed(p_ids).float()
        blended_ple = torch.einsum("bk,bkd->bd", p_probs.to(ple_vecs.device), ple_vecs)
        num_layers = blended_ple.shape[-1] // ple_dim
        soft_ple = blended_ple.view(blended_ple.shape[0], 1, num_layers, ple_dim)
        return soft_emb, soft_ple.to(device=self.adapter.device, dtype=embed_weight.dtype)

    def _tokenize_text(self, text: str) -> torch.Tensor:
        """Tokenize text into a ``[1, seq_len]`` tensor on the adapter device."""
        tokenizer: Any = self.adapter.tokenizer
        try:
            encoded = tokenizer(
                text,
                return_tensors="pt",
                add_special_tokens=False,
            )
        except TypeError:
            encoded = tokenizer(text, return_tensors="pt")

        if isinstance(encoded, dict) or hasattr(encoded, "get"):
            input_ids = encoded["input_ids"]
        else:
            input_ids = encoded

        if not isinstance(input_ids, torch.Tensor):
            input_ids = torch.tensor(input_ids, dtype=torch.long)
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        if input_ids.shape[-1] == 0:
            fallback_id = getattr(tokenizer, "bos_token_id", None)
            if fallback_id is None:
                fallback_id = getattr(tokenizer, "eos_token_id", 0) or 0
            input_ids = torch.tensor([[int(fallback_id)]], dtype=torch.long)

        return input_ids.to(device=self.adapter.device, dtype=torch.long)

    def plan(
        self,
        query: str,
        context_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        extra_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> LatentPlan:
        """Run latent-space reasoning over merged KV-caches and continuous thought steps."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        sys_kv = self.get_system_prompt_kv()
        sys_len = int(sys_kv[0][0].shape[-2]) if sys_kv else 0
        ctx_len = int(context_kv[0][0].shape[-2]) if context_kv else 0

        segments: list[list[tuple[torch.Tensor, torch.Tensor]]] = [sys_kv]
        if context_kv:
            segments.append(context_kv)
        if extra_kv:
            segments.append(extra_kv)

        if len(segments) > 1:
            merged_prefix = concat_kv_caches(
                segments,
                self.adapter.rope_config,
                apply_rope_shift=True,
            )
        else:
            merged_prefix = sys_kv

        dev = self.adapter.device
        prefix_on_device = [(k.to(dev), v.to(dev)) for k, v in merged_prefix]
        try:
            cache = to_dynamic_cache(prefix_on_device)
        except Exception as exc:
            raise RuntimeError(f"Failed to build DynamicCache: {exc}") from exc

        q_ids = self._tokenize_text(query)

        soft_steps: list[torch.Tensor] = []
        with torch.inference_mode():
            outputs = self.adapter.backbone(
                input_ids=q_ids,
                past_key_values=cache,
                use_cache=True,
                return_dict=True,
            )
            last_hidden = outputs.last_hidden_state
            past_kv = outputs.past_key_values

            if self.communication_mode == "kv_cache":
                steps_executed = 0
                soft_embeddings = torch.empty(
                    (1, 0, last_hidden.shape[-1]),
                    dtype=last_hidden.dtype,
                    device=last_hidden.device,
                )
            else:
                for _ in range(self.latent_steps):
                    soft_emb, soft_ple = self._compute_soft_embedding_with_ple(last_hidden[:, -1, :])
                    soft_steps.append(soft_emb)
                    step_kwargs: dict[str, Any] = {
                        "inputs_embeds": soft_emb.to(device=dev),
                        "past_key_values": past_kv,
                        "use_cache": True,
                        "return_dict": True,
                    }
                    if soft_ple is not None:
                        step_kwargs["per_layer_inputs"] = soft_ple
                    outputs = self.adapter.backbone(**step_kwargs)
                    last_hidden = outputs.last_hidden_state
                    past_kv = outputs.past_key_values

                soft_embeddings = torch.cat(soft_steps, dim=1)
                steps_executed = self.latent_steps

            final_kv = extract_kv_tensors(past_kv)

        evicted_raw_tokens = 0
        if self.communication_mode == "soft_embedding":
            final_kv = []
            evicted_raw_tokens = ctx_len
        elif self.evict_raw_code_kv_after_plan and ctx_len > 0 and final_kv:
            final_kv = [
                (
                    torch.cat((k[:, :, :sys_len, :], k[:, :, sys_len + ctx_len :, :]), dim=2),
                    torch.cat((v[:, :, :sys_len, :], v[:, :, sys_len + ctx_len :, :]), dim=2),
                )
                for k, v in final_kv
            ]
            evicted_raw_tokens = ctx_len
        else:
            pass

        total_seq_len = (
            int(final_kv[0][0].shape[-2])
            if final_kv
            else int(soft_embeddings.shape[1])
        )
        return LatentPlan(
            merged_kv=final_kv,
            soft_embeddings=soft_embeddings,
            total_seq_len=total_seq_len,
            steps_executed=steps_executed,
            communication_mode=self.communication_mode,
            evicted_raw_tokens=evicted_raw_tokens,
        )
