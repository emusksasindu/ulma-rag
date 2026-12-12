"""Discrete Coder agent that decodes executable code from a LatentPlan."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from src.agents.latent_planner import LatentPlan
from src.core.model_adapter import (
    UniversalModelAdapter,
    load_kv_cache,
    save_kv_cache,
    to_dynamic_cache,
)
from src.core.rope_utils import concat_kv_caches

DEFAULT_CODER_PROMPT = (
    "You are a precision code generator. Output syntactically exact code only."
)

_CODE_FENCE_RE = re.compile(r"```(?:[a-zA-Z0-9_+-]+)?\s*\n(.*?)```", re.DOTALL)


def extract_code_block(text: str) -> str:
    """Extract inner code from the first fenced markdown block, or return stripped text."""
    if not text:
        return ""
    match = _CODE_FENCE_RE.search(text)
    if match is not None:
        return match.group(1).strip()
    return text.strip()


class DiscreteCoder:
    """Autoregressively decodes discrete code tokens from a LatentPlan's KV-cache."""

    def __init__(
        self,
        adapter: UniversalModelAdapter,
        temperature: float = 0.1,
        max_new_tokens: int = 256,
        system_prompt: str = DEFAULT_CODER_PROMPT,
        system_prompt_cache_path: str | Path | None = None,
        repetition_penalty: float = 1.1,
    ) -> None:
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}.")
        if max_new_tokens <= 0:
            raise ValueError(f"max_new_tokens must be > 0, got {max_new_tokens}.")
        if repetition_penalty < 1.0:
            raise ValueError(
                f"repetition_penalty must be >= 1.0, got {repetition_penalty}."
            )

        self.adapter = adapter
        self.temperature = float(temperature)
        self.max_new_tokens = int(max_new_tokens)
        self.repetition_penalty = float(repetition_penalty)
        self.system_prompt = system_prompt
        self.system_prompt_cache_path = (
            Path(system_prompt_cache_path)
            if system_prompt_cache_path is not None
            else None
        )
        self._cached_system_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    def get_system_prompt_kv(self) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """Load or encode the Coder system prompt KV-cache when a cache path is configured."""
        if self.system_prompt_cache_path is None:
            return None
        if self._cached_system_kv is not None:
            return self._cached_system_kv

        cache_path = self.system_prompt_cache_path
        if cache_path.suffix == ".pt":
            cache_path = cache_path.with_suffix(".safetensors")

        if cache_path.exists():
            try:
                kv_pairs, _meta = load_kv_cache(cache_path)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to load coder system prompt KV-cache from '{cache_path}': {exc}"
                ) from exc
            self._cached_system_kv = kv_pairs
            return kv_pairs

        encoded = self.adapter.encode_text(self.system_prompt, return_kv=True)
        kv_pairs = encoded.kv_pairs
        if not kv_pairs:
            raise RuntimeError("Coder system prompt encoding returned an empty KV-cache.")

        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            save_kv_cache(kv_pairs, cache_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to save coder system prompt KV-cache to '{cache_path}': {exc}"
            ) from exc

        self._cached_system_kv = kv_pairs
        return kv_pairs

    def _tokenize_instruction(self, instruction: str) -> torch.Tensor:
        """Tokenize the coder instruction into a ``[1, seq_len]`` LongTensor."""
        tokenizer: Any = self.adapter.tokenizer
        text = instruction if instruction else "\n"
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

    def _get_stop_token_ids(self) -> set[int]:
        """Collect all EOS and end-of-turn stop token IDs from tokenizer and model config."""
        stop_ids: set[int] = set()
        tokenizer: Any = self.adapter.tokenizer
        model_cfg: Any = getattr(self.adapter.model, "config", None)
        text_cfg: Any = getattr(model_cfg, "text_config", None) if model_cfg is not None else None

        for candidate in (
            getattr(tokenizer, "eos_token_id", None),
            getattr(model_cfg, "eos_token_id", None) if model_cfg is not None else None,
            getattr(text_cfg, "eos_token_id", None) if text_cfg is not None else None,
        ):
            if isinstance(candidate, (list, tuple, set)):
                for item in candidate:
                    if item is not None and not isinstance(item, bool):
                        stop_ids.add(int(item))
            elif candidate is not None and not isinstance(candidate, bool):
                stop_ids.add(int(candidate))

        convert_fn = getattr(tokenizer, "convert_tokens_to_ids", None)
        if callable(convert_fn):
            unk_id = getattr(tokenizer, "unk_token_id", None)
            for token in ("<end_of_turn>", "<turn|>", "<|eot_id|>", "<|im_end|>"):
                try:
                    tid = convert_fn(token)
                except Exception:
                    continue
                if (
                    isinstance(tid, int)
                    and not isinstance(tid, bool)
                    and tid >= 0
                    and (unk_id is None or tid != int(unk_id))
                ):
                    stop_ids.add(tid)

        return stop_ids

    def _format_instruction(self, instruction: str) -> str:
        """Apply the tokenizer chat template when available, falling back to raw instruction."""
        tokenizer: Any = self.adapter.tokenizer
        apply_fn = getattr(tokenizer, "apply_chat_template", None)
        if callable(apply_fn) and getattr(tokenizer, "chat_template", None):
            try:
                formatted = apply_fn(
                    [{"role": "user", "content": instruction.strip()}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if isinstance(formatted, str) and formatted:
                    return formatted
                return instruction
            except Exception:
                return instruction
        return instruction

    def _sample_next_token(
        self,
        logits: torch.Tensor,
        generated_ids: list[int] | None = None,
    ) -> torch.Tensor:
        """Select the next token ID via repetition-penalized greedy or temperature sampling."""
        last_logits = logits[:, -1, :].float()
        if generated_ids and self.repetition_penalty > 1.0:
            last_logits = last_logits.clone()
            vocab_size = last_logits.shape[-1]
            unique_ids = sorted({tid for tid in generated_ids if 0 <= tid < vocab_size})
            if unique_ids:
                idx = torch.tensor(unique_ids, device=last_logits.device, dtype=torch.long)
                scores = last_logits.index_select(dim=-1, index=idx)
                penalized = torch.where(
                    scores > 0,
                    scores / self.repetition_penalty,
                    scores * self.repetition_penalty,
                )
                last_logits.index_copy_(dim=-1, index=idx, source=penalized)
        if self.temperature <= 1e-6:
            return torch.argmax(last_logits, dim=-1, keepdim=True)
        probs = F.softmax(last_logits / self.temperature, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    def _decode_token_ids(self, token_ids: list[int]) -> str:
        """Decode generated token IDs with graceful fallback for minimal tokenizers."""
        if not token_ids:
            return ""
        decode_fn = getattr(self.adapter.tokenizer, "decode", None)
        if callable(decode_fn):
            try:
                return str(decode_fn(token_ids, skip_special_tokens=True))
            except TypeError:
                return str(decode_fn(token_ids))
        return " ".join(str(tid) for tid in token_ids)

    def generate_code(
        self,
        plan: LatentPlan,
        instruction: str = "\n# Implementation:\n",
    ) -> str:
        """Prefill instruction against plan KV-cache or soft embeddings and decode code."""
        dev = self.adapter.device
        formatted = self._format_instruction(instruction)
        inst_ids = self._tokenize_instruction(formatted)
        stop_ids = self._get_stop_token_ids()
        coder_sys_kv = self.get_system_prompt_kv()

        generated_ids: list[int] = []
        if plan.communication_mode == "soft_embedding" or not plan.merged_kv:
            cache = None
            if coder_sys_kv:
                try:
                    cache = to_dynamic_cache(
                        [(k.to(dev), v.to(dev)) for k, v in coder_sys_kv]
                    )
                except Exception as exc:
                    raise RuntimeError(f"Failed to build DynamicCache: {exc}") from exc

            with torch.inference_mode():
                inst_embeds = self.adapter.embed_tokens(inst_ids)
                if (
                    plan.soft_embeddings is not None
                    and plan.soft_embeddings.ndim == 3
                    and plan.soft_embeddings.shape[1] > 0
                ):
                    soft_on_dev = plan.soft_embeddings.to(
                        device=dev,
                        dtype=inst_embeds.dtype,
                    )
                    combined_embeds = torch.cat((soft_on_dev, inst_embeds), dim=1)
                else:
                    combined_embeds = inst_embeds

                outputs = self.adapter.model(
                    inputs_embeds=combined_embeds,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                past_kv = outputs.past_key_values
                next_token = self._sample_next_token(outputs.logits, generated_ids)

                for _ in range(self.max_new_tokens):
                    token_id = int(next_token.item())
                    if token_id in stop_ids:
                        break
                    generated_ids.append(token_id)
                    if len(generated_ids) >= self.max_new_tokens:
                        break
                    outputs = self.adapter.model(
                        input_ids=next_token.to(device=dev, dtype=torch.long),
                        past_key_values=past_kv,
                        use_cache=True,
                        return_dict=True,
                    )
                    past_kv = outputs.past_key_values
                    next_token = self._sample_next_token(outputs.logits, generated_ids)
        else:
            if coder_sys_kv:
                merged_kv = concat_kv_caches(
                    [coder_sys_kv, plan.merged_kv],
                    self.adapter.rope_config,
                    apply_rope_shift=True,
                )
            else:
                merged_kv = plan.merged_kv

            try:
                cache = to_dynamic_cache(
                    [(k.to(dev), v.to(dev)) for k, v in merged_kv]
                )
            except Exception as exc:
                raise RuntimeError(f"Failed to build DynamicCache: {exc}") from exc

            with torch.inference_mode():
                outputs = self.adapter.model(
                    input_ids=inst_ids,
                    past_key_values=cache,
                    use_cache=True,
                    return_dict=True,
                )
                past_kv = outputs.past_key_values
                next_token = self._sample_next_token(outputs.logits, generated_ids)

                for _ in range(self.max_new_tokens):
                    token_id = int(next_token.item())
                    if token_id in stop_ids:
                        break
                    generated_ids.append(token_id)
                    if len(generated_ids) >= self.max_new_tokens:
                        break
                    outputs = self.adapter.model(
                        input_ids=next_token.to(device=dev, dtype=torch.long),
                        past_key_values=past_kv,
                        use_cache=True,
                        return_dict=True,
                    )
                    past_kv = outputs.past_key_values
                    next_token = self._sample_next_token(outputs.logits, generated_ids)

        decoded = self._decode_token_ids(generated_ids)
        return extract_code_block(decoded)
