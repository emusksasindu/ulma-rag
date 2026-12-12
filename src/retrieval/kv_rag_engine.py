"""KV-cache retrieval and RoPE-aligned merging engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from src.core.config import HardwareBudgetConfig, RetrievalConfig
from src.core.model_adapter import UniversalModelAdapter
from src.core.rope_utils import concat_kv_caches, estimate_kv_bytes
from src.indexer.dual_encoder import DualEncoder


@dataclass
class RetrievedContext:
    """Merged KV-cache context returned by :class:`KVRAGEngine`."""

    nodes: list[dict[str, Any]]
    kv_pairs: list[tuple[torch.Tensor, torch.Tensor]]
    total_seq_len: int
    estimated_kv_bytes: int
    rope_shifted: bool


class KVRAGEngine:
    """Retrieves top-k semantic code nodes, enforces KV VRAM budgets, and merges KV caches."""

    def __init__(
        self,
        dual_encoder: DualEncoder,
        adapter: UniversalModelAdapter,
        retrieval_config: RetrievalConfig,
        hardware_config: HardwareBudgetConfig | None = None,
    ) -> None:
        self.dual_encoder = dual_encoder
        self.adapter = adapter
        self.retrieval_config = retrieval_config
        self.hardware_config = hardware_config

    def retrieve_and_merge(
        self,
        query: str,
        top_k: int | None = None,
        apply_rope_shift: bool | None = None,
        target_device: str | torch.device | None = None,
    ) -> RetrievedContext:
        """Search for relevant nodes, load their KV caches within VRAM budget, and concatenate them."""
        k = (
            top_k
            if top_k is not None
            else int(getattr(self.retrieval_config, "top_k_semantic", getattr(self.retrieval_config, "top_k", 4)))
        )
        use_rope = (
            bool(apply_rope_shift)
            if apply_rope_shift is not None
            else bool(
                getattr(
                    self.retrieval_config,
                    "rope_reindexing",
                    getattr(self.retrieval_config, "apply_rope_shift", True),
                )
            )
        )

        if k <= 0:
            return RetrievedContext([], [], 0, 0, use_rope)

        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        include_neighbors = bool(getattr(self.retrieval_config, "traverse_call_graph", False))
        max_depth = int(getattr(self.retrieval_config, "max_dependency_depth", 1))
        try:
            nodes = self.dual_encoder.search(
                query,
                top_k=k,
                include_call_graph_neighbors=include_neighbors,
                max_dependency_depth=max_depth,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"KV-RAG retrieval failed: {exc}") from exc
        if not nodes:
            return RetrievedContext([], [], 0, 0, use_rope)

        budget_bytes: int | None = None
        if self.hardware_config is not None:
            limit_gb = float(self.hardware_config.kv_cache_vram_limit_gb)
            if limit_gb > 0:
                budget_bytes = int(limit_gb * (1024**3))
            else:
                budget_bytes = None
        else:
            budget_bytes = None

        dev: str | torch.device = target_device if target_device is not None else "cpu"

        candidate_ids = [
            str(node.get("node_id") or node.get("id"))
            for node in nodes
            if (node.get("node_id") or node.get("id"))
        ]
        try:
            batched_kvs = self.dual_encoder.load_nodes_kv_batch(candidate_ids, device=dev)
        except (OSError, RuntimeError, ValueError) as exc:
            raise RuntimeError(f"KV-RAG retrieval failed: {exc}") from exc

        loaded_chunks: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        selected_nodes: list[dict[str, Any]] = []
        accumulated_bytes = 0

        for node in nodes:
            node_id = node.get("node_id") or node.get("id")
            if not node_id:
                continue

            loaded = batched_kvs.get(str(node_id))
            if loaded is None:
                continue
            kv_pairs, _meta = loaded
            if not kv_pairs:
                continue

            chunk_bytes = estimate_kv_bytes(kv_pairs)
            if (
                budget_bytes is not None
                and loaded_chunks
                and (accumulated_bytes + chunk_bytes) > budget_bytes
            ):
                break

            loaded_chunks.append(kv_pairs)
            selected_nodes.append(node)
            accumulated_bytes += chunk_bytes

        if not loaded_chunks:
            return RetrievedContext([], [], 0, 0, use_rope)

        merged_kv = concat_kv_caches(
            loaded_chunks,
            self.adapter.rope_config,
            apply_rope_shift=use_rope,
        )
        total_seq_len = int(merged_kv[0][0].shape[2]) if merged_kv else 0
        total_bytes = estimate_kv_bytes(merged_kv)

        return RetrievedContext(
            nodes=selected_nodes,
            kv_pairs=merged_kv,
            total_seq_len=total_seq_len,
            estimated_kv_bytes=total_bytes,
            rope_shifted=use_rope,
        )
