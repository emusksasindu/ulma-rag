"""Dual-encoder AST indexing and semantic + call-graph retrieval."""

from __future__ import annotations

import dataclasses
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import torch

from src.core.config import ASTIndexingConfig
from src.core.model_adapter import UniversalModelAdapter, load_kv_cache, save_kv_cache
from src.indexer.ast_parser import ASTChunker, ASTNode

_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]")


@dataclass(slots=True)
class IndexStats:
    """Summary metrics from an indexing run."""

    total_nodes: int
    encoded_nodes: int
    reused_nodes: int
    removed_nodes: int
    elapsed_sec: float


def _json_safe(value: Any) -> Any:
    """Convert common Python/path objects into JSON-serializable structures."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, set):
        return sorted(_json_safe(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return value


def _safe_kv_filename(node_id: str) -> str:
    """Return a filesystem-safe filename for a node's KV-cache."""
    safe_id = _UNSAFE_FILENAME_RE.sub("_", node_id)
    return f"{safe_id}.safetensors"


def _node_to_metadata(node: ASTNode, kv_rel_path: str, seq_len: int) -> dict[str, Any]:
    """Serialize an ASTNode's metadata fields for manifest storage."""
    if dataclasses.is_dataclass(node):
        raw = dataclasses.asdict(node)
    else:
        raw = {
            k: v
            for k, v in vars(node).items()
            if not k.startswith("_")
        }

    # Omit potentially large prompt-formatted text if raw code is already present,
    # while keeping all core AST metadata fields JSON-serializable.
    meta = {k: _json_safe(v) for k, v in raw.items() if k != "enriched_code"}
    meta["node_id"] = node.node_id
    meta["content_hash"] = node.content_hash
    meta["kv_file"] = kv_rel_path
    meta["seq_len"] = int(seq_len)
    return meta


def _build_call_graph(nodes: list[ASTNode]) -> dict[str, list[str]]:
    """Resolve ASTNode call references into a {node_id: [target_node_ids]} adjacency map."""
    node_ids = {node.node_id for node in nodes}
    symbol_to_ids: dict[str, list[str]] = {}

    for node in nodes:
        candidates: list[str] = []
        for attr in ("name", "qualname", "symbol_name"):
            val = getattr(node, attr, None)
            if isinstance(val, str) and val:
                candidates.append(val)
                if "." in val:
                    candidates.append(val.rsplit(".", 1)[-1])
        for sym in candidates:
            symbol_to_ids.setdefault(sym, []).append(node.node_id)

    call_graph: dict[str, list[str]] = {}
    for node in nodes:
        raw_calls = (
            getattr(node, "calls", None)
            or getattr(node, "callees", None)
            or []
        )
        targets: list[str] = []
        seen: set[str] = set()
        for callee in raw_calls:
            if not isinstance(callee, str) or not callee:
                continue
            resolved: list[str] = []
            if callee in node_ids:
                resolved = [callee]
            elif callee in symbol_to_ids:
                resolved = symbol_to_ids[callee]
            elif "." in callee:
                short_name = callee.rsplit(".", 1)[-1]
                resolved = symbol_to_ids.get(short_name, [])

            for target_id in resolved:
                if target_id != node.node_id and target_id not in seen:
                    seen.add(target_id)
                    targets.append(target_id)
        call_graph[node.node_id] = targets

    return call_graph


class DualEncoder:
    """Encodes AST nodes into FAISS dense vectors and pre-computed KV-caches."""

    def __init__(
        self,
        adapter: UniversalModelAdapter,
        chunker: ASTChunker,
        config: ASTIndexingConfig,
    ) -> None:
        self.adapter = adapter
        self.chunker = chunker
        self.config = config
        self.storage_dir = Path(config.storage_dir)
        self.manifest_path = self.storage_dir / "manifest.json"
        self.call_graph_path = self.storage_dir / "call_graph.json"
        self.embeddings_path = self.storage_dir / "embeddings.npy"
        self.faiss_path = self.storage_dir / "vectors.faiss"
        self.kv_dir = self.storage_dir / "kv_store"

    def _get_model_id(self) -> str:
        """Resolve the model identifier from the adapter if available."""
        model_id = getattr(self.adapter, "model_id", None)
        if isinstance(model_id, str) and model_id:
            return model_id
        adapter_cfg = getattr(self.adapter, "config", None)
        cfg_model_id = getattr(adapter_cfg, "model_id", None)
        if isinstance(cfg_model_id, str) and cfg_model_id:
            return cfg_model_id
        return "unknown"

    def _load_manifest(self) -> dict[str, Any]:
        """Read and return manifest.json."""
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"Index manifest not found at {self.manifest_path}. Run index_repository first."
            )
        try:
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(
                f"Failed to read manifest at {self.manifest_path}: {exc}"
            ) from exc

    def _load_existing_state(
        self,
    ) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray], bool]:
        """Load previous manifest and embeddings if present and compatible."""
        if not self.manifest_path.exists():
            return {}, {}, False

        try:
            old_manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}, {}, False

        old_nodes: dict[str, dict[str, Any]] = old_manifest.get("nodes", {})
        pooling_matches = (
            old_manifest.get("pooling_strategy") == self.config.pooling_strategy
        )
        if not pooling_matches or not self.embeddings_path.exists():
            return old_nodes, {}, False

        try:
            old_embeddings = np.load(self.embeddings_path)
        except (OSError, ValueError):
            return old_nodes, {}, False

        old_ordered_ids: list[str] = old_manifest.get("ordered_ids", [])
        if (
            old_embeddings.ndim != 2
            or old_embeddings.shape[0] != len(old_ordered_ids)
        ):
            return old_nodes, {}, False

        old_vec_map = {
            node_id: np.asarray(old_embeddings[idx], dtype=np.float32)
            for idx, node_id in enumerate(old_ordered_ids)
        }
        return old_nodes, old_vec_map, True

    def index_repository(
        self,
        root_dir: str | Path,
        ignore_dirs: set[str] | None = None,
    ) -> IndexStats:
        """Parse and incrementally encode a repository into FAISS + KV-cache storage."""
        start_time = time.perf_counter()
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.kv_dir.mkdir(parents=True, exist_ok=True)

        nodes, call_graph = self.chunker.parse_repository(
            root_dir, ignore_dirs=ignore_dirs
        )
        old_nodes, old_vec_map, can_reuse = self._load_existing_state()

        ordered_ids: list[str] = []
        new_nodes_meta: dict[str, dict[str, Any]] = {}
        embeddings_list: list[np.ndarray] = []
        active_kv_paths: set[Path] = set()

        encoded_nodes = 0
        reused_nodes = 0

        for node in nodes:
            kv_filename = _safe_kv_filename(node.node_id)
            kv_rel = f"kv_store/{kv_filename}"
            kv_abs = self.storage_dir / kv_rel

            old_entry = old_nodes.get(node.node_id)
            old_kv_rel = (
                old_entry.get("kv_file", kv_rel)
                if isinstance(old_entry, dict)
                else kv_rel
            )
            old_kv_abs = self.storage_dir / old_kv_rel

            if (
                can_reuse
                and isinstance(old_entry, dict)
                and old_entry.get("content_hash") == node.content_hash
                and old_kv_abs.exists()
                and node.node_id in old_vec_map
            ):
                vec = old_vec_map[node.node_id]
                seq_len = int(old_entry.get("seq_len", 0))
                meta = _node_to_metadata(node, old_kv_rel, seq_len)
                active_kv_paths.add(old_kv_abs.resolve())
                reused_nodes += 1
            else:
                out = self.adapter.encode_text(
                    node.enriched_code,
                    max_length=self.config.max_ast_tokens,
                    pooling=self.config.pooling_strategy,
                    return_kv=True,
                )
                if not out.kv_pairs:
                    raise RuntimeError(
                        f"Adapter returned empty kv_pairs for node '{node.node_id}'."
                    )

                save_kv_cache(
                    out.kv_pairs,
                    kv_abs,
                    metadata={
                        "node_id": node.node_id,
                        "content_hash": node.content_hash,
                        "seq_len": str(out.seq_len),
                    },
                )
                vec = (
                    out.embedding.detach()
                    .squeeze(0)
                    .cpu()
                    .numpy()
                    .astype(np.float32)
                    .reshape(-1)
                )
                meta = _node_to_metadata(node, kv_rel, int(out.seq_len))
                active_kv_paths.add(kv_abs.resolve())
                encoded_nodes += 1

            ordered_ids.append(node.node_id)
            new_nodes_meta[node.node_id] = meta
            embeddings_list.append(vec)

        current_ids = set(ordered_ids)
        removed_ids = set(old_nodes.keys()) - current_ids
        removed_nodes = len(removed_ids)

        # Delete stale KV files for removed nodes and any unreferenced files in kv_store
        for removed_id in removed_ids:
            old_entry = old_nodes.get(removed_id, {})
            stale_rel = old_entry.get("kv_file") or f"kv_store/{_safe_kv_filename(removed_id)}"
            stale_path = self.storage_dir / stale_rel
            if stale_path.exists() and stale_path.resolve() not in active_kv_paths:
                stale_path.unlink(missing_ok=True)

        for existing_kv in self.kv_dir.glob("*.safetensors"):
            if existing_kv.resolve() not in active_kv_paths:
                existing_kv.unlink(missing_ok=True)

        # Persist embeddings and FAISS index
        if embeddings_list:
            matrix = np.ascontiguousarray(np.vstack(embeddings_list), dtype=np.float32)
            dim = int(matrix.shape[1])
            index = faiss.IndexFlatIP(dim)
            index.add(matrix)
            faiss.write_index(index, str(self.faiss_path))
            np.save(self.embeddings_path, matrix)
        else:
            np.save(self.embeddings_path, np.empty((0, 0), dtype=np.float32))
            if self.faiss_path.exists():
                self.faiss_path.unlink()

        # Persist call graph and manifest
        if not call_graph and nodes:
            call_graph = _build_call_graph(nodes)
        manifest = {
            "version": 1,
            "model_id": self._get_model_id(),
            "pooling_strategy": self.config.pooling_strategy,
            "ordered_ids": ordered_ids,
            "nodes": new_nodes_meta,
        }
        try:
            self.call_graph_path.write_text(
                json.dumps(call_graph, indent=2), encoding="utf-8"
            )
            self.manifest_path.write_text(
                json.dumps(manifest, indent=2), encoding="utf-8"
            )
        except OSError as exc:
            raise RuntimeError(
                f"Failed to persist ULMA index metadata under '{self.storage_dir}': {exc}"
            ) from exc

        return IndexStats(
            total_nodes=len(nodes),
            encoded_nodes=encoded_nodes,
            reused_nodes=reused_nodes,
            removed_nodes=removed_nodes,
            elapsed_sec=time.perf_counter() - start_time,
        )

    def search(
        self,
        query: str,
        top_k: int = 4,
        include_call_graph_neighbors: bool = False,
        max_dependency_depth: int = 1,
    ) -> list[dict[str, Any]]:
        """Search indexed AST nodes by semantic similarity and optional multi-hop call-graph expansion."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0.")
        if max_dependency_depth < 0:
            raise ValueError("max_dependency_depth must be >= 0.")

        manifest = self._load_manifest()
        ordered_ids: list[str] = manifest.get("ordered_ids", [])
        nodes_map: dict[str, dict[str, Any]] = manifest.get("nodes", {})

        if not ordered_ids or not self.faiss_path.exists():
            return []

        index = faiss.read_index(str(self.faiss_path))
        if index.ntotal == 0:
            return []

        call_graph: dict[str, list[str]] = {}
        if self.call_graph_path.exists():
            try:
                call_graph = json.loads(
                    self.call_graph_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                call_graph = {}
        else:
            call_graph = {}

        out = self.adapter.encode_text(
            query,
            max_length=self.config.max_ast_tokens,
            pooling=self.config.pooling_strategy,
            return_kv=False,
        )
        query_vec = np.ascontiguousarray(
            out.embedding.detach()
            .squeeze(0)
            .cpu()
            .numpy()
            .astype(np.float32)
            .reshape(1, -1)
        )

        k = min(top_k, int(index.ntotal))
        scores, indices = index.search(query_vec, k)

        results: list[dict[str, Any]] = []
        seen_ids: set[str] = set()

        for score, idx in zip(scores[0], indices[0], strict=True):
            if idx < 0 or idx >= len(ordered_ids):
                continue
            node_id = ordered_ids[idx]
            if node_id in seen_ids or node_id not in nodes_map:
                continue
            seen_ids.add(node_id)
            entry = dict(nodes_map[node_id])
            entry["node_id"] = node_id
            entry["score"] = float(score)
            entry["source"] = "semantic"
            results.append(entry)

        if include_call_graph_neighbors and max_dependency_depth > 0:
            frontier = [r["node_id"] for r in results]
            for depth in range(max_dependency_depth):
                next_frontier: list[str] = []
                for node_id in frontier:
                    for neighbor_id in call_graph.get(node_id, []):
                        if neighbor_id in seen_ids or neighbor_id not in nodes_map:
                            continue
                        seen_ids.add(neighbor_id)
                        neighbor_entry = dict(nodes_map[neighbor_id])
                        neighbor_entry["node_id"] = neighbor_id
                        neighbor_entry["score"] = 0.0
                        neighbor_entry["source"] = "call_graph"
                        neighbor_entry["hop"] = depth + 1
                        results.append(neighbor_entry)
                        next_frontier.append(neighbor_id)
                if not next_frontier:
                    break
                else:
                    frontier = next_frontier
        else:
            return results

        return results

    def load_node_kv(
        self,
        node_id: str,
        device: str | torch.device = "cpu",
    ) -> Any:
        """Load the pre-computed KV-cache for a specific indexed node."""
        manifest = self._load_manifest()
        nodes_map: dict[str, dict[str, Any]] = manifest.get("nodes", {})
        if node_id not in nodes_map:
            raise KeyError(f"Node '{node_id}' not found in manifest.")

        kv_rel = nodes_map[node_id].get("kv_file")
        if not kv_rel:
            raise FileNotFoundError(f"No kv_file recorded for node '{node_id}'.")

        kv_path = self.storage_dir / kv_rel
        if not kv_path.exists():
            raise FileNotFoundError(
                f"KV-cache file for node '{node_id}' not found at {kv_path}."
            )

        return load_kv_cache(kv_path, device=device)

    def load_nodes_kv_batch(
        self,
        node_ids: list[str],
        device: str | torch.device = "cpu",
    ) -> dict[str, tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, str]]]:
        """Batch-load pre-computed KV-caches with a single manifest read (avoids N+1 I/O)."""
        if not node_ids:
            return {}

        manifest = self._load_manifest()
        nodes_map: dict[str, dict[str, Any]] = manifest.get("nodes", {})
        loaded: dict[str, tuple[list[tuple[torch.Tensor, torch.Tensor]], dict[str, str]]] = {}
        for node_id in node_ids:
            entry = nodes_map.get(node_id)
            if not isinstance(entry, dict):
                continue
            kv_rel = entry.get("kv_file")
            if not kv_rel:
                continue
            kv_path = self.storage_dir / kv_rel
            if not kv_path.exists():
                continue
            loaded[node_id] = load_kv_cache(kv_path, device=device)
        return loaded
