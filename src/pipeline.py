"""End-to-end ULMA pipeline orchestrating AST indexing, KV-RAG, latent planning, coding, and verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass, is_dataclass
import inspect
from pathlib import Path
import time
from typing import Any

import torch

from src.agents.discrete_coder import DiscreteCoder
from src.agents.latent_planner import DEFAULT_PLANNER_PROMPT, LatentPlanner
from src.agents.sandbox_verifier import SandboxVerifier, VerificationResult
from src.core.config import ULMAConfig
from src.core.model_adapter import UniversalModelAdapter
from src.indexer.ast_parser import ASTChunker
from src.indexer.dual_encoder import DualEncoder, IndexStats
from src.retrieval.kv_rag_engine import KVRAGEngine


@dataclass
class PipelineResult:
    """Consolidated result of a full ULMA solve run."""

    code: str
    verification: VerificationResult | None
    attempts: int
    retrieved_nodes: list[dict[str, Any]]
    latent_steps: int
    elapsed_sec: float


def _build_with_matching_kwargs(cls: type[Any], candidates: dict[str, Any]) -> Any:
    """Instantiate ``cls`` by matching available candidate arguments to its ``__init__`` signature."""
    sig = inspect.signature(cls.__init__)
    params = sig.parameters
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    kwargs: dict[str, Any] = {}
    for name, param in params.items():
        if name == "self":
            continue
        if name in candidates:
            kwargs[name] = candidates[name]
    if accepts_var_kw and not kwargs:
        kwargs = {k: v for k, v in candidates.items() if v is not None}
    return cls(**kwargs)


def _normalize_retrieved_nodes(raw_nodes: Any) -> list[dict[str, Any]]:
    """Convert retrieved node objects/dataclasses/dicts into JSON-friendly dicts."""
    if not raw_nodes:
        return []
    normalized: list[dict[str, Any]] = []
    for item in raw_nodes:
        if isinstance(item, dict):
            normalized.append(dict(item))
        elif is_dataclass(item):
            normalized.append(asdict(item))
        elif hasattr(item, "__dict__"):
            normalized.append(dict(vars(item)))
        else:
            normalized.append({"node": str(item)})
    return normalized


class ULMAPipeline:
    """Unified Latent Multi-Agent orchestration pipeline."""

    def __init__(
        self,
        config: ULMAConfig,
        adapter: UniversalModelAdapter,
    ) -> None:
        self.config = config
        self.adapter = adapter

        raw_cfg = config.raw if isinstance(getattr(config, "raw", None), dict) else {}
        agent_cfg: dict[str, Any] = raw_cfg.get("latent_agents", {}) or {}
        agents_sub: dict[str, Any] = agent_cfg.get("agents", {}) or {}
        planner_sub: dict[str, Any] = agents_sub.get("planner", {}) or {}
        coder_sub: dict[str, Any] = agents_sub.get("coder", {}) or {}
        debugger_sub: dict[str, Any] = agents_sub.get("debugger", {}) or {}

        self.chunker = ASTChunker(
            languages=config.ast_indexing.languages,
            include_parent_context=config.ast_indexing.include_parent_context,
            max_ast_tokens=config.ast_indexing.max_ast_tokens,
        )
        self.encoder = DualEncoder(
            adapter=adapter,
            chunker=self.chunker,
            config=config.ast_indexing,
        )
        self.rag_engine = KVRAGEngine(
            dual_encoder=self.encoder,
            adapter=adapter,
            retrieval_config=config.retrieval,
            hardware_config=config.hardware_budget,
        )

        self.planner = LatentPlanner(
            adapter=adapter,
            system_prompt=str(
                planner_sub.get("system_prompt", agent_cfg.get("system_prompt", DEFAULT_PLANNER_PROMPT))
            ),
            system_prompt_cache_path=(
                planner_sub.get("system_prompt_cache")
                or agent_cfg.get("system_prompt_cache_path")
            ),
            communication_mode=str(
                agent_cfg.get("communication_mode", "hybrid")
            ),
            temperature=float(
                agent_cfg.get(
                    "soft_embedding_temperature",
                    agent_cfg.get("planner_temperature", agent_cfg.get("temperature", 0.7)),
                )
            ),
            latent_steps=int(
                agent_cfg.get("latent_reasoning_steps", agent_cfg.get("latent_steps", 3))
            ),
            evict_raw_code_kv_after_plan=bool(
                agent_cfg.get("evict_raw_code_kv_after_plan", False)
            ),
        )
        repetition_penalty = float(coder_sub.get("repetition_penalty", 1.1))
        self.coder = DiscreteCoder(
            adapter=adapter,
            temperature=float(
                coder_sub.get("temperature", agent_cfg.get("coder_temperature", 0.1))
            ),
            max_new_tokens=int(
                coder_sub.get("max_new_tokens", agent_cfg.get("max_new_tokens", 256))
            ),
            system_prompt_cache_path=coder_sub.get("system_prompt_cache"),
            repetition_penalty=repetition_penalty,
        )
        self.verifier = SandboxVerifier(
            timeout_sec=int(
                debugger_sub.get("sandbox_timeout_sec", agent_cfg.get("sandbox_timeout_sec", 5))
            ),
            system_prompt_cache_path=debugger_sub.get("system_prompt_cache"),
        )
        self.default_max_loops = int(
            debugger_sub.get(
                "max_self_correction_loops",
                agent_cfg.get("max_verification_loops", agent_cfg.get("max_loops", 3)),
            )
        )

    def index_repository(
        self,
        root_dir: str | Path,
        ignore_dirs: set[str] | None = None,
    ) -> IndexStats:
        """Index all supported source files in ``root_dir`` using the DualEncoder."""
        sig = inspect.signature(self.encoder.index_repository)
        if "ignore_dirs" in sig.parameters:
            return self.encoder.index_repository(root_dir, ignore_dirs=ignore_dirs)
        return self.encoder.index_repository(root_dir)

    def _retrieve_context(
        self, query: str
    ) -> tuple[list[tuple[torch.Tensor, torch.Tensor]] | None, list[dict[str, Any]]]:
        """Retrieve relevant KV-cache tensors and node metadata from KVRAGEngine."""
        ctx = self.rag_engine.retrieve_and_merge(query)
        context_kv = ctx.kv_pairs if ctx.kv_pairs else None
        return context_kv, _normalize_retrieved_nodes(ctx.nodes)

    def solve(
        self,
        query: str,
        test_code: str = "",
        max_loops: int | None = None,
    ) -> PipelineResult:
        """Retrieve context, plan in latent space, decode code, and iteratively verify."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")

        start_time = time.perf_counter()
        try:
            context_kv, retrieved_nodes = self._retrieve_context(query)
        except ValueError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Context retrieval failed: {exc}") from exc

        has_tests = bool(test_code and test_code.strip())
        if max_loops is not None:
            if max_loops < 1:
                raise ValueError(f"max_loops must be >= 1, got {max_loops}.")
            loops = int(max_loops)
        elif has_tests:
            loops = max(1, self.default_max_loops)
        else:
            loops = 1

        error_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        code = ""
        verification: VerificationResult | None = None
        attempts = 0
        total_latent_steps = 0

        for attempt in range(1, loops + 1):
            attempts = attempt
            try:
                plan = self.planner.plan(
                    query=query,
                    context_kv=context_kv,
                    extra_kv=error_kv,
                )
            except ValueError:
                raise
            except Exception as exc:
                raise RuntimeError(f"Latent planning failed on attempt {attempt}: {exc}") from exc

            total_latent_steps += plan.steps_executed

            try:
                code = self.coder.generate_code(
                    plan,
                    instruction=f"{query}\nReturn only clean, executable Python code inside a ```python block.",
                )
            except ValueError:
                raise
            except Exception as exc:
                raise RuntimeError(f"Code generation failed on attempt {attempt}: {exc}") from exc

            if not has_tests:
                verification = None
                break

            try:
                verification = self.verifier.verify_python_code(
                    code=code,
                    test_code=test_code,
                )
            except ValueError:
                raise
            except Exception as exc:
                raise RuntimeError(
                    f"Sandbox verification failed on attempt {attempt}: {exc}"
                ) from exc

            if verification.passed:
                break

            if attempt < loops:
                try:
                    error_kv = self.verifier.encode_error_to_kv(
                        self.adapter,
                        verification,
                        base_kv=error_kv,
                    )
                except ValueError:
                    raise
                except Exception as exc:
                    raise RuntimeError(
                        f"Error KV encoding failed on attempt {attempt}: {exc}"
                    ) from exc
            else:
                break

        elapsed = time.perf_counter() - start_time
        return PipelineResult(
            code=code,
            verification=verification,
            attempts=attempts,
            retrieved_nodes=retrieved_nodes,
            latent_steps=total_latent_steps,
            elapsed_sec=elapsed,
        )
