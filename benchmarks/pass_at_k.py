"""Pass@k evaluation harness for ULMA-RAG multi-file coding benchmarks.

Implements the unbiased Pass@k estimator from Chen et al. (2021, *Evaluating
Large Language Models Trained on Code*), a built-in suite of self-contained
multi-file Python engineering tasks, a HumanEval/MBPP-compatible JSONL loader,
and an evaluation runner compatible with ``ULMAPipeline``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import inspect
import json
import math
from pathlib import Path
from typing import Any


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute the unbiased Chen et al. (Codex / HumanEval) pass@k estimator.

    Uses the exact combinatorial form:
        ``1.0 - math.comb(n - c, k) / math.comb(n, k)``

    Args:
        n: Total number of generated samples for a task (``n >= k > 0``).
        c: Number of passing samples for the task (``0 <= c <= n``).
        k: Cutoff ``k`` for pass@k (``1 <= k <= n``).

    Returns:
        Unbiased pass@k probability in ``[0.0, 1.0]``.

    Raises:
        ValueError: If any argument is a boolean or violates ``n >= k > 0`` or ``0 <= c <= n``.
    """
    if isinstance(n, bool) or isinstance(c, bool) or isinstance(k, bool):
        raise ValueError("n, c, and k must be integers, not booleans.")
    if k <= 0:
        raise ValueError(f"k must be > 0, got {k}.")
    if n < k:
        raise ValueError(f"n must be >= k, got n={n}, k={k}.")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n, got c={c}, n={n}.")

    if n - c < k:
        return 1.0
    else:
        return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


@dataclass(frozen=True)
class CodingTask:
    """A self-contained coding benchmark task with optional multi-file repo context."""

    task_id: str
    prompt: str
    test_code: str
    repo_files: dict[str, str] = field(default_factory=dict)


BUILTIN_MULTIFILE_TASKS: list[CodingTask] = [
    CodingTask(
        task_id="ulma-pricing-001",
        prompt=(
            "Fix the multi-file pricing engine so `compute_invoice_total(subtotal, "
            "discount_rates, tax_rate)` applies stacked percentage discounts "
            "multiplicatively (clamping each rate to [0.0, 0.90] and total discount "
            "to at most 90%), then applies `tax_rate` (>= 0.0) on the discounted "
            "subtotal rounded to 2 decimal places. Raise ValueError for negative "
            "subtotal or negative tax_rate."
        ),
        repo_files={
            "pricing/discounts.py": (
                "def apply_stacked_discounts(subtotal: float, rates: list[float]) -> float:\n"
                "    # BUG: sums rates directly without clamping or multiplicative stacking\n"
                "    return subtotal * (1.0 - sum(rates))\n"
            ),
            "pricing/tax.py": (
                "def apply_tax(amount: float, tax_rate: float) -> float:\n"
                "    if tax_rate < 0:\n"
                "        raise ValueError('tax_rate must be non-negative')\n"
                "    return round(amount * (1.0 + tax_rate), 2)\n"
            ),
            "pricing/invoice.py": (
                "from pricing.discounts import apply_stacked_discounts\n"
                "from pricing.tax import apply_tax\n\n"
                "def compute_invoice_total(\n"
                "    subtotal: float,\n"
                "    discount_rates: list[float],\n"
                "    tax_rate: float,\n"
                ") -> float:\n"
                "    discounted = apply_stacked_discounts(subtotal, discount_rates)\n"
                "    return apply_tax(discounted, tax_rate)\n"
            ),
        },
        test_code=(
            "assert compute_invoice_total(100.0, [0.10, 0.20], 0.10) == 79.20\n"
            "assert compute_invoice_total(200.0, [0.80, 0.80], 0.05) == 21.00\n"
            "assert compute_invoice_total(50.0, [], 0.0) == 50.00\n"
            "try:\n"
            "    compute_invoice_total(-10.0, [0.1], 0.05)\n"
            "    raise AssertionError('Expected ValueError for negative subtotal')\n"
            "except ValueError:\n"
            "    pass\n"
            "try:\n"
            "    compute_invoice_total(10.0, [0.1], -0.01)\n"
            "    raise AssertionError('Expected ValueError for negative tax_rate')\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    ),
    CodingTask(
        task_id="ulma-lru-002",
        prompt=(
            "Implement a fixed-capacity `LRUCache(capacity: int)` with `get(key)` "
            "(returns None if absent, otherwise promotes key to most-recently-used) "
            "and `put(key, value)` (updates existing key without evicting another "
            "entry, promotes it to most-recently-used, and evicts the least-recently-"
            "used key when exceeding capacity). Raise ValueError if capacity <= 0."
        ),
        repo_files={
            "cache/node.py": (
                "class CacheEntry:\n"
                "    def __init__(self, key: str, value: object) -> None:\n"
                "        self.key = key\n"
                "        self.value = value\n"
            ),
            "cache/lru.py": (
                "from collections import OrderedDict\n\n"
                "class LRUCache:\n"
                "    def __init__(self, capacity: int) -> None:\n"
                "        # BUG: missing capacity validation and recency promotion on get/put\n"
                "        self.capacity = capacity\n"
                "        self._store: OrderedDict[str, object] = OrderedDict()\n\n"
                "    def get(self, key: str) -> object | None:\n"
                "        return self._store.get(key)\n\n"
                "    def put(self, key: str, value: object) -> None:\n"
                "        if len(self._store) >= self.capacity:\n"
                "            self._store.popitem(last=False)\n"
                "        self._store[key] = value\n"
            ),
        },
        test_code=(
            "cache = LRUCache(2)\n"
            "cache.put('a', 1)\n"
            "cache.put('b', 2)\n"
            "assert cache.get('a') == 1\n"
            "cache.put('c', 3)\n"
            "assert cache.get('b') is None\n"
            "assert cache.get('a') == 1\n"
            "cache.put('a', 10)\n"
            "assert cache.get('a') == 10\n"
            "assert cache.get('c') == 3\n"
            "try:\n"
            "    LRUCache(0)\n"
            "    raise AssertionError('Expected ValueError for capacity <= 0')\n"
            "except ValueError:\n"
            "    pass\n"
        ),
    ),
    CodingTask(
        task_id="ulma-graph-003",
        prompt=(
            "Fix `has_cycle(adjacency: dict[str, list[str]]) -> bool` for directed "
            "dependency graphs so that diamond DAGs (e.g. A->B, A->C, B->D, C->D) "
            "return False, while graphs containing any directed cycle (including "
            "self-loops or cycles in disconnected components) return True."
        ),
        repo_files={
            "graph/model.py": (
                "from dataclasses import dataclass, field\n\n"
                "@dataclass\n"
                "class DirectedGraph:\n"
                "    adjacency: dict[str, list[str]] = field(default_factory=dict)\n"
            ),
            "graph/analysis.py": (
                "def has_cycle(adjacency: dict[str, list[str]]) -> bool:\n"
                "    # BUG: single visited set misclassifies diamond DAGs as cycles\n"
                "    visited: set[str] = set()\n"
                "    for node in adjacency:\n"
                "        stack = [node]\n"
                "        while stack:\n"
                "            curr = stack.pop()\n"
                "            if curr in visited:\n"
                "                return True\n"
                "            visited.add(curr)\n"
                "            stack.extend(adjacency.get(curr, []))\n"
                "    return False\n"
            ),
        },
        test_code=(
            "assert has_cycle({'A': ['B', 'C'], 'B': ['D'], 'C': ['D'], 'D': []}) is False\n"
            "assert has_cycle({'A': ['B'], 'B': ['C'], 'C': ['A']}) is True\n"
            "assert has_cycle({'A': ['A']}) is True\n"
            "assert has_cycle({'A': ['B'], 'B': [], 'X': ['Y'], 'Y': ['X']}) is True\n"
            "assert has_cycle({}) is False\n"
        ),
    ),
]


def load_jsonl_tasks(path: str | Path) -> list[CodingTask]:
    """Load HumanEval/MBPP-style coding tasks from a UTF-8 JSONL file.

    Each non-empty line must be a JSON object containing ``task_id``,
    ``prompt``, and either ``test_code`` or ``test``. An optional
    ``repo_files`` mapping of ``{relative_path: content}`` is also supported.

    Args:
        path: Path to the ``.jsonl`` dataset file.

    Returns:
        List of parsed :class:`CodingTask` instances.

    Raises:
        RuntimeError: If the file cannot be read or contains invalid JSON.
        ValueError: If a JSONL record is missing required fields or has invalid types.
    """
    file_path = Path(path)
    try:
        raw_lines = file_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise RuntimeError(f"Failed to read JSONL task file '{file_path}': {exc}") from exc

    tasks: list[CodingTask] = []
    for line_no, raw_line in enumerate(raw_lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue

        try:
            record = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"Invalid JSON at '{file_path}' line {line_no}: {exc}"
            ) from exc

        if not isinstance(record, dict):
            raise ValueError(
                f"Expected JSON object at '{file_path}' line {line_no}, "
                f"got {type(record).__name__}."
            )

        task_id = record.get("task_id")
        prompt = record.get("prompt")
        test_code = record.get("test_code", record.get("test"))
        repo_files_raw = record.get("repo_files", {})

        if not isinstance(task_id, str) or not task_id.strip():
            raise ValueError(f"Missing or invalid 'task_id' at line {line_no}.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Missing or invalid 'prompt' at line {line_no}.")
        if not isinstance(test_code, str) or not test_code.strip():
            raise ValueError(f"Missing or invalid 'test'/'test_code' at line {line_no}.")
        if not isinstance(repo_files_raw, dict):
            raise ValueError(f"'repo_files' must be a dict at line {line_no}.")

        repo_files: dict[str, str] = {}
        for rel_path, content in repo_files_raw.items():
            if not isinstance(rel_path, str) or not isinstance(content, str):
                raise ValueError(
                    f"'repo_files' entries must be str->str at line {line_no}."
                )
            repo_files[rel_path] = content

        tasks.append(
            CodingTask(
                task_id=task_id.strip(),
                prompt=prompt,
                test_code=test_code,
                repo_files=repo_files,
            )
        )

    return tasks


def _is_verified_pass(result: Any) -> bool:
    """Return True when a pipeline solve result indicates a verified pass."""
    if result is None:
        return False
    elif isinstance(result, dict):
        verification = result.get("verification")
        if isinstance(verification, dict):
            return bool(verification.get("passed", False))
        else:
            return bool(result.get("passed", False))
    else:
        verification = getattr(result, "verification", None)
        if verification is not None:
            return bool(getattr(verification, "passed", False))
        else:
            return bool(getattr(result, "passed", False))


def _factory_accepts_task(pipeline_factory: Callable[..., Any]) -> bool:
    """Inspect whether ``pipeline_factory`` accepts a positional task argument."""
    try:
        sig = inspect.signature(pipeline_factory)
    except (TypeError, ValueError):
        return True

    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.VAR_POSITIONAL,
        ):
            return True
    return False


def evaluate_pass_at_k(
    pipeline_factory: Callable[..., Any],
    tasks: list[CodingTask],
    num_samples: int = 3,
    ks: tuple[int, ...] = (1, 3),
) -> dict[str, Any]:
    """Evaluate a coding pipeline over ``tasks`` and compute unbiased pass@k metrics.

    For each task, instantiates a pipeline via ``pipeline_factory`` (passing the
    ``CodingTask`` if the factory accepts an argument, or calling it with no
    arguments otherwise), runs ``pipeline.solve(task.prompt, test_code=task.test_code)``
    ``num_samples`` times, counts verified passes ``c``, and averages
    :func:`estimate_pass_at_k` across tasks for every ``k <= num_samples``.

    Args:
        pipeline_factory: Callable returning a pipeline object with a
            ``solve(query, test_code=...)`` method.
        tasks: Non-empty sequence of :class:`CodingTask` instances.
        num_samples: Number of independent samples generated per task (``>= 1``).
        ks: Tuple of ``k`` values to report (only ``1 <= k <= num_samples`` are computed).

    Returns:
        Structured dictionary with aggregate ``pass_at_k`` scores and per-task details.

    Raises:
        ValueError: If ``tasks`` is empty, ``num_samples < 1``, or no valid ``k`` exists.
    """
    if not tasks:
        raise ValueError("tasks must be a non-empty list of CodingTask.")
    if isinstance(num_samples, bool) or num_samples < 1:
        raise ValueError(f"num_samples must be an integer >= 1, got {num_samples}.")

    valid_ks = tuple(sorted({k for k in ks if not isinstance(k, bool) and 1 <= k <= num_samples}))
    if not valid_ks:
        raise ValueError(
            f"No valid k in {ks} for num_samples={num_samples} (require 1 <= k <= num_samples)."
        )

    accepts_task = _factory_accepts_task(pipeline_factory)
    per_task_results: list[dict[str, Any]] = []
    totals_by_k: dict[int, float] = {k: 0.0 for k in valid_ks}

    for task in tasks:
        try:
            pipeline = pipeline_factory(task) if accepts_task else pipeline_factory()
        except Exception as exc:
            task_scores = {f"pass@{k}": 0.0 for k in valid_ks}
            per_task_results.append(
                {
                    "task_id": task.task_id,
                    "num_samples": num_samples,
                    "num_passed": 0,
                    "pass_at_k": task_scores,
                    "errors": [f"pipeline_factory error: {exc}"],
                }
            )
            continue

        passed_count = 0
        errors: list[str] = []

        for sample_idx in range(num_samples):
            try:
                solve_result = pipeline.solve(task.prompt, test_code=task.test_code)
            except Exception as exc:
                errors.append(f"sample {sample_idx + 1}: {exc}")
                continue

            if _is_verified_pass(solve_result):
                passed_count += 1
            else:
                verification = (
                    solve_result.get("verification")
                    if isinstance(solve_result, dict)
                    else getattr(solve_result, "verification", None)
                )
                err_msg = (
                    verification.get("stderr", "")
                    if isinstance(verification, dict)
                    else getattr(verification, "stderr", "")
                )
                if err_msg:
                    errors.append(f"sample {sample_idx + 1}: {err_msg}")
                else:
                    errors.append(f"sample {sample_idx + 1}: verification did not pass")

        task_scores: dict[str, float] = {}
        for k in valid_ks:
            try:
                score = estimate_pass_at_k(num_samples, passed_count, k)
            except ValueError as exc:
                raise RuntimeError(
                    f"Failed to compute pass@{k} for task '{task.task_id}': {exc}"
                ) from exc
            task_scores[f"pass@{k}"] = round(score, 6)
            totals_by_k[k] += score

        per_task_results.append(
            {
                "task_id": task.task_id,
                "num_samples": num_samples,
                "num_passed": passed_count,
                "pass_at_k": task_scores,
                "errors": errors,
            }
        )

    num_tasks = len(tasks)
    aggregate_pass_at_k = {
        f"pass@{k}": round(totals_by_k[k] / num_tasks, 6) for k in valid_ks
    }

    return {
        "num_tasks": num_tasks,
        "num_samples": num_samples,
        "ks": list(valid_ks),
        "pass_at_k": aggregate_pass_at_k,
        "tasks": per_task_results,
    }
