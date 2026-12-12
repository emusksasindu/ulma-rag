"""Isolated Python subprocess verifier and KV-cache error feedback encoder."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import subprocess
import sys
import tempfile

import torch

from src.core.model_adapter import UniversalModelAdapter, load_kv_cache, save_kv_cache
from src.core.rope_utils import concat_kv_caches

logger = logging.getLogger(__name__)

DEFAULT_DEBUGGER_PROMPT = (
    "You are a latent debugger. Analyze execution tracebacks and guide minimal fixes."
)


@dataclass
class VerificationResult:
    """Outcome of running generated Python code inside an isolated subprocess."""

    passed: bool
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    traceback_text: str


class SandboxVerifier:
    """Executes generated Python code against tests in a temporary directory."""

    def __init__(
        self,
        timeout_sec: int = 5,
        system_prompt: str = DEFAULT_DEBUGGER_PROMPT,
        system_prompt_cache_path: str | Path | None = None,
    ) -> None:
        if timeout_sec <= 0:
            raise ValueError(f"timeout_sec must be > 0, got {timeout_sec}.")
        self.timeout_sec = int(timeout_sec)
        self.system_prompt = system_prompt
        self.system_prompt_cache_path = (
            Path(system_prompt_cache_path) if system_prompt_cache_path is not None else None
        )
        self._cached_system_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None

    def get_system_prompt_kv(
        self,
        adapter: UniversalModelAdapter,
    ) -> list[tuple[torch.Tensor, torch.Tensor]] | None:
        """Load cached debugger system prompt KV-cache or encode and persist it."""
        if self.system_prompt_cache_path is None:
            return None
        if self._cached_system_kv is not None:
            return self._cached_system_kv

        cache_path = (
            self.system_prompt_cache_path.with_suffix(".safetensors")
            if self.system_prompt_cache_path.suffix.lower() == ".pt"
            else self.system_prompt_cache_path
        )

        if cache_path.is_file():
            try:
                kv_pairs, _ = load_kv_cache(cache_path)
            except (OSError, ValueError, RuntimeError) as exc:
                logger.warning(
                    "Failed to load debugger system prompt KV-cache from %s: %s; re-encoding.",
                    cache_path,
                    exc,
                )
            else:
                self._cached_system_kv = kv_pairs
                return kv_pairs
        else:
            logger.debug("Debugger system prompt KV-cache not found at %s; encoding.", cache_path)

        encoded = adapter.encode_text(self.system_prompt, return_kv=True)
        kv_pairs = encoded.kv_pairs
        if not kv_pairs:
            return None

        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            save_kv_cache(kv_pairs, cache_path)
        except OSError as exc:
            logger.warning(
                "Failed to persist debugger system prompt KV-cache to %s: %s",
                cache_path,
                exc,
            )

        self._cached_system_kv = kv_pairs
        return kv_pairs

    def verify_python_code(
        self,
        code: str,
        test_code: str = "",
        python_executable: str | None = None,
    ) -> VerificationResult:
        """Write solution and test harness to a temp dir and run them with a timeout."""
        exe = python_executable or sys.executable
        with tempfile.TemporaryDirectory(prefix="ulma_sandbox_") as tmpdir:
            tmp_path = Path(tmpdir)
            solution_path = tmp_path / "solution.py"
            check_path = tmp_path / "run_check.py"

            try:
                solution_path.write_text(code, encoding="utf-8")

                harness_lines = [
                    "import sys",
                    "from pathlib import Path",
                    "sys.path.insert(0, str(Path(__file__).resolve().parent))",
                    "import solution",
                    "from solution import *  # noqa: F401, F403",
                ]
                if test_code.strip():
                    harness_lines.append("")
                    harness_lines.append(test_code)
                check_path.write_text("\n".join(harness_lines) + "\n", encoding="utf-8")

                proc = subprocess.run(
                    [exe, str(check_path)],
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_sec,
                    cwd=tmpdir,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                stdout = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                stderr = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                return VerificationResult(
                    passed=False,
                    returncode=-1,
                    stdout=stdout,
                    stderr=stderr,
                    timed_out=True,
                    traceback_text=f"TimeoutExpired: execution exceeded {self.timeout_sec}s.",
                )
            except OSError as exc:
                return VerificationResult(
                    passed=False,
                    returncode=-1,
                    stdout="",
                    stderr=str(exc),
                    timed_out=False,
                    traceback_text=f"OSError: {exc}",
                )

            passed = proc.returncode == 0
            if passed:
                traceback_text = ""
            else:
                traceback_text = (
                    proc.stderr.strip()
                    or proc.stdout.strip()
                    or f"Verification failed with return code {proc.returncode}."
                )

            return VerificationResult(
                passed=passed,
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
                traceback_text=traceback_text,
            )

    def encode_error_to_kv(
        self,
        adapter: UniversalModelAdapter,
        result: VerificationResult,
        base_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Encode verification failure diagnostics into KV-cache tensors for latent retry."""
        status = "TIMEOUT" if result.timed_out else f"EXIT_CODE={result.returncode}"
        details = (
            result.traceback_text
            or result.stderr.strip()
            or result.stdout.strip()
            or "Unknown verification error."
        )
        err_msg = (
            f"\n# Sandbox Verification Failed ({status}):\n"
            f"{details}\n"
            "# Correct the implementation to satisfy all checks.\n"
        )
        err_out = adapter.encode_text(err_msg, return_kv=True)
        dbg_kv = self.get_system_prompt_kv(adapter)
        segments = [seg for seg in (base_kv, dbg_kv, err_out.kv_pairs) if seg]
        if len(segments) > 1:
            return concat_kv_caches(
                segments,
                adapter.rope_config,
                apply_rope_shift=True,
            )
        return err_out.kv_pairs
