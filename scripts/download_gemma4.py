"""High-speed parallel downloader & RTX 3050 int4 smoke test for google/gemma-4-E2B-it."""

from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import psutil
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import load_config
from src.core.model_adapter import UniversalModelAdapter

TOTAL_BYTES_ESTIMATE = int(9.54 * (1024**3))


def _progress_monitor(stop_event: threading.Event, start_time: float, start_write_bytes: int) -> None:
    proc = psutil.Process(os.getpid())
    while not stop_event.wait(20.0):
        try:
            written = max(0, proc.io_counters().write_bytes - start_write_bytes)
        except Exception:
            continue
        elapsed = max(1e-3, time.perf_counter() - start_time)
        speed_mbps = (written / (1024**2)) / elapsed
        pct = min(100.0, (written / TOTAL_BYTES_ESTIMATE) * 100.0)
        rem_mb = max(0.0, (TOTAL_BYTES_ESTIMATE - written) / (1024**2))
        eta_min = (rem_mb / speed_mbps) / 60.0 if speed_mbps > 0.01 else -1.0
        print(
            f"[PROGRESS] {written / (1024**2):.1f} / {TOTAL_BYTES_ESTIMATE / (1024**2):.0f} MB "
            f"({pct:.1f}%) | Speed: {speed_mbps:.2f} MB/s | Elapsed: {elapsed / 60:.1f}m | ETA: {eta_min:.1f}m",
            flush=True,
        )


def main() -> int:
    cfg = load_config(ROOT / "config.yaml")
    model_id = cfg.model.model_id
    print(f"Starting high-speed parallel download (HF_XET_HIGH_PERFORMANCE=1, max_workers=8) for {model_id}...", flush=True)

    proc = psutil.Process(os.getpid())
    start_write = proc.io_counters().write_bytes
    start_time = time.perf_counter()
    stop_event = threading.Event()
    monitor = threading.Thread(
        target=_progress_monitor,
        args=(stop_event, start_time, start_write),
        daemon=True,
    )
    monitor.start()
    try:
        local_dir = snapshot_download(repo_id=model_id, max_workers=8)
    finally:
        stop_event.set()
        monitor.join(timeout=2.0)

    dl_min = (time.perf_counter() - start_time) / 60.0
    print(f"Download complete in {dl_min:.1f}m -> {local_dir}", flush=True)

    print(f"Loading {model_id} ({cfg.model.dtype}) onto {cfg.model.device}...", flush=True)
    adapter = UniversalModelAdapter.from_pretrained(cfg.model, cfg.hardware_budget)
    print("LOADED:", model_id, flush=True)
    print("VRAM_LOADED:", adapter.vram_stats(), flush=True)
    print("BACKBONE:", type(adapter.backbone).__name__, "TIED:", adapter.has_tied_embeddings, flush=True)

    out = adapter.encode_text("def add(a: int, b: int) -> int:\n    return a + b", return_kv=True)
    print(
        "SMOKE_TEST:",
        {"embedding_shape": tuple(out.embedding.shape), "kv_layers": len(out.kv_pairs), "l0_k_shape": tuple(out.kv_pairs[0][0].shape)},
        flush=True,
    )
    print("VRAM_AFTER_ENCODE:", adapter.vram_stats(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
