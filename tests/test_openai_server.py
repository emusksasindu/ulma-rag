"""Unit tests for the Hyper OpenAI-Compatible ULMA-RAG Server (`src/server/openai_api.py`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from src.core.llama_cpp_adapter import GGUFEncodeResult, GGUFStitchedContext
from src.server.openai_api import HyperRAGEngine, create_app, parse_tool_calls


class _StubGGUFAdapter:
    """Lightweight deterministic stub implementing LlamaCppLatentAdapter surface for API tests."""

    def __init__(self, reply_text: str) -> None:
        self.n_ctx = 16384
        self._active_seq_len = 0
        self.reply_text = reply_text
        self.stitched_calls: list[list[Path]] = []
        self.latent_calls: list[int] = []

    def encode_text(self, text: str, kv_save_path: Path | None = None) -> GGUFEncodeResult:
        if kv_save_path is not None:
            kv_save_path.write_bytes(b"KV_STUB")
        vec = np.zeros(8, dtype=np.float32)
        vec[len(text) % 8] = 1.0
        return GGUFEncodeResult(embedding=vec, seq_len=12, kv_path=kv_save_path)

    def stitch_ast_kv_caches(self, kv_paths: list[Path], apply_rope_shift: bool = True) -> GGUFStitchedContext:
        _ = apply_rope_shift
        self.stitched_calls.append(list(kv_paths))
        self._active_seq_len = len(kv_paths) * 12
        return GGUFStitchedContext(
            total_seq_len=self._active_seq_len,
            loaded_nodes=len(kv_paths),
            rope_shifts_applied=[(12, i * 12) for i in range(len(kv_paths))],
        )

    def run_latent_steps(
        self, query: str, latent_steps: int = 2, temperature: float = 0.6, top_k: int = 32
    ) -> tuple[np.ndarray, int]:
        _ = (query, temperature, top_k)
        self.latent_calls.append(latent_steps)
        self._active_seq_len += latent_steps
        return np.ones(8, dtype=np.float32), self._active_seq_len

    def generate_from_active_kv(
        self,
        instruction: str,
        max_new_tokens: int | None = None,
        temperature: float = 0.25,
        repetition_penalty: float = 1.06,
        stop_strings: list[str] | None = None,
    ) -> str:
        _ = (instruction, max_new_tokens, temperature, repetition_penalty, stop_strings)
        return self.reply_text

    def close(self) -> None:
        return None


def test_parse_tool_calls_extracts_valid_json() -> None:
    raw = 'Let me check.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "index.html"}}\n</tool_call>'
    cleaned, calls = parse_tool_calls(raw)
    assert cleaned == "Let me check."
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "read_file"
    assert json.loads(calls[0]["function"]["arguments"]) == {"path": "index.html"}


def test_parse_tool_calls_xml_multiline_html_and_alias_mapping() -> None:
    raw = (
        'Creating index.html now.\n'
        '<tool_call name="write">\n'
        '<param name="path">index.html</param>\n'
        '<param name="content">\n'
        '<!DOCTYPE html>\n'
        '<html lang="en"><body><div class="hero">Hi</div></body></html>\n'
        '</param>\n'
        '</tool_call>'
    )
    opencode_tools = [
        {
            "type": "function",
            "function": {
                "name": "write",
                "parameters": {
                    "type": "object",
                    "properties": {"filePath": {"type": "string"}, "content": {"type": "string"}},
                },
            },
        }
    ]
    cleaned, calls = parse_tool_calls(raw, tools=opencode_tools)
    assert cleaned == "Creating index.html now."
    assert len(calls) == 1
    assert calls[0]["function"]["name"] == "write"
    parsed_args = json.loads(calls[0]["function"]["arguments"])
    assert parsed_args["filePath"] == "index.html"
    assert 'class="hero"' in parsed_args["content"]
    assert parsed_args["content"].endswith("</html>")


def test_hyper_api_health_models_chat_and_streaming(tmp_path: Path) -> None:
    (tmp_path / "design.md").write_text("# Design System\nGlassmorphism + Parallax", encoding="utf-8")
    (tmp_path / "testing.md").write_text("# Testing\nPlaywright browser check", encoding="utf-8")

    stub = _StubGGUFAdapter(reply_text="Hello from Hyper ULMA-RAG!")
    engine = HyperRAGEngine(adapter=stub, knowledge_root=tmp_path, top_k_knowledge=2, latent_steps=2)
    client = TestClient(create_app(engine))

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["provider"] == "Hyper"
    assert health.json()["indexed_knowledge_docs"] == 2

    models = client.get("/v1/models")
    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "hyper"

    # Non-streaming completion
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "hyper", "messages": [{"role": "user", "content": "Build a website"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["choices"][0]["message"]["content"] == "Hello from Hyper ULMA-RAG!"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert len(stub.stitched_calls) == 1
    assert stub.latent_calls == [2]

    # SSE streaming completion (used by OpenCode @ai-sdk/openai-compatible)
    stream_resp = client.post(
        "/v1/chat/completions",
        json={"model": "hyper", "stream": True, "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert stream_resp.status_code == 200
    assert "text/event-stream" in stream_resp.headers["content-type"]
    assert "Hello from Hyper ULMA-RAG!" in stream_resp.text
    assert "data: [DONE]" in stream_resp.text


def test_hyper_api_tool_calls_response(tmp_path: Path) -> None:
    stub = _StubGGUFAdapter(
        reply_text='<tool_call>{"name": "bash", "arguments": {"command": "pytest -v"}}</tool_call>'
    )
    engine = HyperRAGEngine(adapter=stub, knowledge_root=tmp_path, top_k_knowledge=0, latent_steps=0)
    client = TestClient(create_app(engine))

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "hyper",
            "messages": [{"role": "user", "content": "Run tests"}],
            "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
        },
    )
    assert resp.status_code == 200
    choice = resp.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "bash"


def test_hyper_pins_opencode_workflow_kv_caches_when_tools_present(tmp_path: Path) -> None:
    agent_dir = tmp_path / "opencode_agent_rag"
    web_dir = tmp_path / "web_design_rag"
    agent_dir.mkdir(parents=True)
    web_dir.mkdir(parents=True)
    (agent_dir / "01_opencode_tool_calling.md").write_text("# Tool Calling XML", encoding="utf-8")
    (agent_dir / "04_incremental_chunk_workflow.md").write_text("# Incremental Chunks", encoding="utf-8")
    (web_dir / "07_ecommerce_cards_and_colors.md").write_text("# Ecommerce Cards", encoding="utf-8")

    stub = _StubGGUFAdapter(reply_text="Plan ready.")
    engine = HyperRAGEngine(adapter=stub, knowledge_root=tmp_path, top_k_knowledge=1, latent_steps=0)
    client = TestClient(create_app(engine))

    resp = client.post(
        "/v1/chat/completions",
        json={
            "model": "hyper",
            "messages": [{"role": "user", "content": "Build an ecommerce storefront"}],
            "tools": [{"type": "function", "function": {"name": "write", "parameters": {"type": "object"}}}],
        },
    )
    assert resp.status_code == 200
    retrieved = resp.json()["hyper_meta"]["retrieved_kv_docs"]
    assert retrieved[0].endswith("01_opencode_tool_calling.md")
    assert retrieved[1].endswith("04_incremental_chunk_workflow.md")
    assert len(retrieved) == 3
