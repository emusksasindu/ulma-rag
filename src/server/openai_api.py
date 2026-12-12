"""Hyper — ULMA-RAG OpenAI-Compatible API Server for OpenCode & Agent Harnesses.

Exposes:
- ``GET  /health``               — server status, loaded GGUF model, indexed KV knowledge count
- ``GET  /v1/models``            — lists the ``hyper`` model for OpenCode (``@ai-sdk/openai-compatible``)
- ``POST /v1/chat/completions``  — full OpenAI chat completions with SSE streaming,
  ``tools`` / ``tool_calls`` support, automatic FAISS + ``.kv`` cache stitching,
  and continuous latent reasoning via ``LlamaCppLatentAdapter``.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import faiss
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.core.config import ModelConfig
from src.core.llama_cpp_adapter import LlamaCppLatentAdapter

DEFAULT_GGUF_PATH = Path(
    r"C:\Users\SasinduSandakalum\.lmstudio\models\lmstudio-community\gemma-4-E4B-it-GGUF\gemma-4-E4B-it-Q4_K_M.gguf"
)
DEFAULT_KNOWLEDGE_ROOT = Path(r"e:\Model Training\knowledge")

_THOUGHT_CHANNEL_RE = re.compile(r"<\|channel>thought[\s\S]*?<channel\|>", re.IGNORECASE)
_STRAY_CONTROL_TAGS_RE = re.compile(
    r"(?:<\|channel>thought|<channel\|>|<\|turn>(?:model|user|system)?|<turn\|>)",
    re.IGNORECASE,
)
_GEMMA4_NATIVE_TOOL_RE = re.compile(
    r"<\|tool_call>call:([a-zA-Z0-9_\-]+)\s*(\{[\s\S]*?\})\s*<tool_call\|>",
    re.IGNORECASE,
)
_TOOL_CALL_XML_RE = re.compile(
    r"<tool_call\s+name=[\"']([^\"']+)[\"']\s*>([\s\S]*?)</tool_call>",
    re.IGNORECASE,
)
_PARAM_XML_RE = re.compile(
    r"<param\s+name=[\"']([^\"']+)[\"']\s*>([\s\S]*?)(?:</param>|(?=<param\s)|$)",
    re.IGNORECASE,
)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(\{[\s\S]*?\})\s*</tool_call>", re.IGNORECASE)
_JSON_FENCE_TOOL_RE = re.compile(
    r"```(?:json)?\s*(\{\s*\"name\"\s*:[\s\S]*?\"arguments\"\s*:[\s\S]*?\})\s*```",
    re.IGNORECASE,
)
_BARE_JSON_TOOL_RE = re.compile(
    r"(\{\s*\"name\"\s*:\s*\"[a-zA-Z0-9_\-]+\"\s*,\s*\"arguments\"\s*:\s*\{[\s\S]*)",
    re.IGNORECASE,
)


class ChatMessage(BaseModel):
    role: str
    content: Any = ""
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class ChatCompletionRequest(BaseModel):
    model: str = "hyper"
    messages: list[ChatMessage] = Field(default_factory=list)
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    temperature: float | None = 0.25
    max_tokens: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None


def _flatten_content(content: Any) -> str:
    """Normalize OpenAI string or multipart content blocks into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


def _normalize_tool_args(
    tool_name: str,
    args: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Align common parameter aliases (e.g. ``path`` -> ``filePath``) with OpenCode's live schema."""
    if not tools or not isinstance(args, dict):
        return args

    schema_props: set[str] = set()
    for tool in tools:
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        if isinstance(fn, dict) and fn.get("name") == tool_name:
            params = fn.get("parameters", {})
            if isinstance(params, dict) and isinstance(params.get("properties"), dict):
                schema_props = set(params["properties"].keys())
            break

    if not schema_props:
        return args

    alias_map = {
        "path": ("filePath", "file_path", "filename"),
        "file_path": ("filePath", "path"),
        "filePath": ("path", "file_path"),
        "cmd": ("command",),
        "command": ("cmd",),
        "text": ("content",),
        "code": ("content",),
    }

    normalized = dict(args)
    for key, val in list(normalized.items()):
        if key not in schema_props and key in alias_map:
            for candidate in alias_map[key]:
                if candidate in schema_props and candidate not in normalized:
                    normalized[candidate] = normalized.pop(key)
                    break
    return normalized


def _try_parse_json_lenient(blob: str) -> dict[str, Any] | None:
    """Parse JSON tool call payload, tolerating unescaped raw newlines inside string values."""
    try:
        parsed = json.loads(blob)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    # Repair raw newlines inside JSON strings
    repaired = blob.replace("\r\n", "\n")
    repaired = re.sub(r"(?<!\\)\n", r"\\n", repaired)
    try:
        parsed = json.loads(repaired)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def parse_tool_calls(
    raw_text: str,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Extract XML, Gemma-4 native, or JSON tool call blocks into OpenAI ``tool_calls`` objects."""
    if not raw_text:
        return "", []

    # Strip Gemma-4 internal thought channel blocks and any stray control tags
    cleaned = _THOUGHT_CHANNEL_RE.sub("", raw_text)
    cleaned = _STRAY_CONTROL_TAGS_RE.sub("", cleaned).strip()
    tool_calls: list[dict[str, Any]] = []

    # 1. Preferred zero-escaping XML protocol: <tool_call name="..."><param name="...">...</param></tool_call>
    xml_matches = list(_TOOL_CALL_XML_RE.finditer(cleaned))
    for match in xml_matches:
        name = match.group(1).strip()
        body = match.group(2)
        if not name:
            continue
        args: dict[str, Any] = {}
        for pmatch in _PARAM_XML_RE.finditer(body):
            pname = pmatch.group(1).strip()
            pval = pmatch.group(2)
            # Trim single leading/trailing newline around multiline content blocks
            if pval.startswith("\r\n"):
                pval = pval[2:]
            elif pval.startswith("\n"):
                pval = pval[1:]
            if pval.endswith("\r\n"):
                pval = pval[:-2]
            elif pval.endswith("\n"):
                pval = pval[:-1]
            args[pname] = pval
        args = _normalize_tool_args(name, args, tools)
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": json.dumps(args, ensure_ascii=False),
                },
            }
        )
        cleaned = cleaned.replace(match.group(0), "").strip()

    if tool_calls:
        return cleaned, tool_calls

    # 2. Gemma-4 native <|tool_call>call:NAME{...}<tool_call|> blocks
    for gmatch in _GEMMA4_NATIVE_TOOL_RE.finditer(cleaned):
        name = gmatch.group(1).strip()
        arg_blob = gmatch.group(2).strip().replace('<|"|>', '"')
        parsed_args = _try_parse_json_lenient(arg_blob)
        if parsed_args is not None:
            parsed_args = _normalize_tool_args(name, parsed_args, tools)
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": json.dumps(parsed_args, ensure_ascii=False),
                    },
                }
            )
            cleaned = cleaned.replace(gmatch.group(0), "").strip()

    if tool_calls:
        return cleaned, tool_calls

    # 3. Tagged JSON, fenced JSON, or bare JSON tool calls
    matches = list(_TOOL_CALL_TAG_RE.finditer(cleaned))
    if not matches:
        matches = list(_JSON_FENCE_TOOL_RE.finditer(cleaned))
    if not matches:
        matches = list(_BARE_JSON_TOOL_RE.finditer(cleaned))

    for match in matches:
        json_blob = match.group(1).strip()
        payload = _try_parse_json_lenient(json_blob)
        if payload is None:
            continue
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        arguments = payload.get("arguments", {})
        if isinstance(arguments, dict):
            arguments = _normalize_tool_args(name.strip(), arguments, tools)
            args_str = json.dumps(arguments, ensure_ascii=False)
        else:
            args_str = str(arguments)
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "arguments": args_str,
                },
            }
        )
        cleaned = cleaned.replace(match.group(0), "").strip()

    return cleaned, tool_calls


def format_opencode_prompt(
    messages: list[ChatMessage],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Build Gemma-4 chat-turn instruction and extract the latest user query for KV-RAG."""
    latest_user_query = ""
    for msg in reversed(messages):
        if msg.role == "user":
            text = _flatten_content(msg.content).strip()
            if text:
                latest_user_query = text
                break

    system_parts: list[str] = []
    for msg in messages:
        if msg.role == "system":
            text = _flatten_content(msg.content).strip()
            if text:
                system_parts.append(text)

    if tools:
        compact_tools = []
        for tool in tools:
            fn = tool.get("function", tool) if isinstance(tool, dict) else {}
            if isinstance(fn, dict) and fn.get("name"):
                compact_tools.append(
                    {
                        "name": fn.get("name"),
                        "description": str(fn.get("description", ""))[:220],
                        "parameters": fn.get("parameters", {}),
                    }
                )
        if compact_tools:
            system_parts.append(
                "You have access to the following OpenCode tools. Follow these strict rules:\n"
                "1. Work analytically in SMALL incremental chunks (< 120 lines per file: e.g. styles.css -> app.js -> index.html -> bash verify). "
                "NEVER dump an entire website into one giant write call.\n"
                "2. Show a short [x]/[ ] To-Do checklist (or call todowrite) and execute ONE clean tool call per turn, validating after each chunk.\n"
                "3. To call ANY tool, ALWAYS use this exact XML format (write raw multiline code directly inside <param> tags — NEVER escape quotes or JSON):\n"
                "<tool_call name=\"TOOL_NAME\">\n"
                "<param name=\"PARAM_NAME\">value here</param>\n"
                "</tool_call>\n"
                f"Available tools: {json.dumps(compact_tools, ensure_ascii=False)}"
            )

    turn_lines: list[str] = []
    if system_parts:
        turn_lines.append("<|turn>system\n" + "\n\n".join(system_parts) + "<turn|>")

    for msg in messages:
        if msg.role == "system":
            continue
        text = _flatten_content(msg.content).strip()
        if msg.role == "user":
            turn_lines.append(f"<|turn>user\n{text}<turn|>")
        elif msg.role == "assistant":
            if msg.tool_calls:
                tc_blocks = []
                for tc in msg.tool_calls:
                    fn = tc.get("function", {})
                    tname = fn.get("name", "tool")
                    raw_args = fn.get("arguments", "{}")
                    parsed_args = (
                        _try_parse_json_lenient(raw_args) if isinstance(raw_args, str) else raw_args
                    )
                    if isinstance(parsed_args, dict):
                        param_lines = [
                            f'<param name="{k}">\n{str(v)[:400]}\n</param>'
                            for k, v in parsed_args.items()
                        ]
                        tc_blocks.append(
                            f'<tool_call name="{tname}">\n' + "\n".join(param_lines) + "\n</tool_call>"
                        )
                    else:
                        tc_blocks.append(f'<tool_call name="{tname}">\n{raw_args}\n</tool_call>')
                combined = (text + "\n" if text else "") + "\n".join(tc_blocks)
                turn_lines.append(f"<|turn>model\n{combined}<turn|>")
            else:
                turn_lines.append(f"<|turn>model\n{text}<turn|>")
        elif msg.role == "tool":
            tool_name = msg.name or "tool"
            turn_lines.append(f"<|turn>user\n[TOOL RESULT: {tool_name}]\n{text}<turn|>")

    turn_lines.append("<|turn>model\n")
    return "\n".join(turn_lines), (latest_user_query or "general coding and web assistance")


class HyperRAGEngine:
    """Thread-safe native GGUF + KV-Cache RAG inference engine backing the Hyper API."""

    def __init__(
        self,
        adapter: Any,
        knowledge_root: Path | None = None,
        top_k_knowledge: int = 3,
        latent_steps: int = 2,
        model_name: str = "hyper",
    ) -> None:
        self.adapter = adapter
        self.knowledge_root = knowledge_root
        self.top_k_knowledge = max(0, int(top_k_knowledge))
        self.latent_steps = max(0, int(latent_steps))
        self.model_name = model_name
        self._lock = asyncio.Lock()

        self._kv_dir: Path | None = None
        self._faiss_index: Any = None
        self._kv_paths: list[Path] = []
        self._doc_names: list[str] = []

        if knowledge_root is not None and knowledge_root.is_dir():
            self.index_knowledge_directory(knowledge_root)

    @classmethod
    def from_env(cls) -> "HyperRAGEngine":
        """Instantiate ``HyperRAGEngine`` from environment variables with sensible RTX 3050 defaults."""
        gguf_path = Path(os.environ.get("HYPER_GGUF_PATH", str(DEFAULT_GGUF_PATH)))
        knowledge_root = Path(os.environ.get("HYPER_KNOWLEDGE_DIR", str(DEFAULT_KNOWLEDGE_ROOT)))
        n_ctx = int(os.environ.get("HYPER_N_CTX", "16384"))
        n_gpu_layers = int(os.environ.get("HYPER_N_GPU_LAYERS", "99"))
        top_k = int(os.environ.get("HYPER_TOP_K", "3"))
        latent_steps = int(os.environ.get("HYPER_LATENT_STEPS", "2"))

        cfg = ModelConfig(
            model_id="hyper",
            backend="llama_cpp",
            gguf_path=str(gguf_path),
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
        )
        adapter = LlamaCppLatentAdapter.from_gguf(cfg)
        return cls(
            adapter=adapter,
            knowledge_root=knowledge_root if knowledge_root.is_dir() else None,
            top_k_knowledge=top_k,
            latent_steps=latent_steps,
            model_name="hyper",
        )

    @property
    def indexed_doc_count(self) -> int:
        return len(self._kv_paths)

    def index_knowledge_directory(self, root: Path) -> int:
        """Index all ``.md``, ``.css``, ``.html``, ``.js`` files under ``root`` into FAISS + ``.kv`` caches."""
        allowed_exts = {".md", ".css", ".html", ".js", ".ts", ".py"}
        files = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed_exts
        )
        if not files:
            return 0

        self._kv_dir = Path(tempfile.mkdtemp(prefix="hyper_kv_rag_"))
        embeddings: list[np.ndarray] = []
        self._kv_paths = []
        self._doc_names = []

        for idx, kfile in enumerate(files):
            try:
                content = kfile.read_text(encoding="utf-8")
            except OSError:
                continue
            if not content.strip():
                continue
            rel_name = str(kfile.relative_to(root)).replace("\\", "/")
            kv_file = self._kv_dir / f"hyper_kb_{idx}.kv"
            tagged = f"### HYPER KNOWLEDGE: {rel_name}\n{content[:3000]}\n"
            enc = self.adapter.encode_text(tagged, kv_save_path=kv_file)
            emb = np.asarray(enc.embedding, dtype=np.float32)
            norm = float(np.linalg.norm(emb))
            emb_norm = (emb / norm) if norm > 1e-8 else emb
            embeddings.append(emb_norm)
            self._kv_paths.append(kv_file)
            self._doc_names.append(rel_name)

        if embeddings:
            mat = np.vstack(embeddings)
            index = faiss.IndexFlatIP(int(mat.shape[1]))
            index.add(mat)
            self._faiss_index = index
        return len(self._kv_paths)

    def _generate_sync(self, req: ChatCompletionRequest) -> dict[str, Any]:
        """Run KV-RAG retrieval + stitching + latent steps + generation synchronously on the GPU."""
        t0 = time.perf_counter()
        prompt_text, user_query = format_opencode_prompt(req.messages, req.tools)

        retrieved_docs: list[str] = []
        if self._faiss_index is not None and self._kv_paths and self.top_k_knowledge > 0:
            pinned_indices: list[int] = []
            if req.tools:
                # Always pin OpenCode tool-calling & incremental-chunk workflow .kv caches first
                for idx, name in enumerate(self._doc_names):
                    if name.endswith("01_opencode_tool_calling.md") or name.endswith(
                        "04_incremental_chunk_workflow.md"
                    ):
                        pinned_indices.append(idx)

            q_enc = self.adapter.encode_text(user_query, kv_save_path=None)
            q_emb = np.asarray(q_enc.embedding, dtype=np.float32)
            q_norm = float(np.linalg.norm(q_emb))
            q_vec = ((q_emb / q_norm) if q_norm > 1e-8 else q_emb).reshape(1, -1)
            k = min(self.top_k_knowledge + len(pinned_indices), len(self._kv_paths))
            _scores, indices = self._faiss_index.search(q_vec, k)

            chosen_idx: list[int] = list(pinned_indices)
            for i in indices[0]:
                ii = int(i)
                if 0 <= ii < len(self._kv_paths) and ii not in chosen_idx:
                    chosen_idx.append(ii)
                if len(chosen_idx) >= len(pinned_indices) + self.top_k_knowledge:
                    break

            chosen_paths = [self._kv_paths[i] for i in chosen_idx]
            retrieved_docs = [self._doc_names[i] for i in chosen_idx]
            if chosen_paths:
                self.adapter.stitch_ast_kv_caches(chosen_paths, apply_rope_shift=True)
        else:
            # Reset active sequence cleanly when no knowledge base is loaded
            if hasattr(self.adapter, "lib") and hasattr(self.adapter, "ctx_ptr"):
                self.adapter.lib.clear_seq(self.adapter.ctx_ptr, 0)
                self.adapter._active_seq_len = 0

        if self.latent_steps > 0:
            self.adapter.run_latent_steps(
                query=f"\nUser Query: {user_query[:1000]}",
                latent_steps=self.latent_steps,
                temperature=0.6,
                top_k=32,
            )

        stop_list: list[str] | None = None
        if isinstance(req.stop, str) and req.stop:
            stop_list = [req.stop]
        elif isinstance(req.stop, list):
            stop_list = [s for s in req.stop if isinstance(s, str) and s]

        temp = 0.25 if req.temperature is None else max(0.0, float(req.temperature))
        raw_text = self.adapter.generate_from_active_kv(
            instruction=prompt_text,
            max_new_tokens=req.max_tokens,
            temperature=temp,
            repetition_penalty=1.06,
            stop_strings=stop_list,
        )

        cleaned_text, tool_calls = parse_tool_calls(raw_text, tools=req.tools)
        finish_reason = "tool_calls" if tool_calls else "stop"
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        message_payload: dict[str, Any] = {
            "role": "assistant",
            "content": cleaned_text if cleaned_text else (None if tool_calls else ""),
        }
        if tool_calls:
            message_payload["tool_calls"] = tool_calls

        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": req.model or self.model_name,
            "choices": [
                {
                    "index": 0,
                    "message": message_payload,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": int(getattr(self.adapter, "_active_seq_len", 0)),
                "completion_tokens": max(1, len(raw_text) // 4),
                "total_tokens": int(getattr(self.adapter, "_active_seq_len", 0)) + max(1, len(raw_text) // 4),
            },
            "hyper_meta": {
                "retrieved_kv_docs": retrieved_docs,
                "latent_steps": self.latent_steps,
                "elapsed_ms": elapsed_ms,
            },
        }

    async def complete(self, req: ChatCompletionRequest) -> dict[str, Any]:
        """Serialize GPU access across concurrent HTTP requests."""
        async with self._lock:
            return await asyncio.to_thread(self._generate_sync, req)

    def close(self) -> None:
        if hasattr(self.adapter, "close"):
            self.adapter.close()


def _build_sse_stream(completion: dict[str, Any]) -> AsyncIterator[str]:
    """Convert a completed OpenAI payload into standard OpenAI SSE chunks for OpenCode."""

    async def _gen() -> AsyncIterator[str]:
        cid = completion["id"]
        created = completion["created"]
        model = completion["model"]
        choice = completion["choices"][0]
        msg = choice["message"]
        finish_reason = choice["finish_reason"]

        # Role chunk
        role_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n"

        # Content chunks (chunked smoothly for responsive TUI rendering)
        content = msg.get("content") or ""
        if content:
            step = 120
            for i in range(0, len(content), step):
                part = content[i : i + step]
                chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        # Tool calls delta if present
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            indexed_tcs = [
                {
                    "index": idx,
                    "id": tc["id"],
                    "type": "function",
                    "function": tc["function"],
                }
                for idx, tc in enumerate(tool_calls)
            ]
            tc_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {"tool_calls": indexed_tcs}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(tc_chunk, ensure_ascii=False)}\n\n"

        # Final stop chunk
        done_chunk = {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        yield f"data: {json.dumps(done_chunk, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return _gen()


def create_app(engine: HyperRAGEngine | None = None) -> FastAPI:
    """Create the Hyper OpenAI-Compatible FastAPI application."""
    state: dict[str, HyperRAGEngine | None] = {"engine": engine}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if state["engine"] is None:
            state["engine"] = HyperRAGEngine.from_env()
        try:
            yield
        finally:
            if state["engine"] is not None and engine is None:
                state["engine"].close()

    app = FastAPI(title="Hyper — ULMA-RAG OpenAI-Compatible Server", version="1.0.0", lifespan=lifespan)

    def _get_engine() -> HyperRAGEngine:
        eng = state["engine"]
        if eng is None:
            raise HTTPException(status_code=503, detail="Hyper ULMA-RAG engine is not initialized")
        return eng

    @app.get("/health")
    async def health() -> dict[str, Any]:
        eng = _get_engine()
        return {
            "status": "ok",
            "provider": "Hyper",
            "model": eng.model_name,
            "indexed_knowledge_docs": eng.indexed_doc_count,
            "n_ctx": int(getattr(eng.adapter, "n_ctx", 0)),
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        eng = _get_engine()
        return {
            "object": "list",
            "data": [
                {
                    "id": eng.model_name,
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": "ulma-rag-hyper",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatCompletionRequest) -> Any:
        if not req.messages:
            raise HTTPException(status_code=400, detail="messages must be a non-empty list")
        eng = _get_engine()
        try:
            completion = await eng.complete(req)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Hyper inference error: {exc}") from exc

        if req.stream:
            return StreamingResponse(_build_sse_stream(completion), media_type="text/event-stream")
        return completion

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    host = os.environ.get("HYPER_HOST", "127.0.0.1")
    port = int(os.environ.get("HYPER_PORT", "8000"))
    uvicorn.run("src.server.openai_api:app", host=host, port=port, reload=False)
