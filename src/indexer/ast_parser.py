"""Tree-sitter based AST chunker and static call-graph builder.

Parses Python, JavaScript, TypeScript, HTML, and CSS source files into
semantically complete AST chunks (functions, classes, methods, HTML sections,
and CSS rules/at-rules) with optional parent context enrichment (file header,
module imports/assets, class signature/docstring) and extracts a deterministic
cross-language static call graph across a repository.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
from typing import Any

DEFAULT_LANGUAGES: tuple[str, ...] = ("python", "javascript", "typescript", "html", "css")

EXTENSION_TO_LANGUAGE: dict[str, str] = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
}

HTML_SEMANTIC_TAGS: frozenset[str] = frozenset(
    {
        "header",
        "nav",
        "main",
        "section",
        "article",
        "aside",
        "form",
        "footer",
        "template",
        "script",
        "style",
    }
)

HTML_EVENT_HANDLER_ATTRS: frozenset[str] = frozenset(
    {
        "onclick",
        "onsubmit",
        "onchange",
        "oninput",
        "onkeydown",
        "onkeyup",
        "onload",
    }
)

JS_DOM_SELECTOR_METHODS: frozenset[str] = frozenset(
    {
        "getElementById",
        "querySelector",
        "querySelectorAll",
        "getElementsByClassName",
    }
)

CSS_ANIMATION_KEYWORDS: frozenset[str] = frozenset(
    {
        "none",
        "initial",
        "inherit",
        "unset",
        "revert",
        "linear",
        "ease",
        "ease-in",
        "ease-out",
        "ease-in-out",
        "step-start",
        "step-end",
        "infinite",
        "normal",
        "reverse",
        "alternate",
        "alternate-reverse",
        "forwards",
        "backwards",
        "both",
        "running",
        "paused",
    }
)

_RE_JS_CALL_NAME = re.compile(r"\b([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
_RE_CSS_VAR_REF = re.compile(r"var\(\s*(--[A-Za-z0-9_-]+)")
_RE_CSS_VAR_DEF = re.compile(r"(--[A-Za-z0-9_-]+)\s*:")
_RE_SELECTOR_ID = re.compile(r"#([A-Za-z_-][A-Za-z0-9_-]*)")
_RE_SELECTOR_CLASS = re.compile(r"\.([A-Za-z_-][A-Za-z0-9_-]*)")
_RE_CSS_TIME_OR_NUM = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:ms|s|%)?$")

DEFAULT_IGNORE_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
        ".ulma_index",
        "dist",
        "build",
        ".pytest_cache",
    }
)


@dataclass(slots=True)
class ASTNode:
    """Represents a single semantically complete AST chunk."""

    node_id: str
    content_hash: str
    language: str
    file_path: str
    node_type: str
    name: str
    qualname: str
    start_line: int
    end_line: int
    raw_code: str
    enriched_code: str
    calls: list[str]


def _default_token_counter(text: str) -> int:
    """Fast heuristic token estimator (~4 characters per token)."""
    return max(1, len(text) // 4)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _make_node_id(file_path: str, qualname: str, start_line: int) -> str:
    return _sha256_hex(f"{file_path}::{qualname}::{start_line}")[:32]


def _node_text(node: Any, source_bytes: bytes) -> str:
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _extract_python_docstring_stmt(body_node: Any) -> Any | None:
    """Return the first statement in a Python block if it is a string literal docstring."""
    if body_node is None or not body_node.named_children:
        return None
    first = body_node.named_children[0]
    if first.type == "expression_statement" and first.named_children:
        if first.named_children[0].type == "string":
            return first
    return None


def _extract_dom_selector_refs(call_node: Any, callee_name: str, source_bytes: bytes) -> set[str]:
    """Extract normalized HTML/CSS selector tokens from JS/TS DOM query calls."""
    refs: set[str] = set()
    args_node = call_node.child_by_field_name("arguments")
    if args_node is None:
        return refs

    first_arg: Any = None
    for child in args_node.named_children:
        if child.type in ("string", "template_string"):
            first_arg = child
            break
    if first_arg is None:
        return refs

    raw_selector = _node_text(first_arg, source_bytes).strip()
    if len(raw_selector) >= 2 and raw_selector[0] == raw_selector[-1] and raw_selector[0] in ('"', "'", "`"):
        raw_selector = raw_selector[1:-1].strip()
    else:
        raw_selector = raw_selector.strip("\"'` ")
    if not raw_selector:
        return refs

    if callee_name == "getElementById":
        clean_id = raw_selector.lstrip("#").strip()
        if clean_id:
            refs.add(f"#{clean_id}")
            refs.add(clean_id)
    elif callee_name == "getElementsByClassName":
        for token in raw_selector.split():
            clean_cls = token.lstrip(".").strip()
            if clean_cls:
                refs.add(f".{clean_cls}")
                refs.add(clean_cls)
    else:
        for id_token in _RE_SELECTOR_ID.findall(raw_selector):
            refs.add(f"#{id_token}")
            refs.add(id_token)
        for cls_token in _RE_SELECTOR_CLASS.findall(raw_selector):
            refs.add(f".{cls_token}")
            refs.add(cls_token)
    return refs


def _extract_calls(root: Any, source_bytes: bytes, language: str) -> list[str]:
    """Iteratively extract sorted unique outgoing call names from an AST subtree."""
    calls: set[str] = set()
    stack: list[Any] = [root]

    if language == "python":
        while stack:
            current = stack.pop()
            if current.type == "call":
                func_node = current.child_by_field_name("function")
                if func_node is not None:
                    if func_node.type == "identifier":
                        name = _node_text(func_node, source_bytes).strip()
                        if name:
                            calls.add(name)
                    elif func_node.type == "attribute":
                        attr_node = func_node.child_by_field_name("attribute")
                        if attr_node is not None:
                            name = _node_text(attr_node, source_bytes).strip()
                            if name:
                                calls.add(name)
                    else:
                        pass
                else:
                    pass
            else:
                pass
            children = current.children
            if children:
                stack.extend(reversed(children))
    elif language in ("javascript", "typescript"):
        while stack:
            current = stack.pop()
            if current.type == "call_expression":
                func_node = current.child_by_field_name("function")
                callee_name = ""
                if func_node is not None:
                    if func_node.type == "identifier":
                        callee_name = _node_text(func_node, source_bytes).strip()
                    elif func_node.type == "member_expression":
                        prop_node = func_node.child_by_field_name("property")
                        if prop_node is not None:
                            callee_name = _node_text(prop_node, source_bytes).strip()
                    else:
                        callee_name = ""
                if callee_name:
                    calls.add(callee_name)
                    if callee_name in JS_DOM_SELECTOR_METHODS:
                        calls.update(_extract_dom_selector_refs(current, callee_name, source_bytes))
            else:
                pass
            children = current.children
            if children:
                stack.extend(reversed(children))
    else:
        return []

    return sorted(calls)


class ASTChunker:
    """Splits source files into AST-aligned chunks with parent context enrichment."""

    def __init__(
        self,
        languages: list[str] | None = None,
        include_parent_context: bool = True,
        max_ast_tokens: int = 512,
        token_counter: Callable[[str], int] | None = None,
    ) -> None:
        if max_ast_tokens <= 0:
            raise ValueError(f"max_ast_tokens must be positive, got {max_ast_tokens}")

        selected = DEFAULT_LANGUAGES if languages is None else tuple(lang.lower().strip() for lang in languages)
        supported = set(DEFAULT_LANGUAGES)
        unsupported = [lang for lang in selected if lang not in supported]
        if unsupported:
            raise ValueError(f"Unsupported language(s): {', '.join(unsupported)}")

        self.languages: tuple[str, ...] = selected
        self.include_parent_context: bool = include_parent_context
        self.max_ast_tokens: int = max_ast_tokens
        self.token_counter: Callable[[str], int] = (
            token_counter if token_counter is not None else _default_token_counter
        )
        self._parsers: dict[str, Any] = {}

    def _get_parser(self, grammar_key: str) -> Any:
        """Lazy-load a tree-sitter Parser for the requested grammar key."""
        cached = self._parsers.get(grammar_key)
        if cached is not None:
            return cached

        from tree_sitter import Language, Parser

        if grammar_key == "python":
            import tree_sitter_python

            lang = Language(tree_sitter_python.language())
        elif grammar_key == "javascript":
            import tree_sitter_javascript

            lang = Language(tree_sitter_javascript.language())
        elif grammar_key == "typescript":
            import tree_sitter_typescript

            lang = Language(tree_sitter_typescript.language_typescript())
        elif grammar_key == "tsx":
            import tree_sitter_typescript

            lang = Language(tree_sitter_typescript.language_tsx())
        elif grammar_key == "html":
            import tree_sitter_html

            lang = Language(tree_sitter_html.language())
        elif grammar_key == "css":
            import tree_sitter_css

            lang = Language(tree_sitter_css.language())
        else:
            raise ValueError(f"Unsupported grammar key: {grammar_key}")

        parser = Parser(lang)
        self._parsers[grammar_key] = parser
        return parser

    def detect_language(self, file_path: Path | str) -> str | None:
        """Return the canonical language name for a file path, or None if unsupported."""
        suffix = Path(file_path).suffix.lower()
        language = EXTENSION_TO_LANGUAGE.get(suffix)
        if language is None or language not in self.languages:
            return None
        return language

    def _build_enriched_code(
        self,
        raw_code: str,
        file_path: str,
        imports: list[str],
        class_header: str | None = None,
    ) -> str:
        if not self.include_parent_context:
            return raw_code

        sections: list[str] = [f"# File: {file_path}"]
        if imports:
            sections.append("\n".join(imports))
        if class_header:
            sections.append(class_header)
        sections.append(raw_code)
        return "\n\n".join(sections)

    def _make_ast_node(
        self,
        *,
        outer_node: Any,
        source_bytes: bytes,
        language: str,
        file_path: str,
        node_type: str,
        name: str,
        qualname: str,
        imports: list[str],
        class_header: str | None = None,
        calls: list[str] | None = None,
    ) -> ASTNode:
        start_line = int(outer_node.start_point[0]) + 1
        end_line = int(outer_node.end_point[0]) + 1
        raw_code = _node_text(outer_node, source_bytes)
        enriched_code = self._build_enriched_code(
            raw_code=raw_code,
            file_path=file_path,
            imports=imports,
            class_header=class_header,
        )
        extracted_calls = (
            sorted(set(calls))
            if calls is not None
            else _extract_calls(outer_node, source_bytes, language)
        )
        return ASTNode(
            node_id=_make_node_id(file_path, qualname, start_line),
            content_hash=_sha256_hex(enriched_code),
            language=language,
            file_path=file_path,
            node_type=node_type,
            name=name,
            qualname=qualname,
            start_line=start_line,
            end_line=end_line,
            raw_code=raw_code,
            enriched_code=enriched_code,
            calls=extracted_calls,
        )

    def _extract_python_nodes(
        self,
        root_node: Any,
        source_bytes: bytes,
        file_path: str,
    ) -> list[ASTNode]:
        imports: list[str] = []
        for child in root_node.children:
            if child.type in ("import_statement", "import_from_statement", "future_import_statement"):
                text = _node_text(child, source_bytes).strip()
                if text:
                    imports.append(text)

        nodes: list[ASTNode] = []
        for child in root_node.children:
            outer_node = child
            inner_node = child
            if child.type == "decorated_definition":
                defn = child.child_by_field_name("definition")
                if defn is None:
                    continue
                inner_node = defn

            if inner_node.type == "function_definition":
                name_node = inner_node.child_by_field_name("name")
                if name_node is None:
                    continue
                func_name = _node_text(name_node, source_bytes).strip()
                if not func_name:
                    continue
                nodes.append(
                    self._make_ast_node(
                        outer_node=outer_node,
                        source_bytes=source_bytes,
                        language="python",
                        file_path=file_path,
                        node_type="function_definition",
                        name=func_name,
                        qualname=func_name,
                        imports=imports,
                    )
                )
            elif inner_node.type == "class_definition":
                name_node = inner_node.child_by_field_name("name")
                if name_node is None:
                    continue
                class_name = _node_text(name_node, source_bytes).strip()
                if not class_name:
                    continue

                class_ast_node = self._make_ast_node(
                    outer_node=outer_node,
                    source_bytes=source_bytes,
                    language="python",
                    file_path=file_path,
                    node_type="class_definition",
                    name=class_name,
                    qualname=class_name,
                    imports=imports,
                )

                if self.token_counter(class_ast_node.enriched_code) <= self.max_ast_tokens:
                    nodes.append(class_ast_node)
                    continue

                body_node = inner_node.child_by_field_name("body")
                methods: list[tuple[Any, Any]] = []
                if body_node is not None:
                    for stmt in body_node.children:
                        if stmt.type == "function_definition":
                            methods.append((stmt, stmt))
                        elif stmt.type == "decorated_definition":
                            m_defn = stmt.child_by_field_name("definition")
                            if m_defn is not None and m_defn.type == "function_definition":
                                methods.append((stmt, m_defn))

                if not methods:
                    nodes.append(class_ast_node)
                    continue

                docstring_stmt = _extract_python_docstring_stmt(body_node)
                if docstring_stmt is not None:
                    class_header = source_bytes[
                        outer_node.start_byte : docstring_stmt.end_byte
                    ].decode("utf-8", errors="replace").rstrip()
                elif body_node is not None:
                    class_header = source_bytes[
                        outer_node.start_byte : body_node.start_byte
                    ].decode("utf-8", errors="replace").rstrip()
                else:
                    class_header = class_ast_node.raw_code.splitlines()[0]

                for method_outer, method_inner in methods:
                    m_name_node = method_inner.child_by_field_name("name")
                    if m_name_node is None:
                        continue
                    method_name = _node_text(m_name_node, source_bytes).strip()
                    if not method_name:
                        continue
                    nodes.append(
                        self._make_ast_node(
                            outer_node=method_outer,
                            source_bytes=source_bytes,
                            language="python",
                            file_path=file_path,
                            node_type="method_definition",
                            name=method_name,
                            qualname=f"{class_name}.{method_name}",
                            imports=imports,
                            class_header=class_header,
                        )
                    )

        return nodes

    def _extract_js_ts_nodes(
        self,
        root_node: Any,
        source_bytes: bytes,
        language: str,
        file_path: str,
    ) -> list[ASTNode]:
        imports: list[str] = []
        for child in root_node.children:
            if child.type == "import_statement":
                text = _node_text(child, source_bytes).strip()
                if text:
                    imports.append(text)

        nodes: list[ASTNode] = []
        for child in root_node.children:
            outer_node = child
            inner_node = child
            if child.type == "export_statement":
                decl = child.child_by_field_name("declaration")
                if decl is not None:
                    inner_node = decl
                else:
                    # Handle `export default function ...` / `export default class ...`
                    for sub in child.named_children:
                        if sub.type in (
                            "function_declaration",
                            "generator_function_declaration",
                            "class_declaration",
                            "abstract_class_declaration",
                            "lexical_declaration",
                            "variable_declaration",
                        ):
                            inner_node = sub
                            break
                    else:
                        continue

            if inner_node.type in ("function_declaration", "generator_function_declaration"):
                name_node = inner_node.child_by_field_name("name")
                if name_node is None:
                    continue
                func_name = _node_text(name_node, source_bytes).strip()
                if not func_name:
                    continue
                nodes.append(
                    self._make_ast_node(
                        outer_node=outer_node,
                        source_bytes=source_bytes,
                        language=language,
                        file_path=file_path,
                        node_type="function_definition",
                        name=func_name,
                        qualname=func_name,
                        imports=imports,
                    )
                )
            elif inner_node.type in ("lexical_declaration", "variable_declaration"):
                for declarator in inner_node.named_children:
                    if declarator.type != "variable_declarator":
                        continue
                    val_node = declarator.child_by_field_name("value")
                    if val_node is None or val_node.type not in (
                        "arrow_function",
                        "function_expression",
                        "function",
                    ):
                        continue
                    name_node = declarator.child_by_field_name("name")
                    if name_node is None or name_node.type != "identifier":
                        continue
                    func_name = _node_text(name_node, source_bytes).strip()
                    if not func_name:
                        continue
                    nodes.append(
                        self._make_ast_node(
                            outer_node=outer_node,
                            source_bytes=source_bytes,
                            language=language,
                            file_path=file_path,
                            node_type="function_definition",
                            name=func_name,
                            qualname=func_name,
                            imports=imports,
                        )
                    )
            elif inner_node.type in ("class_declaration", "abstract_class_declaration"):
                name_node = inner_node.child_by_field_name("name")
                if name_node is None:
                    continue
                class_name = _node_text(name_node, source_bytes).strip()
                if not class_name:
                    continue

                class_ast_node = self._make_ast_node(
                    outer_node=outer_node,
                    source_bytes=source_bytes,
                    language=language,
                    file_path=file_path,
                    node_type="class_definition",
                    name=class_name,
                    qualname=class_name,
                    imports=imports,
                )

                if self.token_counter(class_ast_node.enriched_code) <= self.max_ast_tokens:
                    nodes.append(class_ast_node)
                    continue

                body_node = inner_node.child_by_field_name("body")
                methods: list[tuple[Any, str]] = []
                if body_node is not None:
                    for member in body_node.named_children:
                        if member.type == "method_definition":
                            m_name_node = member.child_by_field_name("name")
                            if m_name_node is not None:
                                m_name = _node_text(m_name_node, source_bytes).strip()
                                if m_name:
                                    methods.append((member, m_name))
                        elif member.type in ("public_field_definition", "field_definition"):
                            val_node = member.child_by_field_name("value")
                            if val_node is not None and val_node.type in (
                                "arrow_function",
                                "function_expression",
                                "function",
                            ):
                                m_name_node = member.child_by_field_name("name")
                                if m_name_node is not None:
                                    m_name = _node_text(m_name_node, source_bytes).strip()
                                    if m_name:
                                        methods.append((member, m_name))

                if not methods:
                    nodes.append(class_ast_node)
                    continue

                if body_node is not None:
                    header_prefix = source_bytes[
                        outer_node.start_byte : body_node.start_byte
                    ].decode("utf-8", errors="replace").rstrip()
                    class_header = f"{header_prefix} {{"
                else:
                    class_header = class_ast_node.raw_code.splitlines()[0]

                for method_node, method_name in methods:
                    nodes.append(
                        self._make_ast_node(
                            outer_node=method_node,
                            source_bytes=source_bytes,
                            language=language,
                            file_path=file_path,
                            node_type="method_definition",
                            name=method_name,
                            qualname=f"{class_name}.{method_name}",
                            imports=imports,
                            class_header=class_header,
                        )
                    )

        return nodes

    @staticmethod
    def _parse_html_start_tag(element_node: Any, source_bytes: bytes) -> tuple[str, dict[str, str]]:
        """Extract lowercased tag name and attribute dict from an HTML element's start tag."""
        tag_name = ""
        attrs: dict[str, str] = {}
        start_tag: Any = None
        for child in element_node.children:
            if child.type in ("start_tag", "self_closing_tag"):
                start_tag = child
                break
        if start_tag is None:
            return tag_name, attrs

        for child in start_tag.children:
            if child.type == "tag_name":
                tag_name = _node_text(child, source_bytes).strip().lower()
            elif child.type == "attribute":
                attr_name = ""
                attr_val = ""
                for attr_part in child.children:
                    if attr_part.type == "attribute_name":
                        attr_name = _node_text(attr_part, source_bytes).strip().lower()
                    elif attr_part.type in ("quoted_attribute_value", "attribute_value"):
                        raw_val = _node_text(attr_part, source_bytes).strip()
                        if len(raw_val) >= 2 and raw_val[0] == raw_val[-1] and raw_val[0] in ('"', "'"):
                            attr_val = raw_val[1:-1].strip()
                        else:
                            attr_val = raw_val
                if attr_name:
                    attrs[attr_name] = attr_val
        return tag_name, attrs

    def _extract_html_calls(self, element_node: Any, source_bytes: bytes) -> list[str]:
        """Extract cross-language references (classes, ids, inline JS handlers, asset refs)."""
        refs: set[str] = set()
        stack: list[Any] = [element_node]
        while stack:
            current = stack.pop()
            if current.type in ("element", "script_element", "style_element"):
                tag_name, attrs = self._parse_html_start_tag(current, source_bytes)
                class_attr = attrs.get("class", "")
                if class_attr:
                    for cls_name in class_attr.split():
                        clean_cls = cls_name.strip().lstrip(".")
                        if clean_cls:
                            refs.add(f".{clean_cls}")
                            refs.add(clean_cls)
                id_attr = attrs.get("id", "").strip().lstrip("#")
                if id_attr:
                    refs.add(f"#{id_attr}")
                    refs.add(id_attr)
                for attr_name, attr_val in attrs.items():
                    if not attr_val:
                        continue
                    if attr_name in HTML_EVENT_HANDLER_ATTRS or attr_name.startswith("on"):
                        for fn_name in _RE_JS_CALL_NAME.findall(attr_val):
                            refs.add(fn_name)
                    elif (tag_name == "script" and attr_name == "src") or (
                        tag_name == "link" and attr_name == "href"
                    ):
                        clean_ref = attr_val.split("?", 1)[0].split("#", 1)[0].strip()
                        if clean_ref:
                            ref_path = Path(clean_ref)
                            if ref_path.name:
                                refs.add(ref_path.name)
                            if ref_path.stem:
                                refs.add(ref_path.stem)
            children = current.children
            if children:
                stack.extend(reversed(children))
        return sorted(refs)

    def _extract_html_nodes(
        self,
        root_node: Any,
        source_bytes: bytes,
        file_path: str,
    ) -> list[ASTNode]:
        """Extract semantic HTML structural elements with cross-language references."""
        asset_imports: list[str] = []
        scan_stack: list[Any] = [root_node]
        while scan_stack:
            current = scan_stack.pop()
            if current.type in ("element", "script_element"):
                tag_name, attrs = self._parse_html_start_tag(current, source_bytes)
                if (tag_name == "link" and attrs.get("href")) or (
                    tag_name == "script" and attrs.get("src")
                ):
                    text = _node_text(current, source_bytes).strip()
                    if text and text not in asset_imports:
                        asset_imports.append(text)
            children = current.children
            if children:
                scan_stack.extend(reversed(children))

        nodes: list[ASTNode] = []
        walk_stack: list[Any] = [root_node]
        while walk_stack:
            current = walk_stack.pop()
            if current.type in ("element", "script_element", "style_element"):
                tag_name, attrs = self._parse_html_start_tag(current, source_bytes)
                if tag_name in HTML_SEMANTIC_TAGS:
                    start_line = int(current.start_point[0]) + 1
                    id_val = attrs.get("id", "").strip().lstrip("#")
                    class_tokens = [tok.strip().lstrip(".") for tok in attrs.get("class", "").split() if tok.strip()]
                    if id_val:
                        name = f"{tag_name}#{id_val}"
                    elif class_tokens:
                        name = f"{tag_name}.{class_tokens[0]}"
                    else:
                        name = f"{tag_name}@L{start_line}"
                    calls = self._extract_html_calls(current, source_bytes)
                    nodes.append(
                        self._make_ast_node(
                            outer_node=current,
                            source_bytes=source_bytes,
                            language="html",
                            file_path=file_path,
                            node_type="html_section",
                            name=name,
                            qualname=name,
                            imports=asset_imports,
                            calls=calls,
                        )
                    )
            children = current.children
            if children:
                walk_stack.extend(reversed(children))
        return nodes

    @staticmethod
    def _extract_css_calls(rule_node: Any, source_bytes: bytes) -> list[str]:
        """Extract referenced CSS custom properties (--var) and animation names."""
        refs: set[str] = set()
        raw_text = _node_text(rule_node, source_bytes)
        for var_name in _RE_CSS_VAR_REF.findall(raw_text):
            refs.add(var_name)

        stack: list[Any] = [rule_node]
        while stack:
            current = stack.pop()
            if current.type == "declaration":
                prop_name = ""
                prop_values: list[str] = []
                for child in current.children:
                    if child.type == "property_name":
                        prop_name = _node_text(child, source_bytes).strip().lower()
                    elif child.type not in (":", ";", "comment"):
                        val_text = _node_text(child, source_bytes).strip()
                        if val_text:
                            prop_values.append(val_text)
                if prop_name in ("animation-name", "animation"):
                    for val_segment in prop_values:
                        for part in val_segment.split(","):
                            for token in part.strip().split():
                                clean_tok = token.strip().strip("\"'")
                                lower_tok = clean_tok.lower()
                                if (
                                    not clean_tok
                                    or lower_tok in CSS_ANIMATION_KEYWORDS
                                    or _RE_CSS_TIME_OR_NUM.match(lower_tok)
                                    or "(" in clean_tok
                                    or ")" in clean_tok
                                ):
                                    continue
                                refs.add(clean_tok)
            children = current.children
            if children:
                stack.extend(reversed(children))
        return sorted(refs)

    def _extract_css_nodes(
        self,
        root_node: Any,
        source_bytes: bytes,
        file_path: str,
    ) -> list[ASTNode]:
        """Extract top-level CSS rule_set and at-rule nodes."""
        css_imports: list[str] = []
        for child in root_node.children:
            if child.type == "import_statement":
                text = _node_text(child, source_bytes).strip()
                if text:
                    css_imports.append(text)

        nodes: list[ASTNode] = []
        for child in root_node.children:
            if child.type == "rule_set":
                selectors_text = ""
                for part in child.children:
                    if part.type == "selectors":
                        selectors_text = " ".join(_node_text(part, source_bytes).split())
                        break
                if not selectors_text:
                    raw = _node_text(child, source_bytes)
                    selectors_text = " ".join(raw.split("{", 1)[0].split())
                primary_selector = selectors_text.split(",", 1)[0].strip() if selectors_text else ""
                if not primary_selector:
                    start_line = int(child.start_point[0]) + 1
                    primary_selector = f"rule@L{start_line}"
                qualname = selectors_text or primary_selector
                calls = self._extract_css_calls(child, source_bytes)
                nodes.append(
                    self._make_ast_node(
                        outer_node=child,
                        source_bytes=source_bytes,
                        language="css",
                        file_path=file_path,
                        node_type="css_rule",
                        name=primary_selector,
                        qualname=qualname,
                        imports=css_imports,
                        calls=calls,
                    )
                )
            elif child.type in ("media_statement", "keyframes_statement", "supports_statement"):
                raw = _node_text(child, source_bytes)
                header = " ".join(raw.split("{", 1)[0].split())
                if not header:
                    start_line = int(child.start_point[0]) + 1
                    header = f"{child.type}@L{start_line}"
                calls = self._extract_css_calls(child, source_bytes)
                nodes.append(
                    self._make_ast_node(
                        outer_node=child,
                        source_bytes=source_bytes,
                        language="css",
                        file_path=file_path,
                        node_type="css_at_rule",
                        name=header,
                        qualname=header,
                        imports=css_imports,
                        calls=calls,
                    )
                )
        return nodes

    def parse_source(
        self,
        source: str,
        language: str,
        file_path: str = "<memory>",
    ) -> list[ASTNode]:
        """Parse raw source text into ASTNode chunks for the specified language."""
        if not source or not source.strip():
            return []

        norm_path = file_path.replace("\\", "/")
        norm_lang = language.lower().strip()

        if norm_lang == "tsx":
            canonical_lang = "typescript"
            grammar_key = "tsx"
        elif norm_lang == "typescript":
            canonical_lang = "typescript"
            grammar_key = "tsx" if norm_path.lower().endswith(".tsx") else "typescript"
        elif norm_lang in ("python", "javascript", "html", "css"):
            canonical_lang = norm_lang
            grammar_key = norm_lang
        else:
            raise ValueError(f"Unsupported language: {language}")

        parser = self._get_parser(grammar_key)
        source_bytes = source.encode("utf-8")
        tree = parser.parse(source_bytes)

        if canonical_lang == "python":
            return self._extract_python_nodes(tree.root_node, source_bytes, norm_path)
        if canonical_lang == "html":
            return self._extract_html_nodes(tree.root_node, source_bytes, norm_path)
        if canonical_lang == "css":
            return self._extract_css_nodes(tree.root_node, source_bytes, norm_path)
        return self._extract_js_ts_nodes(tree.root_node, source_bytes, canonical_lang, norm_path)

    def parse_file(
        self,
        file_path: str | Path,
        root_dir: str | Path | None = None,
    ) -> list[ASTNode]:
        """Read and parse a single source file if its extension is supported."""
        path = Path(file_path)
        language = self.detect_language(path)
        if language is None:
            return []

        source = path.read_text(encoding="utf-8", errors="replace")
        if root_dir is not None:
            try:
                rel_path = path.resolve().relative_to(Path(root_dir).resolve()).as_posix()
            except ValueError:
                rel_path = path.as_posix()
        else:
            rel_path = path.as_posix()

        return self.parse_source(source, language=language, file_path=rel_path)

    def parse_repository(
        self,
        root_dir: str | Path,
        ignore_dirs: set[str] | None = None,
    ) -> tuple[list[ASTNode], dict[str, list[str]]]:
        """Parse all supported files in a repository and build a static call graph."""
        root = Path(root_dir).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Repository root does not exist: {root}")
        if not root.is_dir():
            raise NotADirectoryError(f"Repository root is not a directory: {root}")

        effective_ignore = set(DEFAULT_IGNORE_DIRS) if ignore_dirs is None else set(ignore_dirs)

        all_nodes: list[ASTNode] = []
        for current_root, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames if d not in effective_ignore)
            current_path = Path(current_root)
            for filename in sorted(filenames):
                file_path = current_path / filename
                if self.detect_language(file_path) is None:
                    continue
                all_nodes.extend(self.parse_file(file_path, root_dir=root))

        name_to_ids: dict[str, list[str]] = {}
        qualname_to_ids: dict[str, list[str]] = {}
        normalized_symbol_to_ids: dict[str, list[str]] = {}

        for node in all_nodes:
            name_to_ids.setdefault(node.name, []).append(node.node_id)
            qualname_to_ids.setdefault(node.qualname, []).append(node.node_id)

            if node.language == "css":
                for id_tok in _RE_SELECTOR_ID.findall(node.qualname):
                    normalized_symbol_to_ids.setdefault(f"#{id_tok}", []).append(node.node_id)
                    normalized_symbol_to_ids.setdefault(id_tok, []).append(node.node_id)
                for cls_tok in _RE_SELECTOR_CLASS.findall(node.qualname):
                    normalized_symbol_to_ids.setdefault(f".{cls_tok}", []).append(node.node_id)
                    normalized_symbol_to_ids.setdefault(cls_tok, []).append(node.node_id)
                for var_def in _RE_CSS_VAR_DEF.findall(node.raw_code):
                    normalized_symbol_to_ids.setdefault(var_def, []).append(node.node_id)
                if node.node_type == "css_at_rule" and node.name.lower().startswith("@keyframes "):
                    kf_name = node.name.split(None, 1)[1].strip()
                    if kf_name:
                        normalized_symbol_to_ids.setdefault(kf_name, []).append(node.node_id)
            elif node.language == "html":
                for id_tok in _RE_SELECTOR_ID.findall(node.name):
                    normalized_symbol_to_ids.setdefault(f"#{id_tok}", []).append(node.node_id)
                    normalized_symbol_to_ids.setdefault(id_tok, []).append(node.node_id)
                for cls_tok in _RE_SELECTOR_CLASS.findall(node.name):
                    normalized_symbol_to_ids.setdefault(f".{cls_tok}", []).append(node.node_id)
                    normalized_symbol_to_ids.setdefault(cls_tok, []).append(node.node_id)

        call_graph: dict[str, list[str]] = {}
        for node in all_nodes:
            targets: set[str] = set()
            for callee in node.calls:
                for target_id in qualname_to_ids.get(callee, ()):
                    if target_id != node.node_id:
                        targets.add(target_id)
                for target_id in name_to_ids.get(callee, ()):
                    if target_id != node.node_id:
                        targets.add(target_id)
                for target_id in normalized_symbol_to_ids.get(callee, ()):
                    if target_id != node.node_id:
                        targets.add(target_id)
            call_graph[node.node_id] = sorted(targets)

        return all_nodes, call_graph
