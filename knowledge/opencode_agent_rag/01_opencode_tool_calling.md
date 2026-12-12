# OpenCode Tool-Calling Protocol & Execution Discipline

## 1. Exact Tool Call Format
When calling any tool provided in the OpenCode `tools` schema:
- Emit a single clean tool call block wrapped in `<tool_call>` tags containing strictly valid JSON:
  ```xml
  <tool_call>
  {"name": "tool_name", "arguments": {"param1": "value1"}}
  </tool_call>
  ```
- Never invent tool names or parameters outside the provided JSON schema.
- Wait for the tool result (`role: "tool"`) before claiming success or proceeding to dependent edits.

## 2. File & Terminal Best Practices in OpenCode
- Read target files or inspect directory structure before modifying code.
- Prefer surgical, minimal edits over overwriting unrelated files.
- After editing code or HTML/CSS/JS, always run a verification command or browser check before declaring completion.
