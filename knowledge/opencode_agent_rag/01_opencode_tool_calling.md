# OpenCode Tool-Calling Protocol & Execution Discipline

## 1. Exact OpenCode Tool Call Format (Zero-Escaping XML Protocol)
Whenever you need to create a file, edit a file, read a file, or run a terminal command in OpenCode, ALWAYS use the exact `<tool_call>` XML wrapper below. Do NOT dump raw JSON into prose.

### Creating or Overwriting a File (`write`)
```xml
<tool_call name="write">
<param name="filePath">index.html</param>
<param name="content">
<!DOCTYPE html>
<html lang="en">
<body><h1>Hello</h1></body>
</html>
</param>
</tool_call>
```
Notice: inside `<param name="content">...</param>`, write raw multiline HTML/CSS/JS directly — do NOT escape quotes (`\"`) or write literal `\n`!

### Running a Shell / Test Command (`bash`)
```xml
<tool_call name="bash">
<param name="command">python -m http.server 8080</param>
<param name="description">Start local preview server</param>
</tool_call>
```

### Reading a File (`read`)
```xml
<tool_call name="read">
<param name="filePath">index.html</param>
</tool_call>
```

## 2. OpenCode Agent Rules
- Always use the EXACT tool names and parameter names listed in `Available tools`.
- Emit ONE clean `<tool_call>` block per action, then wait for the `[TOOL RESULT]` before proceeding.
- Never output raw file code in chat when the user asked you to create or update a file — call the `write` or `edit` tool instead.
