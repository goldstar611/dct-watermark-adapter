#!/usr/bin/env python3
"""Run a prompt file against an OpenAI-compatible MLX server with read/write/edit tools.

Example:
  uv run python scripts/tool_harness.py user_prompt.txt \
    --base-url http://127.0.0.1:8080/v1 --workdir /tmp/wm_test
"""

import argparse
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read the contents of a file from the local filesystem. Read a file before updating it with write.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path to the file to read."},
                    "offset": {"type": "integer", "description": "Optional 1-based line offset to start from."},
                    "limit": {"type": "integer", "description": "Optional maximum number of lines to read."},
                },
                "required": ["filePath"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write raw contents to a file on the local filesystem, overwriting existing files; to edit an existing file, call read first then write the complete updated contents. Source code must have no markdown fences.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path of the file to write."},
                    "content": {"type": "string", "description": "Raw text content without markdown fences."},
                },
                "required": ["filePath", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace an exact literal text block in an existing file. oldString must match exactly including whitespace; newString is inserted verbatim with no auto-indentation or formatting, so include exact leading spaces on every line and surrounding block context. For multi-line structural changes, prefer write with the complete file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filePath": {"type": "string", "description": "Path of the file to edit."},
                    "oldString": {"type": "string", "description": "Exact text to replace."},
                    "newString": {"type": "string", "description": "Replacement text."},
                    "replaceAll": {"type": "boolean", "description": "Replace every occurrence."},
                },
                "required": ["filePath", "oldString", "newString"],
            },
        },
    },
]


class ToolError(Exception):
    pass


def resolve_path(path_str, root, allow_outside=False):
    if not isinstance(path_str, str) or not path_str.strip():
        raise ToolError("filePath must be a non-empty string")
    raw = Path(path_str).expanduser()
    path = raw.resolve() if raw.is_absolute() else (root / raw).resolve()
    if not allow_outside:
        try:
            path.relative_to(root)
        except ValueError:
            raise ToolError(f"path is outside workdir {root}: {path_str}") from None
    return path


def display_path(path, root):
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def tool_read(args, root, allow_outside, max_chars):
    path = resolve_path(args.get("filePath"), root, allow_outside)
    if not path.is_file():
        raise ToolError(f"file not found: {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"file is not valid UTF-8: {exc}") from None
    offset = args.get("offset", 1)
    limit = args.get("limit")
    if offset is None:
        offset = 1
    if not isinstance(offset, int) or offset < 1:
        raise ToolError("offset must be an integer >= 1")
    lines = text.splitlines(keepends=True)
    start = offset - 1
    selected = lines[start:]
    if limit is not None:
        if not isinstance(limit, int) or limit < 0:
            raise ToolError("limit must be an integer >= 0")
        selected = selected[:limit]
    out = "".join(selected)
    if len(out) > max_chars:
        out = out[:max_chars] + f"\n...[truncated {len(out) - max_chars} chars]"
    return out


def tool_write(args, root, allow_outside):
    path = resolve_path(args.get("filePath"), root, allow_outside)
    content = args.get("content")
    if not isinstance(content, str):
        raise ToolError("content must be a string")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Wrote {len(content.encode('utf-8'))} bytes to {display_path(path, root)}"


def tool_edit(args, root, allow_outside):
    path = resolve_path(args.get("filePath"), root, allow_outside)
    if not path.is_file():
        raise ToolError(f"file not found: {path}")
    old = args.get("oldString")
    new = args.get("newString")
    if not isinstance(old, str):
        raise ToolError("oldString must be a string")
    if not isinstance(new, str):
        raise ToolError("newString must be a string")
    if old == "":
        raise ToolError("oldString must not be empty")
    replace_all = bool(args.get("replaceAll", False))
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ToolError(f"file is not valid UTF-8: {exc}") from None
    count = text.count(old)
    if count == 0:
        raise ToolError("oldString was not found in the file")
    if count > 1 and not replace_all:
        raise ToolError(f"oldString occurs {count} times; set replaceAll=true or provide a unique block")
    updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    path.write_text(updated, encoding="utf-8")
    return f"Edited {display_path(path, root)}: replaced {count if replace_all else 1} occurrence(s)"


def run_tool(name, args, root, allow_outside, max_chars):
    if name == "read":
        return tool_read(args, root, allow_outside, max_chars)
    if name == "write":
        return tool_write(args, root, allow_outside)
    if name == "edit":
        return tool_edit(args, root, allow_outside)
    raise ToolError(f"unknown tool: {name}")


def post_chat(base_url, payload, api_key, timeout):
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        if url.endswith("/v1"):
            url += "/chat/completions"
        else:
            url += "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail[:2000]}") from None
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach {url}: {exc.reason}") from None
    try:
        return json.loads(body)
    except json.JSONDecodeError:
        raise RuntimeError(f"Server returned non-JSON response: {body[:1000]}") from None


def parse_arguments(raw):
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        raise ToolError(f"tool arguments must be JSON, got {type(raw).__name__}")
    if not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ToolError(f"invalid JSON arguments: {exc}") from None
    if not isinstance(parsed, dict):
        raise ToolError("tool arguments JSON must be an object")
    return parsed


def brief_args(args):
    out = {}
    for key, value in args.items():
        if key in {"content", "oldString", "newString"} and isinstance(value, str):
            out[key] = f"<{len(value)} chars>"
        else:
            out[key] = value
    text = json.dumps(out, ensure_ascii=False)
    return text if len(text) <= 240 else text[:237] + "..."


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Run a prompt file against an OpenAI-compatible MLX server with read/write/edit tools.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("prompt_file", help="Path to the prompt text file.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="default_model")
    parser.add_argument("--api-key", default="")
    parser.add_argument("--workdir", default=".")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-turns", type=int, default=16)
    parser.add_argument(
        "--tools",
        default="read,write,edit",
        help="Comma-separated subset of read,write,edit to expose to the model.",
    )
    parser.add_argument("--max-tool-chars", type=int, default=40000)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--allow-outside", action="store_true", help="Allow tools to access paths outside workdir.")
    parser.add_argument("--quiet", action="store_true", help="Do not log tool calls to stderr.")
    args = parser.parse_args(argv)

    try:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    except OSError as exc:
        print(f"Error reading prompt file: {exc}", file=sys.stderr)
        return 2

    tool_names = [name.strip() for name in args.tools.split(",") if name.strip()]
    known_tools = {tool["function"]["name"]: tool for tool in TOOLS}
    unknown = [name for name in tool_names if name not in known_tools]
    if unknown:
        print(f"Error: unknown tool(s): {', '.join(unknown)}", file=sys.stderr)
        return 2
    if not tool_names:
        print("Error: --tools must select at least one tool.", file=sys.stderr)
        return 2
    active_tools = [known_tools[name] for name in tool_names]
    active_set = set(tool_names)

    root = Path(args.workdir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    messages = [{"role": "user", "content": prompt}]

    for turn in range(1, args.max_turns + 1):
        payload = {
            "model": args.model,
            "messages": messages,
            "tools": active_tools,
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "stream": False,
        }
        try:
            response = post_chat(args.base_url, payload, args.api_key, args.timeout)
        except RuntimeError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 3

        choices = response.get("choices") or []
        if not choices:
            print(f"Error: server response has no choices: {json.dumps(response)[:1000]}", file=sys.stderr)
            return 4
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            if content:
                print(content)
            else:
                print("Error: model returned neither content nor tool calls.", file=sys.stderr)
                return 5
            return 0

        assistant_message = {"role": "assistant", "content": content, "tool_calls": tool_calls}
        messages.append(assistant_message)

        for tool_call in tool_calls:
            function = tool_call.get("function") or {}
            name = function.get("name", "")
            raw_args = function.get("arguments")
            try:
                call_args = parse_arguments(raw_args)
            except ToolError as exc:
                result = f"Error: {exc}"
                call_args = {}
            else:
                if not args.quiet:
                    print(f"[turn {turn}] {name}({brief_args(call_args)})", file=sys.stderr)
                if name not in active_set:
                    result = f"Error: tool {name!r} is not available; available: {', '.join(tool_names)}"
                else:
                    try:
                        result = run_tool(name, call_args, root, args.allow_outside, args.max_tool_chars)
                    except (ToolError, OSError) as exc:
                        result = f"Error: {exc}"
            if not result:
                result = "(empty result)"
            if not args.quiet:
                first_line = result.splitlines()[0] if result.splitlines() else ""
                print(f"[turn {turn}] -> {first_line[:240]}", file=sys.stderr)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.get("id", ""),
                    "name": name,
                    "content": result,
                }
            )

    print(f"Error: reached max turns ({args.max_turns}) without a final answer.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
