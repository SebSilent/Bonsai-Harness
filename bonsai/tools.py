"""The harness tool set: work happens inside the session's own workspace.

Small on purpose: read, glob, grep, write, edit, ls, run_shell — each
returns a bounded string with an explicit error marker. Paths resolve
against the session workspace and cannot leave it.
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

from . import config

WRITE_TOOLS = ("write_file", "edit_file")


def workspace(session: str) -> Path:
    root = config.workspace_dir(session)
    root.mkdir(parents=True, exist_ok=True)
    return root


def safe(root: Path, path) -> Path:
    p = Path(str(path or "").lstrip("/\\").replace("\\", "/"))
    if ".." in p.parts:
        raise ValueError("path escapes the workspace: .. is refused")
    out = (root / p).resolve()
    try:
        out.relative_to(root.resolve())
    except ValueError:
        raise ValueError(f"path escapes the workspace: {p}")
    return out


def rel(root: Path, p: Path) -> str:
    try:
        return str(p.relative_to(root))
    except ValueError:
        return str(p.name)


def _clip(text, limit: int = 2000) -> str:
    text = str(text or "")
    return text if len(text) <= limit else \
        text[:limit] + f" ...[clipped {len(text) - limit} chars]"


def _read(session, args):
    root = workspace(session)
    p = safe(root, args.get("path"))
    if not p.exists():
        return f"ERROR: {rel(root, p)} does not exist", {"is_error": True}
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except (UnicodeDecodeError, OSError) as exc:
        return f"ERROR: {exc}", {"is_error": True}
    offset = int(args.get("offset") or 0)
    limit = int(args.get("limit") or 400)
    body = "\n".join(f"{offset + i + 1}| {line}"
                     for i, line in enumerate(lines[offset:offset + limit]))
    return _clip(body or "(empty or past the end)"), {"is_error": False}


def _glob(session, args):
    import glob as globlib
    root = workspace(session)
    pattern = str(args.get("pattern") or "*")
    out = []
    for p in sorted(root.rglob("*")):
        relp = rel(root, p)
        if fnmatch.fnmatch(relp, pattern) or fnmatch.fnmatch(p.name, pattern):
            out.append(relp)
        if len(out) >= 300:
            break
    return _clip("\n".join(out) or "(no matches)"), {"is_error": False}


def _grep(session, args):
    root = workspace(session)
    try:
        rx = re.compile(str(args.get("pattern") or ""))
    except re.error as exc:
        return f"ERROR: bad pattern: {exc}", {"is_error": True}
    out = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.stat().st_size > 4_000_000:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                out.append(f"{rel(root, p)}:{i}| {line[:160]}")
                if len(out) >= 120:
                    break
        if len(out) >= 120:
            break
    return _clip("\n".join(out) or "(no matches)"), {"is_error": False}


def _write(session, args):
    root = workspace(session)
    p = safe(root, args.get("path"))
    content = str(args.get("content") or "")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return (f"wrote {rel(root, p)} ({len(content)} chars) — read it back "
            f"before trusting it", {"is_error": False})


def _edit(session, args):
    root = workspace(session)
    p = safe(root, args.get("path"))
    if not p.exists():
        return f"ERROR: {rel(root, p)} does not exist", {"is_error": True}
    text = p.read_text(encoding="utf-8")
    find, replace = str(args.get("find") or ""), str(args.get("replace") or "")
    n = text.count(find)
    if n != 1:
        return (f"ERROR: the snippet appears {n} times in {rel(root, p)} — "
                "edit_file replaces exactly one occurrence; add surrounding "
                "context to make it unique", {"is_error": True})
    p.write_text(text.replace(find, replace, 1), encoding="utf-8")
    return f"edited {rel(root, p)}", {"is_error": False}


def _ls(session, args):
    root = workspace(session)
    sub = safe(root, args.get("path") or ".")
    out = [rel(root, p) + ("/" if p.is_dir() else "")
           for p in sorted(sub.iterdir())][:200]
    return _clip("\n".join(out) or "(empty)"), {"is_error": False}


def _shell(session, args):
    root = workspace(session)
    cmd = str(args.get("command") or "").strip()
    if not cmd:
        return "ERROR: empty command", {"is_error": True}
    timeout = min(int(args.get("timeout") or 60), 300)
    try:
        proc = subprocess.run(cmd, shell=True, cwd=str(root), timeout=timeout,
                              capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        return (f"ERROR: timed out after {timeout}s — tighten it or raise "
                f"the timeout", {"is_error": True, "exit_code": -1})
    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    body = out + (f"\nstderr: {_clip(err, 1200)}" if err else "")
    body = body or "(no output)"
    return (f"(exit {proc.returncode}) " + _clip(body),
            {"is_error": proc.returncode != 0,
             "exit_code": proc.returncode})


TOOLS = {"read_file": _read, "glob_files": _glob, "grep_files": _grep,
         "write_file": _write, "edit_file": _edit, "ls": _ls,
         "run_shell": _shell}
MUTATING = {"write_file", "edit_file", "run_shell"}


def schemas() -> list[dict]:
    def fn(name, description, props, required):
        return {"type": "function", "function": {
            "name": name, "description": description,
            "parameters": {"type": "object", "properties": props,
                           "required": required}}}
    return [
        fn("read_file", "Read a workspace file with line numbers.",
           {"path": {"type": "string"}, "offset": {"type": "integer"},
            "limit": {"type": "integer"}}, ["path"]),
        fn("write_file", "Write a file into the workspace.",
           {"path": {"type": "string"}, "content": {"type": "string"}},
           ["path", "content"]),
        fn("edit_file", "Replace one unique snippet.",
           {"path": {"type": "string"}, "find": {"type": "string"},
            "replace": {"type": "string"}}, ["path", "find", "replace"]),
        fn("glob_files", "List files matching a pattern.",
           {"pattern": {"type": "string"}}, ["pattern"]),
        fn("grep_files", "Search file text with a regex.",
           {"pattern": {"type": "string"}}, ["pattern"]),
        fn("ls", "List the workspace.", {}, []),
        fn("run_shell", "Run one shell command inside the workspace.",
           {"command": {"type": "string"}, "timeout": {"type": "integer"}},
           ["command"]),
    ]
