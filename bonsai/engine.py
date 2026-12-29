"""The model transport: one OpenAI-compatible endpoint, streamed.

The desk harness serves exactly one engine (the Bonsai model runner —
llama-prism strata port 8080 by default, `BONSAI_ENGINE` to move it) and
speaks the wire every runner in this track already speaks: OpenAI chat
completions with SSE. Event shapes:

    {"type": "text", "delta"} {"type": "reason", "delta"}
    {"type": "tool_calls", "calls": [...]} {"type": "usage", "usage"}
    {"type": "done", "model"} {"type": "error", "message"}

The message invariant is enforced at this transport boundary (the same rule
track's transport keeps): at most one system message, at position 0; every
role one of the four; system fragments joined, identical ones deduped.
"""

from __future__ import annotations

import json
from typing import Iterator

from . import config


def _request_protocol_state():
    """One immutable model/adapter/grammar identity for every request.

    Imported locally so the transport can also run in a stock-text deployment
    where the local-only C1 lane is deliberately disabled.
    """
    from . import c1
    return c1.request_state()


class EngineError(RuntimeError):
    def __init__(self, message: str, status: int = 0, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body


_ALLOWED_ROLES = frozenset({"system", "user", "assistant", "tool"})


def normalize_messages(messages) -> list[dict]:
    frags: list[str] = []
    seen: set[str] = set()
    rest: list[dict] = []
    for m in (messages or []):
        if not isinstance(m, dict):
            m = {"role": "user", "content": str(m or "")}
        role = str(m.get("role") or "").strip().lower()
        if role == "developer":
            role = "system"
        if role not in _ALLOWED_ROLES:
            role = "user"
        if role == "system":
            text = m.get("content")
            if not isinstance(text, str):
                text = str(text or "")
            text = text.strip()
            if text and text not in seen:
                seen.add(text)
                frags.append(text)
            continue
        rest.append({**m, "role": role})
    out: list[dict] = []
    if frags:
        out.append({"role": "system", "content": "\n\n".join(frags)})
    out.extend(rest)
    return out


def _pre(messages) -> list[dict]:
    out = normalize_messages(messages)
    if not out:
        raise EngineError("No messages provided.", 0, "")
    return out


def _headers() -> dict:
    h = {"Content-Type": "application/json"}
    if config.ENGINE_KEY:
        h["Authorization"] = f"Bearer {config.ENGINE_KEY}"
    return h


def _payload(messages, *, tools=None, temperature=None, max_tokens=None,
             stream: bool, protocol=None) -> tuple[dict, dict]:
    state = protocol if protocol is not None else _request_protocol_state()
    body = {"messages": _pre(messages),
            "model": config.ENGINE_NAME or "bonsai",
            "stream": stream,
            "temperature": 0.0 if temperature is None else float(temperature)}
    if max_tokens is not None and max_tokens > 0:
        body["max_tokens"] = int(max_tokens)
    if tools:
        body["tools"] = tools
    if state.get("grammar"):
        body["grammar"] = state["grammar"]
        body["grammar_lazy"] = bool(state.get("grammar_lazy"))
        body["grammar_triggers"] = state.get("grammar_triggers")
    return body, state


def chat(messages, *, tools=None, temperature=None, max_tokens=None) -> dict:
    import httpx
    body, protocol = _payload(messages, tools=tools, temperature=temperature,
                              max_tokens=max_tokens, stream=False)
    try:
        with httpx.Client(timeout=600.0) as client:
            r = client.post(config.ENGINE_URL.rstrip("/")
                            + "/chat/completions", headers=_headers(),
                            json=body)
    except httpx.HTTPError as exc:
        raise EngineError(f"engine unreachable: {exc}", 0) from exc
    if r.status_code >= 400:
        raise EngineError(f"HTTP {r.status_code}: {r.text[:300]}",
                          r.status_code, r.text[:1000])
    data = r.json()
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    return {"text": msg.get("content") or "",
            "tool_calls": msg.get("tool_calls") or [],
            "usage": data.get("usage") or {}, "model": data.get("model"),
            "protocol": _protocol_result(protocol)}


def _protocol_result(protocol: dict) -> dict:
    fp = protocol.get("fingerprint") or {}
    grammar = fp.get("grammar") or {}
    adapter = fp.get("adapter") or {}
    return {
        "mode": protocol.get("mode") or "desk_turn",
        "lazy_grammar": bool(protocol.get("grammar_lazy")),
        "grammar_sha256": grammar.get("sha256"),
        "adapter_sha256": adapter.get("sha256"),
        "adapter_scale": adapter.get("scale"),
        "model_sha256": (fp.get("model") or {}).get("sha256"),
        "served": protocol.get("served") or {},
        "profile": fp,
    }


def stream_chat(messages, *, tools=None, temperature=None, max_tokens=None,
                protocol=None) -> Iterator[dict]:
    import httpx
    body, protocol_state = _payload(
        messages, tools=tools, temperature=temperature, max_tokens=max_tokens,
        stream=True, protocol=protocol)
    protocol_payload = _protocol_result(protocol_state)
    usage: dict = {}
    model_used = None
    finish = ""
    pending_calls: list[dict] = []
    try:
        with httpx.Client(timeout=httpx.Timeout(600.0, read=1200.0)) as client:
            with client.stream("POST", config.ENGINE_URL.rstrip("/")
                               + "/chat/completions", headers=_headers(),
                               json=body) as r:
                if r.status_code >= 400:
                    text = r.read().decode("utf-8", "replace")
                    raise EngineError(f"HTTP {r.status_code}: {text[:300]}",
                                      r.status_code, text[:1000])
                for line in r.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    if chunk.get("model"):
                        model_used = chunk["model"]
                    for choice in chunk.get("choices") or []:
                        if choice.get("finish_reason"):
                            finish = choice["finish_reason"]
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            yield {"type": "text", "delta": delta["content"]}
                        if delta.get("reasoning_content"):
                            yield {"type": "reason", "delta":
                                   delta["reasoning_content"]}
                        for call in delta.get("tool_calls") or []:
                            idx = call.get("index")
                            fn = call.get("function") or {}
                            slot = next((s for s in pending_calls
                                         if s["idx"] == idx
                                         and idx is not None), None)
                            if slot is None or idx is None:
                                pending_calls.append({"idx": idx, "call": {
                                    "id": call.get("id"),
                                    "name": fn.get("name") or "",
                                    "arguments": fn.get("arguments") or ""}})
                            else:
                                slot["call"]["arguments"] = \
                                    slot["call"]["arguments"] + \
                                    (fn.get("arguments") or "")
    except httpx.HTTPError as exc:
        raise EngineError(f"engine unreachable: {exc}", 0) from exc
    if pending_calls:
        yield {"type": "tool_calls", "calls": [s["call"]
                                               for s in pending_calls]}
    if usage:
        yield {"type": "usage", "usage": usage}
    yield {"type": "protocol", "state": protocol_payload}
    yield {"type": "done", "model": model_used or config.ENGINE_NAME or "",
           "finish": finish}
