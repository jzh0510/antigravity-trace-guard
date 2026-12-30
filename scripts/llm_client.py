#!/usr/bin/env python3
"""Zero-SDK unified LLM client for OpenAI-compatible, Gemini REST, and Anthropic Messages APIs.

Uses `httpx` when installed, falling back to stdlib `urllib.request`.
Never logs or prints raw API keys.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import httpx  # type: ignore
except ImportError:
    httpx = None


JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


@dataclass
class ModelTurnResult:
    provider: str
    model: str
    content: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    finish_reason: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)
    raw_preview: Optional[Dict[str, Any]] = None
    dry_run: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "content": self.content,
            "tool_calls": self.tool_calls,
            "finish_reason": self.finish_reason,
            "usage": self.usage,
            "dry_run": self.dry_run,
        }


def load_dotenv_if_present(extra_paths: Sequence[Path] = ()) -> None:
    """Load simple KEY=VALUE lines from .env without overriding existing process env vars."""
    skill_root = Path(__file__).resolve().parent.parent
    candidates = [Path.cwd() / ".env", skill_root / ".env", *extra_paths]
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        for line in resolved.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ and val:
                os.environ[key] = val


def mask_secret(secret: str) -> str:
    if not secret:
        return "<UNSET>"
    if len(secret) <= 8:
        return "***"
    return f"{secret[:4]}...{secret[-4:]}"


def parse_json_object(text: str) -> Dict[str, Any]:
    """Extract a JSON object from raw model output (handles markdown fences & extra prose)."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Model returned empty text; expected JSON object.")
    try:
        obj = json.loads(stripped)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    fence = JSON_FENCE_RE.search(stripped)
    if fence:
        obj = json.loads(fence.group(1))
        if isinstance(obj, dict):
            return obj

    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last > first:
        obj = json.loads(stripped[first : last + 1])
        if isinstance(obj, dict):
            return obj

    raise ValueError(f"Could not parse JSON object from output: {stripped[:240]!r}")


def _http_post_json(
    url: str,
    headers: Dict[str, str],
    payload: Dict[str, Any],
    timeout: float = 120.0,
) -> Dict[str, Any]:
    if httpx is not None:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code} from {url}: {resp.text[:500]}")
            return resp.json()

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_text = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {err_text}") from exc


def _resolve_credentials(
    provider: str,
    api_key_env: Optional[str] = None,
    base_url_env: Optional[str] = None,
    base_url_override: Optional[str] = None,
) -> Tuple[str, str]:
    load_dotenv_if_present()
    defaults = {
        "openai_compat": ("OPENAI_API_KEY", "OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "gemini": ("GEMINI_API_KEY", "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta"),
        "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "https://api.anthropic.com"),
    }
    if provider not in defaults:
        raise ValueError(f"Unsupported provider {provider!r}. Choose from: {sorted(defaults)}")

    def_key_env, def_url_env, def_url = defaults[provider]
    key_env = api_key_env or def_key_env
    url_env = base_url_env or def_url_env
    api_key = os.environ.get(key_env, "").strip()
    if not api_key and provider == "gemini":
        api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
    base_url = (base_url_override or os.environ.get(url_env, "") or def_url).rstrip("/")
    return api_key, base_url


def _build_openai_request(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    json_mode: bool = False,
) -> Tuple[str, Dict[str, str], Dict[str, Any]]:
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"
    if json_mode and not tools:
        payload["response_format"] = {"type": "json_object"}
    return url, headers, payload


def _parse_openai_response(model: str, data: Dict[str, Any]) -> ModelTurnResult:
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"No choices returned by OpenAI-compatible endpoint: {str(data)[:300]}")
    choice = choices[0]
    msg = choice.get("message") or {}
    content = str(msg.get("content") or "")
    parsed_tcs: List[Dict[str, Any]] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args_obj = {"_raw_arguments": raw_args}
        elif isinstance(raw_args, dict):
            args_obj = raw_args
        else:
            args_obj = {"value": raw_args}
        parsed_tcs.append(
            {
                "id": tc.get("id", ""),
                "name": str(fn.get("name", "")),
                "args": args_obj,
            }
        )
    return ModelTurnResult(
        provider="openai_compat",
        model=model,
        content=content,
        tool_calls=parsed_tcs,
        finish_reason=str(choice.get("finish_reason") or ""),
        usage=data.get("usage") or {},
    )


def _convert_openai_to_gemini(
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    temperature: float,
    max_tokens: int,
    json_mode: bool,
) -> Dict[str, Any]:
    system_parts: List[Dict[str, Any]] = []
    contents: List[Dict[str, Any]] = []
    call_id_to_name: Dict[str, str] = {}

    for msg in messages:
        role = msg.get("role")
        if role == "system":
            if msg.get("content"):
                system_parts.append({"text": str(msg["content"])})
        elif role == "user":
            contents.append({"role": "user", "parts": [{"text": str(msg.get("content") or "")}]})
        elif role == "assistant":
            parts: List[Dict[str, Any]] = []
            if msg.get("content"):
                parts.append({"text": str(msg["content"])})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = str(fn.get("name", "unknown"))
                call_id_to_name[str(tc.get("id", ""))] = name
                raw_args = fn.get("arguments", "{}")
                try:
                    args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args_obj = {"raw": str(raw_args)}
                parts.append({"functionCall": {"name": name, "args": args_obj}})
            if parts:
                contents.append({"role": "model", "parts": parts})
        elif role == "tool":
            name = call_id_to_name.get(str(msg.get("tool_call_id", "")), "tool")
            part = {
                "functionResponse": {
                    "name": name,
                    "response": {"output": str(msg.get("content") or "")},
                }
            }
            if contents and contents[-1]["role"] == "user" and any("functionResponse" in p for p in contents[-1]["parts"]):
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})

    payload: Dict[str, Any] = {
        "contents": contents,
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
        },
    }
    if json_mode and not tools:
        payload["generationConfig"]["responseMimeType"] = "application/json"
    if system_parts:
        payload["systemInstruction"] = {"parts": system_parts}
    if tools:
        decls = []
        for t in tools:
            fn = t.get("function", {})
            decls.append(
                {
                    "name": fn.get("name", ""),
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                }
            )
        payload["tools"] = [{"functionDeclarations": decls}]
    return payload


def _parse_gemini_response(model: str, data: Dict[str, Any]) -> ModelTurnResult:
    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"No candidates returned by Gemini API: {str(data)[:300]}")
    cand = candidates[0]
    parts = (cand.get("content") or {}).get("parts") or []
    texts: List[str] = []
    tcs: List[Dict[str, Any]] = []
    for i, part in enumerate(parts):
        if "text" in part:
            texts.append(str(part["text"]))
        if "functionCall" in part:
            fc = part["functionCall"]
            tcs.append(
                {
                    "id": f"gemini_call_{i}",
                    "name": str(fc.get("name", "")),
                    "args": fc.get("args") or {},
                }
            )
    return ModelTurnResult(
        provider="gemini",
        model=model,
        content="\n".join(texts).strip(),
        tool_calls=tcs,
        finish_reason=str(cand.get("finishReason") or ""),
        usage=data.get("usageMetadata") or {},
    )


def _convert_openai_to_anthropic(
    model: str,
    messages: List[Dict[str, Any]],
    tools: Optional[List[Dict[str, Any]]],
    temperature: float,
    max_tokens: int,
) -> Dict[str, Any]:
    system_chunks: List[str] = []
    anth_msgs: List[Dict[str, Any]] = []

    def append_role(role: str, blocks: List[Dict[str, Any]]) -> None:
        if anth_msgs and anth_msgs[-1]["role"] == role:
            anth_msgs[-1]["content"].extend(blocks)
        else:
            anth_msgs.append({"role": role, "content": blocks})

    for msg in messages:
        role = msg.get("role")
        if role == "system":
            if msg.get("content"):
                system_chunks.append(str(msg["content"]))
        elif role == "user":
            append_role("user", [{"type": "text", "text": str(msg.get("content") or "")}])
        elif role == "assistant":
            blocks: List[Dict[str, Any]] = []
            if msg.get("content"):
                blocks.append({"type": "text", "text": str(msg["content"])})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except json.JSONDecodeError:
                    args_obj = {"raw": str(raw_args)}
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": str(tc.get("id", "toolu_0")),
                        "name": str(fn.get("name", "unknown")),
                        "input": args_obj if isinstance(args_obj, dict) else {"value": args_obj},
                    }
                )
            if blocks:
                append_role("assistant", blocks)
        elif role == "tool":
            append_role(
                "user",
                [
                    {
                        "type": "tool_result",
                        "tool_use_id": str(msg.get("tool_call_id", "toolu_0")),
                        "content": str(msg.get("content") or ""),
                    }
                ],
            )

    payload: Dict[str, Any] = {
        "model": model,
        "messages": anth_msgs,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if system_chunks:
        payload["system"] = "\n\n".join(system_chunks)
    if tools:
        payload["tools"] = [
            {
                "name": t["function"]["name"],
                "description": t["function"].get("description", ""),
                "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
            }
            for t in tools
        ]
    return payload


def _parse_anthropic_response(model: str, data: Dict[str, Any]) -> ModelTurnResult:
    texts: List[str] = []
    tcs: List[Dict[str, Any]] = []
    for block in data.get("content") or []:
        btype = block.get("type")
        if btype == "text":
            texts.append(str(block.get("text", "")))
        elif btype == "tool_use":
            tcs.append(
                {
                    "id": str(block.get("id", "")),
                    "name": str(block.get("name", "")),
                    "args": block.get("input") or {},
                }
            )
    return ModelTurnResult(
        provider="anthropic",
        model=model,
        content="\n".join(texts).strip(),
        tool_calls=tcs,
        finish_reason=str(data.get("stop_reason") or ""),
        usage=data.get("usage") or {},
    )


def call_llm(
    provider: str,
    model: str,
    messages: List[Dict[str, Any]],
    *,
    tools: Optional[List[Dict[str, Any]]] = None,
    temperature: float = 0.0,
    max_tokens: int = 1024,
    json_mode: bool = False,
    api_key_env: Optional[str] = None,
    base_url_env: Optional[str] = None,
    base_url_override: Optional[str] = None,
    dry_run: bool = False,
    timeout: float = 120.0,
) -> ModelTurnResult:
    """Invoke an LLM via OpenAI-compatible, Gemini REST, or Anthropic Messages API."""
    api_key, base_url = _resolve_credentials(
        provider,
        api_key_env=api_key_env,
        base_url_env=base_url_env,
        base_url_override=base_url_override,
    )

    if provider == "openai_compat":
        url, headers, payload = _build_openai_request(
            base_url, api_key, model, messages, tools, temperature, max_tokens, json_mode
        )
    elif provider == "gemini":
        url = f"{base_url}/models/{model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        payload = _convert_openai_to_gemini(messages, tools, temperature, max_tokens, json_mode)
    elif provider == "anthropic":
        url = f"{base_url}/v1/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = _convert_openai_to_anthropic(model, messages, tools, temperature, max_tokens)
    else:
        raise ValueError(f"Unknown provider: {provider}")

    if dry_run:
        redacted_headers = {
            k: (mask_secret(api_key) if k.lower() in ("authorization", "x-api-key", "x-goog-api-key") else v)
            for k, v in headers.items()
        }
        return ModelTurnResult(
            provider=provider,
            model=model,
            content="[DRY RUN] Request validated offline; no network call executed.",
            tool_calls=[],
            finish_reason="dry_run",
            raw_preview={
                "url": url,
                "headers": redacted_headers,
                "api_key_configured": bool(api_key),
                "message_count": len(messages),
                "tool_count": len(tools or []),
                "payload_keys": sorted(payload.keys()),
            },
            dry_run=True,
        )

    if not api_key:
        raise RuntimeError(
            f"Missing API key for provider={provider!r}. "
            f"Set {api_key_env or 'OPENAI_API_KEY / GEMINI_API_KEY / ANTHROPIC_API_KEY'} in environment or .env."
        )

    try:
        data = _http_post_json(url, headers, payload, timeout=timeout)
    except RuntimeError as exc:
        # Some OpenAI-compatible proxies reject response_format={"type":"json_object"}; retry once cleanly without it.
        if provider == "openai_compat" and json_mode and "response_format" in payload:
            payload.pop("response_format", None)
            data = _http_post_json(url, headers, payload, timeout=timeout)
        else:
            raise exc

    if provider == "openai_compat":
        return _parse_openai_response(model, data)
    if provider == "gemini":
        return _parse_gemini_response(model, data)
    return _parse_anthropic_response(model, data)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Check LLM provider configuration safely (masked).")
    parser.add_argument("--provider", default="openai_compat", choices=["openai_compat", "gemini", "anthropic"])
    parser.add_argument("--model", default="gpt-4.1-mini")
    args = parser.parse_args()
    res = call_llm(
        args.provider,
        args.model,
        [{"role": "user", "content": "ping"}],
        dry_run=True,
    )
    print(json.dumps(res.raw_preview, indent=2, ensure_ascii=False))
