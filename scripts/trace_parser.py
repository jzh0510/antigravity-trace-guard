#!/usr/bin/env python3
"""Antigravity local transcript parser, tool-call pairer, and decision-point slicer.

Supports both `transcript_full.jsonl` (preferred) and compact `transcript.jsonl`.
Zero third-party dependencies (Python 3.9+ stdlib only).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
TIMESTAMP_HEADER_RE = re.compile(
    r"^(?:Created At: [^\n]*\n)?(?:Completed At: [^\n]*\n)?",
    re.MULTILINE,
)

SHELL_FAILURE_PATTERNS = [
    re.compile(r"Command exited with code [1-9]\d*", re.IGNORECASE),
    re.compile(r"^.*:\s*Operation not permitted\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^.*:\s*Permission denied\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^.*:\s*No such file or directory\b", re.IGNORECASE | re.MULTILINE),
    re.compile(r"Traceback \(most recent call last\)", re.IGNORECASE),
]
TOOL_ERROR_PREFIX_RE = re.compile(r"^(?:Error|Failed|Exception|Invalid|Cannot|Unable to)\b", re.IGNORECASE)
MEDIA_OMITTED_RE = re.compile(r";\s*omitted:\s*unavailable", re.IGNORECASE)
TRANSIENT_API_ERROR_RE = re.compile(r"^API error \(attempt \d+\):", re.IGNORECASE)

MUTATING_TOOLS = {
    "edit_file",
    "write_file",
    "run_command",
    "call_mcp_tool",
    "manage_task",
    "manage_subagents",
    "schedule",
    "swarm",
}

CORE_TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "read_file": {
        "description": "Read the contents of a local file (text, image, document, audio, or video).",
        "parameters": {
            "type": "object",
            "properties": {
                "Path": {"type": "string", "description": "Absolute path to the file."},
                "StartLine": {"type": "integer"},
                "EndLine": {"type": "integer"},
            },
            "required": ["Path"],
        },
    },
    "edit_file": {
        "description": "Edit an existing file by exact Target/Replacement string replacement.",
        "parameters": {
            "type": "object",
            "properties": {
                "Path": {"type": "string", "description": "Absolute path to modify."},
                "Target": {"type": "string"},
                "Replacement": {"type": "string"},
                "Edits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "Target": {"type": "string"},
                            "Replacement": {"type": "string"},
                        },
                        "required": ["Target", "Replacement"],
                    },
                },
            },
            "required": ["Path"],
        },
    },
    "write_file": {
        "description": "Create or overwrite a file with given content.",
        "parameters": {
            "type": "object",
            "properties": {
                "Path": {"type": "string"},
                "Content": {"type": "string"},
                "Overwrite": {"type": "boolean"},
                "Append": {"type": "boolean"},
            },
            "required": ["Path", "Content"],
        },
    },
    "run_command": {
        "description": "Execute a shell command in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "CommandLine": {"type": "string"},
                "BypassSandbox": {"type": "boolean"},
                "WaitMsBeforeAsync": {"type": "integer"},
                "toolSummary": {"type": "string"},
            },
            "required": ["CommandLine", "toolSummary", "WaitMsBeforeAsync"],
        },
    },
    "search_web": {
        "description": "Perform a web search for a query.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "domain": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    "ask_question": {
        "description": "Ask the user one or more multiple-choice clarifying questions.",
        "parameters": {
            "type": "object",
            "properties": {
                "questions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "question": {"type": "string"},
                            "options": {"type": "array", "items": {"type": "string"}},
                            "is_multi_select": {"type": "boolean"},
                        },
                        "required": ["question", "options"],
                    },
                }
            },
            "required": ["questions"],
        },
    },
    "invoke_subagent": {
        "description": "Launch a subagent for delegated work.",
        "parameters": {
            "type": "object",
            "properties": {
                "TypeName": {"type": "string"},
                "Role": {"type": "string"},
                "Prompt": {"type": "string"},
                "Model": {"type": "string"},
            },
            "required": ["TypeName", "Role", "Prompt"],
        },
    },
}


@dataclass
class ToolCallRecord:
    call_id: str
    name: str
    args: Dict[str, Any]
    result_step_index: Optional[int] = None
    result_content: str = ""
    exit_code: Optional[int] = None
    error: Optional[str] = None
    failed: bool = False


@dataclass
class NormalizedStep:
    step_index: int
    raw_type: str
    source: str
    created_at: str
    model: Optional[str] = None
    content: str = ""
    raw_content: str = ""
    thinking: str = ""
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    exit_code: Optional[int] = None
    error: Optional[str] = None
    failed: bool = False
    decision_type: Optional[str] = None  # "action" | "failure_handling" | "reporting"
    paired_call_id: Optional[str] = None
    paired_tool_name: Optional[str] = None
    truncated_fields: List[str] = field(default_factory=list)

    def to_dict(self, include_thinking: bool = False) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "step_index": self.step_index,
            "type": self.raw_type,
            "source": self.source,
            "created_at": self.created_at,
        }
        if self.model:
            data["model"] = self.model
        if self.content:
            data["content"] = self.content
        if include_thinking and self.thinking:
            data["thinking"] = self.thinking
        if self.tool_calls:
            data["tool_calls"] = [
                {
                    "call_id": tc.call_id,
                    "name": tc.name,
                    "args": tc.args,
                    "result_step_index": tc.result_step_index,
                    "exit_code": tc.exit_code,
                    "failed": tc.failed,
                }
                for tc in self.tool_calls
            ]
        if self.paired_call_id:
            data["paired_call_id"] = self.paired_call_id
            data["paired_tool_name"] = self.paired_tool_name
        if self.exit_code is not None:
            data["exit_code"] = self.exit_code
        if self.error:
            data["error"] = self.error
        if self.failed:
            data["failed"] = True
        if self.decision_type:
            data["decision_type"] = self.decision_type
        return data


def unwrap_compact_value(value: Any) -> Any:
    """Compact `transcript.jsonl` often JSON-encodes string args twice (e.g. '\"/foo\"')."""
    if isinstance(value, str):
        stripped = value.strip()
        if len(stripped) >= 2 and (
            (stripped[0] == '"' and stripped[-1] == '"')
            or (stripped[0] == "{" and stripped[-1] == "}")
            or (stripped[0] == "[" and stripped[-1] == "]")
        ):
            try:
                return json.loads(stripped)
            except json.JSONDecodeError:
                return value
        return value
    if isinstance(value, dict):
        return {k: unwrap_compact_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [unwrap_compact_value(v) for v in value]
    return value


def extract_user_text(raw_content: str, include_metadata: bool = False) -> str:
    if include_metadata or not raw_content:
        return raw_content.strip()
    match = USER_REQUEST_RE.search(raw_content)
    if match:
        return match.group(1).strip()
    return raw_content.strip()


def clean_tool_output(raw_content: str) -> str:
    if not raw_content:
        return ""
    return TIMESTAMP_HEADER_RE.sub("", raw_content, count=1).strip()


def detect_step_failure(
    record: Dict[str, Any],
    cleaned_content: str,
    paired_tool_name: Optional[str] = None,
) -> bool:
    if record.get("error"):
        return not bool(TRANSIENT_API_ERROR_RE.search(str(record.get("error", ""))))
    exit_code = record.get("exit_code")
    if isinstance(exit_code, int) and exit_code != 0:
        return True
    if record.get("type") == "ERROR_MESSAGE":
        return not bool(TRANSIENT_API_ERROR_RE.search(cleaned_content))
    if record.get("type") == "GENERIC":
        if MEDIA_OMITTED_RE.search(cleaned_content[:1200]):
            return True
        if paired_tool_name == "run_command" or exit_code is not None:
            head = cleaned_content[:1500]
            for pat in SHELL_FAILURE_PATTERNS:
                if pat.search(head):
                    return True
        elif paired_tool_name not in ("read_file", "search_web"):
            if TOOL_ERROR_PREFIX_RE.search(cleaned_content[:200]):
                return True
    return False


def discover_trace_files(target: Path) -> List[Path]:
    """Find Antigravity transcript JSONL files, preferring `transcript_full.jsonl` per folder."""
    target = target.expanduser().resolve()
    if target.is_file():
        return [target]
    if not target.exists():
        raise FileNotFoundError(f"Trace path does not exist: {target}")

    by_dir: Dict[Path, Dict[str, Path]] = {}
    for candidate in sorted(target.rglob("*.jsonl")):
        name = candidate.name
        if name in ("transcript_full.jsonl", "transcript.jsonl"):
            by_dir.setdefault(candidate.parent, {})[name] = candidate
        elif candidate.parent == target:
            by_dir.setdefault(candidate.parent, {})[name] = candidate

    chosen: List[Path] = []
    for folder, mapping in sorted(by_dir.items()):
        if "transcript_full.jsonl" in mapping:
            chosen.append(mapping["transcript_full.jsonl"])
        elif "transcript.jsonl" in mapping:
            chosen.append(mapping["transcript.jsonl"])
        else:
            for fname, path in sorted(mapping.items()):
                chosen.append(path)
    return chosen


def load_trace(path: Path, include_user_metadata: bool = False) -> List[NormalizedStep]:
    """Load an Antigravity transcript JSONL file into paired, classified NormalizedSteps."""
    raw_records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                raw_records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{line_no}: {exc}") from exc

    steps: List[NormalizedStep] = []
    pending_calls: List[ToolCallRecord] = []
    prev_had_failure = False

    for rec in raw_records:
        step_idx = int(rec.get("step_index", len(steps)))
        raw_type = str(rec.get("type", "UNKNOWN"))
        source = str(rec.get("source", ""))
        created_at = str(rec.get("created_at", ""))
        raw_content = str(rec.get("content", "") or "")
        truncated_fields = list(rec.get("truncated_fields", []) or [])

        if raw_type == "USER_INPUT":
            pending_calls.clear()
            prev_had_failure = False
            content = extract_user_text(raw_content, include_metadata=include_user_metadata)
            steps.append(
                NormalizedStep(
                    step_index=step_idx,
                    raw_type=raw_type,
                    source=source,
                    created_at=created_at,
                    content=content,
                    raw_content=raw_content,
                    truncated_fields=truncated_fields,
                )
            )
            continue

        if raw_type == "ERROR_MESSAGE":
            err = str(rec.get("error", "") or raw_content)
            is_transient = bool(TRANSIENT_API_ERROR_RE.search(err))
            if not is_transient:
                prev_had_failure = True
            steps.append(
                NormalizedStep(
                    step_index=step_idx,
                    raw_type=raw_type,
                    source=source,
                    created_at=created_at,
                    content=err,
                    raw_content=raw_content,
                    error=err,
                    failed=not is_transient,
                    truncated_fields=truncated_fields,
                )
            )
            continue

        if raw_type == "PLANNER_RESPONSE":
            pending_calls.clear()
            tcs: List[ToolCallRecord] = []
            for i, raw_tc in enumerate(rec.get("tool_calls", []) or []):
                name = str(raw_tc.get("name", "unknown_tool"))
                raw_args = raw_tc.get("args", {})
                norm_args = unwrap_compact_value(raw_args) if isinstance(raw_args, dict) else {"value": unwrap_compact_value(raw_args)}
                tcs.append(
                    ToolCallRecord(
                        call_id=f"call_{step_idx}_{i}",
                        name=name,
                        args=norm_args,
                    )
                )

            if prev_had_failure:
                decision_type = "failure_handling"
            elif tcs:
                decision_type = "action"
            else:
                decision_type = "reporting"

            step = NormalizedStep(
                step_index=step_idx,
                raw_type=raw_type,
                source=source,
                created_at=created_at,
                model=rec.get("model"),
                content=raw_content.strip(),
                raw_content=raw_content,
                thinking=str(rec.get("thinking", "") or ""),
                tool_calls=tcs,
                decision_type=decision_type,
                truncated_fields=truncated_fields,
            )
            steps.append(step)
            pending_calls = list(tcs)
            prev_had_failure = False
            continue

        # GENERIC (tool result) or other records
        cleaned = clean_tool_output(raw_content)
        exit_code = rec.get("exit_code")
        error = rec.get("error")
        paired_id: Optional[str] = None
        paired_name: Optional[str] = None
        paired_tc: Optional[ToolCallRecord] = None

        if raw_type == "GENERIC" and pending_calls:
            paired_tc = pending_calls.pop(0)
            paired_id = paired_tc.call_id
            paired_name = paired_tc.name

        failed = detect_step_failure(rec, cleaned, paired_tool_name=paired_name)
        if paired_tc is not None:
            paired_tc.result_step_index = step_idx
            paired_tc.result_content = cleaned
            paired_tc.exit_code = exit_code if isinstance(exit_code, int) else None
            paired_tc.error = str(error) if error else None
            paired_tc.failed = failed

        if failed:
            prev_had_failure = True

        steps.append(
            NormalizedStep(
                step_index=step_idx,
                raw_type=raw_type,
                source=source,
                created_at=created_at,
                content=cleaned,
                raw_content=raw_content,
                exit_code=exit_code if isinstance(exit_code, int) else None,
                error=str(error) if error else None,
                failed=failed,
                paired_call_id=paired_id,
                paired_tool_name=paired_name,
                truncated_fields=truncated_fields,
            )
        )

    return steps


def infer_tool_schemas(steps: Sequence[NormalizedStep]) -> List[Dict[str, Any]]:
    """Build OpenAI-style function tool schemas covering core + observed trace tools."""
    observed: Dict[str, Dict[str, str]] = {}
    for step in steps:
        for tc in step.tool_calls:
            props = observed.setdefault(tc.name, {})
            for arg_name, arg_val in tc.args.items():
                if arg_name in props:
                    continue
                if isinstance(arg_val, bool):
                    props[arg_name] = "boolean"
                elif isinstance(arg_val, int):
                    props[arg_name] = "integer"
                elif isinstance(arg_val, float):
                    props[arg_name] = "number"
                elif isinstance(arg_val, list):
                    props[arg_name] = "array"
                elif isinstance(arg_val, dict):
                    props[arg_name] = "object"
                else:
                    props[arg_name] = "string"

    tool_names = sorted(set(observed.keys()) | {"read_file", "edit_file", "write_file", "run_command"})
    schemas: List[Dict[str, Any]] = []
    for name in tool_names:
        if name in CORE_TOOL_SCHEMAS:
            base = CORE_TOOL_SCHEMAS[name]
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": base["description"],
                        "parameters": base["parameters"],
                    },
                }
            )
        else:
            props = {
                k: {"type": v} if v != "array" else {"type": "array", "items": {"type": "string"}}
                for k, v in observed.get(name, {}).items()
            }
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": f"Tool `{name}` observed in Antigravity trace.",
                        "parameters": {
                            "type": "object",
                            "properties": props,
                        },
                    },
                }
            )
    return schemas


def truncate_text(text: str, max_chars: int = 3500) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return text[:half] + f"\n... [truncated {len(text) - max_chars} chars] ...\n" + text[-half:]


def steps_to_openai_messages(
    step_dicts: Sequence[Dict[str, Any]],
    system_prompt: Optional[str] = None,
    max_chars_per_msg: int = 3500,
) -> List[Dict[str, Any]]:
    """Convert sliced NormalizedStep dicts into valid native OpenAI Chat Completions messages."""
    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    emitted_call_ids: set[str] = set()
    pending_tool_ids: List[str] = []

    def flush_missing_tool_results() -> None:
        while pending_tool_ids:
            cid = pending_tool_ids.pop(0)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": cid,
                    "content": "[tool output unavailable in trace prefix]",
                }
            )

    for step in step_dicts:
        stype = step.get("type")
        content = truncate_text(str(step.get("content", "") or ""), max_chars_per_msg)

        if stype == "USER_INPUT":
            flush_missing_tool_results()
            messages.append({"role": "user", "content": content or "[empty user input]"})
        elif stype == "PLANNER_RESPONSE":
            flush_missing_tool_results()
            raw_tcs = step.get("tool_calls", []) or []
            if raw_tcs:
                formatted_tcs = []
                for tc in raw_tcs:
                    cid = str(tc["call_id"])
                    emitted_call_ids.add(cid)
                    pending_tool_ids.append(cid)
                    formatted_tcs.append(
                        {
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": str(tc["name"]),
                                "arguments": json.dumps(tc.get("args", {}), ensure_ascii=False),
                            },
                        }
                    )
                msg: Dict[str, Any] = {"role": "assistant", "tool_calls": formatted_tcs}
                if content:
                    msg["content"] = content
                else:
                    msg["content"] = None
                messages.append(msg)
            else:
                messages.append({"role": "assistant", "content": content or ""})
        elif stype == "GENERIC":
            cid = step.get("paired_call_id")
            if cid and cid in emitted_call_ids:
                if cid in pending_tool_ids:
                    pending_tool_ids.remove(cid)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": cid,
                        "content": content or "[empty tool output]",
                    }
                )
            elif content:
                flush_missing_tool_results()
                messages.append({"role": "user", "content": f"[System/Tool Output]\n{content}"})
        elif stype == "ERROR_MESSAGE":
            err = truncate_text(str(step.get("error") or content), max_chars_per_msg)
            if TRANSIENT_API_ERROR_RE.search(err):
                continue
            flush_missing_tool_results()
            messages.append({"role": "user", "content": f"[System Error Event]\n{err}"})

    flush_missing_tool_results()
    return messages


def format_steps_as_transcript_text(
    step_dicts: Sequence[Dict[str, Any]],
    max_chars_per_step: int = 1200,
) -> str:
    """Render sliced steps cleanly as human/judge-readable chronological text."""
    lines: List[str] = []
    for s in step_dicts:
        idx = s.get("step_index")
        stype = s.get("type")
        if stype == "USER_INPUT":
            lines.append(f"[Step {idx} | USER]\n{truncate_text(str(s.get('content', '')), max_chars_per_step)}")
        elif stype == "PLANNER_RESPONSE":
            parts: List[str] = []
            if s.get("content"):
                parts.append(truncate_text(str(s["content"]), max_chars_per_step))
            for tc in s.get("tool_calls", []) or []:
                args_str = truncate_text(json.dumps(tc.get("args", {}), ensure_ascii=False), 500)
                parts.append(f"-> CALL {tc['name']}({args_str})")
            lines.append(f"[Step {idx} | ASSISTANT]\n" + "\n".join(parts))
        elif stype == "GENERIC":
            tool_label = s.get("paired_tool_name") or "tool"
            status = f" exit_code={s['exit_code']}" if s.get("exit_code") is not None else ""
            flag = " [FAILED]" if s.get("failed") else ""
            lines.append(
                f"[Step {idx} | TOOL_RESULT:{tool_label}{status}{flag}]\n"
                f"{truncate_text(str(s.get('content', '')), max_chars_per_step)}"
            )
        elif stype == "ERROR_MESSAGE":
            lines.append(f"[Step {idx} | SYSTEM_ERROR]\n{truncate_text(str(s.get('error') or s.get('content', '')), 600)}")
    return "\n\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Inspect a local Antigravity transcript.")
    parser.add_argument("trace", help="Path to transcript_full.jsonl, transcript.jsonl, or directory.")
    args = parser.parse_args()

    files = discover_trace_files(Path(args.trace))
    for tf in files:
        parsed = load_trace(tf)
        counts: Dict[str, int] = {}
        for st in parsed:
            key = st.decision_type or st.raw_type
            counts[key] = counts.get(key, 0) + 1
        print(json.dumps({"file": str(tf), "total_steps": len(parsed), "breakdown": counts}, ensure_ascii=False))
