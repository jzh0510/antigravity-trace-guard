# Antigravity Local Transcript Schema

Antigravity writes two JSONL transcript files per conversation under:
```text
<appDataDir>/brain/<conversation-id>/.system_generated/logs/
├── transcript.jsonl        # Compact (long content truncated; tool_calls args may be JSON-encoded strings)
└── transcript_full.jsonl   # Full untruncated content and clean parsed tool_calls args (PREFERRED)
```

On macOS, `<appDataDir>` is typically `/Users/<user>/.gemini/antigravity`.

## Record Types Observed

Each line is a JSON object with `step_index` (int), `source`, `type`, `status`, and `created_at`:

| `type` | `source` | Meaning | Notable fields |
| :--- | :--- | :--- | :--- |
| `USER_INPUT` | `USER_EXPLICIT` (or system/subagent) | User message | `content` (wraps `<USER_REQUEST>...</USER_REQUEST>`, `<ADDITIONAL_METADATA>`, `<USER_SETTINGS_CHANGE>`) |
| `PLANNER_RESPONSE` | `MODEL` | Model decision turn | `model`, `content` (reply text), `thinking` (reasoning summary), `tool_calls` (list of `{name, args}`), `input_tokens`, `output_tokens`, `cache_read_tokens` |
| `GENERIC` | `MODEL` | Tool execution output | `content` (prefixed with `Created At: ... / Completed At: ...`), optional `exit_code` (int, for `run_command`), optional `error`, optional `media`, optional `truncated_fields` |
| `ERROR_MESSAGE` | `SYSTEM` | Transient API / runtime error | `error` (str), `error_code` (int) |

## Tool-Call to Tool-Result Pairing Rule

When a `PLANNER_RESPONSE` at step `s` emits `N` items in `tool_calls`:
- The immediately following `N` `GENERIC` records correspond positionally (`0 .. N-1`) to those `tool_calls`.
- `scripts/trace_parser.py` assigns deterministic synthetic IDs (`call_{step_index}_{i}`) to pair each tool call with its matching `GENERIC` tool result when converting into native OpenAI / Gemini / Anthropic message arrays.

## Compact vs Full Transcript Quirks Handled by `trace_parser.py`

1. **String-quoted args in compact `transcript.jsonl`**:
   - Compact `transcript.jsonl` often stores string argument values with extra literal quotes, e.g. `{"Path": "\"/path/to/file\""}`.
   - `transcript_full.jsonl` stores clean values, e.g. `{"Path": "/path/to/file"}`.
   - `trace_parser.py` automatically prefers `transcript_full.jsonl` when given a directory (or sibling path) and unwraps JSON-quoted arg strings safely when reading compact `transcript.jsonl`.
2. **Metadata tag stripping**:
   - `USER_INPUT.content` includes `<ADDITIONAL_METADATA>` and `<USER_SETTINGS_CHANGE>`. `trace_parser.py` extracts `<USER_REQUEST>` cleanly for prompts/audits while retaining raw text in metadata if needed.
3. **Cross-conversation sandbox note**:
   - Inside Antigravity's default terminal sandbox, commands can read the **current** conversation's directory under `<appDataDir>/brain/<conversation-id>`, while listing sibling conversations in `<appDataDir>/brain/` raises `Operation not permitted`.
   - To batch-mine multiple historical conversations, either approve running `retrieve_and_slice.py` outside the sandbox or copy the target `transcript_full.jsonl` files into your project directory.
