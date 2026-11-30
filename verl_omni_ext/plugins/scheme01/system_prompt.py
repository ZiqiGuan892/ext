"""Load the frozen reference duplex system prompt."""
from __future__ import annotations

from pathlib import Path

DEFAULT_SYSTEM_PROMPT = Path(__file__).with_name("system_prompt.txt")


def load_system_prompt(path: str | Path | None = None) -> str:
    target = Path(path) if path else DEFAULT_SYSTEM_PROMPT
    if not target.is_file():
        raise FileNotFoundError(f"scheme01 system prompt not found: {target}")
    # The tokenizer sees the frozen bytes, including any CRLF or trailing newline.
    text = target.read_bytes().decode("utf-8")
    if not text.strip():
        raise ValueError(f"scheme01 system prompt is empty: {target}")
    return text
