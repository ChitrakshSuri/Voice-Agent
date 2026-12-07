"""Loading prompt files (kept out of code so they can become per-tenant config later)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_system_prompt(path: str) -> str:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    text = p.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"system prompt file is empty: {p}")
    return text
