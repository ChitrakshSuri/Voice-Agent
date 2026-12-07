"""Per-session conversation history with a token-budget trim policy. Pure logic.

The system prompt is NOT stored here: it is sent separately on every request, so it is always
kept. Only user/assistant turns live here; when they exceed the budget the OLDEST are dropped.
"""

# Calibrated with Anthropic's count_tokens on claude-haiku-5-5: English ~4.3 chars/token, romanized
# Hinglish ~1.9, Devanagari ~1.6 per char. We err high (trim a bit early) rather than overflow.
ASCII_CHARS_PER_TOKEN = 2.5
OTHER_CHARS_PER_TOKEN = 1.2
MESSAGE_OVERHEAD_TOKENS = 4


def estimate_tokens(text: str) -> int:
    """Cheap offline estimate (an API call per turn would add latency). Deliberately a bit high."""
    ascii_chars = sum(1 for c in text if ord(c) < 128)
    other_chars = len(text) - ascii_chars
    return int(ascii_chars / ASCII_CHARS_PER_TOKEN + other_chars / OTHER_CHARS_PER_TOKEN) + MESSAGE_OVERHEAD_TOKENS


class Conversation:
    def __init__(self, token_budget: int = 3000) -> None:
        self.token_budget = token_budget
        self.messages: list[dict] = []
        self.dropped = 0  # messages trimmed over the session (for logging)

    def add_user(self, text: str) -> None:
        self.messages.append({"role": "user", "content": text})

    def add_assistant(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})

    def discard_last_user(self) -> str | None:
        """Remove the newest message if it is a user message (its answer was cancelled)."""
        if self.messages and self.messages[-1]["role"] == "user":
            return self.messages.pop()["content"]
        return None

    def tokens(self) -> int:
        return sum(estimate_tokens(m["content"]) for m in self.messages)

    def trim(self) -> int:
        """Drop the oldest messages until under budget. Always keeps the newest message, and the
        history always starts with a user message (the API requires it). Returns messages dropped."""
        dropped = 0
        while len(self.messages) > 1 and self.tokens() > self.token_budget:
            self.messages.pop(0)
            dropped += 1
        while len(self.messages) > 1 and self.messages[0]["role"] != "user":
            self.messages.pop(0)
            dropped += 1
        self.dropped += dropped
        return dropped

    def for_request(self) -> list[dict]:
        """Trim, then return a copy of the messages to send."""
        self.trim()
        return [dict(m) for m in self.messages]
