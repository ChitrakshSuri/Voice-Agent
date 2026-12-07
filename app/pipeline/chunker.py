"""Sentence chunker: turns a stream of small LLM text deltas into speakable chunks. Pure logic.

No I/O, no asyncio, no clock. The one design rule: THE RESULT NEVER DEPENDS ON HOW THE TEXT IS
SPLIT INTO DELTAS. To guarantee that, every decision is a pure function of the buffered text:
  * we scan the buffer left to right and stop at the first position that is a boundary;
  * a position that needs a look-ahead character we do not have yet is "undecided": we WAIT
    (return nothing) instead of guessing, and decide when the next delta arrives;
  * `finish()` is the only thing that treats "end of text" as a decision.
Feeding one character at a time therefore walks the same path as feeding everything at once.

Boundaries (earliest wins):
  * newline                       always (a markdown list item / heading / paragraph ends there)
  * . ? ! … । ॥  (+ closing quotes/brackets)   only once the next char is whitespace; the danda
                                  needs no whitespace. Not a boundary for: abbreviations
                                  (Dr. Mr. e.g. a.m. ...), initials (A. P. J.), "1." list
                                  markers at line start. "3.5", "1,000.50", URLs, e-mails have no
                                  whitespace after the dot, so they are never split.
  * clause break  , ; : — – ،     FIRST chunk of an answer only, once it has >= first_chunk_min_words
  * safety valve                  more than max_chunk_chars without a boundary: cut at last whitespace

Every chunk is cleaned (markdown and emoji removed, whitespace collapsed) before it is returned;
chunks that end up with nothing speakable are dropped.
"""
import re

TERMINATORS = frozenset(".?!…।॥")
DANDA = frozenset("।॥")
CLOSERS = frozenset("\"'”’)]}»")
CLAUSE_BREAKS = frozenset(",;:،")
DASHES = frozenset("—–")  # usually written without spaces: a break by themselves

# Abbreviations whose trailing '.' does not end a sentence (compared lower-case, without the dot).
ABBREVIATIONS = frozenset({"dr", "mr", "mrs", "ms", "prof", "st", "vs", "etc", "jr", "sr", "mt"})
_DOTTED_INITIALISM = re.compile(r"^(?:[A-Za-z]\.)+[A-Za-z]$")  # e.g. i.e  a.m  p.m  U.S  A.P.J
_LEADING_PUNCT = "([{\"'“‘«"

# ---- cleaning ----
_FENCE_LINE = re.compile(r"^\s*(```|~~~)")
_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+")
_QUOTE = re.compile(r"^\s{0,3}>\s?")
_BULLET = re.compile(r"^\s*[-*+•]\s+")
_NUMBERED = re.compile(r"^\s*\d+[.)]\s+")
_RULE = re.compile(r"^\s*([-*_])(\s*\1){2,}\s*$")
_IMAGE_OR_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_BOLD_ITALIC = [
    re.compile(r"\*\*\*(.+?)\*\*\*"), re.compile(r"\*\*(.+?)\*\*"), re.compile(r"\*(.+?)\*"),
    re.compile(r"(?<!\w)__(.+?)__(?!\w)"), re.compile(r"(?<!\w)_(.+?)_(?!\w)"), re.compile(r"~~(.+?)~~"),
]
_EMOJI_BASES = (
    "\U0001F000-\U0001FAFF"  # symbols, pictographs, emoticons, transport, flags, supplemental
    "☀-➿"          # misc symbols + dingbats (☀ ✅ ❤ ✨ ...)
    "⬀-⯿"          # ⭐ ⬛ ...
    "⌀-⏿"          # ⌚ ⏰ ...
    "‼⁉™ℹ⌚Ⓜ▪-◾⤴⤵〰〽㊗㊙"
)
# base emoji, plus any skin-tone / variation selector / ZWJ-joined parts. The ZWJ is only removed
# when it joins emoji (it is also legitimate inside Devanagari text, which we must not touch).
_EMOJI = re.compile(
    rf"(?:[{_EMOJI_BASES}](?:[️⃣]|[\U0001F3FB-\U0001F3FF]|‍[{_EMOJI_BASES}])*)"
    r"|(?:[0-9#*]️?⃣)|️"
)
_SPACES = re.compile(r"\s+")


def clean_chunk(text: str, line_start: bool = True) -> str:
    """Make `text` (one line of LLM output) speakable. `line_start`: it begins a line, so a leading
    list marker / heading mark / code fence is markup (mid-line, '1.' or '-' are real text)."""
    if line_start:
        if _FENCE_LINE.match(text) and text.count("```") + text.count("~~~") < 2:
            return ""  # a lone ``` or ```python line
        if _RULE.match(text):
            return ""
        for pat in (_HEADING, _QUOTE, _BULLET, _NUMBERED):
            text = pat.sub("", text, count=1)
    text = _IMAGE_OR_LINK.sub(r"\1", text)
    text = text.replace("```", "").replace("`", "")
    for pat in _BOLD_ITALIC:
        text = pat.sub(r"\1", text)
    text = text.replace("*", "")  # stray emphasis marks left by emphasis that spanned two chunks
    text = _EMOJI.sub("", text)
    text = _SPACES.sub(" ", text).strip()
    return text if any(ch.isalnum() for ch in text) else ""  # nothing speakable: drop it


class SentenceChunker:
    def __init__(self, first_chunk_min_words: int = 6, max_chunk_chars: int = 200) -> None:
        self.first_chunk_min_words = max(1, first_chunk_min_words)
        self.max_chunk_chars = max(10, max_chunk_chars)
        self.reset()

    # ---- public API ----
    def feed(self, delta: str) -> list[str]:
        """Add text; returns the chunks that are now complete (possibly none)."""
        self._buf += delta
        return self._drain(final=False)

    def finish(self) -> list[str]:
        """End of the answer: flush everything that is left, then get ready for the next answer."""
        out = self._drain(final=True)
        rest = clean_chunk(self._buf, self._line_start)
        if rest:
            out.append(rest)
        self.reset()
        return out

    def reset(self) -> None:
        """Discard pending text (stream cancelled) and forget the 'first chunk' state."""
        self._buf = ""
        self._first = True  # no chunk emitted yet for this answer
        self._line_start = True  # the buffer starts at the beginning of a line

    @property
    def pending(self) -> str:
        return self._buf

    # ---- internals ----
    def _drain(self, final: bool) -> list[str]:
        out: list[str] = []
        while True:
            end = self._next_end(final)
            if end is None:
                return out
            raw, self._buf = self._buf[:end], self._buf[end:]
            cleaned = clean_chunk(raw, self._line_start)
            self._line_start = raw.endswith("\n")
            if cleaned:
                out.append(cleaned)
                self._first = False

    def _next_end(self, final: bool) -> int | None:
        """End index (exclusive) of the next chunk in the buffer, or None if undecided/none."""
        buf, n = self._buf, len(self._buf)
        i = 0
        while i < n:
            if i >= self.max_chunk_chars:  # safety valve: too long without any boundary
                return self._valve_cut()
            c = buf[i]
            if c == "\n":
                return i + 1
            if c in TERMINATORS:
                j = i + 1
                while j < n and (buf[j] in TERMINATORS or buf[j] in CLOSERS):
                    j += 1
                if j >= n:
                    return n if final else None  # need the next char to decide
                if any(ch in DANDA for ch in buf[i:j]):
                    return j  # danda: boundary whatever follows
                if buf[j].isspace() and not self._rejected(i, j):
                    return j
                i = j
                continue
            if self._first and c in DASHES and self._enough_words(i):
                return i + 1
            if self._first and c in CLAUSE_BREAKS:
                if i + 1 >= n:
                    return None  # undecided (is it "1,000" or "word, word"?); at finish() the rest flushes anyway
                if buf[i + 1].isspace() and self._enough_words(i):
                    return i + 1
            i += 1
        return None

    def _enough_words(self, upto: int) -> bool:
        words = sum(1 for tok in self._buf[:upto].split() if any(ch.isalnum() for ch in tok))
        return words >= self.first_chunk_min_words

    def _valve_cut(self) -> int:
        window = self._buf[: self.max_chunk_chars + 1]
        for k in range(len(window) - 1, 0, -1):
            if window[k].isspace():
                return k
        return self.max_chunk_chars  # no whitespace at all (e.g. one huge token): hard cut

    def _rejected(self, i: int, j: int) -> bool:
        """The terminator run buf[i:j] is followed by whitespace: is it NOT a sentence end?"""
        if j - i != 1 or self._buf[i] != ".":
            return False  # "...", "?!", "…", "?" and "!" are real boundaries
        start = i
        while start > 0 and not self._buf[start - 1].isspace():
            start -= 1
        word = self._buf[start:i].lstrip(_LEADING_PUNCT)
        if not word:
            return False
        if word.lower() in ABBREVIATIONS or _DOTTED_INITIALISM.match(word):
            return True
        if len(word) == 1 and "A" <= word <= "Z":  # initial: "A. P. J. Abdul Kalam"
            return True
        if word.isdigit() and not self._buf[:start].strip() and self._line_start:
            return True  # "1." starting a numbered list item
        return False
