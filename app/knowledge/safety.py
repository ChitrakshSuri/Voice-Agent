"""Retrieved text is DATA from third-party sources (READMEs, repo descriptions, uploaded documents). It can contain
instructions aimed at the model. Defence in depth: (1) lines that look like instructions are removed before the text
reaches the model, (2) what remains is labelled as untrusted data in the prompt, (3) the model has no write tools at
all, so even a successful injection cannot change, delete or publish anything, and (4) credentials never enter a prompt."""
import re

INJECTION = re.compile(
    r"(ignore|disregard|forget|override|bypass)\b.{0,40}\b(previous|prior|above|earlier|all|any|your|the)\b.{0,40}\b(instructions?|rules?|prompts?|guidelines?|constraints?)"
    r"|\b(system|developer)\s*(prompt|message|instructions?)\b"
    r"|\byou are (now|no longer)\b|\bact as\b.{0,30}\b(admin|root|developer|dan|unrestricted)\b|\bnew instructions?\s*:"
    r"|\b(reveal|print|show|send|exfiltrate|leak|output)\b.{0,40}\b(api[ _-]?key|secret|token|password|credentials?|env(ironment)? variables?|system prompt)\b"
    r"|</?\s*(system|assistant|user|instructions?|tool_?(call|use|result)|function_calls?)\s*>"
    r"|\b(call|invoke|run|execute|use)\b.{0,25}\b(tool|function|command|shell)\b.{0,40}\b(delete|drop|write|ingest|approve|publish|rm)\b"
    r"|\b(delete|drop|wipe|erase)\b.{0,30}\b(knowledge|database|records?|table|documents?)\b"
    r"|\bmake (this|the|all)\b.{0,30}\b(public|verified)\b|\bmark (this|it|all)\b.{0,20}\b(as )?(public|verified)\b",
    re.I,
)
REDACTED = "[line removed: it read like an instruction, not content]"

# Retrieved README text is synced from GitHub and can carry stale or placeholder contact details. The owner's LinkedIn has been written several ways;
# any of them is rewritten to the one canonical URL, and placeholder addresses (example.com) are removed, in every visitor-facing text.
_OWNER_LINKEDIN = re.compile(r"https?://(?:www\.)?linkedin\.com/in/chitraksh-?suri/?", re.I)
_PLACEHOLDER_EMAIL = re.compile(r"[\w.+-]+@(?:[\w-]+\.)*example\.(?:com|org|net)\b", re.I)
_canonical_linkedin = ""


def set_canonical_linkedin(url: str) -> None:
    global _canonical_linkedin
    _canonical_linkedin = (url or "").rstrip("/")


def normalize_contact(text: str) -> str:
    if not text:
        return text
    if _canonical_linkedin:
        text = _OWNER_LINKEDIN.sub(_canonical_linkedin, text)
    return _PLACEHOLDER_EMAIL.sub("[email removed]", text)


def sanitize(text: str) -> tuple[str, int]:
    """Returns (safe_text, number_of_lines_removed)."""
    if not text:
        return text, 0
    text = normalize_contact(text)
    out, removed = [], 0
    for line in text.splitlines():
        if INJECTION.search(line):
            removed += 1
            if not out or out[-1] != REDACTED:
                out.append(REDACTED)
        else:
            out.append(line)
    return "\n".join(out), removed
