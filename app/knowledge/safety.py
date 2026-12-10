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


def sanitize(text: str) -> tuple[str, int]:
    """Returns (safe_text, number_of_lines_removed)."""
    if not text:
        return text, 0
    out, removed = [], 0
    for line in text.splitlines():
        if INJECTION.search(line):
            removed += 1
            if not out or out[-1] != REDACTED:
                out.append(REDACTED)
        else:
            out.append(line)
    return "\n".join(out), removed
