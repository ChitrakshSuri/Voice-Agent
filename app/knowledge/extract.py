"""Text extraction (Markdown, text, PDF), simple front matter, chunking and a secret guard."""
import io
import re
from dataclasses import dataclass, field

FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
SECRET = re.compile(
    r"(-----BEGIN [A-Z ]*PRIVATE KEY-----|\bsk-[A-Za-z0-9_\-]{16,}|\bAKIA[0-9A-Z]{16}\b|\bghp_[A-Za-z0-9]{20,}"
    r"|\b(?:api[_-]?key|secret|password|passwd|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-/+]{12,})", re.I)


def looks_secret(text: str) -> bool:
    return bool(SECRET.search(text))


def parse_front_matter(raw: str) -> tuple[dict[str, str], str]:
    """`---\\nkey: value\\n---` at the top: title, kind, visibility, verification, project, source. No YAML dependency."""
    m = FRONT.match(raw)
    if not m:
        return {}, raw
    meta = {}
    for line in m.group(1).splitlines():
        if ":" in line and not line.lstrip().startswith("#"):
            k, v = line.split(":", 1)
            meta[k.strip().lower()] = v.strip().strip("'\"")
    return meta, raw[m.end():]


def extract_text(data: bytes, filename: str) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader  # only needed for PDFs
        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join((p.extract_text() or "").strip() for p in reader.pages).strip()
    return decode_text(data)


def decode_text(data: bytes) -> str:
    """Bytes to text. Windows editors save UTF-16 (BOM ff fe / fe ff) and UTF-8 with a BOM: decode those properly, and never let a
    NUL byte through (PostgreSQL text cannot hold it and the document would be refused)."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", errors="replace")
    else:
        text = data.decode("utf-8-sig", errors="replace")
    return text.replace("\x00", "")


@dataclass
class Chunk:
    ordinal: int
    content: str
    heading: str | None = None


def chunk_text(text: str, max_chars: int = 900, overlap: int = 120) -> list[Chunk]:
    """Split on Markdown headings, then paragraphs, packing to ~max_chars; a long paragraph is split on sentences
    with a small overlap. Each chunk remembers the heading it sits under so the source is meaningful."""
    sections: list[tuple[str | None, str]] = []
    heading, buf = None, []
    for line in text.splitlines():
        m = re.match(r"^#{1,4}\s+(.*)", line)
        if m:
            if "".join(buf).strip():
                sections.append((heading, "\n".join(buf)))
            heading, buf = m.group(1).strip(), []
        else:
            buf.append(line)
    if "".join(buf).strip():
        sections.append((heading, "\n".join(buf)))

    chunks: list[Chunk] = []
    for head, body in sections:
        cur = ""
        for para in [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]:
            pieces = [para] if len(para) <= max_chars else _split_long(para, max_chars, overlap)
            for piece in pieces:
                if cur and len(cur) + len(piece) + 2 > max_chars:
                    chunks.append(Chunk(len(chunks), cur, head))
                    cur = ""
                cur = f"{cur}\n\n{piece}" if cur else piece
        if cur:
            chunks.append(Chunk(len(chunks), cur, head))
    return chunks


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    out, cur = [], ""
    for s in sentences:
        while len(s) > max_chars:  # a single enormous "sentence": hard split
            out.append((cur + " " + s[:max_chars]).strip() if cur else s[:max_chars])
            cur, s = "", s[max_chars - overlap:]
        if cur and len(cur) + len(s) + 1 > max_chars:
            out.append(cur)
            cur = cur[-overlap:] + " " + s if overlap else s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        out.append(cur)
    return out
