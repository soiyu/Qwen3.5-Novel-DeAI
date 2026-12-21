"""Clean-Chunk paragraph splitter for Chinese webnovel chapters.

Why Clean-Chunk?
When rewriting long chapters (2,000-5,000+ chars) with a 4B model:
1. Feeding the whole chapter at once causes tail degradation (the model gets lazy
   and copies original sentences verbatim in the second half).
2. Prepending previous-chunk tail text as context inside the `user` message triggers
   seam repetition in 4B models.
Clean-Chunk groups complete natural paragraphs into 280-350 CJK-char chunks while
preserving exact paragraph separators and blank-line spacing upon reassembly.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?…”』】])")


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    separator_after: str
    char_count: int


def count_non_ws(text: str) -> int:
    return sum(1 for ch in text if not ch.isspace())


def _split_oversized_paragraph(para: str, max_chars: int) -> List[str]:
    """Split an unusually long single paragraph cleanly on Chinese sentence boundaries."""
    if count_non_ws(para) <= max_chars:
        return [para]

    sentences = [s for s in _SENTENCE_SPLIT_RE.split(para) if s]
    parts: List[str] = []
    buf = ""
    for sent in sentences:
        if buf and count_non_ws(buf + sent) > max_chars:
            parts.append(buf)
            buf = sent
        else:
            buf += sent
    if buf:
        parts.append(buf)
    return parts or [para]


def split_clean_chunks(
    text: str,
    target_chars: int = 320,
    max_chars: int = 380,
    min_tail_chars: int = 90,
) -> List[Chunk]:
    """Split a Chinese webnovel chapter into Clean-Chunk blocks without context leakage.

    Args:
        text: Raw chapter text (LF or CRLF).
        target_chars: Preferred non-whitespace character count per chunk (default 320).
        max_chars: Hard ceiling before flushing current chunk (default 380).
        min_tail_chars: Merge tiny trailing chunk into the previous one when safe.

    Returns:
        List of Chunk objects preserving original paragraph separators for exact reassembly.
    """
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not normalized.strip():
        return []

    # Tokenize into alternating (paragraph, separator) pairs so blank lines survive intact.
    tokens = re.split(r"(\n+)", normalized)
    paras: List[tuple[str, str]] = []
    i = 0
    while i < len(tokens):
        para = tokens[i]
        sep = tokens[i + 1] if i + 1 < len(tokens) else ""
        if para.strip():
            sub_parts = _split_oversized_paragraph(para, max_chars=max_chars)
            for idx, sub in enumerate(sub_parts):
                sub_sep = sep if idx == len(sub_parts) - 1 else ""
                paras.append((sub, sub_sep))
        i += 2

    grouped: List[tuple[List[tuple[str, str]], int]] = []
    cur_items: List[tuple[str, str]] = []
    cur_len = 0

    for para, sep in paras:
        plen = count_non_ws(para)
        if cur_items and (cur_len + plen > max_chars or (cur_len >= target_chars and cur_len + plen > target_chars + 35)):
            grouped.append((cur_items, cur_len))
            cur_items = [(para, sep)]
            cur_len = plen
        else:
            cur_items.append((para, sep))
            cur_len += plen

    if cur_items:
        if grouped and cur_len < min_tail_chars and grouped[-1][1] + cur_len <= max_chars + 80:
            prev_items, prev_len = grouped[-1]
            grouped[-1] = (prev_items + cur_items, prev_len + cur_len)
        else:
            grouped.append((cur_items, cur_len))

    chunks: List[Chunk] = []
    for idx, (items, clen) in enumerate(grouped, start=1):
        # Join internal items with their separators; keep final item's separator for reassembly.
        pieces: List[str] = []
        for j, (p_text, p_sep) in enumerate(items):
            pieces.append(p_text)
            if j < len(items) - 1:
                pieces.append(p_sep)
        sep_after = items[-1][1] if idx < len(grouped) else ""
        chunks.append(
            Chunk(
                index=idx,
                text="".join(pieces),
                separator_after=sep_after,
                char_count=clen,
            )
        )
    return chunks


def join_chunks(chunks: List[Chunk], rewritten_texts: List[str]) -> str:
    """Reassemble rewritten chunk texts with original paragraph separators."""
    if len(chunks) != len(rewritten_texts):
        raise ValueError("chunks and rewritten_texts must have the same length")
    out: List[str] = []
    for chunk, body in zip(chunks, rewritten_texts):
        out.append(body.strip("\n"))
        if chunk.separator_after:
            out.append(chunk.separator_after)
    return "".join(out)
