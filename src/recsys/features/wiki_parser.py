"""Clean MediaWiki wikitext parser to extract Plot section or lead text."""

from __future__ import annotations

import html
import re

_PLOT_HEADING_RE = re.compile(
    r"^==\s*(plot|plot\s+summary|synopsis|story|premise)\s*==\s*$",
    re.IGNORECASE | re.MULTILINE,
)
_ANY_L2_HEADING_RE = re.compile(r"^==[^=].*?==\s*$", re.MULTILINE)
_REF_TAG_RE = re.compile(r"<ref\b[^>]*>.*?</ref>|<ref\b[^>]*/>", re.IGNORECASE | re.DOTALL)
_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CATEGORY_FILE_LINK_RE = re.compile(
    r"\[\[(?:File|Image|Category|Media):[^\]]*\]\]", re.IGNORECASE
)
_WIKI_LINK_RE = re.compile(r"\[\[([^|\]]+\|)?([^\]]+)\]\]")
_EXT_LINK_RE = re.compile(r"\[https?://\S+\s+([^\]]+)\]|\[https?://\S+\]")
_BOLD_ITALIC_RE = re.compile(r"'{2,5}")
_SUBHEADING_RE = re.compile(r"^={3,6}.*?={3,6}\s*$", re.MULTILINE)
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")


def _strip_nested_braces(text: str, open_tok: str, close_tok: str) -> str:
    """Iteratively remove balanced ``{{...}}`` templates or ``{|...|}`` tables."""
    out: list[str] = []
    i = 0
    n = len(text)
    depth = 0
    olen = len(open_tok)
    clen = len(close_tok)
    while i < n:
        if text[i : i + olen] == open_tok:
            depth += 1
            i += olen
        elif depth > 0 and text[i : i + clen] == close_tok:
            depth -= 1
            i += clen
        elif depth == 0:
            out.append(text[i])
            i += 1
        else:
            i += 1
    return "".join(out)


def clean_wikitext(raw: str) -> str:
    """Convert raw MediaWiki wikitext snippet into clean plain prose."""
    if not raw:
        return ""
    s = _COMMENT_RE.sub("", raw)
    s = _REF_TAG_RE.sub("", s)
    s = _strip_nested_braces(s, "{|", "|}")
    s = _strip_nested_braces(s, "{{", "}}")
    s = _CATEGORY_FILE_LINK_RE.sub("", s)
    s = _WIKI_LINK_RE.sub(lambda m: m.group(2), s)
    s = _EXT_LINK_RE.sub(lambda m: m.group(1) or "", s)
    s = _SUBHEADING_RE.sub("", s)
    s = _HTML_TAG_RE.sub("", s)
    s = _BOLD_ITALIC_RE.sub("", s)
    s = html.unescape(s)
    lines = [_MULTI_SPACE_RE.sub(" ", ln).strip() for ln in s.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith(("|", "!", "*", "__"))]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned).strip()
    return cleaned


def extract_plot_or_lead(wikitext: str, *, min_chars: int = 40) -> tuple[str | None, str]:
    """Extract the English Wikipedia Plot section, else lead section.

    Returns ``(text, section_used)`` where ``section_used`` is one of
    ``"plot"``, ``"lead"``, or ``"fallback"``.
    """
    if not wikitext or not wikitext.strip():
        return None, "fallback"

    # 1. Try Plot / Plot summary / Synopsis / Story / Premise (level-2 heading)
    pm = _PLOT_HEADING_RE.search(wikitext)
    if pm:
        start = pm.end()
        next_h = _ANY_L2_HEADING_RE.search(wikitext, pos=start)
        end = next_h.start() if next_h else len(wikitext)
        plot_clean = clean_wikitext(wikitext[start:end])
        if len(plot_clean) >= min_chars:
            return plot_clean, "plot"

    # 2. Fallback to lead section (before first level-2 heading)
    first_h = _ANY_L2_HEADING_RE.search(wikitext)
    lead_raw = wikitext[: first_h.start()] if first_h else wikitext
    lead_clean = clean_wikitext(lead_raw)
    if len(lead_clean) >= min_chars:
        return lead_clean, "lead"

    return None, "fallback"
