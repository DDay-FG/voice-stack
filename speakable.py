#!/usr/bin/env python3
"""
speakable.py — turn raw agent output into clean, spoken prose.

Requirement #2: Hermes / Claude Code answers frequently contain markdown,
code, tables, tool-call / status lines and emoji that must NOT be read aloud.
`to_speech()` strips all of that and returns only the dialectical prose.

    >>> to_speech("## Done\n\nInstalled `sox` ✅.\n```bash\nbrew install x\n```\nThat worked.")
    'Done. Installed sox. That worked.'

The blocks marked `TUNE:` are yours to adjust — they decide what is silenced.
"""
import re

# ─── TUNE: whole lines that are pure status / structure noise → dropped ───────
STATUS_LINE_RE = [re.compile(p, re.I) for p in [
    r'^\s*[-=*_~]{3,}\s*$',                       # --- === *** horizontal rules
    r'^\s*\|.*\|\s*$',                            # | markdown | table | rows |
    r'^\s*\d+\s*/\s*\d+\b',                       # 12/56 progress counters
    r'^\s*\$\s+\S',                               # "$ shell command" lines
    r'^\s*(?:PASS|FAIL|SKIP|OK|DONE|TODO|FIXME|NOTE|WARNING|ERROR)\b.*$',
    r'^\s*(?:running|installing|fetching|downloading|building|compiling|cloning|verifying)\b.*$',
    r'^\s*[│├└─┌┐┘╰╯▶▷✔✖✅❌⚠️🔧🚀📦🍺•·>]+',     # box-drawing / status-emoji leaders
]]

# ─── TUNE: fragments removed wherever they appear ─────────────────────────────
FENCED_CODE_RE = re.compile(r'```[\s\S]*?```')               # ```code blocks``` → gone
INLINE_CODE_RE = re.compile(r'`([^`]*)`')                    # `code` → keep inner words
MD_LINK_RE     = re.compile(r'\[([^\]]+)\]\([^)]+\)')        # [text](url) → text
URL_RE         = re.compile(r'https?://\S+')                 # bare URL → gone
PATH_RE        = re.compile(r'(?:\S*/){2,}\S+\.\w{1,6}\b')   # a/b/c.py file paths → gone
MD_MARKER_RE   = re.compile(r'^\s*(?:#{1,6}\s+|[-*+]\s+|\d+\.\s+|>\s+)', re.M)  # heading/bullet markers
EMPHASIS_RE    = re.compile(r'\*{1,3}([^*\n]+?)\*{1,3}')     # **bold**/*italic* → inner (asterisks only; underscores are identifiers)
THINK_RE       = re.compile(r'<think[\s>][\s\S]*?</think>', re.I)

# ─── TUNE: don't monologue — cap how many sentences get spoken ────────────────
MAX_SENTENCES = 8

_EMOJI_RE = re.compile(
    "[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF"
    "\U00002190-\U000021FF\U00002B00-\U00002BFF️‍]", flags=re.UNICODE)

# leading markdown markers, stripped only to *probe* a line for status-ness
_LEADING_MARKER = re.compile(r'^\s*(?:#{1,6}\s+|[-*+]\s+|\d+\.\s+|>\s+)+')


def _drop_status_lines(text: str) -> str:
    out = []
    for line in text.splitlines():
        probe = _LEADING_MARKER.sub("", line)        # ignore bullet/heading when matching
        if any(r.search(probe) for r in STATUS_LINE_RE):
            continue
        out.append(line)
    return "\n".join(out)


def to_speech(text: str, max_sentences: int | None = None) -> str:
    if not text:
        return ""
    t = THINK_RE.sub(" ", text)
    t = FENCED_CODE_RE.sub(" ", t)        # remove code blocks before line analysis
    t = _drop_status_lines(t)
    t = MD_LINK_RE.sub(r"\1", t)          # [label](url) → label
    t = INLINE_CODE_RE.sub(r"\1", t)      # URLs/paths handled at sentence level below
    t = MD_MARKER_RE.sub("", t)           # strip heading/bullet markers (keep their text)
    t = EMPHASIS_RE.sub(r"\1", t)
    t = _EMOJI_RE.sub("", t)
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\s*\n\s*", ". ", t.strip())   # line breaks → sentence breaks
    t = re.sub(r"(?:\.\s*){2,}", ". ", t)      # collapse runs of periods
    t = re.sub(r"\s{2,}", " ", t).strip()
    if not t:
        return ""
    parts = re.split(r'(?<=[.!?])\s+', t)

    def _dialectical(p: str) -> bool:
        if URL_RE.search(p) or PATH_RE.search(p):   # link/path references → not spoken
            return False
        return len(re.findall(r"[A-Za-z]{2,}", p)) >= 2   # drop "See.", "done." fragments

    parts = [p for p in parts if _dialectical(p)] or parts
    cap = MAX_SENTENCES if max_sentences is None else max_sentences
    if cap and cap > 0 and len(parts) > cap:
        parts = parts[:cap]
    return " ".join(parts).strip()


if __name__ == "__main__":
    import sys
    print(to_speech(sys.stdin.read()))
