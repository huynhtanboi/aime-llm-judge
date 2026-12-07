"""Text helpers shared by the ZMA judge validators (import-free of runtime to avoid cycles).

Kimi writes LaTeX inside JSON strings without escaping the backslashes. json.loads then either fails (`\\sqrt`, `\\cdot`:
invalid escapes) or silently eats a letter (`\\frac` -> form feed + "rac", `\\theta` -> tab + "heta", `\\right` -> CR +
"ight", `\\neq` -> newline + "eq", `\\binom` -> backspace + "inom"). Both break the exact-quote checks the experiments
rely on (12/6: 96% of exp01 verdicts unparseable). `repair_json_escapes` fixes the raw text BEFORE decoding, using the
solver's own text as the oracle for the ambiguous escapes: `\\n` followed by letters is a LaTeX command if that command
occurs in the source, otherwise a newline.
"""
import re

_LATEX_WORD = re.compile(r"[A-Za-z]+")
_HEX4 = re.compile(r"[0-9a-fA-F]{4}")


def repair_json_escapes(content, source=""):
    out, i, n = [], 0, len(content)
    while i < n:
        ch = content[i]
        if ch != "\\" or i + 1 >= n:
            out.append(ch); i += 1; continue
        nxt = content[i + 1]
        if nxt in '"\\/':
            out.append(content[i:i + 2]); i += 2; continue
        if nxt == "u" and _HEX4.match(content, i + 2):
            out.append(content[i:i + 6]); i += 6; continue
        if nxt in "nrtfb":
            m = _LATEX_WORD.match(content, i + 1)
            word = m.group(0) if m else nxt
            if len(word) > 1 and ("\\" + word) in source:
                out.append("\\\\"); i += 1; continue            # LaTeX command present in the source: literal backslash
            out.append(content[i:i + 2]); i += 2; continue      # a real JSON escape (newline, tab, ...)
        out.append("\\\\"); i += 1                              # any other \X: literal backslash
    return "".join(out)


_GLUE = re.compile(r'"\s+(?:and|&|;)\s+"')


def repair_json_glue(content):
    """Kimi sometimes glues two quoted excerpts: `"evidence": "...37" and "r = ...37"` (7 of 22 exp01 verdicts on 12/7).
    In valid JSON a closing quote is never followed by ` and `, so joining the two literals with ` ... ` is safe."""
    return _GLUE.sub(" ... ", content)


_WS = re.compile(r"\s+")


def canon(text):
    """Whitespace-insensitive form for quote and coverage comparisons (mathematical content is compared exactly)."""
    return _WS.sub("", text)


_ELLIPSIS = re.compile(r"\.{3,}|…|\[\.\.\.\]|\[…\]")


def math_canon(text):
    """Looser form for mathematical paraphrase: drop whitespace, `$`, braces, parentheses and backslashes. Kimi quotes
    `$W > L$` as `W > L` and `$\\frac{6!}{1!1!4!}$` as `6!/(1!1!4!)`; letters, digits and operators still have to match."""
    return re.sub(r"[\s$\\{}()\[\]]", "", text)


def quote_in(quote, text, loose=True):
    """True when `quote` occurs in `text` (whitespace-insensitive; with loose=True also ignoring `$`, braces and
    backslashes). Judges abbreviate long quotes with an ellipsis
    ("Consider the mapping ... the number of outcomes"; 12/7: every exp01 verdict with such a quote was rejected), so the
    quote is split at ellipses and each piece must occur in order."""
    norm = math_canon if loose else canon
    pieces = [norm(p) for p in _ELLIPSIS.split(quote)]
    pieces = [p for p in pieces if p]
    if not pieces:
        return False
    hay, cursor = norm(text), 0
    for piece in pieces:
        i = hay.find(piece, cursor)
        if i < 0:
            return False
        cursor = i + len(piece)
    return True
