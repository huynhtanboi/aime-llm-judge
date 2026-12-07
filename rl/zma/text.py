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


_WS = re.compile(r"\s+")


def canon(text):
    """Whitespace-insensitive form for quote and coverage comparisons (mathematical content is compared exactly)."""
    return _WS.sub("", text)


def quote_in(quote, text):
    return bool(canon(quote)) and canon(quote) in canon(text)
