"""Text canonicalisation shared by the judge validators (kept import-free of runtime to avoid cycles)."""
import re
_CANON_RE = re.compile(r"[\\\s\f\r\t\b\x0c]")


def canon(text):
    """Canonical form for comparing judge quotes with solver text: drop backslashes and all whitespace/control
    characters. Kimi writes LaTeX inside JSON strings without escaping, so after JSON decoding `\\frac` has become
    form-feed + "rac" and `\\right` carriage-return + "ight"; byte-exact comparison would reject nearly every quote
    (12/6: 96% of exp01 verdicts). Letters, digits and symbols are compared exactly, so omissions or edits of the
    mathematical content still fail."""
    return _CANON_RE.sub("", text)


def quote_in(quote, text):
    return bool(canon(quote)) and canon(quote) in canon(text)

