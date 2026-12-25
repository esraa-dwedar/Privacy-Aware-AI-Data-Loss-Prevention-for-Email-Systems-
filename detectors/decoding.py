"""Decoding step placed in front of a detector: Base64, URL (percent) and hex.

A segment is replaced by its decoded form only when the result is printable text,
so ordinary words and ID numbers are left alone. Spans reported after this step
refer to the DECODED text.
"""
from __future__ import annotations
import base64, binascii, re
from urllib.parse import unquote

_B64 = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{8,}={0,2}(?![A-Za-z0-9+/=])")
_HEX = re.compile(r"(?<![A-Za-z0-9])(?:0x)?((?:[0-9A-Fa-f]{2}[ :]?){5,}[0-9A-Fa-f]{2})(?![A-Za-z0-9])")
_URL = re.compile(r"\S*(?:%[0-9A-Fa-f]{2})\S*")


def _printable(raw: bytes):
    try:
        s = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return s if s and all(c.isprintable() or c in "\r\n\t" for c in s) else None


def _b64(m):
    tok = m.group(0)
    if len(tok) % 4:
        return tok
    try:
        out = _printable(base64.b64decode(tok, validate=True))
    except binascii.Error:
        return tok
    return out if out is not None else tok


def _hex(m):
    digits = re.sub(r"[ :]", "", m.group(1))
    if len(digits) % 2 or digits.isdigit():       # all digits: a card or ID number, not hex text
        return m.group(0)
    out = _printable(bytes.fromhex(digits))
    return out if out is not None else m.group(0)


def decode_text(text: str) -> str:
    text = _URL.sub(lambda m: unquote(m.group(0)), text)
    text = _HEX.sub(_hex, text)
    return _B64.sub(_b64, text)


class Decoded:
    """Wraps any detector that has .detect(text) -> list[Detection]."""
    def __init__(self, inner):
        self.inner, self.name = inner, f"decode+{inner.name}"

    def detect(self, text):
        found = self.inner.detect(decode_text(text))
        self.last_low_confidence = getattr(self.inner, "last_low_confidence", False)
        return found
