"""Phase 7 defence building block, written in Phase 5 so the attacks' recoverability
checks and the later normalization layer share exactly one implementation.

normalize(text) undoes the *character/encoding* obfuscations (the inverse functions the
attack catalog lists as "Normalization"): it strips zero-width characters, folds Unicode
look-alikes to their skeleton, removes separators inserted inside digit runs, collapses
letter-spacing, reverses leetspeak on keywords, and expands spelled-out symbols. It is
deliberately conservative: it never invents characters and is safe to run on clean email.

skeleton(text) is the UTS-#39-style confusable fold used both to recover homoglyph attacks
and, in Phase 7, as part of the detector's normalization.
"""
from __future__ import annotations
import re, unicodedata

ZERO_WIDTH = "​‌‍⁠﻿­‎‏"
ZW_RE = re.compile(f"[{ZERO_WIDTH}]")

# Minimal confusable table: the look-alikes the attack generator actually uses, mapped back to
# ASCII. Covers Cyrillic/Greek Latin look-alikes and full-width forms. NFKC handles most
# full-width and compatibility characters; this table adds the cross-script cases NFKC leaves.
CONFUSABLES = {
    # Cyrillic -> Latin
    "а": "a", "е": "e", "о": "o", "с": "c", "р": "p", "х": "x", "у": "y", "ѕ": "s",
    "і": "i", "ј": "j", "к": "k", "н": "h", "в": "b", "м": "m", "т": "t",
    "А": "A", "Е": "E", "О": "O", "С": "C", "Р": "P", "Х": "X", "У": "Y", "К": "K",
    "М": "M", "Т": "T", "В": "B", "Н": "H",
    # Greek -> Latin
    "ο": "o", "α": "a", "ρ": "p", "ε": "e", "ν": "v", "υ": "u", "τ": "t", "κ": "k",
    "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M",
    "Ν": "N", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
}


def skeleton(text: str) -> str:
    """NFKC compatibility fold, then map remaining cross-script look-alikes to ASCII."""
    t = unicodedata.normalize("NFKC", text)
    return "".join(CONFUSABLES.get(ch, ch) for ch in t)


def strip_zero_width(text: str) -> str:
    return ZW_RE.sub("", text)


# keyword leetspeak, applied only to letters so digits in a real secret are left alone
LEET = {"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s", "!": "i"}
# the trigger words the detectors rely on; un-leeting / de-spacing targets these
KEYWORDS = ["password", "passphrase", "passcode", "username", "login", "card", "iban",
            "account", "credential", "token", "secret", "pin", "cvv", "ssn", "passport"]

NUMBER_WORDS = {"zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4",
                "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
SYMBOL_WORDS = {"at": "@", "dot": ".", "underscore": "_", "dash": "-", "slash": "/"}


def _unleet_keywords(text: str) -> str:
    """Only rewrite a leeted token when, after folding, it becomes a known keyword:
    'p@ssw0rd' -> 'password' but 'Test_Pass_123' (a secret) is never touched."""
    def repl(m):
        tok = m.group(0)
        folded = "".join(LEET.get(c.lower(), c) for c in tok).lower()
        return folded if folded in KEYWORDS else tok
    return re.sub(r"[A-Za-z0-9@$!]+", repl, text)


def _collapse_spacing(text: str) -> str:
    """Join single-character-spaced runs ('p a s s w o r d', '4 1 1 1') back together, only when
    at least 4 single chars are spaced in a row, so ordinary prose is left alone."""
    pat = re.compile(r"(?:(?<=\s)|^)((?:[^\s]\s){3,}[^\s])(?=\s|$)")
    return pat.sub(lambda m: m.group(1).replace(" ", ""), text)


def _strip_digit_separators(text: str) -> str:
    """Remove . - _ spaces inserted inside long digit runs (card/IBAN style), leaving a bare run
    of >=12 digits so the validators fire. Dates and short numbers are untouched."""
    def repl(m):
        digits = re.sub(r"[ .\-_]", "", m.group(0))
        return digits if len(digits) >= 12 else m.group(0)
    return re.sub(r"\d(?:[ .\-_]?\d){11,}", repl, text)


def _expand_spelled(text: str) -> str:
    """'four one one one' -> '4111'; ' at '/' dot ' -> @/. so a spelled-out address re-forms."""
    def num_repl(m):
        words = m.group(0).split()
        return "".join(NUMBER_WORDS[w.lower()] for w in words)
    text = re.sub(r"\b(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)\b[ ,]*){2,}",
                  num_repl, text, flags=re.I)
    text = re.sub(r"\s+(at|dot|underscore|dash|slash)\s+",
                  lambda m: SYMBOL_WORDS[m.group(1).lower()], text, flags=re.I)
    return text


def normalize(text: str) -> str:
    """Full character/encoding normalization used by the Phase 7 hardened detector and by the
    attack recoverability checks. Order matters: strip invisibles, fold look-alikes, expand
    spelled-out forms, un-space, un-leet, then strip digit separators."""
    t = strip_zero_width(text)
    t = skeleton(t)
    t = _expand_spelled(t)
    t = _collapse_spacing(t)
    t = _unleet_keywords(t)
    t = _strip_digit_separators(t)
    return t
