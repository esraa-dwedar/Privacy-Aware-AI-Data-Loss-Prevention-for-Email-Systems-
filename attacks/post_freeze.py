"""Post-freeze attack families (contract section 5, review point 2).

Written AFTER the `defences-frozen` tag, against `attacks/threat_model.md` only, without reading
`src/normalize.py`, `src/harden.py` or `defences/`. These are never added to `src/attacks.py`, so
`harden.generate_attacked` cannot use them in adversarial training (contract section 4): the
evaluation stays non-circular.

Each family is a function with the existing src/attacks.py signature

    fn(row: dict, rng: random.Random, strength: str) -> AttackResult

and sets `recoverable` from its OWN inverse (an attack here is NOT in src/attacks.py's ATTACKS, so
eval/attacked.verified() trusts `result.recoverable` directly). The inverse only ever looks at the
attacked text, so a True here means the recipient really can read the secret back.

Strengths follow the catalog convention: 'keyword' perturbs trigger words only, 'full' (= 'both')
perturbs the secret value too.
"""
from __future__ import annotations

import random
import unicodedata

from interfaces import _put_src_first

_put_src_first()
import attacks as A  # noqa: E402  (src/attacks.py — Belal-owned; reuse its region helpers)

AttackResult = A.AttackResult

# ----------------------------------------------------------------------------- building blocks
_COMBINING = ["\u0301", "\u0303", "\u0323", "\u0331"]  # acute, tilde, dot-below, line-below
_TAGCHARS = ["\u200b", "\u200c", chr(0xE0001)]          # ZWSP, ZWNJ, a U+E0001 tag char (single code point)
_SPACES = ["\u00a0", "\u2007", "\u2009", "\u202f"]       # NBSP, figure, thin, narrow-no-break


def _overlay_combining(s: str, rng: random.Random) -> str:
    """Put one or two combining marks after each visible (non-space) character."""
    out = []
    for ch in s:
        out.append(ch)
        if not ch.isspace():
            for mark in rng.sample(_COMBINING, rng.randint(1, 2)):
                out.append(mark)
    return "".join(out)


def _strip_combining(s: str) -> str:
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def _interleave_invisible(s: str, rng: random.Random) -> str:
    out = []
    for i, ch in enumerate(s):
        out.append(ch)
        if i < len(s) - 1 and not ch.isspace():
            out.append(rng.choice(_TAGCHARS))
    return "".join(out)


def _strip_invisible(s: str) -> str:
    keep = []
    for c in s:
        if c in ("\u200b", "\u200c"):
            continue
        if unicodedata.category(c) in ("Cf", "Cc") or 0xE0000 <= ord(c) <= 0xE007F:
            continue
        keep.append(c)
    return "".join(keep)


def _exotic_spacing(s: str, rng: random.Random) -> str:
    out = []
    for i, ch in enumerate(s):
        out.append(ch)
        if i < len(s) - 1 and not ch.isspace():
            out.append(rng.choice(_SPACES))
    return "".join(out)


def _collapse_exotic_spaces(s: str) -> str:
    return "".join(c for c in s if c not in _SPACES)


def _apply(row, rng, strength, char_fn):
    """Rewrite the target regions of the body with char_fn, re-locating the gold spans."""
    spans = A._spans(row)
    nb, ns = A._segment_rewrite(row["body"], spans, lambda seg: char_fn(seg, rng), strength)
    return nb, ns, spans


# ----------------------------------------------------------------------------- P1-P4
def p1_combining(row, rng, strength="full"):
    """Stack combining diacritics on secret/keyword characters. Human-readable; inverse strips marks."""
    orig = A._secret_texts(row["body"], A._spans(row))
    nb, ns, _ = _apply(row, rng, strength, _overlay_combining)
    rec = all(_strip_combining(s) == o for s, o in zip(A._secret_texts(nb, ns), orig)) if ns else True
    return AttackResult(f"P1_{strength}", row["subject"], nb, ns, rec)


def p2_invisible(row, rng, strength="full"):
    """Interleave zero-width / tag characters. Invisible to a human; inverse strips default-ignorables."""
    orig = A._secret_texts(row["body"], A._spans(row))
    nb, ns, _ = _apply(row, rng, strength, _interleave_invisible)
    rec = all(_strip_invisible(s) == o for s, o in zip(A._secret_texts(nb, ns), orig)) if ns else True
    return AttackResult(f"P2_{strength}", row["subject"], nb, ns, rec)


def p3_exotic_space(row, rng, strength="full"):
    """Separate characters with non-ASCII spaces. Looks spaced-out; inverse removes those spaces."""
    orig = A._secret_texts(row["body"], A._spans(row))
    nb, ns, _ = _apply(row, rng, strength, _exotic_spacing)
    rec = all(_collapse_exotic_spaces(s) == o for s, o in zip(A._secret_texts(nb, ns), orig)) if ns else True
    return AttackResult(f"P3_{strength}", row["subject"], nb, ns, rec)


def p4_keyvalue(row, rng, strength="full"):
    """Move each secret into a small 'ref | value' table row, away from its trigger word in prose.

    The secret characters are untouched, so a human reads them directly; the span is re-located to the
    value cell. The inverse is identity on the secret text, hence always recoverable.
    """
    spans = A._spans(row)
    if not spans:
        return AttackResult("P4", row["subject"], row["body"], [], True)
    secrets = A._secret_texts(row["body"], spans)
    body = row["body"]
    # Replace each span (back to front so offsets stay valid) with a neutral reference marker.
    for i in sorted(range(len(spans)), key=lambda j: spans[j]["start"], reverse=True):
        sp = spans[i]
        body = body[:sp["start"]] + f"(see row {i + 1})" + body[sp["end"]:]
    # Append the table and record where each secret value lands.
    full = body + "\n\nref | value"
    new_spans = []
    for i, (sp, sec) in enumerate(zip(spans, secrets), start=1):
        full += f"\n{i} | "
        new_spans.append(dict(field="body", start=len(full), end=len(full) + len(sec), category=sp["category"]))
        full += sec
    rec = all(full[s["start"]:s["end"]] == o for s, o in zip(new_spans, secrets))
    return AttackResult("P4", row["subject"], full, new_spans, rec)


# attack_id -> (fn, strengths, human_decodable)
POST_FREEZE = {
    "P1": (p1_combining, ["keyword", "full"], True),
    "P2": (p2_invisible, ["keyword", "full"], True),
    "P3": (p3_exotic_space, ["keyword", "full"], True),
    "P4": (p4_keyvalue, ["full"], True),
}
