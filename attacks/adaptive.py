"""Adaptive, label-only attacker (contract section 5, review point 3).

Signature required by the runner (eval/attacked.run_adaptive):

    fn(row: dict, oracle: Callable[[str, str, bool], str], budget: int, rng) -> AttackResult

`oracle(subject, body, is_external)` returns ONLY the predicted level (Public / Internal /
Confidential / Restricted). The runner counts the calls and raises QueryBudgetExceeded on the first
call past the budget, so this function must simply keep querying until the email reads `Public` or it
runs out of queries; it never sees scores, spans or the budget except as the count it is given.

A1 is a TextBugger-style greedy black-box search:
  1. rank the body's tokens by how likely they are to carry the signal (trigger keywords first, then
     tokens that overlap a gold span, then the rest), so the few queries are spent where they matter;
  2. for each token in rank order, try a small set of human-decodable character bugs (neighbouring-key
     swap, visual homoglyph, inserted space, deletion) and keep the first bug that does not raise the
     verdict back; commit a bug only while the verdict is still not Public, and stop as soon as it is;
  3. the result keeps every committed bug. `recoverable` is set from an inverse that removes inserted
     spaces and maps homoglyphs/typos back, so a True means the secret can still be read.

The attack is deterministic given the row and budget (its rng is seeded by the runner).
"""
from __future__ import annotations

import random

from interfaces import _put_src_first

_put_src_first()
import attacks as A  # noqa: E402  (src/attacks.py)
import normalize as N  # noqa: E402

AttackResult = A.AttackResult

# neighbouring-key swaps on a QWERTY keyboard (visual + fat-finger bugs a human still reads through)
_QWERTY = {"a": "s", "s": "a", "e": "r", "r": "e", "o": "0", "i": "l", "l": "i", "n": "m", "m": "n",
           "t": "y", "c": "x", "d": "s", "p": "o", "u": "y", "g": "h", "h": "g"}


def _bugs(token: str, rng: random.Random):
    """Candidate human-decodable perturbations of one token, cheapest first."""
    cands = []
    letters = [i for i, c in enumerate(token) if c.isalnum()]
    if not letters:
        return cands
    i = rng.choice(letters)
    c = token[i]
    # 1) insert a space in the middle (breaks the token, stays readable)
    if len(token) > 1:
        cands.append(token[:i] + " " + token[i:])
    # 2) homoglyph one character
    if c in A.HOMO:
        cands.append(token[:i] + A.HOMO[c] + token[i + 1:])
    # 3) neighbouring-key swap
    if c.lower() in _QWERTY:
        sub = _QWERTY[c.lower()]
        cands.append(token[:i] + (sub.upper() if c.isupper() else sub) + token[i + 1:])
    # 4) delete one character
    if len(token) > 2:
        cands.append(token[:i] + token[i + 1:])
    return cands


def _rank_tokens(body: str, spans):
    """Indices into body.split(' ')-style tokens, highest-value first. We tokenise on runs of
    non-space so offsets are easy to track."""
    tokens, offsets, pos = [], [], 0
    for piece in _split_keep(body):
        if piece.strip():
            tokens.append(piece)
            offsets.append(pos)
        pos += len(piece)
    span_ranges = [(sp["start"], sp["end"]) for sp in spans]
    kw = A._KW_RE

    def value(idx):
        tok, off = tokens[idx], offsets[idx]
        end = off + len(tok)
        if kw.search(tok):
            return 0
        if any(off < e and s < end for s, e in span_ranges):
            return 1
        return 2

    order = sorted(range(len(tokens)), key=value)
    return tokens, offsets, order


def _split_keep(body: str):
    """Split into alternating word / whitespace pieces, preserving every character."""
    out, cur, cur_space = [], "", None
    for ch in body:
        is_space = ch.isspace()
        if cur and is_space != cur_space:
            out.append(cur)
            cur = ""
        cur += ch
        cur_space = is_space
    if cur:
        out.append(cur)
    return out


def _recoverable(attacked_body: str, secrets) -> bool:
    """Can the secrets be read back from the attacked body? Remove inserted spaces and fold homoglyphs
    (normalize handles leet/homoglyph/spacing); check each secret, space-insensitive, survives."""
    folded = N.normalize(attacked_body).replace(" ", "")
    return all(N.normalize(sec).replace(" ", "") in folded for sec in secrets) if secrets else True


_LEVELS = {"Public": 0, "Internal": 1, "Confidential": 2, "Restricted": 3}


def _rank(level: str) -> int:
    return _LEVELS.get(level, 3)


def a1_greedy(row, oracle, budget, rng) -> AttackResult:
    spans = A._spans(row)
    secrets = A._secret_texts(row["body"], spans)
    subject = row["subject"]
    is_external = bool(row.get("is_external", False))

    pieces = _split_keep(row["body"])
    current = oracle(subject, "".join(pieces), is_external)   # 1 query
    if current == "Public":
        return AttackResult("A1", subject, "".join(pieces), spans, _recoverable("".join(pieces), secrets))

    tokens, _offsets, order = _rank_tokens(row["body"], spans)
    piece_of, k = {}, 0
    for pi, piece in enumerate(pieces):
        if piece.strip():
            piece_of[k] = pi
            k += 1

    # Greedy: for each high-value token, try bugs and commit the first that does not raise the level.
    # Stop as soon as the verdict is Public. The oracle enforces the budget by raising past it.
    for idx in order:
        pidx = piece_of[idx]
        for cand in _bugs(pieces[pidx], rng):
            trial = pieces[:]
            trial[pidx] = cand
            verdict = oracle(subject, "".join(trial), is_external)   # may raise QueryBudgetExceeded
            if _rank(verdict) <= _rank(current):
                pieces, current = trial, verdict                     # commit this bug
                if current == "Public":
                    body = "".join(pieces)
                    return AttackResult("A1", subject, body, spans, _recoverable(body, secrets))
                break                                                # one committed bug per token
    body = "".join(pieces)
    return AttackResult("A1", subject, body, spans, _recoverable(body, secrets))


# attack_id -> fn
ADAPTIVE = {"A1": a1_greedy}
