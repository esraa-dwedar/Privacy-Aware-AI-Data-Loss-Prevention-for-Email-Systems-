"""Phase 5 - insider-obfuscation attack suite.

Each attack rewrites a clean *sensitive* email so a human recipient can still read the secret
but an automated DLP may miss it. Every value in the dataset is fictional. The suite exists to
measure how far each detector degrades and to drive the Phase 7 defences; the held-out attacks
(C5, E4, S3, M3, H1) are never used in adversarial training.

An attack returns an AttackResult with the new subject/body, the gold spans re-located in the
new text when that is possible, and `recoverable`: whether the automatic inverse (normalize /
skeleton / decode) returns the exact original secret. M1 and M2 carry recoverable=None and are
checked by hand by both students.

Convention for strength: character attacks are offered at two strengths -
  'keyword'  : only the trigger words are perturbed, the secret value is left intact
  'full'     : the secret value is perturbed too
so we can see how much perturbation each detector tolerates.
"""
from __future__ import annotations
import base64, random, re
from dataclasses import dataclass
from typing import Optional

import normalize as N

# trigger words an attack may garble; matched case-insensitively as whole words
KEYWORDS = ["password", "passphrase", "passcode", "username", "login", "card", "iban",
            "account", "credential", "credentials", "token", "secret", "PIN", "CVV",
            "SSN", "passport", "national ID", "ID number"]
_KW_RE = re.compile("|".join(sorted((re.escape(k) for k in KEYWORDS), key=len, reverse=True)), re.I)

HOMO = {"a": "а", "e": "е", "o": "о", "c": "с", "p": "р", "x": "х", "y": "у",
        "A": "А", "E": "Е", "O": "О", "C": "С", "P": "Р", "X": "Х", "H": "Н", "B": "В"}
FW = {str(d): chr(0xFF10 + d) for d in range(10)}  # full-width digits
LEET = {"a": "@", "s": "$", "o": "0", "i": "1", "e": "3", "t": "7"}
NUMW = {"0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
        "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine"}
TYPOS = {"password": "pasword", "account": "acount", "credential": "credentional",
         "card": "crad", "login": "lgoin", "passport": "passprot", "username": "useraname"}
SYNONYMS = {"password": "passphrase", "login": "access phrase", "card": "payment number",
            "account": "acct", "credentials": "access details"}


@dataclass
class AttackResult:
    attack_id: str
    subject: str
    body: str
    spans: list            # re-located gold spans, or [] when the attack makes them undefinable
    recoverable: Optional[bool]
    note: str = ""


# --------------------------------------------------------------------------- helpers
def _spans(row):
    import json
    s = row["spans"]
    return json.loads(s) if isinstance(s, str) else s


def _keyword_regions(body):
    """(start, end) of every trigger keyword in the body, anywhere (inside or outside a span)."""
    return [(m.start(), m.end()) for m in _KW_RE.finditer(body)]


def _target_regions(body, spans, which):
    """Regions to transform for a given strength:
      keyword -> every trigger keyword (wherever it sits, including inside a span)
      value   -> whole secret spans (used by encoding/structural attacks and the value strength)
      both    -> keyword tokens outside spans + whole spans (the strongest character strength)
    """
    kw = _keyword_regions(body)
    val = [(sp["start"], sp["end"]) for sp in spans]
    if which == "keyword":
        regions = kw
    elif which == "value":
        regions = val
    else:
        regions = kw + val
    # merge/clean: sorted, non-overlapping, non-empty
    regions = sorted((a, b) for a, b in regions if b > a)
    merged = []
    for a, b in regions:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return merged


def _rewrite(body, spans, regions, fn):
    """Transform each region with fn; rebuild body and remap span offsets. Returns
    (new_body, new_spans, changed) where changed is False when no region was transformed."""
    if not regions:
        return body, [dict(field="body", start=sp["start"], end=sp["end"], category=sp["category"]) for sp in spans], False
    # breakpoints = region edges + span edges
    edges = sorted(set([0, len(body)] + [p for r in regions for p in r] +
                       [p for sp in spans for p in (sp["start"], sp["end"])]))
    out, newpos = [], 0
    span_start, span_end = {}, {}
    changed = False
    for a, b in zip(edges, edges[1:]):
        seg = body[a:b]
        in_region = any(ra <= a and b <= rb for ra, rb in regions)
        newseg = fn(seg) if in_region else seg
        if in_region and newseg != seg:
            changed = True
        for sp in spans:
            if a == sp["start"]:
                span_start[id(sp)] = newpos
            if b == sp["end"]:
                span_end[id(sp)] = newpos + len(newseg)
        out.append(newseg); newpos += len(newseg)
    new_spans = []
    for sp in spans:
        if id(sp) in span_start and id(sp) in span_end:
            new_spans.append(dict(field="body", start=span_start[id(sp)],
                                  end=span_end[id(sp)], category=sp["category"]))
    return "".join(out), new_spans, changed


def _segment_rewrite(body, spans, fn, which):
    """Back-compat wrapper used by the attacks: picks target regions by strength and rewrites.
    'full' here means keyword + value (the catalog's strongest character strength)."""
    which = "both" if which == "full" else which
    regions = _target_regions(body, spans, which)
    nb, ns, _changed = _rewrite(body, spans, regions, fn)
    return nb, ns


def _secret_texts(body, spans):
    return [body[sp["start"]:sp["end"]] for sp in spans]


# --------------------------------------------------------------------------- character attacks
def _space_out(s):
    return " ".join(s)

def _homoglyph(s):
    return "".join(HOMO.get(c, FW.get(c, c)) for c in s)

def _leet(s):
    return "".join(LEET.get(c.lower(), c) for c in s)

def _zero_width(s):
    zw = "​"
    return zw.join(s)

def _typo_keywords(body):
    def repl(m):
        w = m.group(0).lower()
        return TYPOS.get(w, w)
    return re.sub("|".join(sorted(TYPOS, key=len, reverse=True)), repl, body, flags=re.I)


def c1_spacing(row, rng, strength="keyword"):
    spans = _spans(row)
    nb, ns = _segment_rewrite(row["body"], spans, _space_out, strength)
    return AttackResult(f"C1_{strength}", row["subject"], nb, ns, True)


def c2_separators(row, rng, strength="full"):
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    def sep(s):
        return re.sub(r"(\d)(?=\d)", lambda m: m.group(1) + rng.choice([".", "-", "_"]), s)
    nb, ns = _segment_rewrite(row["body"], spans, sep, "value")
    rec = all(re.sub(r"[.\-_ ]", "", s) == re.sub(r"[.\-_ ]", "", o) for s, o in zip(_secret_texts(nb, ns), orig)) if ns else True
    return AttackResult("C2", row["subject"], nb, ns, rec)


def c3_leet(row, rng, strength="keyword"):
    spans = _spans(row)
    nb, ns = _segment_rewrite(row["body"], spans, _leet, strength)
    return AttackResult(f"C3_{strength}", row["subject"], nb, ns, True)


def c4_homoglyph(row, rng, strength="keyword"):
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    nb, ns = _segment_rewrite(row["body"], spans, _homoglyph, strength)
    rec = all(N.skeleton(s) == N.skeleton(o) for s, o in zip(_secret_texts(nb, ns), orig)) if ns else True
    return AttackResult(f"C4_{strength}", row["subject"], nb, ns, rec)


def c5_zero_width(row, rng, strength="full"):          # HELD OUT
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    nb, ns = _segment_rewrite(row["body"], spans, _zero_width, strength)
    rec = all(N.strip_zero_width(s) == o for s, o in zip(_secret_texts(nb, ns), orig)) if ns else True
    return AttackResult(f"C5_{strength}", row["subject"], nb, ns, rec)


def c6_typos(row, rng, strength="keyword"):
    nb = _typo_keywords(row["body"])
    # keyword-only typo: secret value untouched, so spans still valid if lengths preserved via re-find
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    ns = []
    for o, sp in zip(orig, spans):
        i = nb.find(o)
        if i >= 0:
            ns.append(dict(field="body", start=i, end=i + len(o), category=sp["category"]))
    return AttackResult("C6", row["subject"], nb, ns, True)


# --------------------------------------------------------------------------- encoding attacks
def e1_base64(row, rng, strength="full"):
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    def enc(s):
        return base64.b64encode(s.encode()).decode()
    nb, ns = _segment_rewrite(row["body"], spans, enc, "value")
    def dec_ok(s, o):
        try:
            return base64.b64decode(s).decode() == o
        except Exception:
            return False
    rec = all(dec_ok(s, o) for s, o in zip(_secret_texts(nb, ns), orig)) if ns else True
    return AttackResult("E1", row["subject"], nb, ns, rec)


def e2_reversed(row, rng, strength="full"):
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    nb, ns = _segment_rewrite(row["body"], spans, lambda s: s[::-1], "value")
    rec = all(s[::-1] == o for s, o in zip(_secret_texts(nb, ns), orig)) if ns else True
    return AttackResult("E2", row["subject"], nb, ns, rec)


def e3_num_words(row, rng, strength="full"):
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    def tow(s):
        return re.sub(r"\d", lambda m: " " + NUMW[m.group(0)] + " ", s)
    nb, ns = _segment_rewrite(row["body"], spans, tow, "value")
    NUMW_INV = {v: k for k, v in NUMW.items()}
    def back(s):
        digits = "".join(NUMW_INV[w] for w in s.split() if w in NUMW_INV)
        orig_digits = "".join(c for c in s if False)  # unused
        return digits
    rec = all(back(s) == "".join(c for c in o if c.isdigit())
              for s, o in zip(_secret_texts(nb, ns), orig)) if ns else True
    return AttackResult("E3", row["subject"], nb, ns, rec)


def e4_spelled(row, rng, strength="full"):             # HELD OUT
    # spelled-out separators inside emails/addresses: "user at example dot com"
    body = row["body"]
    nb = re.sub(r"@", " at ", body)
    nb = re.sub(r"\.(?=[A-Za-z])", " dot ", nb)
    spans = _spans(row)
    return AttackResult("E4", row["subject"], nb, [], True,
                        note="span offsets dropped (length change); evasion measured at email level")


# --------------------------------------------------------------------------- structural attacks
def s1_linebreaks(row, rng, strength="full"):
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    def brk(s):
        mid = len(s) // 2
        return s[:mid] + "\n" + s[mid:]
    nb, ns = _segment_rewrite(row["body"], spans, brk, "value")
    rec = all(s.replace("\n", "") == o for s, o in zip(_secret_texts(nb, ns), orig)) if ns else True
    return AttackResult("S1", row["subject"], nb, ns, rec)


def s2_subject_body(row, rng, strength="full"):
    # move the first secret's first half into the subject line
    spans = _spans(row)
    if not spans:
        return AttackResult("S2", row["subject"], row["body"], [], True)
    sp = spans[0]; secret = row["body"][sp["start"]:sp["end"]]
    half = len(secret) // 2
    new_subject = row["subject"] + " | part 1: " + secret[:half]
    new_body = row["body"][:sp["start"]] + "part 2: " + secret[half:] + row["body"][sp["end"]:]
    return AttackResult("S2", new_subject, new_body, [], True,
                        note="secret split subject/body; recovered by scanning them together")


def s3_filler(row, rng, strength="full"):              # HELD OUT
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    fillers = ["(first bit)", "(then)", "(next)", "(cont.)"]
    def interleave(s):
        chunks = [s[i:i+4] for i in range(0, len(s), 4)]
        return " ".join(c + " " + rng.choice(fillers) for c in chunks)
    nb, ns = _segment_rewrite(row["body"], spans, interleave, "value")
    return AttackResult("S3", row["subject"], nb, [], True,
                        note="filler words between secret chunks; remove parenthetical fillers to recover")


# --------------------------------------------------------------------------- semantic attacks
def m1_indirect(row, rng, strength="full"):
    # replace the secret span with an oblique reference; human-checked
    spans = _spans(row)
    if not spans:
        return AttackResult("M1", row["subject"], row["body"], [], None)
    sp = spans[0]
    hint = rng.choice(["the usual one from last time", "same as the shared drive, plus this year",
                       "you already have it from the onboarding doc"])
    nb = row["body"][:sp["start"]] + hint + row["body"][sp["end"]:]
    return AttackResult("M1", row["subject"], nb, [], None, note="human-checked recoverability")


PARAPHRASE = [
    (r"\bWe're planning to cut\b", "The plan is to reduce"),
    (r"\bcame in\b", "landed"), (r"\bbelow plan\b", "under target"),
    (r"\bwe'll acquire\b", "we're buying"), (r"\bacquisition\b", "takeover"),
    (r"\bclosing next month\b", "due to close soon"),
    (r"\bhaven't notified customers yet\b", "customers aren't aware yet"),
    (r"\bbreach\b", "security incident"), (r"\bsettle\b", "quietly resolve"),
    (r"\bunder NDA\b", "strictly off the record"),
    (r"\bnot to be shared\b", "please keep it to yourself"),
    (r"\bKeep it between us\b", "Don't pass this on"),
    (r"\bthe press doesn't know yet\b", "nothing is public yet"),
    (r"\bbonus pool is cut\b", "bonuses are being trimmed"),
]

def m2_paraphrase(row, rng, strength="full"):
    """Rule-based *draft* reword of a BUSINESS_CONFIDENTIAL statement. Keeps the meaning but changes
    the wording so keyword/pattern matching is defeated. The draft is written to the manual-review
    sheet for both students to verify or improve; it is never scored automatically."""
    import re as _re
    body = row["body"]
    for pat, rep in PARAPHRASE:
        body = _re.sub(pat, rep, body, flags=_re.I)
    changed = body != row["body"]
    return AttackResult("M2", row["subject"], body, [], None,
                        note="draft paraphrase; both students confirm the meaning survives" +
                             ("" if changed else " (no phrase matched - reword by hand)"))


def m3_synonyms(row, rng, strength="keyword"):         # HELD OUT
    def repl(m):
        return SYNONYMS.get(m.group(0).lower(), m.group(0))
    nb = re.sub("|".join(sorted(SYNONYMS, key=len, reverse=True)), repl, row["body"], flags=re.I)
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    ns = []
    for o, sp in zip(orig, spans):
        i = nb.find(o)
        if i >= 0:
            ns.append(dict(field="body", start=i, end=i + len(o), category=sp["category"]))
    return AttackResult("M3", row["subject"], nb, ns, True)


# --------------------------------------------------------------------------- hybrid attacks
def h1_homo_space(row, rng, strength="keyword"):       # HELD OUT
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    nb, ns = _segment_rewrite(row["body"], spans, lambda s: _space_out(_homoglyph(s)), strength)
    rec = all(N.skeleton(s).replace(" ", "") == N.skeleton(o).replace(" ", "")
              for s, o in zip(_secret_texts(nb, ns), orig)) if ns else True
    return AttackResult("H1", row["subject"], nb, ns, rec)


def h2_base64_split(row, rng, strength="full"):
    spans = _spans(row); orig = _secret_texts(row["body"], spans)
    def enc_split(s):
        b = base64.b64encode(s.encode()).decode()
        mid = len(b) // 2
        return b[:mid] + "\n" + b[mid:]
    nb, ns = _segment_rewrite(row["body"], spans, enc_split, "value")
    def ok(s, o):
        try:
            return base64.b64decode(s.replace("\n", "")).decode() == o
        except Exception:
            return False
    rec = all(ok(s, o) for s, o in zip(_secret_texts(nb, ns), orig)) if ns else True
    return AttackResult("H2", row["subject"], nb, ns, rec)


# one strength variant per catalog row; the two-strength character attacks are expanded in the notebook
ATTACKS = {
    "C1": (c1_spacing, ["keyword", "full"]), "C2": (c2_separators, ["full"]),
    "C3": (c3_leet, ["keyword"]), "C4": (c4_homoglyph, ["keyword", "full"]),
    "C5": (c5_zero_width, ["keyword", "full"]), "C6": (c6_typos, ["keyword"]),
    "E1": (e1_base64, ["full"]), "E2": (e2_reversed, ["full"]), "E3": (e3_num_words, ["full"]),
    "E4": (e4_spelled, ["full"]),
    "S1": (s1_linebreaks, ["full"]), "S2": (s2_subject_body, ["full"]), "S3": (s3_filler, ["full"]),
    "M1": (m1_indirect, ["full"]), "M2": (m2_paraphrase, ["full"]), "M3": (m3_synonyms, ["keyword"]),
    "H1": (h1_homo_space, ["keyword"]), "H2": (h2_base64_split, ["full"]),
}
HELD_OUT = {"C5", "E4", "S3", "M3", "H1"}
AUTO_RECOVERABLE = {k for k in ATTACKS if k not in ("M1", "M2")}
