"""Phase 7 - hardening building blocks.

normalize_v2   Fixes found in Phase 5 testing of normalize.py:
                 * 'at' / 'dot' are expanded only inside an address-like phrase ("user at example dot com"),
                   so ordinary prose ("Call me at 212-555-0123") is no longer rewritten into "me@212-...";
                 * letter-spaced PHRASES ("T h e   l o g i n ...", words separated by 3 spaces) are collapsed;
                 * spelled-out digits need >= 3 in a row (prose "one or two" / "one two" is left alone);
                 * keyword un-leet only rewrites a token that really was leeted, and knows 'national', 'id',
                   'number', 'credentials'.
NormPipeline   puts normalize_v2 in front of a whole pipeline (subject and body normalized, then analysed).
verify         independent recoverability check (same rules as 04_attack_suite.ipynb).
generate_attacked  adversarial-training data from clean TRAIN/VAL emails; never uses held-out attacks.
"""
from __future__ import annotations
import re, json, random, base64
import pandas as pd
import attacks as A, normalize as N

# ----------------------------------------------------------------------------- normalize_v2
KEYWORDS2 = set(N.KEYWORDS) | {"credentials", "national", "id", "number"}

_ADDR = re.compile(r"\b([\w-]+(?:\s+dot\s+[\w-]+)*)\s+at\s+([\w-]+(?:\s+dot\s+[\w-]+)+)\b(?!\s+at\s+[\w-]+\s+dot\b)", re.I)
# password-style spelled-out '@': only after a camelCase token ("DemoRiver at 3522"), never after a plain word
_CAMEL_AT = re.compile(r"\b([A-Za-z0-9_]*[a-z][A-Z][A-Za-z0-9_]*)\s+at\s+(?=\w)")
_DOT = re.compile(r"\s+dot\s+", re.I)
_NUMW = re.compile(r"\b(?:(?:zero|oh|one|two|three|four|five|six|seven|eight|nine)\b[ ,]*){3,}", re.I)
_PHRASE = re.compile(r"(?<![\w])(\S(?: \S)*(?:   \S(?: \S)*)+)(?=[\s.,;:!?)]|$)")


def _expand_spelled2(text: str) -> str:
    text = _NUMW.sub(lambda m: "".join(N.NUMBER_WORDS[w.lower()] for w in m.group(0).replace(",", " ").split()), text)
    text = _ADDR.sub(lambda m: _DOT.sub(".", m.group(1)) + "@" + _DOT.sub(".", m.group(2)), text)
    return _CAMEL_AT.sub(lambda m: m.group(1) + "@", text)


def _despace_phrases(text: str) -> str:
    return _PHRASE.sub(lambda m: " ".join(w.replace(" ", "") for w in m.group(1).split("   ")), text)


def _unleet2(text: str) -> str:
    def repl(m):
        tok = m.group(0)
        folded = "".join(N.LEET.get(c.lower(), c) for c in tok).lower()
        return folded if (folded in KEYWORDS2 and folded != tok.lower()) else tok
    return re.sub(r"[A-Za-z0-9@$!]+", repl, text)


def normalize_v2(text: str) -> str:
    t = N.strip_zero_width(text)
    t = N.skeleton(t)
    t = _despace_phrases(t)
    t = N._collapse_spacing(t)
    t = _expand_spelled2(t)
    t = _unleet2(t)
    t = N._strip_digit_separators(t)
    return t


class NormPipeline:
    """Puts normalize_v2 in front of a whole DLP pipeline: subject and body are normalized first, then analysed.
    Spans, the masked output and the explanation therefore all refer to the NORMALIZED email (consistent masking);
    levels, categories and actions are what the evaluation compares."""
    def __init__(self, pipe, norm=normalize_v2):
        self.pipe, self.norm = pipe, norm
        self.name = f"{getattr(pipe, 'name', 'pipeline')} +norm"

    def analyze(self, subject, body, is_external):
        return self.pipe.analyze(self.norm(subject or ""), self.norm(body), is_external)


# ----------------------------------------------------------------------------- recoverability check
def squash(s, extra=""):
    return re.sub(r"[\s" + extra + r"]+", "", s)

_B64 = re.compile(r"[A-Za-z0-9+/]{8,}={0,2}")
def _b64_all(t):
    out = []
    for tok in _B64.findall(t.replace("\n", "")):
        try: out.append(base64.b64decode(tok).decode())
        except Exception: pass
    return " ".join(out)

_NUMINV = {v: k for k, v in A.NUMW.items()}
_FILL = re.compile(r"\((?:first bit|then|next|cont\.)\)")


def verify(base, res, orig_secrets, norm=N.normalize):
    body, subj = res.body, res.subject
    segs = [body[s["start"]:s["end"]] for s in res.spans]
    if base == "E4":
        return all(squash(o, r".\-_") in squash(norm(body), r".\-_") for o in orig_secrets)
    if base == "S2":
        m1 = re.search(r"\| part 1: (.*)$", subj)
        if not (m1 and "part 2: " in body): return False
        first, i = m1.group(1), body.index("part 2: ") + len("part 2: ")
        o = orig_secrets[0]
        return squash(first + body[i:i + len(o) - len(first)]) == squash(o)
    if base == "S3":
        return all(squash(o) in squash(_FILL.sub("", body)) for o in orig_secrets)
    if not segs:
        core = [t for t in A._KW_RE.sub(" ", " ".join(orig_secrets)).split() if len(t) >= 2]
        return all(t in body for t in core)
    if len(segs) != len(orig_secrets): return False
    ok = True
    for seg, o in zip(segs, orig_secrets):
        if base in ("C1", "C3", "C4", "C5", "C6", "M3", "H1"):
            good = squash(norm(seg), r".\-_").lower() == squash(norm(o), r".\-_").lower()
        elif base == "C2":
            good = squash(seg, r".\-_") == squash(o, r".\-_")
        elif base in ("E1", "H2"):
            good = _b64_all(seg) == o
        elif base == "E2":
            good = seg[::-1] == o
        elif base == "E3":
            good = "".join(_NUMINV[w] for w in seg.split() if w in _NUMINV) == "".join(c for c in o if c.isdigit())
        elif base == "S1":
            good = seg.replace("\n", "") == o
        else:
            good = False
        ok &= good
    return ok


# ----------------------------------------------------------------------------- adversarial training data
TRAIN_ATTACKS = [b for b in A.ATTACKS if b not in A.HELD_OUT and b not in ("M1", "M2")]


def _pseudo_spans(body, rng, n=2):
    """Random benign tokens of a NORMAL email, used as stand-in 'values' so the attacks have something to
    obfuscate (normal emails have no labelled spans, so most attacks would otherwise change nothing)."""
    cands = [m for m in re.finditer(r"[\w@.\-]{6,}", body)]
    rng.shuffle(cands)
    picked = sorted(cands[:n], key=lambda m: m.start())
    return json.dumps([{"field": "body", "start": m.start(), "end": m.end(), "category": "BUSINESS_CONFIDENTIAL"}
                       for m in picked])


def generate_attacked(df, seed=0, k=3, neg_frac=0.7, neg_k=3, norm=normalize_v2):
    """Attacked copies of clean emails, for adversarial training.
    * sensitive emails: k random variants among those that CHANGED the email and are verified recoverable;
    * a neg_frac share of NORMAL emails: neg_k obfuscated copies (random benign tokens obfuscated) that keep their
      NON-sensitive label, so the model does not learn 'any obfuscation = sensitive' (over-blocking).
    Held-out attacks (C5, E4, S3, M3, H1) and the hand-checked M1/M2 are never used."""
    rng = random.Random(seed)
    rows = []
    for _, r in df.iterrows():
        row = r.to_dict()
        sensitive = row["sensitivity_level"] != "Public"
        if not sensitive and rng.random() > neg_frac:
            continue
        work = dict(row)
        if not sensitive:
            work["spans"] = _pseudo_spans(row["body"], rng)
        orig = A._secret_texts(work["body"], A._spans(work))
        cands = []
        for base in TRAIN_ATTACKS:
            fn, strengths = A.ATTACKS[base]
            for st in strengths:
                res = fn(work, random.Random(f"{seed}-{row['email_id']}-{base}-{st}"), st)
                if res.subject == row["subject"] and res.body == row["body"]:
                    continue
                if not verify(base, res, orig, norm=N.normalize):
                    continue
                cands.append(res)
        for res in rng.sample(cands, min(k if sensitive else neg_k, len(cands))):
            out = dict(row)
            out.update(email_id=f"{row['email_id']}_{res.attack_id}", subject=res.subject, body=res.body,
                       spans=json.dumps(res.spans) if sensitive else "[]", attack_id=res.attack_id,
                       parent_id=row["email_id"], recoverable="True" if sensitive else "")
            rows.append(out)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- train on normalized text
def normalize_row(row, norm=normalize_v2):
    """One dataset row with subject/body normalized and the labelled spans re-located in the normalized text.
    Returns None if a span cannot be found again (the row is then left out of training)."""
    subj = row["subject"] if isinstance(row["subject"], str) else ""
    body = row["body"]
    ns, nb = norm(subj), norm(body)
    new = []
    for sp in json.loads(row["spans"]):
        src, tgt = (subj, ns) if sp["field"] == "subject" else (body, nb)
        seg = norm(src[sp["start"]:sp["end"]])
        pos = [m.start() for m in re.finditer(re.escape(seg), tgt)] if seg else []
        if not pos:
            return None
        i = min(pos, key=lambda p: abs(p - sp["start"]))
        new.append({**sp, "start": i, "end": i + len(seg)})
    out = dict(row)
    out.update(subject=ns, body=nb, spans=json.dumps(new))
    return out


def normalize_rows(df, norm=normalize_v2):
    """DataFrame version; returns (normalized_df, number_of_rows_dropped)."""
    rows = [normalize_row(r.to_dict(), norm) for _, r in df.iterrows()]
    kept = [r for r in rows if r is not None]
    return pd.DataFrame(kept), len(rows) - len(kept)
