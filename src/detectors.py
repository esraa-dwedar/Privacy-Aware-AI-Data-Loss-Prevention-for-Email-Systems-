"""Phase 3 — DLP detectors, masking and the end-to-end pipeline.

Every detector returns a list of Detection objects over the email text
`subject + "\\n" + body` (one string, so spans from different detectors are comparable).

Detectors
  RegexDetector     validated patterns, the way commercial DLP "sensitive info types" work
                    (Luhn for cards, mod-97 for IBANs, keyword context for credentials).
  PresidioDetector  Microsoft Presidio out of the box, its entity types mapped to our categories.
  TfidfDetector     email-level multi-label classifier (word + char n-grams, logistic regression),
                    C and per-category thresholds by template-grouped CV.  (in ml_detectors.py)
  SpanTagger        fine-tuned transformer that tags sensitive spans (BIO).  (in ml_detectors.py)
"""
from __future__ import annotations
import math, re
from dataclasses import dataclass, field, asdict

CATEGORIES = ["CREDENTIAL", "FINANCIAL", "PERSONAL_ID", "BUSINESS_CONFIDENTIAL"]
LEVELS = ["Public", "Internal", "Confidential", "Restricted"]
DEFAULT_LEVEL = {"CREDENTIAL": "Restricted", "FINANCIAL": "Restricted",
                 "PERSONAL_ID": "Confidential", "BUSINESS_CONFIDENTIAL": "Confidential"}


@dataclass
class Detection:
    start: int
    end: int
    category: str
    score: float
    source: str           # detector name
    rule: str = ""        # pattern / entity type / model label
    level: str = ""       # sensitivity level this detection implies

    def __post_init__(self):
        if not self.level:
            self.level = DEFAULT_LEVEL[self.category]


def partial_level(span_text: str, category: str) -> str:
    """Graded matches, as commercial DLP grades confidence: a FINANCIAL span with at most 4 digits
    ("card ending in 1881") or a PERSONAL_ID work extension ("x2936") is only Internal.
    Returns "" (use the category default) otherwise."""
    digits = sum(c.isdigit() for c in span_text)
    if category == "FINANCIAL" and 0 < digits <= 4 and re.search(r"\b(?:ending|ends|last\s+(?:four|4))\b", span_text, re.I):
        return "Internal"      # CVV / expiry also have <= 4 digits but are NOT partial: they stay Restricted
    if category == "PERSONAL_ID" and re.search(r"(?:\bext(?:ension)?\.?\s*|\bx)\d{3,5}\b", span_text, re.I) and digits <= 5:
        return "Internal"
    return ""


def email_text(subject, body):
    """The single string every detector sees. Body offsets shift by len(subject) + 1."""
    return f"{subject or ''}\n{body or ''}"


# ---------------------------------------------------------------- validators
def luhn_ok(digits: str) -> bool:
    d = [int(c) for c in digits][::-1]
    return len(d) >= 13 and (sum(d[0::2]) + sum(sum(divmod(2 * x, 10)) for x in d[1::2])) % 10 == 0

def iban_ok(raw: str) -> bool:
    s = raw.replace(" ", "").upper()
    if not (15 <= len(s) <= 34) or not s[:2].isalpha() or not s[2:4].isdigit():
        return False
    try:
        return int("".join(str(int(c, 36)) for c in s[4:] + s[:4])) % 97 == 1
    except ValueError:
        return False

def shannon_entropy(s: str) -> float:
    if not s:
        return 0.0
    probs = [s.count(c) / len(s) for c in set(s)]
    return -sum(p * math.log2(p) for p in probs)

def looks_like_secret(tok: str) -> bool:
    """A password-like value: >= 4 chars and not a plain lowercase word."""
    t = tok.strip(".,;:!?)('\"")
    if len(t) < 4 or t.lower() in _STOP:
        return False
    has_digit = any(c.isdigit() for c in t)
    has_sym = any(not c.isalnum() for c in t)
    mixed = any(c.isupper() for c in t[1:]) and any(c.islower() for c in t)
    return has_digit or has_sym or mixed

_STOP = {"policy", "reset", "please", "manager", "change", "expires", "required", "must", "here",
         "below", "above", "attached", "same", "again", "link", "portal", "never", "with", "that",
         "this", "your", "will", "from", "should", "when", "have", "been"}


# ---------------------------------------------------------------- regex detector
_I = re.IGNORECASE
SECRET_KW = r"(?:password|passwd|pwd|pass|passcode|passphrase|pin(?:\s*code)?|access\s+code|door\s+code|login\s+code)"

class RegexDetector:
    """Hand-written, validated patterns. Designed from the category definitions in Phase 1
    (not tuned on the data); the test templates are never used to adjust them."""
    name = "regex"

    def __init__(self):
        P = re.compile
        self.rules = [
            # ---- FINANCIAL
            ("card", "FINANCIAL", P(r"(?<![\d-])(?:\d[ -]?){12,18}\d(?![\d-])"), self._card),
            ("iban", "FINANCIAL", P(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,4})?\b"), self._iban),
            ("cvv", "FINANCIAL", P(r"\b(?:CVV2?|CVC|CID|security\s+code)\s*[:#]?\s*\d{3,4}\b", _I), None),
            ("expiry", "FINANCIAL", P(r"\bexp(?:iry|ires|iration)?(?:\s+date)?\s*[:.]?\s*(?:0[1-9]|1[0-2])\s*/\s*(?:\d{2}|\d{4})\b", _I), None),
            ("account", "FINANCIAL", P(r"\b(?:account|acct|a/c)(?:\s+(?:number|no\.?|#))?\s*(?:is|:)?\s*([A-Z0-9][A-Z0-9_-]{5,30})\b", _I), self._account),
            ("partial_card", "FINANCIAL", P(r"\b(?:ending|ends)\s+(?:in\s+|with\s+)?\d{4}\b", _I), "Internal"),
            # ---- PERSONAL_ID
            ("email", "PERSONAL_ID", P(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b"), self._email),
            ("phone", "PERSONAL_ID", P(r"(?<!\w)(?:\+\d{1,3}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}\b"), None),
            ("phone_eg", "PERSONAL_ID", P(r"(?<!\d)(?:\+?20[\s-]?)?01[0125][\s-]?\d{4}[\s-]?\d{4}\b"), None),
            ("national_id", "PERSONAL_ID", P(r"(?<!\d)\d{14}(?!\d)"), None),
            ("ssn", "PERSONAL_ID", P(r"\b\d{3}-\d{2}-\d{4}\b"), None),
            ("passport", "PERSONAL_ID", P(r"\bpassport(?:\s+(?:number|no\.?|#))?\s*(?:is|:)?\s*([A-Z0-9]{6,12})\b", _I), self._has_digit),
            ("dob", "PERSONAL_ID", P(r"\b(?:DOB|D\.O\.B\.?|date\s+of\s+birth|born(?:\s+on)?)\s*:?\s*\d{1,4}[/.-]\d{1,2}[/.-]\d{1,4}\b", _I), None),
            ("address", "PERSONAL_ID", P(r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Boulevard|Blvd|Drive|Dr|Way)\b\.?(?:,\s*[A-Z][a-z]+(?:\s[A-Z][a-z]+)?)?"), None),
            ("extension", "PERSONAL_ID", P(r"\b(?:ext(?:ension)?\.?\s*x?\d{3,5}|x\d{4})\b", _I), "Internal"),
            # ---- CREDENTIAL
            ("secret_kw", "CREDENTIAL", P(SECRET_KW + r"\b\s*(?:is\s*|=\s*|:\s*)?[:=]?\s*(\S{4,})", _I), self._secret_value),
            ("user_pass_pair", "CREDENTIAL", P(r"\b(?:login|user(?:name)?|credentials?)\b[^\n]{0,30}?\b([\w.@-]{3,})\s*/\s*(\S{6,})", _I), self._pair),
            ("api_key", "CREDENTIAL", P(r"\b(?:sk|pk|rk)[-_](?:live|test|FAKE|[A-Za-z]{2,8})?[-_]?[A-Za-z0-9][A-Za-z0-9_-]{14,}\b"), None),
            ("token", "CREDENTIAL", P(r"\b(?:tok|ghp|gho|xox[bap]|AKIA)[_-]?[A-Za-z0-9_]{16,}\b"), None),
            ("keyed_secret", "CREDENTIAL", P(r"\b(?:token|api\s*key|secret|key)\b[^\n]{0,25}?[:\s]([A-Za-z0-9_\-]{20,})", _I), self._high_entropy),
            # ---- BUSINESS_CONFIDENTIAL (keyword dictionary, as in commercial DLP)
            ("confidential_kw", "BUSINESS_CONFIDENTIAL", P(
                r"\b(?:strictly\s+confidential|confidential|internal\s+only|do\s+not\s+(?:share|forward|distribute)|"
                r"don'?t\s+share|not\s+(?:to\s+be\s+shared|public\s+yet)|under\s+(?:NDA|embargo)|"
                r"between\s+us|keep\s+(?:it|this)\s+(?:internal|quiet|between\s+us)|before\s+the\s+board|"
                r"not\s+(?:yet\s+)?announced|haven'?t\s+(?:been\s+)?(?:told|notified|announced))\b", _I), None),
        ]

    # validators: return False to drop, a level string to override, or True
    def _card(self, m):
        digits = re.sub(r"\D", "", m.group(0))
        return digits[0] in "3456" and luhn_ok(digits)   # card networks: Amex/Diners 3, Visa 4, MC 5, Discover 6
    def _iban(self, m):     return iban_ok(m.group(0))
    def _email(self, m):    return True
    def _has_digit(self, m): return any(c.isdigit() for c in m.group(1))
    def _account(self, m):  return sum(c.isdigit() for c in m.group(1)) >= 4
    def _secret_value(self, m): return looks_like_secret(m.group(1))
    def _pair(self, m):     return looks_like_secret(m.group(2))
    def _high_entropy(self, m): return shannon_entropy(m.group(1)) >= 3.5

    def detect(self, text: str) -> list[Detection]:
        out = []
        for rule, cat, pat, check in self.rules:
            for m in pat.finditer(text):
                level = ""
                if callable(check):
                    if not check(m):
                        continue
                elif isinstance(check, str):
                    level = check
                out.append(Detection(m.start(), m.end(), cat, 1.0, self.name, rule, level))
        return resolve_overlaps(out)


def resolve_overlaps(dets: list[Detection]) -> list[Detection]:
    """Within one detector, keep the longest/highest-level span where spans of the same category overlap."""
    dets = sorted(dets, key=lambda d: (d.start, -(d.end - d.start)))
    kept = []
    for d in dets:
        clash = next((k for k in kept if k.category == d.category and d.start < k.end and k.start < d.end), None)
        if clash is None:
            kept.append(d)
        elif (d.end - d.start) > (clash.end - clash.start):
            kept[kept.index(clash)] = d
    return kept


# ---------------------------------------------------------------- Presidio detector
PRESIDIO_MAP = {
    "CREDIT_CARD": "FINANCIAL", "IBAN_CODE": "FINANCIAL", "US_BANK_NUMBER": "FINANCIAL",
    "CRYPTO": "FINANCIAL",
    "EMAIL_ADDRESS": "PERSONAL_ID", "PHONE_NUMBER": "PERSONAL_ID", "US_SSN": "PERSONAL_ID",
    "US_PASSPORT": "PERSONAL_ID", "US_DRIVER_LICENSE": "PERSONAL_ID", "US_ITIN": "PERSONAL_ID",
    "UK_NHS": "PERSONAL_ID", "IP_ADDRESS": "PERSONAL_ID",
}
# Deliberately NOT mapped (documented choice): PERSON (a name alone is not sensitive under the
# Phase 1 definitions), LOCATION / DATE_TIME / NRP (far too common in ordinary email), URL.

class PresidioDetector:
    """Presidio's English analyzer with the small spaCy model (en_core_web_sm), used as an off-the-shelf baseline.
    `threshold` is the minimum Presidio score; it is the only setting tuned (on validation)."""
    name = "presidio"

    def __init__(self, threshold=0.5):
        from presidio_analyzer import AnalyzerEngine
        from presidio_analyzer.nlp_engine import NlpEngineProvider
        import logging
        logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
        configuration = {
            "nlp_engine_name": "spacy",
            "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
        }
        nlp_engine = NlpEngineProvider(nlp_configuration=configuration).create_engine()
        nlp_engine.load()
        self.engine = AnalyzerEngine(nlp_engine=nlp_engine)
        self.threshold = threshold

    def detect(self, text: str) -> list[Detection]:
        res = self.engine.analyze(text=text, language="en", entities=list(PRESIDIO_MAP))
        return [Detection(r.start, r.end, PRESIDIO_MAP[r.entity_type], float(r.score), self.name, r.entity_type)
                for r in res if r.score >= self.threshold]


# ---------------------------------------------------------------- policy, masking, pipeline
BASE_ACTION = {"Public": "Allow", "Internal": "Allow (logged)", "Confidential": "Warn", "Restricted": "Mask"}
EXTERNAL_ACTION = {"Public": "Allow", "Internal": "Warn", "Confidential": "Mask", "Restricted": "Block"}

def decide(detections, is_external, low_confidence=False):
    """Phase 1 policy: highest level wins; >1 sensitive category raises one step;
    external recipients use the stricter column; low-confidence ML never Allows silently."""
    cats = sorted({d.category for d in detections})
    level = max((d.level for d in detections), key=LEVELS.index) if detections else "Public"
    if len(cats) > 1:
        level = LEVELS[min(LEVELS.index(level) + 1, 3)]
    action = (EXTERNAL_ACTION if is_external else BASE_ACTION)[level]
    if low_confidence and action.startswith("Allow"):
        action = "Warn"
    return cats, level, action

def mask(text: str, detections) -> str:
    """Replace detected spans with [REDACTED-CATEGORY], merging overlaps."""
    spans = sorted((d.start, d.end, d.category) for d in detections if d.end > d.start)
    merged = []
    for s, e, c in spans:
        if merged and s <= merged[-1][1]:
            ps, pe, pc = merged[-1]
            merged[-1] = (ps, max(pe, e), pc if (pe - ps) >= (e - s) else c)
        else:
            merged.append((s, e, c))
    out, pos = [], 0
    for s, e, c in merged:
        out.append(text[pos:s]); out.append(f"[REDACTED-{c}]"); pos = e
    out.append(text[pos:])
    return "".join(out)

EXPLAIN = {
    "Block": "Blocked: contains {cats} and is addressed outside the organization. Sent for review.",
    "Mask": "Masked: {n} item(s) of {cats} were hidden before sending.",
    "Warn": "Warning: this email may contain {cats}. Send anyway?",
    "Allow (logged)": "Allowed and logged: low-risk {cats} detected.",
    "Allow": "",
}

class DLPPipeline:
    """Runs one or more detectors on an email and applies the Phase 1 policy."""
    def __init__(self, detectors, name=None):
        self.detectors = detectors
        self.name = name or "+".join(d.name for d in detectors)

    def analyze(self, subject, body, is_external):
        text = email_text(subject, body)
        dets, low_conf = [], False
        for det in self.detectors:
            found = det.detect(text)
            dets.extend(found)
            low_conf |= getattr(det, "last_low_confidence", False)
        cats, level, action = decide(dets, is_external, low_conf)
        return dict(categories=cats, level=level, action=action, detections=dets,
                    masked=mask(text, [d for d in dets if d.end > d.start]),
                    explanation=EXPLAIN[action].format(cats=", ".join(cats), n=len(dets)))
