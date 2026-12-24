"""High-recall screen for real emails: RegexDetector, Presidio (src/detectors.py, unchanged) and a keyword list.

A flag does not mean that an email is sensitive. Flagged emails are never used as carriers, and flagged emails in
the sample of real negatives are labelled by hand.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

PRESIDIO_THRESHOLD = 0.4       # lower than the deployed one: Presidio gives an unconfirmed phone number 0.4
KEYWORDS = re.compile(
    r"\b(confidential\w*|privileged|attorneys?|do\s+not\s+forward|not\s+public|passwords?|passwd|account\s+numbers?|"
    r"acct|ssn|social\s+security|bank(?:s|ing)?|wire[ds]?|wiring|salar(?:y|ies)|home\s+address|(?:tele)?phones?)\b", re.I)

_presidio = None


def _hits(text):
    """[(tool, rule, matched text)] of one email."""
    global _presidio
    import detectors as D
    if _presidio is None:
        _presidio = D.PresidioDetector(threshold=PRESIDIO_THRESHOLD)
    out = [("keyword", re.sub(r"\s+", " ", m.group(0).lower()), m.group(0)) for m in KEYWORDS.finditer(text)]
    out += [("regex", d.rule, text[d.start:d.end]) for d in D.RegexDetector().detect(text)]
    out += [("presidio", d.rule, text[d.start:d.end]) for d in _presidio.detect(text)]
    return out


def _chunk(texts):
    return [json.dumps(_hits(t)) for t in texts]


def screen(subjects, bodies, jobs=2, chunk=200, progress=print):
    """JSON list of hits per email ("[]" = not flagged)."""
    from concurrent.futures import ProcessPoolExecutor
    texts = [f"{s}\n{b}" for s, b in zip(subjects, bodies)]
    parts = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
    out = []
    with ProcessPoolExecutor(jobs) as pool:
        for n, part in enumerate(pool.map(_chunk, parts), 1):
            out += part
            if n % 20 == 0:
                progress(f"screened {len(out)} of {len(texts)}", flush=True)
    return pd.Series(out, dtype=object)
