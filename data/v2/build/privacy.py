"""Replace real people's private details with fictional values before anything is written.

privacy_fixes.json holds one entry per email: its id, the real email it came from and, per detail, the field, the
character offsets in the cleaned real email, the kind and the category. It never holds a real value: those are only in
data/v2/raw/, which is not in the repository.

  mask     the values are replaced, get gold spans, and the email gets the label that follows from them
  replace  the real email is swapped for another one: the carrier of an injected scenario, whose label belongs to the
           scenario, or a negative that cannot be masked cleanly
"""
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import values as VAL  # noqa: E402

FILE = HERE / "privacy_fixes.json"
NOTE = "real values replaced with fictional ones"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
G = VAL.GEN


def load():
    return json.loads(FILE.read_text(encoding="utf-8")) if FILE.exists() else {}


def _digits_into(shape, digits):
    """`shape` with its digits replaced one by one, so that the separators stay."""
    it = iter(digits)
    return re.sub(r"\d", lambda _: next(it), shape)


def _phone(old, r):
    n = len(re.sub(r"\D", "", old))
    last = f"01{r.randint(0, 99):02d}"
    if n == 7: return _digits_into(old, "555" + last)
    if n == 10: return _digits_into(old, r.choice(["212", "312", "415"]) + "555" + last)
    if n == 11 and "1" == re.sub(r"\D", "", old)[0]: return _digits_into(old, "1" + r.choice(["212", "312", "415"]) + "555" + last)
    if old.startswith("011 44"): return f"011 44 20 7946 0{r.randint(0, 999):03d}"             # Ofcom's numbers for drama
    if n == 11 and old.startswith("+46"): return _digits_into(old, f"46701740{r.randint(605, 699)}")   # PTS's, Sweden
    if old.startswith("0033/6/"): return _digits_into(old, f"003363998{r.randint(0, 9999):04d}")        # ARCEP's, France
    raise ValueError("no fictional format for this phone number")


def _address(old, r):
    street, city = G["address"](r).split(", ", 1)
    if not re.search(r"\d{5}\s*$", old):
        return street
    state = "Texas" if "Texas" in old else "TX"
    return f"{street}{chr(10) if chr(10) in old else ', '}{city}, {state} 00000"


class Faker:
    """Fictional values for one email. The parts of a person's name and birth date stay consistent within it."""

    def __init__(self, email_id):
        self.r = random.Random(f"privacy/{email_id}")
        self.first, self.middle = self.r.sample(VAL.V1.FIRST, 2)
        self.last = self.r.choice(VAL.V1.LAST)
        self.month, self.day = self.r.randint(1, 12), self.r.randint(1, 28)
        self.known = {}

    def __call__(self, kind, old):
        """The same real value always gets the same fictional one."""
        if (kind, old) not in self.known:
            self.known[kind, old] = self._new(kind, old)
        return self.known[kind, old]

    def _new(self, kind, old):
        r = self.r
        n = len(re.sub(r"\D", "", old))
        if kind == "phone": return _phone(old, r)
        if kind == "address": return _address(old, r)
        if kind == "postcode": return "ZZ1"
        if kind == "apartment": return str(r.randint(1, 99))
        if kind == "chat_number": return "000" + VAL._digits(r, n - 3)
        if kind == "place": return "Placeholder Park"
        if kind == "school": return "Placeholder High School"
        if kind == "personal_email": return G["personal_email"](r)
        if kind == "password": return G["password"](r)
        if kind == "username": return G["username"](r)
        if kind == "ssn": return G["ssn"](r)
        if kind == "loan_number": return "0000" + VAL._digits(r, n - 4)
        if kind == "account_number": return _digits_into(old, "0000" + VAL._digits(r, n - 4))
        if kind == "vin": return "TEST" + VAL._digits(r, 13)
        if kind == "pay": return f"${r.randrange(50, 95)}k"
        if kind == "full_name": return f"{self.first} {self.middle} {self.last}"
        if kind == "middle_name": return self.middle
        if kind == "birth_date": return f"{self.month}/{self.day}/{old.rsplit('/', 1)[1]}"
        if kind == "birthday": return f"{MONTHS[self.month - 1]} {self.day}"
        raise ValueError(kind)


def mask(email_id, subject, body, details):
    """(subject, body, gold spans over the replaced values in the body)."""
    fake, text, spans = Faker(email_id), dict(subject=subject, body=body), []
    for field in text:
        out, at = "", 0
        for d in sorted((d for d in details if d["field"] == field), key=lambda d: d["start"]):
            old = text[field][d["start"]:d["end"]]
            new = fake(d["kind"], old)
            if new == old or not old.strip():
                raise ValueError(f"{email_id}: nothing replaced at {field} {d['start']}")
            out += text[field][at:d["start"]]
            if field == "body":
                spans.append(dict(field="body", start=len(out), end=len(out) + len(new), category=d["category"]))
            out, at = out + new, d["end"]
        text[field] = out + text[field][at:]
    return text["subject"], text["body"], spans


def real_values(fixes, raw):
    """[(email_id, detail, real value)], read from the raw emails: `raw` is {carrier_id: (subject, body)}."""
    out = []
    for email_id, f in fixes.items():
        subject, body = raw[f["carrier_id"]]
        out += [(email_id, d, (subject if d["field"] == "subject" else body)[d["start"]:d["end"]]) for d in f["details"]]
    return out


def raw_emails(raw_dir):
    import pandas as pd
    out = {}
    for name, key in (("enron_negatives", "message_id"), ("enron_carriers", "message_id"), ("ceas_negatives", "row")):
        d = pd.read_parquet(Path(raw_dir) / f"{name}.parquet")
        out.update(zip(d[key], zip(d.subject, d.body)))
    return out


def pattern(value):
    """Finds the value whatever stands between its letters and digits: other separators, line breaks or a JSON \\n."""
    return re.compile(r"(?<![A-Za-z0-9])" + r"(?:\\[nrt]|[\W_]){0,6}".join(map(re.escape, re.findall(r"[A-Za-z]+|\d+", value))) + r"(?![A-Za-z0-9])", re.I)
