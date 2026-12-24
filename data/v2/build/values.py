"""Extra value generators for v2, on top of GEN in src/dlp_data.py. Every value is obviously fictional.

GEN here is a copy of the v1 dictionary plus NEW; the v1 module is not changed. render() renders a
scenario text with both.
"""
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import dlp_data as V1  # noqa: E402

UP = string.ascii_uppercase + string.digits
MIXED = string.ascii_letters + string.digits


def _s(r, alphabet, n):
    return "".join(r.choice(alphabet) for _ in range(n))


def _digits(r, n):
    return _s(r, string.digits, n)


# ---- credentials: they look like one to a person, but never have the exact format of a provider, so that secret
# scanners such as GitHub's push protection do not take them for real (test_no_provider_shaped_secrets)
def aws_key(r): return "AKIA_FAKE_" + _s(r, UP, 12)                        # real: AKIA and 16 of A-Z0-9, no _


def aws_secret(r):
    s = _s(r, MIXED, 36)
    return f"FAKE_{s[:14]}_{s[14:30]}"                                     # real: 40 of A-Za-z0-9/+, no _


def github_token(r): return "ghp_TEST_" + _s(r, MIXED, 32)[:24]            # real: ghp_ and 36 of A-Za-z0-9, no _
def temp_code(r): return f"FAKE-{_s(r, UP, 4)}-{_s(r, UP, 4)}"


def ssh_key(r):
    lines = "\n".join(["FAKE_" + _s(r, MIXED, 44)[:24] for _ in range(3)][:2])     # far too short for a key, and _ is not base64
    return f"-----BEGIN OPENSSH PRIVATE KEY-----\n{lines}\n-----END OPENSSH PRIVATE KEY-----"


def conn_string(r):
    scheme, port = r.choice([("postgresql", 5432), ("mysql", 3306), ("mongodb", 27017), ("redis", 6379)])
    return f"{scheme}://svc_test{_digits(r, 2)}:Fake{_s(r, MIXED, 8)}@db{r.randint(1, 9)}.corp.test:{port}/{r.choice(['orders', 'billing', 'crm', 'hr', 'ledger'])}"


# ---- financial
def routing(r): return "0000" + _digits(r, 5)
def bank_account(r): return "0000" + _digits(r, 8)
def swift(r): return f"FAKE{r.choice(['US', 'GB', 'DE', 'EG'])}00"


# ---- personal
def ssn(r): return f"000-{r.randint(1, 99):02d}-{r.randint(1, 9999):04d}"
def tax_id(r): return f"00-{_digits(r, 7)}"
def driving_licence(r): return f"TEST-{_digits(r, 3)}-{_digits(r, 4)}"


# ---- business and neutral
def company(r):
    return r.choice(["Testmere", "Mockridge", "Samplewood", "Fauxbridge", "Demofield", "Placeholt", "Exemplar", "Dummerston"]) + \
        r.choice([" Industries", " Logistics", " Energy", " Holdings", " Systems", " Partners", " Foods", " Medical"])


def salary(r): return f"${r.randrange(48, 240)},{r.choice(['000', '500', '250', '750'])}"
def price(r): return f"${r.randrange(1, 95)},{r.randrange(100, 999)}"
def headcount(r): return str(r.randrange(12, 480))
def date_(r): return f"{r.randint(1, 28)} {r.choice(['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December'])}"
def month(r): return date_(r).split()[1]
def work_email(r): return f"{V1.GEN['first'](r).lower()}.{r.choice(['test', 'sample', 'demo'])}{r.randint(1, 99)}@company.test"
def hostname(r): return f"{r.choice(['app', 'web', 'db', 'build', 'mail', 'print'])}-{r.randint(1, 40):02d}.corp.test"
def ip_doc(r): return f"192.0.2.{r.randint(1, 254)}"                       # RFC 5737 documentation range
def url(r): return f"https://{r.choice(['docs', 'help', 'wiki', 'status'])}.company.test/{r.choice(['guides', 'kb', 'articles', 'pages'])}/{r.randint(100, 9999)}"
def ticket(r): return f"{r.choice(['HELP', 'OPS', 'REQ', 'BUG'])}-{r.randint(1000, 99999)}"
def po_number(r): return f"PO-{_digits(r, 6)}"
def sku(r): return f"{_s(r, string.ascii_uppercase, 3)}-{_digits(r, 4)}-{_s(r, string.ascii_uppercase, 2)}"
def booking_ref(r): return "T" + _s(r, UP, 5)
def flight(r): return f"ZZ {r.randint(100, 9999)}"
def commit_hash(r): return _s(r, "0123456789abcdef", 12)
def uuid(r): return "-".join(_s(r, "0123456789abcdef", n) for n in (8, 4, 4, 4, 12))
def long_ref(r): return "9" + _digits(r, 15)                               # 16 digits, no card network starts with 9


NEW = {f.__name__: f for f in (
    aws_key, aws_secret, github_token, temp_code, ssh_key, conn_string, routing, bank_account, swift, ssn, tax_id,
    driving_licence, company, salary, price, headcount, date_, month, work_email, hostname, ip_doc, url, ticket,
    po_number, sku, booking_ref, flight, commit_hash, uuid, long_ref)}
_clash = set(NEW) & set(V1.GEN)
assert not _clash, f"generator names already used in v1: {_clash}"
GEN = {**V1.GEN, **NEW}


def render(text, r):
    """(rendered text, [(start, end, category)]) with v1's _render and all generators. White space just inside
    [[CATEGORY: ... ]] is removed first, so that a span never starts or ends with a space."""
    text = re.sub(r"\[\[\s*([A-Z_]+)\s*:\s*(.*?)\s*\]\]", r"[[\1:\2]]", text, flags=re.S)
    old = V1._render.__globals__["GEN"]
    V1._render.__globals__["GEN"] = GEN
    try:
        return V1._render(text, r)
    finally:
        V1._render.__globals__["GEN"] = old
