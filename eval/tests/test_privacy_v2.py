"""No real person's private details in data/v2 (the values are read from data/v2/raw at test time and never printed), and
no value in the exact format of a cloud or code provider."""
import json
import random
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "data/v2"
sys.path.insert(0, str(V2 / "build"))
import hand_check as HC                                # noqa: E402
import privacy as P                                    # noqa: E402
import reading_aid as RA                               # noqa: E402
import values as VAL                                   # noqa: E402
import xlsx                                            # noqa: E402

FIXES = P.load()
needs_raw = pytest.mark.skipif(not (V2 / "raw/enron_carriers.parquet").exists(), reason="data/v2/raw is not in the repository")
SHEETS = [V2 / "hand_check" / f"{n}.{e}" for n in ("sheet", "sheet_reviewer2") for e in ("csv", "xlsx")]


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(V2 / "dlp_v2.csv", keep_default_na=False, dtype=str).set_index("email_id")


@pytest.fixture(scope="module")
def real():
    return P.real_values(FIXES, P.raw_emails(V2 / "raw"))


def cells(path):
    return xlsx.read(path) if path.suffix == ".xlsx" else pd.read_csv(path, keep_default_na=False, dtype=str, encoding="utf-8-sig")


def texts():
    """(path, text) of every file under data/v2 except raw/, spreadsheets unpacked."""
    files = [p for p in V2.rglob("*") if p.is_file() and "raw" not in p.relative_to(V2).parts and "__pycache__" not in p.parts
             and not p.name.startswith("~$")]           # the lock file of an open Excel sheet
    assert set(SHEETS) | {V2 / "dlp_v2.csv"} <= set(files)
    for path in files:
        yield path, "\n".join(cells(path).to_numpy().ravel()) if path.suffix == ".xlsx" else path.read_text(encoding="utf-8", errors="replace")


@needs_raw
def test_real_values_appear_in_no_file(real):
    found = []
    for path, text in texts():
        found += [(path.name, e, d["kind"]) for e, d, value in real if d.get("scan") != "row" and P.pattern(value).search(text)]
    assert not found                                    # file, email and kind of detail, not the value


def test_no_stated_home_address_outside_the_gold_spans(df):
    """"This is my correct address." and the like, followed by a number: the detectors do not know every address format."""
    cue = re.compile(r"(?i)\b(?:my|our|his|her|their)\s+(?:\w+\s+)?address\b(?! book)[^\w@]{1,20}\d+ |\b(?:i|we) live at \d|\bmy (?:house|apartment|apt) is (?:at )?\d")
    assert cue.search("This is  my correct address.\n\n12 100 9a St. NW")
    found = []
    for e, body, spans in zip(df.index, df.body, df.spans):
        gold = [(s["start"], s["end"]) for s in json.loads(spans)]
        found += [e for m in cue.finditer(body) if not any(a < m.end() + 1 and m.start() < b for a, b in gold)]
    assert not found


@needs_raw
def test_common_words_are_gone_from_their_own_email(real, df):
    """First names, a birthday or a place also occur in other emails, so they are looked for in their own email only."""
    tables = [df] + [cells(p).set_index("email_id") for p in SHEETS]
    found = [(e, d["kind"]) for e, d, value in real for t in tables if e in t.index
             for c in ("subject", "body", "highlighted") if c in t and P.pattern(value).search(t.loc[e, c])]
    assert not found


@needs_raw
def test_the_search_finds_the_values_in_the_raw_emails(real):
    raw = P.raw_emails(V2 / "raw")
    assert len(real) > 60 and all(P.pattern(v).search("\n".join(raw[FIXES[e]["carrier_id"]])) for e, _, v in real)
    for _, d, v in real:                                # other separators do not hide a number
        if d["kind"] in ("phone", "ssn", "loan_number"):
            assert P.pattern(v).search(re.sub(r"[^\w]", ".", v)) and P.pattern(v).search(re.sub(r"\D", "", v)), d["kind"]


def test_the_fix_file_holds_places_not_values():
    for e, f in FIXES.items():
        assert set(f) <= {"action", "carrier_id", "replacement", "primary_category", "level", "details"}, e
        for d in f["details"]:
            assert set(d) <= {"field", "start", "end", "kind", "category", "scan"} and isinstance(d["start"], int) and isinstance(d["end"], int)


def test_masked_emails_are_labelled_and_say_so(df):
    masked = {e for e, f in FIXES.items() if f["action"] == "mask"}
    assert set(df.index[df.label_note == P.NOTE]) == masked
    for e in masked:
        r = df.loc[e]
        spans = json.loads(r.spans)
        assert r.kind in ("sensitive", "partial") and r.scenario_id == "" and len(spans) == sum(d["field"] == "body" for d in FIXES[e]["details"])
        assert r.categories == "|".join(sorted({s["category"] for s in spans})) and r.primary_category in r.categories
    assert not set(df.carrier_id) & {f["carrier_id"] for f in FIXES.values() if f["action"] == "replace"}


def test_new_values_are_fictional(df):
    shape = dict(phone=r"\+?1?[ ]?\(?(?:212|312|415)\)?\W{0,2}555\W01\d\d|555-01\d\d|011 44 20 7946 0\d{3}|\+46 70-174 06\d\d|0033/6/3998\d{4}",
                 address=r"\d+ [A-Z]\w+ \w+(?:[,\n] ?[\w ]+, (?:TX|Texas) 00000)?", personal_email=r"[\w.]+@example\.com", ssn=r"000-\d\d-\d{4}",
                 loan_number=r"0000\d+", account_number=r"0000-\d+", vin=r"TEST\d{13}", username=r"TEST_USER_\d+",
                 chat_number=r"000\d+", apartment=r"\d\d?", postcode="ZZ1", place="Placeholder Park")
    for e, f in FIXES.items():
        if f["action"] == "mask":
            details = sorted((d for d in f["details"] if d["field"] == "body"), key=lambda d: d["start"])
            for d, s in zip(details, json.loads(df.loc[e, "spans"])):
                if d["kind"] in shape:
                    assert re.fullmatch(shape[d["kind"]], df.loc[e, "body"][s["start"]:s["end"]]), (e, d["kind"])


# ------------------------------------------------------------------ secret scanners
PROVIDER = {
    "aws key id": r"(?<![A-Za-z0-9])(?:AKIA|ASIA|ABIA|ACCA)[A-Z0-9]{16}(?![A-Za-z0-9])",
    "github token": r"\bgh[pousr]_[A-Za-z0-9]{36,}|\bgithub_pat_[A-Za-z0-9_]{60,}",
    "slack token": r"\bxox[abeoprs]-[A-Za-z0-9-]{10,}",
    "stripe key": r"\b[srp]k_live_[A-Za-z0-9]{16,}",
    "google key": r"\bAIza[A-Za-z0-9_-]{35}",
    "openai or anthropic key": r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]*T3BlbkFJ[A-Za-z0-9_-]+|\bsk-ant-[A-Za-z0-9_-]{20,}",
    "jwt": r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:\\n|\s|[A-Za-z0-9+/=_-](?!----END)){64,}",
}
AWS_SECRET = re.compile(r"(?<![A-Za-z0-9/+=])[A-Za-z0-9/+]{40}(?![A-Za-z0-9/+=])")


def provider_shaped(text):
    out = [name for name, rx in PROVIDER.items() if re.search(rx, text)]
    near = any(re.search(r"(?i)aws|secret|key", text[max(0, m.start() - 300):m.end() + 300]) for m in AWS_SECRET.finditer(text))
    return out + ["aws secret key"] * near


def test_no_provider_shaped_secrets():
    found = [(path.name, name) for path, text in texts() for name in provider_shaped(text)]
    assert not found                                    # file and provider, not the value


def test_the_scan_knows_the_real_formats():
    """Values with the real format, put together here so that no file holds one."""
    b = "aB3dE5gH7j" * 40
    real = {"aws key id": "AKIA" + "Q7" * 8, "github token": "ghp_" + b[:36], "slack token": "xoxb-" + "1" * 12, "stripe key": "sk_live_" + b[:24],
            "google key": "AIza" + b[:35], "openai or anthropic key": "sk-ant-" + b[:40], "jwt": ".".join(["eyJ" + b[:20], "eyJ" + b[:20], b[:20]]),
            "private key": "-----BEGIN OPENSSH PRIVATE " + "KEY-----\n" + b[:300], "aws secret key": "secret: " + b[:40]}
    assert set(real) == set(PROVIDER) | {"aws secret key"}
    for name, value in real.items():
        assert name in provider_shaped(f"see {value} here")


@pytest.mark.parametrize("name", ["aws_key", "aws_secret", "github_token", "ssh_key", "conn_string", "temp_code", "api_key", "token", "password"])
def test_generators_are_never_provider_shaped(name):
    for seed in range(300):
        assert not provider_shaped("aws secret key: " + VAL.GEN[name](random.Random(seed)))


# ------------------------------------------------------------------ the sheets
def test_sheet_priorities():
    s = cells(V2 / "hand_check/sheet.csv")
    ids = json.loads((V2 / "hand_check/sample.json").read_text())
    must_read = s.email_id.isin(ids["sample"]) | ~s.proposed_label.isin(["", "NON_SENSITIVE"]) | s.reason.str.contains("Borderline")
    assert ((s.priority == "A") == must_read).all() and set(ids["sample"]) <= set(s.email_id)
    for p in ("B", "C"):
        g = s[s.priority == p]
        assert (g.proposed_label == "NON_SENSITIVE").all() and (g.spot_check == "True").sum() == -(-len(g) // 4)
        assert set(g.spot_check) == {"True", "False"}
    assert (s.spot_check[s.priority == "A"] == "").all() and s.priority.is_monotonic_increasing
    second = cells(V2 / "hand_check/sheet_reviewer2.csv")
    assert list(second.columns) == HC.COLUMNS and set(second.email_id) == set(ids["second_reviewer"]) and len(second) == 60


@pytest.mark.parametrize("p, other", [("B", "C"), ("C", "B")])
def test_summary_allows_bulk_confirmation_only_after_clean_spot_checks(p, other):
    s = cells(V2 / "hand_check/sheet.csv").assign(label_ok="")
    key, spot = f"priority_{p.lower()}", (s.spot_check == "True") & (s.priority == p)
    assert not HC.summarise(s)[key]["bulk_confirmation_allowed"]
    filled = s.assign(label_ok=spot.map({True: "True", False: ""}))
    good = HC.summarise(filled)
    assert good[key]["bulk_confirmation_allowed"] and good[key]["spot_check_error_rate"] == 0 and not good[key]["must_read_all"]
    assert good[key]["read"] + good[key]["confirmed_in_bulk"] == (s.priority == p).sum()
    assert not good[f"priority_{other.lower()}"]["bulk_confirmation_allowed"]        # B and C are decided separately
    filled.loc[filled.index[spot][0], "label_ok"] = "False"
    bad = HC.summarise(filled)[key]
    assert bad["must_read_all"] and not bad["bulk_confirmation_allowed"] and bad["confirmed_in_bulk"] == 0 and bad["spot_check_error_rate"] > 0


def test_flags_only_order_the_rows():
    hc = V2 / "hand_check"
    sheet, flags, copy = cells(hc / "sheet.csv"), cells(hc / "ai_flags.csv"), xlsx.read(hc / "sheet_with_flags.xlsx")
    assert list(flags.columns) == ["email_id", "priority", "ai_doubt", "ai_suggested_categories", "ai_reason"]
    assert list(flags.email_id) == list(sheet.email_id) and list(flags.priority) == list(sheet.priority)
    assert flags.ai_reason.ne("").all() and flags.ai_doubt.isin(RA.DOUBT).all()
    assert list(copy.columns) == list(sheet.columns) + ["ai_doubt", "ai_reason"]
    rank = list(zip(copy.priority, copy.ai_doubt.map(RA.DOUBT.index)))
    assert rank == sorted(rank)
    same = [c for c in sheet.columns if c not in ("label_ok", "meaning_ok", "correct_categories", "note")]
    by_id = lambda d: d[same].sort_values("email_id").reset_index(drop=True)
    assert by_id(copy).equals(by_id(xlsx.read(hc / "sheet.xlsx")))
    summary = json.loads((hc / "summary.json").read_text())
    assert "ai_" not in json.dumps(summary) and "ai_flags" not in (V2 / "build/hand_check.py").read_text()


def test_subsamples_are_fixed_nested_and_proportional():
    hc = V2 / "hand_check"
    s, sub = json.loads((hc / "sample.json").read_text()), json.loads((hc / "subsample.json").read_text())
    rows = cells(hc / "sheet.csv")
    rows = rows[rows.email_id.isin(s["sample"])]
    drawn = RA.draw(rows, set(s["second_reviewer"]), RA.SIZES, HC.SEED)
    assert {str(n): ids for n, ids in drawn.items()} == {k: v for k, v in sub.items() if k != "seed"} and sub["seed"] == HC.SEED
    inner = set(s["second_reviewer"])
    for n in RA.SIZES:
        ids = set(sub[str(n)])
        assert len(ids) == n and inner <= ids <= set(s["sample"])
        kinds = rows[rows.email_id.isin(ids)].kind.value_counts()
        assert ((kinds - rows.kind.value_counts() / len(rows) * n).abs() < 1).all()
        inner = ids
