"""Checks of data/v2/dlp_v2.csv and of the labelling rule that built it."""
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
import dataset as DS                                   # noqa: E402
import detectors as D                                  # noqa: E402
import dlp_data as V1                                  # noqa: E402
import render as R                                     # noqa: E402
import scenarios as SC                                 # noqa: E402

CATEGORIES = {"CREDENTIAL", "FINANCIAL", "PERSONAL_ID", "BUSINESS_CONFIDENTIAL"}
KINDS = {"sensitive", "partial", "hard_negative", "lookalike", "real_negative"}


@pytest.fixture(scope="module")
def df():
    return DS.load_dataset(V2 / "dlp_v2.csv")


@pytest.fixture(scope="module")
def injected(df):
    return df[df.source == "enron_injected"]


# ------------------------------------------------------------------ labels
@pytest.mark.parametrize("t", V1.T, ids=lambda t: t["template_id"])
def test_label_rule_is_the_one_of_v1(t):
    for seed in range(6):                              # both internal and external recipients
        e = V1.make_email(t, random.Random(seed), 1)
        cats = {s["category"] for s in json.loads(e["spans"])} - {"NON_SENSITIVE"}
        assert R.label(cats, e["is_external"], t["level"]) == (e["categories"], e["sensitivity_level"], e["expected_action"])


def test_labels_follow_from_spans_and_kind(df):
    for r in df.itertuples():
        cats = {s["category"] for s in json.loads(r.spans)}
        level = "Internal" if r.kind == "partial" else None
        assert R.label(cats, r.is_external, level) == (r.categories, r.sensitivity_level, r.expected_action), r.email_id


# ------------------------------------------------------------------ columns
def test_columns_and_types(df):
    raw = pd.read_csv(V2 / "dlp_v2.csv", keep_default_na=False, dtype=str)
    assert list(raw.columns) == R.COLUMNS
    assert raw.email_id.str.fullmatch(r"V2_\d{6}").all() and raw.email_id.is_unique
    assert set(raw.kind) == KINDS and set(raw.source) == {"enron_injected", "enron_clean", "ceas_legit"}
    assert set(raw.fold) == set("01234")
    assert set(raw.is_external) | set(raw.hand_checked) <= {"True", "False"}
    assert set(raw.sensitivity_level) <= set(V1.LEVELS) and set(raw.expected_action) <= set(V1.EXTERNAL_ACTION.values()) | set(V1.BASE_ACTION.values())
    assert {c for x in raw.categories for c in x.split("|")} <= CATEGORIES | {"NON_SENSITIVE"}
    assert set(raw.primary_category) <= CATEGORIES | {"NON_SENSITIVE"}
    assert (raw[["split", "attack_id", "parent_id", "recoverable"]] == "").all().all()
    assert (raw.template_id == raw.group_id).all()
    assert ((raw.recipient_domain == V1.COMPANY_DOMAIN) == (raw.is_external == "False")).all()
    assert (raw.body.str.strip() != "").all()


def test_cluster_ids_match_their_source(df):
    pattern = dict(enron_injected=r"SCN_\d{4}", enron_clean=r"ENRON_.+", ceas_legit=r"CEAS_.+")
    for source, g in df.groupby("source"):
        assert g.group_id.str.fullmatch(pattern[source]).all()
    inj = df[df.source == "enron_injected"]
    assert (inj.group_id == inj.scenario_id).all() and (df[df.source != "enron_injected"].scenario_id == "").all()


# ------------------------------------------------------------------ spans
def test_spans(df):
    for r in df.itertuples():
        spans = json.loads(r.spans)
        assert all(s["field"] == "body" and s["category"] in CATEGORIES for s in spans)
        assert all(0 <= s["start"] < s["end"] <= len(r.body) and r.body[s["start"]:s["end"]].strip() == r.body[s["start"]:s["end"]] != ""
                   for s in spans), r.email_id
        assert all(a["end"] <= b["start"] for a, b in zip(spans, spans[1:]))
        if r.sensitivity_level != "Public" and r.source == "enron_injected":
            assert spans, r.email_id
        if r.kind in ("hard_negative", "lookalike"):
            assert not spans and r.sensitivity_level == "Public"


def test_subject_never_holds_a_gold_span(injected):
    for r in injected.itertuples():
        for s in json.loads(r.spans):
            text = r.body[s["start"]:s["end"]]
            assert len(text) < 8 or text not in r.subject


# ------------------------------------------------------------------ folds and leakage
def test_no_cluster_scenario_carrier_or_mailbox_crosses_folds(df, injected):
    assert (df.groupby("group_id").fold.nunique() == 1).all()
    assert (injected.groupby("scenario_id").fold.nunique() == 1).all()
    assert df.carrier_id.is_unique and (df.carrier_id != "").all()          # no carrier twice, none is also a negative
    pool = V2 / "raw/enron_carriers.parquet"
    if not pool.exists():
        pytest.skip("data/v2/raw is not in the repository: carrier mailboxes cannot be checked")
    mailbox = pd.read_parquet(pool).set_index("message_id").mailbox
    boxes = pd.concat([injected.assign(box=injected.carrier_id.map(mailbox)),
                       df[df.source == "enron_clean"].assign(box=lambda d: d.group_id.str[len("ENRON_"):])])
    assert boxes.box.notna().all() and (boxes.groupby("box").fold.nunique() == 1).all()


def test_folds_are_balanced(df):
    size = df.fold.value_counts()
    assert ((size / size.mean() - 1).abs() <= 0.15).all(), size.to_dict()
    assert (pd.crosstab(df.kind, df.fold) > 0).all().all()


def test_no_near_duplicate_injected_text_across_folds(injected):
    fold = injected.groupby("scenario_id").fold.first()
    rows = [s for s in SC.load_scenarios() if s["scenario_id"] in fold.index]
    sim, _ = SC.similarities([SC.plain(s["text"]) for s in rows])
    f = fold.loc[[s["scenario_id"] for s in rows]].to_numpy()
    assert sim[f[:, None] != f[None, :]].max() <= 0.9


# ------------------------------------------------------------------ every injected value is fictional
def test_cards_and_ibans_are_reserved_values(injected):
    regex, cards, ibans = D.RegexDetector(), 0, 0
    for body in injected.body:
        for d in regex.detect(body):
            text = body[d.start:d.end]
            if d.rule == "card":
                cards += 1
                assert re.sub(r"\D", "", text) in V1.TEST_CARDS
            elif d.rule == "iban":
                ibans += 1
                assert re.sub(r"\s", "", text)[4:8] == "0000"
    assert cards > 50 and ibans > 30


# ------------------------------------------------------------------ targets of the contract
def test_size_targets(df):
    scenarios = df[df.scenario_id != ""].drop_duplicates("scenario_id")
    sensitive = scenarios[scenarios.kind == "sensitive"].primary_category.value_counts()
    assert set(sensitive.index) == CATEGORIES and (sensitive >= 80).all()
    kind = scenarios.kind.value_counts()
    assert kind["partial"] >= 30 and kind["hard_negative"] >= 80 and kind["lookalike"] >= 60
    assert (scenarios.categories.str.contains("|", regex=False)).sum() >= 20
    enron = df[df.source == "enron_clean"]
    assert len(enron) >= 1500 and enron.group_id.nunique() >= 100 and enron.group_id.value_counts().max() <= 40
