"""The built-in registries give today's behaviour, plus scores that agree with the decision."""
import random

import numpy as np
import pandas as pd
import pytest

import builtin as B
import dataset as DS
import detectors as D
import harden as H
import ml_detectors as M


@pytest.fixture(scope="module")
def split(small):
    folds = DS.assign_folds(small)
    return (*DS.inner_split(small[folds != 0], seed=0), small[folds == 0].reset_index(drop=True))


@pytest.fixture(autouse=True)
def short_grid(monkeypatch):
    """Three values of C are enough here; the full grid runs in the smoke run."""
    monkeypatch.setattr(B.WideTfidf.tune_cv, "__defaults__", ((1, 16, 256), 5, B.THRESHOLD_GRID, -1))


def agreement(analyzer, df):
    same = [(analyzer.score(r.subject, r.body) >= analyzer.threshold)
            == (analyzer.analyze(r.subject, r.body, r.is_external)["level"] != "Public") for r in df.itertuples()]
    return np.mean(same)


def test_rescale():
    rng = random.Random(0)
    for t in B.THRESHOLD_GRID:
        ps = sorted([0.0, t, 1.0] + [rng.random() for _ in range(500)])
        out = [B.rescale(p, t) for p in ps]
        assert out == sorted(out) and 0 <= out[0] and out[-1] <= 1
        assert [q >= 0.5 for q in out] == [p >= t for p in ps]


def test_grids_are_the_contracts():
    assert B.C_GRID[0] == 2 ** -6 and B.C_GRID[-1] == 2 ** 12 and len(B.C_GRID) == 19
    assert B.THRESHOLD_GRID[0] == 0.02 and B.THRESHOLD_GRID[-1] == 0.98 and len(B.THRESHOLD_GRID) == 49


def _texts_and_labels(split):
    rows = pd.concat(split[:2], ignore_index=True)
    return [D.email_text(s, b) for s, b in zip(rows.subject, rows.body)], B._label_matrix(rows), rows.template_id.values


@pytest.mark.parametrize("C", [1, 16])
def test_wide_tfidf_equals_src_for_one_C(split, C):
    data = _texts_and_labels(split)
    old = M.TfidfDetector().tune_cv(*data, Cs=(C,))
    new = B.WideTfidf().tune_cv(*data, Cs=(C,), grid=np.arange(0.10, 0.91, 0.05))
    assert new.C == old.C and new.thresholds == old.thresholds
    np.testing.assert_allclose(new.oof_, old.oof_, atol=1e-9)
    for text in data[0][:20]:
        assert [(d.category, round(d.score, 9)) for d in new.detect(text)] == \
               [(d.category, round(d.score, 9)) for d in old.detect(text)]


def test_C_and_thresholds_are_chosen_together(split):
    data, Cs = _texts_and_labels(split), (1 / 64, 1, 256)
    alone = [B.WideTfidf().tune_cv(*data, Cs=(C,)) for C in Cs]
    both = B.WideTfidf().tune_cv(*data, Cs=Cs)
    best = max(alone, key=lambda d: d.oof_macro_f1_)
    assert (both.C, both.thresholds) == (best.C, best.thresholds)
    from sklearn.metrics import f1_score
    said = both.oof_ >= np.array([both.thresholds[c] for c in D.CATEGORIES])
    assert both.oof_macro_f1_ == pytest.approx(f1_score(data[1], said.astype(int), average="macro"))


def test_regex_same_as_src_and_score_agrees(v1):
    ours, src = B.PIPELINES["regex"].build(None, None, 42, {}), D.DLPPipeline([D.RegexDetector()])
    for r in v1.itertuples():
        assert ours.analyze(r.subject, r.body, r.is_external) == src.analyze(r.subject, r.body, r.is_external)
    assert agreement(ours, v1) == 1.0


@pytest.mark.parametrize("defence", ["none", "norm", "adv", "norm+adv"])
def test_tfidf_with_every_defence(split, defence):
    train, val, test = split
    analyzer = B.DEFENCES[defence].wrap(B.PIPELINES["tfidf"], train, val, 42, {})
    assert analyzer.threshold == 0.5
    assert agreement(analyzer, test) == 1.0
    if "norm" in defence:       # a zero-width space inside every word changes nothing after normalising
        r = test[test["sensitivity_level"] == "Restricted"].iloc[0]
        assert analyzer.score(r["subject"], r["body"].replace("a", "a\u200b")) == analyzer.score(r["subject"], r["body"])


def test_presidio_same_as_src_and_score_agrees(v1):
    pytest.importorskip("presidio_analyzer")
    ours = B.PIPELINES["presidio"].build(None, None, 42, {})
    src = D.DLPPipeline([D.PresidioDetector(threshold=0.7)])
    assert ours.detectors[0].threshold == 0.7
    rows = v1.sample(80, random_state=0)
    for r in rows.itertuples():
        a, b = (p.analyze(r.subject, r.body, r.is_external) for p in (ours, src))
        assert (a["level"], a["masked"]) == (b["level"], b["masked"])
    assert agreement(ours, rows) == 1.0
    assert B.PIPELINES["presidio"].mapped_categories == ("FINANCIAL", "PERSONAL_ID")


class FakeTagger(B.ScoredTagger):
    """ScoredTagger without the transformer: the raw spans come from `spans`."""
    def __init__(self, spans):
        self.min_score, self.raw, self.calls, self.last_low_confidence = 0.5, spans, 0, False


@pytest.fixture
def fake_transformer(monkeypatch):
    def predict_spans(self, text):
        self.calls += 1
        return self.raw
    monkeypatch.setattr(M.SpanTagger, "predict_spans", predict_spans)
    monkeypatch.setattr(M.SpanTagger, "fit", lambda self, *a, **k: [self.predict_spans("x"), self.predict_spans("x")])


@pytest.mark.parametrize("prob,flagged", [(0.49, False), (0.5, True), (0.9, True)])
def test_tagger_and_combined_scores(fake_transformer, prob, flagged):
    tagger = FakeTagger([(0, 4, "CREDENTIAL", prob)])
    for members in ([tagger], [B.ScoredRegex(), tagger]):
        pipe = B.ScoredPipeline(members)
        assert (pipe.analyze("plain", "words", False)["level"] != "Public") is flagged
        assert (pipe.score("plain", "words") >= pipe.threshold) is flagged
    assert B.ScoredPipeline([B.ScoredRegex(), tagger]).score("", "SSN 123-45-6789") == 1.0


def test_tagger_remembers_only_after_training(fake_transformer):
    tagger = FakeTagger([])
    tagger.fit([], [])
    assert tagger.calls == 2        # evaluated twice on the same text while the weights change
    tagger.predict_spans("x"), tagger.predict_spans("x")
    assert tagger.calls == 3


def test_same_rows_are_trained_once(split, monkeypatch):
    train, val, _ = split
    fits = []
    monkeypatch.setattr(B, "_tfidfs", B._Recent(3))
    monkeypatch.setattr(B, "_fit_tfidf", lambda *a: fits.append(1) or B.ScoredRegex())
    for defence in ("none", "norm"):
        for seed in (42, 13):
            B.DEFENCES[defence].wrap(B.PIPELINES["tfidf"], train, val, seed, {})
    assert len(fits) == 1
    B.PIPELINES["tfidf"].build(train.iloc[1:], val, 42, {})
    assert len(fits) == 2


def test_adversarial_rows_come_from_training_rows_and_attacks(split):
    train, val, test = split
    new_train, new_val = B._with_attacked_copies(train, val)
    for clean, both in ((train, new_train), (val, new_val)):
        copies = both.iloc[len(clean):]
        assert len(copies) and set(copies["parent_id"]) <= set(clean["email_id"])
        assert not set(copies["template_id"]) & set(test["template_id"])
        used = set(copies["attack_id"].str.split("_").str[0])
        assert used <= {a for a, s in B.ATTACKS.items() if s.split == "train" and s.fn is not None}


def test_registry_entries():
    assert set(B.PIPELINES) == {"regex", "presidio", "tfidf", "tagger", "regex+presidio", "regex+tagger", "regex+tagger+tfidf"}
    assert {n for n, s in B.PIPELINES.items() if s.needs_gpu} == {"tagger", "regex+tagger", "regex+tagger+tfidf"}
    assert {n for n, s in B.PIPELINES.items() if not s.trainable} == {"regex", "presidio", "regex+presidio"}
    assert {n for n, s in B.DEFENCES.items() if s.trainable_only} == {"adv", "norm+adv"}
    assert len(B.ATTACKS) == 18
    assert {a for a, s in B.ATTACKS.items() if s.split == "heldout_v1"} == {"C5", "E4", "S3", "M3", "H1"}
    assert {a for a, s in B.ATTACKS.items() if not s.human_decodable} == {"E1", "E2", "H2"}
    assert {a for a, s in B.ATTACKS.items() if s.fn is None and s.file} == {"M1", "M2"}
    assert set(H.TRAIN_ATTACKS) == {a for a, s in B.ATTACKS.items() if s.split == "train" and s.fn is not None}
