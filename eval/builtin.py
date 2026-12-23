"""Built-in registries: today's src/ code behind the contract's interfaces.

run_all.py uses PIPELINES, DEFENCES and ATTACKS from here for as long as detectors/registry.py,
defences/registry.py or attacks/registry.py does not exist.

Scores follow contract section 3: every raw score is rescaled so that the deployed threshold is 0.5,
and a combined pipeline takes the maximum of its members.
"""
import functools
import json
import logging
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd

from interfaces import ROOT, SRC, AttackSpec, DefenceSpec, PipelineSpec, _put_src_first

_put_src_first()
import attacks as A          # noqa: E402  (src/attacks.py)
import detectors as D        # noqa: E402
import evasion as V          # noqa: E402
import harden as H           # noqa: E402
import ml_detectors as M     # noqa: E402
from dataset import frame_hash  # noqa: E402

log = logging.getLogger("eval")

THRESHOLD = 0.5
SETTINGS_FILE = ROOT / "results/tables/phase3_settings.json"
REVIEW_FILE = "data/attacked/manual_review_M1_M2.csv"
C_GRID = tuple(2.0 ** k for k in range(-6, 13))
THRESHOLD_GRID = tuple(round(0.02 * k, 2) for k in range(1, 50))


def rescale(p: float, t: float) -> float:
    """Order-preserving map of a score in [0, 1] that sends the threshold t to exactly 0.5."""
    return 0.5 * p / t if p < t else 0.5 + 0.5 * (p - t) / (1 - t)


# ----------------------------------------------------------------------------- detectors with a score
# The runner calls analyze() and then score() on the same email. The slow detectors keep the raw output of
# the last text, so score() is free and the latency of analyze() is still the full cost.

class ScoredRegex(D.RegexDetector):
    def scaled_score(self, text):
        return 1.0 if self.detect(text) else 0.0


class ScoredPresidio(D.PresidioDetector):
    _last = (None, None)

    def _all(self, text):
        """Every mapped entity, also those below the deployed threshold."""
        if self._last[0] != text:
            deployed, self.threshold = self.threshold, 0.0
            try:
                self._last = (text, super().detect(text))
            finally:
                self.threshold = deployed
        return self._last[1]

    def detect(self, text):
        return [d for d in self._all(text) if d.score >= self.threshold]

    def scaled_score(self, text):
        return max((rescale(d.score, self.threshold) for d in self._all(text)), default=0.0)


class _KeepLast:
    """A fitted model that remembers the probabilities of the last input."""
    def __init__(self, model):
        self.model, self._last = model, (None, None)

    def predict_proba(self, texts):
        key = tuple(texts)
        if self._last[0] != key:
            self._last = (key, self.model.predict_proba(list(texts)))
        return self._last[1]


def _oof_one_fold(detector, texts, Y, fit_idx, score_idx, Cs):
    """Probabilities of the held-out part of one inner fold, for every C. The features do not depend on C,
    so they are computed once."""
    features = detector._build(Cs[0]).steps[0][1]
    X_fit = features.fit_transform([texts[i] for i in fit_idx])
    X_score = features.transform([texts[i] for i in score_idx])
    return [detector._build(C).steps[1][1].fit(X_fit, Y[fit_idx]).predict_proba(X_score) for C in Cs]


class WideTfidf(M.TfidfDetector):
    """TfidfDetector with the contract's wider grid, and with C and the thresholds chosen together: for every
    C, each category gets the threshold with the best out-of-fold F1 (ties: nearest 0.5), and the C with the
    best macro-F1 at those thresholds wins (ties: smallest C).

    tune_cv in src/ picks C at a fixed 0.5 instead, before any threshold is tuned, which says little about
    the deployed model. For a single C both rules are the same; the tests check this."""

    def tune_cv(self, texts, Y, groups, Cs=C_GRID, folds=5, grid=THRESHOLD_GRID, n_jobs=-1):
        from joblib import Parallel, delayed
        from sklearn.metrics import f1_score
        from sklearn.model_selection import GroupKFold
        texts, groups, grid = list(texts), np.asarray(groups), np.asarray(grid)
        splits = list(GroupKFold(n_splits=folds).split(texts, Y, groups))
        parts = Parallel(n_jobs=min(folds, 5) if n_jobs == -1 else n_jobs)(
            delayed(_oof_one_fold)(self, texts, Y, a, b, Cs) for a, b in splits)
        best = None
        for i, C in enumerate(Cs):
            oof = np.zeros(Y.shape, dtype=float)
            for (_, score_idx), probs in zip(splits, parts):
                oof[score_idx] = probs[i]
            thresholds, f1s = {}, []
            for j, c in enumerate(D.CATEGORIES):
                scores = np.array([f1_score(Y[:, j], (oof[:, j] >= t).astype(int), zero_division=0) for t in grid])
                ties = grid[scores >= scores.max() - 1e-9]
                thresholds[c] = float(ties[np.argmin(np.abs(ties - 0.5))])
                f1s.append(scores.max())
            f1 = float(np.mean(f1s))
            if best is None or f1 > best[0] + 1e-9:
                best = (f1, C, oof, thresholds)
        self.oof_macro_f1_, self.C, self.oof_, self.thresholds = best
        self.edges_ = [f"C={self.C:g}"] if self.C in (min(Cs), max(Cs)) else []
        self.edges_ += [f"threshold {c}={t:g}" for c, t in self.thresholds.items() if t in (grid[0], grid[-1])]
        self.model = _KeepLast(self._build(self.C).fit(texts, Y))
        return self

    def scaled_score(self, text):
        p = self.model.predict_proba([text])[0]
        return max(rescale(float(p[j]), self.thresholds[c]) for j, c in enumerate(D.CATEGORIES))


class ScoredTagger(M.SpanTagger):
    _last, _fitted = (None, None), False

    def fit(self, *args, **kwargs):
        self._fitted = False                # the weights change, so nothing may be remembered
        history = super().fit(*args, **kwargs)
        self._last, self._fitted = (None, None), True
        return history

    def predict_spans(self, text):
        if not self._fitted:
            return super().predict_spans(text)
        if self._last[0] != text:
            self._last = (text, super().predict_spans(text))
        return self._last[1]

    def scaled_score(self, text):
        return max((rescale(s[3], self.min_score) for s in self.predict_spans(text)), default=0.0)


# ----------------------------------------------------------------------------- analyzers
class ScoredPipeline(D.DLPPipeline):
    threshold = THRESHOLD

    def score(self, subject, body):
        text = D.email_text(subject, body)
        return float(max(d.scaled_score(text) for d in self.detectors))


class ScoredNorm(H.NormPipeline):
    """NormPipeline whose score also sees the normalised email. Spans refer to the normalised text."""
    @property
    def threshold(self):
        return self.pipe.threshold

    def score(self, subject, body):
        return self.pipe.score(self.norm(subject or ""), self.norm(body))


def _normalised(analyzer):
    return ScoredNorm(analyzer) if hasattr(analyzer, "score") else H.NormPipeline(analyzer)


# ----------------------------------------------------------------------------- training
class _Recent:
    """Keeps the last few results of an expensive step, so that pipelines and defences that need the same
    model on the same rows (tagger, regex+tagger, ... ; none and norm) train it once."""
    def __init__(self, size):
        self.size, self.items = size, OrderedDict()

    def get(self, key, make):
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        while len(self.items) >= self.size:
            self.items.popitem(last=False)
        self.items[key] = make()
        return self.items[key]


_tfidfs, _taggers, _attacked_copies = _Recent(3), _Recent(2), _Recent(1)


def _key(*frames):
    return tuple(None if f is None else frame_hash(f) for f in frames)


def _label_matrix(df):
    return np.array([[int(c in s.split("|")) for c in D.CATEGORIES] for s in df["categories"]])


def _fit_tfidf(train, val, seed):
    # tune_cv does its own grouped CV, so it gets all training-fold rows, as in notebook 03
    rows = train if val is None else pd.concat([train, val], ignore_index=True)
    texts = [D.email_text(s, b) for s, b in zip(rows["subject"], rows["body"])]
    det = WideTfidf(seed=seed).tune_cv(texts, _label_matrix(rows), rows["template_id"].values)
    log.info("tfidf: %d rows, C=%g, thresholds %s", len(rows), det.C, det.thresholds)
    if det.edges_:
        log.warning("tfidf: chosen at the edge of the grid: %s", ", ".join(det.edges_))
    return det


def _fit_tagger(train, val, seed):
    if val is None or not len(val):
        raise ValueError("the tagger needs an inner validation set for early stopping")
    # as notebook 06: an attacked copy of a sensitive email whose span is lost cannot train a span tagger
    usable = lambda d: d[(d["spans"] != "[]") | (d["sensitivity_level"] == "Public")].to_dict("records")
    tagger = ScoredTagger("roberta-base", max_len=256, stride=64, seed=seed)
    tagger.fit(usable(train), usable(val), epochs=8, lr=3e-5, bs=16, patience=3, log=lambda m: log.info("tagger: %s", m))
    return tagger


@functools.lru_cache(maxsize=1)
def _presidio():
    return ScoredPresidio(threshold=json.loads(SETTINGS_FILE.read_text())["presidio_threshold"])


def _member(name, train, val, seed):
    if name == "regex":
        return ScoredRegex()
    if name == "presidio":
        return _presidio()
    if name == "tfidf":      # the solver (lbfgs) and the folds are deterministic: no seed in the key
        return _tfidfs.get(_key(train, val), lambda: _fit_tfidf(train, val, seed))
    return _taggers.get((seed, *_key(train, val)), lambda: _fit_tagger(train, val, seed))


def _pipeline(name, mapped=tuple(D.CATEGORIES)):
    members = name.split("+")

    def build(train_df, val_df, seed, cfg):
        return ScoredPipeline([_member(m, train_df, val_df, seed) for m in members], name)

    return PipelineSpec(name, build, trainable=bool({"tfidf", "tagger"} & set(members)),
                        needs_gpu="tagger" in members, mapped_categories=mapped)


PIPELINES = {s.name: s for s in [
    _pipeline("regex"),
    _pipeline("presidio", tuple(c for c in D.CATEGORIES if c in D.PRESIDIO_MAP.values())),
    _pipeline("tfidf"),
    _pipeline("tagger"),
    _pipeline("regex+presidio"),
    _pipeline("regex+tagger"),
    _pipeline("regex+tagger+tfidf"),
]}


# ----------------------------------------------------------------------------- defences
def _with_attacked_copies(train, val):
    """Training and inner validation rows plus their attacked copies, with the settings of notebook 06."""
    def make():
        union = lambda df, seed, k: pd.concat([df, H.generate_attacked(df, seed=seed, k=k)], ignore_index=True)
        out = union(train, 0, 3), (None if val is None else union(val, 1, 2))
        log.info("adv: training rows %d -> %d", len(train), len(out[0]))
        return out
    return _attacked_copies.get(_key(train, val), make)


def _none(spec, train_df, val_df, seed, cfg):
    return spec.build(train_df, val_df, seed, cfg)


def _norm(spec, train_df, val_df, seed, cfg):
    return _normalised(spec.build(train_df, val_df, seed, cfg))


def _adv(spec, train_df, val_df, seed, cfg):
    return spec.build(*_with_attacked_copies(train_df, val_df), seed, cfg)


def _norm_adv(spec, train_df, val_df, seed, cfg):
    train, val = _with_attacked_copies(train_df, val_df)
    train, dropped = H.normalize_rows(train)
    if val is not None:
        val, dropped_val = H.normalize_rows(val)
        dropped += dropped_val
    log.info("norm+adv: %d rows left out of training (span not found after normalising)", dropped)
    return _normalised(spec.build(train, val, seed, cfg))


DEFENCES = {s.name: s for s in [
    DefenceSpec("none", _none, trainable_only=False),
    DefenceSpec("norm", _norm, trainable_only=False),
    DefenceSpec("adv", _adv, trainable_only=True),
    DefenceSpec("norm+adv", _norm_adv, trainable_only=True),
]}


# ----------------------------------------------------------------------------- attacks
MANUAL = ("M1", "M2")                       # scored only where both reviewers marked them recoverable
NOT_HUMAN_DECODABLE = ("E1", "E2", "H2")    # Base64, reversed text, split Base64

ATTACKS = {a: AttackSpec(a, V.GROUP[a[0]], None if a in MANUAL else fn, list(strengths),
                         split="heldout_v1" if a in A.HELD_OUT else "train",
                         human_decodable=a not in NOT_HUMAN_DECODABLE,
                         file=REVIEW_FILE if a in MANUAL else None)
           for a, (fn, strengths) in A.ATTACKS.items()}
ADAPTIVE = {}
