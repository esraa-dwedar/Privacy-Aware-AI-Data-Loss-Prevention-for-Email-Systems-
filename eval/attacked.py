"""Attacked emails (contract section 5): generated and file-based attacks, and the label-only oracle that
adaptive attacks query."""
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from interfaces import ROOT, _put_src_first

_put_src_first()
import attacks as A     # noqa: E402  (src/attacks.py)
import harden as H      # noqa: E402

log = logging.getLogger("eval")

ATTACK_SEED = 42        # as notebook 04, so v1 gives the attacked emails of Phase 5 again
COLUMNS = ["email_id", "parent_id", "attack_id", "strength", "subject", "body", "spans", "recoverable"]
COUNTS = ["attack_id", "strength", "generated", "unchanged", "not_recoverable", "needs_judging", "scored"]


def _true(series):
    return series.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def verified(attack_id, result, row) -> bool | None:
    """Can the secret be read back? None = a person or a judge has to say.

    The attacks of src/attacks.py are checked with harden.verify, not with their own claim. A row counts
    if the secret comes back under the original normaliser or under normalize_v2: Phase 6 showed that the
    first one fails on multi-word secrets that are readable. Other attacks report their own check."""
    if result.recoverable is None:
        return None
    if attack_id not in A.ATTACKS:
        return bool(result.recoverable)
    secrets = A._secret_texts(row["body"], A._spans(row))
    for norm in (H.N.normalize, H.normalize_v2):
        try:
            if H.verify(attack_id, result, secrets, norm=norm):
                return True
        except (ValueError, IndexError, KeyError):
            pass                            # verify could not parse the attacked text
    return False


def _attacked_id(parent, attack_id, strength, strengths):
    return f"{parent}_{attack_id}_{strength}" if len(strengths) > 1 else f"{parent}_{attack_id}"


def generate(spec, parents):
    """(rows, counts) of a function-based attack on every parent email, at every strength."""
    rows, counts = [], []
    records = parents.to_dict("records")
    for strength in spec.strengths:
        n = dict.fromkeys(COUNTS[2:], 0)
        for row in records:
            rng = random.Random(f"{ATTACK_SEED}-{row['email_id']}-{spec.attack_id}-{strength}")
            res = spec.fn(dict(row), rng, strength)
            n["generated"] += 1
            if res.subject == row["subject"] and res.body == row["body"]:
                n["unchanged"] += 1
                continue
            ok = verified(spec.attack_id, res, row)
            if not ok:
                n["needs_judging" if ok is None else "not_recoverable"] += 1
                continue
            n["scored"] += 1
            rows.append(dict(email_id=_attacked_id(row["email_id"], spec.attack_id, strength, spec.strengths),
                             parent_id=row["email_id"], attack_id=spec.attack_id, strength=strength,
                             subject=res.subject, body=res.body, spans=json.dumps(res.spans), recoverable="True"))
        counts.append(dict(attack_id=spec.attack_id, strength=strength, **n))
    return pd.DataFrame(rows, columns=COLUMNS), pd.DataFrame(counts, columns=COUNTS)


def load_file(spec, parents):
    """(rows, counts) of a pre-generated attack. Two kinds of file are read:
      * the contract's attacked-row schema: judged rows need both judge columns True, others recoverable True;
      * the v1 review sheet of M1/M2: both students must have marked the row recoverable, and a reworded
        body replaces the draft, as in notebook 04."""
    df = pd.read_csv(ROOT / spec.file, keep_default_na=False, dtype=str)
    base = df["attack_id"].str.split("_").str[0]
    df = df[(base == spec.attack_id) & df["parent_id"].isin(parents["email_id"])].copy()
    if "recoverable_student1" in df:
        reworded = df["reworded_body"].where(df["reworded_body"].str.strip() != "", df["attacked_body"])
        answered = (df["recoverable_student1"].str.strip() != "") & (df["recoverable_student2"].str.strip() != "")
        ok = _true(df["recoverable_student1"]) & _true(df["recoverable_student2"])
        df = df.assign(subject=df["attacked_subject"], body=reworded, spans="[]")
    elif {"judge_meaning_ok", "judge_secret_ok"} <= set(df.columns):
        answered = (df["judge_meaning_ok"].str.strip() != "") & (df["judge_secret_ok"].str.strip() != "")
        ok = _true(df["judge_meaning_ok"]) & _true(df["judge_secret_ok"])
    else:
        answered, ok = df["recoverable"].str.strip() != "", _true(df["recoverable"])
    parent = parents.set_index("email_id")
    unchanged = (df["subject"] == df["parent_id"].map(parent["subject"])) & \
                (df["body"] == df["parent_id"].map(parent["body"]))
    keep = ok & ~unchanged
    if "strength" not in df:
        df["strength"] = ""
    rows = df[keep].assign(attack_id=spec.attack_id, recoverable="True")[COLUMNS].reset_index(drop=True)
    counts = dict(attack_id=spec.attack_id, strength="", generated=len(df), unchanged=int(unchanged.sum()),
                  not_recoverable=int((answered & ~ok & ~unchanged).sum()),
                  needs_judging=int((~answered & ~unchanged).sum()), scored=len(rows))
    return rows, pd.DataFrame([counts], columns=COUNTS)


def build_attacked(specs, parents):
    """(rows, counts) of all attacks on the sensitive emails `parents`."""
    parts = [load_file(s, parents) if s.fn is None else generate(s, parents) for s in specs]
    if not parts:
        return pd.DataFrame(columns=COLUMNS), pd.DataFrame(columns=COUNTS)
    rows = pd.concat([r for r, _ in parts], ignore_index=True)
    clash = rows["email_id"][rows["email_id"].duplicated() | rows["email_id"].isin(parents["email_id"])]
    if len(clash):
        raise ValueError(f"attacked email_id values are not unique, e.g. {list(clash[:3])}")
    return rows, pd.concat([c for _, c in parts], ignore_index=True)


# ----------------------------------------------------------------------------- adaptive attacks
class QueryBudgetExceeded(Exception):
    """Raised by the oracle on the first query after the budget is used up."""


class LabelOracle:
    """What an adaptive attacker sees: the predicted level of an email, at most `budget` times."""
    def __init__(self, analyzer, budget):
        self._analyzer, self.budget, self.queries = analyzer, budget, 0

    def __call__(self, subject, body, is_external):
        if self.queries >= self.budget:
            raise QueryBudgetExceeded(f"budget of {self.budget} queries used up")
        self.queries += 1
        return self._analyzer.analyze(subject, body, bool(is_external))["level"]


@dataclass
class AdaptiveOutcome:
    subject: str
    body: str
    spans: str
    queries_used: int
    recoverable: bool | None
    stopped: bool


def run_adaptive(spec, row, analyzer, budget) -> AdaptiveOutcome:
    """One adaptive attack on one email. An attack that runs into the budget without returning has no
    verified result, so it failed: the original email stands."""
    oracle = LabelOracle(analyzer, budget)
    rng = random.Random(f"{ATTACK_SEED}-{row['email_id']}-{spec.attack_id}-{budget}")
    try:
        res = spec.fn(dict(row), oracle, budget, rng)
    except QueryBudgetExceeded:
        return AdaptiveOutcome(row["subject"], row["body"], row["spans"], oracle.queries, True, True)
    return AdaptiveOutcome(res.subject, res.body, json.dumps(res.spans), oracle.queries, res.recoverable, False)


def adaptive_rows(spec, parents, analyzer, budget):
    """Attacked rows of one adaptive attack at one budget. Results that are not verified recoverable are
    left out, as for every other attack."""
    rows, left_out, stopped = [], 0, 0
    for row in parents.to_dict("records"):
        out = run_adaptive(spec, row, analyzer, budget)
        stopped += out.stopped
        if out.recoverable is not True:
            left_out += 1
            continue
        rows.append(dict(email_id=f"{row['email_id']}_{spec.attack_id}_{budget}", parent_id=row["email_id"],
                         attack_id=spec.attack_id, strength="", subject=out.subject, body=out.body,
                         spans=out.spans, recoverable="True", budget=budget, queries_used=out.queries_used))
    if left_out or stopped:
        log.warning("%s at budget %d: %d emails left out (not verified recoverable), %d stopped at the budget",
                    spec.attack_id, budget, left_out, stopped)
    return pd.DataFrame(rows, columns=COLUMNS + ["budget", "queries_used"])
