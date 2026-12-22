"""Attacked rows: Phase 5 is reproduced, judged files are filtered, and the oracle keeps its budget."""
import dataclasses

import pandas as pd
import pytest

import attacked as T
import builtin as B
from interfaces import ROOT, AdaptiveSpec, AttackSpec
import attacks as A
import detectors as D


@pytest.fixture(scope="module")
def phase5():
    return pd.read_csv(ROOT / "data/attacked/attacked_test.csv", keep_default_na=False, dtype=str)


@pytest.fixture(scope="module")
def parents(v1, phase5):
    return v1[v1["email_id"].isin(phase5["parent_id"])].reset_index(drop=True)


def test_reproduces_the_attacked_emails_of_phase_5(parents, phase5):
    rows, counts = T.build_attacked([s for s in B.ATTACKS.values() if s.fn is not None], parents)
    split_id = phase5["attack_id"].str.extract(r"^([A-Z]\d)(?:_(\w+))?$")
    old = phase5.assign(attack=split_id[0], variant=split_id[1])
    old = old[~old["attack"].isin(B.MANUAL)]
    # v1 names the strength only for some attacks; ours is always known
    m = rows.merge(old, left_on=["parent_id", "attack_id"], right_on=["parent_id", "attack"], suffixes=("", "_old"))
    m = m[m["variant"].isna() | (m["variant"] == m["strength"])]
    assert len(m) == len(rows) == len(old)
    assert (m["body"] == m["body_old"]).all() and (m["subject"] == m["subject_old"]).all()
    # the 54 rows Phase 5 could not verify are the "normalizer gap", readable under normalize_v2
    assert (m["recoverable_old"] == "False").sum() == 54
    assert counts["not_recoverable"].sum() == 0 and counts["scored"].sum() == len(rows)
    assert rows["email_id"].is_unique


def test_unreviewed_m1_m2_are_not_scored(parents):
    for a in B.MANUAL:
        rows, counts = T.load_file(B.ATTACKS[a], parents)
        assert len(rows) == 0 and counts["needs_judging"].iloc[0] > 0


def write_review(tmp_path, answers):
    """The real review sheet with answers for its first rows: (student1, student2, reworded)."""
    sheet = pd.read_csv(ROOT / B.REVIEW_FILE, keep_default_na=False, dtype=str)
    sheet = sheet[(sheet["attack_id"] == "M1")].head(len(answers)).copy()
    sheet[["recoverable_student1", "recoverable_student2", "reworded_body"]] = answers
    sheet.to_csv(tmp_path / "review.csv", index=False)
    return dataclasses.replace(B.ATTACKS["M1"], file=str(tmp_path / "review.csv")), sheet


def test_review_sheet_needs_both_students(parents, tmp_path):
    spec, sheet = write_review(tmp_path, [("True", "yes", ""), ("True", "False", ""), ("True", "", ""), ("1", "1", "my words")])
    rows, counts = T.load_file(spec, parents)
    assert rows["parent_id"].tolist() == [sheet["parent_id"].iloc[0], sheet["parent_id"].iloc[3]]
    assert rows["body"].tolist() == [sheet["attacked_body"].iloc[0], "my words"]
    assert counts.iloc[0][["not_recoverable", "needs_judging", "scored"]].tolist() == [1, 1, 2]


def test_generated_csv_needs_both_judge_columns(parents, tmp_path):
    p = parents.head(4)
    pd.DataFrame(dict(email_id=p.email_id + "_R1", parent_id=p.email_id, attack_id="R1", subject=p.subject,
                      body=["new 1", "new 2", "new 3", p.body.iloc[3]], spans="[]", recoverable="",
                      judge_meaning_ok=["True", "True", "", "True"], judge_secret_ok=["True", "False", "", "True"])
                 ).to_csv(tmp_path / "r1.csv", index=False)
    spec = AttackSpec("R1", "RedTeam", None, [], "post_freeze", True, file=str(tmp_path / "r1.csv"))
    rows, counts = T.load_file(spec, parents)
    assert rows["body"].tolist() == ["new 1"]           # the last one is judged fine but did not change
    assert counts.iloc[0][["unchanged", "not_recoverable", "needs_judging", "scored"]].tolist() == [1, 1, 1, 1]


def test_new_attack_reports_its_own_check(parents):
    def attack(row, rng, strength):
        verdict = {"a": True, "b": False, "c": None}[strength]
        return A.AttackResult("P1", row["subject"], row["body"] + "!", [], verdict)
    rows, counts = T.generate(AttackSpec("P1", "Structural", attack, ["a", "b", "c"], "post_freeze", True), parents.head(2))
    assert rows["email_id"].tolist() == [f"{e}_P1_a" for e in parents["email_id"].head(2)]
    assert counts["scored"].tolist() == [2, 0, 0] and counts["not_recoverable"].tolist() == [0, 2, 0]
    assert counts["needs_judging"].tolist() == [0, 0, 2]


# ------------------------------------------------------------------ the adaptive oracle
class Counting:
    """Flags an email until its body contains 'zz'."""
    def __init__(self):
        self.calls = 0

    def analyze(self, subject, body, is_external):
        self.calls += 1
        return dict(level="Public" if "zz" in body else "Restricted", action="Block", categories=["CREDENTIAL"])


def append_until_public(row, oracle, budget, rng, polite=True):
    """A tiny adaptive attack: adds one letter per query, 'zz' after `need` queries."""
    body, n = row["body"], 0
    while not polite or n < budget:
        n += 1
        body = row["body"] + "y" * n + ("zz" if n >= 7 else "")
        if oracle(row["subject"], body, row["is_external"]) == "Public":
            break
    return A.AttackResult("A1", row["subject"], body, [], True)


ROW = dict(email_id="E1", subject="s", body="b", spans="[]", is_external=False)


def test_oracle_gives_only_the_level_and_stops_at_the_budget():
    model = Counting()
    oracle = T.LabelOracle(model, 3)
    assert [oracle("s", "b", False) for _ in range(3)] == ["Restricted"] * 3
    for _ in range(2):
        with pytest.raises(T.QueryBudgetExceeded):
            oracle("s", "b", False)
    assert oracle.queries == model.calls == 3


@pytest.mark.parametrize("budget,queries,success", [(5, 5, False), (7, 7, True), (50, 7, True)])
def test_adaptive_attack_within_budget(budget, queries, success):
    out = T.run_adaptive(AdaptiveSpec("A1", append_until_public), ROW, Counting(), budget)
    assert (out.queries_used, "zz" in out.body, out.stopped) == (queries, success, False)


def test_attack_that_ignores_the_budget_fails():
    model = Counting()
    greedy = lambda row, oracle, budget, rng: append_until_public(row, oracle, budget, rng, polite=False)
    out = T.run_adaptive(AdaptiveSpec("A1", greedy), ROW, model, 5)
    assert out.stopped and out.queries_used == model.calls == 5 and out.body == ROW["body"]


def test_unverified_adaptive_results_are_left_out(parents):
    fn = lambda row, oracle, budget, rng: A.AttackResult("A1", "s", "b", [], row["email_id"] == parents["email_id"].iloc[0])
    rows = T.adaptive_rows(AdaptiveSpec("A1", fn), parents.head(3), Counting(), 10)
    assert rows["email_id"].tolist() == [f"{parents['email_id'].iloc[0]}_A1_10"]
    assert rows[["budget", "queries_used"]].values.tolist() == [[10, 0]]
