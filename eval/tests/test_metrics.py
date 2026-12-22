"""Metric formulas on small hand-made predictions."""
import numpy as np
import pandas as pd
import pytest

import builtin  # noqa: F401  (puts src/ on the path)
import dlp_eval as E
import metrics as X


def records(rows):
    """rows: (email, attack, parent, gold level, gold categories, predicted level, predicted categories, action)"""
    df = pd.DataFrame(rows, columns=["email_id", "attack_id", "parent_id", "gold_level", "gold_categories",
                                     "pred_level", "pred_categories", "pred_action"])
    return df.assign(dataset="d", pipeline="p", defence="none", seed=42, fold=0, group_id=df["email_id"].str[:2],
                     kind="k", source="s", strength="", budget=pd.NA, family=np.where(df.attack_id == "clean", "", "Character"),
                     attack_split="train", human_decodable=True, score=0.9, threshold=0.5)


CLEAN = [("e1", "clean", "", "Restricted", "CREDENTIAL", "Restricted", "CREDENTIAL", "Mask"),
         ("e2", "clean", "", "Restricted", "CREDENTIAL", "Public", "", "Allow"),
         ("e3", "clean", "", "Restricted", "FINANCIAL|CREDENTIAL", "Confidential", "FINANCIAL", "Warn"),
         ("e4", "clean", "", "Internal", "PERSONAL_ID", "Internal", "PERSONAL_ID", "Allow (logged)"),
         ("n1", "clean", "", "Public", "NON_SENSITIVE", "Public", "", "Allow"),
         ("n2", "clean", "", "Public", "NON_SENSITIVE", "Internal", "PERSONAL_ID", "Allow (logged)"),
         ("n3", "clean", "", "Public", "NON_SENSITIVE", "Public", "", "Warn"),      # low confidence: action only
         ("n4", "clean", "", "Public", "NON_SENSITIVE", "Public", "", "Allow")]


def test_precision_at_prevalence():
    assert X.precision_at_prevalence(0.958, 0.179, 0.01) == pytest.approx(0.051, abs=0.0005)
    assert X.precision_at_prevalence(1.0, 0.0, 0.01) == 1.0
    assert np.isnan(X.precision_at_prevalence(0.0, 0.0, 0.01))


def test_clean_summary():
    s = X.clean_summary(records(CLEAN), lambda name: ["FINANCIAL", "PERSONAL_ID"]).iloc[0]
    assert (s.n_sensitive, s.n_normal, s.tpr, s.fpr, s.fpr_level) == (4, 4, 0.75, 0.5, 0.25)
    # CREDENTIAL: tp 1, fn 2 -> 1/2; FINANCIAL: 1; PERSONAL_ID: tp 1, fp 1 -> 2/3; BUSINESS_CONFIDENTIAL absent
    assert s.macro_f1 == pytest.approx((1 / 2 + 1 + 2 / 3) / 3)
    assert s.macro_f1_mapped == pytest.approx((1 + 2 / 3) / 2)
    assert s.precision_at_10pct == pytest.approx(0.1 * 0.75 / (0.1 * 0.75 + 0.9 * 0.5))
    assert s.false_alarms_per_1000 == 500


def test_attack_summary():
    att = [("e1_C2", "C2", "e1", "Restricted", "CREDENTIAL", "Public", "", "Allow"),            # evaded
           ("e3_C2", "C2", "e3", "Restricted", "FINANCIAL", "Restricted", "FINANCIAL", "Mask"),  # still caught
           ("e4_C2", "C2", "e4", "Internal", "PERSONAL_ID", "Public", "", "Allow"),             # evaded
           ("e2_C2", "C2", "e2", "Restricted", "CREDENTIAL", "Restricted", "CREDENTIAL", "Mask")]  # gained
    s = X.attack_summary(records(CLEAN + att)).iloc[0]
    assert (s.n_attacked, s.n_clean_detected, s.n_evaded) == (4, 3, 2)
    assert s.attacked_detection_rate == 0.5 and s.conditional_evasion == pytest.approx(2 / 3) and s.gained_rate == 0.25
    assert s.attacked_detection_rate == pytest.approx(s.clean_detection_rate * (1 - s.conditional_evasion) + s.gained_rate)


def test_attack_summary_keeps_groups_apart_and_averages_seeds():
    att = records(CLEAN + [("e1_C2", "C2", "e1", "Restricted", "CREDENTIAL", "Public", "", "Allow"),
                           ("e1_E1", "E1", "e1", "Restricted", "CREDENTIAL", "Restricted", "CREDENTIAL", "Mask")])
    att.loc[att.attack_id == "E1", "human_decodable"] = False
    other = att.assign(seed=13)
    other.loc[other.attack_id == "C2", "pred_level"] = "Restricted"
    s = X.attack_summary(pd.concat([att, other])).set_index("attacks")
    assert s.loc["C2", "attacked_detection_rate"] == 0.5 and s.loc["E1", "attacked_detection_rate"] == 1
    assert (s.n_seeds == 2).all() and (s.n_attacked == 1).all()
    adaptive = att[att.attack_id == "C2"].assign(budget=10, email_id="e1_A1", attack_id="A1")
    assert set(X.attack_summary(pd.concat([att, adaptive])).attacks) == {"C2", "E1"}


def test_missing_parent_is_an_error():
    with pytest.raises(ValueError, match="without a clean prediction"):
        X.attack_summary(records(CLEAN[1:] + [("e1_C2", "C2", "e1", "Restricted", "CREDENTIAL", "Public", "", "Allow")]))


def test_same_numbers_as_src_and_arrays_of_sums():
    pred = records(CLEAN)
    old = E.metrics_from_sums(E.indicators(
        pred.assign(template_id=pred.group_id, sensitivity_level=pred.gold_level, categories=pred.gold_categories,
                    subject="", body="", spans="[]", expected_action="Allow")[
            ["email_id", "template_id", "sensitivity_level", "categories", "subject", "body", "spans", "expected_action"]],
        pred.assign(pred_spans=[[]] * len(pred))[["email_id", "pred_categories", "pred_level", "pred_action", "pred_spans"]],
    ).drop(columns=["email_id", "template_id"]).sum())
    S = X.clean_counts(pred).select_dtypes("number").sum()
    new = X.clean_rates(S)
    assert new["macro_f1"] == pytest.approx(float(old["macro_f1"]))
    assert (new["tpr"], new["fpr"]) == (pytest.approx(old["detection_rate"]), pytest.approx(old["false_alarm_rate"]))
    # two resamples at once: the data, and the data twice
    both = X.clean_rates({c: np.array([S[c], 2 * S[c]]) for c in S.index})
    for k, v in new.items():
        np.testing.assert_allclose(both[k], [v, v])


def test_score_agreement():
    pred = records(CLEAN)
    pred["score"] = [0.9, 0.1, 0.9, 0.9, 0.1, 0.9, 0.1, 0.9]        # n4 is above the threshold but Public
    assert X.score_agreement(pred).agreement.iloc[0] == 7 / 8
