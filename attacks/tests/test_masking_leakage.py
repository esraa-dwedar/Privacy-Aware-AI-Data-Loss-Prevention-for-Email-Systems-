"""Masking-leakage math: a fully masked secret does not leak; an unmasked one fully leaks; extra
redaction is counted as over-masking (review point 8)."""
import json

import pandas as pd

import masking_leakage as ML


def _data():
    body = "pass is ABCD"
    spans = [dict(field="body", start=body.index("ABCD"), end=body.index("ABCD") + 4, category="CREDENTIAL")]
    return pd.DataFrame([dict(email_id="E1", subject="s", body=body, spans=json.dumps(spans))])


def _pred(defence, pred_spans):
    return pd.DataFrame([dict(pipeline="regex", defence=defence, attack_id="clean",
                              gold_level="Restricted", email_id="E1", pred_spans=json.dumps(pred_spans))])


def test_fully_masked_secret_does_not_leak():
    # email_text = "s\npass is ABCD"; the secret ABCD is at offset 10..14.
    out = ML.leakage_rows(_pred("none", [dict(start=10, end=14, category="CREDENTIAL")]), _data())
    row = out.iloc[0]
    assert row["full_leak_rate"] == 0.0 and row["mean_residual_leak"] == 0.0


def test_unmasked_secret_fully_leaks():
    out = ML.leakage_rows(_pred("none", []), _data())
    row = out.iloc[0]
    assert row["full_leak_rate"] == 1.0 and row["mean_residual_leak"] == 1.0


def test_over_masking_counts_non_secret_chars():
    # Redact "pass is ABCD" (offsets 2..14): the secret is covered (no leak) but 8 non-secret chars are hit.
    out = ML.leakage_rows(_pred("none", [dict(start=2, end=14, category="CREDENTIAL")]), _data())
    row = out.iloc[0]
    assert row["mean_residual_leak"] == 0.0
    assert row["over_mask_rate"] == 0.8      # 8 of 10 non-secret characters redacted
