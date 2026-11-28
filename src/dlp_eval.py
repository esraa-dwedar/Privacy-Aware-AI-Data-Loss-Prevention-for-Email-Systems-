"""Evaluation helpers shared by Phases 3-7: run a pipeline over a split and score it."""
from __future__ import annotations
import time
import numpy as np, pandas as pd
from detectors import CATEGORIES, email_text
from ml_detectors import gold_spans

ACTIONS = ["Allow", "Allow (logged)", "Warn", "Mask", "Block"]


def run_pipeline(pipe, df):
    """Analyze every email; returns a DataFrame with predictions and timing."""
    out = []
    for _, r in df.iterrows():
        t0 = time.perf_counter()
        res = pipe.analyze(r["subject"] if isinstance(r["subject"], str) else "", r["body"], bool(r["is_external"]))
        ms = (time.perf_counter() - t0) * 1000
        out.append(dict(email_id=r["email_id"], pred_categories="|".join(res["categories"]),
                        pred_level=res["level"], pred_action=res["action"], latency_ms=ms,
                        pred_spans=[(d.start, d.end, d.category) for d in res["detections"] if d.end > d.start],
                        masked=res["masked"], explanation=res["explanation"]))
    return pd.DataFrame(out)


def _gold_cats(row):
    return set(row["categories"].split("|")) - {"NON_SENSITIVE"}


def score(df, pred):
    """Email-level per-category P/R/F1, any-sensitive detection, false alarms, action accuracy, masking."""
    m = df.reset_index(drop=True).merge(pred, on="email_id")
    rows = {}
    for c in CATEGORIES:
        g = m.apply(lambda r: c in _gold_cats(r), axis=1)
        p = m["pred_categories"].str.split("|").apply(lambda s: c in s)
        tp, fp, fn = int((g & p).sum()), int((~g & p).sum()), int((g & ~p).sum())
        P = tp / max(tp + fp, 1); R = tp / max(tp + fn, 1)
        rows[c] = dict(precision=P, recall=R, f1=0 if P + R == 0 else 2 * P * R / (P + R), support=int(g.sum()))
    per_cat = pd.DataFrame(rows).T
    sens = m["sensitivity_level"] != "Public"
    flagged = m["pred_level"] != "Public"
    normal = ~sens
    # masking: share of gold sensitive characters covered by predicted spans; over-masking: predicted
    # characters outside any gold span
    cov_num = cov_den = over = pred_chars = 0
    for _, r in m.iterrows():
        gold = gold_spans(r)
        gchars = set(i for s, e, _ in gold for i in range(s, e))
        pchars = set(i for s, e, _ in r["pred_spans"] for i in range(s, e))
        cov_num += len(gchars & pchars); cov_den += len(gchars)
        over += len(pchars - gchars); pred_chars += len(pchars)
    summary = dict(
        macro_f1=float(per_cat["f1"].mean()),
        detection_rate=float((sens & flagged).sum() / max(sens.sum(), 1)),          # sensitive emails flagged at all
        false_alarm_rate=float((normal & (m["pred_action"] != "Allow")).sum() / max(normal.sum(), 1)),
        action_accuracy=float((m["pred_action"] == m["expected_action"]).mean()),
        level_accuracy=float((m["pred_level"] == m["sensitivity_level"]).mean()),
        mask_coverage=cov_num / max(cov_den, 1),
        over_mask_share=over / max(pred_chars, 1),
        median_latency_ms=float(m["latency_ms"].median()),
        n=len(m))
    return summary, per_cat


def action_confusion(df, pred):
    m = df.merge(pred, on="email_id")
    return pd.crosstab(m["expected_action"], m["pred_action"]).reindex(index=ACTIONS, columns=ACTIONS, fill_value=0)


# ===================================================================== Phase 4: uncertainty and masking
def template_group(tid):
    """Coarse source of an email, for reporting false alarms by kind of normal email."""
    if tid.startswith("PHISH_"): return "real (CEAS)"
    if tid.startswith("NONPUB_"): return "hard negative"
    if tid.startswith("LOOK_"): return "look-alike"
    if tid.startswith("NON_"): return "normal"
    return "sensitive"


def indicators(df, pred):
    """One row per email with the 0/1 counts every summary metric is built from.
    Sums of these columns over any set of emails give that set's metrics, which makes
    the template-level bootstrap below cheap and exact."""
    m = df.reset_index(drop=True).merge(pred, on="email_id")
    out = pd.DataFrame({"email_id": m["email_id"], "template_id": m["template_id"]})
    sens = (m["sensitivity_level"] != "Public").values
    out["sens"] = sens.astype(int)
    out["normal"] = (~sens).astype(int)
    out["hit"] = (sens & (m["pred_level"] != "Public").values).astype(int)
    out["fa"] = ((~sens) & (m["pred_action"] != "Allow").values).astype(int)
    out["act_ok"] = (m["pred_action"] == m["expected_action"]).astype(int).values
    out["lvl_ok"] = (m["pred_level"] == m["sensitivity_level"]).astype(int).values
    for c in CATEGORIES:
        g = m.apply(lambda r: c in _gold_cats(r), axis=1).values
        p = m["pred_categories"].str.split("|").apply(lambda s: c in s).values
        out[f"tp_{c}"] = (g & p).astype(int); out[f"fp_{c}"] = (~g & p).astype(int); out[f"fn_{c}"] = (g & ~p).astype(int)
    cn, cd = [], []
    for _, r in m.iterrows():
        gch = set(i for s, e, _ in gold_spans(r) for i in range(s, e))
        pch = set(i for s, e, _ in r["pred_spans"] for i in range(s, e))
        cn.append(len(gch & pch)); cd.append(len(gch))
    out["cov_num"], out["cov_den"] = cn, cd
    out["one"] = 1
    return out


def metrics_from_sums(S):
    """S: dict-like (or DataFrame with these columns) of summed indicator columns.
    Macro-F1 averages over the categories that occur in the set (a resample with no emails of a
    category would otherwise score that category 0); with every category present it equals score()."""
    f1s, sup = [], []
    for c in CATEGORIES:
        tp, fp, fn = S[f"tp_{c}"], S[f"fp_{c}"], S[f"fn_{c}"]
        P = tp / np.maximum(tp + fp, 1); R = tp / np.maximum(tp + fn, 1)
        f1s.append(np.where(P + R == 0, 0, 2 * P * R / np.maximum(P + R, 1e-12)))
        sup.append(np.asarray(tp + fn) > 0)
    f1s, sup = np.array(f1s, dtype=float), np.array(sup, dtype=float)
    return dict(macro_f1=(f1s * sup).sum(axis=0) / np.maximum(sup.sum(axis=0), 1),
                detection_rate=S["hit"] / np.maximum(S["sens"], 1),
                false_alarm_rate=S["fa"] / np.maximum(S["normal"], 1),
                action_accuracy=S["act_ok"] / S["one"],
                level_accuracy=S["lvl_ok"] / S["one"],
                mask_coverage=S["cov_num"] / np.maximum(S["cov_den"], 1))


def _boot_weights(n_groups, B, seed):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_groups, size=(B, n_groups))
    W = np.zeros((B, n_groups))
    np.add.at(W, (np.repeat(np.arange(B), n_groups), idx.ravel()), 1)
    return W


def template_bootstrap(ind_by_name, B=2000, seed=0, alpha=0.05):
    """95% percentile CIs that resample whole TEMPLATES (clusters), not emails: the 18 emails of
    one template are near-copies, so treating them as independent would make the intervals far
    too narrow. The same resamples are used for every pipeline, so differences are paired.
    ind_by_name: {pipeline: indicators DataFrame}, all over the same emails.
    Returns (ci_table, sums_per_pipeline, W) — the last two feed paired_differences."""
    first = next(iter(ind_by_name.values()))
    groups = first["template_id"].unique()
    W = _boot_weights(len(groups), B, seed)
    rows, boots = [], {}
    for name, ind in ind_by_name.items():
        T = ind.drop(columns=["email_id"]).groupby("template_id").sum().reindex(groups)
        point = metrics_from_sums(T.sum())
        bs = metrics_from_sums({c: W @ T[c].values for c in T.columns})
        boots[name] = bs
        for k, v in point.items():
            lo, hi = np.quantile(bs[k], [alpha / 2, 1 - alpha / 2])
            rows.append(dict(pipeline=name, metric=k, value=float(v), ci_low=float(lo), ci_high=float(hi)))
    return pd.DataFrame(rows), boots, W


def paired_differences(boots, point_table, pairs, alpha=0.05):
    """CI of metric(A) - metric(B) using the shared template resamples."""
    rows = []
    pt = point_table.set_index(["pipeline", "metric"])["value"]
    for a, b in pairs:
        for k in boots[a]:
            d = boots[a][k] - boots[b][k]
            lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
            rows.append(dict(a=a, b=b, metric=k, diff=float(pt[(a, k)] - pt[(b, k)]), ci_low=float(lo), ci_high=float(hi),
                             significant=bool(lo > 0 or hi < 0)))
    return pd.DataFrame(rows)


def masking_report(df, pred, statement_words=5):
    """Masking quality per gold span. A span is a 'value' (a password, card number, ID...) or a
    'statement' (a sentence such as an unannounced breach) if it has >= statement_words words.
    hit = any character masked; full = at least 90% of its characters masked; coverage = share of
    its characters masked."""
    m = df.reset_index(drop=True).merge(pred, on="email_id")
    rows = []
    for _, r in m.iterrows():
        pch = set(i for s, e, _ in r["pred_spans"] for i in range(s, e))
        text = email_text(r["subject"] if isinstance(r["subject"], str) else "", r["body"])
        for s, e, c in gold_spans(r):
            n = e - s; k = sum(1 for i in range(s, e) if i in pch)
            rows.append(dict(category=c, kind="statement" if len(text[s:e].split()) >= statement_words else "value",
                             hit=k > 0, full=k >= 0.9 * n, coverage=k / max(n, 1)))
    d = pd.DataFrame(rows)
    return d.groupby(["kind", "category"]).agg(spans=("hit", "size"), hit_rate=("hit", "mean"),
                                               full_mask_rate=("full", "mean"), char_coverage=("coverage", "mean"))


def false_alarms_by_source(df, pred):
    m = df.merge(pred, on="email_id")
    m = m[m["sensitivity_level"] == "Public"].copy()
    m["source_kind"] = m["template_id"].map(template_group)
    m["false_alarm"] = m["pred_action"] != "Allow"
    return m.groupby("source_kind").agg(emails=("false_alarm", "size"), false_alarms=("false_alarm", "sum"),
                                        rate=("false_alarm", "mean"))
