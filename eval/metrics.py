"""Metrics of a run (contract section 7), computed only from the run folder.

  python eval/metrics.py results/v2/runs/<run_id>

writes to <run>/metrics/
  clean_summary.csv     per dataset x pipeline x defence x seed
  attack_summary.csv    per dataset x pipeline x defence x family x attack split x human_decodable, mean over
                        seeds. Attacks a person cannot decode get rows of their own and are never pooled.
  score_agreement.csv   how often score >= threshold says the same as "flagged"

Structure: clean_counts() and attack_counts() give one row of 0/1 counts per email; clean_rates() and
attack_rates() turn sums of those counts into metrics and also accept arrays of sums. A cluster bootstrap
or permutation test therefore only has to reweight the per-email rows and call the same functions.
Adaptive attacks (budget not null) have their own metric and are not part of attack_summary.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict import read_records  # noqa: E402

CATEGORIES = ["CREDENTIAL", "FINANCIAL", "PERSONAL_ID", "BUSINESS_CONFIDENTIAL"]
PREVALENCES = (0.01, 0.05, 0.10)
MODEL = ["dataset", "pipeline", "defence"]


def _divide(a, b):
    """a / b, NaN where b is 0; works on numbers and arrays."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)[()]


def precision_at_prevalence(tpr, fpr, pi):
    """Share of alarms that are real if a fraction `pi` of all email is sensitive."""
    return _divide(pi * np.asarray(tpr), pi * np.asarray(tpr) + (1 - pi) * np.asarray(fpr))


# ----------------------------------------------------------------------------- clean emails
def clean_counts(pred):
    """One row of counts per clean prediction. A false alarm is a normal email whose action is not Allow."""
    sensitive, flagged = pred["gold_level"] != "Public", pred["pred_level"] != "Public"
    out = pred[MODEL + ["seed", "fold", "email_id", "group_id", "kind", "source"]].copy()
    out["sensitive"], out["normal"] = sensitive.astype(int), (~sensitive).astype(int)
    out["hit"] = (sensitive & flagged).astype(int)
    out["false_alarm"] = (~sensitive & (pred["pred_action"] != "Allow")).astype(int)
    out["false_flag"] = (~sensitive & flagged).astype(int)
    for c in CATEGORIES:
        gold = pred["gold_categories"].str.split("|").map(lambda s: c in s)
        said = pred["pred_categories"].str.split("|").map(lambda s: c in s)
        out[f"tp_{c}"] = (gold & said).astype(int)
        out[f"fp_{c}"] = (~gold & said).astype(int)
        out[f"fn_{c}"] = (gold & ~said).astype(int)
    return out


def macro_f1(S, categories):
    """Mean F1 over those of `categories` that occur in the data, as dlp_eval.metrics_from_sums: a set with no
    email of a category (external_pii has no BUSINESS_CONFIDENTIAL) says nothing about it."""
    f1 = np.array([_divide(2 * S[f"tp_{c}"], 2 * S[f"tp_{c}"] + S[f"fp_{c}"] + S[f"fn_{c}"]) for c in categories])
    occurs = np.array([np.asarray(S[f"tp_{c}"] + S[f"fn_{c}"]) > 0 for c in categories])
    return _divide(np.where(occurs, np.nan_to_num(f1), 0).sum(axis=0), occurs.sum(axis=0))


def clean_rates(S, mapped=CATEGORIES):
    """Metrics from summed clean_counts columns (numbers, or arrays with one entry per resample)."""
    tpr, fpr = _divide(S["hit"], S["sensitive"]), _divide(S["false_alarm"], S["normal"])
    out = dict(tpr=tpr, fpr=fpr, fpr_level=_divide(S["false_flag"], S["normal"]),
               macro_f1=macro_f1(S, CATEGORIES), macro_f1_mapped=macro_f1(S, mapped))
    for pi in PREVALENCES:
        out[f"precision_at_{round(100 * pi)}pct"] = precision_at_prevalence(tpr, fpr, pi)
    out["false_alarms_per_1000"] = 1000 * fpr
    return out


def clean_summary(pred, mapped_of):
    counts = clean_counts(pred[pred["attack_id"] == "clean"])
    rows = []
    for key, g in counts.groupby(MODEL + ["seed"], sort=True):
        S = g.select_dtypes("number").drop(columns=["seed", "fold"]).sum()
        rows.append(dict(zip(MODEL + ["seed"], key), n_sensitive=int(S["sensitive"]), n_normal=int(S["normal"]),
                         n_clusters=g["group_id"].nunique(), **clean_rates(S, mapped_of(key[1]))))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- attacked emails
ATTACK_KEYS = ["family", "attack_split", "human_decodable"]


def attack_counts(pred):
    """One row of counts per attacked prediction, joined to the prediction of its clean parent by the same model."""
    model = MODEL + ["seed", "fold"]
    clean = pred[pred["attack_id"] == "clean"][model + ["email_id", "pred_level"]]
    att = pred[(pred["attack_id"] != "clean") & pred["budget"].isna()]
    m = att.merge(clean.rename(columns={"email_id": "parent_id", "pred_level": "clean_level"}),
                  on=model + ["parent_id"], how="left", validate="many_to_one")
    if m["clean_level"].isna().any():
        raise ValueError("attacked emails without a clean prediction of their parent")
    out = m[model + ["email_id", "parent_id", "group_id", "attack_id", "strength"] + ATTACK_KEYS].copy()
    before, after = m["clean_level"] != "Public", m["pred_level"] != "Public"
    out["attacked"] = 1
    out["clean_detected"] = before.astype(int)
    out["detected"] = after.astype(int)
    out["evaded"] = (before & ~after).astype(int)
    out["gained"] = (~before & after).astype(int)
    return out


def attack_rates(S):
    """attacked_detection_rate = clean_detection_rate * (1 - conditional_evasion) + gained_rate."""
    return dict(attacked_detection_rate=_divide(S["detected"], S["attacked"]),
                clean_detection_rate=_divide(S["clean_detected"], S["attacked"]),
                conditional_evasion=_divide(S["evaded"], S["clean_detected"]),
                gained_rate=_divide(S["gained"], S["attacked"]))


def attack_summary(pred):
    counts = attack_counts(pred)
    columns = ["attacked", "clean_detected", "detected", "evaded", "gained"]
    rows = []
    for key, g in counts.groupby(MODEL + ATTACK_KEYS, sort=True):
        per_seed = g.groupby("seed")[columns].sum()
        rates = pd.DataFrame([attack_rates(S) for _, S in per_seed.iterrows()]).mean()
        rows.append(dict(zip(MODEL + ATTACK_KEYS, key), attacks="|".join(sorted(g["attack_id"].unique())),
                         n_seeds=len(per_seed), n_attacked=g["email_id"].nunique(), n_parents=g["parent_id"].nunique(),
                         n_clusters=g["group_id"].nunique(), n_clean_detected=per_seed["clean_detected"].mean(),
                         n_detected=per_seed["detected"].mean(), n_evaded=per_seed["evaded"].mean(), **rates))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- score and level
def score_agreement(pred):
    p = pred[pred["score"].notna()]
    p = p.assign(emails=np.where(p["attack_id"] == "clean", "clean", "attacked"),
                 agree=(p["score"] >= p["threshold"]) == (p["pred_level"] != "Public"))
    return p.groupby(MODEL + ["emails"]).agg(n=("agree", "size"), agreement=("agree", "mean")).reset_index()


# ----------------------------------------------------------------------------- run folder
def load_run(run):
    """(all prediction records, config) of a run folder."""
    run = Path(run)
    files = sorted((run / "predictions").glob("*.parquet"))
    if not files:
        raise SystemExit(f"no predictions in {run}")
    pred = pd.concat([read_records(f) for f in files], ignore_index=True)
    if pred.duplicated(MODEL + ["seed", "email_id"]).any():
        raise ValueError(f"{run}: an email is predicted twice by the same pipeline, defence and seed")
    return pred, json.loads((run / "config.json").read_text())


def main(run):
    pred, config = load_run(run)
    mapped_of = lambda name: config["pipelines"][name]["mapped_categories"]
    out = Path(run) / "metrics"
    out.mkdir(exist_ok=True)
    tables = dict(clean_summary=clean_summary(pred, mapped_of), score_agreement=score_agreement(pred))
    if (pred["attack_id"] != "clean").any():
        tables["attack_summary"] = attack_summary(pred)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6g")
    return tables


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute the metrics of a run folder.")
    parser.add_argument("run")
    for name, table in main(parser.parse_args().run).items():
        print(f"\n{name}\n{table.round(3).to_string(index=False)}")
