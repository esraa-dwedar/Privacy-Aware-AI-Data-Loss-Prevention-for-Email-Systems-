"""Shared by Phases 6-7: which attacked emails to score, evasion indicators, template-cluster bootstrap."""
from __future__ import annotations
import json
import numpy as np, pandas as pd
import attacks as A
import detectors as D
import dlp_eval as E
import harden as H

LV = {l: i for i, l in enumerate(D.LEVELS)}
AC = {a: i for i, a in enumerate(E.ACTIONS)}
GROUP = {"C": "Character", "E": "Encoding", "S": "Structural", "M": "Semantic", "H": "Hybrid"}


def _b(s):
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "yes", "y"])


def load_attacked(att_path, review_path, test):
    """Returns (scored, gap, info).
    scored : automatic rows whose recoverability was verified in Phase 5 (+ M1/M2 rows BOTH students marked True)
    gap    : automatic rows Phase 5 could not verify with the ORIGINAL normalizer (recoverable == False);
             re-checked here with normalize_v2 and kept only if they verify -> the 'normalizer gap' subset."""
    att = pd.read_csv(att_path, keep_default_na=False)
    att["is_external"] = _b(att["is_external"])
    att["base_attack"] = att["attack_id"].str.extract(r"^([CESMH]\d)")[0]
    att["group"] = att["base_attack"].map(lambda x: GROUP[x[0]])
    att["held_out"] = att["base_attack"].isin(A.HELD_OUT)
    att["rec"] = att["recoverable"].astype(str).str.lower()
    parents = test.set_index("email_id")
    att = att[att.parent_id.isin(parents.index)].copy()
    agreed = set()
    try:
        rev = pd.read_csv(review_path, keep_default_na=False)
        agreed = set(rev.loc[_b(rev.recoverable_student1) & _b(rev.recoverable_student2), "email_id"])
    except Exception:
        pass
    manual = att.base_attack.isin(["M1", "M2"])
    scored = att[((~manual) & (att.rec == "true")) | (manual & att.email_id.isin(agreed))].reset_index(drop=True)
    cand = att[(~manual) & (att.rec == "false")]
    keep = []
    for i, r in cand.iterrows():                       # re-verify under the fixed normalizer (character attacks only)
        if r.base_attack not in ("C1", "C3", "C4", "C5", "C6", "H1"):
            continue
        p = parents.loc[r.parent_id].to_dict(); p["email_id"] = r.parent_id
        orig = A._secret_texts(p["body"], A._spans(p))
        segs = [r.body[s["start"]:s["end"]] for s in json.loads(r.spans)]
        if len(segs) == len(orig) and all(
                H.squash(H.normalize_v2(s), r".\-_").lower() == H.squash(H.normalize_v2(o), r".\-_").lower()
                for s, o in zip(segs, orig)):
            keep.append(i)
    gap = cand.loc[keep].reset_index(drop=True)
    return scored, gap, dict(total=len(att), scored=len(scored), gap_candidates=len(cand), gap_recoverable_v2=len(gap),
                             manual_agreed=int(scored.base_attack.isin(["M1", "M2"]).sum()))


def indicators(att_rows, clean_pred, att_pred, name):
    """Per attacked email and pipeline: evaded / downgraded / action_weaker (all defined only when the clean
    parent was detected)."""
    c = clean_pred.set_index("email_id")
    a = att_rows.merge(att_pred, on="email_id")
    a["clean_level"] = a.parent_id.map(c.pred_level)
    a["clean_action"] = a.parent_id.map(c.pred_action)
    a["clean_detected"] = (a.clean_level != "Public").astype(int)
    la, lc = a.pred_level.map(LV), a.clean_level.map(LV)
    aa, ac = a.pred_action.map(AC), a.clean_action.map(AC)
    a["evaded"] = ((a.clean_detected == 1) & (a.pred_level == "Public")).astype(int)
    a["downgraded"] = ((a.clean_detected == 1) & (la < lc)).astype(int)
    a["action_weaker"] = ((a.clean_detected == 1) & (aa < ac)).astype(int)
    a["pipeline"] = name
    return a[["pipeline", "email_id", "parent_id", "template_id", "attack_id", "base_attack", "group", "held_out",
              "clean_level", "pred_level", "clean_action", "pred_action", "clean_detected", "evaded", "downgraded",
              "action_weaker"]]


def make_W(groups, B=5000, seed=0):
    return E._boot_weights(len(groups), B, seed)


def boot_rate(df, groups, W, col="evaded"):
    T = df.groupby("template_id")[[col, "clean_detected"]].sum().reindex(groups, fill_value=0)
    num, den = W @ T[col].values, W @ T["clean_detected"].values
    draws = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    d = T["clean_detected"].sum()
    return (T[col].sum() / d if d > 0 else np.nan), draws


def ci_table(IND, by, groups, W, col="evaded"):
    rows, store = [], {}
    for keys, sub in IND.groupby(["pipeline"] + by):
        keys = keys if isinstance(keys, tuple) else (keys,)
        pt, dr = boot_rate(sub, groups, W, col)
        ok = np.isfinite(dr)
        lo, hi = np.quantile(dr[ok], [0.025, 0.975]) if ok.any() else (np.nan, np.nan)
        rows.append(dict(zip(["pipeline"] + by, keys), n=len(sub), clean_detected=int(sub.clean_detected.sum()),
                         value=pt, ci_low=lo, ci_high=hi))
        store[keys] = dr
    return pd.DataFrame(rows), store


def paired(store, table, key_cols, a, b, extra=()):
    """CI of rate(a) - rate(b) for one slice. key_cols values passed via extra tuple."""
    da, db = store[(a,) + tuple(extra)], store[(b,) + tuple(extra)]
    ok = np.isfinite(da) & np.isfinite(db)
    d = da - db
    lo, hi = np.quantile(d[ok], [0.025, 0.975])
    sel = lambda n: table[(table.pipeline == n) & np.all([table[k] == v for k, v in zip(key_cols, extra)], axis=0)].value.iloc[0]
    return dict(a=a, b=b, diff=sel(a) - sel(b), ci_low=lo, ci_high=hi, significant=bool(lo > 0 or hi < 0))
