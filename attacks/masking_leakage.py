"""Masking-leakage metric (contract section 7, review point 8).

Dr. Arafa's point 8: masking was judged by *coverage* (how much of a gold span the detector marked),
which rewards a detector that redacts huge chunks. The honest questions are:

  * **Leakage** — after the pipeline masks the email, how much of each real secret is still readable?
  * **Over-masking** — how much NON-secret text did it redact?

both broken down **per category**. This reads a run's prediction records (which store each pipeline's
predicted spans) and the dataset (which stores the gold secret spans and the text), re-applies the same
`mask()` the pipeline uses, and reports leakage and over-masking.

Scope and honesty:
  * Computed on the **clean sensitive** rows (`attack_id == "clean"`, gold level not Public). The
    attacked text is generated on the fly and not persisted in a run, so char-level masking on attacked
    emails would need the attacked body stored; that is called out as future work.
  * Char-level residual leakage and over-masking need the predicted spans and the gold spans to share a
    coordinate system. They do for defences that do NOT normalise at analyze() time (`none`, `adv`);
    under `norm`/`norm+adv` the predicted spans are offsets in normalised text, so for those we report
    only the coordinate-free **full-leak rate** (the exact secret string still present after masking).

Output: `<run>/metrics/masking_leakage.csv`, one row per (pipeline, defence, category):
    n_secrets, full_leak_rate, mean_residual_leak, over_mask_rate, coordinate ("original"/"normalised")
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent
for p in (str(ROOT / "eval"), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

import detectors as D          # noqa: E402  (email_text, mask)
import normalize as N          # noqa: E402
from predict import read_records  # noqa: E402

NORMALISING = {"norm", "norm+adv"}     # defences that normalise at analyze() time (contract section 4)


def _redaction_mask(length: int, spans) -> list[bool]:
    """Boolean per character: True where a predicted span redacts it."""
    hit = [False] * length
    for sp in spans:
        for i in range(max(0, sp["start"]), min(length, sp["end"])):
            hit[i] = True
    return hit


def _secret_char_positions(text: str, gold_spans, offset: int) -> dict[str, list[int]]:
    """{category: [char positions in `text` that belong to a secret of that category]}."""
    out: dict[str, list[int]] = {}
    for sp in gold_spans:
        start, end = sp["start"] + offset, sp["end"] + offset
        out.setdefault(sp["category"], []).extend(range(start, end))
    return out


def leakage_rows(pred: pd.DataFrame, data: pd.DataFrame) -> pd.DataFrame:
    """Per (pipeline, defence, category) leakage and over-masking on clean sensitive emails."""
    data = data.set_index("email_id")
    clean = pred[(pred["attack_id"] == "clean") & (pred["gold_level"] != "Public")].copy()
    records = []
    for (pipeline, defence), grp in clean.groupby(["pipeline", "defence"]):
        normalising = defence in NORMALISING
        coord = "normalised" if normalising else "original"
        # accumulators per category
        n = {}
        full_leak = {}      # secret string still present after masking
        resid_sum = {}      # sum of residual-leak share (chars still visible / secret chars)
        over_num = {}       # non-secret chars redacted
        over_den = {}       # non-secret chars total
        for r in grp.itertuples():
            if r.email_id not in data.index:
                continue
            row = data.loc[r.email_id]
            gold_spans = row["spans"] if isinstance(row["spans"], list) else json.loads(row["spans"])
            if not gold_spans:
                continue
            raw = D.email_text(row["subject"], row["body"])
            text = N.normalize(raw) if normalising else raw
            offset = len(N.normalize(row["subject"]) if normalising else row["subject"]) + 1
            pred_spans = json.loads(r.pred_spans) if isinstance(r.pred_spans, str) else (r.pred_spans or [])
            masked = D.mask(text, [type("D", (), dict(start=s["start"], end=s["end"], category=s["category"]))()
                                   for s in pred_spans])
            hit = _redaction_mask(len(text), pred_spans)
            secret_pos = _secret_char_positions(text, gold_spans, offset)
            all_secret = set().union(*secret_pos.values()) if secret_pos else set()
            # per category leakage
            for cat, positions in secret_pos.items():
                n[cat] = n.get(cat, 0) + 1
                positions = [p for p in positions if 0 <= p < len(text)]
                visible = sum(0 if (p < len(hit) and hit[p]) else 1 for p in positions)
                resid_sum[cat] = resid_sum.get(cat, 0.0) + (visible / len(positions) if positions else 0.0)
                # coordinate-free full-leak: the exact gold secret substring still in the masked output
                full = _secret_still_present(row, cat, masked, normalising)
                full_leak[cat] = full_leak.get(cat, 0) + int(full)
            # over-masking: non-secret characters that were redacted (per email, attributed to all its cats)
            nonsecret = [i for i in range(len(text)) if i not in all_secret]
            redacted_nonsecret = sum(1 for i in nonsecret if hit[i])
            for cat in secret_pos:
                over_num[cat] = over_num.get(cat, 0) + redacted_nonsecret
                over_den[cat] = over_den.get(cat, 0) + len(nonsecret)
        for cat in sorted(n):
            records.append(dict(
                pipeline=pipeline, defence=defence, category=cat, n_secrets=n[cat],
                full_leak_rate=round(full_leak[cat] / n[cat], 4),
                mean_residual_leak=round(resid_sum[cat] / n[cat], 4),
                over_mask_rate=round(over_num[cat] / over_den[cat], 4) if over_den.get(cat) else 0.0,
                coordinate=coord))
    return pd.DataFrame(records, columns=["pipeline", "defence", "category", "n_secrets",
                                          "full_leak_rate", "mean_residual_leak", "over_mask_rate",
                                          "coordinate"])


def _secret_still_present(row, category, masked: str, normalising: bool) -> bool:
    """Is any gold secret of this category still a substring of the masked output (coordinate-free)?"""
    spans = row["spans"] if isinstance(row["spans"], list) else json.loads(row["spans"])
    masked_cmp = N.normalize(masked) if normalising else masked
    for sp in spans:
        if sp["category"] != category:
            continue
        sec = row["body"][sp["start"]:sp["end"]]
        sec_cmp = N.normalize(sec) if normalising else sec
        if sec_cmp and sec_cmp in masked_cmp:
            return True
    return False


def main(run_dir, data_path):
    run_dir = Path(run_dir)
    frames = [read_records(p) for p in sorted((run_dir / "predictions").glob("*.parquet"))]
    if not frames:
        raise SystemExit(f"no prediction parquet files under {run_dir}/predictions")
    pred = pd.concat(frames, ignore_index=True)
    data = pd.read_csv(data_path, keep_default_na=False, dtype=str)
    out = leakage_rows(pred, data)
    dest = run_dir / "metrics" / "masking_leakage.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(f"wrote {dest} ({len(out)} rows)")
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Masking leakage and over-masking per category (point 8).")
    ap.add_argument("run_dir")
    ap.add_argument("--data", required=True, help="the dataset CSV the run used (for text and gold spans)")
    main(ap.parse_args().run_dir, ap.parse_args().data)
