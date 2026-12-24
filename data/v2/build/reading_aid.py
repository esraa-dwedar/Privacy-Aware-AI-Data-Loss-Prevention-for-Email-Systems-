"""Two aids for the hand check. Neither one changes a label, sheet.xlsx or summary.json.

  python data/v2/build/reading_aid.py

sheet_with_flags.xlsx  a copy of sheet.csv for reading, with ai_doubt and ai_reason from ai_flags.csv as the last two
                       columns and, inside each priority, the high-doubt rows first. The flags only order the rows;
                       hand_check.py never reads them, so no reported number uses them.
subsample.json         which rows of the random 10% to read if fewer than all of them are read: drawn with a fixed seed
                       before any row was read, from the kinds in proportion, each size inside the next larger one, and
                       the second reviewer's rows in all of them
"""
import json

import numpy as np
import pandas as pd

import hand_check as hc
import xlsx

SIZES = (100, 150, 200)
DOUBT = ["high", "low", "none"]


def flag_sheet(sheet, flags):
    if list(flags.email_id) != list(sheet.email_id) or not flags.ai_doubt.isin(DOUBT).all():
        raise SystemExit("ai_flags.csv does not match sheet.csv")
    out = sheet.assign(ai_doubt=flags.ai_doubt, ai_reason=flags.ai_reason)
    order = out.assign(d=out.ai_doubt.map(DOUBT.index), n=range(len(out))).sort_values(["priority", "d", "n"]).index
    return out.loc[order]


def draw(sample, second, sizes, seed):
    """Nested random subsets of `sample`: per kind a random order with the second reviewer's rows first."""
    rng = np.random.default_rng(seed)
    order = {k: sorted(rng.permutation(np.sort(g.email_id)), key=lambda e: e not in second) for k, g in sample.groupby("kind")}
    counts = sample.kind.value_counts().sort_index()
    out = {}
    for n in sizes:
        exact = counts / len(sample) * n
        take = np.floor(exact).astype(int)
        for k in (exact - take).sort_values(ascending=False, kind="stable").index[:n - take.sum()]:
            take[k] += 1
        out[n] = sorted(str(e) for k in order for e in order[k][:take[k]])
    return out


def main():
    read = lambda name: pd.read_csv(hc.OUT / name, keep_default_na=False, dtype=str, encoding="utf-8-sig")
    sheet = read("sheet.csv")
    copy = hc.OUT / "sheet_with_flags.xlsx"
    if copy.exists() and xlsx.read(copy).label_ok.ne("").any():
        raise SystemExit(f"{copy} is already being filled in; move it away first")
    xlsx.write(copy, flag_sheet(sheet, read("ai_flags.csv")), dict(hc.WIDTHS, ai_doubt=10, ai_reason=50), hc.YES_NO)
    s = json.loads((hc.OUT / "sample.json").read_text())
    rows = sheet[sheet.email_id.isin(s["sample"])]
    subsets = draw(rows, set(s["second_reviewer"]), SIZES, hc.SEED)
    (hc.OUT / "subsample.json").write_text(json.dumps(dict(seed=hc.SEED, **{str(n): ids for n, ids in subsets.items()}), indent=1) + "\n")


if __name__ == "__main__":
    main()
