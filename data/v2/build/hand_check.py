"""Step 6: the sheets for the hand check.

  python data/v2/build/hand_check.py            make the sheets
  python data/v2/build/hand_check.py summary    after filling: what was read and what was confirmed in bulk

sheet            a random 10% of every kind, plus every real email that the screen flagged or that privacy.py changed
  priority A     the random sample, every email with a proposed sensitive label, every "Borderline" one: read all
  priority B     proposed NON_SENSITIVE, and all the screen saw are addresses of mailing lists or in a list footer:
                 read the random quarter with spot_check = True; the rest may be confirmed in bulk if those are right
  priority C     every other flagged email that is proposed NON_SENSITIVE: spot-checked in the same way, on its own;
                 one wrong spot check means that all of C has to be read
sheet_reviewer2  60 rows of that 10%, for the second reviewer
sample.json      which rows are in the 10% (the error rate is estimated on these only) and which were flagged
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import xlsx  # noqa: E402

DATA = HERE.parent
OUT = DATA / "hand_check"
PROPOSED = HERE / "proposed_labels.json"
SEED, SHARE, N_SECOND, SPOT = 0, 0.10, 60, 0.25
SPOT_CHECKED = ("B", "C")
LIST_ADDRESS = re.compile(r"(?i)-(?:request|owner|subscribe|unsubscribe|help|bugs-dist)@|^(?:mailman|majordomo|postmaster|listmaster)|unsubscribe|"
                          r"@(?:[\w-]+\.)*(?:lists?\.[\w.-]+|python\.org|googlegroups\.com|opensuse\.org|postfix\.org|perl\.org|r-project\.org|"
                          r"ietf\.org|spamassassin\.apache\.org|ml\.islandnet\.com|engr\.orst\.edu)$|@lists?\.")
FOOTER = re.compile(r"(?im)^[ >]*_{10,}[ ]*$|^.*(?:to unsubscribe|to post to this group|mailing list\b).*$")
COLUMNS = ["email_id", "kind", "source", "subject", "body", "categories", "sensitivity_level", "highlighted", "proposed_label", "reason",
           "label_ok", "meaning_ok", "correct_categories", "note"]
WIDTHS = dict(priority=9, spot_check=11, email_id=12, kind=14, source=14, subject=24, body=60, categories=22, sensitivity_level=14, highlighted=70,
              proposed_label=22, reason=34, label_ok=10, meaning_ok=12, correct_categories=24, note=30)
YES_NO = dict(label_ok=["True", "False"], meaning_ok=["True", "False"])


def highlight(body, spans):
    for s in sorted(json.loads(spans), key=lambda s: -s["start"]):
        body = body[:s["start"]] + "«" + body[s["start"]:s["end"]] + "»" + body[s["end"]:]
    return body


def stratified(df, n, rng):
    """n rows split over the kinds in proportion to their size (largest remainder), random within a kind."""
    exact = df.kind.value_counts().sort_index() / len(df) * n
    take = np.floor(exact).astype(int)
    for k in (exact - take).sort_values(ascending=False, kind="stable").index[:n - take.sum()]:
        take[k] += 1
    return pd.concat([g.iloc[rng.permutation(len(g))[:take[k]]] for k, g in df.groupby("kind")])


def flagged_ids():
    hits = {}
    for file, key in (("enron_negatives", "message_id"), ("ceas_negatives", "row")):
        d = pd.read_parquet(DATA / "raw" / f"{file}.parquet")
        hits.update(d[d.flagged].set_index(key).hits.map(json.loads).to_dict())
    return hits


def list_addresses_only(body, hits):
    """True if every hit of the screen is an email address of a mailing list, or stands in the footer of one."""
    foot = min((m.start() for m in FOOTER.finditer(body) if m.start() > 0.3 * len(body)), default=len(body))
    return all(rule in ("email", "EMAIL_ADDRESS") and (LIST_ADDRESS.search(text) or text not in body[:foot]) for _, rule, text in hits)


def spot_checks(g):
    """What was read in one priority and what was only confirmed in bulk. A bulk confirmation needs every spot check
    filled in and none of them wrong; otherwise the rest of that priority has to be read."""
    read = g[g.label_ok != ""]
    spot = g[g.spot_check == "True"]
    done, wrong = spot[spot.label_ok != ""], int((spot.label_ok == "False").sum())
    ok = len(done) == len(spot) and wrong == 0
    return dict(rows=len(g), spot_check_rows=len(spot), read=len(read), spot_check_read=len(done), spot_check_wrong=wrong,
                spot_check_error_rate=wrong / len(done) if len(done) else None, bulk_confirmation_allowed=ok,
                must_read_all=wrong > 0, confirmed_in_bulk=len(g) - len(read) if ok else 0)


def summarise(sheet):
    return dict(rows=sheet.priority.value_counts().sort_index().to_dict(),
                read={p: int((g.label_ok != "").sum()) for p, g in sheet.groupby("priority")},
                **{f"priority_{p.lower()}": spot_checks(sheet[sheet.priority == p]) for p in SPOT_CHECKED})


def write_summary(sheet):
    (OUT / "summary.json").write_text(json.dumps(summarise(sheet), indent=1) + "\n")


def main():
    rng = np.random.default_rng(SEED)
    df = pd.read_csv(DATA / "dlp_v2.csv", keep_default_na=False, dtype=str)
    # the sample was drawn before privacy.py gave some real emails a sensitive label: draw it as it was then
    sample = stratified(df.assign(kind=df.kind.where(df.scenario_id != "", "real_negative")), math.ceil(SHARE * len(df)), rng)
    second = stratified(sample, N_SECOND, rng)
    hits = flagged_ids()
    flagged = df[(df.scenario_id == "") & (df.carrier_id.isin(hits) | (df.label_note != ""))]
    sheet = df[df.email_id.isin(sample.email_id) | df.email_id.isin(flagged.email_id)].copy()

    proposed = json.loads(PROPOSED.read_text(encoding="utf-8"))
    missing = set(flagged.carrier_id) - set(proposed)
    if missing:
        raise SystemExit(f"{len(missing)} flagged emails have no proposed label")
    own = sheet.email_id.isin(flagged.email_id)
    sheet["proposed_label"] = [proposed[c]["label"] if o else "" for c, o in zip(sheet.carrier_id, own)]
    sheet["reason"] = [proposed[c]["reason"] if o else "" for c, o in zip(sheet.carrier_id, own)]
    sheet["highlighted"] = [highlight(b, s) for b, s in zip(sheet.body, sheet.spans)]
    for c in ("label_ok", "meaning_ok", "correct_categories", "note"):
        sheet[c] = ""

    def priority(r):
        if r.email_id in in_sample or r.proposed_label != "NON_SENSITIVE" or "Borderline" in r.reason:
            return "A"
        return "B" if list_addresses_only(r.body, hits[r.carrier_id]) else "C"
    in_sample = set(sample.email_id)
    sheet["priority"] = [priority(r) for r in sheet.itertuples()]
    spot = set()
    for p in SPOT_CHECKED:
        ids = sheet.email_id[sheet.priority == p].to_numpy()
        spot |= set(np.random.default_rng(SEED).choice(ids, math.ceil(SPOT * len(ids)), replace=False))
    sheet["spot_check"] = [str(e in spot) if p in SPOT_CHECKED else "" for p, e in zip(sheet.priority, sheet.email_id)]
    second_sheet = sheet[sheet.email_id.isin(second.email_id)]
    sheet = sheet.sort_values(["priority", "kind", "spot_check", "email_id"], ascending=[True, True, False, True])

    OUT.mkdir(exist_ok=True)
    for name, part, columns in (("sheet", sheet, ["priority", "spot_check"] + COLUMNS), ("sheet_reviewer2", second_sheet, COLUMNS)):
        for end in ("csv", "xlsx"):
            path = OUT / f"{name}.{end}"
            if path.exists() and (xlsx.read(path) if end == "xlsx" else pd.read_csv(path, keep_default_na=False, dtype=str)).label_ok.ne("").any():
                raise SystemExit(f"{path} is already being filled in; move it away before making new sheets")
        part[columns].to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
        xlsx.write(OUT / f"{name}.xlsx", part[columns], WIDTHS, YES_NO)
        print(f"{name}: {len(part)} rows, {part.kind.value_counts().to_dict()}, {sum(len(b.split()) for b in part.body)} words")
    (OUT / "sample.json").write_text(json.dumps(dict(seed=SEED, sample=sorted(sample.email_id), flagged=sorted(flagged.email_id),
                                                     second_reviewer=sorted(second.email_id)), indent=1) + "\n")
    write_summary(sheet)
    words = sheet.body.str.split().str.len()
    read = sheet.spot_check != "False"
    for p, g in sheet.groupby("priority"):
        print(p, f"{len(g)} rows, {words[g.index].sum()} words; to read {read[g.index].sum()} rows, {words[g.index][read[g.index]].sum()} words")
    print(f"random sample {len(sample)}, flagged negatives {len(flagged)}, in both {len(set(sample.email_id) & set(flagged.email_id))}")


if __name__ == "__main__":
    if sys.argv[1:] == ["summary"]:
        write_summary(xlsx.read(OUT / "sheet.xlsx"))
    else:
        main()
