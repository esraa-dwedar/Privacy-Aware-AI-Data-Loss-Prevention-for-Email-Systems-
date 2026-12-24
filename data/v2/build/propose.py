"""Proposed labels for the screen-flagged real negatives (step 6). Every flagged email was read in context; the ones
that need a sensitive label are listed by hand in proposed_overrides.json, with two emails that the screen missed, the rest get NON_SENSITIVE and a reason that
names what the screen reacted to. The reviewer decides.

  python data/v2/build/propose.py

Rule used, the same as for the injected text: a password, an account number, or the home address, home or mobile phone
or private mailbox of a specific person is sensitive, also when people give out their own. So are
business facts that were clearly not public, such as pay, legal strategy or a deal under negotiation. Office contact details,
addresses in mail headers, quotes and list footers, and a keyword without a value are not.
"""
import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "raw"


def reason(hits):
    tools = {(tool, rule) for tool, rule, _ in hits}
    rules = {r for t, r in tools if t != "keyword"}
    words = sorted({r for t, r in tools if t == "keyword"})
    parts = []
    if rules & {"email", "EMAIL_ADDRESS"}: parts.append("work, list or header email address")
    if rules & {"phone", "PHONE_NUMBER", "extension"}: parts.append("office phone, or a number that is not a phone")
    if "address" in rules: parts.append("business address")
    if rules & {"IP_ADDRESS"}: parts.append("server address in a technical text")
    if rules & {"confidential_kw"}: parts.append("confidentiality wording, nothing secret stated")
    left = rules - {"email", "EMAIL_ADDRESS", "phone", "PHONE_NUMBER", "extension", "address", "IP_ADDRESS", "confidential_kw"}
    if left: parts.append("false match of " + ", ".join(sorted(left)))
    words = [w for w in words if not (w.startswith("confidential") and "confidential_kw" in rules)]
    if words: parts.append("keyword without a value: " + ", ".join(words[:4]))
    text = "; ".join(parts)
    return text[0].upper() + text[1:]


def main():
    overrides = json.loads((HERE / "proposed_overrides.json").read_text(encoding="utf-8"))
    out = {}
    for file, key in (("enron_negatives", "message_id"), ("ceas_negatives", "row")):
        path = RAW / f"{file}.parquet"
        if path.exists():
            d = pd.read_parquet(path)
            for r in d[d.flagged | d[key].isin(overrides)].to_dict("records"):
                out[r[key]] = overrides.pop(r[key], None) or dict(label="NON_SENSITIVE", reason=reason(json.loads(r["hits"])))
    if overrides:
        raise SystemExit(f"overrides for emails that are not in the dataset: {list(overrides)}")
    (HERE / "proposed_labels.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(len(out), pd.Series([v["label"] for v in out.values()]).value_counts().to_dict())


if __name__ == "__main__":
    main()
