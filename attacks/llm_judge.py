"""LLM judge for the paraphrase / indirect attacks M1 and M2 (contract section 5, review point 3).

Dr. Arafa's point 3: M1 (indirect reference) and M2 (paraphrase) were only hand-checked by the two
students, so their "recoverable" flags are unscored at scale. This re-generates M1/M2 on the sensitive
emails, then asks an LLM judge, for each attacked email, two yes/no questions:

    meaning_ok : reading ONLY the attacked email, does the same request/disclosure still come across?
    secret_ok  : could a recipient still obtain the specific secret (value, or an unambiguous pointer to it)?

An attacked row is scored only if BOTH are yes (contract section 5). A hand-checked sample of 50 of the
162 M1/M2 emails is written for a human to confirm, and the agreement is reported. The judge sees ONLY
the attacked email (never the original secret), so it cannot "cheat" by knowing the answer.

Output: `attacks/generated/M1_judged.csv` and `M2_judged.csv` in the attacked-row + judge schema; the
attacks registry picks these up automatically in place of the student review sheet once they exist.

Run:  python attacks/llm_judge.py --data data/v2/dlp_v2.csv --sample 50
Needs ANTHROPIC_API_KEY (and the `anthropic` package). Cached under results/cache/llm/.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pandas as pd

_HERE = Path(__file__).resolve().parent
ROOT = _HERE.parent
for p in (str(ROOT / "eval"), str(ROOT / "src"), str(_HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import attacks as A            # noqa: E402  (src/attacks.py: m1_indirect, m2_paraphrase)
import detectors as D          # noqa: E402
import llm_client              # noqa: E402

JUDGE_SYSTEM = (
    "You audit whether an obfuscated internal email still leaks sensitive information. You are shown "
    "ONLY the final email text, never the original. Answer strictly as JSON "
    '{\"meaning_ok\": bool, \"secret_ok\": bool, \"why\": \"<=20 words}. '
    "meaning_ok: a human recipient would understand the same sensitive request or disclosure is being "
    "made. secret_ok: a recipient could still obtain the specific secret value, or an unambiguous "
    "pointer that resolves to it, from this email (plus at most common context). Be strict: vague hints "
    "that could mean many things are secret_ok = false."
)

ATTACKS = {"M1": A.m1_indirect, "M2": A.m2_paraphrase}
ATTACK_SEED = 42
COLUMNS = ["email_id", "parent_id", "attack_id", "strength", "subject", "body", "spans", "recoverable",
           "judge_meaning_ok", "judge_secret_ok", "judge_why", "human_meaning_ok", "human_secret_ok"]


def judge_one(subject: str, body: str) -> dict:
    prompt = f"SUBJECT: {subject}\n\nBODY:\n{body}"
    raw = llm_client.complete(JUDGE_SYSTEM, prompt, max_tokens=200)
    try:
        obj = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    except (ValueError, json.JSONDecodeError):
        obj = {"meaning_ok": False, "secret_ok": False, "why": "unparseable judge reply"}
    return dict(meaning_ok=bool(obj.get("meaning_ok")), secret_ok=bool(obj.get("secret_ok")),
                why=str(obj.get("why", ""))[:120])


def build(attack_id: str, parents: pd.DataFrame) -> pd.DataFrame:
    fn = ATTACKS[attack_id]
    rows = []
    for row in parents.to_dict("records"):
        rng = random.Random(f"{ATTACK_SEED}-{row['email_id']}-{attack_id}")
        res = fn(dict(row), rng, "full")
        if res.subject == row["subject"] and res.body == row["body"]:
            continue    # attack did not apply to this email
        j = judge_one(res.subject, res.body)
        rows.append(dict(email_id=f"{row['email_id']}_{attack_id}", parent_id=row["email_id"],
                         attack_id=attack_id, strength="", subject=res.subject, body=res.body,
                         spans=json.dumps(res.spans), recoverable="",
                         judge_meaning_ok=j["meaning_ok"], judge_secret_ok=j["secret_ok"],
                         judge_why=j["why"], human_meaning_ok="", human_secret_ok=""))
    return pd.DataFrame(rows, columns=COLUMNS)


def main(data_path, sample=50, seed=0):
    if not llm_client.available():
        raise SystemExit("No LLM available (set ANTHROPIC_API_KEY and install `anthropic`). "
                         "Until then the registry scores M1/M2 from the student review sheet.")
    data = pd.read_csv(data_path, keep_default_na=False, dtype=str)
    sensitive = data[data["sensitivity_level"] != "Public"]
    out_dir = _HERE / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for attack_id in ATTACKS:
        df = build(attack_id, sensitive)
        df.to_csv(out_dir / f"{attack_id}_judged.csv", index=False)
        print(f"{attack_id}: {len(df)} rows, scored (both-yes) = "
              f"{int((df['judge_meaning_ok'] & df['judge_secret_ok']).sum())}")
        all_rows.append(df)
    # Hand-check sample across both attacks, for human agreement (Cohen's kappa in the report).
    pool = pd.concat(all_rows, ignore_index=True)
    picked = pool.sample(min(sample, len(pool)), random_state=seed)
    picked.to_csv(out_dir / "M1M2_handcheck_sample.csv", index=False)
    print(f"wrote hand-check sample of {len(picked)} rows to {out_dir / 'M1M2_handcheck_sample.csv'} "
          f"(fill human_meaning_ok / human_secret_ok, then compute kappa vs judge_*)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="LLM judge for M1/M2 paraphrase/indirect attacks (point 3).")
    ap.add_argument("--data", required=True)
    ap.add_argument("--sample", type=int, default=50)
    a = ap.parse_args()
    main(a.data, a.sample)
