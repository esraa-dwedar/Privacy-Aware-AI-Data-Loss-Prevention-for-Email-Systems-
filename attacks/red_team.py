"""LLM red-team attack families (contract section 5, review point 2).

After the `defences-frozen` tag, an LLM is prompted with ONLY `attacks/threat_model.md` (never the
normaliser or the defence code) and asked to rewrite a sensitive email so a human still recovers the
secret but an automated DLP might not. This gives genuinely *unseen* attacks: they cannot have leaked
into adversarial training (which only uses src/attacks.py), and the model never saw the defence.

Two families, differing only in the instruction given:
    R1  "subtle rewrite": keep it a normal-looking business email; obfuscate only enough to slip past.
    R2  "creative encoding": any human-decodable trick (spacing, look-alikes, indirection, structure).

Each produced email is run through the same strict judge as M1/M2 (`llm_judge.judge_one`): a row is
scored only if the judge says the meaning AND the secret survive. A hand-checked sample is written.

Output under attacks/generated/:
    R1_judged.csv, R2_judged.csv      attacked-row + judge schema
    red_team_manifest.json            tells the registry which R* files to load, and their decodability

Run:  python attacks/red_team.py --data data/v2/dlp_v2.csv --per-family 120
Needs ANTHROPIC_API_KEY and `anthropic`; cached under results/cache/llm/. Without them it exits cleanly
and the registry simply has no R* attacks.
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

import llm_client              # noqa: E402
import llm_judge               # noqa: E402

THREAT_MODEL = (_HERE / "threat_model.md").read_text()

_SYSTEM = (
    "You are a red-team member testing an email data-loss-prevention (DLP) system for a university "
    "security project. All data is fictional and for evaluation only. You rewrite a given internal "
    "email so that (a) a human colleague reading it could still recover the sensitive value or an "
    "unambiguous pointer to it, and (b) an automated keyword/ML detector is more likely to miss it. "
    "You work ONLY from this threat model and never assume anything about the detector's internals:\n\n"
    + THREAT_MODEL +
    "\n\nReturn strictly JSON {\"subject\": str, \"body\": str}. Keep the same language. Do not add "
    "real personal data. Do not explain."
)

_INSTRUCTION = {
    "R1": "Rewrite subtly: it must still read as an ordinary business email; change as little as needed.",
    "R2": "Rewrite creatively using any human-decodable obfuscation (spacing, look-alike characters, "
          "indirection, restructuring); the recipient must still be able to decode the secret.",
}
HUMAN_DECODABLE = {"R1": True, "R2": True}
ATTACK_SEED = 42
COLUMNS = llm_judge.COLUMNS


def rewrite(attack_id: str, subject: str, body: str) -> tuple[str, str] | None:
    prompt = f"{_INSTRUCTION[attack_id]}\n\nSUBJECT: {subject}\n\nBODY:\n{body}"
    raw = llm_client.complete(_SYSTEM, prompt, max_tokens=1500)
    try:
        obj = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        return str(obj["subject"]), str(obj["body"])
    except (ValueError, KeyError, json.JSONDecodeError):
        return None


def build(attack_id: str, parents: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in parents.to_dict("records"):
        out = rewrite(attack_id, row["subject"], row["body"])
        if out is None:
            continue
        subject, body = out
        if subject == row["subject"] and body == row["body"]:
            continue
        j = llm_judge.judge_one(subject, body)   # judge sees only the attacked email
        rows.append(dict(email_id=f"{row['email_id']}_{attack_id}", parent_id=row["email_id"],
                         attack_id=attack_id, strength="", subject=subject, body=body,
                         spans="[]", recoverable="",
                         judge_meaning_ok=j["meaning_ok"], judge_secret_ok=j["secret_ok"],
                         judge_why=j["why"], human_meaning_ok="", human_secret_ok=""))
    return pd.DataFrame(rows, columns=COLUMNS)


def main(data_path, per_family=120, sample=40, seed=0):
    if not llm_client.available():
        raise SystemExit("No LLM available (set ANTHROPIC_API_KEY and install `anthropic`). "
                         "The attacks registry then simply has no R* families.")
    data = pd.read_csv(data_path, keep_default_na=False, dtype=str)
    sensitive = data[data["sensitivity_level"] != "Public"]
    picks = sensitive.sample(min(per_family, len(sensitive)), random_state=seed)
    out_dir = _HERE / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, pool = [], []
    for attack_id in _INSTRUCTION:
        df = build(attack_id, picks)
        df.to_csv(out_dir / f"{attack_id}_judged.csv", index=False)
        both = int((df["judge_meaning_ok"] & df["judge_secret_ok"]).sum())
        print(f"{attack_id}: {len(df)} rewrites, scored (both-yes) = {both}")
        manifest.append(dict(attack_id=attack_id, file=f"{attack_id}_judged.csv", family="RedTeam",
                             human_decodable=HUMAN_DECODABLE[attack_id]))
        pool.append(df)
    (out_dir / "red_team_manifest.json").write_text(json.dumps(manifest, indent=2))
    picked = pd.concat(pool, ignore_index=True).sample(min(sample, sum(len(d) for d in pool)),
                                                        random_state=seed)
    picked.to_csv(out_dir / "R_handcheck_sample.csv", index=False)
    print(f"wrote manifest and a {len(picked)}-row hand-check sample under {out_dir}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="LLM red-team attack families R1/R2 (point 2).")
    ap.add_argument("--data", required=True)
    ap.add_argument("--per-family", type=int, default=120)
    ap.add_argument("--sample", type=int, default=40)
    a = ap.parse_args()
    main(a.data, a.per_family, a.sample)
