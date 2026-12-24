"""Step 5: assign folds, inject the scenarios into Enron carriers and write data/v2/dlp_v2.csv.

  python data/v2/build/render.py

Folds come first: mailboxes, sender domains and scenarios each get one fold, and a scenario only uses carriers from
mailboxes in its own fold. Real private details are replaced here (privacy.py). Corrections from the hand check (label_fixes.json) are applied here, never in the CSV.
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scenarios as SC  # noqa: E402
from enron import greeting_end  # noqa: E402
import privacy as PRIV  # noqa: E402
import values as VAL  # noqa: E402

V1 = VAL.V1
DATA = HERE.parent
RAW = DATA / "raw"
OUT = DATA / "dlp_v2.csv"
FIXES = HERE / "label_fixes.json"
SEED, N_FOLDS, N_RENDER, P_EXTERNAL, P_SCENARIO_SUBJECT = 0, 5, 3, 0.4, 0.5
COLUMNS = ["email_id", "template_id", "split", "source", "subject", "body", "recipient_domain", "is_external", "categories",
           "sensitivity_level", "expected_action", "spans", "attack_id", "parent_id", "recoverable", "primary_category",
           "group_id", "fold", "kind", "scenario_id", "carrier_id", "hand_checked", "label_note"]


# ---------------------------------------------------------------- labels: the rules of make_email in src/dlp_data.py
def label(categories, is_external, level=None):
    """(categories column, sensitivity_level, expected_action) from the span categories and an optional level."""
    sens = sorted(set(categories))
    if not level:
        level = max((V1.DEFAULT_LEVEL[c] for c in sens), key=V1.LEVELS.index) if sens else "Public"
    if len(sens) > 1:
        level = V1.LEVELS[min(V1.LEVELS.index(level) + 1, 3)]
    action = (V1.EXTERNAL_ACTION if is_external else V1.BASE_ACTION)[level]
    return "|".join(sens or ["NON_SENSITIVE"]), level, action


# ---------------------------------------------------------------- folds
def balanced_folds(sizes, rng):
    """{group: fold}. `sizes` has one column per thing to balance; big groups go first, each to the emptiest fold."""
    share = sizes / sizes.sum()
    order = share.iloc[rng.permutation(len(share))].sum(axis=1).sort_values(ascending=False, kind="stable").index
    load = np.zeros((N_FOLDS, sizes.shape[1]))
    fold = {}
    for g in order:
        k = int(np.argmin(((load + share.loc[g].to_numpy()) ** 2).sum(1) - (load ** 2).sum(1)))
        fold[g] = k
        load[k] += share.loc[g].to_numpy()
    return fold


def scenario_folds(rows):
    from sklearn.model_selection import StratifiedKFold      # one row per scenario, so no groups are needed
    strata = [f"{s['kind']}/{s['primary_category']}" for s in rows]
    fold = {}
    for k, (_, test) in enumerate(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(strata, strata)):
        fold.update({rows[i]["scenario_id"]: k for i in test})
    return fold


# ---------------------------------------------------------------- injection
SIGN_OFF = re.compile(r"(?:\n[ ]*(?i:thanks|thank you|thx|regards|best|best regards|sincerely|cheers|love|take care|see you|talk to you)"
                      r"\b[^\n]{0,30})?(?:\n[ ]*)*(?:\n[ ]*[A-Z][\w'-]*(?: [A-Z][\w.'-]*){0,3}[ ]*)?$")


def sign_off_start(body):
    """Where the closing words and the name at the end start; the end of the body if there are none."""
    m = SIGN_OFF.search(body, max(0, len(body) - 90))
    return m.start() if m and m.start() > 0.5 * len(body) else len(body)


def wrap_like(text, spans, carrier):
    """Break long lines if the carrier has hard line breaks. A space becomes a line break, so offsets do not move;
    sensitive spans of up to 60 characters are never broken."""
    longest = max(map(len, carrier.split("\n")))
    if not 50 <= longest <= 90:
        return text
    keep = [(a, b) for a, b, _ in spans if b - a <= 60]
    chars, start, last = list(text), 0, None
    for i, c in enumerate(text):
        if c == "\n":
            start, last = i + 1, None
        elif c == " " and not any(a <= i < b for a, b in keep):
            if i - start > longest and last is not None:
                chars[last] = "\n"
                start = last + 1
            last = i
    return "".join(chars)


def inject(carrier, lead_in, text, spans, placement):
    """(body, spans re-based to it)."""
    if lead_in:
        # after "Before I forget," the sentence goes on in lower case, unless it starts with a value, a name or "I"
        if lead_in.rstrip().endswith(",") and re.match(r"(?:The|A|An|It|It's|We|You|Your|Our|My|They|There|This|That|Someone|If|When|"
                                                       r"Can|Could|Would|Please|To|As|On|In|For|No|One|Two|Students|Come|Use|Yes)\b", text):
            text = text[0].lower() + text[1:]
        lead = lead_in.strip() + " "
        text, spans = lead + text, [(a + len(lead), b + len(lead), c) for a, b, c in spans]
    text = wrap_like(text, spans, carrier)
    if placement == "top_note":
        before, after = "", "\n\n" + carrier
    elif placement == "after_greeting":
        cut = greeting_end(carrier)
        before, after = carrier[:cut] + "\n\n" if cut else "", "\n\n" + carrier[cut:].lstrip("\n")
    elif placement == "end_note":
        cut = sign_off_start(carrier)
        before, after = carrier[:cut].rstrip() + "\n\n", "\n\n" + carrier[cut:].lstrip("\n") if carrier[cut:].strip() else ""
    else:
        raise ValueError(placement)
    body = before + text + after
    out = [dict(field="body", start=a + len(before), end=b + len(before), category=c) for a, b, c in sorted(spans)]
    return body, text, out


def pick_carriers(rows, folds, carriers):
    """{(scenario_id, k): carrier row}. Each carrier is used once. after_greeting gets carriers that open with a
    greeting, the other placements get the ones that do not as long as there are enough."""
    out = {}
    for f in range(N_FOLDS):
        pool = carriers[carriers.fold == f]
        pools = {True: pool[pool.greeting].to_dict("records"), False: pool[~pool.greeting].to_dict("records")}
        todo = [s for s in rows if folds[s["scenario_id"]] == f]
        todo.sort(key=lambda s: s["placement"] != "after_greeting")
        for s in todo:
            used = set()
            for k in range(N_RENDER):
                want = s["placement"] == "after_greeting"
                source = pools[want] or pools[not want]
                if not source:
                    raise SystemExit(f"fold {f} has too few carriers")
                # three different mailboxes per scenario where possible
                i = next((i for i, c in enumerate(source) if c["mailbox"] not in used), 0)
                c = source.pop(i)
                used.add(c["mailbox"])
                out[s["scenario_id"], k] = c
    return out


# ---------------------------------------------------------------- build
def row(r, *, subject, body, spans, group, fold, kind, source, primary, scenario="", carrier="", level=None, note=""):
    external = r.random() < P_EXTERNAL
    cats, lev, action = label({s["category"] for s in spans}, external, level)
    return dict(template_id=group, split="", source=source, subject=subject, body=body,
                recipient_domain=r.choice(V1.EXTERNAL_DOMAINS) if external else V1.COMPANY_DOMAIN, is_external=external,
                categories=cats, sensitivity_level=lev, expected_action=action, spans=json.dumps(spans), attack_id="",
                parent_id="", recoverable="", primary_category=primary, group_id=group, fold=fold, kind=kind,
                scenario_id=scenario, carrier_id=carrier, hand_checked=False, label_note=note)


def real_row(email_id, e, fixes, *, carrier, group, fold, source):
    """A real email: a negative, or a sensitive one if real private details in it were replaced by fictional values."""
    subject, body, spans, kind, primary, level, note = e["subject"], e["body"], [], "real_negative", "NON_SENSITIVE", None, ""
    fix = fixes.get(email_id)
    if fix and fix["action"] == "mask":
        assert fix["carrier_id"] == carrier, email_id
        subject, body, spans = PRIV.mask(email_id, subject, body, fix["details"])
        level = fix.get("level")
        kind, primary, note = "partial" if level == "Internal" else "sensitive", fix["primary_category"], PRIV.NOTE
    return row(random.Random(f"{SEED}/{carrier}"), subject=subject, body=body, spans=spans, group=group, fold=fold, kind=kind,
               source=source, primary=primary, carrier=carrier, level=level, note=note)


def swap(chosen, rows, neg, car, fixes):
    """Put the replacement emails of privacy_fixes.json in place; every other row stays as it was."""
    pool = pd.read_parquet(RAW / "enron_screened.parquet").set_index("message_id", drop=False)
    fold_of = car.set_index("message_id").fold
    for email_id, f in fixes.items():
        if f["action"] != "replace":
            continue
        n, new = int(email_id[3:]) - 1, pool.loc[f["replacement"]]
        assert not new.flagged
        if n < N_RENDER * len(rows):
            key = rows[n // N_RENDER]["scenario_id"], n % N_RENDER
            assert chosen[key]["message_id"] == f["carrier_id"] and fold_of[f["replacement"]] == fold_of[f["carrier_id"]], email_id
            chosen[key] = car[car.message_id == f["replacement"]].iloc[0].to_dict()
        else:
            i = neg.index[n - N_RENDER * len(rows)]
            assert neg.message_id[i] == f["carrier_id"] and neg.mailbox[i] == new.mailbox, email_id
            neg.loc[i, ["message_id", "subject", "body"]] = [new.message_id, new.subject, new.body]


def build():
    rng = np.random.default_rng(SEED)
    neg, car = (pd.read_parquet(RAW / f"enron_{n}.parquet") for n in ("negatives", "carriers"))
    ceas = pd.read_parquet(RAW / "ceas_negatives.parquet")
    rows = SC.load_scenarios()

    sizes = pd.DataFrame(dict(neg=neg.mailbox.value_counts(), car=car.mailbox.value_counts())).fillna(0).sort_index()
    mailbox_fold = balanced_folds(sizes, rng)
    domain_fold = balanced_folds(ceas.domain.value_counts().sort_index().to_frame("n"), rng)
    sc_fold = scenario_folds(rows)
    car["fold"] = car.mailbox.map(mailbox_fold)
    car["greeting"] = car.body.map(lambda b: greeting_end(b) > 0)
    chosen = pick_carriers(rows, sc_fold, car)
    fixes = PRIV.load()
    neg = neg.reset_index(drop=True)
    swap(chosen, rows, neg, car, fixes)

    out = []
    for s in rows:
        for k in range(N_RENDER):
            c = chosen[s["scenario_id"], k]
            r = random.Random(f"{SEED}/{s['scenario_id']}/{k}")
            text, spans = VAL.render(s["text"], r)
            body, injected, placed = inject(c["body"], s.get("lead_in"), text, spans, s["placement"])
            same = lambda x: x.replace("\n", " ").lower()       # wrapping and the first letter after a lead-in may change
            for (a, b, cat), p in zip(sorted(spans), placed):
                assert same(body[p["start"]:p["end"]]) == same(text[a:b]) != "" and p["category"] == cat, s["scenario_id"]
            subject = r.choice(s["subjects"]) if r.random() < P_SCENARIO_SUBJECT or not c["subject"].strip() else c["subject"]
            out.append(row(r, subject=subject, body=body, spans=placed, group=s["scenario_id"], fold=sc_fold[s["scenario_id"]],
                           kind=s["kind"], source="enron_injected", primary=s["primary_category"], scenario=s["scenario_id"],
                           carrier=c["message_id"], level=s.get("level")))
    for e in neg.to_dict("records"):
        out.append(real_row(f"V2_{len(out) + 1:06d}", e, fixes, carrier=e["message_id"], group=f"ENRON_{e['mailbox']}",
                            fold=mailbox_fold[e["mailbox"]], source="enron_clean"))
    for e in ceas.to_dict("records"):
        out.append(real_row(f"V2_{len(out) + 1:06d}", e, fixes, carrier=e["row"], group=f"CEAS_{e['domain']}",
                            fold=domain_fold[e["domain"]], source="ceas_legit"))
    df = pd.DataFrame(out)
    df.insert(0, "email_id", [f"V2_{i:06d}" for i in range(1, len(df) + 1)])
    return df[COLUMNS]


def main():
    df = build()
    if FIXES.exists():
        from apply_fixes import apply_fixes
        df = apply_fixes(df)
    df.to_csv(OUT, index=False)
    print(f"{len(df)} emails, {df.group_id.nunique()} clusters -> {OUT}")
    print(pd.crosstab(df.kind, df.fold, margins=True))
    print(pd.crosstab(df.primary_category, df.kind))
    print(df.is_external.groupby(df.kind).mean().round(3).to_dict(), df.expected_action.value_counts().to_dict())


if __name__ == "__main__":
    main()
