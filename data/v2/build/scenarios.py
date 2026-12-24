"""Step 4: check the scenarios.

  python data/v2/build/scenarios.py --check data/v2/scenarios/b01.jsonl    format and rendering of one batch
  python data/v2/build/scenarios.py                                        all batches: format, near-duplicates,
                                       similarity to the 68 v1 templates, counts -> scenarios/report.json
"""
import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import values as VAL  # noqa: E402

SCENARIO_DIR = HERE.parent / "scenarios"
CATEGORIES = ("CREDENTIAL", "FINANCIAL", "PERSONAL_ID", "BUSINESS_CONFIDENTIAL")
KINDS = ("sensitive", "partial", "hard_negative", "lookalike")
PLACEMENTS = ("top_note", "after_greeting", "end_note")
REQUIRED = {"scenario_id", "kind", "primary_category", "subjects", "text", "placement", "situation_seed"}
OPTIONAL = {"level", "lead_in", "categories", "indirect"}
N_RENDER = 3


def read_batch(path):
    rows = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{n}: not valid JSON: {e}")
    return rows


def load_scenarios():
    return [dict(s, batch=p.stem) for p in sorted(SCENARIO_DIR.glob("b*.jsonl")) for s in read_batch(p)]


def declared(s):
    """The categories a scenario says it contains: `categories` for multi-category ones, else the primary one."""
    if s["primary_category"] == "NON_SENSITIVE":
        return set()
    return set(s.get("categories") or [s["primary_category"]])


def plain(text):
    """The text without markup and values (options are kept)."""
    text = re.sub(r"\[\[\s*[A-Z_]+\s*:", "", text).replace("]]", "")
    text = re.sub(r"\{([^{}|]*)\}", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"[{}|]", " ", text)).strip()


def problems(s):
    """Everything wrong with one scenario, as a list of messages."""
    keys = set(s)
    if REQUIRED - keys:
        return [f"missing {sorted(REQUIRED - keys)}"]
    out = [f"unknown field {k}" for k in sorted(keys - REQUIRED - OPTIONAL - {"batch"})]
    if not re.fullmatch(r"SCN_\d{4}", s["scenario_id"]): out.append("scenario_id must look like SCN_0001")
    if s["kind"] not in KINDS: out.append(f"kind {s['kind']}")
    if s["placement"] not in PLACEMENTS: out.append(f"placement {s['placement']}")
    subjects = s["subjects"]
    if not isinstance(subjects, list) or len(subjects) != 3 or len(set(subjects)) != 3:
        out.append("subjects must be three different strings")
    elif any(re.search(r"[{}\[\]]", x) or not x.strip() for x in subjects):
        out.append("subjects must be plain text without generators or markup")
    clean = s["kind"] in ("hard_negative", "lookalike")
    if clean != (s["primary_category"] == "NON_SENSITIVE"):
        out.append("primary_category must be NON_SENSITIVE exactly for hard_negative and lookalike")
    elif not clean and s["primary_category"] not in CATEGORIES:
        out.append(f"primary_category {s['primary_category']}")
    if s["primary_category"] not in declared(s) and not clean: out.append("categories must include primary_category")
    if (s["kind"] == "partial") != (s.get("level") == "Internal"): out.append("level Internal goes with kind partial")
    if re.search(r"[{}\[\]]", s.get("lead_in") or ""): out.append("lead_in must be plain text")
    literal = plain(s["text"]) + " " + (s.get("lead_in") or "") + " " + " ".join(map(str, subjects))
    if re.search(r"\d{3,}", literal): out.append("typed number of 3 or more digits: use a generator")
    if re.search(r"\S@\S", literal): out.append("typed address or password: use a generator")
    for seed in range(N_RENDER):
        try:
            text, spans = VAL.render(s["text"], random.Random(seed))
        except Exception as e:
            out.append(f"does not render: {type(e).__name__} {e}")
            break
        if re.search(r"\{|\}|\[\[|\]\]", text): out.append("markup left after rendering"); break
        if any(not text[a:b].strip() for a, b, _ in spans): out.append("empty span"); break
        if {c for *_, c in spans} != declared(s):
            out.append(f"spans {sorted({c for *_, c in spans})} but declared {sorted(declared(s))}"); break
    return out


def check(path):
    rows, bad = read_batch(path), 0
    for s in rows:
        for p in problems(s):
            bad += 1
            print(f"{s.get('scenario_id', '?')}: {p}")
    ids = [s.get("scenario_id") for s in rows]
    if len(set(ids)) != len(ids): bad += 1; print("duplicate scenario_id")
    print(f"{path}: {len(rows)} scenarios, {bad} problems")
    return bad


MAX_WITHIN, MAX_V1, MAX_PHRASE = 0.85, 0.60, 0.60


def similarities(texts, others=()):
    """Cosine similarity of TF-IDF vectors of character 3- to 5-grams: (texts x texts, texts x others)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform([*texts, *others])
    X, Y = X[:len(texts)], X[len(texts):]
    return (X @ X.T).toarray(), (X @ Y.T).toarray()


def repeated_phrases(rows):
    """Pairs of scenarios whose sensitive phrases (5 words or more without the values) are nearly the same: the
    same indirect secret in two scenarios would leak across folds although the texts as a whole differ."""
    import numpy as np
    found = [(s["scenario_id"], plain(m)) for s in rows for m in re.findall(r"\[\[[A-Z_]+:(.*?)\]\]", s["text"], re.S)]
    found = [(i, t) for i, t in found if len(t.split()) >= 5]
    sim, _ = similarities([t for _, t in found])
    return [(found[a][0], found[b][0], round(float(sim[a, b]), 3)) for a, b in zip(*np.where(np.triu(sim, 1) > MAX_PHRASE))
            if found[a][0] != found[b][0]]


def report():
    from collections import Counter
    import numpy as np
    rows = load_scenarios()
    bad = [(s["scenario_id"], p) for s in rows for p in problems(s)]
    ids = [s["scenario_id"] for s in rows]
    if len(set(ids)) != len(ids): bad.append(("all", "scenario ids repeat"))
    texts = [plain(s["text"]) for s in rows]
    v1 = [plain(t["body"]) for t in VAL.V1.T]
    within, old = similarities(texts, v1)
    np.fill_diagonal(within, 0)
    pairs = [(ids[i], ids[j], round(float(within[i, j]), 3)) for i, j in zip(*np.where(np.triu(within) > MAX_WITHIN))]
    close = [(ids[i], VAL.V1.T[int(old[i].argmax())]["template_id"], round(float(old[i].max()), 3))
             for i in np.where(old.max(1) > MAX_V1)[0]]
    phrases = repeated_phrases(rows)
    dist = lambda x: dict(median=round(float(np.median(x)), 3), p95=round(float(np.percentile(x, 95)), 3), max=round(float(x.max()), 3))
    words = np.array([len(VAL.render(s["text"], random.Random(0))[0].split()) for s in rows])
    count = lambda f: dict(sorted(Counter(map(f, rows)).items()))
    out = dict(
        scenarios=len(rows), problems=bad, near_duplicates_above_0_85=pairs, repeated_phrases_above_0_60=phrases, close_to_v1_above_0_60=close,
        similarity_to_closest_v1_template=dist(old.max(1)), similarity_to_closest_new_scenario=dist(within.max(1)),
        kind=count(lambda s: s["kind"]), kind_category=count(lambda s: f"{s['kind']}/{s['primary_category']}"),
        level_override=count(lambda s: s.get("level", "default")), placement=count(lambda s: s["placement"]),
        indirect=count(lambda s: f"{s['primary_category']}/{bool(s.get('indirect'))}"),
        multi_category=sum(len(declared(s)) > 1 for s in rows), with_lead_in=sum(bool(s.get("lead_in")) for s in rows),
        words=dict(min=int(words.min()), median=float(np.median(words)), p95=float(np.percentile(words, 95)), max=int(words.max())))
    (SCENARIO_DIR / "report.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))
    return len(bad) + len(pairs) + len(close) + len(phrases)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check")
    a = p.parse_args()
    sys.exit(1 if (check(a.check) if a.check else report()) else 0)
