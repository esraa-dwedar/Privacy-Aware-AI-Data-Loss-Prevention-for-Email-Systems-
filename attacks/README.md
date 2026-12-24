# attacks/ — Person B (Belal)

The attacks workstream for the revised DLP evaluation. Closes Dr. Arafa's review points **2**
(evaluation was circular), **3** (no adaptive attacker; paraphrase unscored), **8** (masking judged by
coverage, not leakage) and the threat-realism note. Plugs into Nouran's runner through
`eval/contract.md` (section 5): the runner loads `registry.py` by path and prefers it over the built-in
attacks.

## Files

| File | What it is |
|---|---|
| `threat_model.md` | The threat model. The **only** input the post-freeze/red-team attacks may see (never the normaliser or `defences/`), which is what makes the evaluation non-circular (point 2). |
| `registry.py` | `ATTACKS` (v1 suite + post-freeze P* + any generated R*) and `ADAPTIVE` (A1). Loaded by the runner. |
| `post_freeze.py` | New **unseen** attack families P1–P4, written after `defences-frozen` to the threat model only (point 2). |
| `adaptive.py` | A1, a black-box **label-only, query-budgeted** TextBugger-style attacker (point 3). Reports at budgets 10/50/200. |
| `masking_leakage.py` | Masking **leakage** (secret still readable after masking) and **over-masking**, per category (point 8). |
| `red_team.py` | LLM red-team families R1/R2, prompted with the threat model only (point 2). |
| `llm_judge.py` | LLM judge that scores the paraphrase/indirect attacks M1/M2, with a hand-checked sample (point 3). |
| `llm_client.py` | Tiny cached Claude client (caches to `results/cache/llm/`); no-ops cleanly without an API key. |
| `generated/` | Output of the LLM scripts (R*/judged M1/M2 CSVs + manifest). The registry auto-discovers them. |
| `tests/` | Unit tests for all of the above (`python -m pytest attacks/tests`). |

## Attack families

| id | family | split | human-decodable | what it does |
|---|---|---|---|---|
| C1–H2 | Character/Encoding/Structural/Semantic/Hybrid | train / heldout_v1 | mostly yes (E1/E2/H2 no) | the 18 v1 attacks, unchanged |
| P1 | Character | post_freeze | yes | combining-diacritic overlay |
| P2 | Character | post_freeze | yes | invisible zero-width / tag-char interleave |
| P3 | Character | post_freeze | yes | exotic (non-ASCII) space spacing |
| P4 | Structural | post_freeze | yes | secret moved into a `ref | value` table |
| R1, R2 | RedTeam | post_freeze | yes | LLM rewrites (subtle / creative), judged before scoring |
| A1 | Adaptive | adaptive | yes | label-only query-budgeted greedy search |

Each attacked row is kept only if its secret is **verified recoverable** (an inverse reads the exact
secret back) or, for paraphrase/red-team rows, the LLM judge plus a hand-checked sample confirm the
meaning and the secret survive. Results are reported **per family and per attack split**, never pooled.

## How to run

```bash
# runs with the shared runner; post-freeze results need Esraa's `defences-frozen` tag first
python eval/run_all.py --data data/v2/dlp_v2.csv --pipelines regex,presidio,tfidf,tagger \
    --defences none,norm,adv,norm+adv --attacks all --adaptive all --out results/v2/runs/<id>

# masking leakage from a finished run
python attacks/masking_leakage.py results/v2/runs/<id> --data data/v2/dlp_v2.csv

# LLM red team and M1/M2 judge (need ANTHROPIC_API_KEY; cached, so reruns are free)
python attacks/red_team.py --data data/v2/dlp_v2.csv --per-family 120
python attacks/llm_judge.py --data data/v2/dlp_v2.csv --sample 50
```

Until the LLM scripts are run, the registry simply has no R* families and scores M1/M2 from the
students' review sheet, so the pipeline runs end-to-end without any API access.

## Status (24 Dec)

- Done and tested: registry, post-freeze P1–P4, adaptive A1, masking-leakage, the LLM scripts and the
  threat model. `python -m pytest attacks/tests` passes.
- Waiting on others: the `defences-frozen` tag (Esraa) before post-freeze/red-team results count; the
  v2 dataset (Nouran) for the final numbers. All of the above already runs on v1 today.
- Needs an API key to produce real rows: `red_team.py` and `llm_judge.py` (scaffolding + caching done).
