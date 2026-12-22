"""Prediction records (contract section 6.2)."""
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA = pa.schema([
    ("run_id", pa.string()), ("dataset", pa.string()), ("fold", pa.int64()), ("seed", pa.int64()),
    ("pipeline", pa.string()), ("defence", pa.string()),
    ("attack_id", pa.string()), ("strength", pa.string()),
    ("budget", pa.int64()), ("queries_used", pa.int64()),           # null unless adaptive
    ("email_id", pa.string()), ("parent_id", pa.string()), ("group_id", pa.string()),
    ("kind", pa.string()), ("source", pa.string()),
    ("family", pa.string()), ("attack_split", pa.string()), ("human_decodable", pa.bool_()),   # null if clean
    ("gold_level", pa.string()), ("gold_categories", pa.string()),
    ("pred_level", pa.string()), ("pred_categories", pa.string()), ("pred_action", pa.string()),
    ("score", pa.float64()), ("threshold", pa.float64()),           # NaN if the analyzer has no score
    ("latency_ms", pa.float64()), ("pred_spans", pa.string()),
])
RECORD_COLUMNS = SCHEMA.names
# filled in when a cached part is written to a run folder
RUN_COLUMNS = ["run_id", "dataset", "fold", "seed", "pipeline", "defence"]


def predict(analyzer, rows, parents=None, family="", attack_split="", human_decodable=None):
    """Records (without RUN_COLUMNS) of one analyzer on clean rows, or on attacked rows of `parents`.

    Labels, group, kind, source and recipient of an attacked email are those of its clean parent.
    pred_spans are offsets in email_text(subject, body) as the detectors saw it, so under a normalising
    defence they refer to the normalised text."""
    attacked = parents is not None
    label_of = (parents if attacked else rows).set_index("email_id")
    has_score = hasattr(analyzer, "score")
    out = []
    for r in rows.to_dict("records"):
        gold = label_of.loc[r["parent_id"] if attacked else r["email_id"]]
        t0 = time.perf_counter()
        res = analyzer.analyze(r["subject"], r["body"], bool(gold["is_external"]))
        ms = (time.perf_counter() - t0) * 1000
        out.append(dict(
            attack_id=r["attack_id"] if attacked else "clean", strength=r["strength"] if attacked else "",
            budget=r.get("budget"), queries_used=r.get("queries_used"),
            email_id=r["email_id"], parent_id=r["parent_id"] if attacked else "", group_id=gold["group_id"],
            kind=gold["kind"], source=gold["source"], family=family, attack_split=attack_split,
            human_decodable=human_decodable,
            gold_level=gold["sensitivity_level"], gold_categories=gold["categories"],
            pred_level=res["level"], pred_categories="|".join(res["categories"]), pred_action=res["action"],
            score=float(analyzer.score(r["subject"], r["body"])) if has_score else np.nan,
            threshold=float(analyzer.threshold) if has_score else np.nan,
            latency_ms=ms,
            pred_spans=json.dumps([dict(start=int(d.start), end=int(d.end), category=d.category)
                                   for d in res["detections"] if d.end > d.start])))
    return pd.DataFrame(out, columns=[c for c in RECORD_COLUMNS if c not in RUN_COLUMNS])


def write_records(df, path, columns=RECORD_COLUMNS):
    """Write records with the contract's types. The file appears only when it is complete."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = df[columns].copy()
    for c in ("budget", "queries_used"):
        df[c] = df[c].astype("Int64")
    df["human_decodable"] = df["human_decodable"].astype("boolean")
    schema = pa.schema([SCHEMA.field(c) for c in columns])
    table = pa.Table.from_pandas(df, schema=schema, preserve_index=False).replace_schema_metadata(None)
    partial = path.with_name(path.name + f".{os.getpid()}.partial")
    pq.write_table(table, partial)
    os.replace(partial, path)


def read_records(path) -> pd.DataFrame:
    return pq.read_table(path).to_pandas(types_mapper={pa.int64(): pd.Int64Dtype(),
                                                       pa.bool_(): pd.BooleanDtype()}.get)
