"""Pipelines registry (contract section 3, Person C).

This file replaces eval/builtin's PIPELINES, so it re-exports all of them unchanged and adds the
stronger baselines. Optional baselines are listed only when they can run, so `--pipelines all`
never fails on a machine without them:

  trufflehog      the TruffleHog v3 binary is on PATH (or TRUFFLEHOG is set)
  gliner_pii      DLP_GLINER=1 and `pip install gliner`
  llm_zero_shot,  DLP_LLM=anthropic (needs ANTHROPIC_API_KEY, DLP_LLM_MODEL) or DLP_LLM=hf
  llm_few_shot
"""
from __future__ import annotations

import functools
import os
import shutil
import sys
from pathlib import Path

from interfaces import ROOT, PipelineSpec, _put_src_first

sys.path.append(str(Path(__file__).resolve().parent))
_put_src_first()
import builtin                      # noqa: E402  (eval/builtin.py)
import detectors as D               # noqa: E402  (src/detectors.py)
from decoding import decode_text    # noqa: E402
from secret_scanners import DetectSecretsDetector, TruffleHogDetector   # noqa: E402

SECRETS_ONLY = ("CREDENTIAL",)


class Scored:
    """Gives a detector the scaled_score() that builtin.ScoredPipeline needs (threshold 0.5)."""
    def __init__(self, inner):
        self.inner, self.name = inner, inner.name

    def detect(self, text):
        found = self.inner.detect(text)
        self.last_low_confidence = getattr(self.inner, "last_low_confidence", False)
        return found

    def scaled_score(self, text):
        return 1.0 if self.detect(text) else 0.0


class DecodedScored:
    """Decoding step (Base64, URL, hex) in front of a scored detector. Spans refer to the decoded text."""
    def __init__(self, inner):
        self.inner, self.name = inner, f"decode+{inner.name}"

    def detect(self, text):
        return self.inner.detect(decode_text(text))

    def scaled_score(self, text):
        return self.inner.scaled_score(decode_text(text))


def _fixed(name, make, mapped):
    """An untrainable pipeline around one detector."""
    def build(train_df, val_df, seed, cfg):
        return builtin.ScoredPipeline([make()], name)
    return PipelineSpec(name, build, trainable=False, mapped_categories=mapped)


ALL = tuple(D.CATEGORIES)
PRESIDIO_CATS = builtin.PIPELINES["presidio"].mapped_categories

_extra = [
    _fixed("decode+regex", lambda: DecodedScored(builtin.ScoredRegex()), ALL),
    _fixed("decode+presidio", lambda: DecodedScored(builtin._presidio()), PRESIDIO_CATS),
    _fixed("detect_secrets", lambda: Scored(DetectSecretsDetector()), SECRETS_ONLY),
]

if os.environ.get("TRUFFLEHOG") or shutil.which("trufflehog"):
    _extra.append(_fixed("trufflehog", lambda: Scored(TruffleHogDetector()), SECRETS_ONLY))

if os.environ.get("DLP_GLINER") == "1":
    @functools.lru_cache(maxsize=1)
    def _gliner():
        from second_ner import GlinerDetector
        return Scored(GlinerDetector())
    _extra.append(_fixed("gliner_pii", _gliner, ("CREDENTIAL", "FINANCIAL", "PERSONAL_ID")))

if os.environ.get("DLP_LLM"):
    from llm_classifier import LLMDetector, anthropic_complete, hf_complete

    @functools.lru_cache(maxsize=1)
    def _model():
        if os.environ["DLP_LLM"] == "hf":
            name = os.environ.get("DLP_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
            return name, hf_complete(name)
        name = os.environ["DLP_LLM_MODEL"]
        return name, anthropic_complete(name)

    def _shots(train_df):
        """One training-fold example per category plus one normal email; fixed choice."""
        out = []
        for cat in [*D.CATEGORIES, "NON_SENSITIVE"]:
            rows = train_df[train_df["categories"] == cat].sort_values("email_id")
            if len(rows):
                r = rows.iloc[0]
                out.append((D.email_text(r["subject"], r["body"]), [] if cat == "NON_SENSITIVE" else [cat]))
        return out

    def _llm(name, few):
        def build(train_df, val_df, seed, cfg):
            model_id, complete = _model()
            det = LLMDetector(complete, model_id, _shots(train_df) if few else (),
                              cache_dir=str(ROOT / "results/cache/llm"))
            return builtin.ScoredPipeline([Scored(det)], name)
        return PipelineSpec(name, build, trainable=False)

    _extra += [_llm("llm_zero_shot", False), _llm("llm_few_shot", True)]

PIPELINES = {**builtin.PIPELINES, **{s.name: s for s in _extra}}
