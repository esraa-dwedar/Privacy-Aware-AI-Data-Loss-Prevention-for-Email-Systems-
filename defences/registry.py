"""Defences registry (contract section 4, Person C). Frozen by the tag `defences-frozen`.

The defence logic is the same as eval/builtin's, written out here so that it is covered by the freeze.
It calls src/normalize.py and src/harden.py, which the freeze also covers."""
from __future__ import annotations

import logging

import pandas as pd

from interfaces import DefenceSpec, _put_src_first

_put_src_first()
import builtin      # noqa: E402  (eval/builtin.py: the scoring adapter around NormPipeline)
import harden as H  # noqa: E402

log = logging.getLogger("eval")


def _normalised(analyzer):
    return builtin.ScoredNorm(analyzer) if hasattr(analyzer, "score") else H.NormPipeline(analyzer)


def _with_attacked_copies(train, val):
    """Training and inner validation rows plus their attacked copies (settings of notebook 06)."""
    union = lambda df, seed, k: pd.concat([df, H.generate_attacked(df, seed=seed, k=k)], ignore_index=True)
    return union(train, 0, 3), (None if val is None else union(val, 1, 2))


def _none(spec, train_df, val_df, seed, cfg):
    return spec.build(train_df, val_df, seed, cfg)


def _norm(spec, train_df, val_df, seed, cfg):
    return _normalised(spec.build(train_df, val_df, seed, cfg))


def _adv(spec, train_df, val_df, seed, cfg):
    return spec.build(*_with_attacked_copies(train_df, val_df), seed, cfg)


def _norm_adv(spec, train_df, val_df, seed, cfg):
    train, val = _with_attacked_copies(train_df, val_df)
    train, dropped = H.normalize_rows(train)
    if val is not None:
        val, dropped_val = H.normalize_rows(val)
        dropped += dropped_val
    log.info("norm+adv: %d rows left out of training (span not found after normalising)", dropped)
    return _normalised(spec.build(train, val, seed, cfg))


DEFENCES = {s.name: s for s in [
    DefenceSpec("none", _none, trainable_only=False),
    DefenceSpec("norm", _norm, trainable_only=False),
    DefenceSpec("adv", _adv, trainable_only=True),
    DefenceSpec("norm+adv", _norm_adv, trainable_only=True),
]}
