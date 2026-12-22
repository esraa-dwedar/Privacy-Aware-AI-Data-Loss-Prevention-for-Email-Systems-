"""Folds and the inner validation set never share a cluster."""
import pandas as pd
import pytest

import dataset as DS
import builtin  # noqa: F401  (puts src/ on the path)
import dlp_eval as E


def test_v1_folds_keep_clusters_together(v1):
    folds = DS.assign_folds(v1)
    assert sorted(folds.unique()) == [0, 1, 2, 3, 4]
    assert folds.groupby(v1["template_id"]).nunique().max() == 1
    assert folds.equals(DS.assign_folds(v1))                                    # deterministic
    in_fold = pd.crosstab(v1["kind"], folds)
    assert (in_fold.loc[["sensitive", "lookalike", "real_negative", "hard_negative", "normal"]] > 0).all().all()


def test_inner_validation_is_inside_the_training_folds(v1):
    folds = DS.assign_folds(v1)
    for k in range(5):
        train, test = v1[folds != k], v1[folds == k]
        fit, val = DS.inner_split(train, seed=k)
        groups = [set(d["template_id"]) for d in (fit, val, test)]
        assert not groups[0] & groups[1] and not groups[1] & groups[2] and not groups[0] & groups[2]
        assert set(fit["email_id"]) | set(val["email_id"]) == set(train["email_id"])
        assert 0.10 < len(groups[1]) / len(groups[0] | groups[1]) < 0.20
        assert set(val["kind"]) >= {"sensitive", "real_negative", "lookalike"}
        assert val.equals(DS.inner_split(train, seed=k)[1])


def test_existing_fold_column_is_used(v1):
    data = v1.head(40).assign(fold=[int(t[-1]) % 5 for t in v1.head(40)["template_id"]])
    assert DS.assign_folds(data).tolist() == data["fold"].tolist()
    data.loc[data.index[0], "fold"] = (data["fold"].iloc[0] + 1) % 5
    with pytest.raises(ValueError, match="more than one fold"):
        DS.assign_folds(data)


def test_v1_kind_follows_template_group(v1):
    names = {"real (CEAS)": {"real_negative"}, "hard negative": {"hard_negative"}, "look-alike": {"lookalike"},
             "normal": {"normal"}, "sensitive": {"sensitive", "partial"}}
    for group, rows in v1.groupby(v1["template_id"].map(E.template_group)):
        assert set(rows["kind"]) == names[group]
    assert ((v1["kind"].isin(["sensitive", "partial"])) == DS.is_sensitive(v1)).all()


def test_load_rejects_bad_files(v1, tmp_path):
    v1.head(3).drop(columns="spans").to_csv(tmp_path / "a.csv", index=False)
    with pytest.raises(ValueError, match="spans"):
        DS.load_dataset(tmp_path / "a.csv")
    pd.concat([v1.head(2), v1.head(1)]).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(ValueError, match="duplicate"):
        DS.load_dataset(tmp_path / "b.csv")


def test_frame_hash_sees_content_and_order(v1):
    a = v1.head(5)
    assert DS.frame_hash(a) == DS.frame_hash(a.reset_index(drop=True))
    assert DS.frame_hash(a) != DS.frame_hash(a.iloc[::-1])
    assert DS.frame_hash(a) != DS.frame_hash(a.assign(body=a["body"] + " "))
