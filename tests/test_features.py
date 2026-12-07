import numpy as np

from creditrisk import schema as S
from creditrisk.features import FeatureEngineer, build_preprocessor


def test_engineered_columns_added_and_finite_or_nan(small_df):
    out = FeatureEngineer().transform(small_df[S.MODEL_INPUTS])
    for c in S.ENGINEERED:
        assert c in out.columns
    assert not np.isinf(out[S.ENGINEERED].to_numpy(dtype=float)).any()


def test_structural_missing_delinquency_filled(small_df):
    out = FeatureEngineer().transform(small_df[S.MODEL_INPUTS])
    assert out["months_since_last_delinquency"].isna().sum() == 0


def test_zero_income_does_not_explode(small_df):
    x = small_df[S.MODEL_INPUTS].head(5).copy()
    x["annual_income"] = 0.0
    out = FeatureEngineer().transform(x)
    assert out["debt_to_income"].isna().all()


def test_does_not_mutate_input(small_df):
    x = small_df[S.MODEL_INPUTS].head(10)
    before = x.copy()
    FeatureEngineer().transform(x)
    assert x.equals(before)


def test_preprocessor_outputs_dense_numeric_no_nan(small_df):
    X = small_df[S.MODEL_INPUTS]
    out = build_preprocessor().fit_transform(X)
    assert not np.isnan(out).any()
    assert out.shape[0] == len(X)


def test_preprocessor_ignores_unseen_category(small_df):
    X = small_df[S.MODEL_INPUTS]
    pre = build_preprocessor().fit(X)
    new = X.head(3).copy()
    new["loan_purpose"] = "never_seen_before"
    assert pre.transform(new).shape[0] == 3
