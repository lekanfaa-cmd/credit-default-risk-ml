import pytest

from creditrisk import schema as S
from creditrisk.data import generate_dataset, validate


def test_schema_and_columns(small_df):
    assert list(small_df.columns) == S.ALL_COLUMNS
    validate(small_df)


def test_reproducible_with_seed():
    a = generate_dataset(500, seed=1)
    b = generate_dataset(500, seed=1)
    assert a.equals(b)
    assert not a.equals(generate_dataset(500, seed=2))


def test_default_rate_is_realistic_and_imbalanced(small_df):
    assert 0.07 < small_df[S.TARGET].mean() < 0.18


def test_missingness_is_present_but_bounded(small_df):
    frac = small_df["annual_income"].isna().mean()
    assert 0.0 < frac < 0.08


def test_sorted_chronologically(small_df):
    assert small_df[S.DATE_COL].is_monotonic_increasing


def test_validate_rejects_bad_target(small_df):
    bad = small_df.copy()
    bad.loc[0, S.TARGET] = 3
    with pytest.raises(ValueError):
        validate(bad)


def test_audit_columns_never_model_inputs():
    assert not set(S.AUDIT_ONLY) & set(S.MODEL_INPUTS)
    assert S.TARGET not in S.MODEL_INPUTS
