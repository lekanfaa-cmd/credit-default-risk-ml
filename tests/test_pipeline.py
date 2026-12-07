import numpy as np

from creditrisk import schema as S
from creditrisk.models import build_pipeline
from creditrisk.train import chronological_split


def test_chronological_split_has_no_overlap_and_is_ordered(small_df):
    tr, va, te = chronological_split(small_df, 0.6, 0.2)
    assert len(tr) + len(va) + len(te) == len(small_df)
    assert tr[S.DATE_COL].max() <= va[S.DATE_COL].min()
    assert va[S.DATE_COL].max() <= te[S.DATE_COL].min()
    assert not set(tr[S.ID_COL]) & set(te[S.ID_COL])


def test_pipeline_fit_predict_valid_probabilities(small_df):
    tr, _, te = chronological_split(small_df, 0.6, 0.2)
    pipe = build_pipeline("hist_gradient_boosting", seed=0)
    pipe.fit(tr[S.MODEL_INPUTS], tr[S.TARGET])
    p = pipe.predict_proba(te[S.MODEL_INPUTS])[:, 1]
    assert p.shape == (len(te),)
    assert ((p >= 0) & (p <= 1)).all()


def test_model_beats_dummy_on_holdout(small_df):
    from sklearn.metrics import roc_auc_score
    tr, _, te = chronological_split(small_df, 0.7, 0.1)
    pipe = build_pipeline("logistic_regression", seed=0).fit(tr[S.MODEL_INPUTS], tr[S.TARGET])
    auc = roc_auc_score(te[S.TARGET], pipe.predict_proba(te[S.MODEL_INPUTS])[:, 1])
    assert auc > 0.65


def test_audit_columns_do_not_change_predictions(small_df):
    """Fairness guard: changing age/region must not change the model output."""
    tr, _, te = chronological_split(small_df, 0.7, 0.1)
    pipe = build_pipeline("logistic_regression", seed=0).fit(tr[S.MODEL_INPUTS], tr[S.TARGET])
    a = te.copy()
    b = te.copy()
    b["age"] = 99
    b["region"] = "Mars"
    cols = S.MODEL_INPUTS
    assert np.allclose(pipe.predict_proba(a[cols]), pipe.predict_proba(b[cols]))
