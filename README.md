# Credit Default Risk: an end-to-end machine learning project

[![CI](https://github.com/lekanfaa-cmd/credit-default-risk-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/lekanfaa-cmd/credit-default-risk-ml/actions)
![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green)

A production-style supervised-learning project that predicts whether a loan applicant will default within 12 months,
turns the probability into a **cost-optimal approve/reject decision**, and audits the model for **calibration, drift and
fairness**. It is built as an installable Python package with tests, CI, a scoring CLI, a REST API and a model card,
not as a single notebook.

> **Data note:** the dataset is **synthetic** (seeded generator in `src/creditrisk/data.py`) so the project runs anywhere
> with no downloads. It is built to mimic real credit data (imbalance, skew, missingness, non-linearity, drift) but the
> numbers are not evidence about real borrowers.

## Headline results (held-out *future* period, 6,000 applications)

| Metric | Result |
|---|---|
| ROC-AUC | **0.793** (95% bootstrap CI 0.778-0.811), Gini 0.587 |
| PR-AUC | **0.436** (CI 0.400-0.471) against a 13.2% base rate (a dummy model scores 0.132) |
| KS statistic | 0.453 |
| Business impact | Expected loss **38.7% lower** than approving everyone ($5.55M vs $9.06M on the test book) |
| Operating point | Approve 81.2% of applicants, bad rate among approved 7.8% (vs 13.2% overall) |
| Top decile lift | 3.6x, capturing 36% of all defaults in the riskiest 10% |

## What makes this more than a "fit a model" notebook

| Practice | How it is done here |
|---|---|
| **No temporal leakage** | Chronological train / calibration / threshold / test split; expanding-window `TimeSeriesSplit` CV for selection |
| **No preprocessing leakage** | All imputation, scaling, encoding and feature engineering live inside one sklearn `Pipeline` |
| **Honest model selection** | Dummy baseline + 3 model families, randomised hyper-parameter search; test set never used to choose anything |
| **Class imbalance** | PR-AUC / KS / lift as primary metrics rather than accuracy |
| **Uncertainty** | Bootstrap 95% confidence intervals on test metrics |
| **Calibration as a decision** | None vs Platt vs isotonic compared on held-out data (none won; isotonic was slightly worse) |
| **Decision science** | Threshold chosen to minimise expected money lost (LGD / margin per loan), not a default 0.5 |
| **Ablation** | Engineered features add +0.037 PR-AUC over raw features |
| **Explainability** | Permutation importance + partial-dependence plots |
| **Monitoring** | Population Stability Index per feature and on the score |
| **Responsible ML** | Protected attributes excluded from the model, with a unit test proving it; subgroup parity audit (four-fifths screening heuristic) |
| **Engineering** | Package layout, config file, 28 unit tests, GitHub Actions CI, Dockerfile, FastAPI service, CLI, model card |

## Pipeline

```mermaid
flowchart LR
  A[Synthetic data generator] --> B[Schema validation]
  B --> C[Chronological split]
  C --> D[Pipeline: feature engineering -> impute -> scale/encode]
  D --> E[Time-series CV + randomised search]
  E --> F[Select best model]
  F --> G[Calibration comparison]
  G --> H[Cost-optimal threshold]
  H --> I[Test evaluation + bootstrap CIs]
  I --> J[Explainability, drift, fairness]
  J --> K[Saved model + metadata + reports]
  K --> L[CLI scorer / FastAPI service]
```

## Key figures

| | |
|---|---|
| ![eda](reports/figures/01_eda.png) | ![models](reports/figures/02_model_comparison.png) |
| ![roc](reports/figures/03_roc_pr.png) | ![cal](reports/figures/04_calibration.png) |
| ![cost](reports/figures/05_cost_vs_threshold.png) | ![gain](reports/figures/06_cumulative_gain.png) |
| ![imp](reports/figures/07_permutation_importance.png) | ![psi](reports/figures/09_feature_drift.png) |

![pdp](reports/figures/08_partial_dependence.png)
![fair](reports/figures/10_subgroup_parity.png)

## Findings worth discussing

1. **The simplest model won.** Regularised logistic regression (CV PR-AUC 0.398, test 0.436) beat random forest (0.409) and
   gradient boosting (0.415) on the test period. With mostly smooth risk effects plus engineered ratio features, extra
   flexibility mostly fit noise. This is a property of this data, not a universal rule, and the comparison table is
   in `reports/model_comparison.csv`.
2. **Feature engineering mattered more than model choice.** Debt-to-income, payment-to-income and loan-to-income ratios
   lifted test PR-AUC from 0.399 to 0.436, more than the gap between any two model families.
3. **Concept drift is invisible to PSI.** The injected macro-stress hits default *rates*, not input distributions, so every
   feature PSI stays below 0.01 while the model under-predicts: mean predicted PD 11.2% vs 13.2% observed. Monitoring
   inputs alone would have missed this; the calibration gap is the metric that catches it.
4. **The cost-optimal threshold (0.175) is far from 0.5.** At a 12% base rate, a 0.5 cut-off would reject almost nobody.
5. **Fairness screen:** no subgroup falls under the 0.80 approval-ratio floor (lowest 0.905, renters), but renters are
   still approved less often; flagged for human review in the model card.

## Quick start

```bash
git clone https://github.com/lekanfaa-cmd/credit-default-risk-ml && cd credit-default-risk-ml
python -m venv .venv && source .venv/bin/activate
make install            # or: pip install -r requirements-dev.txt && pip install -e .
make train              # full run, ~2-3 min on one CPU; writes models/ and reports/
make test               # unit tests
make predict            # score data/sample_applications.csv
make serve              # FastAPI at http://localhost:8000/docs
```

Score a single application:

```bash
curl -X POST localhost:8000/predict -H 'content-type: application/json' -d @sample_request.json
```

## Repository layout

```
configs/default.yaml      all hyper-parameters, split fractions, business assumptions
src/creditrisk/
  data.py                 synthetic data generator + schema validation
  features.py             FeatureEngineer transformer + preprocessing
  models.py               candidate models and search spaces
  train.py                selection, calibration, threshold, evaluation, reporting
  metrics.py              KS, gains, bootstrap CIs, cost-based threshold
  monitoring.py           PSI drift + subgroup fairness
  plots.py  predict.py  schema.py  config.py
api/app.py                FastAPI scoring service (pydantic-validated input)
tests/                    28 tests: data, features, metrics, leakage guards, scoring
reports/                  metrics.json, RESULTS.md, CSV tables, 10 figures (committed)
models/                   trained model + metadata (versions, threshold, data fingerprint)
MODEL_CARD.md             intended use, performance, fairness, limitations
```

## Limitations

Synthetic data; no reject inference; fairness checks cover approval parity only; the API and Docker image are provided
but the service layer is a thin wrapper (no auth, rate limiting or persistent logging). See `MODEL_CARD.md`.

## Possible extensions

SHAP-based reason codes, monotonic constraints for regulatory explainability, MLflow experiment tracking,
a scheduled retraining job triggered by the calibration-gap monitor, and a public dataset (e.g. Lending Club or Home Credit)
as a drop-in replacement for the generator.
