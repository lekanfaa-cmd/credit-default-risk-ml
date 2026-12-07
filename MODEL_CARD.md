# Model Card: Credit Default Risk Model v1.0

## Model details
- **Task:** binary classification, probability that a loan applicant defaults within 12 months (PD).
- **Selected model:** L2-regularised logistic regression (C = 0.075) inside a scikit-learn `Pipeline`
  (feature engineering -> median imputation + missing-indicators -> scaling / one-hot encoding).
- **Candidates compared:** prior-only dummy baseline, logistic regression, random forest, histogram gradient boosting.
  Selection used expanding-window time-series CV on the training window only.
- **Calibration:** none / Platt / isotonic compared on held-out data; "none" had the lowest Brier score and was kept.
- **Decision rule:** reject if PD >= **0.175**, chosen to minimise expected money lost (LGD 60% on approved defaulters,
  10% margin forgone on rejected good loans), tuned on a window disjoint from the test set.

## Intended use
Portfolio / educational demonstration of an end-to-end risk-modelling workflow.
**Not for real lending decisions.** The data are synthetic.

## Data
Synthetic, seeded generator (`creditrisk.data`): 30,000 applications, Jan 2022 - Dec 2024, ~11.8% default rate,
skewed incomes, structural + random missingness, a non-linear DTI effect, a utilisation x DTI interaction, and a
macro-stress shift in the last ~30% of the period. Chronological split: 60% train / 10% calibration / 10% threshold / 20% test.

## Performance (held-out future period, n = 6,000)
| Metric | Value |
|---|---|
| ROC-AUC | 0.793 (95% bootstrap CI 0.778-0.811) |
| PR-AUC | 0.436 (CI 0.400-0.471) vs 0.132 base rate |
| KS | 0.453 |
| Brier | 0.0948 |
| Approval rate @ threshold | 81.2%, bad rate among approved 7.8% |
| Expected cost vs approve-everyone | 38.7% lower |

Engineered features add +0.037 PR-AUC over raw features (ablation).

## Fairness & governance
- `age` and `region` are **excluded from model inputs** (a unit test asserts changing them does not change predictions)
  and used only for auditing. Approval-rate parity (four-fifths screening heuristic) across age band, region and home
  ownership: lowest ratio 0.905 (renters); no group flagged. This is a screening heuristic, not a legal compliance test.
- Home ownership is a legitimate underwriting feature but correlates with risk; renters are approved less often
  (see `reports/subgroup_fairness.csv`) and this should be reviewed by a human before any real use.

## Known limitations
1. **Calibration-in-the-large drifts:** mean predicted PD on the test period is 11.2% vs 13.2% observed, because the
   test window contains the injected macro-stress shift. Production use would need periodic recalibration or a
   through-the-cycle adjustment, plus monitoring of this gap.
2. Logistic regression beat the tree ensembles here. That is a property of this synthetic data (mostly smooth effects);
   it should not be read as a general claim about model families.
3. No reject inference: real lenders only observe outcomes for approved applicants (selection bias).
4. Fairness checks cover outcome parity only, not error-rate parity or causal analysis.

## Monitoring plan
Quarterly PSI per feature and on the score (alert > 0.20; currently max feature PSI < 0.01, score PSI 0.002),
calibration gap, decile bad-rates, and subgroup approval ratios.
