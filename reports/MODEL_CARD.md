# Model Card: Student Success Early-Warning System

Designed and developed by **Insaf**. Version 1.0.0, trained 2026-11-20 06:30:40 UTC.

## Intended use
Early identification of university students who may not complete a course successfully (fail or withdraw), so that staff can offer support. Predictions are probabilities that support human decisions. They must not be used to grade, discipline, or exclude students.

## Training data
Kuzilek, J., Hlosta, M., Zdrahal, Z. (2017). Open University Learning Analytics dataset. Scientific Data 4, 170171. Licensed CC BY 4.0.
Out-of-time evaluation: the newest presentation (2014J) is held out and every student who appears in it is removed from the training data.

## Target
At risk = final result of Fail or Withdrawn. Probabilities are calibrated (isotonic regression).

## Performance on the hold-out presentation

|   week | model                |   n_test |   at_risk_rate |   roc_auc |   pr_auc |   brier |   ece |   recall_top20 |   lift_top20 |
|-------:|:---------------------|---------:|---------------:|----------:|---------:|--------:|------:|---------------:|-------------:|
|      0 | Soft-Voting Ensemble |    10363 |          0.473 |     0.704 |    0.672 |   0.218 | 0.012 |          0.303 |        1.515 |
|      4 | HistGradientBoosting |     9216 |          0.408 |     0.735 |    0.652 |   0.212 | 0.053 |          0.326 |        1.632 |
|      8 | Soft-Voting Ensemble |     8879 |          0.385 |     0.796 |    0.732 |   0.18  | 0.046 |          0.397 |        1.988 |
|     12 | HistGradientBoosting |     8568 |          0.363 |     0.812 |    0.742 |   0.176 | 0.063 |          0.402 |        2.01  |
|     16 | HistGradientBoosting |     8319 |          0.344 |     0.853 |    0.79  |   0.146 | 0.049 |          0.482 |        2.41  |
|     20 | Soft-Voting Ensemble |     8105 |          0.327 |     0.879 |    0.824 |   0.127 | 0.04  |          0.535 |        2.677 |
|     26 | Soft-Voting Ensemble |     7716 |          0.293 |     0.915 |    0.862 |   0.099 | 0.027 |          0.614 |        3.07  |
|     30 | Soft-Voting Ensemble |     7613 |          0.283 |     0.935 |    0.888 |   0.084 | 0.024 |          0.654 |        3.271 |
|     32 | HistGradientBoosting |     7584 |          0.28  |     0.943 |    0.9   |   0.078 | 0.021 |          0.666 |        3.33  |

`recall_top20` is the share of all at-risk students found when staff contact the 20% of students with the highest predicted risk. `lift_top20` compares that group with random selection.

## Fairness audit
Gender, disability, age band, deprivation band (IMD) and region are NOT model inputs. They are used only to audit error rates on the hold-out set (see `models/metadata.json`). Prior education level is a model input and is also audited. Gaps in true-positive and false-positive rates between groups should be reviewed before deployment.

### Week 8
- gender: true-positive-rate gap 0.021, false-positive-rate gap 0.129
- disability: true-positive-rate gap 0.061, false-positive-rate gap 0.006
- age_band: true-positive-rate gap 0.076, false-positive-rate gap 0.003
- imd_band: true-positive-rate gap 0.142, false-positive-rate gap 0.126
- highest_education: true-positive-rate gap 0.178, false-positive-rate gap 0.114
- region: true-positive-rate gap 0.102, false-positive-rate gap 0.142

### Week 12
- gender: true-positive-rate gap 0.027, false-positive-rate gap 0.131
- disability: true-positive-rate gap 0.051, false-positive-rate gap 0.016
- age_band: true-positive-rate gap 0.091, false-positive-rate gap 0.002
- imd_band: true-positive-rate gap 0.142, false-positive-rate gap 0.107
- highest_education: true-positive-rate gap 0.157, false-positive-rate gap 0.101
- region: true-positive-rate gap 0.117, false-positive-rate gap 0.154

## Limitations
- Trained on one distance-learning university (UK, 2013-2014). Behaviour, grading and LMS usage at other institutions differ. Check the drift report in the app and calibrate on local data before relying on scores.
- Correlation, not causation: what-if results show how the model responds, not guaranteed effects.
- Student-level click counts depend on how an LMS logs activity.
- The four-outcome probabilities are indicative and are rescaled to agree with the calibrated risk.
