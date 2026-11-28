# Predicting Injury Severity in Traffic Crashes

CPSC 483 project. The task is supervised binary classification: predict whether a California traffic crash injured or killed someone.

The target is `InjuryOutcome`. A value of 0 means no injury. A value of 1 means at least one person was injured or killed. About 41.9% of crashes are injury cases and 58.1% are not.

## Data

The source is the California Highway Patrol California Crash Reporting System file `Crashes_2025`:

https://data.ca.gov/@california-highway-patrol/ccrs/r/9f4fc839-122d-4595-a146-43bc4ed16f46

The results in this repository were produced with the shared team file of 402,531 rows. Place that file in this folder as `crashes_2025.csv`. It is not stored in Git because of its size.

Shared preprocessing removes high-missing columns, builds `CrashHour` and `CrashMonth`, simplifies weather and road condition, and one-hot encodes the categorical fields. The model uses 52 input features. The split is 80% training and 20% testing, stratified, with `random_state=42`: 322,024 training rows and 80,507 testing rows.

## Repository contents

- `CPSC483_Crash_Preprocessing.ipynb` contains the shared preprocessing and the K-Nearest Neighbors model.
- `figures/` contains the KNN tuning curve, test confusion matrix, and ROC curve.

## K-Nearest Neighbors

KNN is scaled with `StandardScaler` inside a scikit-learn pipeline, fit on training rows only. The selected model uses `k=51` and uniform weights.

On the full test set:

| Metric | Result |
|---|---:|
| Accuracy | 67.89% |
| Precision | 65.66% |
| Recall | 48.99% |
| F1 | 56.11% |
| ROC-AUC | 0.7229 |

Test confusion matrix: TN 38,135, FP 8,642, FN 17,205, TP 16,525.
