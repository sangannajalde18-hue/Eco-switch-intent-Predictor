# Eco-Switch Intent Predictor

Predicting whether a person who menstruates is ready to switch to an eco-friendly menstrual product, using primary survey data.

The project started as a statistical analysis of survey responses and was extended with machine learning. A cleaned, reproducible scikit-learn pipeline predicts a respondent's switching intent, and the trained pipeline is saved for use behind an API.

---

## Problem Statement

Disposable menstrual products create a large amount of waste, and eco-friendly alternatives (reusable pads, cups, organic pads, and similar) are still not widely adopted. This project asks:

> Based on a respondent's demographics, product usage habits, awareness, and attitudes, can we predict whether they intend to switch to an eco-friendly menstrual product?

## Dataset

| Item | Detail |
|---|---|
| Source | Primary survey (`menstrual.csv`) |
| Respondents | 333 |
| Raw columns | 23 |
| Encoding | `cp1252` (a Windows-1252 character appears in a free-text answer) |
| Features used | 19 (4 numeric, 15 categorical) |

**Target:** `Switching to eco friendly menstrual product`

| Original answer | Count | Mapped to |
|---|---|---|
| Yes | 226 | 1 |
| Maybe | 85 | 0 |
| No | 22 | 0 |

`Maybe` and `No` are merged into one class (107 rows) because `No` alone has only 22 rows, which is too few to model reliably. Both groups are also respondents who are not committed switchers. The positive class rate is **67.9%**.

## Workflow

1. **Load** the CSV with the correct encoding.
2. **Clean**
   - Strip whitespace and convert empty strings to missing values.
   - Convert `Income` (text with commas) to numeric.
   - Convert `No.of products used for a cycle` to numeric (`More than 20` becomes `25`).
   - Extract `years_using_product` as a numeric feature from `No.of years using menstrual product`.
3. **Define the target** as a binary `switch_intent` column.
4. **Explore the data** (age distribution, class balance, switch intent by area, occupation, awareness of menstrual waste impact, and attitude toward manufacturers going eco-friendly).
5. **Select features** by removing the target and the free-text columns (`Reasons`, `Reason for particular product`) plus `Shift to other product`.
6. **Preprocess** inside a `ColumnTransformer`:
   - Numeric: median imputation, then `StandardScaler`.
   - Categorical: most-frequent imputation, then `OneHotEncoder(handle_unknown='ignore')`.
7. **Split** with a stratified 80/20 train/test split (`random_state=42`), giving 266 training rows and 67 test rows.
8. **Compare models**, then cross-validate the best one.
9. **Save** the full preprocessing + model pipeline with `joblib`.

## Models and Results

All models use `class_weight='balanced'`. Scores below are on the 67-row holdout set. Class 0 = Maybe/No, class 1 = Yes.

| Model | Accuracy | Macro F1 | Recall (class 0) | Recall (class 1) |
|---|---|---|---|---|
| Logistic Regression | 0.63 | 0.60 | 0.59 | 0.64 |
| Random Forest (200 trees) | 0.67 | 0.48 | 0.09 | 0.96 |
| **Decision Tree (max_depth=4)** | 0.64 | **0.63** | **0.68** | 0.62 |

**Why the Decision Tree was chosen:** Random Forest has the highest accuracy, but it almost never identifies the Maybe/No class (recall 0.09), so it mostly predicts "Yes". The Decision Tree gives the best macro F1 and the most balanced performance across both classes.

**Cross-validation (5-fold stratified, Decision Tree):** average macro F1 of **0.57 (± 0.05)**, with fold scores ranging from 0.49 to 0.63.

### How to read these results

- With only 333 responses, results move noticeably between splits. Treat the numbers as a baseline.
- Performance is modest. The model is useful for exploring which factors relate to switching intent, not for making decisions about individuals.
- More survey responses, especially from the `No` group, would be the most effective way to improve it.

## Repository Structure

```
.
├── Eco_Switch_intent_Predictor.ipynb   # Full analysis and model training
├── menstrual.csv                       # Survey data
├── eco_menstrual_model_pipeline.pkl    # Saved preprocessing + Decision Tree pipeline
└── README.md
```

## Getting Started

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
jupyter notebook Eco_Switch_intent_Predictor.ipynb
```

Run all cells to reproduce the cleaning, model comparison, and the saved pipeline.

### Using the saved pipeline

The pipeline contains all preprocessing, so it accepts raw survey fields using the original column names (after the cleaning steps above, including the derived `years_using_product` column).

```python
import joblib
import pandas as pd

model = joblib.load("eco_menstrual_model_pipeline.pkl")

# new_responses: a DataFrame with the same 19 feature columns used in training
predictions = model.predict(new_responses)          # 1 = Yes, 0 = Maybe/No
probabilities = model.predict_proba(new_responses)[:, 1]
```

## Tech Stack

Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib

## Limitations and Next Steps

- Small sample (333 rows) and a modest holdout (67 rows), so estimates are noisy.
- The target merges `Maybe` and `No`; a larger sample could support a proper three-class model.
- Free-text answers (`Reasons`, `Reason for particular product`) are not used. NLP on these could add signal.
- Next steps: hyperparameter tuning with cross-validation, probability calibration, and explainability with feature importances or SHAP.

## Author

**Sanganna Jalade**, MSc Data Science, Fergusson College, Pune
