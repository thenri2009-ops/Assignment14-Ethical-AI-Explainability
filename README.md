# Assignment 14: Ethical AI Analysis and Explainability

**Student:** Tuzinde Mundende
**Program:** Willis College
**Notebook:** `Assignment14_Ethical_AI_Explainability.ipynb` (Google Colab)

## Project overview

This project builds a logistic regression model that predicts whether a person earns more than $50K a year, then checks it for fairness and explains its decisions.

- **Fairness:** Fairlearn `MetricFrame` compares accuracy, selection rate, false positive rate and true positive rate between women and men, plus demographic parity and equalized odds. A post-processing fix (`ThresholdOptimizer`) is tested to reduce the gap.
- **Explainability:** SHAP shows which features matter most overall (summary and bar plots) and why the model made one specific prediction (waterfall plot). LIME gives a second, independent explanation of the same prediction.

## Dataset

| Item | Detail |
|---|---|
| Source | UCI Adult / Census Income (1994 US Census), loaded with `fairlearn.datasets.fetch_adult` (OpenML) |
| Target (y) | `income`: 1 if more than $50K a year, 0 otherwise |
| Sensitive attribute | `sex` (Female / Male) |
| Features (X) | age, workclass, education-num, marital-status, occupation, race, capital-gain, capital-loss, hours-per-week, native-country |
| Removed | `fnlwgt` (sampling weight), `education` (same as education-num), `sex` (sensitive attribute) and `relationship` (Husband/Wife values reveal sex) |
| Cleaning | Rows with missing values ('?') and duplicate rows removed |
| Split | 70% training, 30% testing, stratified on the target |

## Model

A scikit-learn `Pipeline`: `StandardScaler` for numeric columns, `OneHotEncoder` for text columns, then `LogisticRegression(max_iter=1000)`.

## Results

| Metric | Value |
|---|---|
| Rows after cleaning | 45,175 (30,495 men, 14,680 women) |
| Share earning >50K in the data | Men 31.3%, women 11.4% |
| Test accuracy | 84.3% |
| Precision / recall for >50K | 0.73 / 0.59 |

**Fairness (test set, baseline model)**

| Metric | Female | Male |
|---|---|---|
| Accuracy | 0.924 | 0.804 |
| Selection rate (predicted >50K) | 0.068 | 0.262 |
| False positive rate | 0.016 | 0.107 |
| True positive rate | 0.466 | 0.607 |

- Demographic parity ratio: **0.26** (far below the 0.80 "four-fifths" guideline)
- Demographic parity difference: 0.194; equalized odds difference: 0.140

**Mitigation with ThresholdOptimizer (demographic parity)**

| | Baseline | ThresholdOptimizer |
|---|---|---|
| Accuracy | 0.843 | 0.826 |
| Demographic parity ratio | 0.26 | 0.94 |
| Equalized odds difference | 0.140 | 0.368 |

Equalizing selection rates cost 1.7 points of accuracy and made the true positive rates less equal, which shows that the different fairness definitions pull against each other.

**Explainability:** the most important features (mean |SHAP|) were capital-gain, marital status (married), education-num, age and hours-per-week. For the explained individual, SHAP and LIME agreed on the main drivers: married, high education and an executive/managerial job push toward >50K, while having no capital gains pushes away.

## Charts (saved to `outputs/` when the notebook runs)

| File | What it shows |
|---|---|
| `base_rate_by_sex.png` | Share of women and men earning >50K in the data |
| `confusion_matrix.png` | Correct and wrong predictions on the test set |
| `fairness_metrics_by_sex.png` | Accuracy, selection rate, FPR and TPR by sex |
| `mitigation_selection_rate.png` | Selection rate by sex before and after ThresholdOptimizer |
| `shap_summary.png`, `shap_bar.png` | Global feature importance (SHAP) |
| `shap_waterfall.png` | SHAP explanation of one person's prediction |
| `lime_explanation.png` | LIME explanation of the same person's prediction |

## How to run

1. Open `Assignment14_Ethical_AI_Explainability.ipynb` in Google Colab (use the **Open in Colab** badge at the top of the notebook, or upload it at https://colab.research.google.com).
2. Click **Runtime > Run all**. A normal CPU runtime is enough; the whole notebook runs in under a minute.
3. The first lines install `fairlearn` and `lime` (SHAP, scikit-learn, pandas and Matplotlib are already in Colab). The dataset downloads automatically.

To run it on your own computer instead:

```bash
pip install fairlearn shap lime scikit-learn pandas matplotlib seaborn
jupyter notebook Assignment14_Ethical_AI_Explainability.ipynb
```

## Libraries

scikit-learn, Fairlearn, SHAP, LIME, pandas, NumPy, Matplotlib, Seaborn

## Limitations

- The data is from 1994 and reflects the pay gaps of that time. A model trained on it learns those gaps.
- Removing `sex` from the features does not remove bias, because other features (occupation, marital status, hours worked) are linked to it.
- `sex` is recorded only as Female or Male, so other gender identities are not represented.
- SHAP and LIME estimate feature effects. They point to likely causes of bias but do not prove them.
