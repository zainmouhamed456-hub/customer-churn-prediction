# Customer Churn Prediction with Scikit-learn

This repository documents and reproduces a supervised machine-learning experiment for customer churn prediction using the IBM Telco Customer Churn dataset. Multiple classification algorithms were trained and compared, with Gradient Boosting selected as the best-performing model in the reported run.

## Results Summary

Dataset: IBM Telco Customer Churn  
Rows: 7,043  
Features after identifier removal: 19  
Target: `Churn`  
Best model: Gradient Boosting

| Metric | Gradient Boosting |
|---|---:|
| Holdout accuracy | 0.8062 |
| Holdout ROC-AUC | 0.8434 |
| Holdout average precision | 0.6641 |
| Holdout precision | 0.6735 |
| Holdout recall | 0.5241 |
| Holdout F1 | 0.5895 |

The default decision threshold gives the highest observed accuracy. The tuned threshold in `artifacts/metrics_summary.json` increases recall to 0.7059, which is useful when the business priority is identifying more at-risk customers.

## Repository Structure

```text
customer-churn-prediction/
|-- README.md
|-- LICENSE
|-- CITATION.cff
|-- requirements.txt
|-- pyproject.toml
|-- .gitignore
|-- .github/workflows/ci.yml
|-- artifacts/
|   |-- best_churn_pipeline.joblib
|   |-- metrics_summary.json
|   `-- model_comparison_results.csv
|-- docs/
|   |-- academic_report.md
|   `-- model_card.md
|-- notebooks/
|   `-- customer_churn_model_selection_colab.ipynb
|-- reports/figures/
|   |-- best_model_performance_curves.png
|   `-- holdout_metrics_comparison.png
|-- src/churn_model/
|   |-- __init__.py
|   |-- config.py
|   |-- data.py
|   |-- evaluation.py
|   |-- predict.py
|   `-- train.py
`-- tests/
    |-- test_artifacts.py
    `-- test_metrics.py
```

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Train the full comparison:

```bash
python -m churn_model.train --output-dir artifacts
```

Predict churn for a CSV file with the saved model:

```bash
python -m churn_model.predict --input customers.csv --output predictions.csv
```

Run tests:

```bash
pytest
```

## Methods

The experiment used a scikit-learn pipeline with median imputation and standard scaling for numeric variables, most-frequent imputation and one-hot encoding for categorical variables, stratified train-test splitting, and five-fold stratified cross-validation.

Models compared:

- Dummy baseline
- Logistic regression
- Linear SVM
- K-nearest neighbors
- Gaussian Naive Bayes
- Decision tree
- Random forest
- Extra trees
- AdaBoost
- Gradient boosting
- Histogram gradient boosting
- Multilayer perceptron

The primary ranking metric was average precision because the churn class is imbalanced. Accuracy is reported, but it should not be used alone because a model can obtain acceptable accuracy while missing many churners.

## Figures

<img width="5400" height="1500" alt="best_model_performance_curves" src="https://github.com/user-attachments/assets/44a78747-023a-426b-9b5d-0fcfec8d70cc" />


<img width="3300" height="2100" alt="holdout_metrics_comparison" src="https://github.com/user-attachments/assets/aabc4c76-188f-40a3-a099-de4d97235f5a" />


If these figures do not render on GitHub, confirm that the files were uploaded at:

- `reports/figures/holdout_metrics_comparison.png`
- `reports/figures/best_model_performance_curves.png`

## Improvement Roadmap

Recommended next experiments:

1. Tune Gradient Boosting and HistGradientBoosting hyperparameters using nested or repeated cross-validation.
2. Add high-value engineered features such as service count, contract risk flags, monthly-to-total charge ratios, and tenure bands.
3. Compare against XGBoost, LightGBM, and CatBoost.
4. Optimize the decision threshold against a business cost matrix rather than against accuracy alone.
5. Add monitoring for input drift, prediction drift, and performance degradation before production use.

## Data Source

The notebook reads the IBM Telco Customer Churn CSV from IBM's public GitHub sample dataset repository. The dataset is not committed directly here to avoid unnecessary duplication.
