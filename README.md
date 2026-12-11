# Loan Default Risk Scoring: an end-to-end MLOps project

![Python](https://img.shields.io/badge/python-3.14-blue)
![Status](https://img.shields.io/badge/status-in%20progress-orange)

A machine learning project that scores loan applicants for default risk. The goal is a service that returns a **Low / Medium / High** risk band through an API, built with the practices of a production ML system: data validation, experiment tracking, a model registry, careful evaluation, a tested API, containers, CI/CD and monitoring.

> **Project status:** data validation, model training, experiment tracking, model registry and evaluation are **complete**, and the approved model has been exported for serving. The serving, packaging, CI/CD and monitoring pieces are **in progress**, and the **AWS deployment has not been done yet** (see [Status and roadmap](#status-and-roadmap)). This README does not claim a deployed service.

---

## Highlights (completed work)

| | |
|---|---|
| **Data validation** | Cleaning rules and a Pandera schema that stop the pipeline on impossible values; stratified train/test split done before any statistic is learned from the data |
| **Models compared** | Logistic Regression, Random Forest and XGBoost, handling class imbalance (about 7% defaults) with class weights |
| **Tuning** | XGBoost tuned with Optuna (15 trials), each trial logged as a nested MLflow run |
| **Validation** | 5-fold stratified cross-validation for model selection; the test set used only for the final report |
| **Quality** | Test ROC-AUC **0.876**, PR-AUC **0.42** (the default rate is about 7%, so roughly 6x better than chance) |
| **Tracking and registry** | Parameters, metrics, plots and models logged in MLflow; models versioned in the MLflow Model Registry; the chosen model exported to `model_artifact/` |
| **Evaluation depth** | ROC, precision-recall and calibration curves, confusion matrix, subgroup (age) analysis and permutation importance, all saved as run artifacts |

---

## The problem

A lender reviews every loan application by hand. The aim is to score each application for default risk so reviewers can look at the riskiest cases first.

**Data:** the public [Give Me Some Credit](https://www.kaggle.com/c/GiveMeSomeCredit) dataset (about 150,000 borrowers, about 7% defaults). The target is `SeriousDlqin2yrs`: whether a borrower became 90 or more days past due within two years.

**Why accuracy is not the metric:** about 93% of borrowers repay, so a model that approves everyone is 93% accurate and catches no defaulters. I use ROC-AUC, PR-AUC and recall instead.

---

## Status and roadmap

| Stage | Status |
|---|---|
| Data cleaning and validation (Pandera) | Done |
| Baselines and model comparison | Done |
| Hyperparameter tuning (Optuna) with MLflow tracking | Done |
| Model registry (MLflow) and export to `model_artifact/` | Done |
| Evaluation: curves, calibration, subgroup analysis, importance | Done |
| Cost-based decision threshold and calibration | In progress |
| FastAPI service with input validation | In progress |
| Automated tests (`tests/`) | In progress |
| Docker image and Docker Compose setup | In progress |
| GitHub Actions workflow (`.github/`) | In progress |
| Drift monitoring (`monitoring/`) | In progress |
| Amazon ECR + AWS Lambda deployment (public HTTPS endpoint) | **Not started** |
| CloudWatch logging and alarm, post-deploy smoke test | **Not started** |

### Target architecture

Completed stages are shaded green, work in progress is shaded yellow, and dashed boxes are not started.

```mermaid
flowchart LR
    A["Kaggle CSV"] --> B["Pandera validation + stratified split"]
    B --> C["Train: LogReg, RandomForest, XGBoost + Optuna"]
    C --> D[("MLflow tracking + model registry")]
    D --> E["Evaluation: curves, slices, importance"]
    D -- "champion alias" --> F["Export to model_artifact/"]
    F --> G["FastAPI + Docker"]
    G --> H["Amazon ECR"]
    H --> I["AWS Lambda + Function URL"]
    J["GitHub Actions CI/CD"] -.-> G
    I --> K["CloudWatch logs + alarms"]
    G --> L["Drift reports (Evidently, PSI)"]

    classDef done fill:#d4edda,stroke:#2e7d32,color:#000;
    classDef wip fill:#fff3cd,stroke:#b8860b,color:#000;
    classDef planned fill:#fff,stroke:#888,stroke-dasharray:5 5,color:#555;
    class A,B,C,D,E,F done;
    class G,J,L wip;
    class H,I,K planned;
```

**Design decisions behind the plan**

- **The whole pipeline is the product.** Imputation and the model are saved as one scikit-learn `Pipeline`, so training and serving use identical preprocessing.
- **MLflow stays outside the serving environment.** The approved model is exported from the registry into `model_artifact/` and baked into the container, so production serves one immutable, known version.
- **Select with cross-validation, report with the test set,** so the test score stays an honest estimate.

---

## Results

All numbers come from the held-out test set (29,878 borrowers, about 2,000 defaulters) unless stated.

| Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Dummy (always predicts "repays") | n/a | 0.50 | about 0.07 |
| Logistic Regression | [fill in] | [fill in] | [fill in] |
| Random Forest | [fill in] | [fill in] | [fill in] |
| XGBoost (default) | [fill in] | [fill in] | [fill in] |
| **XGBoost (Optuna-tuned, 15 trials)** | **0.874** | **0.876** | **0.42** |

Cross-validation and test scores agree closely, which is evidence against overfitting. Differences between the top tuned runs were within the fold-to-fold spread, so I treat them as tied rather than claiming one is better.

### Behavior at a decision threshold

At a threshold of 0.5 on the test set:

| | Predicted OK | Predicted risky |
|---|---|---|
| **Repaid** | 22,159 | 5,717 |
| **Defaulted** | 427 | 1,575 |

Recall is **78.7%** (about 4 in 5 defaulters caught), precision is **21.6%**, and **24.4%** of applicants are flagged. The 0.5 cut-off is a placeholder: the right threshold depends on the relative cost of a missed defaulter and a wrongly flagged applicant, and selecting it from an explicit cost ratio is in progress.

### What drives the predictions

Permutation importance (drop in ROC-AUC when a column is shuffled) shows that credit **utilization** is the dominant signal, followed by the three **late-payment** counts, then age. `dependents` contributes almost nothing. This matches credit-risk intuition and shows no sign of target leakage.

---

## Limitations and responsible use

This is a **learning and portfolio project, not a lending system**, and it must not be used for real credit decisions.

- **The scores are not calibrated probabilities.** Training used `scale_pos_weight` (about 14) to handle class imbalance, which inflates the output. The calibration curve shows that a score near 0.5 corresponds to roughly a 6.5% observed default rate. The score is a **ranking score** and should not be read as a percentage chance. Calibration (`CalibratedClassifierCV`) is a planned improvement.
- **Behavior differs across age groups at a single threshold.** Ranking quality is similar across bands (ROC-AUC 0.84 to 0.87), but recall and flag rate fall sharply with age:

  | Age | Default rate | Recall | Share flagged |
  |---|---|---|---|
  | 18 to 30 | 12.5% | 88% | 48% |
  | 31 to 40 | 9.6% | 84% | 37% |
  | 41 to 50 | 8.1% | 82% | 31% |
  | 51 to 60 | 6.4% | 74% | 22% |
  | 61 to 70 | 3.5% | 67% | 11% |
  | 71+ | 2.3% | 47% | 6% |

  Younger applicants really do default more often, which explains part of the gap, but most flagged young applicants are still false alarms. Age can also be a restricted attribute in lending in some jurisdictions. A real system would need fairness testing, legal review and possibly removing or constraining this feature.
- **The data is old and external.** It comes from a public competition, not a specific lender, and has no timestamp, so drift over time cannot be tested with real data.
- **Real labels arrive late.** Actual default outcomes take about two years to observe.
- **Not deployed.** There is no public endpoint yet, so there is no live latency or availability data.

---

## Run it yourself

**Prerequisites:** Python 3.11 and Git. Docker is needed only for the container pieces.

```bash
git clone https://github.com/<your-username>/loan-risk-mlops.git
cd loan-risk-mlops
python -m venv venv && source venv/bin/activate
pip install -r requirements-dev.txt
```

1. Download `cs-training.csv` from the [Kaggle competition](https://www.kaggle.com/c/GiveMeSomeCredit) into `data/raw/`.
2. Start the MLflow server in a separate terminal:
   ```bash
   mlflow server --backend-store-uri sqlite:///mlflow.db \
     --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000
   ```
3. Prepare the data and train (run from the repository root):
   ```bash
   python src/data.py
   python src/train.py
   ```
4. Open `http://127.0.0.1:5000` to compare runs, view the evaluation plots under the `xgb_optuna` run's **Artifacts**, and see the registered model `loan-default-model`.

The `Makefile` collects the common commands as shortcuts.

---

## Project structure

```
loan-risk-mlops/
├── .github/                # GitHub Actions workflow (in progress)
├── data/                   # raw and processed data (not committed)
├── model_artifact/         # exported model for serving
├── monitoring/             # drift monitoring (in progress)
├── notebooks/              # exploratory data analysis
├── src/                    # data, training, evaluation and serving code
├── tests/                  # automated tests (in progress)
├── Dockerfile              # container image for serving
├── docker-compose.yaml     # local services
├── Makefile                # command shortcuts
├── requirements.txt        # serving dependencies
├── requirements-dev.txt    # training and development dependencies
└── README.md
```

`mlartifacts/`, `mlflow.db` and `venv/` are local files and are not committed.

---

## Model card

- **Intended use:** educational demonstration of an ML development and deployment workflow; ranking applicants by relative default risk.
- **Not intended for:** real credit, employment, insurance or any other decisions about people.
- **Training data:** Give Me Some Credit (public Kaggle dataset), with documented cleaning rules (age at least 18; placeholder past-due codes treated as zero; utilization and debt ratio capped).
- **Model:** XGBoost classifier inside a scikit-learn pipeline with median imputation; imbalance handled with `scale_pos_weight`.
- **Evaluation:** stratified 5-fold cross-validation for selection; a single hold-out test set for the final report; subgroup analysis by age band.
- **Known limitations:** see [Limitations and responsible use](#limitations-and-responsible-use).

---

## What I am building next

1. Choose the decision threshold from an explicit cost ratio and calibrate the probabilities.
2. Finish the FastAPI service and its tests, including a check that the API gives the same score as the saved pipeline.
3. Build the Docker image on the AWS Lambda base and deploy it through Amazon ECR to AWS Lambda.
4. Complete the GitHub Actions pipeline with OIDC authentication and a post-deploy smoke test.
5. Add structured logging, a CloudWatch alarm and drift reports.

---

## Tech stack

**Used so far:** Python 3.13, pandas, scikit-learn, XGBoost, Optuna, Pandera, MLflow, matplotlib.
**In progress:** FastAPI, Pydantic, pytest, Docker, GitHub Actions, Evidently.
**Planned:** Amazon ECR, AWS Lambda, Mangum, Amazon CloudWatch.

