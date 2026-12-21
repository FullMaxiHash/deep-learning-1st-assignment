<div align="center">

<img src="assets/header_animation.gif" alt="Animated CIC-IDS2017 intrusion detection banner" width="100%">

# Assignment 1:Leakage-Aware Evaluation of Machine-Learning Models for CIC-IDS2017 Intrusion Detection

**Deep Learning in Cybersecurity · Astana IT University**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-MLP-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Models-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Dataset](https://img.shields.io/badge/Dataset-CIC--IDS2017-0A7B83)](https://www.unb.ca/cic/datasets/ids-2017.html)
[![Status](https://img.shields.io/badge/Project-Assignment%201-6C63FF)]()

</div>

---

## Overview

This project builds and evaluates a binary network intrusion detector using the **CIC-IDS2017** dataset. The main focus is not only model accuracy, but also **data quality, independent data splits, reproducibility, and information-leakage control**.

The workflow audits the raw network-flow records, prepares leakage-free training/validation/test partitions, compares classical machine-learning baselines with a PyTorch multilayer perceptron (MLP), evaluates attack detection performance, and measures the effect of a deliberately naive data pipeline.

> **Main result:** HistGradientBoosting achieved a test **PR-AUC (Average Precision) of 0.999093** and **F1-score of 0.997130** on the clean test split. The clean split had zero verified feature-vector overlap between train, validation, and test.

## Project at a glance

| Item | Result |
|---|---:|
| Dataset | CIC-IDS2017 |
| Raw network flows audited | 2,830,743 |
| Numerical features in raw data | 78 |
| Final model features | 64 |
| Clean train / validation / test | 70% / 15% / 15% |
| Verified cross-split feature-vector overlap | 0 |
| Models | Logistic Regression, HistGradientBoosting, PyTorch MLP |
| Classification task | BENIGN vs. Attack |

## Workflow

```mermaid
flowchart TD
    A["CIC-IDS2017<br/>8 CSV capture files"] --> B["Task 1 · Data Audit<br/>Labels, duplicates, invalid values"]
    B --> C["Task 2 · Data Preparation<br/>Cleaning + 70/15/15 split"]
    C --> D["Train-only preprocessing<br/>Imputation + scaling + feature filtering"]
    D --> E["Task 3 · Classical baselines<br/>Logistic Regression + HistGradientBoosting"]
    D --> F["Task 4 · Deep Learning<br/>PyTorch MLP · 3 random seeds"]
    E --> G["Task 5 · Evaluation<br/>Validation threshold + untouched test set"]
    F --> G
    G --> H["Task 6 · Leakage experiment<br/>Clean vs. deliberately naive pipeline"]
    H --> I["Report, metrics and reproducible artifacts"]
```

## Assignment tasks

| Task | Focus | Main output |
|---|---|---|
| **1 — Data Audit** | Inspect all eight CSV files; examine labels, duplicate rows, conflicting feature vectors, NaN/Infinity values, negative values, constant and repeated columns. | Audit tables and data-quality findings |
| **2 — Cleaning & Leakage-Free Splits** | Clean the data, handle duplicates and invalid values, create stratified 70/15/15 partitions, fit preprocessing only on training data, and verify split independence. | Prepared data, split manifest and overlap checks |
| **3 — Classical Baselines** | Train class-weighted Logistic Regression and a tree-based model under the same split and preprocessing conditions. | Validation comparison and selected baseline models |
| **4 — PyTorch MLP** | Implement a multilayer perceptron with ReLU, dropout, class weighting, Adam, weight decay and early stopping; run three seeds. | Checkpoints, learning curves and seed statistics |
| **5 — Evaluation & Error Analysis** | Select thresholds on validation data, evaluate once on the untouched test set, compare metrics, inspect attack recall and misclassified flows. | Metric table, confusion matrix and error analysis |
| **6 — Leakage Experiment** | Compare the clean workflow with a deliberately naive workflow that keeps duplicates, fits preprocessing globally and randomly splits raw rows. | Leakage overlap count and clean-vs-naive comparison |

## Dataset audit

The raw CIC-IDS2017 data contained **2,830,743 flows** and **78 numerical features**:

- **2,273,097 BENIGN flows** (80.30%).
- **557,646 attack flows** (19.70%).
- **308,381 excess exact duplicate rows**.
- **698 conflicting feature vectors**, affecting 7,020 rows.
- 1,358 missing numerical cells and 4,376 positive-infinity cells.
- 8 constant features and 12 repeated columns.

The audit is used to guide cleaning. It is not treated as evidence that a particular feature is predictive.

## Leakage-free preparation

The final cleaned data was divided into stratified partitions:

| Split | Total flows | BENIGN | Attack |
|---|---:|---:|---:|
| Train | 1,539,423 | 1,304,098 | 235,325 |
| Validation | 329,810 | 279,394 | 50,416 |
| Test | 329,804 | 279,397 | 50,407 |

Data-dependent preprocessing was fitted on the training partition only. The fitted transformations were then applied to validation and test data. Exact feature-vector and hash checks reported **zero overlap** between the final partitions.

## Model results

The final test set was evaluated using thresholds selected on validation data. PR-AUC (Average Precision) is emphasized because the dataset is imbalanced.

| Model | PR-AUC (AP) | ROC-AUC | F1 | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.969807 | 0.992899 | 0.912176 | 0.922380 | 0.902196 | 0.013697 |
| **HistGradientBoosting** | **0.999093** | **0.999969** | **0.997130** | **0.998151** | **0.996112** | **0.000333** |
| PyTorch MLP | 0.998055 | 0.999557 | 0.981116 | 0.982013 | 0.980221 | 0.003239 |

<div align="center">
<img src="assets/model_performance.png" alt="Bar chart comparing test PR-AUC and F1 across the three models" width="88%">
</div>

### MLP reproducibility

The MLP was trained with three random seeds. Its mean validation AP was **0.998346** with a sample standard deviation of **0.000063**. The archived experiment used CPU execution, batch size 2,048, and early stopping based on validation PR-AUC.

### Important evaluation notes

- The test threshold for each model was selected on validation data and then kept unchanged.
- Histogram Gradient Boosting produced 93 false positives and 196 false negatives on the clean test set.
- Some attack labels have very few test examples. Heartbleed, Infiltration and SQL Injection results should therefore be interpreted as counts, not stable generalization estimates.
- The benchmark results do not guarantee the same performance on a different organization's live network.

## Leakage experiment

The deliberately naive pipeline contained **55,052 test rows out of 424,612 (12.97%)** with an exact feature-vector copy in its training set.

| Metric | Clean pipeline | Naive pipeline |
|---|---:|---:|
| PR-AUC (AP) | 0.999093 | 0.998967 |
| ROC-AUC | 0.999969 | 0.999573 |
| F1 | 0.997130 | 0.996749 |
| Precision | 0.998151 | 0.996053 |
| Recall | 0.996112 | 0.997445 |
| FPR | 0.000333 | 0.000971 |

The naive experiment did **not** increase every metric. Its precision and F1 were lower, while recall and FPR were higher. The result demonstrates why a high score alone is insufficient: the split protocol, duplicate overlap, threshold and error profile must also be reported.

## Repository structure

```text
deep-learning-1st-assignment/
├── notebooks/
│   ├── task_1.ipynb
│   ├── task_2.ipynb
│   ├── task_3.ipynb
│   ├── task_4.ipynb
│   ├── task_5.ipynb
│   └── task_6.ipynb
├── results/
│   ├── task_1.csv
│   ├── task_2.csv
│   ├── task_3.csv
│   ├── task_4.csv
│   ├── task_5.csv
│   └── task_6.csv
├── task_1.py
├── task_2.py
├── task_3.py
├── task_4.py
├── task_5.py
├── task_6.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/FullMaxiHash/deep-learning-1st-assignment.git
cd deep-learning-1st-assignment
```

### 2. Create a virtual environment

**Windows PowerShell:**

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Prepare the dataset

Download the official **CIC-IDS2017 MachineLearningCSV.zip** dataset from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html).

Extract the eight CSV capture files locally. The raw dataset is not included in this repository.

Set the data directory according to the path expected by the project scripts. Do not commit the raw dataset or private/local data files.

### 4. Run the tasks in order

Run the Python scripts from the repository root, after configuring the local dataset path:

```powershell
python task_1.py
python task_2.py
python task_3.py
python task_4.py
python task_5.py
python task_6.py
```

The tasks are sequential: later stages depend on artifacts produced by earlier stages. The notebooks in `notebooks/` provide an interactive way to inspect the corresponding work and outputs.

> **Reproducibility:** use the fixed seeds recorded in the scripts and report. The archived MLP experiment used seeds `42`, `123` and `2026`. Do not use the test set for hyperparameter tuning, early stopping or threshold selection.

## Contributors

| Contributor | Assigned tasks |
|---|---|
| **Abylay Tabayev** | Tasks 1–3 |
| **Yestay Arnuruly** | Tasks 4–6 |

Each contributor should commit their own work using their own Git identity. The task mapping above describes the team's agreed division of work.

## Limitations

- CIC-IDS2017 is a laboratory benchmark and may not represent traffic in a modern production network.
- Monday contains benign traffic only; this affects how benign behaviour is represented.
- Several attack labels have very small test support.
- The naive-vs-clean comparison changes multiple parts of the pipeline together, so it does not isolate the causal effect of each leakage source.
- CPU timings in the report are specific to the recorded experiment and are not end-to-end SOC deployment benchmarks.

## References

1. Canadian Institute for Cybersecurity, [CIC-IDS2017 Dataset](https://www.unb.ca/cic/datasets/ids-2017.html).
2. I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, “Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization,” *ICISSP*, 2018.
3. G. Engelen, V. Rimmer, and W. Joosen, “Troubleshooting an Intrusion Detection Dataset: The CICIDS2017 Case Study,” *IEEE Security and Privacy Workshops*, 2021.
4. D. Arp et al., “Dos and Don'ts of Machine Learning in Computer Security,” *USENIX Security Symposium*, 2022.

---

<div align="center">

**Deep Learning in Cybersecurity · Assignment 1**

*Leakage-aware evaluation matters as much as model performance.*

</div>
