# Anonymized Multi-Class Classification Challenge

##  Project Overview
A multi-class classification solution for anonymized data with 21 features and a severely imbalanced target (`class3`≈91%, `class2`≈6%, `class1`≈3%). The solution optimizes **macro-F1** using stratified cross-validation and class weighting.

##  Experiments Tracked with MLflow
| Experiment | Model | macro-F1 |
|---|---|---|
| Tuned_XGBoost | XGBoost (300 est, lr=0.05) | — |
| LightGBM | LightGBM (300 est, lr=0.05) | — |
| CatBoost | CatBoost (500 iter, lr=0.05) | — |
| Ensemble_SoftVoting | XGB + LGBM + CAT (soft) | — |
| LightGBM_Optimized | LightGBM (Optuna-tuned) | — |
| Stacking_LR_meta | XGB + LGBM + CAT + LR meta | — |

To view all experiments:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```
Then open: http://127.0.0.1:5000

##  Project Structure
```
├── classification_solution_v2.ipynb   ← Main notebook
├── data.dvc                           ← DVC data tracking file
├── .dvc/                              ← DVC configuration
├── submissions/                       ← Per-experiment submission files
└── submission.csv                     ← Best model submission
```

##  Setup & Installation

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
The dataset is tracked with [DVC](https://dvc.org/) and is not stored directly 
in this repository to avoid uploading large files to GitHub. 
To download the data, run the following command:

```bash
dvc pull
```

If prompted for credentials, create a free account at [dagshub.com](https://dagshub.com),
then run:

```bash
dvc remote modify origin --local auth basic
dvc remote modify origin --local user YOUR_DAGSHUB_USERNAME
dvc remote modify origin --local password YOUR_DAGSHUB_TOKEN
dvc pull
```

> Get your token from: https://dagshub.com/user/settings/tokens

This will restore the `data/` folder with `train_data.csv` and `test_data.csv` 
to your local machine.

##  Run the Solution
Open and run all cells in order (Cell 1 → Cell 8):
```bash
jupyter notebook classification_solution_v2.ipynb
```

##  MLOps Practices
- **MLflow** — experiment tracking, parameter logging, model artifact storage
- **DVC** — data version control, keeping large data files out of Git

##  Tech Stack
- Python 3.x
- scikit-learn, XGBoost, LightGBM, CatBoost
- MLflow, DVC
- pandas, numpy