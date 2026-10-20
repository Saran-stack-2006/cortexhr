# CortexHR: HR attrition and anomaly models

CortexHR is a set of machine learning tools for HR at Zenith Nova Technologies (part of Aura Workforce, fictional data). It audits HR data for leakage, predicts which employees may leave in the next 12 months, and flags unusual attendance. Scores support human decisions and never replace them.

## Live demo
Not available yet. An API and dashboard are planned for later phases.

## Features
- Data audit with 25 problems found, including leakage columns
- Reusable feature pipeline ("features.py") with no leakage
- Baseline attrition models (Dummy, Logistic, Decision Tree) with stratified 5-fold cross-validation
- Honest evaluation: ROC-AUC, PR-AUC, calibration chart, lift chart, High/Medium/Low risk bands
- Attendance anomaly detector (IsolationForest plus rules): precision 0.482, recall 0.820

## Tech stack
Python 3.12, pandas, NumPy, scikit-learn, matplotlib, Jupyter, Git and GitHub

## Run it locally
1. Clone the repository: "git clone https://github.com/Saran-stack-2006/cortexhr.git"
2. Go into the folder: "cd cortexhr"
3. Create an environment: "python -m venv .venv"
4. Activate it: ".venv\Scripts\activate"
5. Install packages: "pip install -r 05_Starter/requirements.txt"
6. Open the notebooks in "05_Starter/notebooks" and click "Run All"

## Architecture (diagram)
raw CSV data -> "Cleaner" (drop leaks, fix errors) -> imputer, scaler, one-hot encoder -> model -> scores -> risk bands

## How I verified it works
- Leakage proof: AUC 1.0 for exit columns, honest columns 0.39 to 0.60
- 3-row pipeline test: shape (3, 127), 0 NaNs, target never an input
- Logistic ROC-AUC 0.706 against a benchmark of 0.713
- Anomaly detector measured against hidden labels that were never used for training
- Evidence screenshots are in the "evidence" folder

## Limitations and what I would do next
- The risk score is not a probability (the calibration curve sits below the perfect line)
- The attendance detector misses LATE_SPIKE (recall 0.10), so a per-employee comparison is planned
- Next: payroll outlier detector, reason codes, money at risk, and an API