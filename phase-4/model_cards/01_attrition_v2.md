01_attrition_v2.md

# Model card: Attrition risk v2 (attrition-v2)
Where it runs: live API, GET /v1/attrition/risk/{employee_id}; the 430-person report is in phase-3/evidence.
Purpose: rank active employees by how much they resemble people who left within 12 months, so HR can start a conversation early. Not for pay, promotion, performance or dismissal decisions.
Data: attrition_dataset, 2,383 rows after removing 6 exact duplicates (383 real snapshots at 30 Sep 2025 plus 2,000 synthetic extension rows); 14.6% left. Scored on 430 active employees at 30 Sep 2026. Exit columns (exit_date, resignation_date, exit_reason, exit_interview_done, fnf_settlement_amount, voluntary_left_within_12m) are removed as leakage. Gender and age are not inputs.
Method: leak-free pipeline (features.py: cleaning, median imputing, scaling, one-hot), then LightGBM (4 leaves, 250 trees, at least 30 rows per leaf) with sigmoid calibration, tuned by nested cross-validation. SHAP gives each person's top 3 reasons; those sentences are precomputed in the Task 14 report.
Metrics (stratified 5-fold, same folds as the baseline): ROC-AUC 0.716 against 0.706 for logistic regression; PR-AUC 0.318 against 0.302; top-10% precision 0.382 against 0.307 and recall 0.261 against 0.209; Brier score 0.1135 (predicting the base rate gives 0.125). The ROC-AUC gain (mean 0.012, spread 0.024, 3 of 5 folds) is within the noise.
Fairness: gender and age are not inputs, but total experience years is, and it can stand in for age (SHAP rank 10 of 34), so it is hidden from the reasons. I did not test the attrition scores by gender or age group. That is a gap.
Limits: 84% of the training rows are synthetic; most people flagged High stay; the monitor shows an ALERT on months_since_last_raise (PSI 2.79), so 2026 scores need care; reasons show what raises a score, not why someone leaves. Every output needs human review.








