03_payroll_anomaly.md

# Model card: Payroll error detector (payroll-rules-iforest-1.0)
Where it runs: live API, POST /v1/anomaly/payroll and /batch; reason codes and money at risk are in the output.
Purpose: catch payslip errors before payment (double payment, wrong decimal, missed deduction, negative or zero pay, overtime spike, role mismatch, salary jump) and say what is wrong in plain words.
Data: payroll_monthly_features, 7,355 payslips with 100 injected errors in 8 types. Labels were opened only after the rules and model were committed.
Method: 9 readable rules plus an IsolationForest (2.5% contamination) on 8 ratio features. The reason with the largest money at risk is shown. The API form has no pay history, so the rules that compare with a person's own history stay quiet unless the caller sends those fields.
Metrics: combined precision 0.305 and recall 0.84 against 0.217 and 0.400 for the baseline. Rules alone: precision 0.622, recall 0.84; the model alone: 0.239 and 0.44. Recall by type: six types 1.00, OVERTIME_SPIKE 0.73, STALE_SALARY 0.00.
Fairness: not tested by group; it looks at payslips, not people.
Limits: the model caught nothing the rules missed, and 140 of the 275 flags have no readable rule (MODEL_UNUSUAL), so their money at risk is an upper estimate. STALE_SALARY needs the HR salary record to compare against. A person checks every flag.