02_attendance_anomaly.md

# Model card: Attendance anomaly detector (iforest-attendance-1.0)
Where it runs: live API, POST /v1/anomaly/attendance and /batch (up to 500 rows).
Purpose: flag unusual employee-months for a person to check (data errors, long absences, impossible hours). Not for discipline.
Data: attendance_monthly_features, 7,339 employee-months with 150 injected anomalies in 5 types. The labels were used only to measure, never to train.
Method: IsolationForest (300 trees, 3% contamination) on 13 attendance features, plus two rules (zero present days; average hours above 14 or below 2). A flag is raised by the model or a rule; reason codes are added in the API.
Metrics: combined precision 0.482 and recall 0.820, against 0.403 and 0.593 for the given baseline (model alone: 0.403 and 0.593; rules alone: 0.543 and 0.333). Recall by type: ABSENCE_STREAK, IMPOSSIBLE_HOURS, SUDDEN_DROP and ZERO_ATTENDANCE 1.00; LATE_SPIKE 0.10 (3 of 30). Ranked flags: 30% of the top 50 were real against 4% of the bottom 50.
Fairness: not tested by group. Long legitimate absences (for example maternity leave) can be flagged by the streak rule, so a person must read the context.
Limits: it scores each row alone, so it misses a late-arrival spike hidden among normal columns; I chose the rules after seeing which types were easy, so 0.482 and 0.820 are slightly optimistic for the LATE_SPIKE fix idea only, not for the reported rules.# Model card: Payroll error detector (payroll-rules-iforest-1.0)
Where it runs: live API, POST /v1/anomaly/payroll and /batch; reason codes and money at risk are in the output.
Purpose: catch payslip errors before payment (double payment, wrong decimal, missed deduction, negative or zero pay, overtime spike, role mismatch, salary jump) and say what is wrong in plain words.
Data: payroll_monthly_features, 7,355 payslips with 100 injected errors in 8 types. Labels were opened only after the rules and model were committed.
Method: 9 readable rules plus an IsolationForest (2.5% contamination) on 8 ratio features. The reason with the largest money at risk is shown. The API form has no pay history, so the rules that compare with a person's own history stay quiet unless the caller sends those fields.
Metrics: combined precision 0.305 and recall 0.84 against 0.217 and 0.400 for the baseline. Rules alone: precision 0.622, recall 0.84; the model alone: 0.239 and 0.44. Recall by type: six types 1.00, OVERTIME_SPIKE 0.73, STALE_SALARY 0.00.
Fairness: not tested by group; it looks at payslips, not people.
Limits: the model caught nothing the rules missed, and 140 of the 275 flags have no readable rule (MODEL_UNUSUAL), so their money at risk is an upper estimate. STALE_SALARY needs the HR salary record to compare against. A person checks every flag.
