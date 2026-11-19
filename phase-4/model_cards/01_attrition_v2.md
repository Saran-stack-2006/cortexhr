01_attrition_v2.md

# Model card: Attrition risk v2 (attrition-v2)
Where it runs: live API, GET /v1/attrition/risk/{employee_id}; the 430-person report is in phase-3/evidence.
Purpose: rank active employees by how much they resemble people who left within 12 months, so HR can start a conversation early. Not for pay, promotion, performance or dismissal decisions.
Data: attrition_dataset, 2,383 rows after removing 6 exact duplicates (383 real snapshots at 30 Sep 2025 plus 2,000 synthetic extension rows); 14.6% left. Scored on 430 active employees at 30 Sep 2026. Exit columns (exit_date, resignation_date, exit_reason, exit_interview_done, fnf_settlement_amount, voluntary_left_within_12m) are removed as leakage. Gender and age are not inputs.
Method: leak-free pipeline (features.py: cleaning, median imputing, scaling, one-hot), then LightGBM (4 leaves, 250 trees, at least 30 rows per leaf) with sigmoid calibration, tuned by nested cross-validation. SHAP gives each person's top 3 reasons; those sentences are precomputed in the Task 14 report.
Metrics (stratified 5-fold, same folds as the baseline): ROC-AUC 0.716 against 0.706 for logistic regression; PR-AUC 0.318 against 0.302; top-10% precision 0.382 against 0.307 and recall 0.261 against 0.209; Brier score 0.1135 (predicting the base rate gives 0.125). The ROC-AUC gain (mean 0.012, spread 0.024, 3 of 5 folds) is within the noise.
Fairness: gender and age are not inputs, but total experience years is, and it can stand in for age (SHAP rank 10 of 34), so it is hidden from the reasons. I did not test the attrition scores by gender or age group. That is a gap.
Limits: 84% of the training rows are synthetic; most people flagged High stay; the monitor shows an ALERT on months_since_last_raise (PSI 2.79), so 2026 scores need care; reasons show what raises a score, not why someone leaves. Every output needs human review.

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

03_payroll_anomaly.md

# Model card: Payroll error detector (payroll-rules-iforest-1.0)
Where it runs: live API, POST /v1/anomaly/payroll and /batch; reason codes and money at risk are in the output.
Purpose: catch payslip errors before payment (double payment, wrong decimal, missed deduction, negative or zero pay, overtime spike, role mismatch, salary jump) and say what is wrong in plain words.
Data: payroll_monthly_features, 7,355 payslips with 100 injected errors in 8 types. Labels were opened only after the rules and model were committed.
Method: 9 readable rules plus an IsolationForest (2.5% contamination) on 8 ratio features. The reason with the largest money at risk is shown. The API form has no pay history, so the rules that compare with a person's own history stay quiet unless the caller sends those fields.
Metrics: combined precision 0.305 and recall 0.84 against 0.217 and 0.400 for the baseline. Rules alone: precision 0.622, recall 0.84; the model alone: 0.239 and 0.44. Recall by type: six types 1.00, OVERTIME_SPIKE 0.73, STALE_SALARY 0.00.
Fairness: not tested by group; it looks at payslips, not people.
Limits: the model caught nothing the rules missed, and 140 of the 275 flags have no readable rule (MODEL_UNUSUAL), so their money at risk is an upper estimate. STALE_SALARY needs the HR salary record to compare against. A person checks every flag.

04_chatbot.md

# Model card: HR assistant (intent-tfidf-lr-1.0 plus dialogue logic)
Where it runs: live API, POST /v1/chat, with a mock HR system running inside the service.
Purpose: answer HR policy questions and a user's own leave and payslip questions, with memory for follow-ups.
Data: chatbot_nlu_training (858 messages, 33 intents, 26 each), chatbot_test_set (132 unseen messages), hr_faq (30 answers), 12 sample dialogues.
Method: TF-IDF (words and character pieces) with logistic regression; confidence limit 0.5 chosen from cross-validation on the training data, not the test set; FAQ answers by text similarity; slot extraction (month); session memory; the user and role come from the verified X-Demo-User header, never from the message.
Metrics: test accuracy 0.826 (cross-validation said 0.992, which is too optimistic because the training messages share templates). At the 0.5 limit the bot answers 58% of test messages with 94.8% accuracy and says "I am not sure" on the rest. 27 of 28 dialogue turns passed at first; a greeting rule fixed "hi" (added after seeing it fail). 34 tests pass.
Fairness and safety: questions about another person's pay are refused for every role (tested for employee, HR and admin); a role typed in the message or body is ignored; chit-chat never calls the HR system.
Limits: templated training data, so slang and paraphrases get low confidence; a few wrong answers are confident ("my team name" 0.86); attrition, payroll-flag, salary-band and headcount intents return the right intent but a "not connected yet" reply; sessions live in memory and are lost on a restart.

05_resume_screener.md

# Model card: Resume screener (resume-screener-v2)
Where it runs: live API, POST /v1/resume/rank (job id in, ranked resumes out).
Purpose: put resumes that match a job's skills and experience first, so a recruiter reads them first. A person reviews every shortlist.
Data: 185 resumes (160 originals and 25 twin resumes), 10 jobs, 555 human-labelled resume-job pairs.
Method: score = 55% skills (80% required, 20% nice-to-have), 30% text similarity (TF-IDF), 15% years of experience capped at the job's minimum. Name, email, city, education and college tier are removed from the text before scoring. Weights were fixed before I compared with the human labels.
Metrics: top-5 precision 0.94 against 0.169 for random; Spearman 0.84 with the human score. Skills alone 0.92, text alone 0.88, experience alone 0.28 (so I do not rank on years). Agreement with humans by layout: clean 0.87, tables 0.87, two-column 0.83, all-caps 0.76, missing sections 0.70.
Fairness: 25 twin pairs scored against all 10 jobs. Gap 0 in 25 of 25 pairs after masking, and quality did not change (0.94 and 0.84). The raw-text version had gaps in 25 of 25 pairs (largest 0.0037). A zero gap is true by construction and covers only name and college tier. The group comparison with the protected file is in phase-3/evidence.
Limits: the human labels depend only on skills and experience, so 0.94 is optimistic; a school name, a career break or gendered wording can still reach the text; years of experience can disadvantage people with career breaks (15% of the score); resumes with missing sections lose skills.

06_pay_band.md

# Model card: Pay-band recommender (paybands-v1)
Where it runs: live API, POST /v1/payband (public), with the roles at GET /v1/payband/roles.
Purpose: recommend a low, middle and high annual fixed pay for a role and experience. Advice for a manager and HR, never the decision.
Data: salary_training, 2,934 hires (734 real, 2,200 synthetic extension).
Method: Ridge regression on log pay with log band midpoint, log market index, job level, experience, role and department. The range is the prediction times 0.90 to 1.107, the 10th and 90th percentiles of the real ratio.
Metrics (5-fold): MAE 54,008 INR, R2 0.982, median error 5.4%. Average-by-role baseline: MAE 115,413. A plain formula (band midpoint times market index) scores 54,709, so the learning adds only about 1%. 80% of real offers fall inside the range (82% for real hires); the range is about 21% wide.
Fairness: gender and career gap are not inputs, and I did not use gender to adjust any pay. Like with like, past offers were 1.4% lower for women and 2.4% lower for people with a career gap; the model's recommendations differ by only 0.08% and 0.04%. A model that also used career gap showed a 2.00% gap, so leaving it out removed the gap I measured.
Limits: the band is set by HR and may carry earlier bias; the model needs the market index for the hiring date (default: the latest in the training data); 60 people recorded as Other are too few to test; group averages do not prove one offer is fair.

07_headcount_forecast.md

# Model card: Headcount and attrition-rate forecast (headcount-sarimax-1.0)
Where it runs: live API, GET /v1/forecast (served from the saved forecast, trained through 2026-09).
Purpose: plan hiring and budgets with a 6-month forecast and an 80% range for the company and 10 departments.
Data: monthly_headcount_history, 81 months (Jan 2020 to Sep 2026) for 11 departments and the company total; workforce_events.
Method: statsmodels SARIMAX on the monthly net change (or the exit rate), with AR(1) errors, yearly seasonality (2 harmonics) and event columns (hiring freeze, hiring-drive flag, appraisal cycle, financial-year end). Headcount is the last known value plus the cumulative simulated changes; the 80% range comes from 4,000 simulated paths. No hiring drive is assumed in the future.
Metrics: hiding the last 6 months, company headcount error 3.1 against 10.7 for same-month-last-year; the model had the lower error in 9 of 12 series, and in 11 of 12 over four 6-month windows. The 80% range held 76% of real values in the last 6 months and only 61% across four windows, so it is too narrow.
Fairness: it forecasts counts, not people; not tested by group.
Limits: no future events are known (a hiring drive or freeze would break it); each season was seen about 6 times; small departments have a few exits a month, so their range is wide against the value; the real uncertainty is larger than the shaded band.