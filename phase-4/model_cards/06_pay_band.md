06_pay_band.md

# Model card: Pay-band recommender (paybands-v1)
Where it runs: live API, POST /v1/payband (public), with the roles at GET /v1/payband/roles.
Purpose: recommend a low, middle and high annual fixed pay for a role and experience. Advice for a manager and HR, never the decision.
Data: salary_training, 2,934 hires (734 real, 2,200 synthetic extension).
Method: Ridge regression on log pay with log band midpoint, log market index, job level, experience, role and department. The range is the prediction times 0.90 to 1.107, the 10th and 90th percentiles of the real ratio.
Metrics (5-fold): MAE 54,008 INR, R2 0.982, median error 5.4%. Average-by-role baseline: MAE 115,413. A plain formula (band midpoint times market index) scores 54,709, so the learning adds only about 1%. 80% of real offers fall inside the range (82% for real hires); the range is about 21% wide.
Fairness: gender and career gap are not inputs, and I did not use gender to adjust any pay. Like with like, past offers were 1.4% lower for women and 2.4% lower for people with a career gap; the model's recommendations differ by only 0.08% and 0.04%. A model that also used career gap showed a 2.00% gap, so leaving it out removed the gap I measured.
Limits: the band is set by HR and may carry earlier bias; the model needs the market index for the hiring date (default: the latest in the training data); 60 people recorded as Other are too few to test; group averages do not prove one offer is fair.