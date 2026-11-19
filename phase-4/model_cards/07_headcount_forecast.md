07_headcount_forecast.md

# Model card: Headcount and attrition-rate forecast (headcount-sarimax-1.0)
Where it runs: live API, GET /v1/forecast (served from the saved forecast, trained through 2026-09).
Purpose: plan hiring and budgets with a 6-month forecast and an 80% range for the company and 10 departments.
Data: monthly_headcount_history, 81 months (Jan 2020 to Sep 2026) for 11 departments and the company total; workforce_events.
Method: statsmodels SARIMAX on the monthly net change (or the exit rate), with AR(1) errors, yearly seasonality (2 harmonics) and event columns (hiring freeze, hiring-drive flag, appraisal cycle, financial-year end). Headcount is the last known value plus the cumulative simulated changes; the 80% range comes from 4,000 simulated paths. No hiring drive is assumed in the future.
Metrics: hiding the last 6 months, company headcount error 3.1 against 10.7 for same-month-last-year; the model had the lower error in 9 of 12 series, and in 11 of 12 over four 6-month windows. The 80% range held 76% of real values in the last 6 months and only 61% across four windows, so it is too narrow.
Fairness: it forecasts counts, not people; not tested by group.
Limits: no future events are known (a hiring drive or freeze would break it); each season was seen about 6 times; small departments have a few exits a month, so their range is wide against the value; the real uncertainty is larger than the shaded band.