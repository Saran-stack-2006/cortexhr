# Task 5: anomaly types missed and why

| Type | Caught | Total | Recall |
| ABSENCE_STREAK | 40 | 40 | 1.00 |
| IMPOSSIBLE_HOURS | 35 | 35 | 1.00 |
| SUDDEN_DROP | 30 | 30 | 1.00 |
| ZERO_ATTENDANCE | 15 | 15 | 1.00 |
| LATE_SPIKE | 3 | 30 | 0.10 |

## Hardest type: LATE_SPIKE
A LATE_SPIKE row has about 16 late arrivals (normal is about 1.4), but every other column looks normal. IsolationForest scores 13 columns together, so one extreme column is diluted. A simple rule such as late_arrivals above 10 would catch it. The model also scores each row alone, so it cannot compare a month with the same person's own history.

## Idea to improve
Add a per-employee comparison (this month against the person's own average) and a late-arrivals rule. A rule chosen after seeing the labels gives an optimistic score, so I would report it as version 2.