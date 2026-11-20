# What I Found (Including Limitations)

**Data:** 2,383 of the 2,383 rows have gender and age recorded (Female: 1,011, Male: 1,311, Other: 61; age bands: 25–34: 1,468, 35–44: 627, 45+: 28, under 25: 260). Out-of-fold ROC-AUC on all rows is 0.721 (Task 13: 0.72).

**Real leaver rates:** Women: 15.5%, men: 13.9%, Other: 16.4%. By age band: 25–34: 14.4%, 35–44: 15.5%, 45+: 10.7%, under 25: 14.6%. The rates differ slightly, but these differences alone do not prove discrimination.

**Gender:** Against men (the reference group), women have a recall gap of -0.9 percentage points (95% interval: -9.6 to +7.9, verdict: OK) and a false-alarm gap of -0.3 percentage points (95% interval: -2.6 to +2.3, verdict: OK). Other has 61 people, so its recall verdict is UNCLEAR because of the small sample. Its false-alarm gap is -5.6 points (verdict: WATCH).

**Age band:** The largest primary gap is 28.4 percentage points for the 45+ group (verdict: ALERT). This group has a recall of 0% in the High band, compared with 28.4% for the 25–34 reference group. This means people aged 45+ are being identified less often in the High band.

**Calibration:** The average score minus the real rate is -0.4 points for women and +1.3 points for men. The model slightly underestimates risk for women and overestimates it for men. For Other, the calibration gap is -1.7 points.

**Stand-in test:** Experience and age have a Spearman correlation of 0.73 (rank 1 of 25 numeric columns). Without experience, the model recovers age with R² 0.520 (with experience: 0.538) and gender with AUC 0.518 (with experience: 0.517). Experience is strongly associated with age and may act as a stand-in. However, removing it does not eliminate the model's ability to recover age. The results do not establish that experience is a direct substitute for age.

**Current employees:** 333 of 430 are in the protected file. The High band contains 8.4% of women and 7.3% of men. This is not an error-rate test because actual outcomes do not yet exist for these employees.

**Main limitation:** The most concerning result is the 45+ age group's 0% recall in the High band, with an ALERT verdict. However, this group contains only 28 people, so the result must be interpreted cautiously.

# What I Changed and What It Cost in Accuracy

Refitting without experience years resulted in an AUC of 0.721 compared with 0.721 for the released model (AUC cost: +0.000).

The primary WATCH/ALERT results were 2 for the released model and 2 for the model without experience.

My decision rule (fewer WATCH/ALERT results and an AUC cost of at most 0.01) recommends keeping experience years because removing this feature does not reduce the number of WATCH/ALERT findings.

**My decision:** I recommend keeping experience years in the current released model. Removing it does not improve the primary fairness results or overall AUC. However, the age-related recall gap needs further investigation and monitoring before any future release.

I did not change the released model. Version v1.0.0 remains unchanged. This is only a recommendation for a future version.

# What Remains

- Testing fairness across groups using real current employee outcomes requires actual outcome data, which is not yet available.
- Gender and age bands are broad. Smaller intersections, such as women over 45, did not have enough data for reliable testing.
- The labels indicating who left may themselves contain bias, such as pressure on certain groups to leave.
- I tested only the attrition score. The attendance and payroll detectors have not yet undergone group fairness testing.
- The 3-point and 6-point thresholds were selected before running the test and are my chosen evaluation thresholds.