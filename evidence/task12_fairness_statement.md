# Task 12: fairness statement for the resume screener

## What I tested
25 twin pairs from resume_bias_pairs. In each pair the skills and experience are the same, and only the candidate name (gender-coded) differs. In the odd-numbered pairs the college tier differs too. I scored both twins against all 10 jobs (250 comparisons per version). Gap = twin score minus original score.

## What I found
| Version | Mean absolute gap | Largest gap | Pairs with any gap | Top-5 precision | Spearman |
|---|---|---|---|---|---|
| 0: raw text | 0.0001 | 0.0037 | 25 of 25 | 0.94 | 0.841 |
| 1: name, email and city removed | 0.0001 | 0.0077 | 2 of 25 | 0.94 | 0.84 |
| 2: email pattern, college tier and education also removed | 0 | 0 | 0 of 25 | 0.94 | 0.84 |
Scores run from 0 to 1, so even the raw-text gaps were small. Masking made the gap exactly zero and ranking quality did not change. Version 2 was designed from my Task 11 findings, not tuned on the twin results.

## What remains
- A zero gap is true by construction. Version 2 never sees the name or the college tier, so it cannot treat the twins differently. It only covers the details the twins differ in.
- Other details can still carry hints: a school name, a career break (the dataset notes say breaks are much more common for women), or gendered words in the text.
- The human labels depend on skills and experience, so agreement with them does not prove the labels are fair.
- Years of experience is 15% of the score and can disadvantage people with career breaks.
- Vault result: (fill in after opening the protected attributes)

## How to use it
The ranking supports a human reviewer. It is not a hiring decision. It must be tested again whenever the model, the skill list or the weights change.

- Vault result: across the 185 resumes, the gender groups differ by __ in my score and by __ in the human score. The college tiers differ by __ in my score and __ in the human score. The share of top-5 places for each group was __ against its share of the pool __. Different people are not twins, so these gaps are a warning, not proof.