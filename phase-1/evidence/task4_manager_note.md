# Attrition risk score: note for managers

## What the score is
A ranking of employees by how similar they are to people who left in the past. It uses pay, raises, engagement, tenure, commute and similar data from the snapshot date. The High band is the top 10% of scores, Medium the next 20%, Low the rest.

## How good it is
- It ranks a leaver above a stayer 71% of the time (ROC-AUC 0.71). A coin flip gives 50%.
- The High band holds 21% of all real leavers, against 10% if we picked people at random (about 2x better).
- Of the 239 people in High, 30% really left. Most people flagged High stayed.
- 44% of real leavers were in the Low band. The score misses many people.

## What it is not
- It is not a probability. A score of 0.8 matched only about 30% real leavers.
- It is not a verdict on any person. It does not know why someone might leave.
- It does not use gender, age or any exit information.

## How to use it
1. Treat the High band as a list of people to talk to, not people to act on.
2. A manager looks at each case before anything happens.
3. Never use the score alone for pay, promotion, performance or dismissal decisions.
4. Re-check the model every few months, because the workforce changes.

A score supports a human decision. It never replaces one.