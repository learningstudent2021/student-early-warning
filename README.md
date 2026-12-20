# Student Early-Warning Model

Which students are likely to fail or withdraw, using only what a tutor can see by the end of week 4?

Built on the **Open University Learning Analytics Dataset (OULAD)**: real, anonymised records for 32,593 module enrolments across 7 modules and 4 course runs (2013–2014), including 10.6 million records of online learning activity.

**Live checker:** [student-early-warning-app.html](https://learningstudent2021.github.io/MY-PORTFOLIO-26/student-early-warning-app.html) · **Case study:** [student-early-warning.html](https://learningstudent2021.github.io/MY-PORTFOLIO-26/student-early-warning.html)

![Early-warning checker](p3_app_screenshot.png)

## Key findings

- **27,553 students were still enrolled at the end of week 4, and 44% of them went on to fail or withdraw.**
- **How often a student logs in matters more than how much they click.** Students online on 0 of the first 28 days failed or withdrew 81% of the time, against 22% for those online on 21 or more. Once days online is known, total clicks add nothing.
- **A missing assignment is the strongest single warning sign:** 86% of the 3,139 students who missed one due by day 28 failed or withdrew.
- **The model beats a simple rule of thumb.** Each course run was predicted by a model trained only on earlier runs. When the model and the rule ("inactive 7+ days or missed work") flag the same number of students, the model's flags are right more often in all three runs: 73% vs 63%, 81% vs 71% and 67% vs 64%.
- **The trade-off is between earlier and more accurate.** AUC is 0.71 before the module starts, 0.72 at week 4, 0.80 at week 10 and 0.87 at week 20. Week 4 is the check-in point because it still leaves most of the course to act.

## Approach

1. **One row per student, using only what is known by day 28.** Students who had already left by day 28 are excluded, since they are past the point of early warning. Activity, assignments and marks are counted up to day 27 only.
2. **Eight inputs a tutor can actually see**, plus the module:
   - days online in weeks 1–4
   - days since last online
   - activity before the start
   - assignments due but not handed in
   - average mark so far
   - highest qualification on entry
   - previous attempts at the module
   - total study load
3. **No gender, age, disability, region or deprivation data in the model.** Adding them improved AUC by only 0.003. They are used only afterwards, to check who the model flags.
4. **Tested like it would be used.** The model was trained on the 2013B, 2013J and 2014B runs and tested on the latest run, 2014J (9,219 students). A rolling check repeats this for each earlier run, training only on the runs before it.
5. **Models compared:** logistic regression, random forest and gradient boosting.
   - Across the three test runs they score within about 0.03 AUC of each other, and no model is consistently best.
   - Logistic regression was chosen because each score breaks down into reasons a tutor can act on.

## Results (latest run, October 2014)

| Model | ROC-AUC | Flags right, riskiest 20% | At-risk students caught, riskiest 20% |
|---|---|---|---|
| Logistic regression (chosen) | 0.72 | 66% | 32% |
| Random forest | 0.75 | 74% | 36% |
| Gradient boosting | 0.72 | 67% | 33% |

| Risk band | Share of students | Went on to fail or withdraw |
|---|---|---|
| Low (under 35%) | 47% | 23% |
| Medium (35–60%) | 24% | 45% |
| High (60%+) | 29% | 66% |

The October 2014 run is the hardest of the three. Its at-risk rate fell to 41% from 46% across the training runs, and the random forest's lead there does not hold in the earlier runs.

## Fairness check

The model does not see gender or deprivation, but who it flags still differs by group:

- **Gender.** 31% of women and 27% of men are flagged High risk, yet women were less likely to fail or withdraw (38% vs 42%). The extra false alarms come mainly from module BBB.
  - 40% of the women in the test run take BBB.
  - BBB's at-risk rate dropped in October 2014, so the model over-flags it.
  - BBB is also the module where the model works least well (AUC 0.60).
- **Deprivation.** The model under-reaches students from the most deprived areas. 32% of them are flagged, but 48% failed or withdrew. For the least deprived, 26% are flagged and 34% failed or withdrew.

A flag should be a prompt to check in, not a verdict. A real deployment would need per-module recalibration each term and a regular check like this one.

![How early can we tell](p3_how_early.png)
![Days online](p3_active_days.png)
![Assignments](p3_first_assignment.png)
![Model vs rule](p3_model_vs_rule.png)
![What moves the score](p3_weights.png)
![Risk bands](p3_risk_bands.png)
![Fairness](p3_fairness.png)

## Repository

All files sit at the top level of this repository: scripts (`features.py`, `train.py`, `how_early.py`, `figures.py`, `build_app.py`), the modelling table (`features_week4.csv.gz`, 27,553 rows), results (`metrics.json`, `how_early.json`), charts (`p3_*.png`) and the live checker (`student-early-warning-app.html`, built from `template.html` and `model.json`).

The scripts expect the original layout (`src/`, `data/`, `reports/`, `app/`). To re-run them, place the files in those folders and download the OULAD zip from https://archive.ics.uci.edu/dataset/349, unzipping the 7 CSVs into `data/raw/`. The raw activity file (454 MB) is too large for GitHub, so only the derived week-4 table is committed.

## Data and licence

Kuzilek, J., Hlosta, M. and Zdrahal, Z. (2017) *Open University Learning Analytics dataset*. Scientific Data 4, 170171. Released under CC BY 4.0. The data is anonymised, and days are counted from each module's start.
# Student Early-Warning Model

Which students are likely to fail or withdraw, using only what a tutor can see by the end of week 4?

Built on the **Open University Learning Analytics Dataset (OULAD)**: real, anonymised records for 32,593 module enrolments across 7 modules and 4 course runs (2013–2014), including 10.6 million records of online learning activity.

**Live checker:** [student-early-warning-app.html](https://learningstudent2021.github.io/MY-PORTFOLIO-26/student-early-warning-app.html) · **Case study:** [student-early-warning.html](https://learningstudent2021.github.io/MY-PORTFOLIO-26/student-early-warning.html)

![Early-warning checker](reports/figures/p3_app_screenshot.png)

## Key findings

- **27,553 students were still enrolled at the end of week 4, and 44% of them went on to fail or withdraw.**
- **How often a student logs in matters more than how much they click.** Students online on 0 of the first 28 days failed or withdrew 81% of the time, against 22% for those online on 21 or more. Once days online is known, total clicks add nothing.
- **A missing assignment is the strongest single warning sign:** 86% of the 3,139 students who missed one due by day 28 failed or withdrew.
- **The model beats a simple rule of thumb.** Each course run was predicted by a model trained only on earlier runs. When the model and the rule ("inactive 7+ days or missed work") flag the same number of students, the model's flags are right more often in all three runs: 73% vs 63%, 81% vs 71% and 67% vs 64%.
- **The trade-off is between earlier and more accurate.** AUC is 0.71 before the module starts, 0.72 at week 4, 0.80 at week 10 and 0.87 at week 20. Week 4 is the check-in point because it still leaves most of the course to act.

## Approach

1. **One row per student, using only what is known by day 28.** Students who had already left by day 28 are excluded, since they are past the point of early warning. Activity, assignments and marks are counted up to day 27 only.
2. **Eight inputs a tutor can actually see**, plus the module:
   - days online in weeks 1–4
   - days since last online
   - activity before the start
   - assignments due but not handed in
   - average mark so far
   - highest qualification on entry
   - previous attempts at the module
   - total study load
3. **No gender, age, disability, region or deprivation data in the model.** Adding them improved AUC by only 0.003. They are used only afterwards, to check who the model flags.
4. **Tested like it would be used.** The model was trained on the 2013B, 2013J and 2014B runs and tested on the latest run, 2014J (9,219 students). A rolling check repeats this for each earlier run, training only on the runs before it.
5. **Models compared:** logistic regression, random forest and gradient boosting.
   - Across the three test runs they score within about 0.03 AUC of each other, and no model is consistently best.
   - Logistic regression was chosen because each score breaks down into reasons a tutor can act on.

## Results (latest run, October 2014)

| Model | ROC-AUC | Flags right, riskiest 20% | At-risk students caught, riskiest 20% |
|---|---|---|---|
| Logistic regression (chosen) | 0.72 | 66% | 32% |
| Random forest | 0.75 | 74% | 36% |
| Gradient boosting | 0.72 | 67% | 33% |

| Risk band | Share of students | Went on to fail or withdraw |
|---|---|---|
| Low (under 35%) | 47% | 23% |
| Medium (35–60%) | 24% | 45% |
| High (60%+) | 29% | 66% |

The October 2014 run is the hardest of the three. Its at-risk rate fell to 41% from 46% across the training runs, and the random forest's lead there does not hold in the earlier runs.

## Fairness check

The model does not see gender or deprivation, but who it flags still differs by group:

- **Gender.** 31% of women and 27% of men are flagged High risk, yet women were less likely to fail or withdraw (38% vs 42%). The extra false alarms come mainly from module BBB.
  - 40% of the women in the test run take BBB.
  - BBB's at-risk rate dropped in October 2014, so the model over-flags it.
  - BBB is also the module where the model works least well (AUC 0.60).
- **Deprivation.** The model under-reaches students from the most deprived areas. 32% of them are flagged, but 48% failed or withdrew. For the least deprived, 26% are flagged and 34% failed or withdrew.

A flag should be a prompt to check in, not a verdict. A real deployment would need per-module recalibration each term and a regular check like this one.

![How early can we tell](reports/figures/p3_how_early.png)
![Days online](reports/figures/p3_active_days.png)
![Assignments](reports/figures/p3_first_assignment.png)
![Model vs rule](reports/figures/p3_model_vs_rule.png)
![What moves the score](reports/figures/p3_weights.png)
![Risk bands](reports/figures/p3_risk_bands.png)
![Fairness](reports/figures/p3_fairness.png)

## Repository

```
src/features.py     week-4 feature table from the raw OULAD files (any cut-off day)
src/train.py        models, rolling test, risk bands, fairness check, export for the app
src/how_early.py    prediction quality at different weeks
src/figures.py      charts
src/build_app.py    builds the in-browser app from app/template.html and app/model.json
data/features_week4.csv.gz   the modelling table (27,553 rows, gzipped CSV)
reports/            metrics.json, how_early.json, figures/
app/                the live checker (plain HTML and JavaScript, no server)
```

## Reproduce

```
pip install -r requirements.txt
# download the OULAD zip from https://archive.ics.uci.edu/dataset/349 and unzip the 7 CSVs into data/raw/
python src/features.py
python src/train.py
python src/how_early.py
python src/figures.py
python src/build_app.py
```

The raw activity file (454 MB) is too large for GitHub, so only the derived week-4 table is committed (gzipped; pandas reads it directly).

## Data and licence

Kuzilek, J., Hlosta, M. and Zdrahal, Z. (2017) *Open University Learning Analytics dataset*. Scientific Data 4, 170171. Released under CC BY 4.0. The data is anonymised, and days are counted from each module's start.
