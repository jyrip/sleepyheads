# F6 KAGGLE-HAIRSKIN360: Do hair-loss rules from a generated dataset hold for real people?

Group project for the course LTAT.02.002 Introduction to Data Science, University of Tartu, autumn 2026.

**Authors:** Jüri Pruulmann, Maksym Shchotkin, Laur Mait Lehepuu

## Motivation

Hair loss affects most people at some point in their life. Many online "risk calculators" exist, but they use data of unknown origin.

Our main dataset, HairSkin360 from Kaggle, has the same problem. It has no description of where the data comes from. We found that its hair-loss classes are cut from one score at 35, 55 and 75. A simple rule reproduces all 2,000 labels. So the data is very likely generated.

We wanted to know if the rules in this generated data also work for real people.

## Goal

1. Predict the risk of hair loss (yes / no) and find which questions matter (model 1).
2. Predict the hair health score from 0 to 100 (model 2).
3. Check if the same factors predict hair loss in real survey answers.
4. Find the shortest questionnaire that still predicts hair loss well.
5. Collect our own survey answers in Estonia and give people a risk estimate.

## Data

| dataset | rows | origin | target |
|---|---|---|---|
| HairSkin360 (Kaggle) | 2,000 × 38 | very likely generated | `hair_loss_class` (4 classes), `hair_health_score` (13–100) |
| Hair fall survey (Mendeley Data) | 716 × 14 | real Google Forms survey, students in Bangladesh | "hair fall problem" yes / no |
| Our own survey (Estonia, Nov 2026) | 49 completed answers | real, our web survey in English and Estonian | hair loss level, hair fall problem |

- `hair_merged.csv` = HairSkin360 + our own survey, mapped to the HairSkin360 columns. The column `source` shows where each row comes from (`hair_health_360` or `latest_survey`).
- Our survey collects health data. We do not publish it. The answers stay in a private Google Sheet and a private Google Drive folder. Only the three authors have access. We delete the data after the project ends (January 2027).

## Results in short

We built two models. They answer two different questions, so their numbers are not comparable.

| | model 1: hair loss risk | model 2: hair health score |
|---|---|---|
| question | "How likely is it that my hair starts to fall out?" | "How healthy is my hair, on a scale from 0 to 100?" |
| target | hair loss yes / no | `hair_health_score` |
| type | classification | regression |
| method | logistic regression | neural network (MLPRegressor) |
| main measure | ROC AUC (higher is better) | MAE in score points (lower is better) |
| rows used | 2,049 (HairSkin360 + our survey) | 2,000 (HairSkin360 only, our survey has no score) |

### Model 1: hair loss risk

Target: hair loss yes / no (`Mild`, `Moderate` or `Severe` against `No_Hair_Loss`). All numbers come from 5-fold cross-validation, repeated 3 times.

| model | ROC AUC | accuracy | Brier score |
|---|---|---|---|
| Baseline: majority class (everyone has hair loss) | 0.50 | 0.63 | 0.233 |
| Logistic regression, 8 common features | 0.83 | 0.76 | 0.164 |
| **Logistic regression, all 31 questions** | **0.90** | **0.83** | **0.121** |
| Gradient boosting, all 31 questions | 0.89 | 0.82 | 0.129 |
| Random forest, all 31 questions | 0.87 | 0.81 | 0.152 |

- Family history is the strongest factor in both datasets.
- 5 questions are enough to beat the 8-feature model: family history, medical condition, age, medication and recent weight loss (AUC 0.84).
- After about 13 questions, more questions add almost nothing.

**Test on real people.** For each test, the models learn only from HairSkin360 and never see the test people.

| test set | people | with hair loss | AUC, 8 features | AUC, 31 questions |
|---|---|---|---|---|
| Mendeley survey (Bangladesh) | 715 | 67% | 0.86 | 0.87 |
| Our own survey (Estonia) | 49 | 55% | 0.60 (95% interval 0.43–0.77) | 0.53 (95% interval 0.36–0.69) |

- On the Mendeley survey both models rank real people well. The 31-question model is slightly better, even though Mendeley answers only 12 of its questions.
- On Mendeley the 31-question model predicts too high percentages: 87.5% on average, but the real rate is 67.4%. Its Brier score is 0.185. The 8-feature model gets 0.141.
- On our own survey both models are close to random guessing. Both 95% intervals include 0.5. With 49 people we cannot show that the models work there.
- So the rules of the generated data hold for one real survey, but not clearly for the other. The answer to our title question is "partly".

### Model 2: hair health score

Target: `hair_health_score` (13–100). Split: 80% training, 10% validation, 10% test (`random_state=42`). The numbers are on the validation set (200 people).

| model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline: MLP, 20 features, (64, 32) neurons | 8.44 | 10.27 | 0.57 |
| **Tuned MLP, all features, early stopping** | **5.28** | **6.57** | **0.79** |

- The tuned model misses the real score by 5.3 points on average.
- It explains 79% of the spread in the score.
- We also tried random forest, linear regression, gradient boosting and ridge regression. The MLP was the best.
- The tuned MLP uses all columns except `hair_loss_class`, because that class is cut from the score.
- It stops training when the validation score does not improve for 40 iterations (`early_stopping=True`, `n_iter_no_change=40`).

**Limits**
- 2,000 of the 2,049 rows in `hair_merged.csv` are generated. The model may learn the rules of the generator, not real behaviour.
- The Mendeley survey asks only 12 yes/no questions. To test the 31-question model, we translate them to its scales, for example "too much stress: Yes" to `stress_level` High. The other questions stay empty. This translation is our own choice.
- Our own survey has only 49 people, mostly young. Its AUC can change a lot with more answers.
- Model 2 has no test on real people at all. Neither real survey asks for a hair health score.
- Model 2 uses `age_of_onset_years` and `treatment_history` as inputs. Both are known only after hair loss starts. So its R² of 0.79 may be too high for a person who has no hair loss yet.
- Model 2 is measured on one split of 200 people. Another split can give a different number.
- All survey answers are self-reported. Our results are not medical advice.

## What is in which file

### This repository

| file | what it is |
|---|---|
| `README.md` | this file |
| `docs/survey/index.html` | our survey and risk check in English and Estonian. GitHub Pages serves it at <https://jyrip.github.io/sleepyheads/survey/> |
| `hair_health_dataset_360.csv` | the HairSkin360 dataset from Kaggle (2,000 rows) |
| `LICENSE` | the licence of this repository |

### Notebooks (Google Colab)

| notebook | what it does |
|---|---|
| `Predict_baldness_in_your_spouse.ipynb` | Analysis 1, first version. Maps HairSkin360 and the Mendeley survey to 8 common features. Trains logistic regression and random forest on HairSkin360. Tests them on the Mendeley survey. Plots factor effects, ROC curves, calibration and the link to `hair_health_score`. |
| `Predict_baldness_v3_all_questions.ipynb` | Analysis 1, final version. Part 1 is the 8-feature model on `hair_merged.csv`. Part 2 uses all 31 questions, compares 4 models with cross-validation, ranks the questions and finds the shortest questionnaire (forward selection). Plot 9 compares the ROC curves of the old and the new model. Plot 10 tests both models on the Mendeley survey. Plot 11 tests both models on our own survey. |
| `hair360_baseline.ipynb` | Model 2, baseline. Predicts `hair_health_score` with an MLPRegressor on 20 columns of HairSkin360. |
| `Hair360_model.ipynb` | Model 2, final version. Predicts `hair_health_score` with a tuned MLPRegressor on all columns of `hair_merged.csv` except `hair_loss_class`. Split: 80% training, 10% validation, 10% test. Plots the predicted score against the real score on the test set. |

### Survey back end (Google Apps Script, not in this repository)

| file | what it does |
|---|---|
| `apps_script.gs` | receives each survey answer and writes it to the Google Sheet (`events`, `submissions`, `respondents`, `contacts`) |
| `export.gs` | once a day exports the finished answers as CSV to Google Drive, only when there is new data |

## How to repeat the analysis

You can repeat the analysis with the two public datasets. Our own survey answers are not public, so your numbers will differ a little from the tables above. You cannot repeat the test on our own survey (Plot 11). Skip that cell.

### 1. Install the tools

You need Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy scipy scikit-learn matplotlib jupyter gdown
```

You can also open the notebooks in Google Colab. Colab already has these packages.

### 2. Get the data

1. Download HairSkin360 from Kaggle: <https://www.kaggle.com/datasets/krishnayadav456wrsty/hairskin360>. The file is `hair_health_dataset_360.csv`. A copy is also in this repository.
2. Download the hair fall survey from Mendeley Data (Daffodil International University, 2024, CC BY 4.0). Save it as `hairfall_survey_anonymised.csv`. The notebook expects 13 columns in this order: timestamp, age, gender, hair fall, family history, chronic illness, late nights, sleep disturbance, water quality, chemicals, anemia, stress, food habit.
3. Put both files in a folder `Datasets/` next to the notebook.

### 3. Run model 1

1. Open `Predict_baldness_v3_all_questions.ipynb`.
2. In the first cell, change `if True:` to `if False:`. This cell downloads our private Drive folder, and you have no access to it.
3. In the second cell, read HairSkin360 instead of the merged file:
   ```python
   # hs = pd.read_csv('Datasets/hair_merged.csv')
   hs = pd.read_csv('Datasets/hair_health_dataset_360.csv')
   ```
4. Run all cells from top to bottom (in Colab: **Runtime > Run all**). The forward-selection cell takes 1–2 minutes.

The notebook uses fixed random seeds (`random_state=42` for the 70/30 split, `random_state=0` for cross-validation). So the same data gives the same numbers.

### 4. Run model 2

1. Open `Hair360_model.ipynb`. It reads the CSV file from the same folder as the notebook, not from `Datasets/`.
2. In the second cell, read HairSkin360 instead of the merged file:
   ```python
   df = pd.read_csv('hair_health_dataset_360.csv')
   # df = pd.read_csv('hair_merged.csv')
   ```
   The notebook drops the survey rows anyway, because they have no score. The original file still has a few typos and the columns `scalp_oiliness` and `scalp_dryness`, which we removed when we merged the data. So your numbers can differ a little.
3. Run all cells from top to bottom.

The split and the MLP use `random_state=42`. Small differences can still come from a different scikit-learn version.

### 5. Optional: run the survey yourself

1. Create a Google Sheet. Paste `apps_script.gs` into **Extensions > Apps Script**.
2. Deploy the script as a web app. Choose "Execute as: Me" and "Who has access: Anyone".
3. Paste the web app URL into `const SAVE_URL` in `docs/survey/index.html`.
4. Publish the page with GitHub Pages (branch `main`, folder `/docs`).
5. Optional: add `export.gs` to the same Apps Script project. Run `setupExportTrigger` once to start the daily CSV export.

## References

1. Yadu K. HairSkin360. Kaggle, 2026. <https://www.kaggle.com/datasets/krishnayadav456wrsty/hairskin360>
2. Hair fall problem survey. Mendeley Data, Daffodil International University, 2024. CC BY 4.0.
3. scikit-learn: Pedregosa F. et al. Scikit-learn: Machine Learning in Python. JMLR 12, 2011.
