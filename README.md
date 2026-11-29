# F6 KAGGLE-HAIRSKIN360: Do hair-loss rules from a generated dataset hold for real people?

Group project, LTAT.02.002 Introduction to Data Science, University of Tartu, 2026.

**Authors:** Jüri Pruulmann, Maksym Shchotkin, Laur Mait Lehepuu

## Motivation and goal

Our main dataset, HairSkin360 (Kaggle), does not say where its data comes from. Its hair-loss classes are cut from one score, so the data is very likely generated.

Our goal:
- predict the risk of hair loss (yes / no) and the hair health score (0–100);
- test if the same rules work for real people, on a public survey (Mendeley) and on our own survey.

The full description with all results is in [readme-full.md](readme-full.md).

## Files

| file | what it is |
|---|---|
| `datasets/hair_health_dataset_360.csv` | HairSkin360 from Kaggle, 2,000 people |
| `datasets/hairfall_survey_anonymised.csv` | hair fall survey from Mendeley Data, 716 people in Bangladesh |
| `notebooks/merge_hair_datasets.ipynb` | makes `hair_merged.csv`: HairSkin360 + our own survey (49 people) in one table |
| `notebooks/Predict_baldness_in_your_spouse.ipynb` | model 1: risk of hair loss with 8 common features. Tests the model on the Mendeley survey. |
| `notebooks/Predict_baldness_v3_all_questions.ipynb` | model 1, final version: all 31 questions, tests on both real surveys (coming soon) |
| `notebooks/hair360_baseline.ipynb` | model 2, baseline: hair health score with a neural network |
| `notebooks/Hair360_model.ipynb` | model 2, final version |
| `docs/survey/index.html` | our survey and risk check, online at <https://jyrip.github.io/sleepyheads/survey/> |

## How to repeat the analysis

1. Clone the repository and install the packages (Python 3.10 or newer):
   ```bash
   git clone https://github.com/jyrip/sleepyheads.git
   cd sleepyheads
   pip install pandas numpy scipy scikit-learn matplotlib jupyter
   ```
2. Copy the CSV files to the places the notebooks expect:
   ```bash
   cp datasets/*.csv notebooks/
   mkdir -p notebooks/Datasets && cp datasets/*.csv notebooks/Datasets/
   ```
3. Open a notebook in `notebooks/` and run all cells from top to bottom (in Colab: **Runtime > Run all**).

Our own survey answers are health data, so they are not in this repository. Without them, use `hair_health_dataset_360.csv` where a notebook reads `hair_merged.csv`. The notebooks already have this line as a comment. Your numbers will differ a little, and the test on our own survey cannot be repeated.
