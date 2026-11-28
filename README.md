# Project 05: Is It Turbocharged? Logistic Regression

This project uses logistic regression (binary classification) to detect turbocharged engines from vehicle specifications and fuel economy, and turns the coefficients into easy-to-read odds ratios. This is **Project 5 of 15** in my Machine Learning portfolio, which uses one dataset throughout.

![ROC curve](results/figures/chart4_roc_curve.png)

## 1. Project Overview

| | |
|---|---|
| **Question** | Can specs and mileage tell us whether an engine is turbocharged? |
| **Target** | `is_turbo` = 1 if `tCharger` is "T", otherwise 0 |
| **Models** | DummyClassifier (baseline) and LogisticRegression (StandardScaler + one-hot encoding in a Pipeline) |
| **Metrics** | Accuracy, precision, recall, F1, ROC-AUC, PR-AUC; confusion matrix, ROC and PR curves; odds ratios |
| **Tools** | Python, pandas, NumPy, Matplotlib, scikit-learn, Jupyter Notebook |
| **Notebook** | [`notebooks/05_logistic_regression_turbo_detection.ipynb`](notebooks/05_logistic_regression_turbo_detection.ipynb) |

## 2. Dataset

- **Source:** U.S. EPA and U.S. DOE, [FuelEconomy.gov](https://www.fueleconomy.gov/feg/download.shtml)
- **File:** `vehicles.csv.zip`, downloaded on 28 Nov 2026 (50,744 rows x 84 columns)
- **Used here:** 26,582 conventional gasoline and diesel vehicles (`atvType` empty or "Diesel"), model years 2000-2026. 2027 is excluded because it is incomplete.
- **Class balance:** **33.9% turbo** (9,001 vehicles), 66.1% not turbo.
- **Features:** `displ`, `cylinders`, `year`, `comb08`, `city08`, `highway08`, `drive_group` (FWD / RWD / AWD-4WD), `vehicle_type` (5 groups from `VClass`), `make_group` (top 20 makes + "Other"), `fuelType1`
- **License:** public domain (U.S. government data). This project is not endorsed by EPA or DOE.

The full dataset is not stored in this repository. Download it with `python src/download_data.py`. A 500-row sample is included in `data/sample/`. See [`data/README.md`](data/README.md).

## 3. Key Concepts (in simple words)

| Concept | What it means |
|---|---|
| **Binary classification** | Predicting one of two classes: turbo (1) or not turbo (0). |
| **Logistic regression** | Computes a linear score `z = b0 + b1·displ + b2·cylinders + ...` and turns it into a probability with the sigmoid function. |
| **Odds and log-odds** | Odds = P(turbo) / P(not turbo); a 75% chance means odds of 3 ("3 to 1"). The score `z` is the logarithm of the odds. |
| **Sigmoid** | `P = 1 / (1 + e^(−z))`: an S-shaped curve that maps any score to a probability between 0 and 1 (z = 0 -> 0.5). |
| **Threshold** | The probability above which we say "turbo" (default 0.5). Lower threshold -> more turbos found, but more false alarms. |
| **Odds ratio** | `e^coefficient`: how many times the odds are multiplied when a feature goes up by one unit. OR > 1 = more likely turbo, OR < 1 = less likely. |
| **Class imbalance** | One class is more common than the other. Then accuracy alone can be misleading. |
| **Precision / Recall / F1** | Precision: of the predicted turbos, how many are real? Recall: of the real turbos, how many did we find? F1: their balance. |
| **ROC-AUC** | How well the model ranks turbos above non-turbos over all thresholds (0.5 = random, 1 = perfect). |
| **PR-AUC** | Average precision over all recall levels. A random model scores the turbo share. |
| **Group split** | `GroupShuffleSplit` on `baseModel` (80/20, `random_state=42`): no car model appears in both training and test. |

## 4. Steps

1. **Load** and **clean** the data: replace `""` and `-1` with `NaN`.
2. **Filter** to conventional gasoline and diesel vehicles, 2000-2026.
3. **Remove leakage columns** (see the table below).
4. **Create the target** `is_turbo` and check the class balance.
5. **Create the features** (drive groups, vehicle types, top 20 makes).
6. **Split** by `baseModel`: 20,568 training rows (35.0% turbo) and 6,014 test rows (29.8% turbo).
7. **Train** a DummyClassifier and a LogisticRegression Pipeline (median imputation + StandardScaler for numbers; most-frequent imputation + one-hot encoding with reference categories for text; `max_iter=5000`).
8. **Choose the best-F1 threshold** on the training data (0.435) and compare it with 0.5.
9. **Evaluate** on the test set: metrics table, confusion matrices, ROC curve, PR curve.
10. **Interpret** the coefficients as odds ratios.

## 5. Leakage Control

| Excluded column | Why it leaks |
|---|---|
| `eng_dscr` | free-text engine notes; turbo engines are often marked **"TRBO"** or "TURBO" |
| `sCharger` | the "sister" column of `tCharger` (both describe forced air induction and are recorded together). We want to know whether the *other* specs reveal a turbo. |
| `model` | model names often contain "Turbo", "TFSI" or "EcoBoost"; with "Turbo" in the name, the vehicle is turbocharged 82% of the time |

## 6. Results

### Class balance

![Turbo share by year](results/figures/chart2_turbo_share_by_year.png)

The share of turbo vehicles rose from about 9% in 2000 to about 68% in 2026.

### Metrics (test set: 6,014 vehicles of unseen car models)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Dummy (always "not turbo") | 0.702 | 0.000 | 0.000 | 0.000 | 0.500 | 0.298 |
| Logistic, threshold 0.5 | 0.867 | 0.785 | 0.763 | 0.774 | 0.940 | 0.883 |
| **Logistic, threshold 0.44 (best F1)** | **0.869** | 0.768 | **0.803** | **0.785** | 0.940 | 0.883 |

![Confusion matrices](results/figures/chart3_confusion_matrices.png)

- The Dummy is 70% accurate but **never finds a turbo**.
- Lowering the threshold from 0.5 to 0.44 finds **72 more turbos** (1,368 -> 1,440) for **60 more false alarms** (375 -> 435).

![Precision-Recall curve](results/figures/chart5_precision_recall_curve.png)

### Odds ratios

![Odds ratios](results/figures/chart6_odds_ratios.png)

| Feature (all other inputs kept the same) | Odds ratio | In simple words |
|---|---|---|
| `displ` +1 litre | × 0.03 | a 1-litre bigger engine has about 97% lower odds of being turbo |
| `cylinders` +1 | × 2.88 | one more cylinder (same engine size) almost triples the odds |
| `year` +1 | × 1.36 | +36% odds per model year (about × 21 over 10 years) |
| Diesel (vs regular gasoline) | × 1,563 | 98.7% of diesels are turbo |
| Premium gasoline (vs regular) | × 7.6 | turbo engines often need premium fuel |
| Volvo / Mercedes-Benz / VW / Ford (vs "Other" makes) | × 7.4 / 6.0 / 4.3 / 4.3 | makes that use turbos often |
| Mitsubishi / Jeep / Dodge, Toyota (vs "Other" makes) | × 0.19 / 0.24 / 0.28 | makes that use turbos less often |

`displ` and `cylinders` together show the **"downsizing" signature**: a small engine for its number of cylinders points to a turbo. The three MPG features are strongly correlated with each other (multicollinearity), so their individual odds ratios (× 0.83, × 0.76, × 1.09) should not be over-interpreted.

The sigmoid function used by the model:

![Sigmoid](results/figures/chart1_sigmoid.png)

## 7. Key Findings

1. **Specs and mileage reveal turbo engines well:** ROC-AUC 0.940, PR-AUC 0.883, accuracy 0.87.
2. **Accuracy alone is misleading:** the Dummy is 70% accurate but has 0% recall.
3. **The threshold is a choice:** 0.44 instead of 0.5 raises recall from 0.763 to 0.803 and F1 from 0.774 to 0.785.
4. **The odds ratios match the engineering:** small engines for their cylinder count, newer years, diesel and premium fuel, and certain makes point to a turbo.

## 8. Conclusion

- Logistic regression detected turbocharged engines with ROC-AUC 0.94, without the text columns that give the answer away.
- Its odds ratios explain *why*, in plain numbers.
- **Limitations:**
  - the MPG features are highly correlated, so their individual odds ratios are unreliable;
  - the turbo share differs by about 5 points between training and test because of the group split;
  - the threshold was tuned on the training data, not on a separate validation set;
  - the results come from one train/test split.
- **Next:** Project 06, K-Nearest Neighbors for drivetrain classification.

## 9. How to Run

### Option A: VS Code (on your computer)

```bash
git clone https://github.com/ehsanaiverse/ml-project-05-logistic-regression-turbo-detection.git
cd ml-project-05-logistic-regression-turbo-detection
python -m venv .venv
.venv\Scripts\activate            # on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py
```

Then open `notebooks/05_logistic_regression_turbo_detection.ipynb` in VS Code (with the Python and Jupyter extensions installed), select the `.venv` kernel, and click **Run All**.

### Option B: Google Colab

1. In Colab, choose **File -> Open notebook -> GitHub** and open `notebooks/05_logistic_regression_turbo_detection.ipynb` from this repository.
2. Insert a new code cell at the very top, paste the following, and run it:

```
!git clone https://github.com/ehsanaiverse/ml-project-05-logistic-regression-turbo-detection.git
%cd ml-project-05-logistic-regression-turbo-detection
!python src/download_data.py
%cd notebooks
```

3. Choose **Runtime -> Run all**. No GPU is needed.

**Quick test without downloading:** set `USE_SAMPLE = True` in Step 2 of the notebook to use the 500-row sample. The results will be rough, because the sample is small.

## Repository Structure

```
ml-project-05-logistic-regression-turbo-detection/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 05_logistic_regression_turbo_detection.ipynb
├── src/
│   └── download_data.py
├── data/
│   ├── README.md
│   ├── raw/                         # full dataset goes here (not uploaded to GitHub)
│   └── sample/
│       └── vehicles_sample_500.csv
└── results/
    └── figures/                     # the 6 charts
```

## Attribution

Data: U.S. EPA / U.S. DOE, FuelEconomy.gov (public domain).
Author: Ehsan Ullah, BS Artificial Intelligence, Machine Learning course project, 2026.
