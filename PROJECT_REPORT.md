# Final Project Report: Binary Classification with Machine Learning
## Telecom Customer Churn Prediction

**Course:** Python & AI  
**Instructor:** Noura ABOUDI  
**Student:** Aya Saoudi *(Individual Project)*  
**Deliverable:** Written Technical Report (companion to `Telco_Customer_Churn_Binary_Classification.ipynb`)  
**Reproducibility Seed:** `RANDOM_STATE = 42`

---

## 1. Executive Summary

This project develops an end-to-end, leakage-free Machine Learning binary classification pipeline to predict **customer churn** in the telecommunications sector using the **IBM Telco Customer Churn** dataset (`7,043` observations, `19` usable input features, `1` binary target). Across five diverse algorithm families evaluated via 5-fold Stratified Cross-Validation, **Tuned XGBoost** achieved the highest cross-validation discrimination (**CV ROC-AUC = 0.8503 ± 0.0111**, **CV PR-AUC = 0.6723**). Evaluated once on the held-out unseen test set (`1,409` customers), the final pipeline reached **ROC-AUC = 0.8483** and **PR-AUC = 0.6615** (`80.91%` accuracy at threshold `0.50`). Applying a cross-validation-derived decision threshold (`0.305`) increased churn **Recall from 54.01% to 77.01%** and **F1-score from 0.6003 to 0.6358**, aligning predictions with retention economics where missing a churning customer is costlier than a targeted retention incentive. The final pipeline is serialized (`models/churn_pipeline.joblib` alongside `models/model_metadata.json`), verified with a self-contained prediction function (`predict_churn`) inside the notebook, and served via a simple Streamlit web app (`app.py`).

---

## 2. Stage 1 — Dataset Understanding

### 2.1 Dataset Source & Compliance
- **Dataset Name:** IBM Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)
- **Official Source URL:** `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
- **Local Copy:** `data/telco_customer_churn.csv`
- **Dimensions:** `7,043` rows × `21` columns (`1` identifier `customerID`, `19` input features, `1` target `Churn`).

| Criterion | Required | Project Dataset |
|---|---|---|
| Target variable | Clearly defined, two classes | `Churn` (`Yes` = 1, `No` = 0) |
| Size | ≥ 1,000 rows, ≥ 5 input features | `7,043` rows, `19` input features |
| Complexity | Mix of numerical and categorical features | `3` continuous numerical + `16` categorical features |
| Integrity | No target leakage; IDs not predictive | `customerID` dropped before modeling; zero target-leaking features |

### 2.2 Problem Formulation & Real-World Meaning of Classes
Predicting customer churn allows telecom retention teams to proactively intervene before a subscriber cancels:
- **Positive Class (`Churn = Yes`, encoded `1`):** The customer terminated their subscription in the observed month (`1,869` customers, `26.54%`). *False Negatives* represent missed churners and direct loss of recurring revenue.
- **Negative Class (`Churn = No`, encoded `0`):** The customer remained active (`5,174` customers, `73.46%`). *False Positives* represent loyal customers flagged for retention outreach (lower cost than losing a subscriber).

---

## 3. Stage 2 — Exploratory Data Analysis (EDA)

### 3.1 Data Quality Audit
- **Hidden Missing Values (`TotalCharges`):** Standard `.isna()` reported `0` nulls, yet `TotalCharges` was typed as string (`str`) due to **11 blank whitespace (`" "`) entries**. Inspection revealed that **all 11 rows had `tenure == 0` and `Churn == "No"`** (newly onboarded customers before their first bill).
- **Binary Indicator Typing (`SeniorCitizen`):** Stored as `0`/`1` integers; semantically a binary categorical variable (`No` / `Yes`).
- **Duplicate Check:** `0` exact row duplicates; all `7,043` `customerID` values are unique. Removing `customerID` revealed `22` rows with identical feature/target profiles — all corresponding to distinct first-month (`tenure == 1`) customers choosing identical basic single-service plans. **Decision:** Retain all `7,043` rows because they are genuinely distinct customers.

### 3.2 Class Balance & Feature Distributions
- **Class Imbalance:** `73.46%` `No` (`5,174`) vs. `26.54%` `Yes` (`1,869`) — an imbalance ratio of `2.77 : 1`. Accuracy alone is insufficient because a trivial majority classifier scores `73.46%` with `0%` churn recall.
- **Numerical Features & Outliers (1.5 × IQR rule):**
  - `tenure`: Mean `32.37` months (min `0`, max `72`), `0` IQR outliers, bimodal distribution with heavy churn concentrated in low-tenure months.
  - `MonthlyCharges`: Mean `$64.76` (min `$18.25`, max `$118.75`), `0` IQR outliers; churners cluster in higher monthly charge bands (`$70–$105`).
  - `TotalCharges`: Mean `$2,283.30` (min `$18.80`, max `$8,684.80`), `0` IQR outliers, right-skewed (`skew = 0.962`); strongly correlated with `tenure` (`r ≈ 0.83`) and `MonthlyCharges` (`r ≈ 0.65`).
- **Categorical Drivers (Cramér's V & Group Churn Rates):**
  - Strongest risk factors: `Contract = Month-to-month` (`~42.7%` churn vs `~2.8%` for `Two year`), `InternetService = Fiber optic` (`~41.9%`), `PaymentMethod = Electronic check` (`~45.3%`), and absence of `OnlineSecurity` / `TechSupport`.
  - Weakest univariate features: `gender` and `PhoneService` (`Cramér's V ≈ 0.00`).

---

## 4. Stage 3 — Data Preparation & Preprocessing

### 4.1 Leakage-Free Split Protocol
1. Drop `customerID` immediately.
2. Apply strictly deterministic row-wise type conversions (`TotalCharges` to numeric float with `errors='coerce'`; `SeniorCitizen` `{0: 'No', 1: 'Yes'}`; `Churn` `{'No': 0, 'Yes': 1}`).
3. **Stratified Train/Test Split (`80% / 20%`, `random_state=42`)** *before* any imputation, scaling, encoding, feature selection, or resampling:
   - `X_train`: `5,634` rows (`26.54%` positive; `8` missing `TotalCharges`)
   - `X_test`: `1,409` rows (`26.54%` positive; `3` missing `TotalCharges`) — locked away until Stage 6.

### 4.2 `ColumnTransformer` Preprocessing Pipeline
- **Numerical (`tenure`, `MonthlyCharges`, `TotalCharges`):** `SimpleImputer(strategy="median")` → `StandardScaler()`
- **Categorical (`16` features):** `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)`
- Transforms `19` raw features into `40` encoded features (fitted strictly on training folds).

### 4.3 Class Imbalance Handling Experiment (5-Fold Stratified CV on `X_train`)
Using `LogisticRegression` inside leakage-free pipelines:

| Strategy | CV ROC-AUC | CV PR-AUC | CV F1 | CV Precision | CV Recall | CV Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (Unweighted) | 0.8462 | 0.6615 | 0.5929 | 0.6533 | 0.5438 | 0.8023 |
| `class_weight="balanced"` | 0.8459 | 0.6600 | 0.6281 | 0.5167 | 0.8013 | 0.7483 |
| SMOTE (`ImbPipeline`) | 0.8449 | 0.6584 | 0.6320 | 0.5264 | 0.7913 | 0.7556 |

Ranking quality is nearly identical across all three strategies: **ROC-AUC** is `0.8462` (Baseline), `0.8459` (Balanced), and `0.8449` (SMOTE), while **PR-AUC** is `0.6615`, `0.6600`, and `0.6584`. Using `class_weight="balanced"` or `SMOTE` raises **Recall** from `0.5438` to `0.8013` and `0.7913` (and **F1** from `0.5929` to `0.6281` and `0.6320`), at the cost of lower **Precision** (`0.6533` → `0.5167` / `0.5264`). **Decision:** Keep the **unweighted model** so predicted probabilities stay faithful to the true base rate without synthetic SMOTE overhead, and raise **Recall** later by tuning the decision threshold in Stage 6.

---

## 5. Stage 4 — Feature Selection & Engineering (Training Set Only)

Using **Mutual Information (`mutual_info_classif` with `discrete_features` flagged for one-hot columns)** and **Random Forest impurity importance** computed strictly on `X_train`:
- Top ranked encoded predictors by Mutual Information: `Contract_Month-to-month` (`0.0926`), `tenure` (`0.0792`), `OnlineSecurity_No` (`0.0628`), `Contract_Two year` (`0.0605`), `TechSupport_No` (`0.0599`), `InternetService_Fiber optic` (`0.0493`), `MonthlyCharges` (`0.0483`), `PaymentMethod_Electronic check` (`0.0461`), and `TotalCharges` (`0.0399`).
- **Why Impurity-Based RF Importance Can Mislead:** Mean Decrease in Impurity favors continuous variables (`TotalCharges` `0.1659`, `MonthlyCharges` `0.1473`, `tenure` `0.1441`) because they offer many split thresholds, and can also assign non-trivial weight to noisy binary indicators (e.g., `gender_Male`) that show near-zero Mutual Information.
- **CV Validation (Pruning & Engineered Features):**
  - Feature pruning: Keeping all `19` features (`ROC-AUC = 0.8462`, `PR-AUC = 0.6615`) vs. L1 `SelectFromModel` (`ROC-AUC = 0.8447`) vs. dropping `gender` + `PhoneService` (`ROC-AUC = 0.8463`) confirmed no meaningful gain from pruning.
  - Domain feature engineering (`num_addons` and `avg_monthly_spend` inside `Pipeline`): Logistic Regression changed from `0.8462` to `0.8457` ROC-AUC (`PR-AUC`: `0.6615` → `0.6597`), and XGBoost changed from `0.8471` to `0.8475` ROC-AUC (`PR-AUC`: `0.6658` → `0.6650`, `F1`: `0.5931` → `0.5882`).
- **Decision:** Keep the simpler **19 original input features** (`40` encoded columns) with no extra engineered features.

---

## 6. Stage 5 — Model Training, Comparison & Hyperparameter Tuning

### 6.1 Baseline Comparison (5-Fold Stratified CV on `X_train`)

| Model | CV ROC-AUC (Mean ± Std) | CV PR-AUC | CV F1 | CV Precision | CV Recall | CV Accuracy | Fit Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **0.8471 ± 0.0099** | **0.6658** | 0.5931 | 0.6669 | 0.5344 | **0.8055** | 0.92 |
| Logistic Regression | 0.8462 ± 0.0126 | 0.6615 | 0.5929 | 0.6533 | 0.5438 | 0.8023 | 0.18 |
| Logistic Regression (Balanced) | 0.8459 ± 0.0124 | 0.6600 | **0.6281** | 0.5167 | **0.8013** | 0.7483 | 0.17 |
| HistGradientBoosting | 0.8377 ± 0.0071 | 0.6501 | 0.5649 | 0.6372 | 0.5077 | 0.7927 | 1.42 |
| Random Forest | 0.8220 ± 0.0114 | 0.6138 | 0.5356 | 0.6184 | 0.4729 | 0.7827 | 1.79 |
| SVM (RBF Kernel) | 0.7973 ± 0.0176 | 0.6371 | 0.5744 | **0.6779** | 0.4990 | 0.8039 | 10.62 |

### 6.2 Hyperparameter Tuning (`RandomizedSearchCV`, 5-Fold Stratified CV, `scoring="roc_auc"`)

| Tuned Model | CV ROC-AUC (Mean ± Std) | CV PR-AUC | CV F1 | CV Precision | CV Recall | CV Accuracy | Best Parameters |
|---|---:|---:|---:|---:|---:|---:|---|
| **Tuned XGBoost** | **0.8503 ± 0.0111** | **0.6723** | 0.5945 | 0.6706 | 0.5344 | **0.8067** | `n_estimators=250, max_depth=4, learning_rate=0.02, subsample=0.8, colsample_bytree=1.0, reg_lambda=5.0` |
| Tuned HistGradientBoosting | 0.8498 ± 0.0105 | 0.6690 | 0.5866 | 0.6710 | 0.5217 | 0.8051 | `learning_rate=0.05, max_iter=100, max_depth=4, min_samples_leaf=20, l2_regularization=5.0` |
| Tuned Random Forest | 0.8489 ± 0.0101 | 0.6653 | 0.5703 | **0.6750** | 0.4943 | 0.8023 | `n_estimators=350, max_depth=6, min_samples_leaf=10, max_features=0.3` |
| Tuned Logistic Regression | 0.8463 ± 0.0128 | 0.6607 | **0.5968** | 0.6557 | **0.5485** | 0.8037 | `C=10.0, l1_ratio=0.0` |

**Champion Model Selection:** The four tuned models are **practically tied** on 5-fold Stratified CV (`ROC-AUC` from `0.8463` to `0.8503`, within 1 std `~0.011`). **Tuned XGBoost** is picked for having the highest mean CV ROC-AUC (`0.8503`) and highest mean CV PR-AUC (`0.6723`).

---

## 7. Stage 6 — Evaluation & Interpretation on Unseen Test Set (`1,409` Customers)

### 7.1 Test-Set Benchmark (Default Threshold `0.50`)

| Model | Test ROC-AUC | Test PR-AUC | Test F1 | Test Precision | Test Recall | Test Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| **Tuned XGBoost (Champion)** | **0.8483** | **0.6615** | 0.6003 | 0.6756 | 0.5401 | **0.8091** |
| Tuned HistGradientBoosting | 0.8469 | 0.6557 | 0.5925 | **0.6770** | 0.5267 | 0.8077 |
| Tuned Random Forest | 0.8449 | 0.6594 | 0.5775 | 0.6690 | 0.5080 | 0.8027 |
| Tuned Logistic Regression | 0.8411 | 0.6281 | **0.6032** | 0.6552 | **0.5588** | 0.8048 |

### 7.2 Threshold Tuning, Calibration & Cost Analysis (Training Out-of-Fold CV Only)
- **Probability Calibration:** On out-of-fold training predictions, the calibration curve follows the diagonal closely with a **Brier score of `0.1332`**, showing reasonably calibrated probabilities that support threshold-based decision making.
- **F1-Optimal Threshold:** Optimizing F1-score over Out-of-Fold CV probabilities on `X_train` yielded **`0.305`** (OOF F1 = `0.6378`).
- **Cost-Based Threshold Analysis (Illustrative Assumptions):** Assuming a **retention offer cost of `$20`** per contacted customer (`TP + FP`), a **lost customer value of `$300`** per churner who leaves (`FN + unretained TP`), and an assumed retention success rate (`20%`, `30%` primary, or `50%`), searching thresholds from `0.01` to `0.75` on OOF training predictions yields:

| Assumed Success Rate | Cost-Optimal Threshold | Min Expected Cost (\$/cust) | Do-Nothing Cost (\$/cust) | Expected Savings (\$/cust) |
|---|---:|---:|---:|---:|
| `20%` | `0.385` | `\$74.82` | `\$79.61` | `\$4.79` |
| `30%` (Primary) | `0.215` | `\$68.44` | `\$79.61` | `\$11.17` |
| `50%` | `0.120` | `\$54.38` | `\$79.61` | `\$25.22` |

Applying the F1-optimal threshold (`0.305`) to `X_test` (`1,035` No, `374` Yes):

| Metric (`Tuned XGBoost`) | Default Threshold (`0.500`) | CV-Tuned Threshold (`0.305`) | Business Interpretation |
|---|---:|---:|---|
| **ROC-AUC** | 0.8483 | 0.8483 | Threshold-invariant ranking quality |
| **PR-AUC** | 0.6615 | 0.6615 | Strong minority-class precision-recall trade-off |
| **Churn Recall** | 0.5401 | **0.7701** | Catches **288 / 374** churners (+86 caught vs. 0.50) |
| **Churn Precision** | **0.6756** | 0.5414 | Expected trade-off when widening retention outreach |
| **Churn F1-Score** | 0.6003 | **0.6358** | Higher overall harmonic balance on minority class |
| **Accuracy** | **0.8091** | 0.7658 | Slight drop due to proactive false-positive outreach |

### 7.3 Error Analysis (at Threshold `0.305`)
- **True Positives (`288`):** Short tenure (`12.0` mo avg), `98.96%` Month-to-month contracts, `75.69%` Fiber optic (mean probability `0.5922`).
- **True Negatives (`791`):** Long tenure (`43.4` mo avg), only `26.55%` Month-to-month, `24.02%` Fiber optic (mean probability `0.0902`).
- **False Negatives (`86` missed churners):** Long average tenure (`31.4` mo), `51.16%` Month-to-month, `39.53%` Fiber optic — atypical churners whose profile resembled loyal customers.
- **False Positives (`244` false alarms):** Newer subscribers (`18.5` mo avg), `95.90%` Month-to-month, `70.08%` Fiber optic (mean probability `0.4882`) — genuinely high-risk profiles that happened not to churn in that month.

### 7.4 Top-K Budget Reach & Subgroup Check (Unseen Test Set, Reporting Only)
- **Top-K Retention Reach:** If the retention team only contacts the highest-risk customers ranked by the model (out of `1,409` test customers and `374` actual churners):

| Slice Contacted | Customers Contacted | Actual Churners Reached | % of All Churners Reached | Churn Rate in Slice | Lift vs Random |
|---|---:|---:|---:|---:|---:|
| **Top 10%** | `141` | `107` | **28.61%** | `75.89%` | `2.86×` |
| **Top 20%** | `282` | `193` | **51.60%** | `68.44%` | `2.58×` |
| **Top 30%** | `423` | `248` | **66.31%** | `58.63%` | `2.21×` |

  *Plain-English meaning:* Calling just the top `20%` highest-risk customers reaches over half (`51.60%`) of everyone who actually churns — more than `2.5×` better than calling customers at random.

- **Subgroup Check at Threshold `0.305`:**

| Attribute | Group | Group Size (`n`) | Actual Churners | Base Churn Rate | ROC-AUC | Recall (`@0.305`) | False Positive Rate (`@0.305`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `gender` | `Female` | `687` | `193` | `28.09%` | `0.8485` | `0.7409` | `0.2287` |
| `gender` | `Male` | `722` | `181` | `25.07%` | `0.8493` | `0.8011` | `0.2421` |
| `SeniorCitizen` | `No` | `1,187` | `276` | `23.25%` | `0.8498` | `0.7283` | `0.2053` |
| `SeniorCitizen` | `Yes` | `222` | `98` | `44.14%` | `0.7886` | `0.8878` | `0.4597` |

  *Plain-English meaning:* Across `gender`, `ROC-AUC` is similar (`0.8485` vs `0.8493`), while `Male` recall is slightly higher (`0.8011` vs `0.7409`). Across `SeniorCitizen`, senior customers (`n = 222`) have a much higher base churn rate (`44.14%` vs `23.25%`), lower `ROC-AUC` (`0.7886` vs `0.8498`), higher recall (`0.8878`), and a much higher false-positive rate (`0.4597` vs `0.2053`) at the same `0.305` cutoff. Close metrics across some groups do **not** mean the model is "fair" — fairness depends on error trade-offs, base-rate differences, and how interventions affect each group.

### 7.5 Permutation Importance & SHAP Explainability
- **Permutation Importance (Unseen Test Set):** Shuffling `Contract` (`0.0899`) causes the largest drop in test ROC-AUC, followed by `tenure` (`0.0494`), `MonthlyCharges` (`0.0086`), `InternetService` (`0.0075`), `OnlineSecurity` (`0.0061`), `TotalCharges` (`0.0043`), `TechSupport` (`0.0042`), and `PaymentMethod` (`0.0034`). Features at the bottom (`Dependents`, `gender`, `DeviceProtection`, `StreamingTV`, `Partner`) sit near `0.000`, confirming they add negligible predictive value.
- **SHAP Global & Local Explanations:** The global SHAP summary plot confirms that `Month-to-month` contracts, short `tenure`, `Fiber optic` internet, `Electronic check` payments, and missing `OnlineSecurity`/`TechSupport` push churn risk upward, while `Two year` contracts and long `tenure` push risk downward. A local SHAP waterfall plot explains an individual high-risk test customer (index `3380`, actual churn = `1`, predicted probability = `0.8907`). *(Note: XGBoost SHAP values are on the **log-odds** scale, and numeric values shown in the waterfall plot are **standardized** z-scores produced by `StandardScaler` inside the pipeline.)*

---

## 8. Stage 7 — Deployment

The end-to-end preprocessing + tuned XGBoost pipeline is persisted and verified:
- **Saved Pipeline:** `models/churn_pipeline.joblib` (`~418.9 KB`)
- **Saved Metadata & Threshold:** `models/model_metadata.json`
- **Self-Contained Inference Function (`predict_churn`):** Reloads the serialized pipeline, validates incoming schemas, normalizes `SeniorCitizen` (`replace({0: "No", 1: "Yes"})`), and returns churn probability, predicted label (`t = 0.305`), and risk tier (`Low`, `Medium`, `High`).
- **Interactive Streamlit App (`app.py`):** Loads the saved pipeline, sets `TotalCharges` to `NaN` when `tenure == 0`, displays a Plotly probability gauge with a marker at the current threshold (`0.305`), and plots a Plotly red/green horizontal bar chart of the top SHAP reasons.

**Sample Prediction Demo Verification (from reloaded `.joblib` pipeline, mixed `"Yes"`, `0`, `"No"`, `1` inputs):**
1. *High-Risk New Fiber Customer* (`Month-to-month`, `SeniorCitizen="Yes"`, `tenure=2`, `$98.50/mo`, `Electronic check`): **86.47% churn probability → `Churn (Yes)` (`High Risk`)**
2. *Mid-Tenure DSL Customer* (`One year`, `SeniorCitizen=0`, `tenure=22`, `$58.20/mo`): **5.18% churn probability → `Stay (No)` (`Low Risk`)**
3. *Loyal Two-Year Customer* (`Two year`, `SeniorCitizen="No"`, `tenure=64`, `$74.10/mo`): **1.88% churn probability → `Stay (No)` (`Low Risk`)**
4. *Brand-New Customer Edge Case* (`Month-to-month`, `SeniorCitizen=1`, `tenure=0`, `$45.00/mo`, `TotalCharges=" "`): **52.06% churn probability → `Churn (Yes)` (`Medium Risk`)**

---

## 9. Stage 8 — Conclusion, Limitations & Future Improvements

### Conclusion
The project delivers a fully reproducible, leakage-free binary classification workflow that identifies key churn drivers (`Contract`, `tenure`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`) and achieves `0.8483` ROC-AUC on unseen test customers. Tuning the operating threshold (`0.305`) strictly via out-of-fold CV predictions lifts churn detection recall to `77.01%`, providing strong practical value for proactive customer retention.

### Future Improvements
- **Longitudinal Behavioral & Support Data:** Incorporate monthly usage trends, billing changes, customer support tickets, and network outage logs rather than a single static snapshot.
- **Survival Analysis (Time-to-Churn):** Extend binary classification to survival modeling (e.g., Cox Proportional Hazards or Survival Forests) to predict *when* a customer is likely to leave and time retention offers better.
- **Production A/B Testing & Drift Monitoring:** Run controlled A/B experiments to measure true retention offer success rates and monitor feature/prediction drift for scheduled retraining.

### References
1. IBM Analytics — *Telco Customer Churn Sample Dataset*: `https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv`
2. Pedregosa et al. (2011) — *Scikit-learn: Machine Learning in Python*, JMLR 12.
3. Chen & Guestrin (2016) — *XGBoost: A Scalable Tree Boosting System*, ACM SIGKDD.
4. Lemaître, Nogueira & Aridas (2017) — *Imbalanced-learn*, JMLR.
5. Lundberg & Lee (2017) — *A Unified Approach to Interpreting Model Predictions (SHAP)*, NeurIPS.
