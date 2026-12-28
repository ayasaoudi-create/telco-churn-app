# Telecom Customer Churn — Binary Classification ML Project 
**Live app:** https://telco-churn-app-kpum3o5ekzwug7rmmbdnj2.streamlit.app/

**Course:** Python & AI (Instructor: Noura ABOUDI)  
**Student:** Aya Saoudi *(Individual Project)*

## Project Files

- `Telco_Customer_Churn_Binary_Classification.ipynb` — Complete Jupyter Notebook (Stages 1–8: EDA, leakage-free preprocessing, feature selection & engineering tests, 5-fold Stratified CV, hyperparameter tuning, calibration, cost-based threshold analysis, SHAP & permutation explainability, deployment demo, and conclusion).
- `PROJECT_REPORT.md` — Written summary report matching the notebook's verified outputs.
- `app.py` — Simple Streamlit web app that loads the saved pipeline and predicts churn for one customer.
- `data/telco_customer_churn.csv` — IBM Telco Customer Churn dataset (`7,043` rows × `21` columns).
- `models/churn_pipeline.joblib` — Saved end-to-end scikit-learn + XGBoost pipeline.
- `models/model_metadata.json` — Input feature schema, CV-tuned threshold (`0.305`), and test evaluation metrics.
- `requirements.txt` — Exact pinned Python package versions.

## How to Run

### 1. Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run the Jupyter Notebook
Open `Telco_Customer_Churn_Binary_Classification.ipynb` in Jupyter / VS Code using the `.venv` Python kernel and select **Restart & Run All**, or execute from the terminal:
```powershell
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace Telco_Customer_Churn_Binary_Classification.ipynb
```

### 3. Run the Streamlit App
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```
