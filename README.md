# 💳 Home Credit Risk Scorecard

![Python](https://img.shields.io/badge/Python-3.14-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-WoE%20Scorecard-orange)
![Flask](https://img.shields.io/badge/Flask-Web%20App-black)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2)
![Docker](https://img.shields.io/badge/Docker-Containerised-2496ED)
![Render](https://img.shields.io/badge/Deployed%20on-Render-46E3B7)

An end-to-end machine learning project that estimates how likely a loan
applicant is to have difficulty repaying, using an explainable credit
scorecard.

### 🚀 [Try the live app](https://credit-risk-scorecard-by-daphnechindundu.onrender.com/)
*The free server may take a little while to load after being idle.*

---

## 🎯 Problem Statement
Many people have little or no credit history. Lenders may reject them even
though they could repay, or give them loans they will struggle with. Can
application and credit bureau data predict who is likely to have repayment
difficulties?

## 📊 Data
From Kaggle's "Home Credit Default Risk" competition.

| Table | Rows | Columns | One row per |
|---|---|---|---|
| `application_train` | 307,511 | 122 | loan application |
| `bureau` | 1,716,428 | 17 | credit with another lender |

`bureau` was summarised per applicant in SQL Server and left joined to
`application_train`, giving **307,511 rows and 130 columns**.

`TARGET = 1` means payment difficulties. Only about **8%** of applicants are
in this group.

## ⚙️ Pipeline

```mermaid
flowchart LR
    A[SQL Server join] --> B[Ingestion]
    B --> C[Validation]
    C --> D[Cleaning and WoE]
    D --> E[Logistic Regression]
    E --> F[MLflow tracking]
    E --> G[Flask app]
    G --> H[Render]
    G --> I[Docker]
```

## 🔬 Approach
1. **Cleaning:** treated `XNA` and `365243` (in `DAYS_EMPLOYED`) as missing.
2. **Feature engineering:** built affordability, job stability, external
   score and debt features.
3. **Splitting:** 80% training and 20% testing, stratified on `TARGET`.
4. **Imputation experiment:** compared data with and without filled values.
5. **Model comparison:** six models with cross-validation on a sample of
   50,000 training rows, using class weights.
6. **Scorecard:** Weight of Evidence (WoE), Information Value and Logistic
   Regression with 27 features.
7. **Tuning:** random search for a LightGBM benchmark.
8. **Final test:** both finalists tested on unseen data.

## 📈 Model Comparison (cross-validation)

| Model | ROC AUC | PR AUC |
|---|---|---|
| Gradient Boosting | 0.751 | 0.229 |
| LightGBM (without imputation) | 0.749 | 0.228 |
| Logistic Regression | 0.744 | 0.226 |
| Random Forest | 0.744 | 0.223 |
| AdaBoost | 0.735 | 0.219 |
| Decision Tree | 0.701 | 0.176 |

After tuning, LightGBM reached a ROC AUC of 0.753. The WoE scorecard scored
0.745. Filling missing values made very little difference in the models
tested both ways.

## 🏆 Results on Unseen Test Data

| Model | ROC AUC | Gini | KS | PR AUC | Precision | Recall |
|---|---|---|---|---|---|---|
| Tuned LightGBM | **0.763** | 0.527 | 0.392 | 0.249 | 0.249 | 0.419 |
| WoE Scorecard | 0.750 | 0.500 | 0.377 | 0.230 | 0.229 | 0.417 |

The **scorecard** was chosen for the app because its decisions are easy to
explain, and its ROC AUC is only 0.013 lower. The production pipeline gives
the same ROC AUC (precision 0.230, recall 0.410).

## 💡 Key Findings
- External credit scores were the strongest predictors.
- On the training data, **26.1%** of the lowest-scoring tenth had payment
  difficulties, compared with **1.4%** of the highest.
- The scorecard found about **4 in 10** applicants with difficulties.
- Just under 1 in 4 flagged applicants actually had difficulties.

## 🧮 Reading the Score
A **higher score means lower risk**. A score of 600 means odds of 20 good
applicants to 1 with difficulties. Every extra 20 points doubles those odds.
The app also shows the probability of difficulty, a review flag and the main
factors raising risk.

## ⚖️ Fairness
Gender, age, family status and an age-based ratio were removed from the final
models. Other features may still reflect them, and fairness has not been
formally tested.

## ⚠️ Limitations
- A portfolio demo, not for real lending decisions.
- The strongest predictors are anonymised external scores that applicants
  would not know.
- Only two of the available tables were used.
- Model comparison and tuning used a sample of the training data.
- The final scorecard was not hyperparameter tuned.
- Gradient Boosting tuning was too slow to finish.
- Thresholds maximise F1, not real business costs.
- Many risky applicants are still missed.
- `TARGET` measures payment difficulty, not necessarily full default.
- Outcomes are only known for loans that were given.

## 📁 Project Structure
```
├── app.py                  # Flask app
├── templates/              # Web pages
├── src/
│   ├── components/         # Ingestion, validation, transformation, training
│   ├── pipeline/           # Prediction pipeline
│   ├── woe.py              # Weight of Evidence transformer
│   ├── logger.py
│   ├── exception.py
│   └── utils.py
├── notebooks/eda.ipynb     # Exploration and model comparison
├── artifacts/              # Saved model and preprocessor
├── Dockerfile
├── requirements.txt        # App requirements
└── requirements-dev.txt    # Development requirements
```

## 🛠️ Run It Locally
```bash
git clone https://github.com/chindundudaphne-pixel/credit_risk_scorecard_by_DaphneChindundu.git
cd credit_risk_scorecard_by_DaphneChindundu
pip install -r requirements.txt
python app.py
```
Then open `http://127.0.0.1:5000`.

## 🐳 Run With Docker
```bash
docker build -t credit-risk-app .
docker run --rm -p 5000:5000 credit-risk-app
```
Then open `http://localhost:5000`.

## 🔁 Retrain and Track
1. Download the Kaggle data and load it into SQL Server.
2. Run the query below and export the result to
   `notebooks/data/application_train_bureau.csv`.
3. Train and view the runs:
   ```bash
   pip install -r requirements-dev.txt
   python -m src.components.data_ingestion
   python -m mlflow ui --backend-store-uri sqlite:///mlflow.db
   ```

<details>
<summary>SQL aggregation query</summary>

```sql
WITH bureau_agg AS (
    SELECT SK_ID_CURR,
        COUNT(*) AS bureau_credit_count,
        SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END) AS active_credit_count,
        MAX(CREDIT_DAY_OVERDUE) AS max_days_overdue,
        SUM(AMT_CREDIT_SUM) AS total_credit,
        SUM(AMT_CREDIT_SUM_DEBT) AS total_debt,
        MAX(DAYS_CREDIT) AS most_recent_credit_day
    FROM dbo.bureau
    GROUP BY SK_ID_CURR
)
SELECT a.*,
    CASE WHEN b.SK_ID_CURR IS NULL THEN 0 ELSE 1 END AS has_bureau_record,
    COALESCE(b.bureau_credit_count, 0) AS bureau_credit_count,
    COALESCE(b.active_credit_count, 0) AS active_credit_count,
    b.max_days_overdue, b.total_credit, b.total_debt,
    b.total_debt / NULLIF(b.total_credit, 0) AS debt_to_credit_ratio,
    b.most_recent_credit_day
INTO dbo.application_train_bureau
FROM dbo.application_train AS a
LEFT JOIN bureau_agg AS b ON a.SK_ID_CURR = b.SK_ID_CURR;
```
</details>

## 🧰 Tools
SQL Server · T-SQL · Python · pandas · NumPy · scikit-learn · LightGBM ·
Flask · Gunicorn · MLflow · Docker · Render · Git

## 🗺️ Roadmap
- [x] Modular training pipeline with data validation
- [x] Flask app deployed on Render
- [x] Experiment tracking with MLflow
- [x] Docker support
- [ ] Automated tests with GitHub Actions
- [ ] Add `previous_application` and `installments_payments`

## 👩‍💻 Author
**Daphne Chindundu** ·
[GitHub](https://github.com/chindundudaphne-pixel) ·
[LinkedIn](https://www.linkedin.com/in/daphne-chindundu-6aa007418)