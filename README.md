## END TO END CREDIT RISK SCORECARD PROJECT

# Home Credit Risk Scorecard

## Overview
This project predicts how likely a loan applicant is to have difficulty
repaying. It compares several machine learning models and builds a simple,
explainable credit scorecard.

## Problem Statement
Many people have little or no credit history. Lenders may reject them even
though they could repay, or give them loans they will struggle with. Can we
use application and credit bureau data to predict who is likely to have
repayment difficulties?

## Objectives
- Prepare and combine the data and create useful new features.
- Compare different machine learning models.
- Build a credit scorecard that is easy to explain.
- Find the factors most strongly linked to repayment difficulty.

## Data
The data comes from the Kaggle "Home Credit Default Risk" competition.

- `application_train` has 307,511 rows and 122 columns, one row per loan
  application.
- `bureau` has 1,716,428 rows and 17 columns, one row per credit with another
  lender.

The `bureau` data was summarised per applicant in SQL Server using T-SQL and
left joined to `application_train`, giving 307,511 rows and 130 columns.

`TARGET` = 1 means the client had payment difficulties. Only about 8% of
clients are in this group, so the data is imbalanced.

## Method
1. **Cleaning:** replaced `XNA` and the fake value `365243` in
   `DAYS_EMPLOYED` with missing values.
2. **Feature engineering:** created ratios and summaries for affordability,
   job stability, external scores and existing debt.
3. **Splitting:** kept 80% for training and 20% for testing.
4. **Preparation:** handled missing values, grouped rare categories, encoded
   text, scaled numbers and removed highly correlated columns.
5. **Model comparison:** tested Logistic Regression, Decision Tree, Random
   Forest, Gradient Boosting, AdaBoost and LightGBM with cross-validation on
   50,000 training rows.
6. **Scorecard:** used Weight of Evidence (WoE), Information Value (IV) and
   Logistic Regression.
7. **Tuning:** tuned LightGBM.
8. **Final test:** tested the two final models on the unseen test data.

## Results
ROC AUC shows how well a model ranks risky clients above safer ones. A score
of 0.5 is random guessing and 1.0 is perfect.

| Model (test data) | ROC AUC | Gini | KS | PR AUC | Precision | Recall |
|---|---|---|---|---|---|---|
| Tuned LightGBM | 0.763 | 0.527 | 0.392 | 0.249 | 0.249 | 0.419 |
| WoE Scorecard | 0.750 | 0.500 | 0.377 | 0.230 | 0.229 | 0.417 |

Both models found about 42% of clients with difficulties. About 1 in 4 of
the clients they flagged actually had difficulties.

## Key Findings
- External credit scores were the strongest predictors.
- Filling missing values made very little difference in the models tested
  with and without it.
- On the training data, 26.1% of clients in the lowest-scoring tenth had
  difficulties, compared with 1.4% in the highest.
- LightGBM performed best, but the scorecard was close.

## The Scorecard
The scorecard uses 27 features. A **higher score means lower risk**. A score
of 600 means odds of 20 good clients to 1 with difficulties, and every 20
extra points doubles those odds.

## Recommendation
Use the **WoE scorecard** where decisions must be explained, with LightGBM as
a benchmark. The models should support human decisions, not replace them.

## Fairness
Gender, age, family status and an age-based ratio were removed from the two
final models. Other columns may still reflect them, and fairness was not
formally tested.

## Limitations
- Only two of the available tables were used.
- Model comparison and tuning used a sample of the training data.
- Only a few LightGBM settings were tried.
- Gradient Boosting was not tuned because it was too slow on my laptop.
- The thresholds balance precision and recall (F1), not real business costs.
- Many risky clients are still missed.
- `TARGET` measures payment difficulty, not necessarily full default.
- The data only shows outcomes for loans that were given, not rejected ones.
- The results may not apply to other lenders or countries.

## Future Improvements
- Add `previous_application` and `installments_payments`.
- Tune the models more.
- Choose thresholds using the cost of each type of mistake.
- Check fairness and the accuracy of predicted probabilities.

## How to Run
1. Download the data from Kaggle and load it into SQL Server.
2. Run the SQL script `[your_script.sql]`.
3. Export the joined table to CSV.
4. Install the packages:
   ```
   pip install pandas numpy scikit-learn lightgbm matplotlib sqlalchemy pyodbc jupyter
   ```
5. Open `[your_notebook.ipynb]`, update the file path and run the cells in
   order.

## Tools Used
SQL Server, T-SQL, Python, pandas, NumPy, scikit-learn, LightGBM, Matplotlib
and Jupyter.

## Author
Daphne Chindundu