# Credit Scoring Model

## Project Overview
The Credit Scoring Model is a Machine Learning-based application designed to predict the likelihood of credit card payment default using historical financial and repayment information.

The system estimates default probability and classifies applicants into lower or higher default risk categories.

## Objectives
- Analyze historical credit card customer data.
- Identify patterns associated with payment default.
- Train and compare multiple Machine Learning models.
- Predict default probability for individual applicants.
- Present predictions through an interactive dashboard.

## Dataset
**Source:** UCI Machine Learning Repository — Default of Credit Card Clients

- Dataset records: 30,000
- Input features: 23
- Target variable: DEFAULT
- No default: 0
- Default: 1

The dataset contains financial information, demographic attributes, billing amounts and repayment history.

Dataset: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Machine Learning Models
The project experiments with:
- Logistic Regression
- Random Forest
- Extra Trees
- HistGradientBoosting
- XGBoost

The final selected model is a tuned XGBoost classifier.

## Final Model Performance

| Metric | Test Result |
|---|---:|
| Accuracy | 78.90% |
| Precision | 52.14% |
| Recall | 56.07% |
| F1-Score | 54.03% |
| ROC-AUC | 78.36% |

Classification threshold: 0.2699

These results are based on an untouched test set.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Streamlit

## Project Files
- `Credit_Scoring_Model.ipynb` — Data analysis, preprocessing, model training and evaluation.
- `app.py` — Interactive credit scoring application.
- `credit_scoring_model.pkl` — Trained model and prediction threshold.
- `requirements.txt` — Project dependencies.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

Make sure `app.py` and `credit_scoring_model.pkl` are in the same directory.

## Limitations
This project uses a historical Taiwanese credit card dataset from 2005. Its predictions should not be treated as validated lending decisions or assumed to represent Pakistani borrowers. Further external validation is required before real-world use.

## Author
Omair

## Disclaimer
This project is developed for educational and research purposes.
