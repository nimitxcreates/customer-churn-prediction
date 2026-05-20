# Customer Churn Prediction
**Data Science Project | Nimit Arora | B.Tech ECE, BVCOE**

A complete end-to-end machine learning project that predicts customer churn in a telecom company using a Random Forest classifier, with an interactive Streamlit dashboard for real-time predictions.

---

## Project Structure
```
customer-churn-prediction/
├── telco_churn.csv                  # Dataset (7,043 customers, 21 features)
├── customer_churn_analysis.ipynb    # Full EDA + model training notebook
├── app.py                           # Streamlit dashboard
├── churn_model.pkl                  # Trained Random Forest model
├── model_columns.pkl                # Feature column names
├── requirements.txt                 # Python dependencies
└── README.md
```

---

## Tech Stack
| Tool | Purpose |
|---|---|
| Python, Pandas | Data loading, cleaning, ETL |
| Matplotlib, Seaborn, Plotly | EDA visualizations |
| Scikit-learn | ML model (Random Forest) |
| Streamlit | Interactive web dashboard |
| Pickle | Model serialization |

---

## Key Results
| Metric | Score |
|---|---|
| Accuracy | 65.7% |
| Precision | 55.8% |
| Recall | 59.6% |
| F1 Score | 0.576 |

---

## Business Insights
1. **Contract type** is the #1 churn driver — month-to-month customers churn 4x more than two-year contract holders
2. **Tenure** is critical — customers in their first 12 months are most at risk
3. **High monthly charges** (>₹85) strongly correlate with churn
4. **Fiber optic users without tech support** show elevated churn rates
5. **Electronic check** payment users churn more than automatic payment users

---

## How to Run

### 1. Clone and install dependencies
```bash
git clone https://github.com/yourusername/customer-churn-prediction
cd customer-churn-prediction
pip install -r requirements.txt
```

### 2. Run the Jupyter notebook (EDA + model training)
```bash
jupyter notebook customer_churn_analysis.ipynb
```

### 3. Launch the Streamlit dashboard
```bash
streamlit run app.py
```

---

## Dashboard Features
- **Exploratory Analysis tab** — interactive charts: churn distribution, by contract type, by tenure, by internet service, monthly charges distribution
- **Model Performance tab** — confusion matrix, feature importance chart, key business insights
- **Live Predictor tab** — adjust customer profile with sliders/dropdowns and get instant churn probability with risk factor breakdown

---

*Built as part of data science portfolio | Tools: Python · Scikit-learn · Streamlit · Plotly*
