import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")

# ── Custom CSS ──────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .main { background-color: #f8f9fb; }
    .metric-card {
        background: white; border-radius: 12px; padding: 1.2rem 1.5rem;
        border: 1px solid #e8eaf0; box-shadow: 0 1px 4px rgba(0,0,0,0.05);
        text-align: center;
    }
    .metric-card .value { font-size: 2rem; font-weight: 600; color: #1a1a2e; }
    .metric-card .label { font-size: 0.8rem; color: #888; text-transform: uppercase; letter-spacing: 0.05em; }
    .section-title { font-size: 1.1rem; font-weight: 600; color: #1a1a2e; margin-bottom: 0.5rem; }
    .churn-high {
        background: #FFF0F0; border-left: 4px solid #E24B4A;
        border-radius: 8px; padding: 1rem 1.25rem; margin-top: 1rem;
    }
    .churn-low {
        background: #F0FFF4; border-left: 4px solid #1D9E75;
        border-radius: 8px; padding: 1rem 1.25rem; margin-top: 1rem;
    }
    .churn-pct-high { font-size: 2.5rem; font-weight: 700; color: #A32D2D; }
    .churn-pct-low  { font-size: 2.5rem; font-weight: 700; color: #0F6E56; }
    div[data-testid="stSidebar"] { background: #1a1a2e; }
    div[data-testid="stSidebar"] * { color: white !important; }
    div[data-testid="stSidebar"] .stSlider > div > div > div { background: #378ADD; }
    div[data-testid="stSidebar"] label { color: #aab4c4 !important; font-size: 0.85rem; }
    h1 { color: #1a1a2e; font-weight: 700; }
    h2, h3 { color: #1a1a2e; font-weight: 600; }
    .stTabs [data-baseweb="tab"] { font-size: 0.9rem; font-weight: 500; }
    .stTabs [aria-selected="true"] { color: #378ADD; border-bottom-color: #378ADD; }
</style>
""", unsafe_allow_html=True)

# ── Load data & model ────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    return pd.read_csv('telco_churn.csv')

@st.cache_resource
def load_model():
    with open('churn_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('model_columns.pkl', 'rb') as f:
        cols = pickle.load(f)
    return model, cols

@st.cache_data
def get_metrics(_model, _cols):
    df = load_data().copy()
    df = df.drop('customerID', axis=1)
    binary_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
    le = LabelEncoder()
    for col in binary_cols:
        df[col] = le.fit_transform(df[col])
    cat_cols = ['MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
                'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
                'Contract', 'PaymentMethod']
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    y_pred = _model.predict(X_test)
    return {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'cm': confusion_matrix(y_test, y_pred),
        'y_test': y_test,
        'y_pred': y_pred
    }

df = load_data()
model, model_cols = load_model()
metrics = get_metrics(model, model_cols)

# ── Header ───────────────────────────────────────────────────────────────────
st.title("📊 Customer Churn Prediction")
st.markdown("<p style='color:#888; margin-top:-0.5rem; margin-bottom:1.5rem;'>Telecom customer churn analysis & real-time prediction — Nimit Arora</p>", unsafe_allow_html=True)

# ── Tabs ─────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🔍 Exploratory Analysis", "🤖 Model Performance", "🎯 Live Predictor"])

# ════════════════════════════════════════════════════════════════════════════
# TAB 1 — EDA
# ════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Dataset overview")
    total = len(df)
    churned = (df['Churn'] == 'Yes').sum()
    retained = total - churned
    churn_rate = churned / total * 100
    avg_tenure = df['tenure'].mean()
    avg_monthly = df['MonthlyCharges'].mean()

    c1, c2, c3, c4, c5 = st.columns(5)
    for col, val, lbl in zip(
        [c1, c2, c3, c4, c5],
        [f"{total:,}", f"{churned:,}", f"{retained:,}", f"{churn_rate:.1f}%", f"₹{avg_monthly:.0f}"],
        ["Total customers", "Churned", "Retained", "Churn rate", "Avg monthly charges"]
    ):
        col.markdown(f'<div class="metric-card"><div class="value">{val}</div><div class="label">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    row1_left, row1_right = st.columns(2)

    with row1_left:
        st.markdown('<p class="section-title">Churn distribution</p>', unsafe_allow_html=True)
        churn_counts = df['Churn'].value_counts().reset_index()
        churn_counts.columns = ['Status', 'Count']
        churn_counts['Status'] = churn_counts['Status'].map({'Yes': 'Churned', 'No': 'Retained'})
        fig = px.pie(churn_counts, names='Status', values='Count',
                     color='Status', color_discrete_map={'Churned': '#E24B4A', 'Retained': '#378ADD'},
                     hole=0.45)
        fig.update_traces(textfont_size=13, textposition='outside')
        fig.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=280,
                          legend=dict(orientation='h', y=-0.1),
                          showlegend=True, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

    with row1_right:
        st.markdown('<p class="section-title">Churn rate by contract type</p>', unsafe_allow_html=True)
        contract_churn = df.groupby('Contract')['Churn'].apply(lambda x: (x=='Yes').mean()*100).reset_index()
        contract_churn.columns = ['Contract', 'Churn Rate (%)']
        color_map = {'Month-to-month': '#E24B4A', 'One year': '#EF9F27', 'Two year': '#378ADD'}
        fig2 = px.bar(contract_churn, x='Contract', y='Churn Rate (%)',
                      color='Contract', color_discrete_map=color_map,
                      text=contract_churn['Churn Rate (%)'].apply(lambda x: f'{x:.1f}%'))
        fig2.update_traces(textposition='outside', marker_line_width=0)
        fig2.update_layout(showlegend=False, margin=dict(t=10, b=10, l=10, r=10), height=280,
                           xaxis_title='', yaxis_title='Churn rate (%)',
                           paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig2, use_container_width=True)

    row2_left, row2_right = st.columns(2)

    with row2_left:
        st.markdown('<p class="section-title">Monthly charges: churned vs retained</p>', unsafe_allow_html=True)
        fig3 = go.Figure()
        fig3.add_trace(go.Histogram(x=df[df['Churn']=='No']['MonthlyCharges'], name='Retained',
                                    marker_color='#378ADD', opacity=0.65, nbinsx=35))
        fig3.add_trace(go.Histogram(x=df[df['Churn']=='Yes']['MonthlyCharges'], name='Churned',
                                    marker_color='#E24B4A', opacity=0.65, nbinsx=35))
        fig3.update_layout(barmode='overlay', margin=dict(t=10, b=10, l=10, r=10), height=270,
                           xaxis_title='Monthly charges (₹)', yaxis_title='Count',
                           legend=dict(orientation='h', y=1.1),
                           paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig3, use_container_width=True)

    with row2_right:
        st.markdown('<p class="section-title">Churn rate by tenure group</p>', unsafe_allow_html=True)
        bins = [0, 6, 12, 24, 36, 48, 60, 72]
        labels = ['0-6m', '7-12m', '13-24m', '25-36m', '37-48m', '49-60m', '61-72m']
        df['tenure_bin'] = pd.cut(df['tenure'], bins=bins, labels=labels)
        tenure_churn = df.groupby('tenure_bin', observed=True)['Churn'].apply(lambda x: (x=='Yes').mean()*100).reset_index()
        tenure_churn.columns = ['Tenure Group', 'Churn Rate (%)']
        fig4 = px.line(tenure_churn, x='Tenure Group', y='Churn Rate (%)',
                       markers=True, color_discrete_sequence=['#E24B4A'])
        fig4.update_traces(line_width=2.5, marker_size=8)
        fig4.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=270,
                           xaxis_title='', yaxis_title='Churn rate (%)',
                           paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown('<p class="section-title">Churn rate by internet service</p>', unsafe_allow_html=True)
    internet_churn = df.groupby('InternetService')['Churn'].apply(lambda x: (x=='Yes').mean()*100).reset_index()
    internet_churn.columns = ['Service', 'Churn Rate (%)']
    fig5 = px.bar(internet_churn, x='Service', y='Churn Rate (%)',
                  color='Service',
                  color_discrete_map={'Fiber optic': '#E24B4A', 'DSL': '#EF9F27', 'No': '#378ADD'},
                  text=internet_churn['Churn Rate (%)'].apply(lambda x: f'{x:.1f}%'))
    fig5.update_traces(textposition='outside', marker_line_width=0)
    fig5.update_layout(showlegend=False, margin=dict(t=10, b=30, l=10, r=10), height=280,
                       xaxis_title='', yaxis_title='Churn rate (%)',
                       paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
    st.plotly_chart(fig5, use_container_width=True)

    with st.expander("📋 View raw dataset (first 100 rows)"):
        st.dataframe(df.drop('tenure_bin', axis=1, errors='ignore').head(100), use_container_width=True)

# ════════════════════════════════════════════════════════════════════════════
# TAB 2 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Model performance — Random Forest Classifier")
    st.caption("Trained on 80% of 7,043 records | Evaluated on held-out 20% test set")

    m1, m2, m3, m4 = st.columns(4)
    for col, val, lbl, color in zip(
        [m1, m2, m3, m4],
        [f"{metrics['accuracy']*100:.1f}%", f"{metrics['precision']*100:.1f}%",
         f"{metrics['recall']*100:.1f}%", f"{metrics['f1']:.3f}"],
        ["Accuracy", "Precision", "Recall", "F1 Score"],
        ["#378ADD", "#1D9E75", "#EF9F27", "#7F77DD"]
    ):
        col.markdown(f'<div class="metric-card"><div class="value" style="color:{color}">{val}</div><div class="label">{lbl}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    perf_left, perf_right = st.columns(2)

    with perf_left:
        st.markdown('<p class="section-title">Confusion matrix</p>', unsafe_allow_html=True)
        cm = metrics['cm']
        labels_cm = ['Retained (0)', 'Churned (1)']
        fig_cm = go.Figure(data=go.Heatmap(
            z=cm, x=['Predicted: No', 'Predicted: Yes'],
            y=['Actual: No', 'Actual: Yes'],
            colorscale='Blues', showscale=False,
            text=cm, texttemplate='<b>%{text}</b>', textfont={'size': 18}
        ))
        fig_cm.update_layout(margin=dict(t=10, b=10, l=10, r=10), height=300,
                              paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_cm, use_container_width=True)

    with perf_right:
        st.markdown('<p class="section-title">Feature importance (top 12)</p>', unsafe_allow_html=True)
        readable = {
            'MonthlyCharges': 'Monthly charges', 'tenure': 'Tenure', 'TotalCharges': 'Total charges',
            'Contract_Two year': 'Contract: Two year', 'Contract_One year': 'Contract: One year',
            'InternetService_Fiber optic': 'Internet: Fiber optic',
            'PaymentMethod_Electronic check': 'Payment: E-check',
            'MultipleLines_Yes': 'Multiple lines', 'gender': 'Gender',
            'PaperlessBilling': 'Paperless billing', 'Partner': 'Partner',
            'Dependents': 'Dependents', 'StreamingMovies_Yes': 'Streaming movies',
            'OnlineSecurity_Yes': 'Online security', 'StreamingTV_Yes': 'Streaming TV'
        }
        feat_imp = pd.DataFrame({'Feature': model_cols, 'Importance': model.feature_importances_})
        feat_imp['Feature'] = feat_imp['Feature'].map(lambda x: readable.get(x, x))
        feat_imp = feat_imp.sort_values('Importance', ascending=True).tail(12)
        fig_fi = px.bar(feat_imp, x='Importance', y='Feature', orientation='h',
                        color='Importance', color_continuous_scale='Blues')
        fig_fi.update_layout(showlegend=False, coloraxis_showscale=False,
                             margin=dict(t=10, b=10, l=10, r=10), height=320,
                             xaxis_title='Importance score', yaxis_title='',
                             paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig_fi, use_container_width=True)

    st.markdown("### Key insights from the model")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("📋 **Contract type** is the strongest churn predictor. Month-to-month customers churn at 3-4x the rate of two-year contract holders.")
    with col2:
        st.warning("⏳ **Tenure** is the second biggest factor. Customers who survive beyond 24 months are significantly less likely to leave.")
    with col3:
        st.error("💰 **High monthly charges** (>₹85) strongly correlate with churn — especially when paired with fiber optic service and no tech support.")

# ════════════════════════════════════════════════════════════════════════════
# TAB 3 — LIVE PREDICTOR
# ════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Real-time churn risk predictor")
    st.caption("Adjust the customer profile below to get an instant churn probability from the trained model.")

    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.markdown("**Account details**")
        contract = st.selectbox("Contract type", ["Month-to-month", "One year", "Two year"])
        tenure = st.slider("Tenure (months)", 1, 72, 12)
        monthly_charges = st.slider("Monthly charges (₹)", 18, 120, 65)
        payment = st.selectbox("Payment method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = st.selectbox("Paperless billing", ["Yes", "No"])

    with right_col:
        st.markdown("**Services subscribed**")
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        online_security = st.selectbox("Online security", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        multiple_lines = st.selectbox("Multiple lines", ["Yes", "No", "No phone service"])

    st.markdown("**Personal details**")
    pc1, pc2, pc3, pc4 = st.columns(4)
    with pc1:
        gender = st.selectbox("Gender", ["Male", "Female"])
    with pc2:
        senior = st.selectbox("Senior citizen", ["No", "Yes"])
    with pc3:
        partner = st.selectbox("Partner", ["Yes", "No"])
    with pc4:
        dependents = st.selectbox("Dependents", ["No", "Yes"])

    st.markdown("---")

    if st.button("🔮 Predict churn probability", type="primary", use_container_width=True):
        total_charges = monthly_charges * tenure

        input_data = {
            'gender': 1 if gender == 'Male' else 0,
            'SeniorCitizen': 1 if senior == 'Yes' else 0,
            'Partner': 1 if partner == 'Yes' else 0,
            'Dependents': 1 if dependents == 'Yes' else 0,
            'tenure': tenure,
            'PhoneService': 1,
            'PaperlessBilling': 1 if paperless == 'Yes' else 0,
            'MonthlyCharges': monthly_charges,
            'TotalCharges': total_charges,
        }

        ml_map = {
            'MultipleLines_Yes': multiple_lines == 'Yes',
            'MultipleLines_No phone service': multiple_lines == 'No phone service',
            'InternetService_Fiber optic': internet == 'Fiber optic',
            'InternetService_No': internet == 'No',
            'OnlineSecurity_Yes': online_security == 'Yes',
            'OnlineSecurity_No internet service': online_security == 'No internet service',
            'OnlineBackup_Yes': False,
            'OnlineBackup_No internet service': internet == 'No',
            'DeviceProtection_Yes': False,
            'DeviceProtection_No internet service': internet == 'No',
            'TechSupport_Yes': tech_support == 'Yes',
            'TechSupport_No internet service': tech_support == 'No internet service',
            'StreamingTV_Yes': streaming_tv == 'Yes',
            'StreamingTV_No internet service': streaming_tv == 'No internet service',
            'StreamingMovies_Yes': False,
            'StreamingMovies_No internet service': internet == 'No',
            'Contract_One year': contract == 'One year',
            'Contract_Two year': contract == 'Two year',
            'PaymentMethod_Credit card (automatic)': payment == 'Credit card (automatic)',
            'PaymentMethod_Electronic check': payment == 'Electronic check',
            'PaymentMethod_Mailed check': payment == 'Mailed check',
        }
        input_data.update({k: int(v) for k, v in ml_map.items()})

        input_df = pd.DataFrame([input_data])
        for col in model_cols:
            if col not in input_df.columns:
                input_df[col] = 0
        input_df = input_df[model_cols]

        churn_prob = model.predict_proba(input_df)[0][1]
        pct = round(churn_prob * 100, 1)

        res_col1, res_col2 = st.columns([1, 2])
        with res_col1:
            if churn_prob >= 0.5:
                st.markdown(f'''<div class="churn-high">
                    <div class="churn-pct-high">{pct}%</div>
                    <b style="color:#A32D2D;">High churn risk</b>
                    <p style="color:#7a3030; margin:0.3rem 0 0; font-size:0.85rem;">This customer is likely to churn. Immediate retention action recommended.</p>
                </div>''', unsafe_allow_html=True)
            else:
                st.markdown(f'''<div class="churn-low">
                    <div class="churn-pct-low">{pct}%</div>
                    <b style="color:#0F6E56;">Low churn risk</b>
                    <p style="color:#0a5040; margin:0.3rem 0 0; font-size:0.85rem;">This customer is likely to stay. Standard engagement is sufficient.</p>
                </div>''', unsafe_allow_html=True)

        with res_col2:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pct,
                number={'suffix': '%', 'font': {'size': 28}},
                gauge={
                    'axis': {'range': [0, 100], 'ticksuffix': '%'},
                    'bar': {'color': '#E24B4A' if churn_prob >= 0.5 else '#1D9E75'},
                    'steps': [
                        {'range': [0, 40], 'color': '#EAF3DE'},
                        {'range': [40, 65], 'color': '#FAEEDA'},
                        {'range': [65, 100], 'color': '#FCEBEB'},
                    ],
                    'threshold': {'line': {'color': '#1a1a2e', 'width': 3}, 'value': 50}
                }
            ))
            gauge.update_layout(height=220, margin=dict(t=20, b=10, l=20, r=20),
                                paper_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(gauge, use_container_width=True)

        st.markdown("**Risk factors detected**")
        risks = []
        if contract == 'Month-to-month':
            risks.append(("🔴 Month-to-month contract", "Highest churn risk factor — customers without long-term commitment leave 4x more often."))
        if tenure < 12:
            risks.append(("🔴 Low tenure (<12 months)", "New customers are most vulnerable to churn."))
        if monthly_charges > 85:
            risks.append(("🟠 High monthly charges (>₹85)", "High cost customers churn more when they don't see sufficient value."))
        if internet == 'Fiber optic' and tech_support == 'No':
            risks.append(("🟠 Fiber optic without tech support", "Fiber users without support report higher dissatisfaction."))
        if online_security == 'No':
            risks.append(("🟡 No online security", "Customers without security add-ons have slightly higher churn rates."))
        if payment == 'Electronic check':
            risks.append(("🟡 Electronic check payment", "Associated with slightly higher churn vs automatic payments."))

        if risks:
            for title, desc in risks:
                st.markdown(f"**{title}** — {desc}")
        else:
            st.success("✅ No significant risk factors detected. This customer profile is low-risk.")
