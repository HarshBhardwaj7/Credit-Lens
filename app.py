import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import ollama
from scipy.stats import percentileofscore

# ─── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="CreditLens",
    page_icon="🔍",
    layout="wide"
)

# ─── Load models ───────────────────────────────────────────────
@st.cache_resource
def load_models():
    with open('models/model_approval.pkl', 'rb') as f:
        model_approval = pickle.load(f)
    with open('models/model_interest.pkl', 'rb') as f:
        model_interest = pickle.load(f)
    with open('models/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    with open('models/feature_names.pkl', 'rb') as f:
        feature_names = pickle.load(f)
    with open('models/grade_multipliers.json', 'r') as f:
        grade_multipliers = json.load(f)
    return model_approval, model_interest, scaler, feature_names, grade_multipliers

@st.cache_data
def load_reference_data():
    df = pd.read_csv('data/LoanTap_cleaned.csv')
    return df

model_approval, model_interest, scaler, feature_names, grade_multipliers = load_models()
df_ref = load_reference_data()

print("Models loaded!")



# ─── Sidebar ───────────────────────────────────────────────────
st.sidebar.title("🔍 CreditLens")
st.sidebar.markdown("*Your personal credit health analyzer*")
st.sidebar.markdown("---")
st.sidebar.header("Enter Your Details")

# Personal & Employment
annual_inc = st.sidebar.number_input(
    "Annual Income ($)", 
    min_value=10000, max_value=250000, 
    value=60000, step=1000
)

emp_length = st.sidebar.slider(
    "Employment Length (years)", 
    min_value=0, max_value=10, value=5
)

# Loan Request
st.sidebar.markdown("---")
st.sidebar.subheader("Loan Details")

loan_amnt_requested = st.sidebar.number_input(
    "Loan Amount Requested ($)",
    min_value=500, max_value=40000,
    value=10000, step=500
)

term = st.sidebar.selectbox(
    "Loan Term",
    options=[36, 60],
    format_func=lambda x: f"{x} months"
)

purpose_options = [
    'debt_consolidation', 'credit_card', 'home_improvement',
    'other', 'major_purchase', 'medical', 'small_business',
    'vacation', 'moving', 'house', 'wedding',
    'renewable_energy', 'educational'
]
purpose = st.sidebar.selectbox("Loan Purpose", purpose_options)

# Credit Profile
st.sidebar.markdown("---")
st.sidebar.subheader("Credit Profile")

grade = st.sidebar.select_slider(
    "Credit Grade",
    options=['A', 'B', 'C', 'D', 'E', 'F', 'G'],
    value='B'
)

dti = st.sidebar.slider(
    "Debt-to-Income Ratio (%)",
    min_value=0.0, max_value=40.0,
    value=15.0, step=0.5
)

revol_util = st.sidebar.slider(
    "Revolving Credit Utilization (%)",
    min_value=0.0, max_value=100.0,
    value=50.0, step=1.0
)

open_acc = st.sidebar.number_input(
    "Open Credit Lines",
    min_value=0, max_value=50, value=8
)

total_acc = st.sidebar.number_input(
    "Total Credit Lines",
    min_value=0, max_value=100, value=15
)

pub_rec = st.sidebar.number_input(
    "Public Records (derogatory)",
    min_value=0, max_value=10, value=0
)

pub_rec_bankruptcies = st.sidebar.number_input(
    "Public Record Bankruptcies",
    min_value=0, max_value=5, value=0
)

mort_acc = st.sidebar.number_input(
    "Mortgage Accounts",
    min_value=0, max_value=20, value=0
)

home_ownership = st.sidebar.selectbox(
    "Home Ownership",
    options=['RENT', 'MORTGAGE', 'OWN', 'OTHER']
)

verification_status = st.sidebar.selectbox(
    "Income Verification",
    options=['Not Verified', 'Source Verified', 'Verified']
)

application_type = st.sidebar.selectbox(
    "Application Type",
    options=['INDIVIDUAL', 'JOINT']
)

# Analyze button
st.sidebar.markdown("---")
analyze_btn = st.sidebar.button(
    "🔍 Analyze My Credit", 
    use_container_width=True,
    type="primary"
)


# ─── Main Page ─────────────────────────────────────────────────
st.title("🔍 CreditLens — Credit Health Analyzer")
st.markdown("*Enter your details in the sidebar and click Analyze to get your full credit health report*")
st.markdown("---")

if not analyze_btn:
    st.info("👈 Fill in your details in the sidebar and click **Analyze My Credit** to get started.")
    st.stop()



# ─── Step 1: Calculate Credit Health Scores ────────────────────

grade_map = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'F': 6, 'G': 7}
grade_num = grade_map[grade]

# Percentile scoring - compare user against reference dataset
def get_percentile(value, column, invert=False):
    score = percentileofscore(df_ref[column], value)
    return 100 - score if invert else score

# Calculate all 5 scores
score_income = (
    get_percentile(annual_inc, 'annual_inc') * 0.6 +
    get_percentile(emp_length, 'emp_length') * 0.4
)

score_debt = (
    get_percentile(dti, 'dti', invert=True) * 0.5 +
    get_percentile(revol_util, 'revol_util', invert=True) * 0.5
)

score_credit = (
    get_percentile(grade_num, 'grade', invert=True) * 0.5 +
    get_percentile(total_acc, 'total_acc') * 0.3 +
    get_percentile(open_acc, 'open_acc') * 0.2
)

income_to_inst = (annual_inc / 12) / max((loan_amnt_requested / term), 1)
score_repayment = min(get_percentile(
    income_to_inst, 'income_to_installment'), 100)

score_risk = (
    get_percentile(pub_rec, 'pub_rec', invert=True) * 0.5 +
    get_percentile(pub_rec_bankruptcies, 
                   'pub_rec_bankruptcies', invert=True) * 0.5
)

# Clip all scores between 0 and 100
score_income = round(np.clip(score_income, 0, 100), 1)
score_debt = round(np.clip(score_debt, 0, 100), 1)
score_credit = round(np.clip(score_credit, 0, 100), 1)
score_repayment = round(np.clip(score_repayment, 0, 100), 1)
score_risk = round(np.clip(score_risk, 0, 100), 1)
overall_score = round(np.mean([score_income, score_debt, 
                                score_credit, score_repayment, 
                                score_risk]), 1)

# ─── Step 2: Loan Approval Prediction ──────────────────────────

# Build input row matching exactly what model expects
input_dict = {col: 0 for col in feature_names}

# Fill in user values
input_dict['annual_inc'] = annual_inc
input_dict['emp_length'] = emp_length
input_dict['term'] = term
input_dict['grade'] = grade_num
input_dict['dti'] = dti
input_dict['revol_util'] = revol_util
input_dict['open_acc'] = open_acc
input_dict['total_acc'] = total_acc
input_dict['pub_rec'] = pub_rec
input_dict['pub_rec_bankruptcies'] = pub_rec_bankruptcies
input_dict['mort_acc'] = mort_acc
input_dict['revol_bal'] = annual_inc * 0.1  # reasonable estimate

# Home ownership dummies
for opt in ['MORTGAGE', 'NONE', 'OTHER', 'OWN', 'RENT']:
    col = f'home_ownership_{opt}'
    if col in input_dict:
        input_dict[col] = 1 if home_ownership == opt else 0

# Verification status dummies
input_dict['verification_status_Source Verified'] = 1 if verification_status == 'Source Verified' else 0
input_dict['verification_status_Verified'] = 1 if verification_status == 'Verified' else 0

# Purpose dummies
for opt in purpose_options:
    col = f'purpose_{opt}'
    if col in input_dict:
        input_dict[col] = 1 if purpose == opt else 0

# Application type dummies
input_dict['application_type_INDIVIDUAL'] = 1 if application_type == 'INDIVIDUAL' else 0
input_dict['application_type_JOINT'] = 1 if application_type == 'JOINT' else 0

input_dict['initial_list_status_w'] = 1

# Convert to dataframe and scale
input_df = pd.DataFrame([input_dict])
input_scaled = scaler.transform(input_df)

# Predictions
default_prob = model_approval.predict_proba(input_scaled)[0][1]
approval_prob = 1 - default_prob
predicted_interest = model_interest.predict(input_scaled)[0]
predicted_interest = round(np.clip(predicted_interest, 5.32, 30.99), 2)

# Max eligible loan amount using formula
multiplier = grade_multipliers.get(str(grade_num), 0.25)
monthly_income = annual_inc / 12
monthly_debt = monthly_income * (dti / 100)
disposable = monthly_income - monthly_debt
max_monthly_payment = disposable * multiplier
max_loan = round(np.clip(max_monthly_payment * term, 500, 40000), -2)

# Decision
if approval_prob >= 0.6:
    decision = "APPROVED"
    decision_color = "green"
elif approval_prob >= 0.45:
    decision = "REVIEW"
    decision_color = "orange"
else:
    decision = "REJECTED"
    decision_color = "red"




# ─── Display Results ───────────────────────────────────────────

# Overall score banner
col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if overall_score >= 70:
        banner_color = "#1a7a4a"
        banner_label = "Strong Credit Profile"
    elif overall_score >= 50:
        banner_color = "#b8860b"
        banner_label = "Moderate Credit Profile"
    else:
        banner_color = "#b22222"
        banner_label = "Needs Improvement"

    st.markdown(f"""
    <div style='text-align:center; padding: 20px; 
    background-color:{banner_color}20; 
    border-radius:12px; border: 2px solid {banner_color}'>
        <h1 style='color:{banner_color}; margin:0'>{overall_score}</h1>
        <p style='color:{banner_color}; margin:0; font-size:18px'>
        Overall Credit Score</p>
        <p style='color:{banner_color}; margin:0'>{banner_label}</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("---")

# ─── 5 Health Score Cards ──────────────────────────────────────
st.subheader("📊 Credit Health Breakdown")

def score_color(score):
    if score >= 70: return "#1a7a4a"
    elif score >= 45: return "#b8860b"
    else: return "#b22222"

def score_label(score):
    if score >= 70: return "Strong"
    elif score >= 45: return "Moderate"
    else: return "Weak"

scores = {
    "💼 Income Stability": score_income,
    "💳 Debt Burden": score_debt,
    "📈 Credit History": score_credit,
    "💰 Repayment Capacity": score_repayment,
    "🛡️ Risk Profile": score_risk
}

cols = st.columns(5)
for col, (label, score) in zip(cols, scores.items()):
    color = score_color(score)
    with col:
        st.markdown(f"""
        <div style='text-align:center; padding:16px; 
        background:{color}15; border-radius:10px; 
        border:1.5px solid {color}'>
            <p style='margin:0; font-size:13px'>{label}</p>
            <h2 style='color:{color}; margin:4px 0'>{score}</h2>
            <p style='color:{color}; margin:0; font-size:12px'>
            {score_label(score)}</p>
        </div>
        """, unsafe_allow_html=True)

st.markdown("---")

# ─── Loan Estimate ─────────────────────────────────────────────
st.subheader("🏦 Loan Estimate")

c1, c2, c3, c4 = st.columns(4)

with c1:
    color = {"APPROVED": "#1a7a4a", 
             "REVIEW": "#b8860b", 
             "REJECTED": "#b22222"}[decision]
    st.markdown(f"""
    <div style='text-align:center; padding:16px; 
    background:{color}15; border-radius:10px; border:1.5px solid {color}'>
        <p style='margin:0; font-size:13px'>Decision</p>
        <h3 style='color:{color}; margin:4px 0'>{decision}</h3>
        <p style='color:{color}; margin:0; font-size:12px'>
        {approval_prob*100:.0f}% approval confidence</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.metric("Maximum Eligible Amount", f"${max_loan:,.0f}",
              delta=f"You requested ${loan_amnt_requested:,}")

with c3:
    st.metric("Predicted Interest Rate", f"{predicted_interest}%")

with c4:
    monthly_emi = (max_loan * (predicted_interest/1200) * 
                   (1 + predicted_interest/1200)**term) / \
                  ((1 + predicted_interest/1200)**term - 1)
    st.metric("Est. Monthly EMI", f"${monthly_emi:,.0f}",
              delta=f"over {term} months")

st.markdown("---")




# ─── Ollama Advisory Report ────────────────────────────────────
st.subheader("🤖 Personal Credit Advisor Report")

with st.spinner("Generating your personalized advisory report..."):
    prompt = f"""
You are a senior credit analyst at a lending company. 
Analyze this applicant's credit profile and write a 
clear, helpful advisory report.

APPLICANT PROFILE:
- Annual Income: ${annual_inc:,}
- Employment Length: {emp_length} years
- Loan Requested: ${loan_amnt_requested:,} for {term} months
- Purpose: {purpose}
- Credit Grade: {grade}
- Debt-to-Income Ratio: {dti}%
- Revolving Credit Utilization: {revol_util}%
- Public Records: {pub_rec}
- Bankruptcies: {pub_rec_bankruptcies}

CREDIT HEALTH SCORES (out of 100):
- Income Stability: {score_income}
- Debt Burden: {score_debt}  
- Credit History: {score_credit}
- Repayment Capacity: {score_repayment}
- Risk Profile: {score_risk}
- Overall Score: {overall_score}

LOAN DECISION: {decision}
- Maximum Eligible Amount: ${max_loan:,}
- Predicted Interest Rate: {predicted_interest}%
- Estimated Monthly EMI: ${monthly_emi:,.0f}

Write a report with these 3 sections:
1. PROFILE SUMMARY (2-3 sentences about their overall 
   financial health)
2. KEY STRENGTHS (2-3 specific strengths with numbers)
3. IMPROVEMENT PLAN (3 specific, actionable steps they 
   can take to improve their score and get better terms)

Be specific, use the actual numbers, keep it non-generic, and write in a 
warm but professional tone. Keep it under 300 words.
"""

    response = ollama.chat(
        model='llama3.2',
        messages=[{'role': 'user', 'content': prompt}]
    )
    
    advisory = response['message']['content']
    st.markdown(advisory)

st.markdown("---")
st.caption("CreditLens uses ML models trained on historical loan data. "
           "This is for educational purposes only and not financial advice.")