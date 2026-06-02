# CreditLens 🔍

Your personal credit health analyzer - A machine learning-powered loan approval and interest rate prediction system.

## Features
- Loan approval prediction
- Interest rate estimation
- Credit health analysis
- AI-powered insights

## Installation

```bash
pip install -r requirements.txt
```

## Running Locally

```bash
streamlit run app.py
```

## Deployment

This app is deployed on Streamlit Cloud. [Visit the live app](https://creditlens.streamlit.app)

## Technologies
- **Framework**: Streamlit
- **ML Models**: Scikit-learn
- **Data Processing**: Pandas, NumPy
- **AI**: Ollama

## Project Structure
```
CreditLens/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Python dependencies
├── data/
│   ├── LoanTap_cleaned.csv
│   └── LoanTapData.csv
├── models/
│   ├── model_approval.pkl
│   ├── model_interest.pkl
│   ├── scaler.pkl
│   ├── feature_names.pkl
│   └── grade_multipliers.json
└── notebooks/
    ├── stage1_eda.ipynb
    └── stage2_models.ipynb
```

## Author
CreditLens Project
