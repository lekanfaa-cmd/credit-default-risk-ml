"""Single source of truth for column names and feature groups."""

ID_COL = "applicant_id"
DATE_COL = "application_date"
TARGET = "default_12m"

NUMERIC_RAW = [
    "annual_income",
    "employment_years",
    "loan_amount",
    "term_months",
    "interest_rate",
    "installment",
    "credit_score",
    "num_credit_lines",
    "credit_utilization",
    "delinquencies_2y",
    "months_since_last_delinquency",
    "inquiries_6m",
    "existing_monthly_debt",
]
CATEGORICAL = ["education", "home_ownership", "loan_purpose"]

# Kept in the data for fairness auditing ONLY. Never used as model inputs.
AUDIT_ONLY = ["age", "region"]

ENGINEERED = [
    "debt_to_income",
    "loan_to_income",
    "payment_to_income",
    "log_income",
    "log_loan_amount",
    "has_delinquency",
    "utilization_x_dti",
]

MODEL_INPUTS = NUMERIC_RAW + CATEGORICAL
ALL_COLUMNS = [ID_COL, DATE_COL, *AUDIT_ONLY, *MODEL_INPUTS, TARGET]
