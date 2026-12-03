"""
Shared helpers for the Credit Default Risk project.

Used by BOTH train_model.py and app.py so that training and prediction
apply exactly the same cleaning / feature engineering.
"""
import numpy as np
import pandas as pd

TARGET = "dlq_2yrs"

# Raw columns exactly as in the dataset
RAW_FEATURES = [
    "rev_util", "age", "late_30_59", "debt_ratio", "monthly_inc",
    "open_credit", "late_90", "real_estate", "late_60_89", "dependents",
]

# Friendly names used in charts and the app
LABELS = {
    "rev_util": "Revolving credit utilisation",
    "age": "Age",
    "late_30_59": "Times 30-59 days late",
    "debt_ratio": "Debt-to-income ratio",
    "monthly_inc": "Monthly income",
    "open_credit": "Open credit lines & loans",
    "late_90": "Times 90+ days late",
    "real_estate": "Real-estate loans/lines",
    "late_60_89": "Times 60-89 days late",
    "dependents": "Number of dependents",
    "total_late": "Total late payments",
    "income_missing": "Income missing/zero (flag)",
    "late_code_flag": "Special late code 96/98 (flag)",
    "income_per_person": "Income per household member",
}

# Values 96 / 98 in the "late" columns are placeholder/error codes, not real counts
LATE_COLS = ["late_30_59", "late_60_89", "late_90"]
LATE_ERROR_CODES = (96, 98)

# Fixed winsorising caps (chosen from the data's distribution, see notes in the report)
CAPS = {"rev_util": 2.0, "debt_ratio": 5.0, "monthly_inc": 30000.0, "late": 15}

# Columns removed after feature-importance / ablation testing (see report)
DROP_COLS = ["real_estate"]


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level cleaning used only on the raw training file."""
    df = df.copy()
    df = df.drop_duplicates()
    df = df.dropna()
    df = df[(df["age"] >= 18)]
    return df.reset_index(drop=True)


def engineer_features(X: pd.DataFrame) -> pd.DataFrame:
    """Stateless cleaning + feature engineering (safe to use inside a Pipeline)."""
    X = X.copy()

    # 1) Flag and neutralise the 96/98 placeholder codes
    X["late_code_flag"] = X[LATE_COLS].isin(LATE_ERROR_CODES).any(axis=1).astype(int)
    for c in LATE_COLS:
        X.loc[X[c].isin(LATE_ERROR_CODES), c] = 0
        X[c] = X[c].clip(0, CAPS["late"])

    # 2) Income-missing flag; debt_ratio is meaningless when income is 0
    X["income_missing"] = (X["monthly_inc"] <= 0).astype(int)
    X.loc[X["income_missing"] == 1, "debt_ratio"] = np.nan

    # 3) Winsorise extreme values
    X["rev_util"] = X["rev_util"].clip(0, CAPS["rev_util"])
    X["debt_ratio"] = X["debt_ratio"].clip(0, CAPS["debt_ratio"])
    X["monthly_inc"] = X["monthly_inc"].clip(0, CAPS["monthly_inc"])

    # 4) Engineered features
    X["total_late"] = X[LATE_COLS].sum(axis=1)
    X["income_per_person"] = X["monthly_inc"] / (X["dependents"] + 1)

    # 5) Fill remaining gaps with sensible constants (median-like, fixed => no leakage)
    X["debt_ratio"] = X["debt_ratio"].fillna(0.35)

    X = X.drop(columns=[c for c in DROP_COLS if c in X.columns])
    return X
