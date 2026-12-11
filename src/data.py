from pathlib import Path

import pandas as pd
import pandera.pandas as pa
from sklearn.model_selection import train_test_split

RAW_PATH = Path("data/cs-training.csv")
PROCESSED_DIR = Path("data/processed")
TARGET = "default"

RENAME_MAP = {
    "SeriousDlqin2yrs": "default",
    "RevolvingUtilizationOfUnsecuredLines": "utilization",
    "age": "age",
    "NumberOfTime30-59DaysPastDueNotWorse": "late_30_59",
    "DebtRatio": "debt_ratio",
    "MonthlyIncome": "monthly_income",
    "NumberOfOpenCreditLinesAndLoans": "open_credit_lines",
    "NumberOfTimes90DaysLate": "late_90",
    "NumberRealEstateLoansOrLines": "real_estate_loans",
    "NumberOfTime60-89DaysPastDueNotWorse": "late_60_89",
    "NumberOfDependents": "dependents",
}

FEATURES = [col for col in RENAME_MAP.values() if col != TARGET]
LATE_COLUMNS = ["late_30_59", "late_60_89", "late_90"]

SCHEMA = pa.DataFrameSchema(
    {
        "default": pa.Column(int, pa.Check.isin([0, 1])),
        "age": pa.Column(int, pa.Check.in_range(18, 110)),
        "utilization": pa.Column(float, pa.Check.ge(0)),
        "debt_ratio": pa.Column(float, pa.Check.ge(0)),
        "monthly_income": pa.Column(float, pa.Check.ge(0), nullable=True),
        "dependents": pa.Column(float, pa.Check.ge(0), nullable=True),
        "late_30_59": pa.Column(int, pa.Check.ge(0)),
        "late_60_89": pa.Column(int, pa.Check.ge(0)),
        "late_90": pa.Column(int, pa.Check.ge(0)),
        "open_credit_lines": pa.Column(int, pa.Check.ge(0)),
        "real_estate_loans": pa.Column(int, pa.Check.ge(0)),
    },
    coerce=True,
)


def load_raw(path: str | Path = RAW_PATH) -> pd.DataFrame:
    """Load raw CSV data and standardize column names."""
    return pd.read_csv(path, index_col=0).rename(columns=RENAME_MAP)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, leakage-free row-level cleaning."""
    df = df.drop_duplicates().copy()
    df = df[df["age"] >= 18]

    # 96 and 98 are placeholder codes in the past-due columns
    for col in LATE_COLUMNS:
        df.loc[df[col] >= 90, col] = 0

    # Cap extreme ratios using fixed thresholds to prevent data leakage
    df["utilization"] = df["utilization"].clip(upper=2)
    df["debt_ratio"] = df["debt_ratio"].clip(upper=5)

    return df


def prepare(test_size: float = 0.2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load, clean, validate, and split the dataset."""
    raw_df = load_raw()
    cleaned_df = clean(raw_df)
    validated_df = SCHEMA.validate(cleaned_df)

    train_df, test_df = train_test_split(
        validated_df,
        test_size=test_size,
        stratify=validated_df[TARGET],
        random_state=seed,
    )

    return (
        train_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


if __name__ == "__main__":
    train, test = prepare()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)
