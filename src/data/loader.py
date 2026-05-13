import sys
from pathlib import Path

import pandas as pd


def load_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path, index_col=0)
    return df


def print_shape(df: pd.DataFrame) -> None:
    rows, cols = df.shape
    print(f"Shape: {rows:,} rows x {cols} columns")


def print_dtypes(df: pd.DataFrame) -> None:
    print("\nColumn names and data types:")
    width = max(len(c) for c in df.columns)
    for col, dtype in df.dtypes.items():
        print(f"  {col:<{width}}  {dtype}")


def print_summary_stats(df: pd.DataFrame) -> None:
    numeric = df.select_dtypes(include="number")
    if numeric.empty:
        print("\nNo numeric columns found.")
        return
    stats = numeric.agg(["mean", "std", "min", "max"])
    print("\nSummary statistics (numeric columns):")
    print(stats.to_string())


def print_missing(df: pd.DataFrame) -> None:
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("\nNo missing values.")
        return
    pct = (missing / len(df) * 100).round(2)
    report = pd.DataFrame({"missing": missing, "pct": pct})
    report.columns = ["count", "% missing"]
    print(f"\nMissing values ({len(missing)} column(s) affected):")
    print(report.to_string())


def profile(path: str | Path) -> pd.DataFrame:
    df = load_csv(path)
    print_shape(df)
    print_dtypes(df)
    print_summary_stats(df)
    print_missing(df)
    return df


if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else Path("data") / "dataset.csv"
    profile(csv_path)
