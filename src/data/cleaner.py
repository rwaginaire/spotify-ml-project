import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _drop_high_null_columns(
    df: pd.DataFrame, threshold: float = 0.5
) -> tuple[pd.DataFrame, list[str]]:
    null_rates = df.isnull().mean()
    to_drop = null_rates[null_rates > threshold].index.tolist()
    return df.drop(columns=to_drop), to_drop


def _handle_nulls(
    df: pd.DataFrame,
    target_col: str | None,
    time_series: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    log: dict[str, Any] = {}

    if target_col and target_col in df.columns:
        before = len(df)
        df = df.dropna(subset=[target_col])
        dropped = before - len(df)
        if dropped:
            log["target_null_rows_dropped"] = dropped

    if time_series:
        # ffill propagates last valid value forward; bfill covers leading nulls
        df = df.ffill().bfill()
        log["null_strategy"] = "forward-fill + back-fill"
    else:
        before = len(df)
        df = df.dropna()
        log["null_rows_dropped"] = before - len(df)
        log["null_strategy"] = "drop rows with any null"

    return df, log


def _remove_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    before = len(df)
    df = df.drop_duplicates(keep="first")
    return df, before - len(df)


def _convert_dtypes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    conversions: dict[str, str] = {}

    for col in df.select_dtypes(include="object").columns:
        converted = pd.to_numeric(df[col], errors="coerce")
        all_parsed = converted.notna().sum() == df[col].notna().sum()

        if all_parsed and converted.notna().any():
            # Use int64 only when every value is whole and there are no nulls
            no_nulls = converted.notna().all()
            all_whole = (converted.dropna() % 1 == 0).all()
            if no_nulls and all_whole:
                df[col] = converted.astype("int64")
                conversions[col] = "object → int64"
            else:
                df[col] = converted.astype("float64")
                conversions[col] = "object → float64"
        else:
            # Keep as string; preserve NaN as NaN (not the string "nan")
            df[col] = df[col].where(df[col].isna(), df[col].astype(str))

    # Normalise already-numeric columns to canonical types
    for col in df.select_dtypes(include="number").columns:
        if col in conversions:
            continue
        if pd.api.types.is_float_dtype(df[col]):
            df[col] = df[col].astype("float64")
        elif pd.api.types.is_integer_dtype(df[col]):
            df[col] = df[col].astype("int64")

    return df, conversions


def _print_cleaning_summary(
    original_rows: int,
    cleaned_rows: int,
    cleaning: dict[str, Any],
) -> None:
    print(f"\n{'='*60}")
    print("  Cleaning Summary")
    print(f"{'='*60}")
    print(f"  Rows:        {original_rows:>10,}  →  {cleaned_rows:,}")
    print(f"  Removed:     {original_rows - cleaned_rows:>10,}")
    print(f"  Null strategy: {cleaning.get('null_strategy', 'n/a')}")

    if cleaning.get("target_null_rows_dropped"):
        print(f"  Target null rows dropped:  {cleaning['target_null_rows_dropped']:,}")
    if cleaning.get("null_rows_dropped"):
        print(f"  Null rows dropped:         {cleaning['null_rows_dropped']:,}")
    if cleaning.get("duplicates_removed"):
        print(f"  Duplicate rows removed:    {cleaning['duplicates_removed']:,}")
    if cleaning.get("columns_dropped"):
        print(f"  High-null columns dropped: {cleaning['columns_dropped']}")
    if cleaning.get("dtype_conversions"):
        print("  Dtype conversions:")
        for col, change in cleaning["dtype_conversions"].items():
            print(f"    {col}: {change}")
    print()


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def clean_data(
    df: pd.DataFrame,
    target_col: str | None = None,
    time_series: bool = False,
    output_path: str | Path = Path("data") / "cleaned.csv",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean a DataFrame and run the data quality gate on the result.

    Steps (in order):
    1. Drop columns with > 50% nulls.
    2. Drop rows where target is null (if ``target_col`` given).
    3. Fill remaining nulls via forward/back-fill (time series) or drop rows.
    4. Drop exact duplicate rows, keeping first occurrence.
    5. Convert dtypes: object columns that parse cleanly become int64/float64;
       remaining objects become strings; existing numeric columns are
       normalised to int64/float64.
    6. Save cleaned CSV to ``output_path``.
    7. Run the quality gate and return results.

    Parameters
    ----------
    df:
        Raw input DataFrame.
    target_col:
        Name of the target column — rows with a null target are always dropped.
    time_series:
        If True, use forward/back-fill instead of dropping null rows.
    output_path:
        Destination for the cleaned CSV (default: ``data/cleaned.csv``).

    Returns
    -------
    tuple[pd.DataFrame, dict]
        The cleaned DataFrame and the quality-gate report dict.
        The report includes an extra ``"cleaning"`` key with per-step counts.
    """
    try:
        from data.quality import check_data_quality
    except ImportError:
        from quality import check_data_quality  # type: ignore[no-redef]

    # 1. Drop columns with > 50% nulls
    df, dropped_cols = _drop_high_null_columns(df)

    # 2 & 3. Handle row nulls
    df, null_log = _handle_nulls(df, target_col, time_series)

    # 4. Remove duplicates
    df, dupes_removed = _remove_duplicates(df)

    # 5. Normalise dtypes
    df, dtype_conversions = _convert_dtypes(df)

    df = df.reset_index(drop=True)

    # 6. Save
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    # 7. Quality gate
    quality_result = check_data_quality(df, target_col=target_col)
    quality_result["cleaning"] = {
        "columns_dropped": dropped_cols,
        "duplicates_removed": dupes_removed,
        "dtype_conversions": dtype_conversions,
        **null_log,
    }

    return df, quality_result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Allow running directly: python src/data/cleaner.py
    _src = Path(__file__).resolve().parent.parent
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

    from data.quality import _print_report  # noqa: E402

    parser = argparse.ArgumentParser(description="Clean a raw CSV and run the quality gate.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(Path("data") / "dataset.csv"),
        help="Path to raw CSV (default: data/dataset.csv)",
    )
    parser.add_argument("--target", default=None, help="Target column name")
    parser.add_argument(
        "--time-series",
        action="store_true",
        help="Use forward/back-fill instead of dropping null rows",
    )
    parser.add_argument(
        "--output",
        default=str(Path("data") / "cleaned.csv"),
        help="Output path for cleaned CSV (default: data/cleaned.csv)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        print(f"Error: file not found — {csv_path}", file=sys.stderr)
        sys.exit(1)

    raw_df = pd.read_csv(csv_path)
    original_rows = len(raw_df)
    print(f"Loaded {original_rows:,} rows from {csv_path}")

    cleaned_df, report = clean_data(
        raw_df,
        target_col=args.target,
        time_series=args.time_series,
        output_path=args.output,
    )

    _print_cleaning_summary(original_rows, len(cleaned_df), report["cleaning"])
    _print_report(report)
    print(f"Cleaned data saved to: {args.output}")

    sys.exit(0 if report["success"] else 1)
