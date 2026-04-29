import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


# ---------------------------------------------------------------------------
# Individual checks
# ---------------------------------------------------------------------------

def _check_schema(
    df: pd.DataFrame,
    required_columns: dict[str, str] | None,
) -> tuple[list[str], list[str]]:
    failures, warnings = [], []
    if not required_columns:
        return failures, warnings

    for col, expected_dtype in required_columns.items():
        if col not in df.columns:
            failures.append(f"Missing required column: '{col}'")
        elif expected_dtype:
            actual = str(df[col].dtype)
            if actual != expected_dtype:
                warnings.append(
                    f"Column '{col}' dtype is '{actual}', expected '{expected_dtype}'"
                )
    return failures, warnings


def _check_row_count(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    failures, warnings = [], []
    n = len(df)
    if n < 100:
        failures.append(f"Row count {n:,} is below minimum threshold of 100")
    elif n < 1_000:
        warnings.append(f"Row count {n:,} is below recommended threshold of 1,000")
    return failures, warnings


def _check_null_rates(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    failures, warnings = [], []
    for col, rate in df.isnull().mean().items():
        pct = rate * 100
        if rate > 0.5:
            failures.append(f"Column '{col}' has {pct:.1f}% nulls (critical threshold: 50%)")
        elif rate > 0.2:
            warnings.append(f"Column '{col}' has {pct:.1f}% nulls (warning threshold: 20%)")
    return failures, warnings


def _check_value_ranges(
    df: pd.DataFrame,
    numeric_bounds: dict[str, tuple] | None,
) -> tuple[list[str], list[str]]:
    failures, warnings = [], []
    numeric_cols = df.select_dtypes(include="number").columns

    # Explicit user-supplied bounds
    if numeric_bounds:
        for col, (lo, hi) in numeric_bounds.items():
            if col not in df.columns:
                continue
            series = df[col].dropna()
            if lo is not None and (n := int((series < lo).sum())):
                failures.append(
                    f"Column '{col}' has {n:,} value(s) below minimum bound {lo}"
                )
            if hi is not None and (n := int((series > hi).sum())):
                failures.append(
                    f"Column '{col}' has {n:,} value(s) above maximum bound {hi}"
                )

    # Heuristic checks
    _count_kw = {"count", "num", "qty", "quantity"}
    _pct_kw = {"pct", "percent", "rate", "ratio", "proba", "prob"}

    for col in numeric_cols:
        col_parts = set(col.lower().replace("-", "_").split("_"))
        series = df[col].dropna()
        if series.empty:
            continue

        if col_parts & _count_kw:
            if (n := int((series < 0).sum())):
                failures.append(
                    f"Column '{col}' (count-like) has {n:,} negative value(s)"
                )

        if col_parts & _pct_kw:
            # Detect whether the scale is [0, 1] or [0, 100]
            upper = 1.0 if series.max() <= 1.0 else 100.0
            if (n := int((series > upper).sum())):
                warnings.append(
                    f"Column '{col}' (percentage-like) has {n:,} value(s) exceeding {upper}"
                )

        # Extreme outliers: beyond 10× IQR fence
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            fence_lo, fence_hi = q1 - 10 * iqr, q3 + 10 * iqr
            if (n := int(((series < fence_lo) | (series > fence_hi)).sum())):
                warnings.append(
                    f"Column '{col}' has {n:,} extreme outlier(s) beyond 10× IQR fence"
                )

    return failures, warnings


def _check_target_distribution(
    df: pd.DataFrame,
    target_col: str | None,
) -> tuple[list[str], list[str]]:
    failures, warnings = [], []
    if not target_col:
        return failures, warnings

    if target_col not in df.columns:
        failures.append(f"Target column '{target_col}' not found in DataFrame")
        return failures, warnings

    series = df[target_col].dropna()
    n_classes = series.nunique()

    if n_classes < 2:
        failures.append(
            f"Target '{target_col}' has only {n_classes} unique class — need at least 2"
        )
        return failures, warnings

    class_freqs = series.value_counts(normalize=True)

    for cls, freq in class_freqs.items():
        if freq < 0.05:
            failures.append(
                f"Target class '{cls}' represents only {freq*100:.1f}% of data (minimum: 5%)"
            )

    majority_pct = class_freqs.max() * 100
    if majority_pct > 80:
        warnings.append(
            f"Target '{target_col}' is imbalanced — majority class is {majority_pct:.1f}% of data"
        )

    return failures, warnings


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def check_data_quality(
    df: pd.DataFrame,
    required_columns: dict[str, str] | None = None,
    numeric_bounds: dict[str, tuple] | None = None,
    target_col: str | None = None,
) -> dict[str, Any]:
    """Run 5 data quality checks and return a structured report.

    Parameters
    ----------
    df:
        Input DataFrame.
    required_columns:
        ``{column_name: expected_dtype}`` map. Use ``None`` as the dtype value
        to check existence only, e.g. ``{"id": None, "label": "int64"}``.
    numeric_bounds:
        ``{column_name: (min, max)}`` map. Use ``None`` for an open bound,
        e.g. ``{"age": (0, 120), "salary": (0, None)}``.
    target_col:
        Name of the classification target column.

    Returns
    -------
    dict
        ``success``    – True only when there are zero failures.
        ``failures``   – List of critical error strings.
        ``warnings``   – List of non-critical concern strings.
        ``statistics`` – Counts and summary metadata about the dataset.
    """
    all_failures: list[str] = []
    all_warnings: list[str] = []

    checks = [
        _check_schema(df, required_columns),
        _check_row_count(df),
        _check_null_rates(df),
        _check_value_ranges(df, numeric_bounds),
        _check_target_distribution(df, target_col),
    ]
    for f, w in checks:
        all_failures += f
        all_warnings += w

    null_by_col = df.isnull().sum()
    statistics: dict[str, Any] = {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "total_null_cells": int(null_by_col.sum()),
        "total_nulls_by_column": null_by_col[null_by_col > 0].to_dict(),
        "numeric_columns": int(df.select_dtypes(include="number").shape[1]),
        "categorical_columns": int(
            df.select_dtypes(include=["object", "category"]).shape[1]
        ),
        "duplicate_rows": int(df.duplicated().sum()),
    }

    return {
        "success": len(all_failures) == 0,
        "failures": all_failures,
        "warnings": all_warnings,
        "statistics": statistics,
    }


def _print_report(report: dict[str, Any]) -> None:
    status = "PASSED" if report["success"] else "FAILED"
    print(f"\n{'='*60}")
    print(f"  Data Quality Gate: {status}")
    print(f"{'='*60}")

    stats = report["statistics"]
    print(
        f"\nDataset: {stats['total_rows']:,} rows, {stats['total_columns']} columns, "
        f"{stats['duplicate_rows']:,} duplicate row(s), "
        f"{stats['total_null_cells']:,} null cell(s)"
    )

    if report["failures"]:
        print(f"\nFailures ({len(report['failures'])}):")
        for msg in report["failures"]:
            print(f"  [FAIL] {msg}")

    if report["warnings"]:
        print(f"\nWarnings ({len(report['warnings'])}):")
        for msg in report["warnings"]:
            print(f"  [WARN] {msg}")

    if not report["failures"] and not report["warnings"]:
        print("\n  All checks passed with no warnings.")

    print()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run data quality checks on a CSV file.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(Path("data") / "dataset.csv"),
        help="Path to the CSV file (default: data/dataset.csv)",
    )
    parser.add_argument("--target", default=None, help="Name of the classification target column")
    parser.add_argument("--json", dest="as_json", action="store_true", help="Print report as JSON")
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        print(f"Error: file not found — {csv_path}", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(csv_path)
    report = check_data_quality(df, target_col=args.target)

    if args.as_json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_report(report)

    sys.exit(0 if report["success"] else 1)
