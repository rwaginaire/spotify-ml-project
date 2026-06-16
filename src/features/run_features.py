import argparse
import sys
import time
from pathlib import Path

_src = Path(__file__).resolve().parent.parent
if str(_src) not in sys.path:
    sys.path.insert(0, str(_src))

from data.loader import load_csv  # noqa: E402
from features.engineering import create_features, select_features  # noqa: E402

TARGET_COL = "track_genre"


def run(csv_path: str | Path, output_path: str | Path) -> None:
    t0 = time.time()

    df = load_csv(csv_path)
    print(f"Loaded {df.shape[0]:,} rows x {df.shape[1]} columns from {csv_path}")

    featured_df = create_features(df)
    selected, reduced_df = select_features(featured_df)

    # select_features only inspects numeric columns, so the target gets
    # dropped along with the other non-numeric ones — add it back, or the
    # saved CSV would have no label to train a classifier on.
    if TARGET_COL in featured_df.columns and TARGET_COL not in reduced_df.columns:
        reduced_df = reduced_df.copy()
        reduced_df[TARGET_COL] = featured_df[TARGET_COL]

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    reduced_df.to_csv(output_path, index=False)

    elapsed = time.time() - t0

    print(f"\nShape: {df.shape} -> {reduced_df.shape}")
    print(f"\nKept {len(selected)} feature(s):")
    for col in selected:
        print(f"  {col}")
    print(f"\nSaved to: {output_path}")
    print(f"Elapsed: {elapsed:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Engineer and select genre-predictive features.")
    parser.add_argument(
        "csv_path",
        nargs="?",
        default=str(Path("data") / "cleaned.csv"),
        help="Path to cleaned CSV (default: data/cleaned.csv)",
    )
    parser.add_argument(
        "--output",
        default=str(Path("data") / "features.csv"),
        help="Output path for the feature-engineered CSV (default: data/features.csv)",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv_path)
    if not csv_path.exists():
        print(f"Error: file not found — {csv_path}", file=sys.stderr)
        sys.exit(1)

    run(csv_path, args.output)
