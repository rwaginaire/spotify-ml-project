import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Avoid division-by-zero when a source feature (acousticness, instrumentalness)
# is exactly 0.0, which happens often in this dataset.
_EPS = 1e-6


# ---------------------------------------------------------------------------
# Domain-specific features
# ---------------------------------------------------------------------------

def _add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    # instrumentalness is "no vocals" — flipping it to "has vocals" makes the
    # vocal-driven genres (hip-hop, r-n-b, k-pop) directly comparable to the
    # instrumental ones (classical, ambient, new-age) on the same scale.
    df["vocal_presence"] = 1 - df["instrumentalness"]

    # EDA found tempo to be one of the strongest single predictors of genre,
    # but the relationship is non-linear (genres cluster around tempo ranges
    # rather than scaling linearly with it) — binning into classical tempo
    # markings lets a model split on "type of tempo" instead of a raw number.
    df["tempo_bucket"] = pd.cut(
        df["tempo"],
        bins=[0, 90, 120, 150, np.inf],
        labels=["slow", "medium", "fast", "very_fast"],
        include_lowest=True,  # tempo == 0 means "not detected", same convention as key == -1
    )

    # Key alone (pitch class) and mode alone (major/minor) are weak signals,
    # but together they describe the actual key signature a track was
    # written in (e.g. "minor" keys skew towards metal/blues, "major" towards
    # pop/disney) — combining them avoids forcing a tree to split on both
    # columns separately to recover this relationship.
    df["key_signature"] = (
        df["key"].astype(str) + "_" + df["mode"].map({1: "major", 0: "minor"})
    )

    return df


# ---------------------------------------------------------------------------
# Statistical features
# ---------------------------------------------------------------------------

def _add_statistical_features(df: pd.DataFrame) -> pd.DataFrame:
    # loudness (dB) and energy are highly correlated (r = 0.76 per EDA) —
    # standardizing loudness puts it on a comparable scale to the other
    # [0, 1]-bounded audio features instead of a [-60, 0] dB range. The raw
    # column is dropped right after — it carries the same information, just
    # unscaled, so keeping both would only get one of them caught by the
    # correlation filter anyway.
    df["loudness_zscore"] = (df["loudness"] - df["loudness"].mean()) / df["loudness"].std()
    df = df.drop(columns=["loudness"])

    return df


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------

def _normalize_scale(df: pd.DataFrame) -> pd.DataFrame:
    # tempo (~0-250 bpm), key (-1 to 11, pitch class) and time_signature
    # (3-7) sit on a different scale than the rest of the [0, 1]-bounded
    # audio features — left raw, they'd dominate any later variance-based
    # feature selection regardless of how genre-relevant they actually are.
    # Min-max scale them to match (-1 for "no key detected" naturally maps
    # to 0, the same convention as tempo == 0 meaning "not detected").
    for col in ["tempo", "key", "time_signature"]:
        df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

    # sonic_intensity and speech_instrumental_ratio are ratios that spike
    # towards huge values whenever their denominator is near-zero — clip the
    # long tail at the 99th percentile before min-max scaling, so a handful
    # of extreme tracks don't compress the rest of the distribution to ~0.
    for col in ["sonic_intensity", "speech_instrumental_ratio"]:
        df[col] = df[col].clip(upper=df[col].quantile(0.99))
        df[col] = (df[col] - df[col].min()) / (df[col].max() - df[col].min())

    return df


# ---------------------------------------------------------------------------
# Interaction features (product / ratio of two related columns)
# ---------------------------------------------------------------------------

def _add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    # energy and acousticness are strongly anti-correlated (r = -0.73) but
    # not perfectly so — the ratio isolates the "electronic/produced vs.
    # organic/acoustic" axis that neither feature captures cleanly alone
    # (e.g. metal and edm score high, classical and folk score low).
    df["sonic_intensity"] = df["energy"] / (df["acousticness"] + _EPS)

    # Dance genres (house, disco, reggaeton) need both rhythmic suitability
    # AND energetic delivery; a calm waltz can be danceable without being
    # energetic, and a chaotic track can be energetic without being
    # danceable — the product only scores high when both align.
    df["groove"] = df["danceability"] * df["energy"]

    # "Mood" genres split along both positivity and intensity at once: happy
    # genres (party, happy) are high on both, sad/ambient genres are low on
    # both, and e.g. aggressive-but-negative genres (metal, grindcore) would
    # be missed by valence or energy alone.
    df["mood_energy"] = df["valence"] * df["energy"]

    # speechiness vs. instrumentalness directly distinguishes spoken-word /
    # rap-like genres from purely instrumental ones; the ratio amplifies the
    # contrast far more than looking at either column in isolation.
    df["speech_instrumental_ratio"] = df["speechiness"] / (df["instrumentalness"] + _EPS)

    # Genres like classical, new-age, and ambient are defined by being BOTH
    # acoustic AND instrumental at once — the product is near-zero unless a
    # track scores high on both, which neither feature guarantees alone.
    df["acoustic_instrumental"] = df["acousticness"] * df["instrumentalness"]

    return df


# ---------------------------------------------------------------------------
# Feature selection
# ---------------------------------------------------------------------------

def _drop_correlated_features(
    df: pd.DataFrame, threshold: float
) -> tuple[list[str], dict[str, str]]:
    numeric_cols = df.select_dtypes(include="number").columns.tolist()
    # A constant column has undefined (NaN) correlation with everything;
    # treat that as "not correlated" here — it gets caught by the variance
    # filter instead.
    corr = df[numeric_cols].corr().abs().fillna(0)

    kept: list[str] = []
    dropped: dict[str, str] = {}

    for col in numeric_cols:
        if not kept:
            kept.append(col)
            continue

        # Compare against already-kept columns only, so the *first* of any
        # correlated group survives and later duplicates are dropped against it.
        worst = corr.loc[col, kept].idxmax()
        worst_corr = corr.loc[col, worst]

        if worst_corr > threshold:
            dropped[col] = f"correlated with '{worst}' (r={worst_corr:.2f})"
        else:
            kept.append(col)

    return kept, dropped


def _drop_low_variance_features(
    df: pd.DataFrame,
    columns: list[str],
    variance_ratio: float,
    protected: set[str],
) -> tuple[list[str], dict[str, str]]:
    variances = df[columns].var()
    overall_variance = variances.mean()
    variance_threshold = variance_ratio * overall_variance

    kept = [
        col for col in columns
        if col in protected or variances[col] >= variance_threshold
    ]
    dropped = {
        col: f"variance {variances[col]:.4g} below threshold {variance_threshold:.4g}"
        for col in columns
        if col not in kept
    }
    return kept, dropped


def _log_dropped_features(dropped: dict[str, str], reason: str) -> None:
    if not dropped:
        print(f"No features dropped ({reason}).")
        return
    print(f"Dropped {len(dropped)} feature(s) ({reason}):")
    for col, detail in dropped.items():
        print(f"  {col}: {detail}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def select_features(
    df: pd.DataFrame,
    correlation_threshold: float = 0.95,
    variance_threshold_ratio: float = 0.01,
    protected_features: tuple[str, ...] = ("tempo", "time_signature"),
) -> tuple[list[str], pd.DataFrame]:
    """Select numeric features by removing redundant and near-constant columns.

    Steps:
    1. Compute the absolute correlation matrix of all numeric features and
       drop any feature correlated above ``correlation_threshold`` with an
       earlier (already-kept) feature.
    2. Compute the variance of each remaining feature and drop any feature
       whose variance falls below ``variance_threshold_ratio`` times the
       average variance across those features — except ``protected_features``,
       which are domain-known to matter for genre and are kept regardless of
       where they happen to fall against the (somewhat arbitrary) threshold.

    Parameters
    ----------
    df:
        Input DataFrame (typically the output of ``create_features``).
    correlation_threshold:
        Absolute correlation above which the later of two features is
        dropped (default: 0.95).
    variance_threshold_ratio:
        Fraction of the mean feature variance below which a feature is
        considered near-constant and dropped (default: 0.01).
    protected_features:
        Feature names exempt from the variance filter (default: ``tempo``,
        ``time_signature``).

    Returns
    -------
    tuple[list[str], pd.DataFrame]
        The selected feature names and the DataFrame reduced to those columns.
    """
    kept, corr_dropped = _drop_correlated_features(df, correlation_threshold)
    _log_dropped_features(corr_dropped, "high correlation")

    selected, variance_dropped = _drop_low_variance_features(
        df, kept, variance_threshold_ratio, set(protected_features)
    )
    _log_dropped_features(variance_dropped, "low variance")

    return selected, df[selected]


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer genre-predictive features on top of the raw Spotify audio columns.

    Drops `duration_ms` and `popularity` — neither carries genre signal, and
    `popularity` would otherwise act as a confound (some genres simply trend
    more popular than others) — then adds 9 new features across three
    categories:
    - Domain-specific: vocal_presence, tempo_bucket, key_signature
    - Statistical: loudness_zscore
    - Interactions: sonic_intensity, groove, mood_energy,
      speech_instrumental_ratio, acoustic_instrumental

    `tempo` and `time_signature` are min-max scaled to `[0, 1]` so they sit
    on the same scale as the rest of the audio features. `sonic_intensity`
    and `speech_instrumental_ratio` are clipped at the 99th percentile and
    min-max scaled too, since they're unbounded ratios that spike when their
    denominator is near-zero.

    Parameters
    ----------
    df:
        Cleaned input DataFrame. Must contain the standard Spotify audio
        feature columns (energy, acousticness, danceability, valence,
        speechiness, instrumentalness, loudness, tempo, key, mode,
        time_signature).

    Returns
    -------
    pd.DataFrame
        A new DataFrame containing the original columns (minus `duration_ms`
        and `popularity`) plus the engineered features. The input DataFrame
        is not modified.
    """
    df = df.copy()
    df = df.drop(columns=["duration_ms", "popularity"])
    df = _add_domain_features(df)
    df = _add_statistical_features(df)
    df = _add_interaction_features(df)
    df = _normalize_scale(df)
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _src = Path(__file__).resolve().parent.parent
    if str(_src) not in sys.path:
        sys.path.insert(0, str(_src))

    from data.loader import load_csv  # noqa: E402

    parser = argparse.ArgumentParser(description="Engineer genre-predictive features on cleaned data.")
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

    raw_df = load_csv(csv_path)
    print(f"Loaded {len(raw_df):,} rows, {raw_df.shape[1]} columns from {csv_path}")

    new_cols_before = set(raw_df.columns)
    featured_df = create_features(raw_df)
    new_cols = [c for c in featured_df.columns if c not in new_cols_before]

    print(f"\nEngineered {len(new_cols)} new feature(s):")
    for col in new_cols:
        print(f"  {col}")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    featured_df.to_csv(output_path, index=False)

    print(f"\nShape: {raw_df.shape} -> {featured_df.shape}")
    print(f"Saved to: {output_path}")
