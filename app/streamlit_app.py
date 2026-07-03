import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from features.engineering import create_features  # noqa: E402

DATA_DIR = _ROOT / "data"
MODELS_DIR = _ROOT / "models"
PREDICTIONS_PATH = DATA_DIR / "predictions.csv"
RESULTS_PATH = DATA_DIR / "model_results.json"
CLEANED_PATH = DATA_DIR / "cleaned.csv"
PRODUCTION_MODEL_PATH = MODELS_DIR / "production_model.pkl"
GITHUB_URL = "https://github.com/rwaginaire/spotify-ml-project"

SPOTIFY_GREEN = "#1DB954"
DARK_BG = "#191414"
PLOTLY_TEMPLATE = "plotly_dark"
SEQUENTIAL_SCALE = "Greens"

st.set_page_config(
    page_title="Spotify Genre Classifier",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
    .stApp {{
        background-color: {DARK_BG};
    }}
    [data-testid="stMetricValue"] {{
        color: {SPOTIFY_GREEN};
    }}
    .hero-title {{
        font-size: 2.6rem;
        font-weight: 800;
        color: white;
        margin-bottom: 0;
    }}
    .hero-subtitle {{
        font-size: 1.15rem;
        color: #b3b3b3;
        margin-top: 0.25rem;
    }}
    .badge-grid {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-top: 0.5rem;
    }}
    .callout {{
        background-color: rgba(29, 185, 84, 0.08);
        border-left: 4px solid {SPOTIFY_GREEN};
        padding: 0.8rem 1rem;
        border-radius: 6px;
        margin-bottom: 0.6rem;
        color: #e0e0e0;
    }}
    .app-footer {{
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #333;
        color: #888;
        font-size: 0.85rem;
        text-align: center;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------

@st.cache_data
def load_predictions() -> pd.DataFrame:
    return pd.read_csv(PREDICTIONS_PATH)


@st.cache_data
def load_results() -> dict:
    with open(RESULTS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_cleaned_base() -> pd.DataFrame:
    return pd.read_csv(CLEANED_PATH)


@st.cache_resource
def load_production_model():
    return joblib.load(PRODUCTION_MODEL_PATH)


@st.cache_data
def feature_columns() -> list[str]:
    df = load_predictions()
    drop_cols = {"true_genre", "predicted_genre", "correct", "confidence"}
    return [c for c in df.columns if c not in drop_cols]


def render_header() -> None:
    st.markdown(
        f"""
        <div style="display:flex; align-items:center; gap:0.6rem; margin-bottom:0.5rem;">
            <span style="font-size:2rem;">🎵</span>
            <span style="font-size:1.3rem; font-weight:700; color:white;">
                Spotify Genre Classifier
            </span>
            <span style="margin-left:auto; color:#888; font-size:0.9rem;">
                Portfolio Project
            </span>
        </div>
        <hr style="border-color:#333; margin-top:0; margin-bottom:1.5rem;">
        """,
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    st.markdown(
        f"""
        <div class="app-footer">
            Built by Robin Waginaire &nbsp;•&nbsp;
            <a href="{GITHUB_URL}" style="color:{SPOTIFY_GREEN};">GitHub repo</a>
            &nbsp;•&nbsp; Data: Spotify Tracks Dataset (Kaggle, 114K tracks)
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1 — Project Overview
# ---------------------------------------------------------------------------

def page_overview() -> None:
    results = load_results()
    ds = results["dataset"]
    winner = next(m for m in results["models"] if m["role"] == "winner")
    baseline = next(m for m in results["models"] if m["role"] == "baseline")

    st.markdown(
        '<div class="hero-title">Spotify Genre Classifier</div>'
        '<div class="hero-subtitle">Predicting a track\'s genre from its audio '
        "DNA alone — 114 genres, no artist or title metadata.</div>",
        unsafe_allow_html=True,
    )
    st.write("")

    st.subheader("What this project does")
    st.write(
        "This project builds an end-to-end machine learning pipeline that "
        "classifies Spotify tracks into one of 114 genres using only their "
        "audio features — danceability, energy, tempo, valence, and similar "
        "signals extracted from the audio itself. It covers the full "
        "lifecycle: exploratory data analysis, feature engineering and "
        "selection, comparison across multiple model families, "
        "Optuna-driven hyperparameter tuning, and MLflow experiment tracking."
    )

    st.write("")
    st.subheader("Key numbers")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tracks analyzed", f"{ds['total_rows_raw']:,}")
    c2.metric("Features engineered", f"{ds['features_engineered']} new", f"{ds['features_selected']} selected")
    c3.metric("Test accuracy / AUC", f"{winner['test_accuracy']:.1%}", f"AUC {winner['test_auc']:.3f}")
    lift = (winner["test_accuracy"] - baseline["test_accuracy"]) / baseline["test_accuracy"]
    c4.metric("Improvement over baseline", f"+{lift:.0%}", f"vs {baseline['test_accuracy']:.1%} baseline")

    st.caption(
        f"For reference, random guessing across {ds['num_genres']} balanced "
        f"classes would score ~{1/ds['num_genres']:.1%} accuracy."
    )

    st.write("")
    st.subheader("Tech stack")
    badges = [
        ("Python", "3776AB", "python"),
        ("pandas", "150458", "pandas"),
        ("scikit--learn", "F7931E", "scikitlearn"),
        ("XGBoost", "1DB954", None),
        ("Optuna", "0078D4", None),
        ("MLflow", "0194E2", None),
        ("Streamlit", "FF4B4B", "streamlit"),
        ("Plotly", "3F4F75", "plotly"),
    ]
    badge_html = '<div class="badge-grid">'
    for label, color, logo in badges:
        logo_param = f"&logo={logo}&logoColor=white" if logo else ""
        badge_html += (
            f'<img src="https://img.shields.io/badge/{label}-{color}'
            f'?style=for-the-badge{logo_param}" />'
        )
    badge_html += "</div>"
    st.markdown(badge_html, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 2 — Explore the Data
# ---------------------------------------------------------------------------

def page_explore() -> None:
    results = load_results()
    df = load_predictions()
    feat_cols = feature_columns()

    st.header("Explore the Data")
    st.caption(
        "Built from the held-out test split (22,800 tracks) — the same data "
        "the models were evaluated on."
    )

    st.subheader("Target distribution: track_genre")
    genre_counts = df["true_genre"].value_counts().sort_index()
    fig = px.bar(
        x=genre_counts.index,
        y=genre_counts.values,
        labels={"x": "Genre", "y": "Count"},
        template=PLOTLY_TEMPLATE,
        color_discrete_sequence=[SPOTIFY_GREEN],
    )
    fig.update_layout(xaxis_tickangle=-90, height=400, margin=dict(t=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"{df['true_genre'].nunique()} genres, ~{genre_counts.mean():.0f} "
        "tracks each — the full dataset is perfectly balanced at 1,000/genre; "
        "this test split preserves that balance."
    )

    st.write("")
    st.subheader("Feature distributions")
    selected_feat = st.selectbox("Choose a feature to inspect", feat_cols, index=feat_cols.index("danceability") if "danceability" in feat_cols else 0)
    genre_filter = st.multiselect(
        "Filter by genre (optional)", sorted(df["true_genre"].unique()), default=[]
    )
    plot_df = df if not genre_filter else df[df["true_genre"].isin(genre_filter)]
    fig2 = px.histogram(
        plot_df,
        x=selected_feat,
        color="true_genre" if genre_filter else None,
        nbins=40,
        template=PLOTLY_TEMPLATE,
        color_discrete_sequence=px.colors.sequential.Greens_r,
    )
    fig2.update_layout(height=380, margin=dict(t=10))
    st.plotly_chart(fig2, use_container_width=True)

    st.write("")
    st.subheader("Correlation heatmap")
    corr = plot_df[feat_cols].corr()
    fig3 = px.imshow(
        corr,
        color_continuous_scale=SEQUENTIAL_SCALE,
        zmin=-1,
        zmax=1,
        template=PLOTLY_TEMPLATE,
        aspect="auto",
    )
    fig3.update_layout(height=550, margin=dict(t=10))
    st.plotly_chart(fig3, use_container_width=True)

    st.write("")
    st.subheader("Key findings from EDA")
    for finding in results["eda_findings"]:
        st.markdown(f'<div class="callout">💡 {finding}</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Page 3 — Model Results
# ---------------------------------------------------------------------------

def page_model_results() -> None:
    results = load_results()
    models = results["models"]
    feat_cols = feature_columns()

    st.header("Model Results")

    st.subheader("Model comparison")
    table = pd.DataFrame(models)[["name", "role", "cv_mean", "cv_std", "test_accuracy", "test_auc", "train_time_s"]]
    table.columns = ["Model", "Role", "CV Mean", "CV Std", "Test Accuracy", "Test AUC", "Train Time (s)"]
    st.dataframe(
        table.style.format(
            {"CV Mean": "{:.4f}", "CV Std": "{:.4f}", "Test Accuracy": "{:.4f}", "Test AUC": "{:.4f}"},
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.write("")
    st.subheader("Why XGBoost (tuned) was picked as the winner")
    st.markdown(f'<div class="callout">🏆 {results["winner_rationale"]}</div>', unsafe_allow_html=True)
    st.caption(
        "LightGBM was also tried (including a tuned variant with num_leaves=127) "
        "but scored below the Logistic Regression baseline and was dropped entirely."
    )

    st.write("")
    st.subheader("Feature importance (top 15)")
    importances = results["feature_importance"][:15]
    imp_df = pd.DataFrame(importances, columns=["feature", "importance"]).sort_values("importance")
    fig = px.bar(
        imp_df,
        x="importance",
        y="feature",
        orientation="h",
        template=PLOTLY_TEMPLATE,
        color_discrete_sequence=[SPOTIFY_GREEN],
    )
    fig.update_layout(height=500, margin=dict(t=10), yaxis_title="", xaxis_title="Importance")
    st.plotly_chart(fig, use_container_width=True)

    st.write("")
    st.subheader("Confusion matrix")
    df = load_predictions()
    all_genres = sorted(df["true_genre"].unique())
    default_genres = all_genres[:15]
    chosen = st.multiselect("Genres to include (114 at once is unreadable — pick a subset)", all_genres, default=default_genres)
    if chosen:
        subset = df[df["true_genre"].isin(chosen) & df["predicted_genre"].isin(chosen)]
        cm = pd.crosstab(subset["true_genre"], subset["predicted_genre"]).reindex(index=chosen, columns=chosen, fill_value=0)
        fig_cm = px.imshow(
            cm,
            color_continuous_scale=SEQUENTIAL_SCALE,
            template=PLOTLY_TEMPLATE,
            labels=dict(x="Predicted", y="True", color="Count"),
            aspect="auto",
        )
        fig_cm.update_layout(height=550, margin=dict(t=10))
        st.plotly_chart(fig_cm, use_container_width=True)
    else:
        st.info("Pick at least one genre above to render the confusion matrix.")

    st.write("")
    st.divider()
    st.subheader("🎛️ Try it yourself")
    st.caption(
        "Adjust the audio features below and the production model "
        "(tuned XGBoost) will predict a genre in real time."
    )

    base_df = load_cleaned_base()
    model = load_production_model()

    col1, col2, col3 = st.columns(3)
    with col1:
        danceability = st.slider("Danceability", 0.0, 1.0, 0.65)
        energy = st.slider("Energy", 0.0, 1.0, 0.55)
        valence = st.slider("Valence", 0.0, 1.0, 0.5)
        acousticness = st.slider("Acousticness", 0.0, 1.0, 0.2)
    with col2:
        speechiness = st.slider("Speechiness", 0.0, 1.0, 0.05)
        instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.05)
        liveness = st.slider("Liveness", 0.0, 1.0, 0.15)
        loudness = st.slider("Loudness (dB)", -60.0, 0.0, -8.0)
    with col3:
        tempo = st.slider("Tempo (BPM)", 0.0, 250.0, 120.0)
        key = st.selectbox("Key", list(range(-1, 12)), index=1)
        mode = st.selectbox("Mode", ["Major", "Minor"], index=0)
        time_signature = st.selectbox("Time signature", [3, 4, 5, 6, 7], index=1)

    if st.button("Predict genre", type="primary"):
        new_row = base_df.iloc[[0]].copy()
        new_row["danceability"] = danceability
        new_row["energy"] = energy
        new_row["valence"] = valence
        new_row["acousticness"] = acousticness
        new_row["speechiness"] = speechiness
        new_row["instrumentalness"] = instrumentalness
        new_row["liveness"] = liveness
        new_row["loudness"] = loudness
        new_row["tempo"] = tempo
        new_row["key"] = key
        new_row["mode"] = 1 if mode == "Major" else 0
        new_row["time_signature"] = time_signature

        combined = pd.concat([base_df, new_row], ignore_index=True)
        engineered = create_features(combined)
        live_row = engineered.iloc[[-1]][feat_cols]

        proba = model.predict_proba(live_row)[0]
        # model.classes_ are integers (0-113) since training used LabelEncoder;
        # decode back to genre strings using the same alphabetical sort order.
        genre_labels = sorted(load_predictions()["true_genre"].unique())
        top5_idx = proba.argsort()[::-1][:5]

        predicted_genre = genre_labels[top5_idx[0]]
        st.success(f"Predicted genre: **{predicted_genre}**  (confidence: {proba[top5_idx[0]]:.1%})")

        top5_df = pd.DataFrame({
            "genre": [genre_labels[i] for i in top5_idx],
            "probability": [proba[i] for i in top5_idx],
        })
        fig_pred = px.bar(
            top5_df.sort_values("probability"),
            x="probability", y="genre", orientation="h",
            template=PLOTLY_TEMPLATE,
            color_discrete_sequence=[SPOTIFY_GREEN],
        )
        fig_pred.update_layout(height=300, margin=dict(t=10), yaxis_title="", xaxis_title="Probability")
        st.plotly_chart(fig_pred, use_container_width=True)


# ---------------------------------------------------------------------------
# Page 4 — How I Built This
# ---------------------------------------------------------------------------

def page_how_built() -> None:
    st.header("How I Built This")

    st.subheader("Architecture")
    st.graphviz_chart(
        """
        digraph {
            rankdir=LR;
            node [shape=box, style="rounded,filled", fontname="Helvetica", fontcolor=white, color="#1DB954", fillcolor="#1f2c24"];
            edge [color="#888888"];

            raw [label="Raw CSV\\n(Kaggle, 114K tracks)"];
            quality [label="Data Quality Gate\\nsrc/data/quality.py"];
            clean [label="Cleaning\\nsrc/data/cleaner.py"];
            features [label="Feature Engineering\\nsrc/features/engineering.py"];
            select [label="Feature Selection\\n(correlation + variance)"];
            compare [label="Model Comparison\\nLR, RF, XGBoost, LinearSVC"];
            tune [label="Optuna Tuning\\n30 trials, 5-fold CV"];
            mlflow [label="MLflow Tracking\\nsrc/models/run_training.py"];
            prod [label="Production Model\\nXGBoost (tuned)"];
            app [label="Streamlit App\\n(this app)"];

            raw -> quality -> clean -> features -> select -> compare -> tune -> mlflow -> prod -> app;
        }
        """
    )

    st.write("")
    st.subheader("Build timeline")
    timeline = [
        ("1. Exploratory Data Analysis", "Profiled 114,000 tracks across 114 perfectly balanced genres; found loudness/energy (r=0.76) and energy/acousticness (r=-0.73) correlations, and identified tempo/loudness/key as the strongest single predictors."),
        ("2. Feature Engineering", "Built 9 new features (domain-specific, statistical, and interaction terms). Dropped duration_ms and popularity entirely — track length carries no genre signal, and popularity reflects play counts rather than audio characteristics."),
        ("3. Feature Selection", "Built a correlation + variance filter. Caught a real bug: tempo, key, and time_signature were on a different numeric scale than the [0,1]-bounded audio features, which let them dominate the variance filter regardless of actual genre relevance — fixed by min-max scaling them first."),
        ("4. Baseline Model", "Logistic Regression: 15.5% test accuracy, 0.858 AUC — the floor every later model is compared against."),
        ("5. Model Comparison", "Compared Random Forest, XGBoost, LightGBM, and LinearSVC. LightGBM underperformed even after tuning and was dropped. XGBoost was chosen over the slightly higher-scoring Random Forest for its 3x faster training time."),
        ("6. Hyperparameter Tuning", "Used Optuna (30 trials, 5-fold CV, tuned on a stratified subsample for speed) to tune XGBoost. First attempt used too wide a reg_alpha range and tanked accuracy below random chance for some trials — diagnosed from the trial log and fixed by narrowing the search space."),
        ("7. Experiment Tracking", "Wired up MLflow to log params, train/test metrics, and model artifacts for every run, surfacing a meaningful train/test accuracy gap (47% vs 23%) worth monitoring."),
        ("8. This App", "Built a Streamlit portfolio site to showcase the pipeline, results, and a live prediction demo."),
    ]
    for title, desc in timeline:
        with st.expander(title):
            st.write(desc)

    st.write("")
    st.subheader("Key decisions and lessons learned")
    lessons = [
        "**Scale matters for variance-based feature selection.** Features on a wider numeric range (raw tempo, key) will always look 'higher variance' than [0,1]-bounded features, regardless of actual predictive value — normalize before filtering, not after.",
        "**Speed is a legitimate model-selection criterion, not just accuracy.** XGBoost was picked over a slightly more accurate Random Forest because it trained 3x faster — and tuning later closed the accuracy gap anyway.",
        "**A wide hyperparameter search space can actively destroy a model.** An L1 regularization (reg_alpha) range of 0-100 drove several Optuna trials to near-random-chance accuracy. Reading the trial log, not just the final score, was what caught it.",
        "**Watch train/test gaps, not just test scores.** Logging train metrics alongside test metrics in MLflow surfaced a 2x train/test accuracy gap on the tuned model that test-only reporting had been hiding.",
    ]
    for lesson in lessons:
        html_lesson = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", lesson)
        st.markdown(f'<div class="callout">📌 {html_lesson}</div>', unsafe_allow_html=True)

    st.write("")
    st.subheader("Source code")
    st.link_button("View on GitHub", GITHUB_URL)


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------

PAGES = {
    "Project Overview": page_overview,
    "Explore the Data": page_explore,
    "Model Results": page_model_results,
    "How I Built This": page_how_built,
}

with st.sidebar:
    st.markdown("### 🎵 Navigation")
    selected_page = st.radio("Go to", list(PAGES.keys()), label_visibility="collapsed")
    st.divider()
    st.caption("Spotify Genre Classifier")
    st.caption("114-class audio-based genre prediction")
    st.link_button("⭐ GitHub repo", GITHUB_URL, use_container_width=True)

render_header()
PAGES[selected_page]()
render_footer()
