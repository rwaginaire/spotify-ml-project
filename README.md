# Spotify ML Project

Multi-class genre classification across 114 music genres using audio features.

## Project Structure

```
src/data/       — loading, quality gate, cleaning pipeline
src/features/   — feature engineering
src/models/     — training and prediction
app/            — FastAPI API + Streamlit dashboard
tests/          — unit tests
notebooks/      — EDA
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```

## Exploratory Data Analysis

**Dataset:** 114,000 rows × 20 columns:
- 14 numerical features
- 1 boolean feature: *explicit*
- 4 songs attributes columns: [*track_id*, *artists*, *album_name*, *track_name*]
- 1 column as class: *track_genre*

**Key findings:**

- **Target**: *track_genre* - perfectly balanced across 114 classes. Exactly 1,000 examples per class.
- **Missing data**: Almost no missing values. 1 row out of 114,000 has 3 null values (0.0001% of cells), negligible.
- ***loudness* and *energy* are highly correlated (r = 0.76)** — use only one in models to avoid multicollinearity.
- ***liveness* and *speechiness* are right-skewed** — will need log transform before scaling.
- ***tempo*, *loudness*, and *key* show the strongest separation between genres** (highest variance; clear inter-genre differences visible in box plots).

**Modeling implications:**

- Perfectly balanced classes — no need for oversampling or class weights.
- Drop or merge one of *loudness* / *energy* before training.
