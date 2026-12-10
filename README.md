# Scrapper ML Evaluation & Explainability Workbench

This project is an interactive full-stack machine-learning workbench for estimating Lost Ark Taijutsu Scrapper DPS and evaluating whether the trained models are trustworthy. It combines a FastAPI backend, a vanilla JavaScript dark-theme frontend, reproducible model training, SHAP explainability, subgroup slicing, benchmark datasets, and covariate-drift simulation.

The project supports both interactive use and reproducible development. You can open the web app to compare models and investigate predictions, or replace the source CSV, rerun the training pipeline, inspect generated artifacts, and run the automated tests.

## What is included

- Five tuned regression families: Ridge, ElasticNet, Random Forest, Gradient Boosting, and a target-scaled MLP neural network.
- Two Lost Ark modes: Pre-Raid and Post-Raid/What-If.
- California Housing and Ames Housing benchmark runs using the same training and explainability pipeline.
- 5-fold cross-validation, randomized hyperparameter search, R², RMSE, MAE, fit latency, and inference latency.
- SHAP beeswarm, global feature importance, top feature dependence, residual, actual-vs-predicted, and learning-curve plots.
- Side-by-side error slices by support class, boss, difficulty, and Scrapper CP quartile.
- A drift simulator for CP inflation, support-buff decay, and boss-mix shift with PSI, KS, and performance degradation.
- A FastAPI API and responsive frontend with four tabs.
- Serialized models and generated artifacts so the included app can start without retraining.

## Quick start

### Requirements

Use Python 3.12 or a compatible recent Python version. Dependencies are pinned in `requirements.txt`.

```bash
cd mlworkbench
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

On Windows PowerShell, use `.venv\Scripts\python.exe` and `.venv\Scripts\pip.exe` instead.

### Start the included app

The repository already includes trained models and generated artifacts, so training is not required for the first run:

```bash
.venv/bin/uvicorn api.main:app --host 127.0.0.1 --port 3000
```

Open `http://127.0.0.1:3000`. The app exposes:

- `GET /` — frontend application.
- `GET /manus-routes.json` — route manifest.
- `GET /api/health` — artifact and row-count health check.
- `GET /api/metadata` — allowed bosses, support classes, ranges, and dataset metadata.
- `GET /api/leaderboard` — model metrics and tuning results.
- `GET /api/slices` — subgroup error metrics.
- `GET /api/diagnostics` — URLs for generated diagnostic images.
- `POST /api/predict` — Ridge, Gradient Boosting, and MLP predictions with local SHAP contributions.
- `GET /api/drift` or `POST /api/drift` — drift statistics and performance degradation.

A healthy included artifact set returns a response similar to:

```json
{"ok": true, "artifacts_ready": true, "rows": 672}
```

### Run training from scratch

To rebuild the filtered data, models, metrics, plots, slices, and drift artifact:

```bash
.venv/bin/python scripts/train_all.py
```

The script trains all five model families for both Lost Ark modes and the two benchmark datasets. It rewrites files under `artifacts/`. Training is not run automatically when the API starts.

## Data source and modeling scope

The primary input is `data/scrapper_raid_data.csv`, exported from the LOA Logs SQLite workflow. Expected fields are:

```text
encounter_id,current_boss,difficulty,duration,cleared,
scrapper_name,scrapper_dps,scrapper_cp,
support_class,support_name,support_cp,
support_ap,support_brand,support_identity,support_hyper
```

Preprocessing keeps only rows where `cleared = 1`, keeps the eight requested bosses, and excludes Solo/Matching rows when that information is present. The included scoped dataset contains 672 rows. Filtering and metadata logic lives in `src/data.py` and is shared by training and API validation.

For a fresh export, use DB Browser for SQLite with the LOA Logs `encounter.db` file. Run the project-specific query that joins `encounter`, `encounter_preview`, and `entity`, filters the desired Scrapper/support rows, and checks `enc.misc` JSON `partyInfo` so the Scrapper and support were in the same party. Export the query result with headers as UTF-8 `scrapper_raid_data.csv`. The offline predictor package contains the full manual DB Browser workflow and SQL query.

Support uptime values must use one scale. This workbench expects proportions between 0 and 1, such as `0.85`, not percentages such as `85`. Keep CP and DPS columns numeric and investigate missing values before training.

## Modeling modes and features

### Pre-Raid mode

Pre-Raid uses only information available before the raid:

```text
support_class
support_cp
scrapper_cp
current_boss
difficulty
```

### Post-Raid / What-If mode

Post-Raid adds:

```text
support_ap
support_brand
support_identity
support_hyper
```

Categorical columns are imputed and one-hot encoded. Numeric columns are median-imputed. Linear and neural models use standardized numeric features. Tree models use unscaled numeric features. The MLP uses `TransformedTargetRegressor` with a target `StandardScaler` so large DPS values do not destabilize neural-network optimization.

## Models, tuning, and metrics

The pipeline evaluates five families:

- **Ridge:** regularized linear baseline; coefficients provide directional interpretation.
- **ElasticNet:** linear model with L1 and L2 regularization; L1 can shrink weak coefficients.
- **Random Forest:** randomized decision-tree ensemble for nonlinear relationships and interactions.
- **Gradient Boosting:** sequential trees that correct earlier errors and often perform well on tabular data.
- **MLP:** feed-forward neural network with scaled inputs and target.

Each model uses `RandomizedSearchCV` with shuffled 5-fold `KFold`. Search uses mean absolute error, then the selected estimator is evaluated with R², RMSE, and MAE.

### Metric guide

- **R²:** proportion of target variation explained. Higher is better; 1.0 is an ideal reference. A negative value is worse than a mean baseline.
- **RMSE:** square root of average squared error in DPS units. Large misses are penalized more strongly.
- **MAE:** average absolute DPS miss. It is usually the clearest typical-error measure.
- **Fit latency:** time needed for tuning and fitting.
- **Inference latency:** approximate time to predict one row.
- **Best parameters:** hyperparameters selected by randomized search.

Lower RMSE and MAE are better; higher R² is better. The lowest overall MAE is not automatically the best deployment choice if subgroup errors or out-of-range behavior are poor.

## Explainability and diagnostics

The Explainability & Diagnostics tab reads images generated by `src/explain.py` and listed in `artifacts/diagnostics.json`.

- **SHAP beeswarm:** each dot is one row. Horizontal direction shows whether the feature pushed DPS down or up; color indicates low or high feature values.
- **Global SHAP importance:** ranks features by mean absolute SHAP impact across rows.
- **Top feature dependence:** plots the most influential feature against its SHAP contribution, revealing nonlinear effects and thresholds.
- **Residual vs predicted:** residual is actual DPS minus predicted DPS. A compact cloud around zero is desirable; curves and funnels indicate bias or changing error variance.
- **Actual vs predicted:** points close to the diagonal are accurate.
- **Learning curve:** compares training and validation MAE as more rows are used. A large gap can indicate overfitting; both curves staying high can indicate underfitting.

Diagnostic images are high-resolution PNG files under `artifacts/plots/`. The API converts filesystem paths into browser URLs. The Top feature dependence plot is saved from the SHAP figure created by SHAP itself, avoiding the blank-figure issue that can occur when a placeholder Matplotlib figure is saved.

## Predictor and slicing tab

The Predictor & Slicing tab validates the selected Boss + Difficulty pair against filtered training data before predicting. It returns three model opinions: Ridge, Gradient Boosting with local SHAP contributions, and MLP.

The local SHAP list explains the largest positive and negative effects for the requested row. It describes contribution relative to the model baseline; it is not a causal guarantee that changing one feature alone will create the same change in a real raid.

Slice-level bars show Gradient Boosting MAE for one subgroup dimension:

- `support_class` compares Bard, Paladin, Artist, and Valkyrie.
- `current_boss` compares boss-specific error.
- `difficulty` compares difficulty-specific error.
- `scrapper_cp_quartile` compares low-to-high CP bands.

Slices expose uneven reliability that a single overall MAE can hide.

## Drift simulator

The simulator creates a shifted copy of the input data and measures how far it moves from training data.

- **CP inflation:** increases Scrapper and support CP values.
- **Buff decay:** decreases support uptime values.
- **Boss-mix shift:** changes the boss composition.
- **PSI:** binned population stability measure; larger values indicate more distribution change.
- **KS:** Kolmogorov–Smirnov statistic for numeric distribution differences; larger values indicate more separation.
- **Delta R², Delta RMSE, Delta MAE:** shifted metric minus baseline metric. Negative Delta R² or increased error indicates degradation.

Drift is a scenario analysis, not a claim that future raids follow one exact shift. Use it to identify damaging input changes and models that degrade more gracefully.

## Artifact layout

```text
artifacts/
├── data/lost_ark_scoped.csv       filtered Lost Ark rows
├── models/                        serialized joblib pipelines
├── plots/                         SHAP and validation PNG files
├── leaderboard.json               metrics and tuning results
├── metadata.json                  dataset schema and valid ranges
├── diagnostics.json               diagnostic image manifest
├── slices.json                    subgroup metrics
└── drift_default.json             default drift scenario output

api/main.py                         FastAPI routes and validation
frontend/index.html                 four-tab application markup
frontend/app.js                     API calls and rendering
frontend/styles.css                 dark responsive styling
scripts/train_all.py                end-to-end artifact generation
src/data.py                         filtering and metadata
src/models.py                       preprocessing, tuning, CV, serialization
src/explain.py                      SHAP and diagnostic plots
src/slicing.py                      subgroup metrics
src/drift.py                         drift simulation and degradation
tests/test_core.py                  automated test suite
```

## Tests

Run the full suite from the project root:

```bash
.venv/bin/pytest -q
```

Coverage includes schema and boss filtering, valid Boss + Difficulty combinations, preprocessing, model training and serialization, SHAP output shapes, PSI and drift behavior, API health/metadata, valid and invalid predictions, leaderboard, diagnostics, slices, and drift endpoints.

The current verified suite reports 10 passed tests. Third-party Matplotlib, SHAP, and Starlette warnings may appear; they do not indicate a failed test.

## Docker

The repository includes a `Dockerfile`:

```bash
docker build -t scrapper-ml-workbench .
docker run --rm -p 3000:3000 scrapper-ml-workbench
```

The container starts Uvicorn on port 3000 and uses `/api/health` as its health endpoint.

## Reproducibility notes

The training code uses fixed random seeds for cross-validation, randomized search, tree models, and MLP initialization. Fit and inference latency depend on the machine running the pipeline. Rebuilding from a changed CSV changes model files, metrics, plots, valid combinations, and possibly predictor options.

Do not commit `.venv`, Python cache, pytest cache, or local database files. The included `.gitignore` covers common local environment files. Keep the raw `encounter.db` outside the repository unless you have checked its privacy implications.

## Limitations

This is an evaluation and what-if workbench, not a game client or guaranteed DPS calculator. It does not observe encounter mechanics, player decisions, party rotation quality, deaths, phase transitions, or build changes absent from the CSV. Predictions outside observed CP, boss, difficulty, or support-class scope are not validated outputs.
