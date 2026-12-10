# Delivery outcomes

- [x] Filter `scrapper_raid_data.csv` to `cleared = 1`, exclude `Solo`/`Matching` when such fields exist, and retain only the eight requested bosses; preserve valid boss/difficulty combinations and schema metadata.
- [x] Train and tune Ridge, ElasticNet, Random Forest, Gradient Boosting, and MLP regressors with 5-fold CV for Lost Ark Pre-Raid and Post-Raid modes; record R², RMSE, MAE, best parameters, fit latency, and inference latency.
- [x] Run the same evaluation pipeline against California Housing and Ames Housing or a documented public fallback when a source is unavailable; record benchmark runtime and metrics.
- [x] Generate SHAP global bar, beeswarm, top dependence, residual-vs-predicted, actual-vs-predicted, and learning-curve diagnostics at high resolution.
- [x] Compute side-by-side error slices for `support_class`, `current_boss`, `difficulty`, and `scrapper_cp` quartiles.
- [x] Implement covariate drift simulation for CP inflation, buff uptime decay, and boss-mix shift with PSI, KS statistics, and performance degradation for all trained model families.
- [x] Serve a dark responsive web app with Model Leaderboard & Tuning, Explainability & Diagnostics, Side-by-Side Predictor & Slicing, and Drift Simulator tabs.
- [x] Validate Boss + Difficulty pairs and return inline warnings instead of unreliable predictions; return Linear, Gradient Boosting, and Neural Net predictions plus local SHAP contributions and slice error bars.
- [x] Add pytest coverage for schema/filtering, preprocessing, serialization, SHAP shapes, drift calculations, and all prediction/API endpoints; run the complete suite successfully.
- [x] Configure preview runtime, route manifest, diagnostics, and save the finished project as a checkpoint.

## Verification

- `pytest -q`: 10 passed.
- `python -m compileall -q src api scripts tests`: passed.
- Runtime smoke test: `/api/health` returned `ok=true`, `artifacts_ready=true`, `rows=672`.
- Webdev preview runtime: port 3000, FastAPI/Uvicorn command configured.
