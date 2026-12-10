from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV, cross_val_predict, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import TransformedTargetRegressor

MODEL_NAMES = ["Ridge", "ElasticNet", "Random Forest", "Gradient Boosting", "MLP"]


def make_preprocessor(categorical: list[str], numeric: list[str], scale_numeric: bool = True) -> ColumnTransformer:
    transformers = []
    if categorical:
        transformers.append(("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorical))
    if numeric:
        steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median"))]
        if scale_numeric:
            steps.append(("scale", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


def model_searches(categorical: list[str], numeric: list[str], seed: int = 42) -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    scaled = make_preprocessor(categorical, numeric, True)
    raw = make_preprocessor(categorical, numeric, False)
    return {
        "Ridge": (Pipeline([("prep", scaled), ("model", Ridge())]), {"model__alpha": [0.1, 1.0, 10.0, 50.0, 100.0]}),
        "ElasticNet": (Pipeline([("prep", scaled), ("model", ElasticNet(max_iter=12000, random_state=seed))]), {"model__alpha": [0.0001, 0.001, 0.01, 0.1], "model__l1_ratio": [0.1, 0.35, 0.65, 0.9]}),
        "Random Forest": (Pipeline([("prep", raw), ("model", RandomForestRegressor(random_state=seed, n_jobs=-1))]), {"model__n_estimators": [80, 140], "model__max_depth": [None, 8, 16], "model__min_samples_leaf": [1, 2, 4], "model__max_features": [0.7, 1.0]}),
        "Gradient Boosting": (Pipeline([("prep", raw), ("model", GradientBoostingRegressor(random_state=seed))]), {"model__n_estimators": [80, 150], "model__learning_rate": [0.03, 0.07, 0.12], "model__max_depth": [2, 3], "model__min_samples_leaf": [1, 3]}),
        "MLP": (TransformedTargetRegressor(regressor=Pipeline([("prep", scaled), ("model", MLPRegressor(max_iter=400, early_stopping=True, validation_fraction=0.15, n_iter_no_change=20, random_state=seed))]), transformer=StandardScaler()), {"regressor__model__hidden_layer_sizes": [(32,), (64,), (64, 32)], "regressor__model__alpha": [0.0001, 0.001, 0.01], "regressor__model__learning_rate_init": [0.0005, 0.001, 0.003]}),
    }


def _scoring() -> dict[str, str]:
    return {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}


def train_model(name: str, X: pd.DataFrame, y: pd.Series, categorical: list[str], numeric: list[str], output_path: str | Path, seed: int = 42, n_iter: int = 3) -> tuple[dict[str, Any], np.ndarray]:
    searches = model_searches(categorical, numeric, seed)
    estimator, params = searches[name]
    cv = KFold(n_splits=5, shuffle=True, random_state=seed)
    started = time.perf_counter()
    search = RandomizedSearchCV(estimator, params, n_iter=n_iter, scoring="neg_mean_absolute_error", cv=cv, random_state=seed, n_jobs=-1, refit=True, return_train_score=False)
    search.fit(X, y)
    fit_ms = (time.perf_counter() - started) * 1000
    best = search.best_estimator_
    cv_started = time.perf_counter()
    scores = cross_validate(best, X, y, cv=cv, scoring=_scoring(), n_jobs=1, return_train_score=False)
    cv_ms = (time.perf_counter() - cv_started) * 1000
    inference_started = time.perf_counter()
    best.predict(X.iloc[: min(32, len(X))])
    inference_us = (time.perf_counter() - inference_started) * 1_000_000 / min(32, len(X))
    predictions = cross_val_predict(clone(best), X, y, cv=cv, n_jobs=1)
    joblib.dump(best, output_path)
    params_clean = {key: (value.item() if hasattr(value, "item") else value) for key, value in search.best_params_.items()}
    metrics = {
        "r2": float(np.mean(scores["test_r2"])), "r2_std": float(np.std(scores["test_r2"])),
        "rmse": float(-np.mean(scores["test_rmse"])), "rmse_std": float(np.std(scores["test_rmse"])),
        "mae": float(-np.mean(scores["test_mae"])), "mae_std": float(np.std(scores["test_mae"])),
        "fit_ms": float(fit_ms), "cv_ms": float(cv_ms), "inference_us_per_row": float(inference_us),
        "best_params": params_clean, "n_iter": n_iter,
        "full_fit_r2": float(r2_score(y, best.predict(X))),
        "full_fit_rmse": float(np.sqrt(mean_squared_error(y, best.predict(X)))),
        "full_fit_mae": float(mean_absolute_error(y, best.predict(X))),
    }
    return metrics, predictions


def feature_names_and_matrix(model: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str], Any]:
    # MLP is wrapped in TransformedTargetRegressor so the large DPS target is scaled
    # during fitting; unwrap only for feature-space explanations.
    fitted_pipeline = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    prep = fitted_pipeline.named_steps["prep"]
    estimator = fitted_pipeline.named_steps["model"]
    matrix = prep.transform(X)
    names = prep.get_feature_names_out().tolist()
    return np.asarray(matrix), names, estimator
