from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.model_selection import learning_curve

from .models import feature_names_and_matrix


def shap_values_for(model: Any, X: pd.DataFrame, max_background: int = 80, max_explain: int = 160) -> tuple[np.ndarray, list[str], pd.DataFrame]:
    matrix, names, estimator = feature_names_and_matrix(model, X)
    background = matrix[: min(max_background, len(matrix))]
    explain_matrix = matrix[: min(max_explain, len(matrix))]
    if estimator.__class__.__name__ in {"RandomForestRegressor", "GradientBoostingRegressor"}:
        explainer = shap.TreeExplainer(estimator, feature_perturbation="interventional", data=background)
        values = explainer.shap_values(explain_matrix, check_additivity=False)
    elif estimator.__class__.__name__ in {"Ridge", "ElasticNet"}:
        explainer = shap.LinearExplainer(estimator, background)
        values = explainer.shap_values(explain_matrix)
    else:
        prediction = lambda rows: estimator.predict(rows)
        explainer = shap.KernelExplainer(prediction, background[: min(30, len(background))])
        values = explainer.shap_values(explain_matrix[: min(60, len(explain_matrix))], nsamples=80, l1_reg="num_features(10)")
        explain_matrix = explain_matrix[: min(60, len(explain_matrix))]
    values = np.asarray(values)
    if values.ndim == 3:
        values = values[0]
    return values, names, pd.DataFrame(explain_matrix, columns=names)


def _save(fig: plt.Figure, path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=190, bbox_inches="tight", facecolor="#0d1422")
    plt.close(fig)
    return str(path)


def create_diagnostics(model: Any, X: pd.DataFrame, y: pd.Series, predictions: np.ndarray, output_dir: str | Path, key: str) -> dict[str, str]:
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    values, names, matrix = shap_values_for(model, X)
    plots: dict[str, str] = {}
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(11, 7)); shap.summary_plot(values, matrix, show=False, plot_type="dot", max_display=18, color_bar=True); plots["shap_beeswarm"] = _save(fig, output / f"{key}_shap_beeswarm.png")
    fig = plt.figure(figsize=(10, 7)); shap.summary_plot(values, matrix, show=False, plot_type="bar", max_display=18); plots["shap_bar"] = _save(fig, output / f"{key}_shap_bar.png")
    top = int(np.argmax(np.abs(values).mean(axis=0)))
    # shap.dependence_plot creates and activates its own figure. Saving the
    # placeholder figure created before the call produces a valid but blank PNG.
    plt.close("all")
    shap.dependence_plot(top, values, matrix, feature_names=names, show=False, interaction_index=None)
    fig = plt.gcf()
    fig.set_size_inches(9, 6)
    plots["shap_dependence"] = _save(fig, output / f"{key}_shap_dependence.png")
    fig, ax = plt.subplots(figsize=(8, 6)); ax.scatter(predictions, y - predictions, s=13, alpha=.45, color="#63e6d4"); ax.axhline(0, color="#f4c76b", lw=1.5); ax.set(xlabel="Predicted", ylabel="Residual", title="Residual vs predicted"); plots["residuals"] = _save(fig, output / f"{key}_residuals.png")
    fig, ax = plt.subplots(figsize=(8, 6)); ax.scatter(y, predictions, s=13, alpha=.45, color="#8ba7ff"); lo, hi = float(min(y.min(), predictions.min())), float(max(y.max(), predictions.max())); ax.plot([lo, hi], [lo, hi], color="#f4c76b", lw=1.5); ax.set(xlabel="Actual", ylabel="Predicted", title="Actual vs predicted"); plots["actual_predicted"] = _save(fig, output / f"{key}_actual_predicted.png")
    try:
        sizes, train_scores, val_scores = learning_curve(model, X, y, cv=3, train_sizes=np.linspace(.35, 1.0, 4), scoring="neg_mean_absolute_error", n_jobs=1)
        fig, ax = plt.subplots(figsize=(8, 6)); ax.plot(sizes, -train_scores.mean(axis=1), marker="o", label="Train MAE"); ax.plot(sizes, -val_scores.mean(axis=1), marker="o", label="Validation MAE"); ax.set(xlabel="Training rows", ylabel="MAE", title="Learning curve"); ax.legend(); plots["learning_curve"] = _save(fig, output / f"{key}_learning_curve.png")
    except Exception as exc:
        plots["learning_curve_error"] = type(exc).__name__
    return plots


def local_explanation(model: Any, X_row: pd.DataFrame) -> list[dict[str, float | str]]:
    values, names, _ = shap_values_for(model, X_row, max_background=80, max_explain=1)
    row = values[0]
    order = np.argsort(np.abs(row))[::-1][:12]
    return [{"feature": names[i], "value": float(row[i])} for i in order]
