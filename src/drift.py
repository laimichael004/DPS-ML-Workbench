from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def psi(expected: pd.Series, actual: pd.Series, bins: int = 10) -> float:
    a = pd.to_numeric(expected, errors="coerce").dropna().to_numpy()
    b = pd.to_numeric(actual, errors="coerce").dropna().to_numpy()
    if len(a) == 0 or len(b) == 0: return 0.0
    edges = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3: return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    p = np.histogram(a, bins=edges)[0] / len(a); q = np.histogram(b, bins=edges)[0] / len(b)
    p = np.clip(p, 1e-6, None); q = np.clip(q, 1e-6, None)
    return float(np.sum((q - p) * np.log(q / p)))


def categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    cats = sorted(set(expected.astype(str)) | set(actual.astype(str)))
    p = expected.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    q = actual.astype(str).value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    p = np.clip(p, 1e-6, None); q = np.clip(q, 1e-6, None)
    return float(np.sum((q - p) * np.log(q / p)))


def simulate(frame: pd.DataFrame, cp_inflation: float = .2, buff_decay: float = .15, boss_mix_shift: float = .25, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    shifted = frame.copy()
    for col in ["scrapper_cp", "support_cp"]: shifted[col] = shifted[col] * (1 + cp_inflation)
    for col in ["support_ap", "support_brand", "support_identity", "support_hyper"]: shifted[col] = (shifted[col] * (1 - buff_decay)).clip(0, 1)
    rng = np.random.default_rng(seed)
    if boss_mix_shift > 0 and "current_boss" in shifted:
        target_boss = "Abyss Lord Kazeros"
        weights = np.where(shifted.current_boss.eq(target_boss), 1 + 4 * boss_mix_shift, 1.0)
        indices = rng.choice(np.arange(len(shifted)), size=len(shifted), replace=True, p=weights / weights.sum())
        shifted = shifted.iloc[indices].reset_index(drop=True)
    stats = []
    for col in ["scrapper_cp", "support_cp", "support_ap", "support_brand", "support_identity", "support_hyper"]:
        stats.append({"feature": col, "psi": psi(frame[col], shifted[col]), "ks": float(ks_2samp(frame[col], shifted[col]).statistic), "kind": "numeric"})
    stats.append({"feature": "current_boss", "psi": categorical_psi(frame.current_boss, shifted.current_boss), "ks": None, "kind": "categorical"})
    return shifted, pd.DataFrame(stats)


def degradation(model: Any, X_base: pd.DataFrame, y_base: pd.Series, X_shifted: pd.DataFrame, y_shifted: pd.Series) -> dict[str, float]:
    base = model.predict(X_base); drifted = model.predict(X_shifted)
    return {
        "base_r2": float(r2_score(y_base, base)), "drift_r2": float(r2_score(y_shifted, drifted)), "delta_r2": float(r2_score(y_shifted, drifted) - r2_score(y_base, base)),
        "base_rmse": float(np.sqrt(mean_squared_error(y_base, base))), "drift_rmse": float(np.sqrt(mean_squared_error(y_shifted, drifted))), "delta_rmse": float(np.sqrt(mean_squared_error(y_shifted, drifted)) - np.sqrt(mean_squared_error(y_base, base))),
        "base_mae": float(mean_absolute_error(y_base, base)), "drift_mae": float(mean_absolute_error(y_shifted, drifted)), "delta_mae": float(mean_absolute_error(y_shifted, drifted) - mean_absolute_error(y_base, base)),
    }
