from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _row(values: pd.Series, mask: pd.Series, dataset: str, mode: str, model: str, slice_name: str, slice_value: str) -> dict:
    y = values.loc[mask]; p = values.loc[mask.index[mask]] if False else None
    return {}


def slice_metrics(frame: pd.DataFrame, y_true: np.ndarray, predictions: np.ndarray, dataset: str, mode: str, model: str) -> list[dict]:
    out: list[dict] = []
    work = frame.reset_index(drop=True).copy(); work["_y"] = y_true; work["_p"] = predictions
    slices: dict[str, pd.Series] = {}
    for col in ["support_class", "current_boss", "difficulty"]:
        if col in work: slices[col] = work[col].astype(str)
    if "scrapper_cp" in work:
        try: slices["scrapper_cp_quartile"] = pd.qcut(work.scrapper_cp, 4, duplicates="drop").astype(str)
        except ValueError: pass
    for slice_name, groups in slices.items():
        for value, subset in work.groupby(groups, observed=True):
            if len(subset) < 2: continue
            out.append({"dataset": dataset, "mode": mode, "model": model, "slice": slice_name, "value": str(value), "n": int(len(subset)), "r2": float(r2_score(subset._y, subset._p)) if subset._y.nunique() > 1 else None, "rmse": float(np.sqrt(mean_squared_error(subset._y, subset._p))), "mae": float(mean_absolute_error(subset._y, subset._p))})
    return out
