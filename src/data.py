from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.datasets import fetch_california_housing, fetch_openml

ALLOWED_BOSSES = [
    "Abyss Lord Kazeros",
    "Death Incarnate Kazeros",
    "Witch of Agony, Serca",
    "Corvus Tul Rak",
    "Belgardin, Arbiter of Death",
    "Phaetus An Kragma",
    "Archbishop Arcenos",
    "Arcenos, Vanguard of Fanaticism",
]
PRE_FEATURES = ["support_class", "support_cp", "scrapper_cp", "current_boss", "difficulty"]
POST_FEATURES = PRE_FEATURES + ["support_ap", "support_brand", "support_identity", "support_hyper"]
BUFF_FEATURES = ["support_ap", "support_brand", "support_identity", "support_hyper"]
TARGET = "scrapper_dps"
REQUIRED_COLUMNS = ["cleared", TARGET, *POST_FEATURES]
EXCLUDED_QUEUE_VALUES = {"solo", "matching"}


def load_raid_data(path: str | Path) -> pd.DataFrame:
    """Load the user dataset and apply the requested scope filters."""
    frame = pd.read_csv(path)
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    frame = frame.loc[frame["cleared"].astype(int).eq(1)].copy()
    frame = frame.loc[frame["current_boss"].isin(ALLOWED_BOSSES)].copy()
    # The supplied file currently has no queue/match column. If a future export adds one,
    # filter Solo and Matching without assuming a single column name.
    for column in ["queue_type", "party_type", "match_type", "run_type", "mode", "group_type"]:
        if column in frame.columns:
            frame = frame.loc[~frame[column].astype(str).str.strip().str.lower().isin(EXCLUDED_QUEUE_VALUES)].copy()
    frame = frame.dropna(subset=REQUIRED_COLUMNS).reset_index(drop=True)
    return frame


def boss_difficulty_pairs(frame: pd.DataFrame) -> dict[str, list[str]]:
    scoped = frame.loc[frame["current_boss"].isin(ALLOWED_BOSSES)]
    result: dict[str, list[str]] = {}
    for boss in ALLOWED_BOSSES:
        result[boss] = sorted(scoped.loc[scoped["current_boss"].eq(boss), "difficulty"].dropna().unique().tolist())
    return result


def raid_metadata(frame: pd.DataFrame) -> dict[str, Any]:
    return {
        "rows": int(len(frame)),
        "target": TARGET,
        "allowed_bosses": ALLOWED_BOSSES,
        "valid_difficulties": sorted(frame["difficulty"].unique().tolist()),
        "boss_difficulty_pairs": boss_difficulty_pairs(frame),
        "support_classes": sorted(frame["support_class"].unique().tolist()),
        "ranges": {
            "scrapper_cp": {"min": float(frame.scrapper_cp.min()), "max": float(frame.scrapper_cp.max())},
            "support_cp": {"min": float(frame.support_cp.min()), "max": float(frame.support_cp.max())},
            **{col: {"min": float(frame[col].min()), "max": float(frame[col].max())} for col in BUFF_FEATURES},
        },
        "features": {"pre_raid": PRE_FEATURES, "post_raid": POST_FEATURES},
    }


def load_public_datasets() -> dict[str, tuple[pd.DataFrame, pd.Series, str]]:
    """Return public tabular regressions; Ames is downloaded from OpenML when available."""
    datasets: dict[str, tuple[pd.DataFrame, pd.Series, str]] = {}
    california = fetch_california_housing(as_frame=True)
    datasets["California Housing"] = (california.data, california.target, "California Housing, sklearn.datasets")
    try:
        ames = fetch_openml(name="house_prices", as_frame=True, parser="auto")
        X = ames.data.copy()
        y = pd.to_numeric(ames.target, errors="coerce")
        keep = y.notna()
        X = X.loc[keep].drop(columns=["Id"], errors="ignore")
        y = y.loc[keep]
        datasets["Ames Housing"] = (X, y, "Ames Housing, OpenML house_prices")
    except Exception as exc:
        # Keep the pipeline runnable offline while making the fallback explicit in artifacts.
        from sklearn.datasets import load_diabetes
        diabetes = load_diabetes(as_frame=True)
        datasets["Diabetes (Ames fallback)"] = (diabetes.data, diabetes.target, f"sklearn.datasets fallback; Ames unavailable: {type(exc).__name__}")
    return datasets


def feature_columns(X: pd.DataFrame) -> tuple[list[str], list[str]]:
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = [col for col in X.columns if col not in categorical]
    return categorical, numeric
