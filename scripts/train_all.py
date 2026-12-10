from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import POST_FEATURES, PRE_FEATURES, TARGET, feature_columns, load_public_datasets, load_raid_data, raid_metadata
from src.drift import degradation, simulate
from src.explain import create_diagnostics
from src.models import MODEL_NAMES, train_model
from src.slicing import slice_metrics

DATA_PATH = ROOT / "data" / "scrapper_raid_data.csv"
ARTIFACTS = ROOT / "artifacts"


def slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def main() -> None:
    ARTIFACTS.mkdir(exist_ok=True)
    for directory in [ARTIFACTS / "models", ARTIFACTS / "plots", ARTIFACTS / "data"]: directory.mkdir(exist_ok=True)
    raid = load_raid_data(DATA_PATH)
    raid.to_csv(ARTIFACTS / "data" / "lost_ark_scoped.csv", index=False)
    leaderboard: list[dict] = []
    metadata: dict = {"datasets": {}, "generated_at": pd.Timestamp.utcnow().isoformat()}
    all_slice_metrics: list[dict] = []
    diagnostics: dict[str, dict] = {}
    dataset_jobs: list[tuple[str, pd.DataFrame, pd.Series, str, dict]] = []
    raid_meta = raid_metadata(raid)
    metadata["datasets"]["Lost Ark Scrapper"] = {**raid_meta, "source": "attached scrapper_raid_data.csv"}
    for mode, cols in [("Pre-Raid", PRE_FEATURES), ("Post-Raid", POST_FEATURES)]:
        dataset_jobs.append((f"Lost Ark Scrapper", raid[cols].copy(), raid[TARGET].copy(), mode, {"categorical": ["support_class", "current_boss", "difficulty"], "numeric": [c for c in cols if c not in {"support_class", "current_boss", "difficulty"}]}))
    public = load_public_datasets()
    for name, (X, y, source) in public.items():
        X = X.replace([np.inf, -np.inf], np.nan)
        metadata["datasets"][name] = {"rows": int(len(X)), "source": source, "features": list(X.columns), "target": "target", "mode": "Benchmark"}
        dataset_jobs.append((name, X, y, "Benchmark", {"categorical": feature_columns(X)[0], "numeric": feature_columns(X)[1]}))
    models_by_context: dict[str, list[dict]] = {}
    for dataset_name, X, y, mode, info in dataset_jobs:
        context = f"{dataset_name} | {mode}"
        context_key = slug(context)
        models_by_context[context] = []
        diagnostics[context] = {}
        X = X.reset_index(drop=True); y = pd.Series(y).reset_index(drop=True)
        for model_name in MODEL_NAMES:
            model_key = slug(model_name)
            model_path = ARTIFACTS / "models" / f"{context_key}__{model_key}.joblib"
            metrics, preds = train_model(model_name, X, y, info["categorical"], info["numeric"], model_path, n_iter=3 if len(X) < 5000 else 2)
            row = {"dataset": dataset_name, "mode": mode, "model": model_name, **metrics, "model_path": str(model_path.relative_to(ROOT))}
            leaderboard.append(row); models_by_context[context].append(row)
            try:
                diagnostics[context][model_name] = create_diagnostics(joblib.load(model_path), X, y, preds, ARTIFACTS / "plots" / context_key, model_key)
            except Exception as exc:
                diagnostics[context][model_name] = {"error": f"{type(exc).__name__}: {exc}"}
            if dataset_name == "Lost Ark Scrapper":
                raw = raid.reset_index(drop=True)
                all_slice_metrics.extend(slice_metrics(raw, y.to_numpy(), preds, dataset_name, mode, model_name))
    with open(ARTIFACTS / "leaderboard.json", "w") as fh: json.dump(leaderboard, fh, indent=2, default=str)
    with open(ARTIFACTS / "metadata.json", "w") as fh: json.dump(metadata, fh, indent=2, default=str)
    with open(ARTIFACTS / "slices.json", "w") as fh: json.dump(all_slice_metrics, fh, indent=2, default=str)
    with open(ARTIFACTS / "diagnostics.json", "w") as fh: json.dump(diagnostics, fh, indent=2, default=str)
    # Default drift data is evaluated for Post-Raid; the API recomputes stats for requested sliders.
    post_context = "Lost Ark Scrapper | Post-Raid"
    drift_context = {"context": post_context, "models": {}}
    shifted, drift_stats = simulate(raid)
    X0, X1 = raid[POST_FEATURES], shifted[POST_FEATURES]
    for model_name in MODEL_NAMES:
        model_path = ARTIFACTS / "models" / f"{slug(post_context)}__{slug(model_name)}.joblib"
        drift_context["models"][model_name] = degradation(joblib.load(model_path), X0, raid[TARGET], X1, shifted[TARGET])
    drift_context["drift_stats"] = drift_stats.to_dict(orient="records")
    with open(ARTIFACTS / "drift_default.json", "w") as fh: json.dump(drift_context, fh, indent=2, default=str)
    print(json.dumps({"rows": len(raid), "leaderboard_rows": len(leaderboard), "datasets": list(metadata["datasets"]), "artifacts": str(ARTIFACTS)}, indent=2))


if __name__ == "__main__": main()
