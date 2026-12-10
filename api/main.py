from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data import ALLOWED_BOSSES, POST_FEATURES, PRE_FEATURES, TARGET, load_raid_data, raid_metadata
from src.drift import degradation, simulate
from src.explain import shap_values_for

ARTIFACTS = ROOT / "artifacts"
FRONTEND = ROOT / "frontend"
DATA = ROOT / "data" / "scrapper_raid_data.csv"
PUBLIC = ROOT / "public"
app = FastAPI(title="Scrapper ML Evaluation Workbench", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
app.mount("/artifacts", StaticFiles(directory=ARTIFACTS), name="artifacts")
app.mount("/assets", StaticFiles(directory=FRONTEND), name="assets")


class PredictRequest(BaseModel):
    current_boss: str
    difficulty: str
    support_class: str
    scrapper_cp: float = Field(gt=0)
    support_cp: float = Field(gt=0)
    support_ap: float | None = Field(default=None, ge=0, le=1)
    support_brand: float | None = Field(default=None, ge=0, le=1)
    support_identity: float | None = Field(default=None, ge=0, le=1)
    support_hyper: float | None = Field(default=None, ge=0, le=1)
    mode: str = "Post-Raid"


def _json(name: str, default: Any = None) -> Any:
    path = ARTIFACTS / name
    if not path.exists(): return default
    return json.loads(path.read_text())


def _context(mode: str) -> str:
    if mode not in {"Pre-Raid", "Post-Raid"}: raise HTTPException(400, "mode must be Pre-Raid or Post-Raid")
    return f"Lost Ark Scrapper | {mode}"


def _model_path(mode: str, name: str) -> Path:
    from scripts.train_all import slug
    return ARTIFACTS / "models" / f"{slug(_context(mode))}__{slug(name)}.joblib"


def _load_frame() -> pd.DataFrame:
    if not DATA.exists(): raise HTTPException(503, "Training data has not been copied into the project yet")
    return load_raid_data(DATA)


def _validity(frame: pd.DataFrame, boss: str, difficulty: str) -> dict[str, Any]:
    options = sorted(frame.loc[frame.current_boss.eq(boss), "difficulty"].unique().tolist())
    valid = boss in ALLOWED_BOSSES and difficulty in options
    return {"valid": valid, "boss": boss, "difficulty": difficulty, "valid_difficulties": options, "message": None if valid else f"Select a valid difficulty for {boss}: {', '.join(options) or 'none'}"}


def _row(payload: PredictRequest) -> pd.DataFrame:
    data = payload.model_dump()
    return pd.DataFrame([{key: data.get(key) for key in POST_FEATURES}])


def _relative_plot(path: str) -> str:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = ROOT / candidate
    try: return "/artifacts/" + str(candidate.relative_to(ARTIFACTS)).replace("\\", "/")
    except ValueError: return path


@app.get("/")
def index() -> FileResponse:
    return FileResponse(FRONTEND / "index.html")


@app.get("/manus-routes.json")
def routes() -> FileResponse:
    return FileResponse(PUBLIC / "manus-routes.json", media_type="application/json")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "artifacts_ready": (ARTIFACTS / "leaderboard.json").exists(), "rows": len(load_raid_data(DATA)) if DATA.exists() else 0}


@app.get("/api/metadata")
def metadata() -> dict[str, Any]:
    return {"datasets": _json("metadata.json", {}).get("datasets", {}), "raid": raid_metadata(_load_frame()), "modes": ["Pre-Raid", "Post-Raid"]}


@app.get("/api/leaderboard")
def leaderboard(dataset: str | None = None, mode: str | None = None) -> list[dict[str, Any]]:
    rows = _json("leaderboard.json", [])
    return [row for row in rows if (not dataset or row["dataset"] == dataset) and (not mode or row["mode"] == mode)]


@app.get("/api/slices")
def slices(mode: str = "Post-Raid", model: str = "Gradient Boosting", slice_name: str | None = None) -> list[dict[str, Any]]:
    rows = _json("slices.json", [])
    return [row for row in rows if row["mode"] == mode and row["model"] == model and (not slice_name or row["slice"] == slice_name)]


@app.get("/api/diagnostics")
def diagnostics(dataset: str = "Lost Ark Scrapper", mode: str = "Post-Raid", model: str = "Gradient Boosting") -> dict[str, Any]:
    key = f"{dataset} | {mode}"
    item = _json("diagnostics.json", {}).get(key, {}).get(model, {})
    return {key: _relative_plot(value) if isinstance(value, str) and value.endswith(".png") else value for key, value in item.items()}


@app.post("/api/predict")
def predict(payload: PredictRequest) -> dict[str, Any]:
    frame = _load_frame(); validity = _validity(frame, payload.current_boss, payload.difficulty)
    if not validity["valid"]: return {"valid": False, "validation": validity, "predictions": []}
    mode = payload.mode; features = PRE_FEATURES if mode == "Pre-Raid" else POST_FEATURES
    row = _row(payload)[features]
    train_X = frame[features]
    models = ["Ridge", "Gradient Boosting", "MLP"]
    predictions: list[dict[str, Any]] = []
    for name in models:
        path = _model_path(mode, name)
        if not path.exists(): continue
        model = joblib.load(path); pred = float(model.predict(row)[0])
        # Put the requested row first, then a compact background for a local SHAP view.
        background = train_X.sample(min(79, len(train_X)), random_state=42)
        try:
            values, names, _ = shap_values_for(model, pd.concat([row, background], ignore_index=True), max_background=80, max_explain=1)
            local = [{"feature": names[i], "value": float(values[0, i])} for i in sorted(range(len(names)), key=lambda i: abs(values[0, i]), reverse=True)[:10]]
        except Exception as exc:
            local = [{"feature": "explanation unavailable", "value": 0.0, "error": type(exc).__name__}]
        predictions.append({"model": name, "prediction": pred, "local_shap": local})
    return {"valid": True, "validation": validity, "mode": mode, "predictions": predictions}


@app.api_route("/api/drift", methods=["GET", "POST"])
def drift(cp_inflation: float = 0.2, buff_decay: float = 0.15, boss_mix_shift: float = 0.25) -> dict[str, Any]:
    frame = _load_frame(); shifted, stats = simulate(frame, cp_inflation=cp_inflation, buff_decay=buff_decay, boss_mix_shift=boss_mix_shift)
    X0, X1 = frame[POST_FEATURES], shifted[POST_FEATURES]; output: dict[str, Any] = {}
    for name in ["Ridge", "ElasticNet", "Random Forest", "Gradient Boosting", "MLP"]:
        path = _model_path("Post-Raid", name)
        if path.exists(): output[name] = degradation(joblib.load(path), X0, frame[TARGET], X1, shifted[TARGET])
    return {"parameters": {"cp_inflation": cp_inflation, "buff_decay": buff_decay, "boss_mix_shift": boss_mix_shift}, "drift_stats": stats.to_dict(orient="records"), "models": output}
