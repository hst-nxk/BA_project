"""Learner Segmentation API (Module 6).

Run locally:  uvicorn app.api.main:app --reload --port 8000   (from the project root)
Docs:         http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fastapi import FastAPI, HTTPException, Query, Request  # noqa: E402
from fastapi import Path as PathParam  # noqa: E402
from fastapi.exceptions import RequestValidationError  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from pydantic import BaseModel, ConfigDict, Field  # noqa: E402

from edtech import config as C  # noqa: E402
from edtech.serving import (EXAMPLE_FEATURES, EngineeredProfile, RawActivityProfile, features_from_raw,  # noqa: E402
                            load_model, load_personas, load_rules, lookup_table, predict_features)

app = FastAPI(
    title="Learner Segmentation API",
    version="1.0.0",
    description="Assigns an online learner to a behavioural segment (persona) from an activity profile, "
                "returns tailored content/pacing/support recommendations, and exposes monitoring status.",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(RequestValidationError)
async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
    """422 with the reason. The rejected value is not echoed back: NaN / Infinity cannot be written as JSON."""
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]})


LOG = Path(os.environ.get("PREDICTION_LOG", C.MONITORING_DATA / "prediction_log.jsonl"))
_START = time.time()


def _log(features: dict, result: dict, source: str) -> None:
    try:
        LOG.parent.mkdir(parents=True, exist_ok=True)
        with LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": source,
                                **features, "segment_id": result["segment_id"]}) + "\n")
    except OSError:  # read-only file systems on some free tiers
        pass


class BatchRequest(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [{"learners": EXAMPLE_FEATURES}]})
    learners: list[EngineeredProfile] = Field(..., min_length=1, max_length=5000)


@app.get("/", tags=["meta"])
def root():
    """Name of the service and list of the endpoints."""
    return {"service": "learner-segmentation", "docs": "/docs", "endpoints": ["/health", "/segments", "/predict",
            "/predict/raw", "/predict/batch", "/learners/{id_student}", "/explain/rules", "/monitoring/latest"]}


@app.get("/health", tags=["meta"])
def health():
    """Status, model version and the ten features of the model."""
    m = load_model()
    return {"status": "ok", "model_version": m.version, "trained_on": m.trained_on, "n_clusters": int(m.kmeans.n_clusters),
            "features": m.features(), "uptime_seconds": round(time.time() - _START, 1)}


@app.get("/segments", tags=["segments"])
def segments():
    """The four personas with key figures and recommended content, pacing and support."""
    return load_personas()


@app.post("/predict", tags=["predict"])
def predict(profile: EngineeredProfile):
    """Assign a learner from the ten model features."""
    feats = profile.model_dump()
    res = predict_features([feats])[0]
    _log(feats, res, "engineered")
    return {"input_features": feats, **res}


@app.post("/predict/raw", tags=["predict"])
def predict_raw(profile: RawActivityProfile):
    """Assign a learner from the counts that a learning platform records. Impossible profiles are refused with a reason."""
    feats = features_from_raw(profile)
    res = predict_features([feats])[0]
    _log(feats, res, "raw")
    return {"input_features": {k: round(v, 4) for k, v in feats.items()}, **res}


@app.post("/predict/batch", tags=["predict"])
def predict_batch(req: BatchRequest):
    """Assign up to 5,000 learners in one request."""
    recs = [p.model_dump() for p in req.learners]
    res = predict_features(recs)
    counts: dict[str, int] = {}
    for r in res:
        counts[r["persona"]] = counts.get(r["persona"], 0) + 1
    return {"n": len(res), "segment_counts": counts, "results": res}


# learners offered as examples in the interactive documentation
LEARNERS = {"Consistent Achiever": 594576, "Last-minute Crammer": 613175, "At-risk Disengaged": 361889, "Non-starter": 347410}


@app.get("/learners/{id_student}", tags=["lookup"])
def learner(id_student: int = PathParam(openapi_examples={k: {"value": v} for k, v in LEARNERS.items()}),
            code_module: str | None = Query(None, min_length=3, max_length=3),
            code_presentation: str | None = Query(None, pattern=r"^20\d\d[BJ]$")):
    """Segment and recommendations of a learner in the data set, for every course they took."""
    t = lookup_table()
    r = t[t.id_student == id_student]
    if code_module:
        r = r[r.code_module == code_module.upper()]
    if code_presentation:
        r = r[r.code_presentation == code_presentation.upper()]
    if r.empty:
        raise HTTPException(404, f"No enrollment found for learner {id_student}")
    personas = {s["name"]: s for s in load_personas()["segments"]}
    out = []
    for _, row in r.iterrows():
        d = {k: (None if (isinstance(v, float) and v != v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
        d["recommendations"] = personas.get(row["persona"], {}).get("recommendations", {})
        out.append(d)
    return {"id_student": id_student, "enrollments": out}


@app.get("/explain/rules", tags=["explain"])
def rules():
    """Readable rules that reproduce most assignments (decision tree of depth 4)."""
    return {"surrogate_tree_depth": 4, "rules": load_rules()}


@app.get("/monitoring/latest", tags=["monitoring"])
def monitoring():
    """Result of the last monitoring run: checks, triggers and decision."""
    p = C.MONITORING_DATA / "monitoring_summary.json"
    if not p.exists():
        raise HTTPException(404, "No monitoring run found")
    return json.loads(p.read_text())
