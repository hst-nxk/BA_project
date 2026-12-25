"""Serving layer shared by the FastAPI service and the Streamlit dashboard.

Two input contracts:
* ``EngineeredProfile`` - the 10 model features (system-to-system integration)
* ``RawActivityProfile`` - counts an LMS can export for one learner in one course;
  converted to the model features by ``features_from_raw`` with the same definitions
  used in training (src/edtech/oulad.py, src/edtech/features.py).
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import config as C

NIGHT = {22, 23, 0, 1, 2, 3, 4, 5}

# Valid requests for the interactive documentation (/docs, "Try it out"): typical learners of the three clusters
EXAMPLE_FEATURES = [
    {"recency_fraction": 0.104, "active_day_fraction": 0.141, "clicks_per_active_day": 15.0, "weekly_cv_active_span": 1.61, "deadline_click_ratio": 3.42,
     "avg_score_scheduled": 57.6, "last_minute_submission_share": 0.25, "video_completion_rate": 0.55, "forum_posts_per_week": 0.0, "night_login_share": 0.23},
    {"recency_fraction": 0.029, "active_day_fraction": 0.405, "clicks_per_active_day": 20.3, "weekly_cv_active_span": 1.01, "deadline_click_ratio": 1.51,
     "avg_score_scheduled": 80.2, "last_minute_submission_share": 0.08, "video_completion_rate": 0.76, "forum_posts_per_week": 0.23, "night_login_share": 0.14},
    {"recency_fraction": 0.836, "active_day_fraction": 0.033, "clicks_per_active_day": 14.2, "weekly_cv_active_span": 0.92, "deadline_click_ratio": 0.72,
     "avg_score_scheduled": 5.2, "last_minute_submission_share": 0.0, "video_completion_rate": 0.53, "forum_posts_per_week": 0.0, "night_login_share": 0.11},
]
EXAMPLE_RAW = {
    "course_length_days": 240, "days_elapsed": 240, "active_days": 32, "last_active_day": 215, "total_clicks": 520, "deadline_window_clicks": 290,
    "deadline_window_days": 27, "scheduled_assessments": 9, "scores": [62, 58, 71, 55, 60, 64, 57], "submissions_last_24h": 3, "videos_started": 40,
    "videos_completed": 22, "forum_posts": 0, "logins": 45, "night_logins": 12,
}


class EngineeredProfile(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": EXAMPLE_FEATURES[:1]})
    recency_fraction: float = Field(..., ge=0, le=1, description="(L - last active day) / (L + 1)")
    active_day_fraction: float = Field(..., ge=0, le=1, description="active days / course days")
    clicks_per_active_day: float = Field(..., ge=0, le=2000)
    weekly_cv_active_span: float = Field(..., ge=0, le=50)
    deadline_click_ratio: float = Field(..., ge=0, le=100)
    avg_score_scheduled: float = Field(..., ge=0, le=100)
    last_minute_submission_share: float = Field(..., ge=0, le=1)
    video_completion_rate: float = Field(..., ge=0, le=1)
    forum_posts_per_week: float = Field(..., ge=0, le=200)
    night_login_share: float = Field(..., ge=0, le=1)


class RawActivityProfile(BaseModel):
    model_config = ConfigDict(json_schema_extra={"examples": [EXAMPLE_RAW]})
    course_length_days: int = Field(240, ge=28, le=400, description="L: scheduled course length in days")
    days_elapsed: int | None = Field(None, ge=1, le=400, description="days observed so far (defaults to L)")
    active_days: int = Field(..., ge=0, le=400, description="days with at least one resource click")
    last_active_day: int | None = Field(None, ge=0, le=400, description="course day of last activity")
    total_clicks: int = Field(..., ge=0, le=1_000_000)
    weekly_clicks: list[int] | None = Field(None, max_length=60, description="clicks per course week, adding up to total_clicks (optional, for burstiness)")
    deadline_window_clicks: int = Field(0, ge=0, description="clicks on deadline days or the 2 days before")
    deadline_window_days: int = Field(27, ge=1, le=400, description="number of such days in the observed period")
    scheduled_assessments: int = Field(..., ge=1, le=50)
    scores: list[float] = Field(default_factory=list, description="scores of submitted assessments (0-100)")
    submissions_last_24h: int = Field(0, ge=0, description="submissions made < 24 h before the deadline")
    videos_started: int = Field(0, ge=0)
    videos_completed: int = Field(0, ge=0)
    forum_posts: int = Field(0, ge=0)
    logins: int = Field(0, ge=0, description="platform logins; required (>= 1) when there is any activity")
    night_logins: int = Field(0, ge=0, description="logins starting 22:00-05:59")

    @model_validator(mode="after")
    def _consistency(self):
        """Reject profiles that cannot come from a real learner instead of scoring them silently."""
        horizon = self.days_elapsed or self.course_length_days
        weeks = self.weekly_clicks or []
        activity = self.active_days or self.total_clicks or self.videos_started or self.forum_posts
        rules = [
            (horizon > self.course_length_days, "days_elapsed cannot exceed course_length_days"),
            (self.active_days > horizon + 1, "active_days cannot exceed observed days"),
            (self.active_days > 0 and self.last_active_day is None, "last_active_day is required when active_days > 0"),
            ((self.last_active_day or 0) > horizon, "last_active_day cannot be later than the last observed day"),
            (self.active_days > (self.last_active_day or 0) + 1 and self.active_days > 0,
             "active_days cannot exceed last_active_day + 1"),
            (self.total_clicks < self.active_days, "total_clicks cannot be lower than active_days (an active day has at least one click)"),
            (self.active_days == 0 and self.total_clicks > 0, "total_clicks must be 0 when active_days is 0"),
            (self.deadline_window_clicks > self.total_clicks, "deadline_window_clicks cannot exceed total_clicks"),
            (self.deadline_window_days > horizon + 1, "deadline_window_days cannot exceed observed days"),
            (any(w < 0 for w in weeks), "weekly_clicks cannot be negative"),
            (len(weeks) > math.ceil((horizon + 1) / 7), "more weekly_clicks values than observed weeks"),
            (bool(weeks) and sum(weeks) != self.total_clicks, "weekly_clicks must add up to total_clicks"),
            (any(not math.isfinite(s) or s < 0 or s > 100 for s in self.scores), "scores must be within 0..100"),
            (len(self.scores) > self.scheduled_assessments, "more scores than scheduled assessments"),
            (self.submissions_last_24h > len(self.scores), "submissions_last_24h cannot exceed number of submissions"),
            (self.videos_completed > self.videos_started, "videos_completed cannot exceed videos_started"),
            (bool(activity) and self.logins == 0, "logins must be at least 1 when the learner has any activity"),
            (self.night_logins > self.logins, "night_logins cannot exceed logins"),
        ]
        for broken, message in rules:
            if broken:
                raise ValueError(message)
        return self


@lru_cache(maxsize=1)
def serving_constants() -> dict:
    """Training-data reference values needed by ``features_from_raw`` (written by ``build_app_data``)."""
    return json.loads((C.APP_DATA / "serving_constants.json").read_text())


def features_from_raw(r: RawActivityProfile) -> dict:
    """Raw LMS counts -> the 10 model features, with the training definitions."""
    k = serving_constants()
    prior = k["video_completion_prior"]
    L = r.days_elapsed or r.course_length_days
    days = L + 1
    weeks = math.ceil(days / 7)
    active = r.active_days > 0
    f = {
        "recency_fraction": ((L - (r.last_active_day or 0)) / days) if active else 1.0,
        "active_day_fraction": r.active_days / days,
        "clicks_per_active_day": r.total_clicks / r.active_days if active else 0.0,
        "avg_score_scheduled": sum(r.scores) / r.scheduled_assessments,
        "last_minute_submission_share": r.submissions_last_24h / len(r.scores) if r.scores else 0.0,
        "video_completion_rate": ((r.videos_completed + 2 * prior) / (r.videos_started + 2)) if r.logins > 0 else 0.0,
        "forum_posts_per_week": r.forum_posts / weeks,
        "night_login_share": r.night_logins / r.logins if r.logins else 0.0,
    }
    share = r.deadline_window_clicks / r.total_clicks if r.total_clicks else 0.0
    f["deadline_click_ratio"] = share / (r.deadline_window_days / days)
    if r.weekly_clicks and active:
        w = np.array(r.weekly_clicks, dtype=float)
        nz = np.flatnonzero(w > 0)
        span = w[nz.min(): nz.max() + 1] if len(nz) else w
        f["weekly_cv_active_span"] = float(span.std() / span.mean()) if span.mean() > 0 else 0.0
    else:  # weekly series not supplied: training median of active learners
        f["weekly_cv_active_span"] = k["median_weekly_cv_active_span"] if active else 0.0
    return f


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(C.MODELS / "segmentation_model.joblib")


@lru_cache(maxsize=1)
def load_personas() -> dict:
    return json.loads((C.MODELS / "personas.json").read_text())


@lru_cache(maxsize=1)
def load_rules() -> str:
    p = C.MODELS / "surrogate_tree_rules.txt"
    return p.read_text() if p.exists() else ""


def predict_features(records: list[dict]) -> list[dict]:
    model = load_model()
    personas = {s["name"]: s for s in load_personas()["segments"]}
    df = pd.DataFrame(records)
    res = model.assign(df)
    Z = model.pipeline.transform(df)
    zdf = pd.DataFrame(Z, columns=model.features())
    out = []
    for i, row in res.iterrows():
        p = personas.get(row["persona"], {})
        drivers = zdf.iloc[i].abs().sort_values(ascending=False).head(3).index.tolist() if row["cluster"] >= 0 else ["active_day_fraction"]
        out.append({
            "segment_id": row["segment_id"], "persona": row["persona"],
            "assignment_confidence": round(float(row["assignment_confidence"]), 3),
            "distance_to_centroid": None if pd.isna(row["distance_to_centroid"]) else round(float(row["distance_to_centroid"]), 3),
            "is_atypical": bool(row["is_atypical"]),
            "top_drivers": [{"feature": d, "value": round(float(df.iloc[i][d]), 4), "z": round(float(zdf.iloc[i][d]), 2)} for d in drivers],
            "recommendations": p.get("recommendations", {}),
            "model_version": model.version,
        })
    return out


def lookup_table() -> pd.DataFrame:
    return pd.read_parquet(C.APP_DATA / "learner_lookup.parquet")


def build_app_data() -> None:
    """Slim tables for the dashboard / API (written by the deployment notebook)."""
    seg = pd.read_parquet(C.PROCESSED / "learner_segments.parquet")
    model = load_model()
    active_train = seg[(seg.split == "train") & (seg.active_days > 0)]
    (C.APP_DATA / "serving_constants.json").write_text(json.dumps({
        "video_completion_prior": round(float(seg.videos_completed.sum() / seg.videos_started.sum()), 6),
        "median_weekly_cv_active_span": round(float(active_train.weekly_cv_active_span.median()), 6)}, indent=2))
    serving_constants.cache_clear()
    cols = C.KEY + ["course_domain", "final_result", "segment_id", "persona", "assignment_confidence", "is_atypical",
                    "engagement_score", "logins_per_week", "submission_rate", "total_clicks", "split"] + model.features()
    seg[cols].to_parquet(C.APP_DATA / "learner_lookup.parquet", index=False)
