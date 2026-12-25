"""Automated checks for the pipeline outputs, the transformation code and the API."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PREDICTION_LOG", str(ROOT / "data" / "monitoring" / "test_prediction_log.jsonl"))

from edtech import config as C  # noqa: E402
from edtech.monitoring import psi, segment_trend  # noqa: E402
from edtech.serving import RawActivityProfile, features_from_raw  # noqa: E402

needs_model = pytest.mark.skipif(not (C.MODELS / "segmentation_model.joblib").exists(), reason="run the notebooks first")


def test_psi_zero_for_identical_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(size=5000)
    assert psi(a, a) < 1e-6
    assert psi(a, a + 1.0) > 0.25


def test_segment_trend_flags_three_consistent_moves_only():
    # observed cohort shares 2013B, 2013J, 2014B, 2014J (frozen model)
    shares = pd.DataFrame({"Last-minute Crammers": [0.2639, 0.3435, 0.3471, 0.3765],
                           "Consistent Achievers": [0.4088, 0.3441, 0.2836, 0.2927],
                           "Non-starters": [0.1087, 0.1175, 0.1429, 0.1270]})
    t = segment_trend(shares).set_index("segment")
    assert t.loc["Last-minute Crammers", "flag"]            # +8.0, +0.4, +2.9 pp -> 3 rises, +11.3 pp
    assert not t.loc["Consistent Achievers", "flag"]        # fell twice, then rose
    assert not t.loc["Non-starters", "flag"]
    small = pd.DataFrame({"S": [0.30, 0.31, 0.32, 0.33]})   # 3 rises but only +3 pp in total
    assert not segment_trend(small)["flag"].iloc[0]


needs_app_data = pytest.mark.skipif(not (C.APP_DATA / "serving_constants.json").exists(), reason="run the notebooks first")


@needs_app_data
def test_features_from_raw_definitions():
    r = RawActivityProfile(course_length_days=209, active_days=21, last_active_day=200, total_clicks=420,
                           deadline_window_clicks=126, deadline_window_days=21, scheduled_assessments=6,
                           scores=[60, 70, 80], submissions_last_24h=1, videos_started=10, videos_completed=10,
                           forum_posts=3, logins=40, night_logins=10)
    f = features_from_raw(r)
    assert f["active_day_fraction"] == pytest.approx(21 / 210)
    assert f["recency_fraction"] == pytest.approx(9 / 210)
    assert f["clicks_per_active_day"] == pytest.approx(20)
    assert f["avg_score_scheduled"] == pytest.approx(35)          # non-submissions count as 0
    assert f["deadline_click_ratio"] == pytest.approx((126 / 420) / (21 / 210))
    assert f["night_login_share"] == pytest.approx(0.25)
    assert f["forum_posts_per_week"] == pytest.approx(3 / 30)


VALID_RAW = dict(course_length_days=240, active_days=30, last_active_day=235, total_clicks=450, deadline_window_clicks=260,
                 deadline_window_days=27, scheduled_assessments=9, scores=[55, 60, 48], submissions_last_24h=1,
                 videos_started=10, videos_completed=5, logins=45, night_logins=20)


def test_raw_profile_accepts_consistent_input():
    RawActivityProfile(**VALID_RAW)
    RawActivityProfile(**VALID_RAW, weekly_clicks=[150, 0, 300])
    RawActivityProfile(active_days=0, total_clicks=0, scheduled_assessments=5)          # registered, never started


@pytest.mark.parametrize("change", [
    {"videos_completed": 11},                              # completed > started
    {"last_active_day": 300},                              # after the course end
    {"days_elapsed": 300},                                 # observed longer than the course
    {"days_elapsed": 28, "active_days": 10},               # last activity after the observed period
    {"last_active_day": 5},                                # 30 active days within 6 days
    {"last_active_day": None},
    {"total_clicks": 20, "deadline_window_clicks": 0},     # fewer clicks than active days
    {"active_days": 0},                                    # clicks without an active day
    {"deadline_window_clicks": 2000},                      # more deadline clicks than clicks
    {"weekly_clicks": [-5, 455]},
    {"weekly_clicks": [100, 100]},                         # does not add up to total_clicks
    {"scores": [float("nan")]},
    {"scores": [101]},
    {"scheduled_assessments": 2},                          # more scores than assessments
    {"submissions_last_24h": 4},
    {"logins": 0, "night_logins": 0},                      # activity without a login
    {"night_logins": 46},
])
def test_raw_profile_rejects_impossible_input(change):
    with pytest.raises(ValueError):
        RawActivityProfile(**{**VALID_RAW, **change})


@pytest.mark.skipif(not (C.PROCESSED / "learner_segments.parquet").exists(), reason="run the notebooks first")
def test_segments_cover_every_enrollment_once():
    seg = pd.read_parquet(C.PROCESSED / "learner_segments.parquet")
    assert len(seg) == 32593
    assert seg.duplicated(C.KEY).sum() == 0
    assert seg.segment_id.notna().all()
    assert (seg.loc[seg.no_activity == 1, "segment_id"] == "S0").all()


@pytest.mark.skipif(not (C.INTERIM / "sessions_clean.parquet").exists(), reason="run the notebooks first")
def test_cleaned_sessions_are_valid():
    s = pd.read_parquet(C.INTERIM / "sessions_clean.parquet")
    assert s.session_id.is_unique
    assert s.session_minutes.between(0, 1440).all()
    assert (s.videos_completed <= s.videos_started).all()
    assert set(s.device_type.unique()) <= {"desktop", "mobile", "tablet", "unknown"}
    assert not s.user_agent.str.contains("python-requests").any()


@pytest.mark.skipif(not (C.PROCESSED / "learner_segments.parquet").exists(), reason="run the notebooks first")
def test_data_dictionary_covers_every_generated_column():
    import re

    import pyarrow.parquet as pq
    from edtech import data_dictionary

    documented = {name.strip() for d in data_dictionary.D for name in re.split(r"\s/\s", d["column"])}
    files = [*C.SYNTHETIC.glob("*.parquet"), C.PROCESSED / "learner_segments.parquet"]
    for f in files:
        missing = [c for c in pq.read_schema(f).names if c not in documented and not c.startswith("z_")]
        assert not missing, f"{f.name}: {missing}"


@needs_model
def test_api_end_to_end():
    from fastapi.testclient import TestClient
    from app.api.main import app

    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    ok = dict(recency_fraction=0.85, active_day_fraction=0.03, clicks_per_active_day=12, weekly_cv_active_span=0.8,
              deadline_click_ratio=0.6, avg_score_scheduled=4, last_minute_submission_share=0.0,
              video_completion_rate=0.5, forum_posts_per_week=0.0, night_login_share=0.1)
    r = c.post("/predict", json=ok)
    assert r.status_code == 200 and r.json()["persona"] == "At-risk Disengaged"
    assert c.post("/predict", json={**ok, "avg_score_scheduled": 101}).status_code == 422
    zero = {k: 0 for k in ok} | {"recency_fraction": 1.0}
    assert c.post("/predict", json=zero).json()["segment_id"] == "S0"
    raw = c.post("/predict/raw", json=VALID_RAW)
    assert raw.status_code == 200 and raw.json()["persona"] == "Last-minute Crammers"
    assert c.post("/predict/raw", json={**VALID_RAW, "last_active_day": 300}).status_code == 422
    # NaN is legal in Python's JSON dialect: it must give a 422, not a server error
    r = c.post("/predict", content='{"recency_fraction": NaN}', headers={"content-type": "application/json"})
    assert r.status_code == 422 and "recency_fraction" in r.text
    assert c.get("/learners/1").status_code == 404


@needs_model
def test_documented_examples_work():
    """Every example that /docs offers under "Try it out" is a valid request."""
    from fastapi.testclient import TestClient
    from app.api.main import app

    c = TestClient(app)
    spec, sent = c.get("/openapi.json").json(), 0
    for path, operations in spec["paths"].items():
        for method, op in operations.items():
            if "requestBody" in op:
                model = op["requestBody"]["content"]["application/json"]["schema"]["$ref"].rsplit("/", 1)[1]
                for body in spec["components"]["schemas"][model]["examples"]:
                    assert c.request(method, path, json=body).status_code == 200, (path, body)
                    sent += 1
            for param in op.get("parameters", []):
                for persona, example in param.get("examples", {}).items():
                    r = c.request(method, path.replace("{" + param["name"] + "}", str(example["value"])))
                    assert r.status_code == 200 and persona in {e["persona"].removesuffix("s") for e in r.json()["enrollments"]}
                    sent += 1
    assert sent == 7   # one body for each of the three predict endpoints and four learner IDs
