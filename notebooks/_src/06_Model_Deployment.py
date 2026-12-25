# %% [markdown]
# # Module 6 — Model Deployment
# MLOps role. The segmentation is packaged as a **decision-support system** (Lecture 3.1): a *data subsystem*
# (feature store, learner lookup), a *model subsystem* (feature pipeline + K-Means + persona rules) and a
# *user-interface subsystem* (Streamlit dashboard for instructors), connected through a **FastAPI** service.
#
# ```
#  LMS / instructor ──► Streamlit dashboard ──HTTP──► FastAPI /predict ──► FeaturePipeline ─► K-Means ─► persona + recommendations
#                                   │                         │
#                                   └──── learner lookup ◄────┴──── prediction_log.jsonl ──► monitoring (Module 7)
# ```
#
# This notebook (1) builds the slim serving artefacts, (2) exercises every API endpoint with FastAPI's TestClient,
# including invalid input, (3) checks training/serving consistency and latency, and (4) documents the cloud deployment.

# %%
import sys, time, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore", message=".*httpx.*starlette.testclient.*")
ROOT = Path.cwd().parent if (Path.cwd().parent / "src").exists() else Path.cwd()
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from fastapi.testclient import TestClient
from edtech import config as C, serving as S, utils as U

S.build_app_data()
lk = S.lookup_table()
print("lookup table:", lk.shape, f"{(C.APP_DATA / 'learner_lookup.parquet').stat().st_size / 1e6:.1f} MB")
pd.DataFrame([(p.name, f"{p.stat().st_size / 1e3:.0f} kB") for p in sorted(C.MODELS.glob("*")) if p.is_file()], columns=["artefact", "size"])

# %% [markdown]
# ## 1. API endpoints

# %%
import os
os.environ["PREDICTION_LOG"] = str(C.MONITORING_DATA / "test_prediction_log.jsonl")   # keep test traffic out of the live log
from app.api.main import app
client = TestClient(app)
pd.DataFrame([(r.path, ",".join(sorted(r.methods))) for r in app.routes if hasattr(r, "methods") and not r.path.startswith(("/openapi", "/docs", "/redoc"))],
             columns=["path", "methods"])

# %%
client.get("/health").json()

# %%
examples = {
    "steady, early submitter": dict(recency_fraction=0.02, active_day_fraction=0.45, clicks_per_active_day=22, weekly_cv_active_span=0.9,
                                    deadline_click_ratio=1.4, avg_score_scheduled=82, last_minute_submission_share=0.05,
                                    video_completion_rate=0.8, forum_posts_per_week=0.3, night_login_share=0.1),
    "deadline-driven": dict(recency_fraction=0.08, active_day_fraction=0.14, clicks_per_active_day=15, weekly_cv_active_span=1.8,
                            deadline_click_ratio=4.0, avg_score_scheduled=55, last_minute_submission_share=0.45,
                            video_completion_rate=0.5, forum_posts_per_week=0.0, night_login_share=0.4),
    "faded early": dict(recency_fraction=0.85, active_day_fraction=0.03, clicks_per_active_day=12, weekly_cv_active_span=0.8,
                        deadline_click_ratio=0.6, avg_score_scheduled=4, last_minute_submission_share=0.0,
                        video_completion_rate=0.5, forum_posts_per_week=0.0, night_login_share=0.1),
    "never started": dict(recency_fraction=1.0, active_day_fraction=0.0, clicks_per_active_day=0, weekly_cv_active_span=0,
                          deadline_click_ratio=0, avg_score_scheduled=0, last_minute_submission_share=0,
                          video_completion_rate=0, forum_posts_per_week=0, night_login_share=0),
}
res = []
for name, ex in examples.items():
    r = client.post("/predict", json=ex); assert r.status_code == 200, r.text
    j = r.json(); res.append({"example": name, "segment": j["segment_id"], "persona": j["persona"],
                              "confidence": j["assignment_confidence"], "top_driver": j["top_drivers"][0]["feature"]})
pd.DataFrame(res)

# %%
raw = {"course_length_days": 240, "active_days": 30, "last_active_day": 235, "total_clicks": 450,
       "weekly_clicks": [5, 0, 40, 2, 0, 60, 3, 0, 0, 55, 1, 0, 70, 0, 2, 45, 0, 0, 80, 5, 0, 30, 0, 52],
       "deadline_window_clicks": 260, "deadline_window_days": 27, "scheduled_assessments": 9,
       "scores": [55, 60, 48, 62, 58, 50, 61], "submissions_last_24h": 5, "videos_started": 60, "videos_completed": 30,
       "forum_posts": 0, "logins": 45, "night_logins": 20}
r = client.post("/predict/raw", json=raw); print(r.status_code); r.json()

# %%
batch = client.post("/predict/batch", json={"learners": list(examples.values())}).json()
print(batch["segment_counts"])
some = lk.sample(1, random_state=1).iloc[0]
look = client.get(f"/learners/{int(some.id_student)}", params={"code_module": some.code_module}).json()
look["enrollments"][0]["persona"], look["enrollments"][0]["final_result"]

# %% [markdown]
# ### Input validation (bad requests are rejected with HTTP 422, unknown learners with 404)

# %%
bad = [("score above 100", "/predict", {**examples["deadline-driven"], "avg_score_scheduled": 140}),
       ("missing field", "/predict", {k: v for k, v in examples["faded early"].items() if k != "recency_fraction"}),
       ("negative share", "/predict", {**examples["faded early"], "night_login_share": -0.2}),
       ("completed > started videos", "/predict/raw", {**raw, "videos_completed": 99}),
       ("more scores than assessments", "/predict/raw", {**raw, "scheduled_assessments": 3}),
       ("last activity after the course end", "/predict/raw", {**raw, "last_active_day": 300}),
       ("more active days than days until the last activity", "/predict/raw", {**raw, "last_active_day": 5}),
       ("deadline clicks above total clicks", "/predict/raw", {**raw, "deadline_window_clicks": 2000}),
       ("clicks without any active day", "/predict/raw", {**raw, "active_days": 0}),
       ("activity without any login", "/predict/raw", {**raw, "logins": 0, "night_logins": 0})]
checks = [{"case": n, "status": client.post(p, json=b).status_code} for n, p, b in bad]
checks.append({"case": "unknown learner", "status": client.get("/learners/1").status_code})
checks.append({"case": "malformed presentation code", "status": client.get(f"/learners/{int(some.id_student)}", params={"code_presentation": "2014X"}).status_code})
pd.DataFrame(checks)

# %% [markdown]
# ## 2. Training/serving consistency and latency
# ### 2a. Raw counts → features
# `/predict/raw` rebuilds the 10 model features from LMS counts. If its definitions differed from the training code,
# learners would be scored on slightly different inputs (*training/serving skew*). To test this, the raw counts of 300
# random active learners are recreated from the cleaned data and sent through the same function, and the result is
# compared with the features the model was trained on.

# %%
from edtech import oulad
seg = pd.read_parquet(C.PROCESSED / "learner_segments.parquet")
asm = oulad.read_raw()["assessments"]
dl = asm[(asm.assessment_type != "Exam") & asm.date.notna()]
near = {k: {int(d) - j for d in g.date for j in (0, 1, 2)} for k, g in dl.groupby(["code_module", "code_presentation"])}
rs = seg[seg.active_days > 0].sample(300, random_state=C.SEED)
day = pd.read_parquet(C.INTERIM / "enrollment_day.parquet", columns=C.KEY + ["date", "clicks"]).merge(rs[C.KEY + ["module_presentation_length"]], on=C.KEY)
day = day[(day.date >= 0) & (day.date <= day.module_presentation_length)]
by_learner = {k: g for k, g in day.groupby(C.KEY)}
raw_feats = []
for _, r in rs.iterrows():
    g, L, n_sub = by_learner[tuple(r[C.KEY])], int(r.module_presentation_length), int(r.submitted_assessments)
    nd = near[(r.code_module, r.code_presentation)]
    prof = S.RawActivityProfile(
        course_length_days=L, active_days=g.date.nunique(), last_active_day=int(g.date.max()), total_clicks=int(g.clicks.sum()),
        weekly_clicks=g.groupby(g.date // 7).clicks.sum().reindex(range(L // 7 + 1), fill_value=0).astype(int).tolist(),
        deadline_window_clicks=int(g.clicks[g.date.isin(nd)].sum()), deadline_window_days=len(nd),
        scheduled_assessments=int(r.scheduled_assessments), scores=[r.score_sum / n_sub] * n_sub if n_sub else [],
        submissions_last_24h=round(r.last_minute_submission_share * n_sub), videos_started=int(r.videos_started),
        videos_completed=int(r.videos_completed), forum_posts=int(r.forum_posts), logins=int(r.logins_total),
        night_logins=round(r.night_login_share * r.logins_total))
    raw_feats.append(S.features_from_raw(prof))
FEATS = S.load_model().features()
gap = (pd.DataFrame(raw_feats)[FEATS].to_numpy() - rs[FEATS].fillna(0).to_numpy())
raw_agree = float(np.mean([o["segment_id"] == s for o, s in zip(S.predict_features(raw_feats), rs.segment_id)]))
raw_check = {"learners": len(rs), "max_abs_feature_gap": float(np.abs(gap).max()), "segment_agreement": raw_agree}
raw_check

# %% [markdown]
# ### 2b. Stored segments and latency
# The API must reproduce exactly the segments stored by the training notebook.

# %%
sample = seg.sample(2000, random_state=C.SEED)
payload = {"learners": sample[S.load_model().features()].fillna(0).round(10).to_dict("records")}
t0 = time.time(); out = client.post("/predict/batch", json=payload).json(); dt = time.time() - t0
agree = np.mean([o["segment_id"] == s for o, s in zip(out["results"], sample.segment_id)])
lat = []
for _ in range(50):
    t1 = time.time(); client.post("/predict", json=examples["deadline-driven"]); lat.append(1000 * (time.time() - t1))
serve = {"batch_2000_seconds": dt, "agreement_with_training_assignment": agree,
         "single_request_p50_ms": float(np.percentile(lat, 50)), "single_request_p95_ms": float(np.percentile(lat, 95))}
U.save_metrics("m6_deploy", {**serve, "raw_path_check": raw_check, "validation_checks": checks, "examples": res}); serve

# %% [markdown]
# Both paths agree with training: the raw-count endpoint rebuilds the same feature values, and the served segments
# match the stored ones for every sampled learner. Prediction is cheap (nearest centroid on 10 numbers), so a
# single free-tier instance comfortably serves an LMS with thousands of requests per hour.
#
# ## 3. Cloud deployment (free tier)
# The repository contains everything needed; see `docs/DEPLOYMENT.md` for step-by-step instructions.
#
# | Component | Platform (free tier) | Entry point | Config |
# |---|---|---|---|
# | FastAPI service | **Render** web service | `uvicorn app.api.main:app --host 0.0.0.0 --port $PORT` | `render.yaml`, `requirements.txt` |
# | Streamlit dashboard | **Render** web service *or* **Streamlit Community Cloud** | `streamlit run app/dashboard/app.py` | `render.yaml`, env `API_URL` |
# | Alternative (single container) | **Hugging Face Spaces** (Docker) | `Dockerfile` (port 7860) | dashboard with in-process model |
#
# The dashboard calls the API when `API_URL` is configured and falls back to the in-process model otherwise, so a
# cold-starting free API instance never breaks the instructor's view. Every API prediction is logged for monitoring.
