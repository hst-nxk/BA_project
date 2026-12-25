# Learner Behavior Segmentation for an Online Learning Platform

Business Analytics capstone. The project finds the behavioural segments of online learners and turns them into
tailored content, pacing and support. The segmentation model is deployed as an API and a dashboard and monitored for
drift.

**Repository:** https://github.com/hst-nxk/BA_project · **Live:** Dashboard https://learner-segmentation-dashboard.onrender.com · API https://learner-segmentation-api.onrender.com/docs

The live services run on a free tier that sleeps when idle: the first visit can take about one minute, and the
dashboard may show a "502" page while it wakes up. Wait a moment and reload.

The written report and the slides are submitted separately. `reports/` (figures, tables, metrics) is regenerated
locally by the notebooks and is not tracked in git.

## Results at a glance

| Segment | Persona | Share | Pass rate | Recommended support |
|---|---|---|---|---|
| S0 | Non-starters | 12.6% | 0.1% | onboarding sequence, reminder on day 10; day-28 tutor-outreach list if capacity allows |
| S1 | Consistent Achievers | 32.1% | 89.6% | enrichment, peer-mentor roles |
| S2 | Last-minute Crammers | 34.4% | 53.3% | mini-deadlines, study-plan coaching |
| S3 | At-risk Disengaged | 20.9% | 0.3% | 14-day inactivity alert → nudge + catch-up path; tutor outreach if capacity allows |

The model is K-Means (k = 3) on 10 behavioural features, plus a rule for non-starters.
* Silhouette 0.21; bootstrap ARI 0.96; ARI 0.84 against a refit on the unseen 2014J cohort.
* Segment-targeted support costs **$133 per extra pass**, vs $424 for tutor calls to random learners (integer programme
  with a budget and a tutor-hour limit). The effects of support are assumptions; targeting stays cheaper in all 1,000
  scenarios in which every effect varies by up to ±50%.
* Monitoring: 2014J → all single-batch checks GREEN, but the multi-cohort trend rule flags the rising share of
  Last-minute Crammers → INVESTIGATE; simulated platform change → RE-CLUSTER.

## Data

* **OULAD** (Open University Learning Analytics Dataset, CC BY 4.0; Kuzilek et al., 2017): 32,593 enrollments,
  10.7M click records. Kaggle: https://www.kaggle.com/datasets/anlgrbz/student-demographics-online-education-dataoulad.
  `scripts/download_oulad.py` downloads the seven tables (about 45 MB) from Kaggle, or from the UCI copy if Kaggle does
  not answer, and checks every file by SHA-256.
* **Synthetic behavioural extension**, generated with Faker and business logic, seed 42:
  * login sessions, device, session length;
  * videos, forum posts;
  * hour-level submission time;
  * injected data defects and bots.

  Each field is documented in `docs/DATA_DICTIONARY.xlsx`.

## Project structure

```
notebooks/           executed notebooks, numbered by project module (sources: notebooks/_src, jupytext percent format)
  01  Module 1  Business understanding & data generation (Spark ETL, KPIs, synthetic data, data dictionary)
  02  Module 2  Exploratory data analysis (distributions, correlations, group comparisons, time series, OLAP)
  03  Module 3  Data quality & cleaning (scorecard, cleaning log, bot detection, before/after)
  04  Module 4  Feature engineering (RFM, encoding, Yeo-Johnson, scaling comparison, PCA, selection)
  05  Module 5  Model development (K-Means k-selection, hierarchical, DBSCAN, validation, stability, surrogate tree)
  05b Module 5 + 8  Personas & recommendations (profiles, early warning, decision EV, LP optimisation, fairness)
  06  Module 6  Model deployment (API tests, consistency, latency, cloud configuration)
  07  Module 7  Model monitoring (PSI/KS, segment shift, centroid shift, Evidently, re-clustering triggers)
      Module 8  final report and slides (submitted separately)
src/edtech/          reusable package: etl_spark, synthetic, cleaning, features, modeling, business, monitoring, serving
app/api/main.py      FastAPI service
app/dashboard/app.py Streamlit dashboard
models/              fitted feature pipeline, segmentation model, surrogate tree, personas.json
monitoring/          Evidently HTML drift reports
docs/                data dictionary, model card, monitoring playbook, deployment guide, lecture alignment
reports/             (generated locally, not in git) figures, tables, metrics
tests/               pytest suite
```

## How to run

**You need** Python 3.10, 3.11 or 3.12 (all three tested; the pinned packages have no builds for 3.14), about 3 GB of
free disk space, 6 GB of free memory and an internet connection. Java 8, 11 or 17 is optional: with Java and Python 3.10
or 3.11 the click log is processed by Spark, otherwise by pandas, and the results are the same. On Windows, unpack the
project into a short path (for example `C:\capstone`), because long folder names can exceed the Windows path limit during
installation.

Open a terminal in the project folder and run:

```powershell
# Windows PowerShell
py -3.11 -m venv .venv                      # or: python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements-dev.txt
.\.venv\Scripts\python scripts\run_notebooks.py
.\.venv\Scripts\python -m pytest -q tests
```

```bash
# macOS / Linux
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python scripts/run_notebooks.py
.venv/bin/python -m pytest -q tests
```

The installation takes about 5 minutes. `run_notebooks.py` downloads OULAD if `data/raw` is empty, executes the eight
notebooks in order (about 8 minutes on a 16-thread laptop) and saves them with their outputs in `notebooks/`. It can
also run single notebooks, for example `run_notebooks.py 05 05b`. Every random step has a fixed seed, so a new run gives
the same numbers as the report.

**API and dashboard.** The fitted model is included, so they start without running the notebooks
(`requirements.txt` is enough). On macOS / Linux replace `.\.venv\Scripts\python` by `.venv/bin/python`.

```powershell
.\.venv\Scripts\python -m uvicorn app.api.main:app --port 8000        # http://127.0.0.1:8000/docs
.\.venv\Scripts\python -m streamlit run app/dashboard/app.py          # http://localhost:8501
```

Cloud deployment (Render / Streamlit Community Cloud / Hugging Face Spaces) is described in `docs/DEPLOYMENT.md`.

## API example

In the browser: open https://learner-segmentation-api.onrender.com/docs, choose an endpoint, then *Try it out* and
*Execute*. The examples are already filled in. From the command line:

```bash
curl -X POST https://learner-segmentation-api.onrender.com/predict -H "Content-Type: application/json" -d '{
  "recency_fraction": 0.08, "active_day_fraction": 0.14, "clicks_per_active_day": 15,
  "weekly_cv_active_span": 1.8, "deadline_click_ratio": 4.0, "avg_score_scheduled": 55,
  "last_minute_submission_share": 0.45, "video_completion_rate": 0.5,
  "forum_posts_per_week": 0.0, "night_login_share": 0.4}'
# -> {"segment_id": "S2", "persona": "Last-minute Crammers", "assignment_confidence": 0.73, ...}
```
