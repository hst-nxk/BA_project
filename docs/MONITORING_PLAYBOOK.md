# Monitoring playbook

Implemented in `src/edtech/monitoring.py`, run by `notebooks/07_Model_Monitoring.ipynb`, shown on the dashboard's
**Monitoring** tab and served by `GET /monitoring/latest`.

## When to run
* **Every new cohort** at day 28 and at course end, against the training reference (2013B–2014B).
* **Weekly** on live API traffic (`prediction_log.jsonl`) once at least 500 predictions have been logged.

## Signals and thresholds

| Check | Signal | AMBER | RED |
|---|---|---|---|
| Feature drift | Population Stability Index per model feature (10 quantile bins of the reference) | any feature > 0.10 | ≥ 2 features > 0.25 |
| Segment share | largest absolute change of a segment's share vs reference | > 5 pp | > 10 pp |
| Centroid shift | K-Means refit on the batch, matched to production centroids (Hungarian), mean distance in SD | > 0.30 | > 0.50 |
| Atypical learners | share with distance to nearest centroid > training p95 of that cluster (expected 5%) | > 8% | > 15% |
| Structure | silhouette of the production assignment, drop vs training | — | > 0.05 |
| Multi-cohort trend | same segment's share moves in the same direction in 3 consecutive cohort steps, ≥ 5 pp in total | yes | — |

The KS test and the Evidently report (Wasserstein distance) are kept as supporting evidence. Their p-values are not
used as triggers: with batches of about 10,000 learners almost every difference is "significant".

## Decision rule and actions

| Outcome | Rule | Action |
|---|---|---|
| **NO ACTION** | all GREEN | Keep the model, archive the report |
| **INVESTIGATE** | 1 RED or any AMBER, including the multi-cohort trend (`segment_trend`) | Check the data pipeline for errors first. Then an analyst reviews the drifted features and course changes (redesign, new assessment calendar, logging) |
| **RE-CLUSTER** | ≥ 2 RED | Refit the pipeline and K-Means on the two most recent cohorts, repeat the choice of k (stability ≥ 0.80), name the personas again and review the recommendations. Give the model a new version and update the reference shares |

## Results so far
* **2014J (real, unseen):** every single-batch check GREEN (max PSI 0.07, max share shift 4.9 pp, centroid shift 0.27 SD,
  atypical 4.7%).
* **Multi-cohort trend: AMBER.** Last-minute Crammers rose in three consecutive steps (26.4% → 34.3% → 34.7% → 37.6%,
  +11.3 pp). Consistent Achievers fell from 40.9% to 28.4% (2014B) and recovered slightly to 29.3%, so they are not
  flagged. **2014J decision: INVESTIGATE.** The model stays in production; an analyst checks the assessment calendar,
  workload and course mix before 2015B.
* **Stress scenario (simulated change):** 6 features RED, share shift ≈ 20 pp, centroid shift 1.8 SD → **RE-CLUSTER**.
