# %% [markdown]
# # Module 5 (cont.) & 8 — Personas, Recommendations and Prescriptive Analytics
# ML Engineer (evaluation) + business analyst roles.
#
# 1. Segment profiles: behaviour, outcomes, KPIs, context mix (incl. a fairness check)
# 2. What distinguishes each segment (standardised differences) and persona cards
# 3. Weekly engagement time series per persona (Lecture 8.1)
# 4. **Early warning** — can a learner's segment be predicted from the first 4 weeks? (classification, Lecture 10)
# 5. Pedagogical and support recommendations per persona
# 6. **Decision analysis** — expected value of intervening per segment (Lecture 2)
# 7. **Optimisation** — LP allocation of a support budget and tutor capacity (Lecture 3.2) with sensitivity analysis

# %%
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent / "src")) if (Path.cwd().parent / "src").exists() else sys.path.insert(0, "src")
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, confusion_matrix, balanced_accuracy_score
from scipy import stats
from edtech import config as C, business as B, utils as U, viz as V
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 120)

seg = pd.read_parquet(C.PROCESSED / "learner_segments.parquet")
model = joblib.load(C.MODELS / "segmentation_model.joblib")
SEL = model.features()
order = seg.groupby("segment_id").persona.first().sort_index()
PERSONAS = list(order.values)
colors = [V.PERSONA_COLORS[p] for p in PERSONAS]
print(order.to_dict())

# %% [markdown]
# ## 1. Segment profiles

# %%
prof_cols = SEL + ["logins_per_week", "submission_rate", "on_time_rate_scheduled", "median_hours_before_deadline",
                   "days_to_first_login", "mobile_share", "mean_session_minutes", "total_clicks", "engagement_score"]
prof = seg.groupby("persona")[prof_cols].median().reindex(PERSONAS).T
size = seg.persona.value_counts().reindex(PERSONAS)
outcome = pd.crosstab(seg.persona, seg.final_result, normalize="index").reindex(PERSONAS)
kpi = pd.DataFrame({"enrollments": size, "share": (size / len(seg)).round(3),
                    "median_engagement_score": seg.groupby("persona").engagement_score.median().reindex(PERSONAS),
                    "pass_rate": seg.groupby("persona").is_pass.mean().reindex(PERSONAS),
                    "distinction_rate": outcome["Distinction"], "withdrawal_rate": outcome["Withdrawn"],
                    "at_risk_rate": seg.groupby("persona").at_risk_outcome.mean().reindex(PERSONAS)}).round(3)
U.save_table(prof.round(3).reset_index(names="feature"), "m6_profile_medians"); U.save_table(kpi.reset_index(names="persona"), "m6_segment_kpis")
kpi

# %%
prof.round(2)

# %%
fig, ax = plt.subplots(1, 2, figsize=(15, 4.5))
ax[0].barh(PERSONAS[::-1], kpi.share[::-1], color=colors[::-1], height=0.6)
for i, (p, v) in enumerate(zip(PERSONAS[::-1], kpi.share[::-1])):
    ax[0].text(v + 0.005, i, f"{v:.0%} ({kpi.enrollments[p]:,})", va="center", color=V.TEXT)
ax[0].set(title="Segment size (share of 32,593 enrollments)", xlim=(0, 0.45)); ax[0].grid(axis="y", visible=False)
left = np.zeros(len(PERSONAS))
for o in ["Distinction", "Pass", "Fail", "Withdrawn"]:
    v = outcome[o].to_numpy()
    ax[1].barh(PERSONAS, v, left=left, color=V.OUTCOME_COLORS[o], label=o, height=0.6, edgecolor=V.SURFACE, linewidth=2)
    left += v
ax[1].set(title="Final result by segment (outcome never used in training)", xlim=(0, 1)); ax[1].legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.28))
ax[1].invert_yaxis(); ax[1].grid(axis="y", visible=False)
fig.tight_layout(); V.save(fig, "m6_segment_size_outcome"); plt.show()

# %%
# Radar of percentile ranks (relative to all active learners) for the clustered personas
act = seg[seg.cluster >= 0]
pct = act[SEL].rank(pct=True)
rad = pct.groupby(act.persona).median().reindex([p for p in PERSONAS if p != "Non-starters"])
ang = np.linspace(0, 2 * np.pi, len(SEL), endpoint=False).tolist(); ang += ang[:1]
fig = plt.figure(figsize=(9, 7.6)); ax = fig.add_subplot(111, polar=True)
for p, row in rad.iterrows():
    v = row.tolist(); v += v[:1]
    ax.plot(ang, v, color=V.PERSONA_COLORS[p], lw=2.2, label=p); ax.fill(ang, v, color=V.PERSONA_COLORS[p], alpha=0.08)
ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
ax.set_xticks(ang[:-1], [s.replace("_", " ").replace("last minute", "last-minute").replace(" active span", "\n(active span)").replace(" submission share", "\nsubmission share")
                         .replace(" day fraction", "-day\nfraction").replace(" click ratio", "\nclick ratio").replace(" completion rate", "\ncompletion rate")
                         .replace(" login share", "-login\nshare").replace("per active day", "\nper active day").replace("posts per week", "posts\nper week")
                         .replace("score scheduled", "score\n(scheduled)") for s in SEL], fontsize=11)
for lab, a_ in zip(ax.get_xticklabels(), ang[:-1]):
    lab.set_horizontalalignment("center" if abs(np.sin(a_)) < 0.1 else "left" if np.sin(a_) > 0 else "right")
ax.set_ylim(0, 1); ax.set_yticks([0.25, 0.5, 0.75], ["25%", "50%", "75%"], fontsize=9); ax.tick_params(axis="x", pad=6)
fig.suptitle("Behavioural fingerprint (median percentile rank among active learners)", y=1.0, fontsize=13, fontweight="bold")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=11)
V.save(fig, "m6_radar"); plt.show()

# %% [markdown]
# ### Context mix and fairness check
# Demographics were excluded from clustering. We still check whether segments are strongly skewed by protected or
# socio-economic attributes, because interventions targeted by segment could then be unequal in effect.

# %%
ctx = []
for col in ["course_domain", "age_band", "gender", "disability", "highest_education", "imd_band"]:
    t = pd.crosstab(seg[col], seg.persona, normalize="columns").reindex(columns=PERSONAS)
    t.index = [f"{col} = {i}" for i in t.index]; ctx.append(t)
ctx = pd.concat(ctx).round(3); U.save_table(ctx.reset_index(names="attribute"), "m6_context_mix")
from scipy.stats import chi2_contingency
fair = []
for col in ["gender", "disability", "age_band", "imd_band", "highest_education", "course_domain"]:
    ct = pd.crosstab(seg[col], seg.persona); chi2, p, dof, _ = chi2_contingency(ct)
    fair.append({"attribute": col, "cramers_v": np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))), "p_value": p})
fair = pd.DataFrame(fair).round(4); U.save_table(fair, "m6_fairness_cramers_v"); fair

# %% [markdown]
# Associations between segment and demographics are weak (Cramér's V well below 0.3 — the conventional threshold for
# a moderate association). Disadvantage is visible but modest (e.g., lower-education and higher-deprivation learners
# are somewhat over-represented among At-risk Disengaged and Non-starters), so support offered *by segment* reaches
# disadvantaged learners proportionally without using their protected attributes directly.
#
# ## 2. What distinguishes each segment

# %%
dist = []
for p in [x for x in PERSONAS if x != "Non-starters"]:
    a, b = act[act.persona == p], act[act.persona != p]
    for f in SEL + ["logins_per_week", "submission_rate"]:
        d = (a[f].mean() - b[f].mean()) / np.sqrt((a[f].var() + b[f].var()) / 2)
        dist.append({"persona": p, "feature": f, "cohens_d_vs_rest": d})
dist = pd.DataFrame(dist)
top = dist.reindex(dist.cohens_d_vs_rest.abs().sort_values(ascending=False).index).groupby("persona").head(5)
U.save_table(dist.round(3), "m6_cohens_d"); top.round(2).sort_values(["persona", "cohens_d_vs_rest"])

# %%
cards = {
    "Non-starters": "Registered but never opened the course materials in the course window. 89% withdraw and almost none submits anything. The decision window is the first four weeks: reminders from day 10, a tutor-outreach priority list on day 28 (capacity permitting).",
    "At-risk Disengaged": "Started, then drifted away: active on ~3% of course days, last seen early (median recency 0.84 of the course), submit ~9% of assessments, median score 5/100. 65% withdraw, the rest fail — but they did start, so they can still be reached.",
    "Last-minute Crammers": "Active on ~14% of days, with study concentrated on deadline days (3.4x the uniform rate) and bursty weeks; a quarter of work is submitted in the final 24 h (median lead time under 3 hours) and night logins are more common. They submit most work (89%) and score 58 on average: half pass, a third fail - the most 'movable' group.",
    "Consistent Achievers": "Study on ~40% of course days at an even pace, submit everything with a median 41 h to spare, complete ~76% of videos and post in forums. 90% pass, a quarter of them with distinction.",
}
persona_cards = pd.DataFrame({"segment_id": order.index, "persona": PERSONAS, "description": [cards.get(p, "") for p in PERSONAS],
                              "share": kpi.share.values, "pass_rate": kpi.pass_rate.values, "at_risk_rate": kpi.at_risk_rate.values})
persona_cards

# %% [markdown]
# ## 3. Engagement over time by persona (Lecture 8.1)

# %%
day = pd.read_parquet(C.INTERIM / "enrollment_day.parquet", columns=C.KEY + ["date", "clicks"])
day = day[day.date.between(-14, 266)].merge(seg[C.KEY + ["persona"]], on=C.KEY)
day["week"] = day.date // 7
wk = day.groupby(["persona", "week"]).clicks.sum().unstack(0).div(seg.persona.value_counts(), axis=1).fillna(0)
U.save_table(wk.reindex(columns=PERSONAS, fill_value=0).round(2).reset_index(), "m6_weekly_clicks_by_persona")
fig, ax = plt.subplots(figsize=(12, 4.5))
for p in PERSONAS:
    if p in wk:
        ax.plot(wk.index, wk[p].rolling(3, center=True, min_periods=1).mean(), color=V.PERSONA_COLORS[p], label=p)
ax.axvline(0, color=V.TEXT2, ls=":", lw=1)
ax.set(title="Weekly clicks per enrollment by persona (3-week moving average)", xlabel="course week (0 = start)", ylabel="clicks / enrollment")
ax.legend(); V.save(fig, "m6_weekly_by_persona"); plt.show()
first_month = wk.loc[0:3].mean().reindex(PERSONAS).round(1)      # mean clicks per enrollment and week, weeks 0-3
first_month

# %%
# When are learners last seen? (day of the last recorded activity, quartiles per persona)
last_seen = act.groupby("persona").last_active_day.quantile([0.25, 0.5, 0.75]).unstack().reindex([p for p in PERSONAS if p != "Non-starters"])
last_seen.columns = ["25% last seen by day", "50% last seen by day", "75% last seen by day"]
U.save_table(last_seen.reset_index(), "m6_last_seen_day"); last_seen

# %% [markdown]
# Consistent Achievers are about three times as active as everyone else from **week 0** (~118 vs ~39 clicks per week
# in the first month). At-risk Disengaged learners start the course *as active as the Crammers* and then fade within
# ~10 weeks (half of them are last seen by day 41, three quarters by day 76), while Crammers keep following the
# assessment calendar with sharp peaks. Month-1 volume alone therefore separates Achievers and Non-starters, but not yet
# the two middle personas — which the early-warning model confirms. It also shows why an alert after 14 inactive days
# matters: for most At-risk learners it fires within the first half of the course.
#
# ## 4. Early warning: predicting the segment from the first 28 days (Lecture 10 — classification)
# The segmentation itself is retrospective (it uses the whole course). For intervention we need the segment *early*.
# We train a classifier whose inputs come from the **first 28 days**, and whose label is the final segment.

# %%
d28 = pd.read_parquet(C.INTERIM / "enrollment_day.parquet")
d28 = d28[d28.date.between(-30, 27)]
e = d28[d28.date >= 0].groupby(C.KEY).agg(early_clicks=("clicks", "sum"), early_active_days=("date", "nunique"),
                                          early_forum=("forum_clicks", "sum"), early_last_day=("date", "max")).reset_index()
pre = d28[d28.date < 0].groupby(C.KEY).clicks.sum().rename("pre_course_clicks_28").reset_index()
sa = pd.read_csv(C.RAW / "studentAssessment.csv", na_values="?").merge(pd.read_csv(C.RAW / "assessments.csv", na_values="?"), on="id_assessment")
# same cut-off as clicks and sessions: everything known by the end of day 27, i.e. the first 28 days (0–27)
sa = sa[(sa.date <= 27) & (sa.assessment_type != "Exam") & (sa.date_submitted <= 27)]
first_ass = sa.groupby(C.KEY).agg(early_submissions=("id_assessment", "nunique"), early_score=("score", "mean")).reset_index()
sess = pd.read_parquet(C.INTERIM / "sessions_clean.parquet", columns=C.KEY + ["course_day", "login_hour", "videos_started", "videos_completed"])
sess = sess[sess.course_day.between(0, 27)]
es = sess.groupby(C.KEY).agg(early_logins=("course_day", "size"), early_videos_started=("videos_started", "sum"),
                             early_videos_completed=("videos_completed", "sum"),
                             early_night=("login_hour", lambda h: h.isin([22, 23, 0, 1, 2, 3, 4, 5]).mean())).reset_index()
ew = seg[C.KEY + ["segment_id", "persona", "split", "date_registration", "num_of_prev_attempts", "studied_credits"]]
for t_ in [e, pre, first_ass, es]:
    ew = ew.merge(t_, on=C.KEY, how="left")
ew = ew.fillna({c: 0 for c in ["early_clicks", "early_active_days", "early_forum", "pre_course_clicks_28", "early_submissions",
                               "early_logins", "early_videos_started", "early_videos_completed", "early_night"]})
ew["early_recency"] = 27 - ew.early_last_day.fillna(-1)
ew["early_score"] = ew.early_score.fillna(-1)               # -1 = no early marked assessment
ew["early_video_rate"] = ew.early_videos_completed / ew.early_videos_started.replace(0, np.nan)
ew["early_video_rate"] = ew.early_video_rate.fillna(0)
XCOLS = ["early_clicks", "early_active_days", "early_forum", "pre_course_clicks_28", "early_submissions", "early_score",
         "early_logins", "early_video_rate", "early_night", "early_recency", "date_registration", "num_of_prev_attempts", "studied_credits"]
ew["date_registration"] = ew.date_registration.fillna(ew.date_registration.median())
tr_, te_ = ew[ew.split == "train"], ew[ew.split == "monitor"]
rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, class_weight="balanced", random_state=C.SEED, n_jobs=-1)
rf.fit(tr_[XCOLS], tr_.persona)
pred = rf.predict(te_[XCOLS])
ew_bacc = balanced_accuracy_score(te_.persona, pred)
rep = pd.DataFrame(classification_report(te_.persona, pred, output_dict=True)).T.round(3)
U.save_table(rep.reset_index(names="class"), "m6_early_warning_report")
print(f"Early-warning model (day 28) on the unseen 2014J cohort — balanced accuracy {ew_bacc:.3f}")
rep

# %% [markdown]
# **Leakage check — what is really known on day 28?** Three inputs come from the synthetic layer (`early_logins`,
# `early_video_rate`, `early_night`). The generator conditions each learner's synthetic behaviour on habits derived
# from the *whole* course (e.g. video propensity uses the real final engagement and score), so their day-28 values can
# carry some future information that a real platform would not have. We therefore refit the same model on the
# OULAD-only early inputs and compare.

# %%
SYN_EARLY = ["early_logins", "early_video_rate", "early_night"]
XCOLS_REAL = [c for c in XCOLS if c not in SYN_EARLY]
rf_real = RandomForestClassifier(n_estimators=300, min_samples_leaf=20, class_weight="balanced", random_state=C.SEED, n_jobs=-1)
rf_real.fit(tr_[XCOLS_REAL], tr_.persona)
pred_real = rf_real.predict(te_[XCOLS_REAL])
rep_real = pd.DataFrame(classification_report(te_.persona, pred_real, output_dict=True)).T
ew_check = pd.DataFrame({
    "all day-28 inputs": [ew_bacc] + [rep.loc[p, "recall"] for p in PERSONAS],
    "OULAD-only day-28 inputs": [balanced_accuracy_score(te_.persona, pred_real)] + [rep_real.loc[p, "recall"] for p in PERSONAS]},
    index=["balanced accuracy"] + [f"recall: {p}" for p in PERSONAS]).round(3)
U.save_table(ew_check.reset_index(names="metric"), "m6_early_warning_leakage_check")
ew_check

# %% [markdown]
# **When can Non-starters be acted on?** The recall of 1.0 above is measured on day 28. A simpler rule — "no click
# yet" — can be applied earlier; the question is how many of the flagged learners really end up as Non-starters.

# %%
mon_ = seg[seg.split == "monitor"]
ns_rows = []
for D in (10, 14, 28):
    active = d28[d28.date.between(0, D - 1) & (d28.clicks > 0)][C.KEY].drop_duplicates().assign(active=1)
    m_ = mon_[C.KEY + ["persona"]].merge(active, on=C.KEY, how="left")
    flagged = m_[m_.active.isna()]
    tp = int((flagged.persona == "Non-starters").sum())
    ns_rows.append({"rule": f"no click by day {D}", "flagged": len(flagged), "final_non_starters": tp,
                    "precision": tp / len(flagged), "recall": tp / int((mon_.persona == "Non-starters").sum())})
ns_timing = pd.DataFrame(ns_rows).round(3); U.save_table(ns_timing, "m6_non_starter_timing"); ns_timing

# %% [markdown]
# ### Uncertainty of the headline numbers
# The unit of analysis is the **enrollment** (learner × module × presentation), but 3,538 learners have more than one
# enrollment, so enrollments are not fully independent. All 95% intervals below therefore use a **cluster bootstrap
# over learners** (1,000 resamples; all enrollments of a sampled learner are kept together). The classifier is held
# fixed, so the intervals describe sampling variability of the evaluation cohort, not of training.

# %%
def cluster_boot(df, stat, group="id_student", n_boot=1000, seed=C.SEED):
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(df[group])
    order = np.argsort(codes, kind="stable")
    rows_by_g = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rows_by_g[g] for g in rng.integers(0, len(uniq), len(uniq))])
        vals.append(stat(df.iloc[idx]))
    return np.percentile(np.array(vals), [2.5, 97.5], axis=0)

# (a) pass rate per segment, all four cohorts
pr = seg.assign(passed=seg.final_result.isin(["Pass", "Distinction"]).astype(float))
pr_stat = lambda d: d.groupby("persona").passed.mean().reindex(PERSONAS).to_numpy()
pr_ci = cluster_boot(pr, pr_stat)
pass_ci = pd.DataFrame({"persona": PERSONAS, "enrollments": pr.persona.value_counts().reindex(PERSONAS).to_numpy(),
                        "pass_rate": pr_stat(pr), "ci95_low": pr_ci[0], "ci95_high": pr_ci[1]}).round(3)
U.save_table(pass_ci, "m6_pass_rate_ci"); pass_ci

# %%
# (b) day-28 early warning on 2014J: both models, their paired difference, and learners never seen in training
ev = te_[C.KEY + ["persona"]].assign(pred=pred, pred_real=pred_real).reset_index(drop=True)
def ew_stat(d):
    b_all = balanced_accuracy_score(d.persona, d.pred); b_real = balanced_accuracy_score(d.persona, d.pred_real)
    r = lambda col: ((d[col] == "At-risk Disengaged") & (d.persona == "At-risk Disengaged")).sum() / max((d.persona == "At-risk Disengaged").sum(), 1)
    return np.array([b_all, b_real, b_all - b_real, r("pred"), r("pred_real")])
ew_ci = cluster_boot(ev, ew_stat)
seen = set(seg.loc[seg.split == "train", "id_student"])
ev_new = ev[~ev.id_student.isin(seen)]
ew_ci_tab = pd.DataFrame({"metric": ["balanced accuracy, all inputs", "balanced accuracy, OULAD-only inputs",
                                     "difference (all − OULAD-only)", "At-risk recall, all inputs", "At-risk recall, OULAD-only"],
                          "estimate": ew_stat(ev), "ci95_low": ew_ci[0], "ci95_high": ew_ci[1],
                          "new_learners_only": ew_stat(ev_new)}).round(3)
U.save_table(ew_ci_tab, "m6_early_warning_ci")
print(f"2014J: {len(ev):,} enrollments, {ev.id_student.nunique():,} learners; never seen in training: {len(ev_new):,} enrollments")
ew_ci_tab

# %%
cm = pd.DataFrame(confusion_matrix(te_.persona, pred, labels=PERSONAS), index=PERSONAS, columns=PERSONAS)
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
cmn = cm.div(cm.sum(1), axis=0)
im = ax[0].imshow(cmn, cmap=V.SEQUENTIAL, vmin=0, vmax=1)
ax[0].set_xticks(range(len(PERSONAS)), PERSONAS, rotation=30, ha="right"); ax[0].set_yticks(range(len(PERSONAS)), PERSONAS)
for i in range(len(PERSONAS)):
    for j in range(len(PERSONAS)):
        ax[0].text(j, i, f"{cmn.iloc[i, j]:.0%}\n({cm.iloc[i, j]})", ha="center", va="center", fontsize=8,
                   color="white" if cmn.iloc[i, j] > 0.5 else V.TEXT)
ax[0].grid(False); ax[0].set(title="Day-28 early warning: confusion matrix (2014J)", xlabel="predicted", ylabel="actual final segment")
imp = pd.Series(rf.feature_importances_, index=XCOLS).sort_values()
ax[1].barh(imp.index, imp.values, color=V.CATEGORICAL[0], height=0.6); ax[1].set(title="Feature importance (random forest)")
fig.tight_layout(); V.save(fig, "m6_early_warning"); plt.show()
_ = joblib.dump({"model": rf, "features": XCOLS}, C.MODELS / "early_warning_rf.joblib")

# %% [markdown]
# By day 28 the final segment is predictable well above chance (balanced accuracy ≈ 0.73 vs 0.25 for 4 classes),
# on a cohort the model never saw. **Non-starters are found almost perfectly** (recall ≈ 1.0) and Consistent Achievers
# well (≈ 0.77). Future **At-risk Disengaged** learners are the hardest (recall ≈ 0.54): in month 1 many still look
# like Crammers — the difference appears when they stop coming back. Practical use: a cheap automated reminder to every
# learner with no click by day 10 (it reaches all future Non-starters, but only about 57% of those flagged are real
# Non-starters — see the timing table above); on day 28 (about 90% precise) the still-inactive learners form a
# priority list for tutor outreach, served only as far as tutor capacity allows (section 7 shows that the optimal plan
# spends the scarce tutor hours on Crammers first). Learners predicted At-risk, and predicted Crammers with a low early
# score, form a watch list that is re-scored weekly. The model is a decision aid; tutors confirm before acting.
#
# **Leakage check result.** Without the three synthetic early inputs, balanced accuracy drops only from 0.734 to
# 0.707, and At-risk Disengaged recall from 0.543 to 0.493. Most of the early signal therefore comes from real OULAD
# activity (clicks, active days, early assessments); the synthetic inputs add a little, part of which may be
# look-ahead from the generator. The conservative figure for planning is the OULAD-only one (≈ 0.71).
#
# ## 5. Recommendations per persona (content · pacing · support)

# %%
recs = pd.DataFrame([{"persona": p, **B.RECOMMENDATIONS[p]} for p in PERSONAS])
U.save_table(recs, "m6_recommendations"); recs

# %% [markdown]
# ## 6. Decision analysis: is intervening worth it? (Lecture 2)
# For one learner in segment *s* with baseline pass probability p₀ and intervention *i* (cost c, assumed uplift u):
#
# EV(no action) = p₀·V  EV(intervene) = (p₀ + u)·V − c  with V = USD 400 per additional pass.
# Sunk costs (e.g., platform licences) are ignored, as the lecture prescribes. Break-even uplift = c / V.

# %%
segk = kpi.reset_index(names="persona")[["persona", "pass_rate"]]
ev = B.decision_tree_ev(segk)
U.save_table(ev.round(3), "m6_decision_ev"); ev.round(3)

# %%
# The uplift assumed for every persona x intervention (base uplift x segment-fit multiplier), in percentage points
um_base = B.segment_uplift_matrix(PERSONAS)
um_table = (100 * um_base.pivot(index="persona", columns="intervention", values="uplift").reindex(PERSONAS)
            [list(C.INTERVENTION_CATALOGUE)]).round(1)
U.save_table(um_table.reset_index(), "m6_uplift_assumptions"); um_table

# %%
fig, ax = plt.subplots(figsize=(9, 4.5))
uplift = np.linspace(0, 0.2, 41)
for name, (cost, _, _) in C.INTERVENTION_CATALOGUE.items():
    ax.plot(uplift * 100, uplift * C.VALUE_OF_RETAINED_LEARNER - cost, label=f"{name} (${cost:.0f})")
ax.axhline(0, color=V.TEXT2, lw=1)
ax.set(title="Net expected gain per learner vs true uplift (sensitivity)", xlabel="uplift in pass probability (percentage points)", ylabel="net gain (USD)")
ax.legend(); V.save(fig, "m6_ev_sensitivity"); plt.show()

# %% [markdown]
# Every intervention is worth it only above its break-even uplift (0.5 pp for nudges, 8.75 pp for a tutor call). The
# segment fit matters more than the instrument: an expensive tutor call is justified for Non-starters / At-risk
# Disengaged (large room to improve), but has negative expected value for Consistent Achievers, who pass anyway.
#
# ## 7. Optimal allocation of a support budget (Lecture 3.2 — linear programming)
# **Decision variables** x(s, i) = enrollments of segment s receiving intervention i.
# **Objective** maximise expected additional passes Σ x(s,i)·u(s,i).
# **Constraints** Σ x·cost ≤ budget; Σ x·tutor minutes ≤ tutor capacity; Σᵢ x(s,i) ≤ size of segment s; x ≥ 0.
# Planning case: the incoming 2014J cohort (11,260 enrollments), budget USD 60,000, 600 tutor hours. A learner who takes two modules can receive support in each of them.

# %%
cohort = seg[seg.split == "monitor"].persona.value_counts().to_dict()
opt = B.optimise_allocation(cohort, budget=60_000, tutor_hours=600)
alloc = opt["allocation"][["persona", "intervention", "learners_allocated", "uplift", "cost", "spend", "expected_extra_passes"]]
alloc = alloc.round(2).assign(uplift=alloc.uplift.round(4))   # keep the uplift precise: learners x uplift = extra passes
U.save_table(alloc, "m6_lp_allocation")
print(opt["status"]); print(f"expected extra passes: {opt['expected_extra_passes']:.0f} | spend ${opt['spend']:,.0f} | tutor hours {opt['tutor_hours_used']:.0f}")
print("shadow prices:", {k: v for k, v in opt["shadow_prices"].items() if abs(v) > 1e-6})
alloc

# %%
budgets = np.arange(10_000, 160_001, 10_000)
curve = pd.DataFrame([{"budget": b_, **{k: v for k, v in B.optimise_allocation(cohort, b_, 600).items() if k in ("expected_extra_passes", "spend")}} for b_ in budgets])
curve["cost_per_extra_pass"] = curve.spend / curve.expected_extra_passes
fig, ax = plt.subplots(1, 2, figsize=(14, 4.3))
ax[0].plot(curve.budget / 1000, curve.expected_extra_passes, marker="o")
ax[0].set(title="Expected extra passes vs budget (600 tutor hours)", xlabel="budget (USD thousand)", ylabel="extra passes")
ax[1].plot(curve.budget / 1000, curve.cost_per_extra_pass, marker="o", color=V.CATEGORICAL[1])
ax[1].axhline(C.VALUE_OF_RETAINED_LEARNER, color=V.TEXT2, ls=":", lw=1, label="value of one pass ($400)")
ax[1].set(title="Average cost per extra pass", xlabel="budget (USD thousand)", ylabel="USD"); ax[1].legend()
V.save(fig, "m6_lp_sensitivity"); plt.show()
U.save_table(curve.round(2), "m6_lp_budget_curve")

# %%
# Sensitivity on the binding resource: tutor capacity (budget fixed at USD 60,000)
hours = np.arange(100, 2001, 100)
hcurve = pd.DataFrame([{"tutor_hours": h, **{k: v for k, v in B.optimise_allocation(cohort, 60_000, h).items() if k in ("expected_extra_passes", "spend")}} for h in hours])
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(hcurve.tutor_hours, hcurve.expected_extra_passes, marker="o", color=V.CATEGORICAL[2])
ax.axvline(600, color=V.TEXT2, ls=":", lw=1)
ax.set(title="Expected extra passes vs tutor capacity (budget USD 60k)", xlabel="tutor hours available", ylabel="extra passes")
V.save(fig, "m6_lp_tutor_hours"); plt.show()
U.save_table(hcurve.round(2), "m6_lp_tutor_curve")
sp = opt["shadow_prices"]
print(f"Shadow price of a tutor hour: {60 * sp['tutor_minutes']:.3f} extra passes "
      f"= USD {60 * sp['tutor_minutes'] * C.VALUE_OF_RETAINED_LEARNER:.0f} of value; shadow price of budget: {sp['budget']:.4f}")

# %% [markdown]
# **Reading the LP.** With 600 tutor hours the *tutor capacity is the binding constraint*, not money: about USD 39k of
# the USD 60k budget is enough, and extra budget adds nothing (budget shadow price = 0). One more tutor hour is worth
# ≈ 0.22 additional passes (≈ USD 86 of gross value). Each extra hour also moves three Crammers from a USD 2 nudge to
# USD 15 coaching (+USD 39 of spend), so the net gain is ≈ USD 47 per hour: the platform should buy tutor time at up
# to ~USD 47/hour before raising the cash budget. This holds up to ≈ 1,130 tutor hours, where the unspent budget runs
# out and money becomes the binding constraint. The optimal plan gives scarce tutor time to **study-plan coaching for Last-minute
# Crammers** (largest uplift per tutor minute) and cheap automated nudges to the other at-risk segments; it spends
# nothing on Consistent Achievers.

# %%
# Benchmark: segment-blind policy (tutor call to random learners until budget or capacity runs out)
n_blind = min(60_000 / 35, 600 * 60 / 45)
blind_cpp = B.blind_cost_per_pass(cohort, B.segment_uplift_matrix(list(cohort)))
blind = {"learners": n_blind, "extra_passes": n_blind * 35 / blind_cpp, "spend": n_blind * 35, "cost_per_extra_pass": blind_cpp}
kpi_cmp = pd.DataFrame([{"policy": "segment-blind tutor calls", **blind},
                        {"policy": "segment-targeted LP", "learners": float(alloc.learners_allocated.sum()),
                         "extra_passes": opt["expected_extra_passes"], "spend": opt["spend"],
                         "cost_per_extra_pass": opt["spend"] / opt["expected_extra_passes"]}]).round(1)
U.save_table(kpi_cmp, "m6_policy_comparison"); kpi_cmp

# %% [markdown]
# Under the same budget and tutor capacity, targeting by segment reaches far more learners (cheap nudges where they
# suffice, scarce tutor time where it has the largest effect per minute) and cuts the **cost per additional pass** —
# the intervention-cost KPI defined in Module 1 — to well below the USD 400 value of a pass, whereas segment-blind
# tutor calls cost more than a pass is worth. Options whose expected value is below their cost (e.g., any paid support
# for Consistent Achievers) are excluded from the LP. The shadow prices show which constraint binds: an extra tutor hour or
# extra dollar is worth the reported number of additional passes, guiding whether to buy tutor time or budget first.
#
# ### How much does the plan depend on the assumed uplifts?
# All uplifts are planning assumptions, so the conclusions are tested in two ways:
# 1. **All uplifts too high or too low together** — scale every uplift by 0.5 … 1.5.
# 2. **Each uplift wrong on its own** — 1,000 random scenarios in which every persona × intervention uplift is
#    multiplied by an independent factor between 0.5 and 1.5.

# %%
um0 = B.segment_uplift_matrix(list(cohort))
def plan(uplifts):
    o = B.optimise_allocation(cohort, 60_000, 600, uplifts=uplifts)
    a = o["allocation"].assign(hours=lambda d: d.learners_allocated * d.tutor_minutes / 60)
    top = a.sort_values("hours").iloc[-1]
    return {"extra_passes": o["expected_extra_passes"], "spend": o["spend"], "targeted_cost_per_pass": o["spend"] / o["expected_extra_passes"],
            "blind_cost_per_pass": B.blind_cost_per_pass(cohort, uplifts),
            "main_use_of_tutor_time": f"{top.persona}: {top.intervention}" if top.hours > 0 else "none"}
scaled = pd.DataFrame([{"uplift_scale": k, **plan(um0.assign(uplift=um0.uplift * k))} for k in (0.5, 0.75, 1.0, 1.25, 1.5)])
scaled["blind_vs_targeted"] = scaled.blind_cost_per_pass / scaled.targeted_cost_per_pass
U.save_table(scaled.round(2), "m6_uplift_scaling"); scaled.round(2)

# %%
rng = np.random.default_rng(C.SEED)
draws = pd.DataFrame([plan(um0.assign(uplift=um0.uplift * rng.uniform(0.5, 1.5, len(um0)))) for _ in range(1000)])
ratio = draws.blind_cost_per_pass / draws.targeted_cost_per_pass
use = draws.main_use_of_tutor_time.value_counts(normalize=True)
uplift_mc = {"draws": len(draws), "blind_vs_targeted_median": float(ratio.median()), "blind_vs_targeted_p05": float(ratio.quantile(.05)),
             "blind_vs_targeted_p95": float(ratio.quantile(.95)), "blind_vs_targeted_min": float(ratio.min()),
             "main_use_of_tutor_time": use.round(3).to_dict()}
U.save_table(use.round(3).rename("share_of_scenarios").reset_index(), "m6_uplift_scenarios")
print(f"segment-blind calls cost {ratio.median():.1f}x the targeted plan per extra pass (5th-95th percentile {ratio.quantile(.05):.1f}-{ratio.quantile(.95):.1f}, minimum {ratio.min():.1f})")
use

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].hist(ratio, bins=40, color=V.CATEGORICAL[0]); ax[0].axvline(1, color=V.TEXT2, ls=":", lw=1)
ax[0].set(title="Cost per extra pass: segment-blind ÷ targeted (1,000 scenarios)", xlabel="ratio (1 = no advantage)", ylabel="scenarios", xlim=(0, None))
lab_ = [x.replace("_", " ") for x in use.index[::-1]]
ax[1].barh(lab_, use.values[::-1], color=V.CATEGORICAL[2], height=0.6)
for i, v in enumerate(use.values[::-1]): ax[1].text(v + 0.01, i, f"{v:.0%}", va="center")
ax[1].set(title="Where most tutor time goes in the optimal plan", xlabel="share of scenarios", xlim=(0, max(use) + 0.1)); ax[1].grid(axis="y", visible=False)
fig.tight_layout(); V.save(fig, "m6_uplift_robustness"); plt.show()

# %% [markdown]
# **What is robust and what is not.** Targeting itself is robust: in every scenario the segment-blind calls cost
# clearly more per extra pass than the targeted plan, and scaling all uplifts together leaves the allocation of tutor
# time unchanged. *Who* gets the scarce tutor hours is not settled by assumptions: Crammer coaching is the best use in
# about half of the scenarios, and tutor calls to At-risk Disengaged learners are the main alternative. An A/B test should
# therefore compare these two first; its estimates then replace the assumed uplifts in this notebook.
#
# ### How large must that A/B test be?
# Two arms per segment: the tutor-time option against the automated nudge that every learner can get anyway. The table
# gives the learners needed **per arm** to detect the assumed difference in pass rate, and half of it, with 80% power
# (two-sided test of two proportions, α = 0.05).

# %%
def n_per_arm(p1, p2, alpha=0.05, power=0.80):
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    return int(np.ceil(z ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2))
base_p = kpi.pass_rate; um_ = um_base.set_index(["persona", "intervention"]).uplift
ab = []
for persona, option in [("Last-minute Crammers", "study_plan_coaching"), ("At-risk Disengaged", "tutor_outreach_call"), ("Non-starters", "tutor_outreach_call")]:
    nudge = base_p[persona] + um_[persona, "automated_nudges"]
    diff = um_[persona, option] - um_[persona, "automated_nudges"]
    ab.append({"persona": persona, "option_tested_against_nudge": option, "assumed_difference_pp": round(100 * diff, 1),
               "n_per_arm": n_per_arm(nudge, nudge + diff), "n_per_arm_if_effect_is_half": n_per_arm(nudge, nudge + diff / 2)})
ab = pd.DataFrame(ab); U.save_table(ab, "m6_ab_test_sample_size"); ab

# %%
personas_json = {
    "segments": [{"segment_id": sid, "name": p, "color": V.PERSONA_COLORS[p], "description": cards.get(p, ""),
                  "kpis": {k: (float(v) if not isinstance(v, str) else v) for k, v in kpi.loc[p].items()},
                  "profile_medians": {f: float(prof.loc[f, p]) for f in prof.index},
                  "recommendations": B.RECOMMENDATIONS[p]} for sid, p in order.items()],
    "features": SEL,
}
(C.MODELS / "personas.json").write_text(json.dumps(personas_json, indent=2))
U.save_metrics("m6", {"kpi": kpi.reset_index(names="persona").to_dict("records"), "fairness": fair.to_dict("records"),
                      "early_warning_balanced_accuracy": ew_bacc, "early_warning_leakage_check": ew_check.to_dict(), "early_warning_ci": ew_ci_tab.to_dict("records"), "pass_rate_ci": pass_ci.to_dict("records"), "early_warning_report": rep.reset_index(names="class").to_dict("records"),
                      "decision_ev": ev.round(3).to_dict("records"), "lp": {k: v for k, v in opt.items() if k != "allocation"},
                      "lp_allocation": alloc.to_dict("records"), "policy_comparison": kpi_cmp.to_dict("records"),
                      "uplift_scaling": scaled.round(4).to_dict("records"), "uplift_scenarios": uplift_mc,
                      "first_month_clicks": first_month.to_dict(), "cohort_2014J": cohort})
