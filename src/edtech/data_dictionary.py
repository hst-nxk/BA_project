"""Data dictionary (required deliverable): every synthetic field + every engineered feature."""
from __future__ import annotations

import pandas as pd

from . import config as C

COLS = ["table", "column", "source", "dtype", "unit", "valid_range", "generation_logic_or_definition", "business_assumption", "role"]

SYN = "Synthetic"
D = []


def add(table, column, source, dtype, unit, valid, logic, assumption="", role="raw"):
    D.append(dict(zip(COLS, [table, column, source, dtype, unit, valid, logic, assumption, role])))


# ------------------------------------------------------------------ synthetic_login_sessions
T = "synthetic_login_sessions"
add(T, "session_id", SYN, "string (UUID4)", "-", "unique", "Faker.uuid4() (seeded, Faker.seed(42)).", "One row per authenticated session.", "primary key")
add(T, "id_student", "OULAD key", "int", "-", "existing studentInfo id", "Copied from OULAD enrollment.", "", "foreign key")
add(T, "code_module", "OULAD key", "string", "-", "AAA..GGG", "Copied from OULAD enrollment.", "", "foreign key")
add(T, "code_presentation", "OULAD key", "string", "-", "2013B..2014J", "Copied from OULAD enrollment.", "", "foreign key")
add(T, "course_day", SYN + " (anchored)", "int", "days relative to course start", "-30 .. L", "Days with real VLE clicks receive 1 + Poisson(habit x (0.25 + 0.004 x clicks)) sessions; extra click-less check-in logins ~ Poisson(0.05 x weeks x (0.5 + active_day_fraction)) on uniform random days before unregistration; non-starters ~ Poisson(1.5) in their first 40 days.", "Every day with recorded clicks requires at least one login; heavier days need more sessions; some logins produce no clicks.")
add(T, "login_ts", SYN, "datetime", "local time", "within presentation calendar", "Presentation start (1 Feb for B / 1 Oct for J, assumed) + course_day + login_hour + random minute/second.", "Exact OU start dates are not published; 1st of month assumed.")
add(T, "login_hour", SYN, "int", "hour of day", "0..23", "floor((chronotype centre + 2.5 x cramming x near_deadline + N(0, 2.0)) mod 24). Chronotype centres: morning 8.5, afternoon 14, evening 20, night 23.5; chronotype ~ Categorical(p | age band), shifted +0.20 to night for cramming > 0.7.", "Younger learners study later; deadline pressure pushes study later in the day.")
add(T, "device_type", SYN, "category", "-", "desktop | mobile | tablet (clean)", "75% learner's primary device (Categorical by age band: 0-35 = 45/45/10, 35-55 = 62/26/12, 55+ = 70/12/18), 25% uniform random. 8% of rows deliberately mislabelled ('PC', 'MOBILE', 'tab'...), 1% set missing.", "Device mix by age reflects common LMS usage patterns; label noise mimics multiple client apps.")
add(T, "user_agent", SYN, "string", "-", "non-empty; one of 2,741 distinct browser strings or 'python-requests/2.31.0'", "Sampled from 3,000 Faker.user_agent() draws (2,741 distinct); bot sessions use 'python-requests/2.31.0'.", "Browsers identify themselves; scripts often keep the default agent of their HTTP library.")
add(T, "session_minutes", SYN, "float", "minutes", "0 < x <= 1440 (clean)", "exp(N(log(6 + 1.1 x clicks_in_session), 0.45)). Defects: 2% missing, 0.2% negative, 0.1% > 1440.", "Duration grows with interaction volume; log-normal right tail.")
add(T, "videos_started", SYN, "int", "count", ">= 0", "Poisson(0.15 + 0.06 x content clicks in session), capped by clipping lambda at 8.", "Video lectures are part of content resources (oucontent/resource/url...).")
add(T, "videos_completed", SYN, "int", "count", "0..videos_started", "Binomial(videos_started, clip(video propensity + N(0, 0.08))). Propensity ~ Beta(m x 10, (1 - m) x 10), m = 0.30 + 0.35 x engagement rank + 0.25 x performance rank - 0.12 x cramming. Defect: 0.3% rows completed > started.", "More engaged and better-performing learners finish what they start.")
add(T, "forum_posts", SYN, "int", "count", ">= 0", "Poisson(0.02 x forum clicks in session x sociability), sociability ~ Gamma(1.2, 1) x (0.5 + engagement rank).", "OULAD 'forumng' clicks measure reading; posting is a minority behaviour proportional to forum presence.")
add(T, "forum_replies", SYN, "int", "count", "0..forum_posts", "Binomial(forum_posts, 0.55).", "About half of posts are replies to others.")
add(T, "(bot accounts)", SYN + " defect", "-", "-", "-", "0.4% of active enrollments receive 400-1,500 extra sessions: uniform hours, 0-0.4 minutes, automation user agent, no videos/posts.", "Scripted scraping / credential-sharing traffic present on real platforms.", "quality test")
add(T, "(duplicate rows)", SYN + " defect", "-", "-", "-", "0.8% of rows duplicated exactly and shuffled.", "Client retry / double logging.", "quality test")

# --------------------------------------------------------------- synthetic_submission_events
T = "synthetic_submission_events"
add(T, "id_assessment", "OULAD key", "int", "-", "existing assessments id", "One event per real OULAD non-exam, non-banked submission with a known deadline.", "", "foreign key")
add(T, "id_student", "OULAD key", "int", "-", "existing studentInfo id", "Copied from OULAD studentAssessment.", "", "foreign key")
add(T, "code_module", "OULAD key", "string", "-", "AAA..GGG", "Copied from OULAD assessments.", "", "foreign key")
add(T, "code_presentation", "OULAD key", "string", "-", "2013B..2014J", "Copied from OULAD assessments.", "", "foreign key")
add(T, "assessment_type", "OULAD", "category", "-", "TMA | CMA", "Copied from OULAD assessments (exams excluded).", "", "attribute")
add(T, "submitted_ts", SYN + " (anchored)", "datetime", "local time", "2013-01-24 .. 2015-09-15", "Real OULAD submission day + synthetic hour.", "Presentation starts on the 1st of the month (see login_ts).")
add(T, "deadline_ts", "OULAD + assumption", "datetime", "local time", "2013-02-20 .. 2015-05-30, always 23:59", "Real OULAD deadline day at 23:59.", "Deadlines are assumed to close at 23:59.")
add(T, "submit_hour", SYN, "int", "hour", "0..23", "If submitted on the deadline day: clip(N(17 + 5 x cramming, 2.5), 0, 23.98); otherwise chronotype centre + N(0, 2.5).", "Deadline-day submissions concentrate in the evening, more so for deadline-driven learners.")
add(T, "hours_before_deadline", SYN + " (anchored)", "float", "hours", "-8,928 .. 5,920 (negative = late)", "(deadline_day - submitted_day) x 24 + (23.983 - submit_hour_fraction).", "The day is real; only the hour within the day is simulated.")

# ------------------------------------------------------------------ latent traits (audit)
T = "_latent_traits_audit (not a model input)"
add(T, "id_student / code_module / code_presentation", "OULAD key", "int / string / string", "-", "existing enrollment", "Copied from OULAD enrollment.", "", "primary key")
add(T, "trait_engagement_rank", SYN, "float", "percentile", "0..1", "Percentile rank of real OULAD active_day_fraction.", "", "generation driver")
add(T, "trait_performance_rank", SYN, "float", "percentile", "0..1", "Percentile rank of real avg_score_scheduled.", "", "generation driver")
add(T, "trait_cramming", SYN, "float", "index", "0..1", "clip(0.50 x rank(deadline_click_ratio) + 0.25 x rank(weekly_cv_active_span) + 0.25 x (1 - rank(mean_days_early)) + N(0, 0.12), 0, 1).", "Real deadline-concentrated clicking and late submissions indicate cramming.", "generation driver")
add(T, "trait_chronotype", SYN, "category", "-", "morning/afternoon/evening/night", "See login_hour.", "", "generation driver")
add(T, "trait_primary_device", SYN, "category", "-", "desktop | mobile | tablet", "Categorical by age band: 0-35 = 45/45/10 %, 35-55 = 62/26/12 %, 55+ = 70/12/18 % (desktop/mobile/tablet).", "Older learners use desktops more often.", "generation driver")
add(T, "trait_session_habit", SYN, "float", "multiplier", "> 0", "LogNormal(0, 0.6).", "Some learners open many short sessions, others stay logged in.", "generation driver")
add(T, "trait_video_propensity", SYN, "float", "probability", "0..1", "See videos_completed.", "", "generation driver")
add(T, "trait_sociability", SYN, "float", "index", "> 0", "Gamma(1.2, 1) x (0.5 + engagement rank).", "", "generation driver")

# -------------------------------------------------------------- session source (audit)
T = "_session_source_audit (not a model input)"
add(T, "session_id", SYN, "string (UUID4)", "-", "existing session_id", "Same id as in synthetic_login_sessions.", "", "foreign key")
add(T, "source", SYN, "category", "-", "vle_day | check_in | bot", "Which generator step created the session: a real active day, a click-less check-in, or an injected bot.", "Kept only to check realism and bot detection.", "audit")
add(T, "near_deadline", SYN, "int", "flag", "0/1", "1 if the session falls on a real assessment deadline or one of the 2 days before it.", "", "audit")

# ------------------------------------------------------------ enrollment-level features
T = "learner_features (enrollment grain)"
F = [
    ("logins_per_week", SYN + " aggregate", "float", "logins / week", ">= 0", "Cleaned sessions in [0, L] / ceil((L + 1) / 7).", "profiling, API"),
    ("login_week_coverage", SYN + " aggregate", "float", "share", "0..1", "Weeks with >= 1 login / course weeks.", "profiling"),
    ("night_login_share", SYN + " aggregate", "float", "share", "0..1", "Share of sessions starting 22:00-05:59.", "model feature"),
    ("preferred_login_period", SYN + " aggregate", "category", "-", "morning/afternoon/evening/night", "Modal period of login_hour.", "profiling"),
    ("mobile_share", SYN + " aggregate", "float", "share", "0..1", "Share of sessions on mobile.", "profiling"),
    ("mean_session_minutes", SYN + " aggregate", "float", "minutes", "> 0", "Mean cleaned session duration.", "profiling"),
    ("video_completion_rate", SYN + " aggregate", "float", "share", "0..1", "(videos_completed + 2 x global rate) / (videos_started + 2) - Bayesian smoothing; 0 for learners with no logins.", "model feature"),
    ("forum_posts_per_week", SYN + " aggregate", "float", "posts / week", ">= 0", "forum_posts / course weeks.", "model feature"),
    ("days_to_first_login", SYN + " aggregate", "float", "days", "0..321; missing if never logged in", "Days between enrollment and first activity: first login course_day - date_registration (clipped at 0).", "profiling"),
    ("last_minute_submission_share", SYN + " aggregate", "float", "share", "0..1", "Share of submissions made 0-24 h before the deadline (0 if none submitted).", "model feature"),
    ("median_hours_before_deadline", SYN + " aggregate", "float", "hours", "any", "Median hours_before_deadline.", "profiling"),
    ("recency_fraction", "OULAD derived", "float", "share of course", "0..1", "(L - last active day) / (L + 1); 1 if never active.", "model feature (R)"),
    ("active_day_fraction", "OULAD derived", "float", "share", "0..1", "Active VLE days in [0, L] / (L + 1).", "model feature (F)"),
    ("clicks_per_active_day", "OULAD derived", "float", "clicks / active day", ">= 0", "total_clicks / active_days.", "model feature (M)"),
    ("weekly_cv_active_span", "OULAD derived", "float", "ratio", ">= 0", "SD / mean of weekly clicks between first and last active week.", "model feature"),
    ("deadline_click_ratio", "OULAD derived", "float", "ratio", ">= 0 (1 = uniform)", "Share of clicks on deadline day or 2 days before / share of course days that are such days.", "model feature"),
    ("avg_score_scheduled", "OULAD derived", "float", "points", "0..100", "Sum of current non-exam scores / scheduled non-exam assessments (non-submission = 0).", "model feature"),
    ("submission_rate", "OULAD derived", "float", "share", "0..1", "Current non-exam submissions / scheduled.", "profiling"),
    ("on_time_rate_scheduled", "OULAD derived", "float", "share", "0..1", "On-time submissions / scheduled.", "profiling"),
    ("total_clicks", "OULAD derived", "int", "clicks", ">= 0", "Sum of sum_click in [0, L].", "profiling"),
    ("late_click_share", "OULAD derived", "float", "share", "0..1", "Clicks in final third / total clicks.", "profiling"),
    ("engagement_score", "KPI", "float", "points", "0..100", "100 x (0.30 pct(active_day_fraction) + 0.20 pct(logins_per_week) + 0.20 video_completion_rate + 0.20 submission_rate + 0.10 pct(forum_posts_per_week)).", "KPI"),
    ("at_risk_outcome", "OULAD outcome", "int", "flag", "0/1", "final_result in {Fail, Withdrawn}. Never a model input.", "KPI / external validation"),
]
for c, src, dt, u, v, logic, role in F:
    add(T, c, src, dt, u, v, logic, "", role)

# OULAD source fields carried in the same table
O = "OULAD"
for c, dt, u, v, logic, role in [
    ("id_student / code_module / code_presentation", "int / string / string", "-", "existing enrollment", "studentInfo key.", "primary key"),
    ("gender", "category", "-", "F | M", "studentInfo.", "profiling, fairness check"),
    ("region", "category", "-", "13 UK / Ireland regions", "studentInfo.", "profiling"),
    ("highest_education", "ordinal category", "-", "5 levels, No Formal quals .. Post Graduate Qualification", "studentInfo.", "profiling, fairness check"),
    ("imd_band", "ordinal category", "-", "10 deciles 0-10% .. 90-100%, or Unknown", "studentInfo; index of multiple deprivation of the home area, label '10-20' standardised in Module 3.", "profiling, fairness check"),
    ("age_band", "ordinal category", "years", "0-35 | 35-55 | 55<=", "studentInfo.", "profiling, fairness check, generator"),
    ("num_of_prev_attempts", "int", "count", "0..6", "studentInfo.", "early warning"),
    ("studied_credits", "int", "credits", "30..655", "studentInfo.", "early warning"),
    ("disability", "category", "-", "N | Y", "studentInfo.", "profiling, fairness check"),
    ("final_result", "category", "-", "Distinction | Pass | Fail | Withdrawn", "studentInfo. Never a model input.", "external validation"),
    ("date_registration / date_unregistration", "float", "course day", "-322..167 / -365..444; missing if unknown / not withdrawn", "studentRegistration.", "early warning, generator"),
    ("module_presentation_length", "int", "days", "234..269", "courses; called L in this dictionary.", "observation window"),
]:
    add(T, c, O, dt, u, v, logic, "", role)

# Other columns of the same table: intermediate counts, context, flags and labels (none is a model input)
D_, SA = "OULAD derived", SYN + " aggregate"
G = [
    ("active_days", D_, "int", "days", "0 .. L + 1", "Course days in [0, L] with at least one click.", "input to features, API"),
    ("first_active_day / last_active_day", D_, "int", "course day", "0 .. L; missing if never active", "First / last course day with a click.", "input to features, API"),
    ("forum_clicks / content_clicks / quiz_clicks", D_, "int", "clicks", ">= 0", "In-window clicks by activity group (forumng; oucontent, resource, url, page...; quiz, questionnaire...).", "profiling, generator"),
    ("max_daily_clicks / max_daily_records", D_, "int", "clicks / rows", ">= 0", "Largest value on one course day.", "outlier analysis"),
    ("early_clicks / mid_clicks / late_clicks", D_, "int", "clicks", ">= 0", "Clicks in the first / second / last third of the course.", "input to late_click_share"),
    ("wk_sum / wk_sumsq / wk_active", D_, "float / float / int", "clicks / clicks^2 / weeks", ">= 0", "Sum and sum of squares of weekly clicks; number of weeks with clicks.", "input to burstiness"),
    ("pre_course_clicks", D_, "int", "clicks", ">= 0", "Clicks before course day 0.", "profiling"),
    ("deadline_click_share", D_, "float", "share", "0..1", "Share of in-window clicks on a deadline day or the 2 days before it.", "input to deadline_click_ratio"),
    ("scheduled_assessments", D_, "int", "count", ">= 1", "Non-exam assessments of the course with a deadline inside the window.", "denominator"),
    ("submitted_assessments / scored_count / on_time_submissions", D_, "int", "count", ">= 0", "Current (not banked) non-exam submissions; those with a mark; those not later than the deadline day.", "input to rates"),
    ("score_sum / mean_score / exam_score", D_, "float", "points", "0..100 per assessment", "Sum and mean of non-exam marks; mean exam mark.", "input to avg_score_scheduled / EDA"),
    ("weighted_score_sum / submitted_weight / banked_assessments", D_, "float / float / int", "points x weight / % / count", ">= 0", "Weighted marks, weight submitted, results carried over from an earlier presentation.", "EDA"),
    ("mean_days_early", D_, "float", "days", "negative = late", "Mean of deadline day - submission day.", "generator anchor"),
    ("observation_weeks", D_, "int", "weeks", "34 .. 39", "ceil((L + 1) / 7).", "denominator"),
    ("active_week_fraction / active_span_weeks", D_, "float / int", "share / weeks", "0..1 / 0..39", "Weeks with clicks / course weeks; weeks between first and last active week.", "EDA"),
    ("weekly_click_cv", D_, "float", "ratio", ">= 0", "SD / mean of weekly clicks over the whole course.", "candidate, dropped (redundant)"),
    ("clicks_per_week", D_, "float", "clicks / week", ">= 0", "total_clicks / observation_weeks.", "candidate, dropped (redundant)"),
    ("recency_days", D_, "int", "days", "0 .. L + 1", "L - last_active_day; L + 1 if never active.", "input to recency_fraction"),
    ("forum_click_share", D_, "float", "share", "0..1", "forum_clicks / total_clicks.", "profiling"),
    ("days_registration_to_first_activity", D_, "float", "days", "any", "first_active_day - date_registration.", "profiling"),
    ("course_domain / start_month / presentation_year", D_, "category / category / int", "-", "STEM, Social Sciences / February, October / 2013, 2014", "From code_module (Kuzilek et al., 2017) and code_presentation.", "context"),
    ("is_pass / is_withdrawn", "OULAD outcome", "int", "flag", "0/1", "final_result in {Pass, Distinction} / final_result = Withdrawn. Never a model input.", "KPI / external validation"),
    ("no_activity / no_submission", D_, "int", "flag", "0/1", "active_days = 0 / submitted_assessments = 0.", "rule for segment S0 / profiling"),
    ("imd_band_missing / date_registration_missing / withdrawal_inconsistent / clicks_extreme_outlier", "cleaning flag", "int", "flag", "0/1", "Set in Module 3: unknown IMD band; unknown registration day; Withdrawn and unregistration date disagree; clicks > Q3 + 3 IQR within the course.", "data quality"),
    ("logins_total / login_days / login_weeks", SA, "int", "sessions / days / weeks", ">= 0", "Cleaned sessions in [0, L]; distinct days and weeks with a login.", "input to login features, API"),
    ("median_login_hour / first_login_day", SA, "float", "hour / course day", "0..23 / -30..L", "Median login_hour; first course_day with a login.", "profiling"),
    ("videos_started / videos_completed", SA, "int", "count", ">= 0", "Sum over cleaned sessions in [0, L].", "input to video_completion_rate, API"),
    ("forum_posts / forum_replies", SA, "int", "count", ">= 0", "Sum over cleaned sessions in [0, L].", "input to forum_posts_per_week, API"),
    ("late_submission_share", SA, "float", "share", "0..1", "Share of submissions after the deadline (0 if none submitted).", "profiling"),
    ("deadline_day_night_submissions", SA, "float", "share", "0..1", "Share of submissions made 0-24 h before the deadline and at 21:00 or later.", "profiling"),
    ("split / population", "project", "category", "-", "train, monitor / clustered, non-starter (rule-based)", "2013B-2014B = train, 2014J = monitor; active learners are clustered, the others go to S0 by rule.", "evaluation design"),
    ("z_<feature> (10 columns)", "model", "float", "standard deviations", "-3.1 .. 3.3 (active learners)", "Output of the feature pipeline for the 10 model features (median fill, winsorise p0.5/p99.5, Yeo-Johnson, z-score).", "K-Means input"),
]
for c, src, dt, u, v, logic, role in G:
    add(T, c, src, dt, u, v, logic, "", role)

T = "learner_segments (= learner_features + model output)"
for c, dt, u, v, logic, role in [
    ("cluster", "int", "-", "-1, 0, 1, 2", "K-Means cluster; -1 = Non-starter rule.", "model output"),
    ("segment_id / persona", "category", "-", "S0..S3 / persona name", "Segment code and name (archetype matching, business.name_clusters).", "model output"),
    ("distance_to_centroid", "float", "standard deviations", "0.6 .. 6.2; missing for S0", "Euclidean distance to the nearest centroid in z-space.", "model output"),
    ("assignment_confidence", "float", "share", "0..1", "1 - distance to nearest / distance to second-nearest centroid; 1 for S0.", "model output"),
    ("is_atypical", "int", "flag", "0/1", "distance_to_centroid above the training p95 of that cluster.", "monitoring"),
]:
    add(T, c, "model", dt, u, v, logic, "", role)

T = "early-warning features (day 0-27, notebook 05b)"
for c, src, dt, u, v, logic in [
    ("early_clicks / early_active_days / early_forum", D_, "int", "clicks / days / clicks", ">= 0", "Clicks, active days and forum clicks on days 0-27."),
    ("pre_course_clicks_28", D_, "int", "clicks", ">= 0", "Clicks on days -30..-1."),
    ("early_submissions / early_score", D_, "int / float", "count / points", ">= 0 / 0..100, -1 = no early mark", "Assessments due and submitted by day 27; their mean mark."),
    ("early_recency", D_, "int", "days", "0..28", "27 - last active day; 28 if no activity yet."),
    ("early_logins / early_video_rate / early_night", SA, "int / float / float", "sessions / share / share", ">= 0 / 0..1 / 0..1", "Sessions on days 0-27, their video completion ratio and night share."),
]:
    known = ("Simulated from habits of the whole course, so it can contain information from after day 27 (leakage check in notebook 05b)."
             if src == SA else "Only facts known at the end of day 27.")
    add(T, c, src, dt, u, v, logic, known, "early-warning input")


NOTES = [
    ("L", "module_presentation_length: scheduled length of the course in days (234-269). Course day 0 = first day of the presentation."),
    ("Grain", "One row per enrollment = id_student x code_module x code_presentation (32,593 rows)."),
    ("Synthetic", "Generated by src/edtech/synthetic.py with Faker and numpy, seed 42. Not observed on a real platform."),
    ("Anchored", "Derived from the learner's real OULAD record plus noise (for example: real submission day + simulated hour)."),
    ("OULAD derived", "Computed from the real OULAD tables only."),
    ("Defect", "Injected on purpose so that the cleaning rules of Module 3 can be tested against a known truth."),
    ("(clean)", "Range after Module 3. The raw synthetic log contains the injected defects listed in the table."),
    ("OULAD source fields", "Documented by the publisher: Kuzilek, Hlosta & Zdrahal (2017), Scientific Data 4:170171, https://doi.org/10.1038/sdata.2017.171"),
]


def _format_sheet(ws, widths: list[int]) -> None:
    from openpyxl.styles import Alignment, Font, PatternFill

    for i, w in enumerate(widths):
        ws.column_dimensions[chr(65 + i)].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="1F4E8C")
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(vertical="top", wrap_text=True)
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions


def _no_assumption(source: str) -> str:
    """Text for fields that need no business assumption, so that no cell of the dictionary is empty."""
    if source in ("OULAD", "OULAD key", "OULAD outcome"):
        return "None: real OULAD field."
    if source == "OULAD derived":
        return "None: computed from real OULAD fields."
    if source.startswith("Synthetic"):
        return "No further assumption: see the definition."
    return "None: computed by the project code."


def build() -> pd.DataFrame:
    df = pd.DataFrame(D, columns=COLS)
    empty = df.business_assumption == ""
    df.loc[empty, "business_assumption"] = df.source[empty].map(_no_assumption)
    with pd.ExcelWriter(C.DOCS / "DATA_DICTIONARY.xlsx", engine="openpyxl") as xl:
        df.to_excel(xl, index=False, sheet_name="data_dictionary")
        pd.DataFrame(NOTES, columns=["term", "meaning"]).to_excel(xl, index=False, sheet_name="notes")
        _format_sheet(xl.sheets["data_dictionary"], [27, 30, 20, 16, 16, 26, 70, 48, 20])
        _format_sheet(xl.sheets["notes"], [24, 110])
    lines = ["# Data Dictionary", "",
             "Every synthetically generated field and every engineered feature. `L` = module_presentation_length. "
             "Synthetic generation code: `src/edtech/synthetic.py` (seed 42). Anchored = derived from the learner's real OULAD record plus noise. "
             "Notes on the terms used are at the end; the same content is in `DATA_DICTIONARY.xlsx`.", ""]
    for t, g in df.groupby("table", sort=False):
        lines += [f"## {t}", "", "| Column | Source | Type | Unit | Valid range | Generation logic / definition | Business assumption | Role |",
                  "|---|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            lines.append("| " + " | ".join(str(r[c]).replace("|", "/") for c in ["column", "source", "dtype", "unit", "valid_range",
                                                                                 "generation_logic_or_definition", "business_assumption", "role"]) + " |")
        lines.append("")
    lines += ["## Notes", ""] + [f"* **{t}** - {m}" for t, m in NOTES] + [""]
    (C.DOCS / "DATA_DICTIONARY.md").write_text("\n".join(lines), encoding="utf-8")
    return df
