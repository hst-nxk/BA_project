# Data Dictionary

Every synthetically generated field and every engineered feature. `L` = module_presentation_length. Synthetic generation code: `src/edtech/synthetic.py` (seed 42). Anchored = derived from the learner's real OULAD record plus noise. Notes on the terms used are at the end; the same content is in `DATA_DICTIONARY.xlsx`.

## synthetic_login_sessions

| Column | Source | Type | Unit | Valid range | Generation logic / definition | Business assumption | Role |
|---|---|---|---|---|---|---|---|
| session_id | Synthetic | string (UUID4) | - | unique | Faker.uuid4() (seeded, Faker.seed(42)). | One row per authenticated session. | primary key |
| id_student | OULAD key | int | - | existing studentInfo id | Copied from OULAD enrollment. | None: real OULAD field. | foreign key |
| code_module | OULAD key | string | - | AAA..GGG | Copied from OULAD enrollment. | None: real OULAD field. | foreign key |
| code_presentation | OULAD key | string | - | 2013B..2014J | Copied from OULAD enrollment. | None: real OULAD field. | foreign key |
| course_day | Synthetic (anchored) | int | days relative to course start | -30 .. L | Days with real VLE clicks receive 1 + Poisson(habit x (0.25 + 0.004 x clicks)) sessions; extra click-less check-in logins ~ Poisson(0.05 x weeks x (0.5 + active_day_fraction)) on uniform random days before unregistration; non-starters ~ Poisson(1.5) in their first 40 days. | Every day with recorded clicks requires at least one login; heavier days need more sessions; some logins produce no clicks. | raw |
| login_ts | Synthetic | datetime | local time | within presentation calendar | Presentation start (1 Feb for B / 1 Oct for J, assumed) + course_day + login_hour + random minute/second. | Exact OU start dates are not published; 1st of month assumed. | raw |
| login_hour | Synthetic | int | hour of day | 0..23 | floor((chronotype centre + 2.5 x cramming x near_deadline + N(0, 2.0)) mod 24). Chronotype centres: morning 8.5, afternoon 14, evening 20, night 23.5; chronotype ~ Categorical(p / age band), shifted +0.20 to night for cramming > 0.7. | Younger learners study later; deadline pressure pushes study later in the day. | raw |
| device_type | Synthetic | category | - | desktop / mobile / tablet (clean) | 75% learner's primary device (Categorical by age band: 0-35 = 45/45/10, 35-55 = 62/26/12, 55+ = 70/12/18), 25% uniform random. 8% of rows deliberately mislabelled ('PC', 'MOBILE', 'tab'...), 1% set missing. | Device mix by age reflects common LMS usage patterns; label noise mimics multiple client apps. | raw |
| user_agent | Synthetic | string | - | non-empty; one of 2,741 distinct browser strings or 'python-requests/2.31.0' | Sampled from 3,000 Faker.user_agent() draws (2,741 distinct); bot sessions use 'python-requests/2.31.0'. | Browsers identify themselves; scripts often keep the default agent of their HTTP library. | raw |
| session_minutes | Synthetic | float | minutes | 0 < x <= 1440 (clean) | exp(N(log(6 + 1.1 x clicks_in_session), 0.45)). Defects: 2% missing, 0.2% negative, 0.1% > 1440. | Duration grows with interaction volume; log-normal right tail. | raw |
| videos_started | Synthetic | int | count | >= 0 | Poisson(0.15 + 0.06 x content clicks in session), capped by clipping lambda at 8. | Video lectures are part of content resources (oucontent/resource/url...). | raw |
| videos_completed | Synthetic | int | count | 0..videos_started | Binomial(videos_started, clip(video propensity + N(0, 0.08))). Propensity ~ Beta(m x 10, (1 - m) x 10), m = 0.30 + 0.35 x engagement rank + 0.25 x performance rank - 0.12 x cramming. Defect: 0.3% rows completed > started. | More engaged and better-performing learners finish what they start. | raw |
| forum_posts | Synthetic | int | count | >= 0 | Poisson(0.02 x forum clicks in session x sociability), sociability ~ Gamma(1.2, 1) x (0.5 + engagement rank). | OULAD 'forumng' clicks measure reading; posting is a minority behaviour proportional to forum presence. | raw |
| forum_replies | Synthetic | int | count | 0..forum_posts | Binomial(forum_posts, 0.55). | About half of posts are replies to others. | raw |
| (bot accounts) | Synthetic defect | - | - | - | 0.4% of active enrollments receive 400-1,500 extra sessions: uniform hours, 0-0.4 minutes, automation user agent, no videos/posts. | Scripted scraping / credential-sharing traffic present on real platforms. | quality test |
| (duplicate rows) | Synthetic defect | - | - | - | 0.8% of rows duplicated exactly and shuffled. | Client retry / double logging. | quality test |

## synthetic_submission_events

| Column | Source | Type | Unit | Valid range | Generation logic / definition | Business assumption | Role |
|---|---|---|---|---|---|---|---|
| id_assessment | OULAD key | int | - | existing assessments id | One event per real OULAD non-exam, non-banked submission with a known deadline. | None: real OULAD field. | foreign key |
| id_student | OULAD key | int | - | existing studentInfo id | Copied from OULAD studentAssessment. | None: real OULAD field. | foreign key |
| code_module | OULAD key | string | - | AAA..GGG | Copied from OULAD assessments. | None: real OULAD field. | foreign key |
| code_presentation | OULAD key | string | - | 2013B..2014J | Copied from OULAD assessments. | None: real OULAD field. | foreign key |
| assessment_type | OULAD | category | - | TMA / CMA | Copied from OULAD assessments (exams excluded). | None: real OULAD field. | attribute |
| submitted_ts | Synthetic (anchored) | datetime | local time | 2013-01-24 .. 2015-09-15 | Real OULAD submission day + synthetic hour. | Presentation starts on the 1st of the month (see login_ts). | raw |
| deadline_ts | OULAD + assumption | datetime | local time | 2013-02-20 .. 2015-05-30, always 23:59 | Real OULAD deadline day at 23:59. | Deadlines are assumed to close at 23:59. | raw |
| submit_hour | Synthetic | int | hour | 0..23 | If submitted on the deadline day: clip(N(17 + 5 x cramming, 2.5), 0, 23.98); otherwise chronotype centre + N(0, 2.5). | Deadline-day submissions concentrate in the evening, more so for deadline-driven learners. | raw |
| hours_before_deadline | Synthetic (anchored) | float | hours | -8,928 .. 5,920 (negative = late) | (deadline_day - submitted_day) x 24 + (23.983 - submit_hour_fraction). | The day is real; only the hour within the day is simulated. | raw |

## _latent_traits_audit (not a model input)

| Column | Source | Type | Unit | Valid range | Generation logic / definition | Business assumption | Role |
|---|---|---|---|---|---|---|---|
| id_student / code_module / code_presentation | OULAD key | int / string / string | - | existing enrollment | Copied from OULAD enrollment. | None: real OULAD field. | primary key |
| trait_engagement_rank | Synthetic | float | percentile | 0..1 | Percentile rank of real OULAD active_day_fraction. | No further assumption: see the definition. | generation driver |
| trait_performance_rank | Synthetic | float | percentile | 0..1 | Percentile rank of real avg_score_scheduled. | No further assumption: see the definition. | generation driver |
| trait_cramming | Synthetic | float | index | 0..1 | clip(0.50 x rank(deadline_click_ratio) + 0.25 x rank(weekly_cv_active_span) + 0.25 x (1 - rank(mean_days_early)) + N(0, 0.12), 0, 1). | Real deadline-concentrated clicking and late submissions indicate cramming. | generation driver |
| trait_chronotype | Synthetic | category | - | morning/afternoon/evening/night | See login_hour. | No further assumption: see the definition. | generation driver |
| trait_primary_device | Synthetic | category | - | desktop / mobile / tablet | Categorical by age band: 0-35 = 45/45/10 %, 35-55 = 62/26/12 %, 55+ = 70/12/18 % (desktop/mobile/tablet). | Older learners use desktops more often. | generation driver |
| trait_session_habit | Synthetic | float | multiplier | > 0 | LogNormal(0, 0.6). | Some learners open many short sessions, others stay logged in. | generation driver |
| trait_video_propensity | Synthetic | float | probability | 0..1 | See videos_completed. | No further assumption: see the definition. | generation driver |
| trait_sociability | Synthetic | float | index | > 0 | Gamma(1.2, 1) x (0.5 + engagement rank). | No further assumption: see the definition. | generation driver |

## _session_source_audit (not a model input)

| Column | Source | Type | Unit | Valid range | Generation logic / definition | Business assumption | Role |
|---|---|---|---|---|---|---|---|
| session_id | Synthetic | string (UUID4) | - | existing session_id | Same id as in synthetic_login_sessions. | No further assumption: see the definition. | foreign key |
| source | Synthetic | category | - | vle_day / check_in / bot | Which generator step created the session: a real active day, a click-less check-in, or an injected bot. | Kept only to check realism and bot detection. | audit |
| near_deadline | Synthetic | int | flag | 0/1 | 1 if the session falls on a real assessment deadline or one of the 2 days before it. | No further assumption: see the definition. | audit |

## learner_features (enrollment grain)

| Column | Source | Type | Unit | Valid range | Generation logic / definition | Business assumption | Role |
|---|---|---|---|---|---|---|---|
| logins_per_week | Synthetic aggregate | float | logins / week | >= 0 | Cleaned sessions in [0, L] / ceil((L + 1) / 7). | No further assumption: see the definition. | profiling, API |
| login_week_coverage | Synthetic aggregate | float | share | 0..1 | Weeks with >= 1 login / course weeks. | No further assumption: see the definition. | profiling |
| night_login_share | Synthetic aggregate | float | share | 0..1 | Share of sessions starting 22:00-05:59. | No further assumption: see the definition. | model feature |
| preferred_login_period | Synthetic aggregate | category | - | morning/afternoon/evening/night | Modal period of login_hour. | No further assumption: see the definition. | profiling |
| mobile_share | Synthetic aggregate | float | share | 0..1 | Share of sessions on mobile. | No further assumption: see the definition. | profiling |
| mean_session_minutes | Synthetic aggregate | float | minutes | > 0 | Mean cleaned session duration. | No further assumption: see the definition. | profiling |
| video_completion_rate | Synthetic aggregate | float | share | 0..1 | (videos_completed + 2 x global rate) / (videos_started + 2) - Bayesian smoothing; 0 for learners with no logins. | No further assumption: see the definition. | model feature |
| forum_posts_per_week | Synthetic aggregate | float | posts / week | >= 0 | forum_posts / course weeks. | No further assumption: see the definition. | model feature |
| days_to_first_login | Synthetic aggregate | float | days | 0..321; missing if never logged in | Days between enrollment and first activity: first login course_day - date_registration (clipped at 0). | No further assumption: see the definition. | profiling |
| last_minute_submission_share | Synthetic aggregate | float | share | 0..1 | Share of submissions made 0-24 h before the deadline (0 if none submitted). | No further assumption: see the definition. | model feature |
| median_hours_before_deadline | Synthetic aggregate | float | hours | any | Median hours_before_deadline. | No further assumption: see the definition. | profiling |
| recency_fraction | OULAD derived | float | share of course | 0..1 | (L - last active day) / (L + 1); 1 if never active. | None: computed from real OULAD fields. | model feature (R) |
| active_day_fraction | OULAD derived | float | share | 0..1 | Active VLE days in [0, L] / (L + 1). | None: computed from real OULAD fields. | model feature (F) |
| clicks_per_active_day | OULAD derived | float | clicks / active day | >= 0 | total_clicks / active_days. | None: computed from real OULAD fields. | model feature (M) |
| weekly_cv_active_span | OULAD derived | float | ratio | >= 0 | SD / mean of weekly clicks between first and last active week. | None: computed from real OULAD fields. | model feature |
| deadline_click_ratio | OULAD derived | float | ratio | >= 0 (1 = uniform) | Share of clicks on deadline day or 2 days before / share of course days that are such days. | None: computed from real OULAD fields. | model feature |
| avg_score_scheduled | OULAD derived | float | points | 0..100 | Sum of current non-exam scores / scheduled non-exam assessments (non-submission = 0). | None: computed from real OULAD fields. | model feature |
| submission_rate | OULAD derived | float | share | 0..1 | Current non-exam submissions / scheduled. | None: computed from real OULAD fields. | profiling |
| on_time_rate_scheduled | OULAD derived | float | share | 0..1 | On-time submissions / scheduled. | None: computed from real OULAD fields. | profiling |
| total_clicks | OULAD derived | int | clicks | >= 0 | Sum of sum_click in [0, L]. | None: computed from real OULAD fields. | profiling |
| late_click_share | OULAD derived | float | share | 0..1 | Clicks in final third / total clicks. | None: computed from real OULAD fields. | profiling |
| engagement_score | KPI | float | points | 0..100 | 100 x (0.30 pct(active_day_fraction) + 0.20 pct(logins_per_week) + 0.20 video_completion_rate + 0.20 submission_rate + 0.10 pct(forum_posts_per_week)). | None: computed by the project code. | KPI |
| at_risk_outcome | OULAD outcome | int | flag | 0/1 | final_result in {Fail, Withdrawn}. Never a model input. | None: real OULAD field. | KPI / external validation |
| id_student / code_module / code_presentation | OULAD | int / string / string | - | existing enrollment | studentInfo key. | None: real OULAD field. | primary key |
| gender | OULAD | category | - | F / M | studentInfo. | None: real OULAD field. | profiling, fairness check |
| region | OULAD | category | - | 13 UK / Ireland regions | studentInfo. | None: real OULAD field. | profiling |
| highest_education | OULAD | ordinal category | - | 5 levels, No Formal quals .. Post Graduate Qualification | studentInfo. | None: real OULAD field. | profiling, fairness check |
| imd_band | OULAD | ordinal category | - | 10 deciles 0-10% .. 90-100%, or Unknown | studentInfo; index of multiple deprivation of the home area, label '10-20' standardised in Module 3. | None: real OULAD field. | profiling, fairness check |
| age_band | OULAD | ordinal category | years | 0-35 / 35-55 / 55<= | studentInfo. | None: real OULAD field. | profiling, fairness check, generator |
| num_of_prev_attempts | OULAD | int | count | 0..6 | studentInfo. | None: real OULAD field. | early warning |
| studied_credits | OULAD | int | credits | 30..655 | studentInfo. | None: real OULAD field. | early warning |
| disability | OULAD | category | - | N / Y | studentInfo. | None: real OULAD field. | profiling, fairness check |
| final_result | OULAD | category | - | Distinction / Pass / Fail / Withdrawn | studentInfo. Never a model input. | None: real OULAD field. | external validation |
| date_registration / date_unregistration | OULAD | float | course day | -322..167 / -365..444; missing if unknown / not withdrawn | studentRegistration. | None: real OULAD field. | early warning, generator |
| module_presentation_length | OULAD | int | days | 234..269 | courses; called L in this dictionary. | None: real OULAD field. | observation window |
| active_days | OULAD derived | int | days | 0 .. L + 1 | Course days in [0, L] with at least one click. | None: computed from real OULAD fields. | input to features, API |
| first_active_day / last_active_day | OULAD derived | int | course day | 0 .. L; missing if never active | First / last course day with a click. | None: computed from real OULAD fields. | input to features, API |
| forum_clicks / content_clicks / quiz_clicks | OULAD derived | int | clicks | >= 0 | In-window clicks by activity group (forumng; oucontent, resource, url, page...; quiz, questionnaire...). | None: computed from real OULAD fields. | profiling, generator |
| max_daily_clicks / max_daily_records | OULAD derived | int | clicks / rows | >= 0 | Largest value on one course day. | None: computed from real OULAD fields. | outlier analysis |
| early_clicks / mid_clicks / late_clicks | OULAD derived | int | clicks | >= 0 | Clicks in the first / second / last third of the course. | None: computed from real OULAD fields. | input to late_click_share |
| wk_sum / wk_sumsq / wk_active | OULAD derived | float / float / int | clicks / clicks^2 / weeks | >= 0 | Sum and sum of squares of weekly clicks; number of weeks with clicks. | None: computed from real OULAD fields. | input to burstiness |
| pre_course_clicks | OULAD derived | int | clicks | >= 0 | Clicks before course day 0. | None: computed from real OULAD fields. | profiling |
| deadline_click_share | OULAD derived | float | share | 0..1 | Share of in-window clicks on a deadline day or the 2 days before it. | None: computed from real OULAD fields. | input to deadline_click_ratio |
| scheduled_assessments | OULAD derived | int | count | >= 1 | Non-exam assessments of the course with a deadline inside the window. | None: computed from real OULAD fields. | denominator |
| submitted_assessments / scored_count / on_time_submissions | OULAD derived | int | count | >= 0 | Current (not banked) non-exam submissions; those with a mark; those not later than the deadline day. | None: computed from real OULAD fields. | input to rates |
| score_sum / mean_score / exam_score | OULAD derived | float | points | 0..100 per assessment | Sum and mean of non-exam marks; mean exam mark. | None: computed from real OULAD fields. | input to avg_score_scheduled / EDA |
| weighted_score_sum / submitted_weight / banked_assessments | OULAD derived | float / float / int | points x weight / % / count | >= 0 | Weighted marks, weight submitted, results carried over from an earlier presentation. | None: computed from real OULAD fields. | EDA |
| mean_days_early | OULAD derived | float | days | negative = late | Mean of deadline day - submission day. | None: computed from real OULAD fields. | generator anchor |
| observation_weeks | OULAD derived | int | weeks | 34 .. 39 | ceil((L + 1) / 7). | None: computed from real OULAD fields. | denominator |
| active_week_fraction / active_span_weeks | OULAD derived | float / int | share / weeks | 0..1 / 0..39 | Weeks with clicks / course weeks; weeks between first and last active week. | None: computed from real OULAD fields. | EDA |
| weekly_click_cv | OULAD derived | float | ratio | >= 0 | SD / mean of weekly clicks over the whole course. | None: computed from real OULAD fields. | candidate, dropped (redundant) |
| clicks_per_week | OULAD derived | float | clicks / week | >= 0 | total_clicks / observation_weeks. | None: computed from real OULAD fields. | candidate, dropped (redundant) |
| recency_days | OULAD derived | int | days | 0 .. L + 1 | L - last_active_day; L + 1 if never active. | None: computed from real OULAD fields. | input to recency_fraction |
| forum_click_share | OULAD derived | float | share | 0..1 | forum_clicks / total_clicks. | None: computed from real OULAD fields. | profiling |
| days_registration_to_first_activity | OULAD derived | float | days | any | first_active_day - date_registration. | None: computed from real OULAD fields. | profiling |
| course_domain / start_month / presentation_year | OULAD derived | category / category / int | - | STEM, Social Sciences / February, October / 2013, 2014 | From code_module (Kuzilek et al., 2017) and code_presentation. | None: computed from real OULAD fields. | context |
| is_pass / is_withdrawn | OULAD outcome | int | flag | 0/1 | final_result in {Pass, Distinction} / final_result = Withdrawn. Never a model input. | None: real OULAD field. | KPI / external validation |
| no_activity / no_submission | OULAD derived | int | flag | 0/1 | active_days = 0 / submitted_assessments = 0. | None: computed from real OULAD fields. | rule for segment S0 / profiling |
| imd_band_missing / date_registration_missing / withdrawal_inconsistent / clicks_extreme_outlier | cleaning flag | int | flag | 0/1 | Set in Module 3: unknown IMD band; unknown registration day; Withdrawn and unregistration date disagree; clicks > Q3 + 3 IQR within the course. | None: computed by the project code. | data quality |
| logins_total / login_days / login_weeks | Synthetic aggregate | int | sessions / days / weeks | >= 0 | Cleaned sessions in [0, L]; distinct days and weeks with a login. | No further assumption: see the definition. | input to login features, API |
| median_login_hour / first_login_day | Synthetic aggregate | float | hour / course day | 0..23 / -30..L | Median login_hour; first course_day with a login. | No further assumption: see the definition. | profiling |
| videos_started / videos_completed | Synthetic aggregate | int | count | >= 0 | Sum over cleaned sessions in [0, L]. | No further assumption: see the definition. | input to video_completion_rate, API |
| forum_posts / forum_replies | Synthetic aggregate | int | count | >= 0 | Sum over cleaned sessions in [0, L]. | No further assumption: see the definition. | input to forum_posts_per_week, API |
| late_submission_share | Synthetic aggregate | float | share | 0..1 | Share of submissions after the deadline (0 if none submitted). | No further assumption: see the definition. | profiling |
| deadline_day_night_submissions | Synthetic aggregate | float | share | 0..1 | Share of submissions made 0-24 h before the deadline and at 21:00 or later. | No further assumption: see the definition. | profiling |
| split / population | project | category | - | train, monitor / clustered, non-starter (rule-based) | 2013B-2014B = train, 2014J = monitor; active learners are clustered, the others go to S0 by rule. | None: computed by the project code. | evaluation design |
| z_<feature> (10 columns) | model | float | standard deviations | -3.1 .. 3.3 (active learners) | Output of the feature pipeline for the 10 model features (median fill, winsorise p0.5/p99.5, Yeo-Johnson, z-score). | None: computed by the project code. | K-Means input |

## learner_segments (= learner_features + model output)

| Column | Source | Type | Unit | Valid range | Generation logic / definition | Business assumption | Role |
|---|---|---|---|---|---|---|---|
| cluster | model | int | - | -1, 0, 1, 2 | K-Means cluster; -1 = Non-starter rule. | None: computed by the project code. | model output |
| segment_id / persona | model | category | - | S0..S3 / persona name | Segment code and name (archetype matching, business.name_clusters). | None: computed by the project code. | model output |
| distance_to_centroid | model | float | standard deviations | 0.6 .. 6.2; missing for S0 | Euclidean distance to the nearest centroid in z-space. | None: computed by the project code. | model output |
| assignment_confidence | model | float | share | 0..1 | 1 - distance to nearest / distance to second-nearest centroid; 1 for S0. | None: computed by the project code. | model output |
| is_atypical | model | int | flag | 0/1 | distance_to_centroid above the training p95 of that cluster. | None: computed by the project code. | monitoring |

## early-warning features (day 0-27, notebook 05b)

| Column | Source | Type | Unit | Valid range | Generation logic / definition | Business assumption | Role |
|---|---|---|---|---|---|---|---|
| early_clicks / early_active_days / early_forum | OULAD derived | int | clicks / days / clicks | >= 0 | Clicks, active days and forum clicks on days 0-27. | Only facts known at the end of day 27. | early-warning input |
| pre_course_clicks_28 | OULAD derived | int | clicks | >= 0 | Clicks on days -30..-1. | Only facts known at the end of day 27. | early-warning input |
| early_submissions / early_score | OULAD derived | int / float | count / points | >= 0 / 0..100, -1 = no early mark | Assessments due and submitted by day 27; their mean mark. | Only facts known at the end of day 27. | early-warning input |
| early_recency | OULAD derived | int | days | 0..28 | 27 - last active day; 28 if no activity yet. | Only facts known at the end of day 27. | early-warning input |
| early_logins / early_video_rate / early_night | Synthetic aggregate | int / float / float | sessions / share / share | >= 0 / 0..1 / 0..1 | Sessions on days 0-27, their video completion ratio and night share. | Simulated from habits of the whole course, so it can contain information from after day 27 (leakage check in notebook 05b). | early-warning input |

## Notes

* **L** - module_presentation_length: scheduled length of the course in days (234-269). Course day 0 = first day of the presentation.
* **Grain** - One row per enrollment = id_student x code_module x code_presentation (32,593 rows).
* **Synthetic** - Generated by src/edtech/synthetic.py with Faker and numpy, seed 42. Not observed on a real platform.
* **Anchored** - Derived from the learner's real OULAD record plus noise (for example: real submission day + simulated hour).
* **OULAD derived** - Computed from the real OULAD tables only.
* **Defect** - Injected on purpose so that the cleaning rules of Module 3 can be tested against a known truth.
* **(clean)** - Range after Module 3. The raw synthetic log contains the injected defects listed in the table.
* **OULAD source fields** - Documented by the publisher: Kuzilek, Hlosta & Zdrahal (2017), Scientific Data 4:170171, https://doi.org/10.1038/sdata.2017.171
