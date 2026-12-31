# Decision Log

Append-only. One entry per material choice. Newest at the bottom.

## D001 — Sales zeros are real observations

**Decision:** Do not interpolate or fill observed sales zeros.

**Reason:** The dataset has a complete weekly grid. A recorded zero is an observation ("nothing sold"), not missing data.

**Revisit if:** stockout, availability, missed-sales, or other censoring information becomes available that allows us to distinguish genuine zero demand from constrained demand.

## D002 — Price forward-fill, per series

**Decision:** Forward-fill price within each Client | Warehouse | Product series only; leave leading NaNs unchanged.

**Reason:** Price appears transaction-derived and sticky — it is observed on sale weeks, and no rows were found where sales > 0 while price was NaN. The last observed price is therefore used as the working estimate for subsequent sale-less weeks.

Leading NaNs are preserved because no historical price was yet observed. Do not backward-fill them, because doing so would use future information.

Preserve a `price_was_missing` flag before forward-filling.

**Revisit if:** a non-transaction price source, promotion file, price history, or other better price information becomes available.

## D003 — Merge validated one-to-one

**Decision:** Sales ↔ price merge uses `validate="one_to_one"`.

**Reason:** Client | Warehouse | Product | date should uniquely identify a row on both sides. Fail loudly on duplicates rather than silently multiplying rows.

**Revisit if:** the underlying data model changes and multiple records per series-date become legitimate.

## D004 — Local validation for a finished competition

**Decision:** Hold out the final 13 weeks of Phase-0 history, generate forecasts for those weeks using only earlier information, and score them using the official competition metric.

**Reason:** The competition is closed, so the local validation setup should reproduce the real forecasting task as faithfully as possible.

**Revisit if:** competition documentation or available historical phases suggest a more faithful rolling or multi-window validation design.

## D005 — Advanced model scope deferred

**Decision:** Deep learning, foundation forecasting models, and advanced ensembling are not required for the first portfolio delivery.

**Reason:** The initial milestone is time-boxed and can demonstrate strong forecasting practice using baselines and global machine-learning models.

These topics are NOT removed from the learning roadmap. Introduce them when conceptually relevant and revisit them for deeper implementation later.

**Revisit if:** the simpler/global ML approaches plateau, the project finishes ahead of schedule, or an advanced method offers a clear learning or performance benefit.

## D006 — Direct (horizon-as-feature) multi-step strategy, not recursive

**Decision:** The first global LightGBM model uses a direct multi-step strategy: one model, `horizon` (1..13) included as a feature, with every lag/rolling/price feature computed relative to a fixed forecast origin rather than relative to the target row.

**Reason:** A 13-week-ahead forecast cannot use lag features built by shifting the continuous historical series and then slicing out the holdout rows — for horizon h>1 that silently leaks real holdout actuals into the "lag" features (e.g. a naive lag_1 feature for holdout week 2 would be the true sales value from holdout week 1, which a real forecaster standing at the origin would not yet know). Two standard fixes exist: recursive (predict h=1, feed the prediction back in as if actual, repeat) or direct (reframe training so every example's features are origin-relative and horizon is explicit). Direct is chosen for the first model because it has no compounding-error feedback loop to get wrong, is simpler to verify as leakage-free by construction, and is the standard approach for global panel-forecasting models (vs. classical single-series recursive methods).

**Revisit if:** direct-strategy accuracy plateaus and recursive (or a hybrid, or per-horizon direct models instead of horizon-as-feature) is worth the added complexity to try.

## D007 — LightGBM objective: plain regression (L2), not Tweedie

**Decision:** The first global LightGBM model uses `objective="regression"` (L2/squared error), not `"tweedie"`.

**Reason:** Tweedie loss is common practitioner guidance for zero-inflated, right-skewed demand data (tier-3 evidence, e.g. widely used in M5-competition-style solutions), so it was tried alongside L1 and L2. **Correction (caught by external review, see D008):** the first pass selected the winner by comparing scores computed directly on the true 13-week holdout — Tweedie 0.7414, L1 0.6145, L2 0.4955 — which uses the holdout for model selection and optimistically biases the reported number. Redone correctly: all three were compared on a purged internal validation set only (D008) — Tweedie 0.8253, L1 0.6430, L2 0.5052 — L2 still wins, same ranking, so the *choice* was right, just reached the wrong way the first time. The one honest look at the true holdout with the L2 model then scored **0.4989** (not 0.4955) — worse than the peeked number, exactly as expected once selection bias is removed. This is a development-holdout result, not a pristine one (see D008): the holdout was already inspected during the flawed first pass.

**Revisit if:** the feature set or model architecture changes substantially (e.g. per-segment models, a hurdle/two-stage model for the sparse segment specifically), since Tweedie's zero-inflation handling may earn back its advantage under a different setup than tried here.

**Second correction (Session 5, D009/D010 — appended, not rewritten, per the append-only log policy since this entry was already published):** two things above don't hold up under fully corrected methodology. (1) "The one honest look" wording is historically imprecise — even at the time this was written, the holdout had already been inspected during the flawed first Session 4 pass described above; later documentation correctly calls it a development holdout, and this entry's phrase should be read as historical, not literal. (2) The Tweedie-vs-L2 gap reported here (0.8253 vs. 0.5052 on internal validation) turned out to be substantially a methodology artifact: Session 5 found that validation scoring itself was contaminated by LightGBM's own built-in metric riding alongside the intended one during early stopping (D010). Re-run with that fixed, Tweedie (mean-of-origin 0.5490) is nearly tied with regression (0.5510) — regression still wins the origin-count comparison (9/15) and remains the simpler choice, so the *decision* is unchanged, but the large gap originally reported here was not real.

## D008 — Purge fit/validation overlap; never use the true holdout for model/objective selection

**Decision:** (1) Any internal train/validation split built from overlapping direct-multi-horizon origins must be purged: `max(fit_origins) + max(horizons) < min(val_origins)`, enforced by `src/features.py::purge_fit_origins()` and asserted explicitly rather than assumed. (2) Never use the final holdout for model, objective, feature, or hyperparameter selection. Evaluate it only after the complete modeling decision is frozen. ("One look per major decision" is deliberately not the rule — that phrasing could be gamed into repeated holdout-guided decisions dressed up as separate "major" ones. The rule is one final evaluation of a frozen pipeline, full stop.)

**Reason:** Both violations were made in Session 4's first pass and caught by external review, not self-caught. (1) Sampling "the last few origins" as validation without purging let fit-origin targets (via horizons reaching up to 13 weeks out) land on or past calendar dates the validation set was nominally checking generalization to — contaminating the early-stopping signal, though it never touched the real holdout. (2) Comparing Tweedie/L1/L2 by their scores on the true holdout turned that holdout into a de facto model-selection set: the reported 0.4955 was optimistic by construction, confirmed empirically once corrected (0.4989 — worse, as expected). D004 established holding out the final 13 weeks; this decision makes explicit the corollary D004 didn't spell out — holding it out means not using it for *any* selection, only a single final evaluation.

**Revisit if:** never, as a general rule — this is a permanent process constraint, not an empirical finding to be overturned by evidence. Re-affirm it explicitly whenever a new model/feature/hyperparameter comparison is designed in a later session.

## D009 — Session 5: rolling-origin CV, tuned hyperparameters, no segment split (final, after three review passes)

**Decision:** (1) Use `rolling_origin_folds()` (3 walk-forward, purged folds) for any model/hyperparameter comparison going forward, scored by the **mean of origin-level scores** (`vn1_score_by_group`), not one pooled fold-aggregate — pooling lets one origin's bias cancel another's and hides how consistently a config wins. (2) LightGBM hyperparameters: `num_leaves=127, learning_rate=0.05, min_child_samples=50, n_estimators=2000` (early-stopped), replacing Session 4's untuned `num_leaves=63`. (3) Keep `objective="regression"` over Tweedie/L1. (4) Keep one global model — do not split into segment-specific models. (5) Early stopping must be exclusively driven by the real VN1 score, not a proxy or an unintentionally-still-registered built-in metric — see D010, a separate permanent process rule this session's review also produced.

**This entry went through three review passes before anything was committed** — each caught a real, distinct problem, and the third one (D010's early-stopping exclusivity bug) turned out to have distorted more of this session's findings than just the headline number. The numbers below are the final, fully corrected ones; see D007's appended correction and PROGRESS.md Session 5 for the fuller history of what changed between passes and why.

- **Objective**: regression (mean-of-origin 0.5510) vs. tweedie (0.5490) vs. regression_l1 (0.6503). L1 is clearly worse. **Tweedie is nearly tied with regression** — compared origin-by-origin, regression wins 9/15, tweedie wins 6/15, mean diff only −0.0020. Kept `regression` (wins the origin-count comparison, simpler — no variance-power hyperparameter) — but the large gap reported in earlier passes (as big as 0.55 vs 0.78) was substantially a D010 methodology artifact, not a real difference between the objectives.
- **Hyperparameters**: `num_leaves=200` (mean-of-origin 0.5459) nominally beat `127` (0.5482), but is the largest value tested (a search-boundary result). Origin-by-origin: 200 wins only 9/15, mean diff −0.0023 — practically tied. **Kept the simpler `num_leaves=127`**, not the boundary value.
- **Sparse-segment investigation**: a model trained only on sparse-segment rows scored 1.2929 (mean) vs. the global model's 1.2990 on the same sparse rows — **now nearly tied**, not clearly worse as earlier passes reported (as far apart as 1.4694 vs 1.3952 pre-D010-fix). **Decision unchanged in practice** (kept one global model — the difference is too small to justify a second model's complexity) but the earlier claim of a clear negative result does not survive the corrected methodology and should not be repeated as strong evidence. (This comparison was scored at the fold-pooled level, not re-verified origin-by-origin like the two comparisons above — a known, minor gap in rigor, not expected to change the conclusion given how small the difference is.)
- **LightGBM vs. MA4, origin by origin, across all 15 rolling-CV validation origins** (MA4 = each origin's own `roll_mean_4` feature): LightGBM wins **8/15**, MA4 wins **7/15** (median diff −0.0006, essentially even). Mean diff favors LightGBM (−0.0352) but a **leave-one-out sensitivity check** shows most of that mean advantage depends on one origin (2022-12-19, a year-end forecast origin where MA4 performed exceptionally poorly — MA4 scores 1.10 there, LightGBM 0.58 — seasonality is a plausible hypothesis for why, but not established by this comparison alone): excluding it, the mean diff nearly vanishes (−0.0004). The one **robust, consistent** advantage, confirmed with absolute/normalized bias measures rather than a signed mean that can hide cancellation across origins: bias control is genuinely tighter — mean |bias| 87,270 vs. MA4's 270,009 (~3.1x), mean normalized |bias| (as a share of that origin's demand) 0.0286 vs. 0.0850 (~3.0x) — both LightGBM and MA4 skew toward net under-forecasting (10/15 and 12/15 origins respectively) but LightGBM does so less consistently.
- **Final development-holdout evaluation** (fully corrected configuration): LightGBM **0.4996**, MA4 **0.4987** — **MA4 very slightly wins this single point**, the opposite of the rolling-CV win-rate. Consistent with "evidence is mixed, margin is small either way" — this single development-holdout point (already inspected across Sessions 3, 4, and three passes of Session 5) should not be read as stronger evidence than the 15-origin rolling comparison; if anything it's the noisier of the two estimates.

**Honest conclusion (revised twice now — first from "clearly ahead of MA4" to "modest edge," now to this):** evidence is mixed. LightGBM provides substantial protection during one extreme period and controls portfolio bias more tightly (a real, robustly-measured advantage), but LightGBM wins slightly more origins while MA4 wins the development-holdout point, and the two perform about as well as each other at the median origin. This is not proof that LightGBM adds reliable value over MA4 — it is a real, if narrow and concentrated, difference whose practical significance the actual Phase 1 result will help settle.

**Revisit if:** a richer feature set or different model architecture (e.g. a two-stage hurdle model where both stages still train on all data, not just sparse rows) might change whether segment specialization helps. Also revisit the 127-vs-200-leaves and regression-vs-tweedie ties, and the sparse-segment fold-pooled (not origin-level) comparison, if a denser origin sample or richer features later separates any of them more clearly.

## D010 — LightGBM early stopping must be exclusively driven by the real target metric

**Decision:** Whenever a custom LightGBM eval metric drives model/iteration selection, set `metric="None"` on the estimator and `first_metric_only=True` on the early-stopping callback, and assert `list(model.evals_result_["valid_0"]) == [expected_metric_name]` after fitting. Never assume that passing `eval_metric=<callable>` alone makes that the only metric considered. `src/models/lightgbm_model.py::train_lgbm()` centralizes this so it can't be forgotten at a future call site.

**Reason:** Verified directly, not assumed: with `objective="regression"` and `eval_metric=vn1_lgb_eval` alone, `model.evals_result_["valid_0"]` contained **both** `"l2"` (LightGBM's built-in metric for the `regression` objective, registered automatically) and `"vn1_score"`. Without `first_metric_only=True`, early stopping requires every registered metric to stop improving before halting, so `best_iteration_` was not guaranteed to be the iteration that actually minimizes the intended metric. Caught by external review of Session 5's second pass, not self-caught. The impact was larger than expected: re-running the objective comparison, hyperparameter search, and sparse-segment investigation with the fix in place changed several previously-reported conclusions (D009) — the earlier "clear" Tweedie-vs-regression gap and the earlier "clear" negative sparse-segment result were both substantially methodology artifacts, not purely real differences, even though the final decisions (regression, no segment split) happened to survive the correction.

**Revisit if:** never, as a general rule — like D008, this is a permanent process constraint for any future custom-eval-metric LightGBM training, not an empirical finding.

## D011 — Do not use post-competition outcome knowledge to shape the frozen Phase 1/Phase 2 forecast

**Decision:** When designing, selecting, or freezing the Phase 1 or Phase 2 forecasting model/strategy, do not use information from sources published after VN1 closed (October 2024) that reveals facts specific to VN1's actual outcome — including which model classes won, what accuracy competitors achieved, or any description of the real demand pattern in Phase 1/Phase 2. General, timeless forecasting/ML practitioner knowledge that doesn't depend on knowing VN1's specific outcome (e.g. "LightGBM suits tabular panel data," "ensembling generally helps," "moving averages can be fooled by seasonal transitions" as a general principle) remains legitimate tier-3 evidence, same as any 2024 competitor could have used. Outcome-specific hindsight does not.

**Reason:** A fair "we genuinely beat the other competitors" claim requires our modeling decisions to use no more information than a real 2024 competitor had. This is a distinct category from the temporal leakage D004/D006/D008 already guard against — leakage of *outcome knowledge*, not future rows of the time series. `references/The SupChains Way for AI Agents.md` (added Session 5) contains a January-2025 retrospective on VN1 specifically, including a concrete outcome-level fact: "moving averages absorbed Phase-1 year-end sales and over-forecasted Phase 2." Letting that shape our own Phase 2 approach later would be leakage of the answer laundered through prose instead of a CSV. Checked against what's already frozen: Session 5's D009 findings (no segment split, hyperparameter choices) were reached independently via our own rolling-CV *before* this document was consulted, which only corroborated them afterward — a legitimate sanity check, not the source of the decision, so nothing currently frozen is compromised. The risk is forward-looking: Session 6 (Phase 1 freeze) and especially the eventual Phase 2 freeze, which is exactly the transition this document's retrospective describes the outcome of.

**Revisit if:** never, as a general rule — like D008 and D010, this is a permanent integrity constraint, not an empirical finding to be weighed against evidence.

## D012 — Phase 1 primary forecast: LightGBM alone, chosen by a season-matched backtest; blend and MA4 frozen as secondaries

**Decision:** The frozen Phase 1 submission (`submissions/phase1/phase1_forecast.csv`) is the D009 LightGBM configuration alone, trained on all 170 Phase 0 weeks via `src/pipeline.py::frozen_forecast`. An equal-weight LightGBM+MA4 blend and MA4 alone are frozen alongside it as declared secondaries (`phase1_secondary_blend.csv`, `phase1_secondary_ma4.csv`). All three were committed before any Phase 1 actuals were obtained, and all three get scored when they are.

**Reason — two comparisons, answering two different questions:**

- **All-season rolling CV** (Session 5's 3 purged folds, 15 origins, pre-registered rule: blend chosen only if its mean-of-origin score beats both components and it wins ≥8/15 against each). Blend 0.5387 vs. LightGBM 0.5482 vs. MA4 0.5834; blend wins 11/15 origins against each, and its edge over LightGBM survives dropping its single best origin (LOO mean diff −0.0043). The rule was satisfied, so averaged over seasons the blend is the best of the three. Its cost is bias: mean normalized |bias| 0.046 vs. LightGBM's 0.029. Per-fold early stopping on the validation origins flatters LightGBM by at most ~0.004 where this could be checked, far below these margins.
- **Season-matched backtest** — the question that actually matches Phase 1. Inspecting the Phase 1 forecast before committing showed LightGBM forecasting ~24% more total demand than MA4 for Oct–Jan. Phase 0 itself shows a rise of that size every year: Oct–Jan demand was 26–37% above the preceding 13 weeks (2020 +37%, 2021 +26%, 2022 +33%). MA4 is flat by construction and cannot anticipate it. So the exact frozen pipeline was re-run at the same calendar point one year earlier (origins 2022-09-19 … 2022-10-17; Phase 1's origin is 2023-10-02), with "lowest mean score wins" fixed beforehand: **LightGBM 0.7127 vs. blend 0.7536 vs. MA4 0.8384; LightGBM wins 5/5.** The blend under-forecasts by 14–20% of demand there, LightGBM by 4–10%.

Phase 1 is an Oct–Jan horizon, so the season-matched result governs the Phase 1 choice, and the all-season rule is superseded *for Phase 1*. This was a post-hoc analysis, prompted by looking at the forecast rather than planned up front — recorded as such rather than presented as if it had been the plan all along. It is not leakage. It used only Phase 0 data, which any 2024 competitor had, so it is not outcome hindsight in the D011 sense. It also came before any Phase 1 actuals were seen, so it is not selection on the holdout in the D008 sense either.

**Evidence limits:** the 5 season-matched origins cover a single season (Q4 2022) and reuse only two distinct trained models (step-4 origin grid), so they are close to one strong data point, not five independent ones. They agree with three years of Q4 rises and with the mechanism, which is why they were trusted over the all-season average for this horizon. One final development-holdout evaluation of the frozen pipeline (origin 2023-07-03, a Jul–Oct horizon, run once after the all-season rule was applied) gave LightGBM 0.4996 and MA4 0.4987, reproducing Session 5 exactly, and blend **0.4839**. That is consistent with the all-season result, and per D008 it played no part in any choice.

**Process rule carried forward:** for any future frozen forecast (Phase 2 included), run both comparisons — all-season rolling CV *and* a season-matched backtest at the same calendar origin(s) one year earlier — before freezing, and choose the primary by the season-matched result when the two disagree. Decide that before looking at the forecast, not after. This rule comes from this session's own Phase 0 finding, not from any post-competition source (D011).

**Revisit if:** Phase 1 actuals show the season-matched backtest misjudged the horizon (e.g. the blend or MA4 beats LightGBM on Phase 1), or a model that captures seasonality without giving up the blend's per-series error advantage (e.g. a blend whose MA component is seasonally adjusted) is tested and wins both comparisons.

**Correction (appended after the freeze, per the append-only policy; caught by external review):** "trained on all 170 Phase 0 weeks" above is inaccurate. All 170 weeks are *used*, but not all as fitted labels. LightGBM's trees are fit on the purged training origins 52–132, whose targets end at week 145. Origins 148/152/156, whose targets run through week 169, are used only to choose the early-stopping iteration (223). The forecast's input features come from week 169. So the most recent 24 weeks of labelled examples never fit a tree. This is the same procedure that was backtested (dev holdout and season-matched origins), so the frozen forecast is consistent with its evidence; the Phase 1 freeze (tag `phase1-freeze-v1`, commit 1202691) is not reopened. **Declared Phase 2 candidate:** choose the iteration count on the purged validation block, then refit on every fully labelled origin with that count. It has not been backtested yet, so it enters Phase 2 as a candidate under the two comparisons above, not as an automatic upgrade — a tree count tuned on fewer rows need not transfer to more.

## D013 — Phase 1 outcome: the primary lost; D012's carried-forward rule is replaced

**Result (scored by `scripts/score_phase1.py` against the real Phase 1 actuals; frozen files verified identical to tag `phase1-freeze-v1`; every score cross-checked against the organizers' own formula):**

| Model | Score | Error part | Bias part | Total forecast vs. actual 3,905,806 |
|---|---|---|---|---|
| Blend (secondary) | **0.5704** | 0.5642 | 0.0062 | 3,929,913 (+0.6%) |
| MA4 (secondary) | 0.6411 | 0.5420 | 0.0991 | 3,518,681 (−9.9%) |
| MA12 (official benchmark) | 0.6597 | 0.5420 | 0.1177 | 3,445,926 (−11.8%) |
| LightGBM (primary) | 0.7341 | 0.6226 | 0.1115 | 4,341,145 (+11.1%) |

The declared primary ranked last, behind the official MA12 benchmark. The blend that D012 demoted to secondary won, beating LightGBM in 12 of 13 weeks.

**What went wrong with LightGBM (all verified against the data):**

- **Magnitude.** Demand rose 11.3% over the last 13 Phase 0 weeks. LightGBM forecast +23.7%, close to the 26–37% rises of 2020–2022. The direction was right; the size wasn't. History alone could not reveal that this year's rise would be weaker.
- **Timing and shape.** The real rise was a narrow peak (Nov 20, plus Dec 11) followed by a drop through Christmas and New Year. LightGBM forecast a broad, persistent peak. Its weekly score was above 1.0 from Dec 4 to Dec 25.
- **Allocation.** It over-forecast 84.4% of series. Its median forecast per series was 34 units against a median actual of 7. It put 143,593 units on the 4,522 series that sold nothing (MA4 put 20,520 there). Sparse-segment demand was over-forecast by 54% (440,439 vs. 286,554).
- **Feature defect found.** Every lag in `build_direct_horizon_matrix` is measured back from the origin, `lag_52` included, so it holds the same value for all 13 horizons and never matches the target week of the previous year. A target-aligned annual lag (`sales[origin + h − 52]`) is known at the origin and is leakage-safe. The model had only calendar features for *when* in the year a week falls, with no series-level record of that same week last year.

**Hypotheses, not established causes:** (1) one global model spreads a learned seasonal uplift across series that will not sell; (2) the squared-error objective targets the mean, which helps the bias part but hurts the error part on sparse series (but L1 was clearly worse in D009, so switching objectives is not the obvious fix); (3) the fitted trees never saw the most recent 24 labelled weeks (D012 correction). Each is a Phase 2 candidate to test, not a conclusion.

**The decision error, stated plainly:** the pre-registered all-season rule chose the blend. An analysis run after looking at the forecast (one season, five overlapping origins, two distinct trained models) was then allowed to override it, on the recommendation of the agent. D012 acknowledged that evidence was "close to one strong data point" and still let it decide. The phenomenon it detected was real (Q4 rises), but its historical size did not repeat in Phase 1. In this case, seasonal relevance did not compensate for having only one independent seasonal episode, and a post-hoc analysis should not have overturned a planned rule.

**Decision — replaces D012's "process rule carried forward":**

1. The selection rule is committed before candidate performance is evaluated. A candidate may be invalidated (or fixed once) for a documented data, leakage, implementation or feasibility defect, but only one demonstrable independently of its score (e.g. a failing leakage test, impossible values, a crash). The remaining candidates are never reordered using observed performance. Analyses run afterwards are recorded as diagnostics only.
2. Season-matched backtests remain required as a comparison specified up front. Season-matched evidence may decide the primary only when the pre-written rule permits it **and at least two reasonably independent seasons agree**. With fewer seasons it is supporting evidence only. (For a Jan–Apr Phase 2 horizon, the Jan 2022 and Jan 2023 origins both have enough history, though Jan 2022 has little training history for ML candidates.)
3. When valid comparisons disagree, evaluate a **pre-declared** fixed-weight combination of **complementary** candidates. Use it only if it passes the same pre-written acceptance criteria as any other candidate; otherwise retain the incumbent.
4. Report the error part, the bias part, per-segment scores, the weekly shape, and forecast volume placed on series that later sell nothing, not only the combined score.

**Caution against over-learning:** Phase 1 is also a single season. "The blend wins" is one result, just as "LightGBM wins Oct–Jan" was. Rule 3 treats a combination as a hedge worth testing, not a default, and not because the blend has been proven better.

**Learner prediction (committed before scoring as 14d6731 / 6d1b518):** predicted LightGBM > blend > MA4 > MA12; actual blend > MA4 > MA12 > LightGBM. The stated overturn condition (weak or absent seasonality causing over-forecasts) partly occurred: seasonality was present but weaker, and the model over-forecast.

**Revisit if:** never for rule 1 (a permanent process constraint, like D008/D010/D011). Rules 2–4 may be revised with evidence from Phase 2.

**Correction to D013 (appended, per the append-only policy):** "never matches the target week of the previous year" is inaccurate. `lag_52 = sales[origin − 51]` *does* equal the same week last year for horizon 1 (`origin + 1 − 52`). It is wrong for horizons 2–13, and the gap grows with the horizon: by horizon 13 it points 12 weeks too early. **Why validation didn't catch it:** the only lag test checks `lag_1`, `lag_2`, `roll_mean_4` and `zero_rate_12`, and only at horizon 1. No test checked `lag_52`, or any lag's meaning at horizons above 1. The leakage test passes equally for the target-aligned version, so it couldn't tell the two apart. Calendar features let the model fit an average seasonal rise well enough to look competitive across mixed-season validation, and no per-horizon or allocation diagnostics were required during validation.

## D014 — Phase 2 selection rule, candidates and thresholds (committed before any challenger runs)

**Status when written:** only the benchmark-only calibration has been run (`scripts/phase2_calibration.py`; outputs in `results/phase2_calibration/`). Its first version (commit 06455cf) early-stopped LightGBM on the scored origins themselves; it was revised before this entry was committed (see "Evaluation protocol" below), and its numbers are superseded. No challenger has produced a forecast or a score. Inputs: `notes/d014_inputs.md` (learner's six answers, design choices, the Jan 2022 feasibility addendum) and `notes/phase2_strategy.md`.

**Candidates (fixed; no additions afterwards):**

- Benchmarks, fully eligible to win: (1) MA12, (2) MA4, (3) frozen-procedure LightGBM, (4) **the incumbent**: the frozen-style 50/50 blend of (3) and (2), retrained on Phase 0 + 1.
- Challengers: (5) **LightGBM-v2**, the feature set kept by the ablation below; (6) **January-adjusted MA4**, defined below; (7) a fixed 50/50 blend of (5) and (6).
- Not in Phase 2: CatBoost (scope control, design choice 6); XGBoost, a standalone two-stage model and fitted ensemble weights (reasons in the strategy note). The refit-on-all procedure declared in D012's correction is **deferred** (scope control, learner's decision). It stays untested and is recorded as such.

**(6) January-adjusted MA4.** Forecast = each series' MA4 level × a multiplier for the window. For each prior year available at the origin (same calendar point, 52 weeks earlier per year, its 13-week window fully observed before the current origin): portfolio ratio = total actual over the 13-week window ÷ 13 ÷ total MA4 level at that prior origin; own ratio = the same for the series, defined only when the series' MA4 level at that prior origin is at least 5 units/week. **The ≥5 line is an experimental design choice approved by the learner.** Session 8's improvement (about 25% lower absolute error, 2022 ratio → Jan–Apr 2023) was shown only for series at ≥20 units/week and is not evidence for ≥5. Each ratio is averaged over the years where it is defined. Multiplier = 0.5 × own + 0.5 × portfolio, or the portfolio ratio alone where no own ratio exists; 1 (plain MA4) where no prior year exists, and those origins are reported separately. No damping, no clipping. It applies at every origin, not only in January.

**LightGBM-v2 ablation (forward, in the fixed order of the strategy note).** Groups: 1 target-aligned annual history; 2 activity/recency, including weeks since first sale and the zero rate and segment counted from the first sale; 3 aggregates; 4 trend and regime; 5 identities; 6 dormancy gate, N = 13 (forecast 0 after 13 weeks without a sale; series not yet launched are not "silent"). Each group must pass leakage tests before it is scored. A group is kept if, against the current feature set, it improves the mean-of-origin score on the **ablation origins** by at least **0.005** and wins at least **6 of their 10** origins (60%). 0.005 is half of T1, because nested variants of one model differ less from each other than different models do.

**Evaluation protocol (revised before commit, at the learner's request).** Every LightGBM-based model (benchmarks and challengers alike) is evaluated by running the frozen procedure (`src/pipeline.py::frozen_forecast`) separately at each scored origin. The model sees only data up to that origin and chooses its tree count by early stopping on its own three purged internal origins. **No scored target is ever used for early stopping.** The earlier per-fold design early-stopped on the scored origins themselves, the flattering effect D012 bounded at ≤0.004, which is unacceptable for a reserved set. This is the same procedure as the Jan 2023 check, the Phase 1 replay and the real Phase 2 forecast, so the incumbent and every challenger share one protocol. Origins (step 4, exact list in `results/phase2_calibration/folds.json`):

| Set | Origins | Role |
|---|---|---|
| Ablation | 92–128 (10) | Feature-group decisions only. Targets end by week 141. |
| Purge gap | 132–140 (3) | Not used by the ablation: their targets reach into the reserved targets. |
| Reserved | 144–168 (7; first target week 145) | Never seen by the ablation. |
| All-season (T1, T2) | 92–168 (20), in blocks A 92–116, B 120–140, C 144–168 | Final comparison. |

Origin 88 is dropped because the frozen procedure has no training origin there. At origins 92–100 LightGBM trains on only 1–3 origins (each about 196k rows). That is a handicap shared equally by the incumbent and the LightGBM challengers. The January checks and the Phase 1 replay play no part in the ablation.

**Acceptance: a challenger replaces the incumbent only if it passes all four.**

| Condition | Rule |
|---|---|
| T1, improvement | All-season set (20 origins, blocks A/B/C): mean-of-origin score at least **0.010** below the incumbent's, **and** a better block mean in at least 2 of 3 blocks. For (5) and (7), one of those blocks must be C, the reserved block the ablation never saw. |
| T2, consistency | Beats the incumbent on at least **60%** of origins (12 of 20). |
| T3, January protection | MA-family candidates, Jan 2022 and Jan 2023: in neither season worse than the reference by more than **0.03**, and the mean difference over the two seasons is negative (better). Reference: the incumbent in Jan 2023; MA12, the best plain benchmark, in Jan 2022, where no LightGBM model can be trained. LightGBM-based candidates, (5) and (7), Jan 2023 only: not worse than the incumbent by more than **0.03**. One season can block them, but under D013 rule 2 it cannot count as positive evidence for them. |
| Phase 1 gate | Phase 1 replay (origin 169): score not worse than the incumbent's 0.5704 by more than **0.10**. Total forecast outside ±10% of actual is a reported flag, not a failure. |

**Choose and fall back:** among the candidates passing all four (benchmarks included), the one with the best all-season mean becomes primary. If none passes, the incumbent stays primary. A failing candidate, combination or not, is never the fallback. D013 rule 1 applies: invalidation only for score-independent defects, no reordering, and no overrides once results are seen.

**How the thresholds were set (benchmarks only; numbers from `results/phase2_calibration/`):**

- Mean scores (revised protocol). All-season set: incumbent 0.5425, frozen LightGBM 0.5694, MA4 0.5782, MA12 0.6029. Jan 2022: MA12 0.6924, MA4 0.7711. Jan 2023: incumbent 0.6430, MA12 0.7141, MA4 0.7846. Phase 1 replay: incumbent 0.5704, MA4 0.6411, MA12 0.6597. The replay reproduces the scored Phase 1 results.
- Noise. On non-overlapping origins, MA4 − MA12 has sd 0.056 per origin (n = 10). With ~6.5 effective independent origins among the 20 overlapping ones, the standard error is ≈ 0.022. That is an upper bound, because it comes from two very different models. On the all-season set, incumbent − MA4 averages −0.036 (block means A −0.016, B −0.076, C −0.021; the incumbent wins 80% of origins), and incumbent − frozen LightGBM averages −0.027 (A −0.024, B +0.015, C −0.066; wins 80%). The first protocol (06455cf) gave the incumbent 0.5354, 0.007 better; part of that gap is early stopping on the scored origins, part is the different origin set (origin 88 included) and per-fold rather than per-origin training.
- **T1 = 0.010**, about 2% of the incumbent's 0.5425: large enough to matter for planning, and below the dissimilar-model noise bound because challengers are close relatives of the incumbent. The block condition guards against a win carried by one block. **T2 = 60%**, as decided earlier. **T3 = 0.03**, under half of the MA4–MA12 gap in either January (0.079, 0.071). **Phase 1 gate = 0.10**: it catches a failure like frozen LightGBM's (+0.164) without disqualifying MA4 (+0.071) or MA12 (+0.089). It was chosen after seeing benchmark Phase 1 scores, which is allowed (benchmarks only, no challenger) and stated here openly.
- Thresholds were proposed by Claude and accepted by the learner (Session 8). They are never adjusted after challenger scores exist.

**Reports** follow D013 rule 4 and the strategy note's list: error and bias parts, per-segment scores, weekly shape, volume on series with zero actual demand, per-fold and per-season breakdowns, and for Phase 2 the spike in the origin's last 4 weeks (Dec 11) and each candidate's implied total against the past January ratios (0.84–0.90).

**Integrity notes:**

- Session 8 used actual Jan–Apr 2022 and 2023 outcomes while exploring. So the January backtests are not untouched for (6) and its series-level ratios, including the ≥5 units/week eligibility line (explored there only as a correlation check; the forecast-error gain was shown for ≥20 only). This is one reason the all-season CV decides and January can only protect.
- The January finding matches the off-limits retrospective (D011). It is used because it comes from Phase 0 data, and it must pass this rule like any other idea.
- Spikes stay diagnostic only (question 5, delegated by the learner to Claude: under 1% of volume, weak in-window signal).

**Revisit if:** never for the "no change after challenger scores exist" clause (D013 rule 1). The thresholds may be recalibrated for VN2 or later phases, from benchmarks only and before any challenger runs.

## D015 — Phase 2 frozen: the incumbent stays primary (D014 applied mechanically)

**Result of the D014 rule** (`scripts/phase2_evaluate.py`, committed in a09a55a before it ran; outputs in `results/phase2_eval/`, decision in `decision.json`): **no candidate passed all four conditions, so the incumbent (0.5 frozen LightGBM + 0.5 MA4, retrained on Phase 0 + 1) is the Phase 2 primary.** Frozen at tag `phase2-freeze-v1` (commit 8c622ee): `submissions/phase2/phase2_forecast.csv` (origin 2024-01-01, weeks 2024-01-08 → 2024-04-01), with the other six candidates as declared secondaries and a provenance file. Verified independently: the primary equals a fresh `frozen_forecast(df, 182)` blend, the row order matches the Phase 1 file, and the sha256 hashes match. The learner was asleep (autonomous run on the learner's instruction), so no learner predictions were recorded before the challengers ran.

| Candidate | All-season (vs. incumbent 0.5425) | Wins / 20 | Jan 2023 (vs. 0.6430) | Phase 1 replay (vs. 0.5704) | Fails |
|---|---|---|---|---|---|
| LightGBM-v2 (frozen + annual) | 0.5652 | 4 | 0.5725 | 0.6559 | T1, T2 |
| Frozen LightGBM | 0.5694 | 4 | 0.5677 | 0.7341 | T1, T2, gate |
| MA4 | 0.5782 | 4 | 0.7846 | 0.6411 | T1, T2, T3 |
| Blend v2 + adj. MA4 | 0.5908 | 4 | 0.5912 | 0.9505 | T1, T2, gate |
| MA12 | 0.6029 | 1 | 0.7141 | 0.6597 | T1, T2, T3 |
| January-adjusted MA4 | 0.6971 | 2 | 0.6760 | 1.2997 | all four |

**Ablation** (origins 92–128, `results/phase2_ablation/`): only the annual group was kept (0.5896 → 0.5775, 8/10 wins). Activity −0.001 (2/10), aggregates −0.021, trend −0.010, identity −0.055 (0/10). Dormancy gate +0.006 but 4/10 wins, dropped.

**Diagnostics (recorded after the decision; none changes it, per D013 rule 1):**

- **The D012 pattern again.** LightGBM alone beats the incumbent clearly in Jan 2023 (0.568–0.573 vs. 0.643) and in block B, but loses in blocks A and C (C by 0.066) and on 16 of 20 origins. D013 rule 2 forbids letting one season decide; the rule was followed.
- **The annual fix is real.** LightGBM-v2 improves on frozen LightGBM in every comparison except Jan 2023 (tiny), most in the Phase 1 replay (0.734 → 0.656), which is the Q4 timing failure D013 traced to `lag_52`. It is still not better than the blend.
- **January-adjusted MA4 has a design flaw.** Averaging raw per-series ratios biases the multiplier upward (series that were small at the prior origin get very large ratios). At the Phase 2 origin the portfolio ratios are 0.87, 0.84, 0.90, but the level-weighted mixed multiplier is 1.01. In the Phase 1 replay it is 1.58 against an actual 1.11 (forecast 42% too high). It was also applied at every origin, where it lost badly (0.697). It helped where intended (Jan 2023: 0.676 vs. MA4 0.785), but not enough. Session 8's positive test used the ≥20 units/week line, not ≥5, as the learner warned.
- **Implied Phase 2 total.** The incumbent forecasts 276,511 units/week, 0.968 of the MA4 level (285,646). In 2021–2023, Jan–Apr came in at 0.84–0.90 of that level. If that repeats, the primary over-forecasts by roughly 8–15%. Recorded in advance as the most likely failure mode.
- The incumbent's LightGBM stopped at 41 trees (Phase 1: 223).

**Ideas for after scoring (not tested, not used):** a 0.5 LightGBM-v2 + 0.5 MA4 blend (the incumbent's structure with the fixed feature); a January ratio built from total-over-total (level-weighted) rather than averaged per-series ratios.

**Revisit if:** Phase 2 actuals are scored (all seven files), with the same reporting as D013.

## D016 — Phase 2 outcome; VN1 is now contaminated; a "fresh" post-competition track with a pre-registered rule

**Date:** 2026-11-04.

**Phase 2 outcome** (`results/phase2_scores.csv`, confirmed with the official `vn1_score.py`): incumbent (primary) 0.7128 (bias +10.85%), LightGBM-v2 0.7080, frozen LightGBM 0.6645 (+7.2%), MA4 0.7936, MA12 0.8046 (matches the official 80.46%). Winner 0.4637; naive (last week) 0.5070. Every model over-forecast; the D015 warning (8–15%) came true. Our selection rule had no naive candidate and no January-specific evidence path.

**Post-hoc diagnostics (after seeing the leaderboard; not evidence for anything):**
- Naive under D014 would have failed T1, T2 and the Phase 1 gate (all-season 0.599 vs 0.5425, 5/20 wins). Adding naive alone would not have changed the pick.
- Gap of frozen LightGBM to 1st (≈0.20): bias ≈0.06, forecast on the 5,340 zero-demand series ≈0.06, accuracy on selling series ≈0.09. Top 5 bias all within ±3%.

**Contamination.** The project has now seen Phase 2 actuals, the leaderboard, the top 5 forecast files, the winners' webinar and Vandeput's article. No VN1 result from here on is a fair competition result. Anything new on VN1 is a *post-competition replay*, reported as such.

**Fresh track (`vn1_fresh/`).** A standalone pipeline built from the winners' published methods (AMSI, seasonal Theta, Tweedie LightGBM, fold-fitted ensemble weights, dormancy zeroing). Pre-registered before its Phase 2 file is scored:
1. All choices (LightGBM rounds, ensemble weights, dormancy N) are made inside the script on four 13-week backtest folds from the training history; the season-matched fold counts double. The script never reads the sales of the phase it forecasts.
2. Phase 1 replay may be run and scored first (competitors saw Phase 1 scores too). Code may change after that.
3. Then the code is committed and tagged, the Phase 2 forecast is produced once, and scored once with the official scorer. No change after that score; the number is reported whatever it is, labelled "post-competition replay".

**Revisit if:** a new dataset (VN2 or another) allows a clean, uncontaminated test.

## D017 — vn1_fresh scored once on Phase 2: 0.4582 (post-competition replay)

**Date:** 2026-11-04. Code tag `fresh-v1-freeze` (cbcac3b); forecast committed before scoring (01eb3c7, sha256 8dcb5fd6…); scored once with the official `vn1_score.py`.

| | Phase 2 score | Bias |
|---|---|---|
| **vn1_fresh ensemble** | **0.4582** | −0.08% |
| its LightGBM alone (3 seeds) | 0.4684 | −0.23% |
| naive / Theta / AMSI-4 | 0.5070 / 0.5457 / 0.5490 | |
| 1st place (competition) | 0.4637 | |
| our D015 primary | 0.7128 | +10.85% |

Chosen on folds (inside the script): LightGBM 300 rounds; weights LightGBM 0.685, naive 0.24, Theta 0.045, MA13 0.03, AMSI 0; dormancy N = 8 weeks. Phase 1 replay with the same code: 0.6189 (worse than our old Phase 1 blend 0.5704).

**What it is not.** Not a competition win. It was built after seeing the Phase 2 actuals, the leaderboard, the winners' files and their methods. The fold design, the one-pass scoring and the committed forecast limit how much that knowledge could leak in, but cannot remove it. One run, one dataset: the 0.0055 margin over 1st is inside normal run-to-run noise.

**What changed vs. D015's LightGBM (0.6645):** series start at their first sale; Tweedie loss on many more origin rows (step 3 from week 60); target-aligned last-year features and the AMSI index as features; weeks-since-last-sale and zero shares; three seeds averaged; ensemble weights fitted to the VN1 metric, including the bias term (the search had to move weight between components to keep the total level fixed); dormancy zeroing. Not yet separated one by one.

**Revisit if:** an ablation splits the gain, or a clean dataset is available.

## D018 — Post-hoc ablation of vn1_fresh (diagnostic, scored on Phase 2; selects nothing)

**Date:** 2026-11-04. `vn1_fresh/ablation.py`, results `vn1_fresh/out/ablation_phase2.csv`. Leave-one-out from LightGBM (1 seed, 300 rounds, 0.4674 on Phase 2; 0.5367 on the Jan 2023 fold).

| Removed | Phase 2 Δ | Jan 2023 fold Δ |
|---|---|---|
| Tweedie (L2 instead) | **+0.103** | −0.015 |
| client id | +0.026 | +0.008 |
| zero/recency features | +0.025 | −0.001 |
| leading-zero trimming | +0.016 | −0.036 |
| last-year features | +0.010 | −0.022 |
| AMSI index features | +0.009 | +0.017 |
| half the training origins | +0.009 | +0.001 |
| rolling stats | +0.009 | +0.011 |

Post-processing on Phase 2: 3 seeds +0.001 (noise); ensemble weights −0.0002 alone; dormancy alone on LightGBM +0.002; **ensemble + dormancy together −0.009** (the naive weight lifts the level by +0.5% and dormancy removes volume from dead series; they offset).

**Readings.** Tweedie is the one dominant ingredient. The Jan 2023 fold disagrees in sign with Phase 2 on four of eight items (Tweedie, trimming, last-year, zero/recency), so one season-matched fold is not enough to rank ingredients; the deltas do not add up (overlap between features). Deltas below ~0.005 are inside seed noise.

## D019 — Strategy check after the AI-orchestration podcast and market research: niche unchanged, four small plan changes

**Date:** 2026-12-24. Inputs: a podcast transcript on "AI orchestration" (SCALE framework), a web search on forward deployed engineering and AI in supply chain (Lightcast, Gartner, DSJ Global, WEF), and a second AI's report reaching the same conclusion.

**Decision.** Keep the niche (AI applied to supply chain decisions) and the Phase 1–4 order. Do not open a "VN3" or any new course; the AI planning assistant is Phase 3 + DemandPilot. Four changes:

1. **Foundation-model benchmark (optional, ~2 h, after Lesson 12):** run a pretrained time-series model (e.g. Chronos) through our backtest and leakage test against the benchmark ladder. Vendor benchmarks are 🟡 until tested on our data.
2. **SQL basics during VN2,** only as far as the data needs.
3. **Client discovery starts when there is something to offer:** once `forecast-eval` and a one-page forecast-audit report exist (end of Phase 1). Offer a free forecast audit on the person's own data in exchange for 20–30 min about how they plan; start with the learner's own network, about one conversation every two weeks. Goal is learning what data and pain real businesses have, which shapes VN2/DemandPilot, not selling a full solution.
4. **Strategy review once a quarter** (next: late March 2027), not after every new video or model.

**Why.** All three views agreed: domain + evaluation is the moat, implementation skills (SQL, APIs, tool calling, deployment) are learned in sequence, and the main risk is rebuilding the roadmap repeatedly. The learner objected that clients won't talk without a solution; resolved by tying discovery to the forecast audit (a small, complete offer) instead of waiting for VN2.

**Evidence labels.** FDE growth (Lightcast counts) 🟡; Gartner +387% AI-skill supply chain roles 🟡 (press release, not re-derived); "55% of leaders expect fewer entry-level hires" 🟡; podcast income claims 🔴.

**Revisit if:** the quarterly review, a paying client, or VN2 data shows a different need.

## D020 — VN2 seal disclosure (Szabłowski slides), three forecast-eval changes, private knowledge and local models

**Date:** 2026-12-28. Input: Day 1 slides (71 pages) of a paid Maven course, "Forecasting Systems: Scale, Shift, Trust" by Bartosz Szabłowski (VN2 winner), shared publicly by the author. The learner is not enrolled.

**1. VN2 seal disclosure.** Page 10 states the author's VN2 winning approach in one line: a global multi-horizon CatBoost model with a cost-aware ordering policy, scored on inventory cost. This was seen by accident on 2026-12-28, before our VN2 attempt is pre-registered. It must be disclosed in the VN2 report. Rule from now on: material from this course (or the author's VN2 paper) that describes his VN2 solution is read only after our VN2 attempt is frozen and committed; the general forecasting parts (backtest, baselines, ETS/ARIMA, global models, quantiles) are fair to use. Not enrolling now, for the same reason; revisit after the VN2 freeze if the price and live-session times fit.

**2. Three changes to `forecast-eval`** (cross-checked against an independent, non-Vandeput source; the slides cite Hyndman, Tashman, Bergmeir and Gneiting):
- Keep validation origins (used to choose a model) separate from test origins (only reported). Lesson 3 chose ma13 on the same four origins it reported; harmless for benchmarks, optimistic once models are tuned. 🟡
- Output one long table: one row = series × origin × horizon × model, with actual and forecast. Report by portfolio, by horizon and by segment from that table. 🟡
- Add MASE next to the VN1 metric, WAPE and bias. 🟡

Libraries: learn by writing our own numpy/pandas code (the slides take the same "no framework lock-in" stance); use `statsforecast` for ETS/ARIMA/Croston when Lessons 4–5 resume, after checking it reproduces our own benchmark scores. sktime/Darts not needed now.

**3. Private knowledge and local models.** This repo is public (checked 2026-12-28). Skills, private knowledge notes, eval sets and client material go in the learner's own private repo, not here; the VN1 learning notebooks and portfolio stay public. Write those layers model-agnostic (plain Markdown + Python) so another model can use them. Local open models: the PC (RTX 4070 SUPER 12 GB, 31 GB RAM) runs 7–14B quantized LLMs. The first local Hugging Face model is the D019 forecasting foundation-model benchmark (e.g. Chronos), not an LLM. A local LLM is tested only after the AI track has tool calling and an eval set, scored on the same cases as Claude. Small open LLMs are weaker at multi-step reasoning and tool calling 🟡 (general view, not tested on our cases).

**Revisit if:** our VN2 attempt is frozen (then the course and paper are open to read), a client requires on-premise data handling, or our eval set shows a local model is good enough for a task.

## D021 — Lessons 4–11: option C (LightGBM + Tweedie now, the rest in VN2)

**Date:** 2026-12-28. The learner chose option C.

**Decision.** Learn LightGBM with Tweedie loss inside VN1 now (about +5 h), then Lesson 12 (quantile), which closes Phase 1. AMSI, Theta, dormancy, ensemble, pipeline and ablation stay paused and are learned just-in-time during VN2.

**Why.** D018: Tweedie is the one dominant ingredient (+0.103 when removed on Phase 2), though the Jan 2023 fold disagreed in sign 🟡. An independent source (Szabłowski Day 1, D020) takes global boosted trees as the practical main direction; the VN1 winning solution also used LightGBM. LightGBM can also produce quantiles, which links to Lesson 12 and VN2. Option A would start VN2 with no ML model; option B (+12–15 h) risks a long gap.

**Revisit if:** the LightGBM lesson takes much longer than ~5 h, or VN2 data needs a different model family.

## D022 — AI track side by side, one slot a week, from Ed Donner's courses (selected parts)

**Date:** 2026-12-31. The learner agreed; they own all of Ed Donner's Udemy courses.

**Decision.** After Lesson 12 (Phase 1 close), one slot a week goes to an AI track that runs next to VN2; all other slots stay on VN2. Order (objective → proof):
- A1 LLM API (system prompt, tokens, cost) → a script that explains a backtest table in plain English.
- A2 structured output → messy sales email/CSV into a clean table.
- A3 tool calling → the LLM answers "best model for SKU X?" by calling our backtest.
- A4 agent loop + human-in-the-loop → audit agent drafts a one-page report, the learner approves.
- A5 evals → 20 cases, pass rate, where it hallucinates (built by us in `D:\agent-knowledge\evals`).
- A6 RAG → answers from our own notes with citations.
- A7 MCP → our engine exposed as a tool.

Source: Core Track first (A1–A3, A6, the open-source/Hugging Face part for the local-LLM test in D020), then Agentic Track (A4, one framework or none, A7). Skip QLoRA/fine-tuning (D020), extra agent frameworks, and the MLOps Track until Phase 4. On the day the track starts, the learner sends the course curriculum and Claude picks the exact sections (the curriculum was taken from web listings, not verified). Each step ends with something working on our project and a note + eval case in `agent-knowledge`.

**Why.** Job signals (Glacis) ask for LLM agents, JSON and APIs; the courses are already paid for; one slot a week keeps VN2 the priority. Domain + evaluation stays the moat (D019).

**Revisit if:** VN2 falls behind, or the quarterly review (late March 2027) shows a different need.
