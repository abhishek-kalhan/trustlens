> **Research log from September 2026**, written during the 38-stock pilot, before the expansion to 854 stocks.
> Several conclusions here (for example "the main hypothesis is not supported") were later overturned by the larger test.
> The final results are in the [main README](../README.md). This log is kept as a record of how the project got there.

# TrustLens

A study of whether weighting retail investor opinions by author reliability gives a better market signal than treating everyone equally.

Master's capstone, Full Sail University MSCS. Abhishek Kalhan, advised by Dr. Andreas Marpaung.

---

## Status

The main hypothesis is not supported. I have kept the negative result and built the thesis around why it happens.

The project now has two datasets. Tier A is 2019 to 2022, 38 tickers, 16 rounds, with dates but no times. Tier B is 2024 to 2026, 8 tickers, 10 rounds, with timestamps. Tier B was the registered holdout and I spent it on 18 September 2026. A finding below is only called confirmed if it holds on both.

Four things in short:

- Measured the way papers in this area usually measure it, the trust-weighted signal beats the plain crowd average. Measured on data I never used to pick a setting, it does not. At three days the gap is +0.0235, p = 0.002 in the tuning window and -0.0020, p = 0.689 out of sample. On the holdout the registered raw form of the same comparison gives -0.0038, p = 0.854, which is the null I predicted in advance.
- When I test each side of that comparison on its own against chance, the trust-weighted signal cannot be told apart from a coin flip. So trust weighting corrects a biased baseline instead of creating a predictive signal. Five separate measurements point the same way, listed under the decomposition below.
- The strongest thing I found has no posts in it at all. The market's own recent move predicts direction at 20 days on both datasets, and adding the crowd to it makes it worse.
- The one social signal that survives both datasets sits at 3 days, not at 1 day and not at 20. Next-day prediction does not work on any of four tests.

I also ran five published author-selection methods on this one dataset and judged each by its own paper's metric. One replicates. One works at a single horizon. One fails. One runs backwards. One splits, because its ranking carries information while its definition of an expert selects people at the rate chance produces. None of the five beats simply averaging everybody.

---

## What the project asks

**Research question**

> Does author-level trust weighting of self-declared investor sentiment produce a more predictive per-ticker signal than unweighted aggregation? And where an improvement appears, does it come from the trust-weighted signal being predictive, or from the unweighted baseline being biased?

The second sentence is what I added. Most papers in this area stop at the first one, and asking the second changes the answer.

**Hypotheses**

This is the numbering used everywhere. Two earlier documents used different schemes and those are superseded.

| # | Hypothesis | Status | Evidence |
|---|---|---|---|
| H1 | Trust scores computed from past accuracy separate authors by their **future** accuracy | **Supported** | Author level +1.36 points, 10 of 12 quarters, p = 0.032. Call level +0.0075, [+0.0039, +0.0112], p < 0.0001, 11 of 12 quarters |
| H2 | The trust-weighted daily signal predicts direction better than the unweighted crowd | **Not supported** | +0.0058 at 1 day (p = 0.122), +0.0023 at 3 days (p = 0.569). Thirteen constructions, none beats the crowd |
| H3 | The trust-weighted signal is itself predictive above chance out of sample | **Not supported, one exception** | Every interval contains 0.500, except Zhou's gate at 1 day: AUC 0.5128, p = 0.003 |
| H4 | Unweighted crowd sentiment is **anti**-predictive at 20 days on high-attention days | **Supported in its conditioned form, on both datasets** | Tier A AUC 0.4475, p = 0.003, n = 4,184, on 250+ post days. Tier B same condition: 0.4539, p = 0.013 all posts, 0.4543, p = 0.001 pre-close. The registered *unconditional* test is negative, 3 of 8 tickers, p = 0.855, so the conditioned cell is reported as exploratory |
| H5 | Author skill is sector-specific, so scoring by sector recovers skill that pooling hides | **Not supported** | Sector-only experts +0.0018, p = 0.255, on 130,788 calls at 76.8% coverage |

H2 and H3 have to be read together. H2 on its own is what the field usually reports. H3 is the check nobody runs. On the holdout H2 is answered at 1, 3 and 20 days and the answer is negative at all three: trust beats the crowd in 1 of 10 rounds, and at 20 days the registered trust spread is above chance in 0 of 10.

---

## Key results

Everything below is measured out of sample. Confidence intervals come from a clustered bootstrap that resamples whole tickers, not days. Where a result is marked confirmed, it holds on Tier A and on the Tier B holdout.

### The headline: the market's own move, with no posts in it

The strongest result in the project uses no social data at all. The equal-weight trailing return over 1, 5 and 20 days predicts direction at a 20 day horizon, and adding the crowd to it makes it worse.

    market only, 20 days, no posts
    Tier A:  AUC 0.5522,  balanced accuracy 54.4%,  14 of 16 rounds
    Tier B:  AUC 0.5591,  ahead of crowd-only in 10 of 10 rounds,  p = 0.002

As a buy / sell / no-call decision, at half coverage the buys are right 67.1% of the time against a 55.5% base rate, positive in 8 rounds of 8.

Two things have to be said next to that number every time. It is a market-timing call and not a stock pick, because the features are market-wide, so all 8 tickers get the same probability every day. And it does not make money: alpha of +6.8% a year against the equal-weight 8 at t = 1.34, and tightening coverage makes it worse.

### The social signal, where it exists, is at 3 days

    Tier A:  RBF SVM on crowd plus attention,  AUC 0.5204,  16 of 16 rounds
    Tier B:  crowd plus market, pre-close,     AUC 0.5337,  9 of 10 rounds

It needs either a nonlinear model or the market beside it. A linear model finds nothing in the same cell. It survives the post-timing control with a drop of 0.008.

Next-day prediction does not work. I tested it four ways, each stricter than the last, and on the cleanest test nothing beats predicting "up" every day and the best arm contains no posts at all.

### The crowd on busy days is reliably wrong at 20 days

    plain crowd, 20 days, 250+ posts
    Tier A:  AUC 0.4475,  95% interval [0.4255, 0.4765],  p = 0.003,   n = 4,184
    Tier B:  AUC 0.4543 pre-close,                        p = 0.001,   n = 1,080

    On Tier A, the 5 tickers the crowd likes LEAST rise 61.7% of the time.
    The 5 it likes MOST rise 53.0% of the time.

I did not pick 20 days after looking. I ran a curve over thirteen horizons from 1 to 120 days. The effect strengthens up to 20 days and weakens after, so the choice comes from the shape of the curve.

**Two honest caveats on this one.** The registered test was unconditional, across all 8 Tier B tickers with no attention condition, and it came back negative: 3 of 8 tickers, p = 0.855. My pre-registration amendment said in advance that the attention condition could not be tested as a registered test on 8 tickers, so the conditioned replication above is reported as exploratory and the registered null is reported as the registered result. Separately, a model trained to use this signal forward does not replicate. That claim was in an earlier version of this file and the holdout withdrew it.

### The decomposition

At the configuration my earlier drafts led with, which is a 20 day trailing mean, 100 or more posts, and a three day horizon:

| Signal | AUC | 95% interval | p vs 0.500 | Verdict |
|---|---|---|---|---|
| Trust-weighted | 0.5227 | [0.4899, 0.5440] | 0.157 | indistinguishable from chance |
| Plain crowd | 0.4765 | [0.4594, 0.4913] | < 0.001 | real, and anti-predictive |

AUC 0.500 means the signal carries no information. Below 0.500 means it points the wrong way. The trust interval contains 0.500. The crowd interval does not.

### Why trust selection fails. Five separate routes

Each of these is its own measurement. None depends on the others.

1. **The trusted group is mostly the same people as the crowd.** `trusted = -0.057 + 1.011 x crowd`, correlation 0.82, fitted on training data only. The slope is 1.01. I checked this again in regression form: with the crowd controlled, both trust tiers score t-statistics of -0.15 and +0.11.
2. **Shrinking the sample costs more precision than the quality gained is worth.** The gain is 13 more correct calls per 1,000, spread over a third as many people.
3. **There are no reliably good individuals to keep.** Counting directly, 19,766 authors pass a significance test against the base rate, where 20,137 would pass by luck if nobody had skill. That is a ratio of 0.98. After multiple-testing correction, 58 authors survive out of 402,749 tests. Naming individuals with a skill mixture model and retesting them the next quarter gives 0.022 points, p = 0.962. Removing duplicate posts swaps out more than half the top decile and the edge does not move.
4. **The information is in the bad callers, not the good ones.** The untrusted half is significant at four of five horizons. The trusted half at none. Deleting the most consistently wrong authors makes the signal weaker.
5. **Selection corrects a biased baseline.** Across the 8 sectors, the gain from selection is -0.865 correlated with how wrong the crowd is in that sector. Against a null where the edge is identical everywhere and only sampling noise differs, only 0.12% of simulations reach -0.865.

Taken together: trust is a property of the ranking, not of the people.

### Trust does work at the author level

Authors in the top trust tier are +1.36 percentage points more accurate on their next calls than authors in the bottom tier. This holds in 10 of 12 quarters, p = 0.032, out of sample.

In plain terms, out of every 1,000 calls the trusted group gets about 14 more right.

So the measurement works. It stops working once those authors are averaged into one number per ticker per day. The failure is in the aggregation, not in the measurement.

### The methodological finding

I built seven versions of the trust signal in-house and tested all of them. Every one significantly beats the unweighted crowd. Not one beats a coin flip. Counting the five published methods and the sector split, that is thirteen constructions tested and none beats the plain crowd.

| Construction | AUC on its own | p vs 0.500 | Beats the crowd? |
|---|---|---|---|
| Tercile spread (registered) | 0.5227 | 0.157 | yes, p = 0.012 |
| Rank covariance, all authors | 0.5212 | 0.173 | yes |
| Two-sided authors, raw rate | 0.5199 | 0.136 | yes, p = 0.008 |
| Covariance of trust and bullishness | 0.5185 | 0.203 | yes |
| Exponential weighting minus crowd | 0.5099 | 0.500 | yes |
| Peirce skill score, two-sided | 0.5093 | 0.496 | yes, p = 0.040 |

The bottom row is the clearest case. A signal I can show is noise still "significantly beats the unweighted baseline". Anything sitting near 0.500 beats a baseline sitting reliably at 0.477.

So a gap against an unweighted baseline is not evidence that a method works, unless the baseline has been shown to be unbiased.

---

## Scope note: emotion classification was dropped

The original proposal included fine-grained emotion classification, twelve emotion classes from a fine-tuned DistilBERT. I dropped this in Milestone 3 and never built it. I have checked the code and the database to confirm: no emotion model, no emotion table, and `message_labels.sentiment` holds only `Bullish` and `Bearish`.

Emotion stays in the thesis as declared future work. Zhou et al. (2025) name the same extension as their own future work.

What this repository implements is author-level trust weighting of self-declared bullish and bearish tags, plus technical indicators, under walk-forward validation.

---

## Data

| Tier | Source | Range | Size | Status |
|---|---|---|---|---|
| **Tier A** | JQD public StockTwits archive | 2018 to 2022 | 7,216,458 labelled calls, 38 tickers, 299,355 authors | Used for all analysis |
| **Tier B** | Collected via the public StockTwits endpoint | Dec 2022 to Aug 2026 | 2,790,244 posts, 1,318,741 labelled | **Holdout, spent 18 September 2026** |

Tier B carries a timestamp on every post. The archive records the date only. Because of that, roughly 40% of the apparent cross-sectional signal in Tier A turns out to be the day's own price move. Tier B can remove that problem instead of only measuring it.

I spent Tier B on 18 September 2026, on the model grid and the registered raw tests. The plan had set 30 September and had it waiting on Prof. Marpaung's decision about what to register, so running it early is a deviation and I report it as one. I applied the fixed decision rules unchanged. Two smaller deviations go with it: the registered tests ran after the model grid, and the ticker-density check that the amendment put first actually ran last, on the same day, where it confirmed the amendment's counts.

### What the author population looks like

These diagnostics matter for reading anything built on a hit rate:

- 73.4% of all 7.2 million calls are tagged bullish
- The median scored author is 91.1% bullish
- 51.5% of scored authors are more than 90% bullish
- A permabull scores 0.492 with zero skill. A permabear scores 0.508

For most of this population a raw hit rate measures which stocks and days someone happened to post on, not their judgement.

---

## How the pipeline works

Run in this order. Every script has a docstring saying what it does, and most support `--self-test`.

```
1.  compute_technical_features.py   price data and indicators   -> technical_features
2.  build_labels.py                 match posts to price moves  -> message_labels
3.  compute_trust_pit.py            point-in-time trust scores  -> trust_pit
4.  aggregate_pit.py                daily per-ticker signal     -> daily_signal_pit
5.  build_features.py               model feature table         -> model_features
6.  build_sequences.py              windowed sequences + export -> artifacts/
7.  train_lstm.py                   sequence model              -> artifacts/lstm_runs*.csv
8.  h2_test.py / wilcoxon_test.py   the registered statistics
```

Tier B runs the same path through `build_labels_live.py` into `message_labels_live`, kept separate from `message_labels` on purpose.

### The part that took the most care

No trust score may use information that was not available on the day it applies. If an author's score on a Tuesday includes a call whose outcome was not known until Wednesday, the whole result is worthless, because the system is quietly seeing the answer.

`compute_trust_pit.py` keys everything on the date a call resolved, not the date it was posted. The guarantee is one sentence with no caveat:

> No score in force on day D uses any call whose outcome was not already known before D.

I verify this instead of asserting it. The self-test recomputes sampled scores independently from `message_labels` and compares them. It also checks that call counts only increase, that scores are real proportions, and that no author is scored on or before their own first resolution.

---

## Repository layout

```
scripts/          60 Python scripts: pipeline, experiments, diagnostics
verification/     database-free regression tests on synthetic data
artifacts/        result CSVs, every run logged, nothing omitted
data/             raw archive files and the SQLite databases (gitignored)
Documents/        milestone documents and presentations (gitignored)
trustlens.db      4.5 GB SQLite database
```

### Database tables

| Table | Rows | What it holds |
|---|---|---|
| `message_labels` | 7,216,458 | Tier A calls, matched to price outcomes |
| `message_labels_live` | 1,318,741 | Tier B calls, held out |
| `live_messages` | 2,790,244 | Tier B raw posts, including body text |
| `technical_features` | 104,441 | Prices and indicators, 38 tickers |
| `trust_pit` | 2,569,761 | Point-in-time trust, one day horizon (registered) |
| `trust_pit_h3` | 2,569,761 | Point-in-time trust, three day horizon (experiment T1.1) |
| `trust_pit_skill` | 896,488 | Peirce skill score, two-sided authors (experiment T2.1/T2.2) |
| `daily_signal_pit` | 45,092 | The registered daily per-ticker signal |
| `model_features` | 45,092 | Model input table |

`aggregate_pit.run()` accepts `trust_table` and `score_col` parameters so experiments can use an alternative trust source. Writing into `daily_signal_pit` is refused for anything but the registered configuration, so an experiment cannot silently overwrite the real signal.

---

## Method decisions, and why I made them

**Walk-forward validation, 12 quarterly cutoffs, expanding training window.** Train on the past, test on what comes next, then slide forward. Training grows from 16,147 to 41,900 windows.

**Clustered bootstrap resampling whole tickers, not days.** Tickers are the independent unit here. Days within a ticker are correlated, so resampling days would give confidence intervals that look much better than they are. This is more conservative than most comparable papers.

**Exact Wilcoxon by enumeration.** With 12 rounds there are only 4,096 sign assignments, so I enumerate the null distribution instead of approximating it. No normal approximation and no scipy dependency.

**Pre-registration.** Four dated pages written before the results existed, and never edited afterwards. Corrections go in as dated addenda. When I predict "no" and the answer comes back "no", that is some evidence the pipeline measures things instead of accommodating them.

**Report-all, not pick-best.** The tier sweep script has no option to report a single winner. `artifacts/attempt_log.csv` records every analysis I attempted.

**Majority-class baseline reported next to the 50% null.** Up days are 53 to 59% of the sample, so a model that predicts "up" every day would clear a 50% null and hit a 55% target while having learned nothing. That comparison is not in the registration. I report it anyway, because leaving it out would flatter the result.

---

## What I tried that did not work

All of it logged, all of it reported.

| Change | What it was meant to fix | Result |
|---|---|---|
| Score authors on 3 day moves, not 1 day (T1.1) | The winning setting predicts 3 days out, so scoring should match | Slightly worse. Coverage fell 0.754 to 0.736 |
| Only score two-sided authors (T2.2) | Half of authors are over 90% bullish, so their hit rate means little | No change. Coverage halved to 0.410 |
| Peirce skill score (T2.1) | Removes the free credit a permabull collects in a rising market | Slightly worse |
| Continuous trust weighting (T1.4) | The tercile split discards the middle third of authors | No change |
| Split at the GameStop period (T4.1) | The signal may have broken with the 2021 retail influx | No break found |
| Trust group count sweep | Three groups may have been the wrong choice | Worked in training, failed out of sample |
| Market regimes, measured objectively | Trust may only work in certain conditions | Pattern vanished |

The pattern across all of them is the same. Every construction sits significantly above chance in the window I used to choose settings, and none does in the held-out window. Trust spread AUC by period runs 0.5486 in the tuning window, 0.5193 in 2020, and 0.5154 across 2021 to 2022. That looks like overfitting, and it is the whole family of trust signals behaving the same way, not one unlucky setting.

Almost every fix made coverage worse, and thin coverage was the problem I had diagnosed.

**Correction.** An earlier version of this file said the top tier holds about twelve authors on a typical ticker-day, and concluded that twelve people is not a crowd. That was arithmetic on an average post count, not a measurement. The median top tier on the registered slice is 63 authors. Thin coverage is still a real cost, which is reason 2 in the decomposition above, but the tier is not as small as that line claimed and I should not repeat the claim.

---

## What is next

### Immediate: the dashboard (SCRUM-107)

The capstone requires a frontend and the development freeze is 30 September. Four Streamlit pages reading `trustlens.db`:

1. **Ticker View.** Crowd sentiment, post volume against baseline, the contrarian read stated as a historical base rate and not as a forecast, trust tier breakdown, price chart
2. **Author Explorer.** Trust distribution, the +1.36 point tier gap, single-author lookup, the permabull diagnostic
3. **Evidence.** The AUC decomposition with confidence intervals drawn, the seven constructions table, walk-forward rounds
4. **Method and Limitations**

It must not present itself as a prediction tool. My research does not support that claim.

### The three analyses that were open are now done

All three ran between 10 and 12 September. None of them changed the verdict on trust, and the horizon curve is what pointed me at 20 days.

| Test | What it found |
|---|---|
| **Longer horizons** | Thirteen horizons from 1 to 120 days. The contrarian effect strengthens to 20 days and weakens after. This is where the 20 day horizon comes from |
| **Split the spread** | The effect lives in the bottom half. The untrusted tier is significant at four of five horizons, the trusted tier at none |
| **Author-level test** | Selecting by past record gives +0.0075 per call, p < 0.0001, in 11 of 12 quarters. It does not survive being averaged into one number per ticker per day |

Not worth running: recency weighting, shrinkage, market-adjusted outcomes, magnitude weighting, the min_calls sweep, top decile. All of them are variations on scoring quality, and thirteen constructions across a wider space have already answered that question.

### Still open

| Item | Status |
|---|---|
| **Sequence model arm** | Incomplete against the pre-registration, which declared logistic primary with a 2x64 LSTM kept as a reported comparison. Being completed at both horizons |
| **Model arms with attention and volume** | All 8,228 model runs on record were fed trust-weighted sentiment. None has been given attention or abnormal trading volume |
| **Tier B money side** | The direction side of the holdout is spent. The one money finding that survived the factor check on Tier A has not been run on it |

### What the holdout changed

I registered the contrarian finding rather than the trust claim, because the contrarian one was the finding with support. Running it withdrew four things:

- The 20 day crowd *model*. Tier A gave 0.5661 on loud days in 15 of 16 rounds. Tier B gives 0.4624 in 2 of 10 on clean data, with every model family below chance. The raw conditioned finding survives; what died is the claim that a model can be trained to use it forward.
- Trust beating the crowd in the flat grid, which lasted one day.
- The raw fade signal from the least reliable authors, which is at chance on Tier B in the same cells where Tier A had it sharpest.
- The technical-only arm at 20 days, which flips sign between the two periods. A result that changes sign between periods goes in limitations, not in results.

I withdrew the registered 250 post condition on 11 September, before any of this. At 250 posts Tier B leaves one ticker clearing the bar per day, TSLA, against 8.8 per day in Tier A. Tier A was collected wide and Tier B deep, and neither does both jobs, so the registered test became a within-ticker sign test. The amendment is dated and sits in the project space.

### Deadlines

| Milestone | Due |
|---|---|
| Milestone 8 (SCRUM-93) | 13 September 2026 |
| Milestone 9, development freeze (SCRUM-94) | 30 September 2026 |
| Milestone 10, thesis chapters 1 to 4 | 11 October 2026 |
| Milestone 12, defence | 25 October 2026 |

---

## Where this sits in the literature

The closest prior work is Zhou et al. (2025), "Unleashing Expert Opinion from Social Media for Stock Prediction" (arXiv:2504.10078). Same platform, same input signal of bullish and bearish tags with no text processing, and it also does author trust weighting.

So I should not claim trust weighting of StockTwits as novel. What I claim instead:

> Zhou et al. weight authors by reliability using a hard three-tier rule covering roughly 4% of stock-days, evaluated on a single fixed split with no significance testing. TrustLens evaluates continuous and tiered trust weighting under walk-forward validation with clustered bootstrap intervals, and splits the reported advantage into its two parts.

Two things about their paper worth knowing:

1. Their headline is 77.26% directional accuracy, measured on the roughly 4% of stock-days where an expert posted. Sample sizes and measurement period are not reported.
2. Their own ablation shows the expert feature is worth +0.17 accuracy points on NASDAQ 100 and +0.08 on S&P 500. Nearly all of their performance comes from their graph architecture. My null agrees with their table, not with their abstract.

**Papers that support the contrarian finding:**

- Zhou et al. (2025): naive StockTwits sentiment scores 46.99% at T+3, worse than chance
- Kakhbod et al. (2023), "Finfluencers": the average StockTwits author has an estimated alpha of -0.63% per month, and 56% are "antiskilled"
- Cookson and Niessner (2020, Journal of Finance): bullish and bearish firms perform alike, and novice bullish calls forecast lower returns than their bearish ones
- Barber, Huang, Odean and Schwarz (2022, Journal of Finance): roughly -3.5% over five days following retail herding

**A paper that looked like it contradicted the finding, and no longer does:**

Cookson, Lu, Mullins and Niessner (2024, JFE), "The social signal", finds that StockTwits sentiment predicts positive next-day returns. I checked their specification against my data and it replicates: +8.26 bps per standard deviation, t = 2.87, against their +5.8 bps, t = 4.83. An earlier version of this file listed Cookson as contradicting the contrarian finding. He does not. Both results hold at once, because the effect changes sign with horizon and attention:

| Configuration | What the crowd does | Evidence |
|---|---|---|
| 1 day, all days, unsmoothed | Following it pays, but see below | Sharpe 1.983, [0.97, 2.86], 757 days |
| 20 days, 250+ posts, smoothed | Fading it predicts | AUC 0.4475, p = 0.003 |

One dataset reproduces Cookson at one day and Barber and Kakhbod at twenty. Replicating him also works as a positive control for the project, because it shows the pipeline can find a real effect when one is there. Without that check, a null result could just as easily be broken code.

The one day half of that table has since been qualified. Tier B carries timestamps, so I could build a matched pair of extracts differing in nothing but whether post-close posts are included. A quarter of the crowd's one day signal turns out to be posts written after the market closed, which is reaction and not prediction. The effect halves by 3 days and is smallest at 20. Most datasets in this literature carry dates and not times, so the question cannot be asked on them at all.

Divernois and Filipovic (2024) find an unconditional null, but predictive power conditional on message-volume spikes, in the opposite direction.

The literature is less split than it first looks. The effect changes sign with horizon and attention, and papers measuring at different horizons were reporting different parts of the same curve. I treat that reconciliation as a result of this project, not as an assumption behind it.

---

## Limitations

- **The effects are small.** A 2.3 point edge over a coin flip. Small on any single observation, and meaningful only across thousands.
- **Not tested for tradeability.** Being right 52 times out of 100 on direction does not make money after costs. That is a separate study and I did not do it.
- **38 tickers is a small design, and I have now measured that instead of asserting it.** Subsampling the tickers and refitting my own bootstrap gives `width = 0.2195 x tickers^-0.424`, R-squared 0.98. That design can detect an AUC gap of about 0.014. The gap I actually observed was +0.0058. Proving an effect that size would need roughly 280 tickers, and I had 38. So the honest claim is not that trust weighting does not work. It is that no effect large enough for this design to detect is there, and that the training estimate did not replicate. Settling it needs more tickers, not more days: on planted clustered data, resampling whole tickers gives an interval 5.65x wider than resampling rows.
- **Significance is period-dependent. Direction is not.** Every result comes from 2020 to 2022, which contains the COVID crash and the meme-stock era. Removing February to April 2020 and January to February 2021, about 15% of rows, leaves every sign intact and removes significance everywhere. The crowd goes from p < 0.001 to p = 0.189.
- **The conditions are part of the finding.** The contrarian crowd result holds on ticker-days with 250 or more posts, using a 20 day average, at a 20 day horizon. I state those conditions every time. An earlier version of this line said three days, which was the configuration my drafts led with before I ran the horizon curve.
- **No factor model.** "Abnormal" here means in excess of an equal-weight index of the same 38 tickers, which is weaker than what Cookson and Kakhbod use. It could matter for the size of the effect, not for the sign.
- **Posting attention cannot be separated from trading volume.** They correlate at r = 0.627, and with both in the same regression neither survives on its own although the pair does. 38 tickers cannot tell me whether the signal is the talking or the trading.
- **Momentum contamination.** The Tier A archive records the date only, not the time, so roughly 40% of the apparent cross-sectional signal is the day's own price move. Tier B's timestamps let me measure it: a quarter of the crowd's one day signal is reaction to the day that just closed.
- **I spent the holdout early, and I say so.** The plan set 30 September and had it waiting on my advisor's decision about what to register. I ran it on 18 September with the decision rules unchanged. Two smaller deviations go with it, both recorded in the project space.
- **Money did not follow direction anywhere.** Across 480 paired book configurations, the number with a factor alpha t above 2 falls from 35 to 3 once post-close posts are removed. No book of any construction earns money on clean Tier B data.

---

## Running it

Requires Python 3 with numpy and pandas. Optional: torch for `train_lstm.py`.

```bash
python scripts/<script>.py --help        # every script documents its own flags
python scripts/<script>.py --self-test   # most have one, and they are real tests
```

Notes for whoever runs this next:

- **The database is 4.5 GB.** Anything that pulls the 7.2 million rows of `message_labels` through a pandas DataFrame will be killed on a machine with under 4 GB of memory, with no traceback. `compute_trust_pit_h3.py` and the posts read in `aggregate_pit.py` stream into preallocated numpy arrays instead. Assume any new script hits the same wall.
- `aggregate_pit.run(conn, min_calls, write=False, trust_table=..., score_col=...)` is the entry point for every experiment, and it refuses to write anything but the registered signal.
- **Always confirm the control arm reproduces its recorded number before believing a treatment arm.** Every experiment here does this.

---

## Project documentation

Detailed findings, pre-registrations and decision records live in the TrustLens v4 project space and in Confluence at `abhishek-trustlens.atlassian.net`. Work is tracked in Jira under project `SCRUM`.

Start with these four. They are current as of 12 September 2026 and they supersede anything older that disagrees with them.

- `claude/RESULTS LOG - All Tests, Running Record`: every test run, with its method and verdict. One document, start here
- `MASTER TABLE - Five Papers, One Exhibit`: the five published methods on one dataset, each judged by its own paper's metric
- `Thesis Topic, Title and Framing v2`: the title, the H1 to H5 numbering used above, and the chapter order
- `THESIS SYNTHESIS - What Worked, What Did Not, and Why`: the plain-language version

Earlier documents, kept for the record and partly superseded:

- `CRITICAL - Trust Signal Is Not Predictive Out of Sample`: the decomposition, and the wording to use
- `RESULT - T1.4 Continuous Weighting, and the Final Trust Verdict`: the closing result across seven constructions
- `RESULT - T2.1 Skill Correction and T2.2 Two-Sided Authors`: including the accidental placebo test
- `T4.1 Result and Thesis Positioning vs Zhou`: the structural break test and the full comparison
- `Related Work for the Contrarian Finding`: verified citations, and two citation errors to fix before submission
- `Thesis Topic, Title and Framing`: superseded by version 2. It predates the horizon curve, all five replications, the volume control, the power analysis and the sector test
