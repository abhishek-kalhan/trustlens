# TrustLens

**If you listen more to the people with a good track record, do you get a better read on where a stock is going?**

TrustLens scores every StockTwits author on how often their past bullish and bearish calls came true, then tests whether weighting the crowd by those scores predicts stock direction better than treating everyone the same.

M.S. Computer Science capstone, Full Sail University, 2026.

**Live dashboard:** [trustlens-5tvv3br4k6zedchqvyznat.streamlit.app](https://trustlens-5tvv3br4k6zedchqvyznat.streamlit.app/)
It replays 2022: pick a stock and a date, and you see only what the model could have known that day, then what actually happened next. Nothing on it is a live prediction. (Free Streamlit apps go to sleep, so the first load can take a minute.)

---

## Results at a glance

Tested on **854 US stocks**, **48.7 million graded calls** and **16 quarterly walk-forward rounds** from 2020 to 2022. Walk-forward means each round trains only on the past and is tested on the next quarter, so the model never sees the future.

| Question | Answer | Key number |
|---|---|---|
| Do authors who were right before stay right? | **Yes** | The top tenth of authors stayed 6.0 points more accurate than the bottom tenth the next quarter, in 15 of 16 quarters (p = 0.0003) |
| Before any model, does the trust signal beat the plain crowd? | **Yes** | +0.057 AUC at 20 days, 95% interval 0.046 to 0.068 (p = 0.001) |
| Does adding trust help a model, on exactly the same days? | **Yes, in all four model families** | Logistic regression goes from 56.1% to 59.8% accuracy on confident calls, ahead in 12 of 14 quarters (p = 0.0065) |
| Is the plain crowd useful on its own? | **No, it points the wrong way** | Below a coin flip at 20 days in all 16 quarters (AUC 0.460) |

*AUC measures how well a signal ranks the days a stock went up above the days it went down. 0.5 is a coin flip and 1.0 is perfect.*

**The fairness check:** the same model, on the same days, with and without the six trust inputs (300 most-discussed stocks, 20-day horizon, confident calls, averaged over 14 quarters):

| Model | With trust | Without trust | Gap | Quarters ahead |
|---|---|---|---|---|
| Logistic regression | 59.8% | 56.1% | +3.7 | 12 of 14 |
| Random forest | 61.7% | 59.2% | +2.5 | 12 of 14 |
| Linear SVM | 59.4% | 55.4% | +4.0 | 11 of 14 |
| LightGBM | 59.4% | 57.5% | +1.9 | 11 of 14 |

### Read this before quoting the numbers

- **The effect is small.** It is real on this data and stated with margins of error, but it is a few points, not a trading edge.
- **Most of the signal is knowing who to bet against.** The least accurate third of authors, read in reverse, is about as strong as the whole signal (AUC 0.518 against 0.517). The most accurate third alone sits near chance (0.494).
- **Direction only, no money claims.** A trading rule built on this was right about direction and still lost money in a backtest.
- **The claim is the gap, not the accuracy level.** On the headline group, a constant guess picked with hindsight scores higher than either model, so the result is the difference trust makes on identical days.
- **The period matters.** The main results cover 2020 to 2022. Pre-registered tests on newer 2023 to 2026 data (8 stocks) did not confirm the trust gain.

---

## How the project got there

The path matters, because the first answer was "no".

1. **Pilot on 38 stocks.** The trust score worked (accurate authors stayed accurate by 1.36 points), but models given the trust signal lost to the plain crowd.
2. **Power analysis.** At 38 stocks the margin of error (about 0.014 AUC) was more than twice the effect being measured (about 0.006). The test could not have seen the effect either way. A fitted curve said about 280 stocks were needed.
3. **Expansion to 854 stocks.** Stocks were filtered from 1,990 candidates by a rule written before any results. At that size the signal appeared at every horizon.
4. **Stress tests.** Five published author-credibility methods were rebuilt on this data (one replicated, which shows the pipeline can find a real effect). Further checks covered momentum, posts made after the market close, held-back 2024 to 2026 data, and three rounds rebuilt from scratch with fresh SQL that matched to the fourth decimal.

## How it works

- **Data:** the public StockTwits archive, 2008 to 2022 (Li, Al Ansari and Kaufman, 2025). Authors tag their own posts bullish or bearish, so no sentiment classifier is needed and every call can be graded against what the stock did next. Prices come from Yahoo Finance.
- **Trust score:** correct calls divided by resolved calls, using only calls made before the evaluation date. An author needs at least 10 resolved calls. Nothing is hand-tuned.
- **Daily signal:** for each stock and day, how bullish the trusted third of authors is, minus how bullish the untrusted third is.
- **Models:** logistic regression as the main model, plus random forest, linear SVM and LightGBM. An LSTM was tried and dropped because about a third of its training runs collapsed to predicting the same answer every day.
- **Margins of error:** a clustered bootstrap that resamples whole stocks, not days, so one heavily discussed stock cannot carry the result.

## Dashboard

Two pages:

- **Ticker view:** a stock's crowd sentiment, the trusted and untrusted split, price, and the model's confident 20-day calls with and without trust, for any day of 2022.
- **Evidence:** the main results with their margins of error.

Run it locally:

```bash
pip install -r requirements.txt
streamlit run dashboard/app.py
```

The app reads only the files in `dashboard/replay/` (about 24 MB). It needs no database and no network.

## Repository layout

```
scripts/         analysis, data collection and model scripts
artifacts/       the result file behind every figure and table
dashboard/       the Streamlit replay app and the data it ships with
verification/    one-off checks against the raw archive
docs/            research-notes.md: the September 2026 research log
*.csv (root)     early pilot outputs, read by some scripts
```

## Reproducing the research

The research scripts need the SQLite databases built from the archive. They are over 10 GB, so they are not in this repo. Every analysis script first reproduces a recorded control number and stops without writing anything if it does not match. Random seeds are fixed, so the bootstrap intervals reproduce exactly. Research dependencies are in `requirements-research.txt`.

## What I learned

- **A null result on a small sample can just mean "too small to see".** Running a power analysis before scaling up is what turned this project around.
- **Compare with and without the feature on identical days.** On this data the plain crowd is wrong more often than chance, so beating it can mean knowing nothing.
- **Write the rules down before seeing results.** The trust score was frozen before the expansion, and the 2024 to 2026 holdout was registered to be used once.
- **Resample the right unit.** Resampling whole stocks instead of days gives honest margins of error.
- **Rebuild published methods yourself.** One replication was enough to show the pipeline works, so the nulls around it could be trusted.
- **Bigger models are not automatically better.** The LSTM was unstable on a weak signal; logistic regression was not.
- **Report the uncomfortable parts.** The finding that the signal mostly comes from fading the wrong authors was not the expected story, and it is the most interesting one.

## About

Abhishek Kalhan, M.S. Computer Science, Full Sail University (2026), advised by Dr. Andreas Marpaung.

Data: X. Li, N. Al Ansari and A. Kaufman, "StockTwits: Comprehensive records of a financial social media platform from 2008 to 2022," *Journal of Quantitative Description: Digital Media*, vol. 5, 2025. The dashboard data contains no usernames, account IDs or post text.
