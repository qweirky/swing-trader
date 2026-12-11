# NSE Swing Trading Strategy Screener & Backtester

A local toolkit that:
1. Pulls historical price data for NSE stocks
2. Runs several swing-trading strategies (technical indicators + price
   action) against that history and reports win rate, average return,
   and drawdown per strategy per stock
3. Screens **current** data to tell you which stocks satisfy a given
   strategy's entry conditions right now

This is meant for **swing trading** (holding periods of a few days to
a few weeks), not intraday.

## 1. Setup

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Backtest a strategy across your watchlist

```bash
python main.py backtest --strategy all
python main.py backtest --strategy breakout_momentum --period 3y --max-hold 20
```

This fetches 2 years (default) of daily data for every stock in
`watchlist.py`, runs each strategy, and prints a table like:

```
ticker        num_trades  win_rate  avg_return_pct  total_return_pct  max_drawdown_pct
RELIANCE.NS   14          64.3      1.8              22.1             -6.4
TCS.NS        11          54.5      0.9               8.3             -9.1
...
```

Use this to figure out **which strategy actually works, and on which
stocks** — that's the "predicting appropriate strategy" part. A
strategy with a 40% win rate and small average winners isn't worth
trading; one with a 60%+ win rate and winners bigger than losers is
worth investigating further.

## 3. Screen for stocks that qualify RIGHT NOW

```bash
python main.py screen --strategy all
python main.py screen --strategy rsi_oversold_bounce --lookback-bars 3
```

This checks the most recent trading session(s) against each strategy's
entry rule and lists which stocks currently qualify — the "show me the
stocks which satisfy it" part.

## 4. The four built-in strategies

| Strategy | Idea | Entry | Exit |
|---|---|---|---|
| `rsi_oversold_bounce` | Mean reversion | RSI(14) < 30, price above SMA200 | RSI recovers past 55, or 10 bars |
| `breakout_momentum` | Momentum | Close breaks 20-day high on >1.5x avg volume | ATR-based stop/target, or 15 bars |
| `golden_cross` | Trend following | SMA20 crosses above SMA50, MACD histogram positive | SMA20 crosses back below SMA50, or 20 bars |
| `support_reversal` | Price action | Hammer/bullish engulfing near recent swing-low support, RSI < 45 | ATR-based stop/target, or 12 bars |

All strategy logic lives in `strategies.py` — read it, tweak the
thresholds, or add your own. Each strategy is just an `entry_fn` /
`exit_fn` pair, so adding a new one is a matter of writing two small
functions and registering them in `STRATEGIES`.

## 5. Customize your watchlist

Edit `watchlist.py`. It ships with a sample of ~50 liquid large/mid-cap
NSE names. Swap in your own sector, market-cap band, or full F&O list.

```bash
python main.py backtest --tickers RELIANCE.NS TCS.NS INFY.NS --strategy all
```

## 6. Important caveats (read before trusting any of this with money)

- **Data source**: this uses free Yahoo Finance data via `yfinance`.
  It's generally reliable for daily NSE data but occasionally has gaps
  or corporate-action glitches. For serious use, consider a paid feed
  (Zerodha Kite Connect, Upstox API, Global Datafeeds, NSE's own data
  products) — you'd only need to change `data_fetcher.py`.
- **Entry price assumption**: the backtester enters at the *Close* of
  the signal bar, which you can't actually trade at in real time.
  A more realistic backtest enters at the *next day's Open* — this is
  a known simplification, noted so you don't over-trust the numbers.
  It's a straightforward change in `backtester.py` if you want it.
- **No slippage/liquidity modeling** beyond a flat `cost_pct` per
  trade. Illiquid small-caps will behave worse in reality than the
  backtest suggests.
- **Past performance ≠ future results.** A strategy that backtested
  well on 2 years of data can still fail going forward — markets
  regime-shift. Re-run backtests periodically and treat win rates as
  directional, not gospel.
- **This is a research/decision-support tool, not financial advice.**
  It doesn't know your risk tolerance, capital, or portfolio. Position
  sizing, stop-loss discipline, and when to override a signal are on
  you.
- If you ever plan to run this for other people (not just yourself) —
  e.g. as a hosted app that gives signals to friends or the public —
  be aware SEBI regulates investment advice in India (the Research
  Analyst / Investment Adviser regulations). Using it personally is a
  different situation from distributing signals to others.

## 7. Finding NEW strategies: ML + rule discovery

Beyond the 4 hand-written strategies, the toolkit can search for its
own rules and train a machine learning model, then combine both into
one screener. Three new commands:

```bash
# 1. Search thousands of feature-threshold rule combinations, keep
#    only the ones that hold up on unseen (test) data
python main.py discover --save-rules rules.pkl

# 2. Train a Random Forest classifier on the same features to predict
#    "good entry" vs not, evaluated out-of-sample
python main.py train-ml

# 3. Screen today's data using BOTH the ML model and the discovered
#    rules -- "consensus" picks are where both agree
python main.py screen-hybrid --rules rules.pkl
```

### How `discover` works
Every engineered feature (RSI, distance from moving averages, ATR%,
volume ratio, recent returns, candlestick flags, etc. — see
`feature_engineering.py`) is turned into a few candidate conditions
(e.g. `rsi14 < 24.5`, `vol_ratio > 1.8`). Thousands of random 1–3
condition combinations are generated and tested on a **training**
slice of history. The best performers are then re-tested on a
**test** slice — dates the search never touched — and only rules
that still hold up are reported. Watch the `win_rate_drop` column:
a big drop from train to test means the rule was likely a fluke of
the search, not a real pattern.

### How `train-ml` works
A Random Forest classifier learns from the same features to predict
whether a bar was followed by a ≥3% gain (default) within the next
10 trading days (default). It's trained on the same train/test split
as `discover`, so the reported accuracy/precision/win-rate reflect
genuinely unseen data, not the data it learned from. It also prints
feature importances — worth reading, since it tells you *what the
model actually leans on* (sanity-check that it's not something
spurious).

### How `screen-hybrid` works
For each stock's most recent bar, it shows the ML model's win
probability and how many discovered rules currently fire. A
`consensus` flag marks stocks where both agree — the strongest
signals in the list.

### Key parameters worth tuning
- `--horizon`: how many trading days ahead defines "did this work"
  (default 10 ≈ 2 weeks — matches swing trading)
- `--up-threshold` / `--down-threshold`: % return that counts as a
  clear win/loss (defaults 3.0 / -3.0; returns in between are
  excluded as ambiguous)
- `--n-candidates` (discover): how many rule combinations to test —
  more is slower but more thorough
- `--ml-threshold` (screen-hybrid): how confident the model must be
  to flag a stock (default 0.6)

### Honest limitations of this part specifically
- **Small data problem**: NSE has ~2000 listed stocks but you're
  realistically backtesting a watchlist of maybe 50–200 and a few
  years of daily bars. That's a modest dataset for ML — expect
  results to be noisier and less stable than what you'd get in
  domains with millions of examples. Re-run `discover`/`train-ml`
  periodically (e.g. monthly) as more data comes in and markets
  shift.
- **The train/test split is the only thing standing between you and
  self-deception here.** Never skip it, never peek at test results
  while still tuning the search, and treat a rule/model that only
  works in-sample as not working at all.
- **A random forest with AUC/accuracy near 0.5 means "no better than
  a coin flip"** — that's a real, useful, and common outcome on
  genuinely efficient/noisy price data. Don't force it; if the model
  isn't finding anything, that itself is information (the features
  you gave it may just not contain enough signal at this horizon).

## 8. Project structure

```
nse_swing_screener/
├── watchlist.py           # your list of NSE tickers to scan
├── data_fetcher.py         # pulls OHLCV history via yfinance
├── indicators.py            # RSI, MACD, SMA/EMA, Bollinger, ATR
├── patterns.py                # candlestick patterns, support/resistance, breakouts
├── strategies.py                # hand-written entry/exit rules
├── prepare.py                     # attaches indicators+patterns to raw OHLCV
├── backtester.py                    # runs hand-written strategies over history
├── screener.py                        # checks current data against hand-written strategies
├── feature_engineering.py               # normalized ML/rule-search features
├── labeling.py                            # defines win/loss labels from forward returns
├── dataset.py                               # pooled multi-stock dataset + train/test split
├── rule_search.py                             # auto-generates & tests rule combinations
├── ml_model.py                                  # trains/evaluates/saves the Random Forest
├── hybrid.py                                      # combines ML + discovered rules
├── main.py                                          # CLI: all commands
├── requirements.txt
└── README.md
```
