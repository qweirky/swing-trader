# NSE Swing Trading Strategy Screener, Rule Discovery & Paper Trader

A local research toolkit for **NSE swing trading**.

The project started as a technical-indicator screener/backtester and was
extended with:

-   Feature engineering
-   Automated rule discovery
-   Walk-forward validation
-   Machine-learning experiments
-   Portfolio-level backtesting
-   Transaction-cost sensitivity testing
-   Benchmark comparison against NIFTY 50
-   Per-rule contribution analysis
-   Leave-one-rule-out diagnostics
-   A forward/live signal checker
-   A persistent paper-trading tracker

The current strategy being evaluated is the **frozen discovered-rule
portfolio**, not the experimental ML model.

> **Important:** This project is for research and paper trading. It does
> not place real orders. Historical performance is not a guarantee of
> future results.

------------------------------------------------------------------------

## 1. Project Goal

The target use case is **swing trading**, with positions generally held
from a few days to about two weeks.

Current core assumptions:

-   Universe: custom NSE watchlist in `watchlist.py`
-   Current watchlist: 50 stocks
-   Data: daily OHLCV from Yahoo Finance via `yfinance`
-   Prediction / holding horizon: **10 trading days**
-   Rule target used during discovery: approximately **+3% / -3%**
-   Maximum simultaneous portfolio positions: **10**
-   Portfolio starting capital used in backtests: **₹100,000**
-   Historical portfolio entry: **next trading day's Open**
-   Maximum historical holding period: **10 trading days**
-   Backtest cost assumption: **0.1% total round-trip haircut per
    completed trade**
-   Current paper trader: **paper only; no real orders**

------------------------------------------------------------------------

# 2. Setup

From the project directory:

### Windows PowerShell

``` powershell
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If the virtual environment already exists and dependencies are
installed, you only need:

``` powershell
.\venv\Scripts\Activate.ps1
```

You should see `(venv)` in the terminal prompt.

### Linux/macOS

``` bash
source venv/bin/activate
pip install -r requirements.txt
```

------------------------------------------------------------------------

# 3. Watchlist

The stock universe is defined in:

``` text
watchlist.py
```

The current project uses a custom watchlist of approximately 50 NSE
stocks.

To use a different universe, edit `MY_WATCHLIST`.

Most commands also accept explicit tickers:

``` powershell
python main.py backtest --tickers RELIANCE.NS TCS.NS INFY.NS --strategy all
```

------------------------------------------------------------------------

# 4. Original Hand-Written Strategies

The project still contains the original rule-based strategies in:

``` text
strategies.py
```

Available strategies include:

  Strategy                Basic idea
  ----------------------- ----------------------------------------------
  `rsi_oversold_bounce`   Mean reversion after RSI oversold conditions
  `breakout_momentum`     20-day breakout with volume confirmation
  `golden_cross`          Moving-average trend following
  `support_reversal`      Price-action reversal near support

## Backtest

``` powershell
python main.py backtest --strategy all
```

Example with a specific strategy:

``` powershell
python main.py backtest --strategy breakout_momentum --period 3y --max-hold 20
```

## Current screener

``` powershell
python main.py screen --strategy all
```

Or:

``` powershell
python main.py screen --strategy rsi_oversold_bounce --lookback-bars 3
```

These commands are separate from the newer discovered-rule portfolio
system described below.

------------------------------------------------------------------------

# 5. Data and Feature Pipeline

The basic daily-data pipeline is:

``` text
Yahoo Finance OHLCV
        ↓
prepare.py
        ↓
indicators + candlestick / price-action features
        ↓
feature_engineering.py
        ↓
normalized features
        ↓
dataset.py
        ↓
labels + chronological train/test split
```

Important files:

-   `data_fetcher.py` --- downloads OHLCV data
-   `indicators.py` --- technical indicators
-   `patterns.py` --- candlestick and price-action patterns
-   `prepare.py` --- prepares raw OHLCV with indicators/patterns
-   `feature_engineering.py` --- engineered features used for
    discovery/ML
-   `labeling.py` --- forward-return labels
-   `dataset.py` --- pooled multi-stock dataset and chronological
    splitting

------------------------------------------------------------------------

# 6. Discovered Rule System

The main strategy being evaluated is a set of automatically discovered
rules.

Run discovery with:

``` powershell
python main.py discover --save-rules rules.pkl
```

Important parameters:

``` powershell
python main.py discover `
  --period 5y `
  --horizon 10 `
  --up-threshold 3 `
  --down-threshold -3 `
  --n-candidates 4000 `
  --max-conditions 3 `
  --save-rules rules.pkl
```

The rule search generates candidate combinations of feature thresholds
and evaluates them using chronological data splits.

The resulting rules are stored in:

``` text
rules.pkl
```

### Frozen strategy status

The current project has **18 discovered rules** saved in `rules.pkl`.

These rules were subsequently used for walk-forward validation and a
final historical portfolio backtest.

**Do not modify or re-discover the rules while evaluating the forward
paper test.**

Changing rules based on new forward-test results would contaminate the
experiment.

------------------------------------------------------------------------

# 7. Machine Learning Experiment

The project also contains a Random Forest model:

``` text
ml_model.py
```

Train it with:

``` powershell
python main.py train-ml
```

The model is saved to:

``` text
models/rf_model.joblib
```

Hybrid screening:

``` powershell
python main.py screen-hybrid --rules rules.pkl
```

### Current ML conclusion

The ML experiments did **not demonstrate a useful out-of-sample
predictive edge** for this swing-trading setup.

Therefore:

> **ML is currently parked and is not being used to select paper
> trades.**

The current forward experiment uses the frozen discovered rules only.

------------------------------------------------------------------------

# 8. Historical Portfolio Backtest

The discovered rules are evaluated as a portfolio rather than
independently stock-by-stock.

Run:

``` powershell
python main.py backtest-rules --period 5y --rules rules.pkl
```

Current portfolio assumptions:

-   Initial capital: **₹100,000**
-   Maximum simultaneous positions: **10**
-   Equal allocation assumption
-   Maximum hold: **10 trading days**
-   Signal generated using the completed daily bar
-   Entry: **next trading day's Open**
-   Exit: Close after the maximum holding period
-   Simplified cost: **0.1% total round-trip haircut per completed
    trade**

The portfolio backtest is implemented in:

``` text
rule_portfolio_backtester.py
```

------------------------------------------------------------------------

# 9. Historical Backtest Results

The corrected next-day-open backtest produced approximately:

  Metric                    Result
  ------------------- ------------
  Initial capital         ₹100,000
  Final capital         \~₹119,100
  Total return            \~+19.1%
  Annualized return        \~12.3%
  Maximum drawdown        \~-11.0%
  Sharpe ratio              \~0.90
  Trades                     \~246
  Win rate                   \~50%
  Average trade           \~+0.78%
  Profit factor             \~1.35

Small differences can occur between report runs because the scripts
fetch the latest available Yahoo Finance data and the exact test window
can move as new data becomes available.

The important methodological correction was changing the entry from:

``` text
signal-day Close
```

to:

``` text
next-day Open
```

to avoid pretending that a completed daily signal could be traded at
that same day's closing price.

------------------------------------------------------------------------

# 10. Year-by-Year and NIFTY Comparison

Run:

``` powershell
python portfolio_report.py --period 5y --rules rules.pkl
```

This reports:

-   Overall portfolio metrics
-   Calendar-year returns
-   NIFTY 50 buy-and-hold return over the same period
-   Yearly NIFTY returns

One historical run showed approximately:

``` text
Strategy:
2025: +10.82%
2026:  +7.62%
Whole period: +19.25%

NIFTY:
2025: +14.43%
2026: -10.65%
Whole period: +2.24%
```

These are **historical measurements from the report**, not predictions
of future performance.

------------------------------------------------------------------------

# 11. Transaction-Cost Sensitivity

Run:

``` powershell
python cost_sensitivity.py --period 5y --rules rules.pkl
```

The script tests:

``` text
0.10%
0.20%
0.30%
0.50%
```

as the **total round-trip cost haircut per completed trade**.

One run produced approximately:

     Cost   Total return   Annualized    Max DD   Sharpe   Profit factor
  ------- -------------- ------------ --------- -------- ---------------
    0.10%        +19.43%       12.54%   -11.00%    0.911           1.358
    0.20%        +16.94%       10.98%   -11.31%    0.805           1.305
    0.30%        +14.45%        9.40%   -11.63%    0.699           1.255
    0.50%         +9.47%        6.21%   -12.28%    0.487           1.160

The `0.10%` assumption is a simplified stress-test haircut, **not a
detailed Indian brokerage/tax model**.

------------------------------------------------------------------------

# 12. Rule Contribution Analysis

To see how the 18 rules contributed individually:

``` powershell
python rule_contribution.py --period 5y --rules rules.pkl
```

The report includes:

-   Number of trades per rule
-   Win rate
-   Average trade
-   P&L
-   Net P&L share
-   Profit factor

### Important interpretation

Profit factor is:

``` text
gross profits / gross losses
```

For example:

``` text
PF = 1.5
```

means the gross winning profits were 1.5 times the gross losing losses.

Very large PF values from rules with only a few trades should **not** be
treated as strong evidence.

------------------------------------------------------------------------

# 13. Leave-One-Rule-Out Analysis

Run:

``` powershell
python rule_leave_one_out.py --period 5y --rules rules.pkl
```

This removes one rule at a time and reruns the same portfolio backtest.

It answers:

> "What happened to the historical portfolio if this particular rule was
> removed?"

This is **diagnostic only**.

Do not repeatedly remove rules based on final-test performance and then
call the modified result an untouched test. Doing so would overfit the
test set.

------------------------------------------------------------------------

# 14. Forward Signal Checker

The forward signal checker applies the frozen rules to the **latest
available completed daily bar**.

Run:

``` powershell
python forward_test.py
```

Pipeline:

``` text
latest OHLCV
    ↓
prepare()
    ↓
build_features()
    ↓
18 frozen rules
    ↓
latest signals
```

It does **not** require future 10-day returns.

This is important because future returns are unavailable for today's
bar.

A signal means:

``` text
Today's completed daily bar
        ↓
rule fires
        ↓
paper entry intended for next trading day's OPEN
```

It does not place real orders.

------------------------------------------------------------------------

# 15. Paper Trading Tracker

The current live experiment is the persistent paper trader:

``` text
paper_trader.py
```

Run it after the market closes:

``` powershell
python paper_trader.py
```

The tracker:

1.  Fetches the latest daily data.
2.  Applies the frozen 18 rules.
3.  Saves new signals as **pending**.
4.  On the next trading day, records the **actual daily Open** as the
    paper entry.
5.  Tracks the position for up to **10 trading days**.
6.  Exits at the Close after the maximum holding period.
7.  Tracks unrealized returns while positions remain open.
8.  Saves completed trades for later analysis.
9.  Allows up to **10 simultaneous positions**.

### Files created by the paper trader

``` text
paper_state.json
paper_trades.csv
```

`paper_state.json` stores:

-   pending signals
-   active positions
-   entry dates
-   entry prices
-   holding bars
-   rule information

`paper_trades.csv` stores completed paper trades.

------------------------------------------------------------------------

# 16. Understanding Paper-Trading Status

Example:

``` text
JIOFIN.NS | entry 2026-09-24 @ 229.83 | bars 1/10 | unrealized -1.23%
```

### Unrealized return

This is the current price return while the position is still open.

It is calculated approximately as:

``` text
(current price / entry price - 1) × 100
```

It is not yet a completed trade result.

Once the position exits, the trade becomes realized and is written to
`paper_trades.csv`.

### `bars 1/10`

This means:

``` text
1 trading day held
out of
10 maximum trading days
```

The position can continue until the 10-trading-day maximum holding
period is reached.

------------------------------------------------------------------------

# 17. Current Paper-Trading Position Sizing Limitation

The historical portfolio backtest uses:

``` text
₹100,000 starting capital
10 maximum positions
≈ ₹10,000 allocation per position
```

However, the current paper tracker primarily tracks **price returns and
positions**, rather than enforcing exact share quantities and full cash
accounting.

Therefore:

> The current paper trader should be treated as a **signal/position
> performance tracker**, not yet as a complete brokerage-style portfolio
> accounting system.

It also does **not** currently model the full Indian trading-cost/tax
schedule.

------------------------------------------------------------------------

# 18. Transaction Costs vs Taxes

The historical backtest's:

``` text
0.1%
```

is a simplified **total round-trip haircut per completed trade**.

It is **not**:

``` text
0.1% buy + 0.1% sell
```

and it is not a detailed representation of:

-   Brokerage
-   STT
-   Exchange transaction charges
-   GST
-   SEBI charges
-   Stamp duty
-   DP charges
-   Capital-gains taxation
-   Slippage

Therefore the current paper results should not be interpreted as exact
post-tax returns.

------------------------------------------------------------------------

# 19. Current Experimental Workflow

The project has reached the following stage:

``` text
Historical OHLCV
      ↓
Feature engineering
      ↓
Rule discovery
      ↓
Walk-forward validation
      ↓
Frozen 18-rule set
      ↓
Portfolio backtest
      ↓
Next-day-open execution correction
      ↓
Benchmark comparison
      ↓
Transaction-cost sensitivity
      ↓
Rule contribution analysis
      ↓
Leave-one-rule-out diagnostics
      ↓
FORWARD PAPER TRADING  ← CURRENT STAGE
```

The forward test is intentionally kept separate from further rule
optimization.

------------------------------------------------------------------------

# 20. Recommended Daily Workflow

After the market closes:

``` powershell
.\venv\Scripts\Activate.ps1
python paper_trader.py
```

Review:

-   New pending signals
-   Newly entered positions
-   Active positions
-   Unrealized returns
-   Completed trades

Do **not** change `rules.pkl` based on individual new trades.

Let the forward experiment accumulate observations before evaluating
whether the historical edge generalizes.

------------------------------------------------------------------------

# 21. Project Structure

``` text
nse_swing_screener/
│
├── watchlist.py
├── data_fetcher.py
├── indicators.py
├── patterns.py
├── strategies.py
├── prepare.py
├── backtester.py
├── screener.py
│
├── feature_engineering.py
├── labeling.py
├── dataset.py
├── rule_search.py
├── rules.pkl
│
├── ml_model.py
├── models/
│   └── rf_model.joblib
├── hybrid.py
│
├── rule_portfolio_backtester.py
├── portfolio_report.py
├── cost_sensitivity.py
├── rule_contribution.py
├── rule_leave_one_out.py
├── forward_test.py
├── paper_trader.py
│
├── paper_state.json
├── paper_trades.csv
├── requirements.txt
├── README.md
└── venv/
```

------------------------------------------------------------------------

# 22. Important Caveats

### Data

The project uses Yahoo Finance daily data through `yfinance`.

Free market data can contain gaps, corrections, or corporate-action
issues.

### Execution

The historical discovered-rule portfolio backtest uses:

``` text
signal at completed daily bar
→ next trading day's Open entry
```

This is more realistic than same-close execution, but it still does not
model every real-world execution effect.

### Slippage

The current cost model is simplified and does not model order-book
slippage or liquidity impact.

### Taxes and charges

The current system does not model the complete Indian tax/fee structure.

### Overfitting

The most important rule:

> Do not keep changing the rules based on the final historical test or
> the ongoing forward test.

The discovered rules are currently frozen specifically so the forward
experiment can provide genuinely new evidence.

### ML

The ML experiments did not demonstrate a useful out-of-sample edge, so
ML is currently not used for paper-trade selection.

### Paper trading

The paper trader is not a brokerage connection and does not place
orders.

------------------------------------------------------------------------

# 23. Useful Commands --- Quick Reference

### Activate environment

``` powershell
.\venv\Scripts\Activate.ps1
```

### Original strategy backtest

``` powershell
python main.py backtest --strategy all
```

### Original strategy screener

``` powershell
python main.py screen --strategy all
```

### Discover rules

``` powershell
python main.py discover --period 5y --save-rules rules.pkl
```

### Historical discovered-rule portfolio

``` powershell
python main.py backtest-rules --period 5y --rules rules.pkl
```

### Portfolio report + NIFTY

``` powershell
python portfolio_report.py --period 5y --rules rules.pkl
```

### Cost sensitivity

``` powershell
python cost_sensitivity.py --period 5y --rules rules.pkl
```

### Rule contribution

``` powershell
python rule_contribution.py --period 5y --rules rules.pkl
```

### Leave-one-rule-out

``` powershell
python rule_leave_one_out.py --period 5y --rules rules.pkl
```

### Latest frozen-rule signals

``` powershell
python forward_test.py
```

### Persistent paper trading

``` powershell
python paper_trader.py
```

### ML experiment

``` powershell
python main.py train-ml
```

### Hybrid screener

``` powershell
python main.py screen-hybrid --rules rules.pkl
```

------------------------------------------------------------------------

# 24. Current Status

**Strategy research:**

-   [x] NSE daily-data pipeline
-   [x] Technical/price-action features
-   [x] 10-trading-day swing horizon
-   [x] Automated rule discovery
-   [x] Walk-forward validation
-   [x] Frozen discovered rules
-   [x] Portfolio-level backtest
-   [x] Next-day-open execution
-   [x] Benchmark comparison
-   [x] Transaction-cost sensitivity
-   [x] Rule contribution analysis
-   [x] Leave-one-rule-out diagnostics
-   [x] Forward signal generation
-   [x] Persistent paper-trading tracker
-   [ ] Detailed Indian brokerage/tax/charge model
-   [ ] Full cash/quantity/portfolio accounting in paper trader
-   [ ] Sufficient forward-test sample for evaluating generalization
-   [ ] Real trading integration

**Current priority:**

> Continue the forward paper-trading experiment with the **18 frozen
> discovered rules** without changing them based on individual new
> observations.
