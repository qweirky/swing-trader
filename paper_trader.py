"""
Paper-trading tracker for the frozen discovered-rule strategy.

This is NOT a live trading system and places NO real orders.

Workflow:
1. Run after market close.
2. If a new rule signal appears, save it as a pending signal.
3. On the next run, the pending signal is entered at that day's OPEN.
4. Hold for up to 10 trading sessions, then exit at CLOSE.
5. Completed trades are saved to paper_trades.csv.
6. Pending/active state is saved to paper_state.json.

Run daily after the market close:
    python paper_trader.py

The strategy/rules are read from rules.pkl and are never modified.
"""

import argparse
import json
import os
import pickle
from datetime import datetime

import pandas as pd

from watchlist import MY_WATCHLIST
from data_fetcher import fetch_many
from prepare import prepare
from feature_engineering import build_features


STATE_FILE = "paper_state.json"
TRADES_FILE = "paper_trades.csv"

MAX_POSITIONS = 10
MAX_HOLD_DAYS = 10


def load_rules(path):
    with open(path, "rb") as f:
        rules = pickle.load(f)

    if not isinstance(rules, pd.DataFrame):
        raise TypeError(
            f"{path} contains {type(rules).__name__}; expected pandas DataFrame."
        )

    return rules


def rule_matches(row, conditions):
    for cond in conditions:
        feature = cond["feature"]
        op = cond["op"]
        threshold = cond["threshold"]

        if feature not in row.index or pd.isna(row[feature]):
            return False

        value = row[feature]

        if op in ("<",):
            ok = value < threshold
        elif op in ("<=",):
            ok = value <= threshold
        elif op in (">",):
            ok = value > threshold
        elif op in (">=",):
            ok = value >= threshold
        elif op in ("==", "==1"):
            ok = value == threshold
        elif op in ("!=", "!=1"):
            ok = value != threshold
        else:
            raise ValueError(f"Unsupported rule operator: {op}")

        if not ok:
            return False

    return True


def parse_conditions(value):
    if isinstance(value, list):
        return value

    if isinstance(value, str):
        return __import__("ast").literal_eval(value)

    raise TypeError(f"Unsupported conditions type: {type(value).__name__}")


def load_state():
    if not os.path.exists(STATE_FILE):
        return {"pending": [], "active": []}

    with open(STATE_FILE, "r", encoding="utf-8") as f:
        state = json.load(f)

    state.setdefault("pending", [])
    state.setdefault("active", [])
    return state


def save_state(state):
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def load_trades():
    if not os.path.exists(TRADES_FILE):
        return pd.DataFrame()

    return pd.read_csv(TRADES_FILE)


def append_trade(trade):
    df = pd.DataFrame([trade])

    if os.path.exists(TRADES_FILE):
        df.to_csv(TRADES_FILE, mode="a", header=False, index=False)
    else:
        df.to_csv(TRADES_FILE, index=False)


def get_next_position_count(state):
    return len(state["active"]) + len(state["pending"])


def build_latest_signals(raw, rules):
    signals = []

    for ticker, df in raw.items():
        if df is None or df.empty:
            continue

        prepped = prepare(df.copy())
        features = build_features(prepped)

        if features.empty:
            continue

        latest = features.iloc[-1]
        latest_date = features.index[-1]

        for rule_idx, (_, rule_row) in enumerate(rules.iterrows(), start=1):
            conditions = parse_conditions(rule_row["conditions"])

            if rule_matches(latest, conditions):
                signals.append({
                    "ticker": ticker,
                    "signal_date": str(latest_date),
                    "rule_number": rule_idx,
                    "rule_score": float(rule_row.get("rule_score", 0.0)),
                    "rule": str(
                        rule_row.get(
                            "rule",
                            " AND ".join(c.get("desc", str(c)) for c in conditions)
                        )
                    ),
                })

    return signals


def replay(state, raw, rules, max_hold=10, max_positions=10):
    """Replay completed sessions in order; state is the authoritative ledger."""
    import math
    raw = {t: d.copy() for t,d in raw.items()}
    for d in raw.values():
        d.index = pd.DatetimeIndex(d.index).tz_localize(None).normalize()
    dates = sorted(set().union(*(set(d.index) for d in raw.values())))
    last = pd.Timestamp(state.get('last_processed', '2026-09-25')).tz_localize(None).normalize()
    features = {t: build_features(prepare(d.copy())) for t,d in raw.items()}
    compiled = [(i, parse_conditions(r['conditions']), float(r.get('rule_score',0)), str(r.get('rule',''))) for i,(_,r) in enumerate(rules.iterrows(),1)]
    history = state.setdefault('history', [])
    for day in dates:
        if day <= last: continue
        # Do not advance past a partially downloaded session.
        if any(day not in d.index for d in raw.values()):
            raise RuntimeError(f'Incomplete watchlist data on {day.date()}; no state saved')
        pending = []
        for p in state['pending']:
            if pd.Timestamp(p['signal_date']).tz_localize(None).normalize() >= day:
                pending.append(p); continue
            if any(a['ticker']==p['ticker'] for a in state['active']): continue
            p.update(entry_date=str(day.date()), entry_price=float(raw[p['ticker']].loc[day,'Open']), bars_held=0)
            state['active'].append(p)
        state['pending'] = pending
        active = []
        for p in state['active']:
            d = raw[p['ticker']]; entry = pd.Timestamp(p['entry_date']).tz_localize(None).normalize()
            if entry not in d.index: raise RuntimeError(f'Missing entry bar: {p["ticker"]}')
            bars = int(d.index.get_loc(day)-d.index.get_loc(entry)); close=float(d.loc[day,'Close'])
            ret=(close/float(p['entry_price'])-1)*100
            p.update(bars_held=bars,current_price=close,unrealized_pct=ret)
            if bars >= max_hold:
                history.append(dict(p,exit_date=str(day.date()),exit_price=close,raw_return_pct=ret,return_pct=ret-0.10))
            else: active.append(p)
        state['active']=active
        occupied={p['ticker'] for p in active+pending}; candidates=[]
        for t,f in features.items():
            if t in occupied: continue
            matches=[(i,score,rule) for i,conditions,score,rule in compiled if rule_matches(f.loc[day],conditions)]
            if matches:
                i,score,rule=max(matches,key=lambda x:x[1]); candidates.append(dict(ticker=t,signal_date=str(day.date()),rule_number=i,rule_score=score,rule=rule))
        candidates.sort(key=lambda p:-p['rule_score'])
        state['pending'].extend(candidates[:max(0,max_positions-len(active)-len(pending))])
        state['last_processed']=str(day.date())
    return state


def main():
    from zoneinfo import ZoneInfo
    now=datetime.now(ZoneInfo('Asia/Kolkata'))
    state=load_state()
    raw=fetch_many(MY_WATCHLIST,period='2y',interval='1d')
    if set(raw)!=set(MY_WATCHLIST): raise RuntimeError('Incomplete watchlist download; retry later')
    if now.hour<17:
        raw={t:d[d.index.date<now.date()] for t,d in raw.items()}
    if any(d.empty for d in raw.values()): raise RuntimeError('Empty market data')
    if 'history' not in state:
        state['history']=load_trades().to_dict('records')
    state=replay(state,raw,load_rules('rules.pkl'))
    state['updated_at']=now.isoformat()
    with open(STATE_FILE+'.tmp','w') as f: json.dump(state,f,indent=2,allow_nan=False)
    os.replace(STATE_FILE+'.tmp',STATE_FILE)
    pd.DataFrame(state['history']).to_csv(TRADES_FILE,index=False)
    print('Processed through',state.get('last_processed'))

if __name__=='__main__': main()
