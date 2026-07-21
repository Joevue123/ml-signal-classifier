# Machine-Learning Signal Classifier

The live scanner's weighted scoring is hand-tuned: each of its 47 named signals
(`sma20`, `rsi`, `macd`, `pdh_break`, ...) contributes a fixed number of points to a
bull or bear score, and those point values were chosen by hand, not learned. This
project asks the obvious follow-up question -- trained on that *same* feature set,
does a gradient-boosted classifier beat the hand-tuned weights at predicting next-bar
direction, or does it not?

Reconstructs a real subset of the scanner's own signal keys (see
`live_spx_scanner.py`'s `SIGNAL_CATEGORIES` / `CATEGORY_WEIGHTS`, already duplicated
for reference in
[signal-explainer](https://github.com/Joevue123/signal-explainer)'s
`categories.py`, Project #45) purely from OHLCV bars -- the TECH, PATTERN, and LEVELS
signals that are computable from daily bars alone. INST (order-flow/tape:
`block_print`, `flow_unusual`, `vol_delta`, `tape_read`, `obv`) and MARKET (`vix`,
`pcr`, regime signals) need data feeds this offline project doesn't have, so they're
left out rather than faked. Per-signal point values within a category are an even
split of that category's real `CATEGORY_WEIGHTS` total, since the live scanner's
exact per-signal split isn't available outside that codebase.

## Setup

```bash
pip install -r requirements-dev.txt
```

## Usage

```bash
python -m examples.synthetic_demo
```

Library usage:

```python
from mlsignal import build_dataset, train_classifier, compare_to_heuristic

X, y, heuristic_pred = build_dataset(ohlcv)  # ohlcv: DataFrame with open/high/low/close/volume

split = int(len(X) * 0.7)  # chronological split -- never shuffle time series data
model = train_classifier(X.iloc[:split], y.iloc[:split])
ml_pred = model.predict(X.iloc[split:])

compare_to_heuristic(y.iloc[split:], ml_pred, heuristic_pred.iloc[split:])
```

## How it works

1. **Reconstruct the signals** (`mlsignal/indicators.py`, `mlsignal/features.py`) --
   14 signal keys (`sma20`, `sma200`, `ema9`, `ema50`, `ema_cross`, `rsi`, `macd`,
   `bb`, `stochrsi`, `adx`, `gap`, `consec_bars`, `candle_bull`/`candle_bear`,
   `pdh_break`, `pdl_break`), each producing a bull-active and bear-active binary
   flag from hand-rolled indicator math -- same "reproducible from raw inputs alone"
   reasoning as the Black-Scholes math in
   [options-credit-spread-screener](https://github.com/Joevue123/options-credit-spread-screener)
   (Project #16). Indicator warmup rows (sma200 needs 200 bars) come out NaN rather
   than a false "not active" 0.
2. **Reconstruct the heuristic** (`mlsignal/heuristic.py`) -- sums each active
   signal's points into a bull score and bear score and predicts up when bull
   outweighs bear (ties go to "not up"). This *is* the baseline being tested against,
   not a simplification of it.
3. **Label** (`mlsignal/labels.py`) -- next bar closes higher (1) or not (0).
   `build_dataset` aligns features and labels, trimming warmup rows and the final
   label-less row so every remaining row is immediately trainable.
4. **Train and compare** (`mlsignal/model.py`) -- an `XGBClassifier` trained on a
   chronological split (never shuffled -- shuffling would leak future bars'
   already-computed indicators backward into training, the same lookahead concern
   [walk-forward-optimization-framework](https://github.com/Joevue123/walk-forward-optimization-framework)
   (Project #12) exists to catch more generally), evaluated head-to-head against the
   heuristic on accuracy, precision, recall, F1, and ROC AUC.

## A deliberately honest result

Running `examples/synthetic_demo.py` on a synthetic price series with a small
positive drift and no other real structure -- 2,300 usable bars after warmup, 1,610
train / 690 test:

```
                      accuracy  precision   recall      f1  roc_auc
ml_classifier            49.6%      50.5%    32.0%   39.2%    0.498
heuristic_baseline       50.9%      51.5%    54.0%   52.7%    0.508
```

Neither model beats a coin flip (ROC AUC ~0.50 for both), and the heuristic edges out
the classifier. That's the correct result, not a failure: the synthetic series has no
genuine exploitable structure beyond a tiny drift, so there's nothing here for either
model to learn, and a classifier reporting anywhere near 90%+ accuracy on this data
would be the real red flag (a sign of lookahead leakage, not skill). The honest
takeaway an ML classifier check like this is actually built to surface: whether the
learned model beats the heuristic is a question about the *real* feature-label
relationship in live market data, and that can only be answered by pointing
`build_dataset` at real historical bars (from
[market-data-pipeline](https://github.com/Joevue123/market-data-pipeline), Project
#1) -- not by how good either model looks on synthetic noise.

## Tests

```bash
pytest
```

24 tests covering the hand-rolled indicators, the signal-reconstruction feature
matrix (including the warmup-NaN masking and a directional sanity check on
synthetic up/down trends), the heuristic scorer, label alignment (including the
NaN-on-last-row edge case), and the classifier/comparison plumbing (via a trivially
learnable synthetic dataset, so a broken pipeline shows up as a failed test rather
than a quietly wrong accuracy number).
