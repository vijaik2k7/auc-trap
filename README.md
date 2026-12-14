# The AUC Trap: Calibration vs. Ranking in Ads Bidding

**Live Interactive Simulator & Write-Up:** https://vijaik2k7.github.io/#/projects/auc-trap

A pCTR/pCVR model can keep an **identical ROC-AUC** while quietly losing money on every auction. This repo pairs an interactive browser simulator with a zero-dependency Python reproduction script showing why ranking metrics alone are blind to calibration failures—and how a one-line Bayes log-odds fix rescues auction profit after negative downsampling.

## The Core Gotcha

ROC-AUC only measures **pairwise ordering**. Any strictly increasing transformation of predicted logits—such as 10× negative downsampling without prior correction (`+ln 10`), temperature scaling (`z / T`), or seasonal CTR drift (`z + δ`)—leaves ROC-AUC completely frozen.

In a second-price ad auction, however, your bid is a dollar amount computed directly from the probability:

```text
bid = pCTR * value_per_click
```

When your model over-predicts pCTR:
- On impressions you were already winning, you still pay the same market price (zero extra margin).
- Every *new* impression you start winning is one where `market_price > true_value`, selectively winning money-losing auctions (**adverse selection**).

## The Bayes Prior-Correction Fix

When training keeps 100% of positives and `1 / k` of negatives, log-odds shift by `+ln(k)`. Correcting at serving time restores exact calibration:

```text
logit(p_calibrated) = logit(p_raw) - ln(k)
```

## Run the Standalone Python Simulation

Requires only Python 3 (zero external packages):

```bash
python3 simulate_auc_trap.py
```

It runs 2,400 synthetic second-price auctions across five scenarios (`Calibrated`, `10x Downsampled (No Fix)`, `10x Downsampled (Fixed)`, `Overconfident T=0.45`, and `Underbidding Drift`) and prints ROC-AUC, Calibration Ratio (`Avg Pred / Actual`), Normalized Cross-Entropy, Win Rate, and Net Auction Profit side by side.
