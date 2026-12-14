#!/usr/bin/env python3
"""Standalone reproduction of The AUC Trap: Calibration vs. Ranking in Ads Bidding.

Zero external dependencies (Python 3 standard library only).
Interactive version: https://vijaik2k7.github.io/#/projects/auc-trap
"""

import math
import random
from dataclasses import dataclass
from typing import List, Tuple

CLICK_VALUE = 2.50  # $2.50 true value per click


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def clamp_prob(p: float) -> float:
    return min(1.0 - 1e-7, max(1e-7, p))


@dataclass
class Impression:
    base_logit: float
    true_prob: float
    clicked: int
    market_bid: float


def generate_dataset(n: int = 2400, seed: int = 4207) -> List[Impression]:
    rng = random.Random(seed)
    data: List[Impression] = []
    for _ in range(n):
        z = rng.gauss(-3.35, 1.35)
        p = sigmoid(z)
        y = 1 if rng.random() < p else 0
        true_val = p * CLICK_VALUE
        market_bid = max(0.002, true_val * math.exp(rng.gauss(0.05, 0.55)))
        data.append(Impression(z, p, y, market_bid))
    return data


def roc_auc(scored: List[Tuple[float, int]]) -> float:
    ordered = sorted(scored, key=lambda x: x[0], reverse=True)
    pos = sum(y for _, y in ordered)
    neg = len(ordered) - pos
    tp = fp = 0
    prev_tpr = prev_fpr = auc = 0.0
    for _, y in ordered:
        if y == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / pos
        fpr = fp / neg
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) * 0.5
        prev_tpr, prev_fpr = tpr, fpr
    return auc


def evaluate(
    data: List[Impression],
    downsample_k: float = 1.0,
    apply_prior_fix: bool = False,
    temperature: float = 1.0,
    logit_shift: float = 0.0,
) -> dict:
    eff_k = 1.0 if apply_prior_fix else downsample_k
    scored: List[Tuple[float, int]] = []
    sum_pred = sum_actual = sum_ll = 0.0
    wins = 0
    total_value = total_spend = 0.0

    for imp in data:
        z = (imp.base_logit + math.log(eff_k)) / temperature + logit_shift
        pred = clamp_prob(sigmoid(z))
        scored.append((pred, imp.clicked))
        sum_pred += pred
        sum_actual += imp.clicked
        sum_ll += -(imp.clicked * math.log(pred) + (1 - imp.clicked) * math.log(1 - pred))

        bid = pred * CLICK_VALUE
        if bid >= imp.market_bid:
            wins += 1
            total_value += imp.true_prob * CLICK_VALUE
            total_spend += imp.market_bid

    n = len(data)
    avg_pred = sum_pred / n
    actual_ctr = sum_actual / n
    ll = sum_ll / n
    p_bar = clamp_prob(actual_ctr)
    base_h = -(p_bar * math.log(p_bar) + (1 - p_bar) * math.log(1 - p_bar))

    return {
        "auc": roc_auc(scored),
        "cal_ratio": avg_pred / actual_ctr,
        "ne": ll / base_h,
        "win_rate": wins / n,
        "net_profit": total_value - total_spend,
    }


def main() -> None:
    data = generate_dataset()
    scenarios = [
        ("Calibrated Baseline", dict(downsample_k=1, apply_prior_fix=False, temperature=1.0, logit_shift=0.0)),
        ("10x Downsampled (No Fix)", dict(downsample_k=10, apply_prior_fix=False, temperature=1.0, logit_shift=0.0)),
        ("10x Downsampled (Fixed)", dict(downsample_k=10, apply_prior_fix=True, temperature=1.0, logit_shift=0.0)),
        ("Overconfident (T = 0.45)", dict(downsample_k=1, apply_prior_fix=False, temperature=0.45, logit_shift=0.0)),
        ("Underbidding Drift (-1.1)", dict(downsample_k=1, apply_prior_fix=False, temperature=1.0, logit_shift=-1.1)),
    ]

    header = f"{'Scenario':<28} {'ROC-AUC':>8} {'Pred/Act':>9} {'NormEnt':>8} {'WinRate':>8} {'NetProfit':>10}"
    print(header)
    print("-" * len(header))
    for name, kwargs in scenarios:
        res = evaluate(data, **kwargs)
        print(
            f"{name:<28} {res['auc']:>8.3f} {res['cal_ratio']:>8.2f}x "
            f"{res['ne']:>8.2f} {res['win_rate']*100:>7.1f}% {res['net_profit']:>+10.2f}"
        )


if __name__ == "__main__":
    main()
