"""Capacity water filling followed by deterministic largest remainders."""

from dataclasses import dataclass
import math
from numbers import Integral
from typing import Sequence


@dataclass
class AllocationResult:
    real_quotas: list[float]
    quotas: list[int]
    used_uniform_fallback: bool = False


def _integer(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer')
    return int(value)


def allocate_capped(weights: Sequence[float], capacities: Sequence[int], total: int) -> AllocationResult:
    """Allocate exactly total; ties use the input pool order.

    If all unsaturated weights are zero, use equal weights on the remaining
    nonempty pools. Capacities still bind during this explicitly reported fallback.
    """
    total = _integer(total, 'total')
    caps = [_integer(c, 'capacity') for c in capacities]
    values = [float(w) for w in weights]
    if len(values) != len(caps) or any(not math.isfinite(w) or w < 0 for w in values):
        raise ValueError('weights must match capacities and be finite and nonnegative')
    if total > sum(caps):
        raise ValueError('total exceeds available capacity')
    real = [0.] * len(caps)
    active = [i for i, cap in enumerate(caps) if cap]
    remaining = total
    uniform = False
    while remaining and active:
        largest = max(values[i] for i in active)
        if largest:
            scaled = [values[i] / largest for i in active]
        else:
            scaled = [1.] * len(active)
            uniform = True
        denominator = math.fsum(scaled)
        shares = {i: remaining * (w / denominator) for i, w in zip(active, scaled)}
        saturated = [i for i in active if shares[i] >= caps[i]]
        if not saturated:
            for i in active:
                real[i] = shares[i]
            break
        for i in saturated:
            real[i] = float(caps[i])
            remaining -= caps[i]
        filled = set(saturated)
        active = [i for i in active if i not in filled]
    quotas = [min(cap, math.floor(value)) for value, cap in zip(real, caps)]
    missing = total - sum(quotas)
    order = sorted((i for i in range(len(caps)) if quotas[i] < caps[i]),
                   key=lambda i: (-(real[i] - quotas[i]), i))
    if not 0 <= missing <= len(order):
        raise ArithmeticError('floating point allocation failed budget conservation')
    for i in order[:missing]:
        quotas[i] += 1
    return AllocationResult(real, quotas, uniform)


def allocate_region_budgets(masses, capacities, outside_capacity, k, outside_ratio):
    """Proposal §3.5: clip outside quota, then allocate the inside quota."""
    k = _integer(k, 'k')
    outside_capacity = _integer(outside_capacity, 'outside_capacity')
    capacities = [_integer(c, 'capacity') for c in capacities]
    if not math.isfinite(outside_ratio) or not 0 <= outside_ratio <= 1:
        raise ValueError('outside_ratio must be finite and between 0 and 1')
    if k > sum(capacities) + outside_capacity:
        raise ValueError('k exceeds available region and outside capacity')
    lower = max(0, k - sum(capacities))
    upper = min(k, outside_capacity)
    outside = min(upper, max(lower, math.ceil(outside_ratio * k)))
    return allocate_capped(masses, capacities, k - outside), outside


def quantity_weights(importance, high_counts, gamma, tau_I):
    """Proposal §4.7; statistics describe the original, unpruned groups."""
    if len(importance) != len(high_counts):
        raise ValueError('importance and high_counts must have the same length')
    if not math.isfinite(gamma) or gamma < 0 or not math.isfinite(tau_I) or tau_I < 0:
        raise ValueError('gamma and tau_I must be finite and nonnegative')
    result = []
    for mean, count in zip(importance, high_counts):
        count = _integer(count, 'high_count')
        if not math.isfinite(mean) or mean < 0:
            raise ValueError('group importance must be finite and nonnegative')
        value = mean * (1 + gamma * (mean >= tau_I) * math.log1p(count))
        if not math.isfinite(value):
            raise ValueError('quantity weight overflowed; use a calibrated salience scale')
        result.append(value)
    return result
