"""Explicit candidate settings for the fixed-budget joint proposal.

These defaults are implementation candidates, not validated hyperparameters.
E3 and E4 have identical mechanisms and defaults apart from quantity gamma.
"""

from dataclasses import dataclass, fields
import math
from numbers import Integral, Real
from typing import Any, Mapping, Optional


@dataclass(frozen=True)
class JointConfig:
    variant: str = 'E3'
    k: int = 64
    prune_layer: int = 2
    num_anchors: int = 8
    anchor_radius: int = 1
    outside_ratio: float = .25
    min_anchor_distance: int = 2
    cell_size: int = 4
    group_similarity: float = .8
    theta: float = 1.
    tau_I: float = 1.
    peak_threshold: float = 1.
    peak_min_distance: int = 2
    protect_cap: int = 2
    dedup_radius: int = 1
    dedup_similarity: float = .9
    gamma: Optional[float] = None
    q_uniform_tolerance: float = 1e-12
    outside_selection: str = 'topk'

    def __post_init__(self):
        if self.variant not in ('E0', 'E1', 'E2', 'E3', 'E4'):
            raise ValueError('variant must be one of E0, E1, E2, E3, E4')
        if self.outside_selection not in ('topk', 'diverse'):
            raise ValueError('outside_selection must be topk or diverse')
        if self.gamma is None:
            object.__setattr__(self, 'gamma', 1. if self.variant == 'E4' else 0.)
        for name in ('k', 'prune_layer', 'num_anchors', 'anchor_radius',
                     'min_anchor_distance', 'cell_size', 'peak_min_distance',
                     'protect_cap', 'dedup_radius'):
            value = getattr(self, name)
            lower = 1 if name in ('prune_layer', 'cell_size') else 0
            if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
                raise ValueError(f'{name} must be an integer >= {lower}')
            object.__setattr__(self, name, int(value))
        for name in ('outside_ratio', 'group_similarity', 'theta', 'tau_I',
                     'peak_threshold', 'dedup_similarity', 'gamma', 'q_uniform_tolerance'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
            lower = -1 if name in ('group_similarity', 'dedup_similarity') else 0
            upper = 1 if name in ('outside_ratio', 'group_similarity', 'dedup_similarity') else math.inf
            if not lower <= value <= upper:
                raise ValueError(f'{name} must be in [{lower}, {upper}]')
            object.__setattr__(self, name, float(value))
        if self.variant != 'E4' and self.gamma != 0:
            raise ValueError('only E4 may enable quantity gamma; E0-E3 require gamma=0')
        if self.variant == 'E4' and self.gamma <= 0:
            raise ValueError('E4 requires gamma > 0; use E3 for the gamma=0 baseline')

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> 'JointConfig':
        if not isinstance(values, Mapping):
            raise ValueError('configuration must be a mapping')
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f'unknown configuration keys: {sorted(unknown, key=str)}')
        return cls(**dict(values))
