"""Frozen, pre-registered candidate settings; no quality claim is implied."""

from dataclasses import asdict, dataclass, fields
import math
from numbers import Integral, Real
from collections.abc import Mapping


@dataclass(frozen=True)
class GlobalConfig:
    k: int = 64
    auxiliary_depth: int = 2
    grid_height: int = 24
    grid_width: int = 24
    anchors: int = 8
    anchor_min_distance: int = 2
    region_radius: int = 1
    cell_size: int = 4
    group_similarity: float = .8
    lambda_q: float = .25
    mu: float = .25
    q_uniform_tolerance: float = 1e-12

    def __post_init__(self):
        for name in ('k', 'auxiliary_depth', 'grid_height', 'grid_width', 'anchors',
                     'anchor_min_distance', 'region_radius', 'cell_size'):
            value = getattr(self, name)
            lower = 1 if name in ('auxiliary_depth', 'grid_height', 'grid_width', 'cell_size') else 0
            if isinstance(value, bool) or not isinstance(value, Integral) or value < lower:
                raise ValueError(f'{name} must be an integer >= {lower}')
            object.__setattr__(self, name, int(value))
        if self.auxiliary_depth != 2:
            raise ValueError('auxiliary_depth must be 2 for the frozen first experiment')
        if self.k > self.grid_height * self.grid_width:
            raise ValueError('k exceeds the grid token count')
        for name in ('group_similarity', 'lambda_q', 'mu', 'q_uniform_tolerance'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f'{name} must be finite')
            lo, hi = (-1., 1.) if name == 'group_similarity' else (0., math.inf)
            if not lo <= value <= hi:
                raise ValueError(f'{name} must be in [{lo}, {hi}]')
            object.__setattr__(self, name, float(value))

    @property
    def prune_layer(self):
        """Compatibility with the reused auxiliary forward implementation."""
        return self.auxiliary_depth

    @property
    def needs_auxiliary(self):
        return self.lambda_q > 0 or self.mu > 0

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, values):
        if not isinstance(values, Mapping):
            raise ValueError('configuration must be a mapping')
        unknown = set(values) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f'unknown configuration keys: {sorted(unknown, key=str)}')
        return cls(**dict(values))
