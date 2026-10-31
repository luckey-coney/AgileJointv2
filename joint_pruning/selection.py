"""Fixed-K CPU selection with reference and optional NumPy feature arithmetic.

Input salience uses one global scale supplied by the runtime (normally image
mean=1). No region or group rescales it. Feature rows are normalized once here;
this module neither runs a model nor changes hidden states, masks or KV caches.
"""

from dataclasses import asdict, dataclass
import math
from numbers import Integral

from .allocation import allocate_capped, allocate_region_budgets, quantity_weights
from .config import JointConfig
from .spatial import (choose_anchors, connected_components, cosine_unit, dilate_anchors,
                      distance, find_peaks, local_similarity_groups)


@dataclass
class SelectionResult:
    selected_indices: list[int]
    diagnostics: dict


def _vector(values, name):
    if hasattr(values, 'tolist'):
        values = values.tolist()
    try:
        return [float(value) for value in values]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be a one-dimensional numeric sequence') from exc


def _feature_rows(features, backend):
    if backend == 'numpy':
        import numpy as np

        # Runtime passes a strided float32 view of its packed CPU buffer. Keep
        # native numeric matrices in arrays; unusual inputs retain float()'s
        # reference conversion/error semantics (not NumPy's complex casting).
        if (type(features) is np.ndarray and features.ndim == 2
                and features.dtype.kind in 'biuf'):
            with np.errstate(over='ignore', invalid='ignore'):
                return features.astype(np.float64, copy=False)
    if hasattr(features, 'tolist'):
        features = features.tolist()
    try:
        return [_vector(row, 'feature row') for row in features]
    except TypeError as exc:
        raise ValueError('features must be a two-dimensional numeric sequence') from exc


def _inputs(features, salience, relevance, grid_shape, config, backend='reference'):
    if not isinstance(config, JointConfig):
        raise ValueError('config must be JointConfig')
    rows = _feature_rows(features, backend)
    n = len(rows)
    if not n or not len(rows[0]) or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError('features must be a nonempty rectangular matrix')
    s, q = _vector(salience, 'salience'), _vector(relevance, 'relevance')
    if len(s) != n or len(q) != n:
        raise ValueError('features, salience and relevance must have the same token count')
    try:
        shape = tuple(grid_shape)
    except TypeError as exc:
        raise ValueError('grid_shape must contain the actual image height and width') from exc
    if len(shape) != 2 or any(isinstance(x, bool) or not isinstance(x, Integral) or x <= 0 for x in shape):
        raise ValueError('grid_shape must contain two positive integers')
    if shape[0] * shape[1] != n:
        raise ValueError('grid_shape does not match token count; multi-image/crop mappings are unsupported')
    if config.k > n:
        raise ValueError('k exceeds the number of visual tokens')
    return rows, s, q, (int(shape[0]), int(shape[1]))


def _unit_features(rows):
    normalized = []
    for row in rows:
        if any(not math.isfinite(x) for x in row):
            return None
        scale = max(abs(x) for x in row)
        if scale == 0:
            return None
        scaled = [x / scale for x in row]
        norm = math.sqrt(math.fsum(x * x for x in scaled))
        normalized.append([x / norm for x in scaled])
    return normalized


class _NumpySimilarity:
    """Fast threshold decisions, with exact reference arithmetic near a tie."""

    def __init__(self, rows, unit):
        self.rows, self.unit = rows, unit
        self._reference_rows = {}
        self._cosines = {}
        self._reference_cosines = {}
        # Conservative absolute guard for float64 scaling, norm reduction and
        # dot-product rounding. No approximate cosine enters the diagnostics.
        self._guard = 32 * math.ulp(1.) * unit.shape[1]

    def __call__(self, a, b, threshold):
        pair = (min(a, b), max(a, b))
        if pair not in self._cosines:
            value = float(self.unit[a] @ self.unit[b])
            self._cosines[pair] = min(1., max(-1., value))
        value = self._cosines[pair]
        if abs(value - threshold) > self._guard:
            return value >= threshold
        if pair not in self._reference_cosines:
            for index in pair:
                if index not in self._reference_rows:
                    # Reuse exactly the original Python normalization only for
                    # rows involved in an ambiguous threshold comparison.
                    self._reference_rows[index] = _unit_features([self.rows[index].tolist()])[0]
            self._reference_cosines[pair] = cosine_unit(
                [self._reference_rows[pair[0]], self._reference_rows[pair[1]]], 0, 1)
        return self._reference_cosines[pair] >= threshold


def _numpy_unit_features(rows):
    import numpy as np

    rows = np.asarray(rows, dtype=np.float64)
    if not np.isfinite(rows).all():
        return None
    scales = np.max(np.abs(rows), axis=1)
    if np.any(scales == 0):
        return None
    # Match the reference's max-first normalization, including huge and
    # subnormal finite rows, without overflowing a direct squared norm.
    with np.errstate(under='ignore'):
        scaled = rows / scales[:, None]
        norms = np.sqrt(np.sum(scaled * scaled, axis=1))
        unit = scaled / norms[:, None]
    return _NumpySimilarity(rows, unit)


def _rank(indices, scores):
    return sorted(indices, key=lambda i: (-scores[i], i))


def _protect(text_candidates, visual_peaks, q, salience, limit):
    # Separate score scales never compete: text q order, then visual s order.
    protected, seen = [], set()
    for index in _rank(text_candidates, q) + _rank(visual_peaks, salience):
        if len(protected) >= limit:
            break
        if index not in seen:
            protected.append(index)
            seen.add(index)
    return protected


def _diverse_additions(members, protected, quota, scores, unit_features, shape, config,
                       similarity_at_least=None):
    chosen = list(protected)
    additions, skipped = [], []
    for index in _rank(set(members) - set(protected), scores):
        if len(additions) >= quota:
            break
        duplicate = any(distance(index, other, shape[1]) <= config.dedup_radius
                        and (similarity_at_least(index, other, config.dedup_similarity)
                             if similarity_at_least is not None else
                             cosine_unit(unit_features, index, other) >= config.dedup_similarity)
                        for other in chosen)
        if duplicate:
            skipped.append(index)
        else:
            additions.append(index)
            chosen.append(index)
    backfill = skipped[:quota - len(additions)]
    additions.extend(backfill)
    if len(additions) != quota:
        raise ArithmeticError('group did not fill its allocated quota')
    return additions, skipped, backfill


def _select_region(indices, budget, text, scores, q, unit_features, shape, config, gamma,
                   similarity_at_least=None):
    report = {'indices': indices, 'capacity': len(indices), 'budget': budget,
              'retention_density': budget / len(indices), 'text_candidates': _rank(text, q),
              'visual_peaks': [], 'protected_indices': [], 'groups': [],
              'remaining_budget': budget, 'selection_mode': 'region_selection'}
    if budget in (0, len(indices)):
        selected = list(indices) if budget else []
        report.update({'selection_mode': 'full_region_budget' if budget else 'empty_region_budget',
                       'selected_indices': selected})
        return selected, report
    method_two = config.variant in ('E3', 'E4')
    peaks = find_peaks(indices, scores, shape, config.peak_threshold, config.peak_min_distance) if method_two else []
    protected = _protect(text, peaks, q, scores, min(budget, config.protect_cap))
    remaining = budget - len(protected)
    report.update({'visual_peaks': peaks, 'protected_indices': protected,
              'protection_overlap_count': len(set(text) & set(peaks)),
              'protection_candidate_count': len(set(text) | set(peaks)),
              'remaining_budget': remaining})
    if not method_two:
        selected = sorted(protected + _rank(set(indices) - set(protected), scores)[:remaining])
    else:
        groups = local_similarity_groups(indices, unit_features, shape, config.cell_size,
                                         config.group_similarity, similarity_at_least=similarity_at_least)
        importance = [math.fsum(scores[i] / len(group) for i in group) for group in groups]
        high_counts = [sum(scores[i] > config.theta for i in group) for group in groups]
        in_group = [[i for i in protected if i in group] for group in groups]
        capacities = [len(group) - len(kept) for group, kept in zip(groups, in_group)]
        weights = quantity_weights(importance, high_counts, gamma, config.tau_I)
        allocation = allocate_capped(weights, capacities, remaining)
        report['group_budget_uniform_fallback'] = allocation.used_uniform_fallback
        selected = list(protected)
        for index, (group, kept) in enumerate(zip(groups, in_group)):
            quota = allocation.quotas[index]
            additions, skipped, backfill = _diverse_additions(
                group, kept, quota, scores, unit_features, shape, config, similarity_at_least)
            selected.extend(additions)
            report['groups'].append({
                'indices': group, 'size': len(group), 'importance': importance[index],
                'high_count': high_counts[index], 'quantity_weight': weights[index],
                'protected_indices': kept, 'protected_count': len(kept),
                'remaining_capacity': capacities[index], 'real_new_quota': allocation.real_quotas[index],
                'new_quota': quota, 'dedup_skipped_indices': skipped, 'backfill_indices': backfill,
                'backfill_count': len(backfill), 'backfill_fraction_of_new': len(backfill) / max(1, quota),
                'selected_indices': sorted(kept + additions),
            })
        selected.sort()
    if len(selected) != budget or len(set(selected)) != budget:
        raise ArithmeticError('region failed exact unique budget conservation')
    report['selected_indices'] = selected
    return selected, report


def select_tokens(features, salience, relevance, grid_shape, config: JointConfig,
                  *, backend='reference') -> SelectionResult:
    """Return exactly config.k unique original indices and JSON-safe diagnostics.

    Invalid/zero features and invalid or uniform question scores cause a
    visual Top-K fallback. Invalid salience is replaced by zero for fallback
    ranking. Structural errors (shape, grid, impossible K) fail explicitly.

    backend='numpy' keeps numeric matrices in float64 arrays and accelerates
    feature normalization/cosines, with scalar reference checks near thresholds.
    Budgets, rankings and diagnostics use the same implementation in both paths.
    The default 'reference' does not require NumPy.
    """
    if backend not in ('reference', 'numpy'):
        raise ValueError("backend must be 'reference' or 'numpy'")
    rows, raw_s, raw_q, shape = _inputs(features, salience, relevance, grid_shape, config, backend)
    n, k = len(rows), config.k
    reasons = []
    invalid_s = any(not math.isfinite(x) or x < 0 for x in raw_s)
    scores = [x if math.isfinite(x) and x >= 0 else 0. for x in raw_s]
    report = {'variant': config.variant, 'config': asdict(config), 'input_tokens': n,
              'requested_tokens': k, 'selected_tokens': k, 'grid_shape': list(shape),
              'selection_mode': 'joint', 'fallback_reasons': reasons,
              'salience_scale': 'caller_global_no_per_group_normalization',
              'salience_stats': {'min': min(scores), 'max': max(scores),
                                 'mean': math.fsum(x / n for x in scores)},
              'anchors': [], 'regions': [], 'outside': {}, 'coverage_ratio': 0.,
              'effective_gamma': config.gamma, 'quantity_disabled_reasons': []}
    if k in (0, n):
        report['selection_mode'] = 'empty_budget' if k == 0 else 'full_budget'
        return SelectionResult(list(range(k)), report)
    similarity_at_least = None
    if backend == 'numpy':
        similarity_at_least = _numpy_unit_features(rows)
        unit_features = similarity_at_least.unit if similarity_at_least is not None else None
    else:
        unit_features = _unit_features(rows)
    if invalid_s:
        reasons.append('invalid_salience')
    if unit_features is None:
        reasons.append('invalid_features')
    if any(not math.isfinite(x) or x < 0 for x in raw_q):
        reasons.append('invalid_relevance')
        q = None
    elif max(raw_q) == 0:
        reasons.append('zero_relevance_mass')
        q = None
    else:
        scale = max(raw_q)
        scaled_q = [x / scale for x in raw_q]
        denominator = math.fsum(scaled_q)
        q = [x / denominator for x in scaled_q]
        if max(q) - min(q) <= config.q_uniform_tolerance:
            reasons.append('uniform_relevance')
    report['normalized_relevance'] = q
    if q is not None:
        report['relevance_stats'] = {'entropy': -math.fsum(x * math.log(x) for x in q if x > 0),
                                     'max': max(q), 'min': min(q)}
    if reasons:
        report['selection_mode'] = 'visual_topk_fallback'
        return SelectionResult(sorted(_rank(range(n), scores)[:k]), report)
    if config.variant == 'E0':
        report['selection_mode'] = 'question_topk'
        return SelectionResult(sorted(_rank(range(n), q)[:k]), report)
    if max(scores) == min(scores):
        report['effective_gamma'] = 0.
        report['quantity_disabled_reasons'].append('uniform_salience')
    spacing = config.min_anchor_distance if config.variant in ('E2', 'E3', 'E4') else 0
    anchors = choose_anchors(q, shape, config.num_anchors, spacing)
    union = dilate_anchors(anchors, shape, config.anchor_radius)
    regions = connected_components(union, shape)
    outside = sorted(set(range(n)) - set(union))
    masses = [math.fsum(q[i] for i in region) for region in regions]
    allocation, out_budget = allocate_region_budgets(masses, [len(r) for r in regions], len(outside), k, config.outside_ratio)
    report.update({'anchors': anchors, 'actual_anchor_count': len(anchors),
                   'anchor_shortfall': max(0, min(config.num_anchors, n) - len(anchors)),
                   'anchor_shortfall_policy': 'keep_fewer_without_relaxing_distance',
                   'coverage_ratio': len(union) / n, 'outside_fraction': len(outside) / n,
                   'region_budget_uniform_fallback': allocation.used_uniform_fallback})
    selected = []
    for index, (region, budget) in enumerate(zip(regions, allocation.quotas)):
        text = [a for a in anchors if a in region] if config.variant in ('E2', 'E3', 'E4') else []
        chosen, region_report = _select_region(region, budget, text, scores, q, unit_features,
                                              shape, config, report['effective_gamma'], similarity_at_least)
        region_report.update({'question_mass': masses[index], 'real_budget': allocation.real_quotas[index]})
        report['regions'].append(region_report)
        selected.extend(chosen)
    ranked_outside = _rank(outside, scores)
    skipped, backfill = [], []
    if config.outside_selection == 'diverse':
        out_selected = []
        references = list(selected)
        for candidate in ranked_outside:
            if len(out_selected) == out_budget:
                break
            duplicate = any(
                similarity_at_least(candidate, other, config.dedup_similarity)
                if similarity_at_least is not None else
                cosine_unit(unit_features, candidate, other) >= config.dedup_similarity
                for other in references)
            if duplicate:
                skipped.append(candidate)
            else:
                out_selected.append(candidate)
                references.append(candidate)
        backfill = skipped[:out_budget - len(out_selected)]
        out_selected.extend(backfill)
        out_selected.sort()
    else:
        out_selected = sorted(ranked_outside[:out_budget])
    report['outside'] = {'indices': outside, 'capacity': len(outside), 'budget': out_budget,
                         'selected_indices': out_selected}
    if config.outside_selection == 'diverse':
        report['outside'].update({'selection_mode': 'global_similarity_skip_then_salience_backfill',
                                 'similarity_threshold': config.dedup_similarity,
                                 'dedup_skipped_indices': skipped, 'backfill_indices': backfill})
    selected.extend(out_selected)
    if len(selected) != k or len(set(selected)) != k:
        raise ArithmeticError('global exact unique budget conservation failed')
    return SelectionResult(sorted(selected), report)
