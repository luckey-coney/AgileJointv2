"""AgilePruner global competition with bounded question/residual priorities.

The pinned official functions are loaded verbatim from the vendored Python AST,
without importing its model classes. Only the competition priority is new.
No visual hidden state or KV cache is modified here.
"""

import ast
from functools import lru_cache
import math
from pathlib import Path

from .global_config import GlobalConfig
from .selection import SelectionResult, _numpy_unit_features
from .spatial import choose_anchors, connected_components, dilate_anchors, local_similarity_groups


@lru_cache(maxsize=1)
def official_kernels():
    """Compile actual pinned upstream function bodies, not a local reimplementation."""
    import torch

    source = Path(__file__).resolve().parents[1] / 'third_party/agilepruner/llava/model/llava_arch.py'
    tree = ast.parse(source.read_text(encoding='utf-8'), filename=str(source))
    functions = {'calculate_adaptive_tau', 'effective_rank',
                 'select_diverse_tokens_by_attention_and_distance'}
    constants = {'ERANK_AVG_REF', 'TAU_MAX'}
    nodes = [node for node in tree.body
             if (isinstance(node, ast.FunctionDef) and node.name in functions)
             or (isinstance(node, ast.Assign) and len(node.targets) == 1
                 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants)]
    if len(nodes) != 5:
        raise RuntimeError('pinned AgilePruner function/constant inventory changed')
    scope = {'torch': torch}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(source), 'exec'), scope)
    return (scope['effective_rank'], scope['select_diverse_tokens_by_attention_and_distance'],
            scope['calculate_adaptive_tau'])


def _numpy(tensor):
    import torch

    value = tensor.detach().cpu()
    # NumPy does not support bfloat16; float16/32/64 keep their actual values.
    if value.dtype == torch.bfloat16:
        value = value.float()
    return value.numpy().astype('float64')


def select_global_tokens(projected_features, clip_features, salience, question_relevance, config):
    """Return exactly K sorted original indices and JSON-serializable decisions.

    Torch computes the original effective rank and distance matrix in its native
    dtype/device. One bulk transfer feeds the NumPy dynamic loop. The zero-weight
    control invokes the actual upstream Torch selector, including its tie order.
    """
    import numpy as np
    import torch

    if not isinstance(config, GlobalConfig):
        raise ValueError('config must be GlobalConfig')
    n = config.grid_height * config.grid_width
    if (not isinstance(projected_features, torch.Tensor) or projected_features.ndim != 2
            or projected_features.shape[0] != n or projected_features.shape[1] == 0
            or not projected_features.is_floating_point()):
        raise ValueError('projected_features must be a floating N x D tensor matching grid')
    if (not isinstance(salience, torch.Tensor) or salience.ndim != 1 or salience.shape[0] != n
            or not salience.is_floating_point() or salience.device != projected_features.device):
        raise ValueError('salience must be a floating N vector on the projected feature device')
    if not torch.isfinite(projected_features).all():
        raise ValueError('projected_features must be finite')
    s = _numpy(salience)
    if not np.isfinite(s).all() or np.any(s < 0) or not s.mean() > 0:
        raise ValueError('salience must be finite, nonnegative with positive mean')
    if question_relevance is not None and (not isinstance(question_relevance, torch.Tensor)
            or question_relevance.ndim != 1 or question_relevance.shape[0] != n):
        raise ValueError('question_relevance must be an N vector or None')
    erank_fn, official_select, adaptive_tau = official_kernels()
    with torch.no_grad():
        erank = erank_fn(projected_features.clone()).item()
        normalized = projected_features / (projected_features.norm(dim=-1, keepdim=True) + 1e-8)
        cosine = normalized @ normalized.T
        distances = 1.0 - cosine
    if not math.isfinite(erank) or not torch.isfinite(distances).all():
        raise ValueError('nonfinite official effective rank or projected distance')
    report = {'selector': 'agile_jointv2_global_residual', 'config': config.to_dict(),
              'input_tokens': n, 'requested_tokens': config.k, 'selected_tokens': config.k,
              'grid_shape': [config.grid_height, config.grid_width], 'effective_rank': erank,
              'static_tau': None, 'threshold_rank_source': 'original_cls_salience',
              'raw_cls_salience': s.tolist(), 'salience_mean_one': (s / s.mean()).tolist(),
              'fallback_reasons': [], 'anchors': [], 'regions': [], 'groups': [],
              'group_features': 'original CLIP features', 'trace': []}
    q = None
    if config.needs_auxiliary:
        raw_q = None if question_relevance is None else _numpy(question_relevance)
        if raw_q is None:
            report['fallback_reasons'].append('missing_relevance')
        elif not np.isfinite(raw_q).all() or np.any(raw_q < 0):
            report['fallback_reasons'].append('invalid_relevance')
        elif not raw_q.max() > 0:
            report['fallback_reasons'].append('zero_relevance_mass')
        else:
            scaled = raw_q / raw_q.max()
            q = scaled / math.fsum(scaled)
            if float(q.max() - q.min()) <= config.q_uniform_tolerance:
                report['fallback_reasons'].append('uniform_relevance')
        report['raw_question_visual_attention'] = (None if raw_q is None else
                [float(x) if math.isfinite(x) else None for x in raw_q])
    report['normalized_relevance'] = None if q is None else q.tolist()
    if not config.needs_auxiliary or report['fallback_reasons']:
        selected = official_select(salience.unsqueeze(0), distances, erank,
                                   max_tokens=config.k, static_tau=None).cpu().tolist()
        report.update(selection_mode='official_agilepruner', selection_order=selected,
                      auxiliary_signal_used=False)
        return SelectionResult(sorted(selected), report)

    r = np.maximum(q - 1. / n, 0.) / (q + 1. / n)
    report['bounded_question_priority'] = r.tolist()
    groups = []
    if config.mu > 0:
        if (not isinstance(clip_features, torch.Tensor) or clip_features.ndim != 2
                or clip_features.shape[0] != n or clip_features.shape[1] == 0):
            raise ValueError('clip_features must be an N x D tensor for residual grouping')
        similarity = _numpy_unit_features(_numpy(clip_features))
        if similarity is None:
            raise ValueError('CLIP features must have finite nonzero rows for residual grouping')
        shape = (config.grid_height, config.grid_width)
        anchors = choose_anchors(q, shape, config.anchors, config.anchor_min_distance)
        union = dilate_anchors(anchors, shape, config.region_radius)
        regions = connected_components(union, shape)
        for region in regions:
            groups.extend(local_similarity_groups(region, similarity.unit, shape,
                          config.cell_size, config.group_similarity, similarity_at_least=similarity))
        report.update(anchors=anchors, regions=[{'members': region} for region in regions],
                      groups=[{'members': group} for group in groups], coverage_ratio=len(union) / n)
    membership = np.full(n, -1, dtype=np.int64)
    for group_id, group in enumerate(groups):
        membership[group] = group_id
    valid_group = membership >= 0
    importance = (s / s.mean() > 1.) * r
    distance_np = _numpy(distances)
    # Reuse the same native-dtype cosine kernel as AgilePruner. Its epsilon
    # normalization/rounding can leave a small self-distance: the residual
    # follows this numerical cosine literally, with no extra forced-zero or
    # semantic coverage claim for selected tokens.
    similarity_np = np.clip(_numpy(cosine), 0., 1.)
    original_order = torch.argsort(salience, descending=True).cpu().numpy()
    ranks = np.empty(n, dtype=np.int64)
    ranks[original_order] = np.arange(1, n + 1)
    # Keep Eq. 6 in its owning upstream function; original rank remains fixed.
    thresholds = np.array([adaptive_tau(int(rank), erank) for rank in ranks])
    u = np.ones(n)
    alive = np.ones(n, dtype=bool)
    chosen = np.zeros(n, dtype=bool)
    selected = []
    while len(selected) < config.k:
        residual = np.bincount(membership[valid_group], weights=(importance * u)[valid_group],
                               minlength=len(groups))
        h = np.zeros(n)
        if len(groups):
            h[valid_group] = (residual / (1. + residual))[membership[valid_group]]
        priority = s * (1. + config.lambda_q * r + config.mu * h * r * u)
        backfill = not alive.any()
        candidates = np.flatnonzero(~chosen if backfill else alive)
        # Deterministic original-index tie break for NEW priorities only.
        index = int(candidates[np.argmax(priority[candidates])])
        selected.append(index)
        chosen[index], alive[index] = True, False
        suppressed = []
        if not backfill:
            # Torch compares in the distance tensor dtype. Preserve its scalar
            # cast when comparing the transferred values (not float64 tau).
            tau_compare = float(torch.tensor(thresholds[index], dtype=distances.dtype))
            mask = (distance_np[index] < tau_compare) & alive
            suppressed = np.flatnonzero(mask).tolist()
            alive[mask] = False
        report['trace'].append({'step': len(selected), 'index': index,
              'phase': 'backfill' if backfill else 'adaptive', 'priority': float(priority[index]),
              'salience': float(s[index]), 'r': float(r[index]), 'u_before': float(u[index]),
              'group_h': float(h[index]), 'residual_total_before': float(residual.sum()),
              'original_salience_rank': int(ranks[index]), 'adaptive_tau': float(thresholds[index]),
              'suppressed_indices': suppressed})
        u = np.minimum(u, 1. - similarity_np[index])
    report.update(selection_mode='global_dynamic', selection_order=selected,
                  auxiliary_signal_used=True, residual_total_after=float((importance * u)[valid_group].sum()),
                  selected_group_ids=[int(membership[i]) for i in selected])
    return SelectionResult(sorted(selected), report)
