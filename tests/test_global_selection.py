import unittest
import math

import numpy as np
import torch

from joint_pruning.global_config import GlobalConfig
from joint_pruning.global_selection import select_global_tokens, official_kernels


class GlobalSelectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.z = torch.randn(16, 7)
        self.clip = torch.randn(16, 5)
        self.s = torch.rand(16)
        self.q = torch.rand(16)

    def config(self, **kw):
        return GlobalConfig.from_dict(dict(k=5, grid_height=4, grid_width=4, **kw))

    def select(self, config=None, **kw):
        args = dict(projected_features=self.z, clip_features=self.clip, salience=self.s,
                    question_relevance=self.q, config=config or self.config())
        args.update(kw)
        return select_global_tokens(**args)

    def test_config_roundtrip_unknown_and_invalid(self):
        conf = self.config()
        self.assertEqual(GlobalConfig.from_dict(conf.to_dict()), conf)
        self.assertEqual(conf.prune_layer, 2)
        self.assertTrue(conf.needs_auxiliary)
        for invalid in ({'lambda_q': -1}, {'mu': float('nan')}, {'k': True},
                        {'grid_width': 0}, {'auxiliary_depth': 1}, {'gamma': 1}):
            with self.assertRaises(ValueError):
                GlobalConfig.from_dict(invalid)

    def test_zero_weights_exact_official_even_ties(self):
        erank_fn, select_fn, _ = official_kernels()
        for dtype in (torch.float16, torch.float32, torch.float64):
            for base in (self.z, torch.ones_like(self.z)):
                for scores in (self.s, torch.ones(16)):
                    # Target Torch 2.1.2 does not implement CPU half GEMM;
                    # exercise its intended CUDA path when available.
                    device = 'cuda' if dtype == torch.float16 and torch.cuda.is_available() else 'cpu'
                    if dtype == torch.float16 and device == 'cpu':
                        try:
                            torch.ones(2, 2, dtype=dtype) @ torch.ones(2, 2, dtype=dtype)
                        except RuntimeError:
                            continue  # Older CPU-only Torch: float32/64 still checked.
                    z, scores = base.to(device=device, dtype=dtype), scores.to(device=device, dtype=dtype)
                    erank = erank_fn(z.clone()).item()
                    normalized = z / (z.norm(dim=-1, keepdim=True) + 1e-8)
                    distances = 1.0 - normalized @ normalized.T
                    expected_order = select_fn(scores[None], distances, erank, max_tokens=5).tolist()
                    result = self.select(self.config(lambda_q=0, mu=0), salience=scores,
                                         projected_features=z, question_relevance=None)
                    self.assertEqual(sorted(expected_order), result.selected_indices)
                    self.assertEqual(expected_order, result.diagnostics['selection_order'])
                    self.assertEqual(result.diagnostics['selection_mode'], 'official_agilepruner')

    def test_uniform_or_invalid_question_exact_official(self):
        expected = self.select(self.config(lambda_q=0, mu=0)).selected_indices
        for q in (torch.ones(16), torch.zeros(16), torch.full((16,), float('nan')),
                  torch.full((16,), -1.), None):
            result = self.select(question_relevance=q)
            self.assertEqual(expected, result.selected_indices)
            self.assertTrue(result.diagnostics['fallback_reasons'])

    def test_input_not_mutated(self):
        before = [v.clone() for v in (self.z, self.clip, self.s, self.q)]
        self.select()
        for old, current in zip(before, (self.z, self.clip, self.s, self.q)):
            torch.testing.assert_close(old, current, rtol=0, atol=0)

    def test_global_question_priority_can_promote_low_salience(self):
        result = self.select(self.config(lambda_q=1., mu=0), projected_features=torch.eye(16),
                             salience=torch.linspace(1., 1.2, 16),
                             question_relevance=torch.tensor([1.] + [0.] * 15))
        self.assertEqual(result.diagnostics['selection_order'][0], 0)
        self.assertEqual(result.diagnostics['trace'][0]['original_salience_rank'], 16)
        self.assertEqual(result.diagnostics['groups'], [])

    def test_residual_decreases_and_exact_formula(self):
        z = torch.eye(16)
        z[1] = z[0]
        result = self.select(self.config(anchors=1, region_radius=3, cell_size=4,
                                         anchor_min_distance=0),
                             projected_features=z, clip_features=torch.ones(16, 2),
                             salience=torch.tensor([4., 3.] + [1.] * 14),
                             question_relevance=torch.tensor([.4, .3] + [.3 / 14] * 14))
        trace = result.diagnostics['trace']
        totals = [t['residual_total_before'] for t in trace]
        self.assertTrue(all(a >= b for a, b in zip(totals, totals[1:])))
        self.assertGreater(totals[0], totals[1])
        first = trace[0]
        expected = first['salience'] * (1 + .25 * first['r'] +
                    .25 * first['group_h'] * first['r'] * first['u_before'])
        self.assertAlmostEqual(first['priority'], expected)

    def test_exhausted_alive_backfills_unique_and_updates_demand(self):
        result = self.select(projected_features=torch.ones(16, 3),
                             clip_features=torch.ones(16, 2))
        self.assertEqual(len(set(result.selected_indices)), 5)
        self.assertEqual(sum(t['phase'] == 'backfill' for t in result.diagnostics['trace']), 4)
        self.assertTrue(all(t['u_before'] < 1e-5 for t in result.diagnostics['trace'][1:]))

    def test_zero_and_full_budget(self):
        for k in (0, 16):
            cfg = GlobalConfig(k=k, grid_height=4, grid_width=4)
            result = self.select(cfg)
            self.assertEqual(len(set(result.selected_indices)), k)
            self.assertEqual(result.selected_indices, sorted(result.selected_indices))

    def test_bad_shapes_and_nonfinite_primary_inputs_raise(self):
        for kw in ({'salience': torch.ones(15)}, {'projected_features': torch.ones(15, 4)},
                   {'salience': torch.full((16,), float('nan'))},
                   {'projected_features': torch.full((16, 4), float('inf'))},
                   {'question_relevance': torch.ones(15)}):
            with self.assertRaises(ValueError):
                self.select(**kw)

    def test_dynamic_loop_matches_independent_scalar_oracle(self):
        for dtype in (torch.float32, torch.float64):
            z, s, q = self.z.to(dtype), self.s.to(dtype), self.q.to(dtype)
            cfg = self.config(anchors=2, region_radius=2, cell_size=4)
            result = self.select(cfg, projected_features=z, salience=s, question_relevance=q,
                                 clip_features=torch.ones(16, 2))
            groups = [group['members'] for group in result.diagnostics['groups']]
            norm = z / (z.norm(dim=-1, keepdim=True) + 1e-8)
            cosine = norm @ norm.T
            distance = 1. - cosine
            weights = q.tolist()
            weights = [v / math.fsum(weights) for v in weights]
            r = [max(v - 1/16, 0) / (v + 1/16) for v in weights]
            erank_fn, _, tau_fn = official_kernels()
            erank = erank_fn(z.clone()).item()
            original = torch.argsort(s, descending=True).tolist()
            ranks = {index: rank + 1 for rank, index in enumerate(original)}
            selected, alive = [], set(range(16))
            for _ in range(cfg.k):
                u = [1. - max([max(0., min(1., float(cosine[j, k]))) for k in selected],
                              default=0.) for j in range(16)]
                priority = []
                for i in range(16):
                    group = next((g for g in groups if i in g), [])
                    demand = math.fsum(r[j] * u[j] for j in group
                                      if float(s[j]) / (math.fsum(s.tolist()) / 16) > 1.)
                    h = demand / (1. + demand)
                    priority.append(float(s[i]) * (1 + cfg.lambda_q * r[i] + cfg.mu*h*r[i]*u[i]))
                pool = alive if alive else set(range(16)) - set(selected)
                index = min(pool, key=lambda i: (-priority[i], i))
                selected.append(index)
                if alive:
                    alive.remove(index)
                    tau = torch.tensor(tau_fn(ranks[index], erank), dtype=dtype)
                    alive.difference_update(j for j in list(alive) if distance[index, j] < tau)
            self.assertEqual(selected, result.diagnostics['selection_order'])


if __name__ == '__main__':
    unittest.main()
