"""Mechanism tests on synthetic arrays; no task-quality or speed claims."""

from dataclasses import replace
import json
import math
import random
import unittest

from joint_pruning.config import JointConfig
from joint_pruning.selection import select_tokens
from joint_pruning.spatial import (choose_anchors, connected_components, dilate_anchors,
                                   find_peaks, local_similarity_groups)


WEIGHTS_6_1 = [
    2, 4, 5, 3, 1, 1, 1, 2,
    3, 18, 16, 4, 2, 1, 2, 3,
    2, 6, 7, 2, 3, 1, 4, 2,
    1, 2, 1, 3, 4, 3, 6, 5,
    2, 1, 3, 2, 5, 7, 14, 8,
    1, 2, 1, 2, 3, 4, 9, 6,
]


class SpatialTests(unittest.TestCase):
    def test_original_aar_and_spread_anchors_match_proposal_example(self):
        self.assertEqual(choose_anchors(WEIGHTS_6_1, (6, 8), 3, 0), [9, 10, 38])
        self.assertEqual(choose_anchors(WEIGHTS_6_1, (6, 8), 3, 2), [9, 38, 36])
        mask = dilate_anchors([9, 10, 38], (6, 8), 1)
        regions = connected_components(mask, (6, 8))
        self.assertEqual([len(region) for region in regions], [12, 9])
        self.assertEqual([sum(WEIGHTS_6_1[i] for i in region) for region in regions], [72, 62])

    def test_spread_anchors_may_use_fewer_without_relaxing_spacing(self):
        self.assertEqual(choose_anchors([4, 3, 2, 1], (2, 2), 4, 2), [0])

    def test_grid_does_not_wrap_rows_or_connect_diagonals(self):
        self.assertEqual(connected_components([2, 3], (2, 3)), [[2], [3]])
        self.assertEqual(connected_components([0, 4], (2, 3)), [[0], [4]])

    def test_groups_keep_global_cells_irregular_masks_and_isolated_tokens(self):
        features = [[1., 0.]] * 24
        groups = local_similarity_groups([0, 1, 3, 4, 6, 7, 10, 23], features, (4, 6), 4, .8)
        self.assertEqual(groups, [[0, 1, 6, 7], [3], [4, 10], [23]])
        # A four-connected spatial neighbor still splits if its feature differs.
        features = [[1., 0.], [0., 1.], [1., 0.]]
        self.assertEqual(local_similarity_groups([0, 1, 2], features, (1, 3), 4, .8), [[0], [1], [2]])

    def test_peak_plateau_has_one_stable_representative_and_nms(self):
        self.assertEqual(find_peaks(list(range(9)), [2.] * 9, (3, 3), 1., 2), [0])
        self.assertEqual(find_peaks(list(range(5)), [3., 1., 2., 1., 4.], (1, 5), 1., 3), [4, 0])
        self.assertEqual(find_peaks(list(range(3)), [.1, .2, .1], (1, 3), 1., 2), [])


class SelectionTests(unittest.TestCase):
    def test_example_6_2_runs_through_allocation_protection_and_group_selection(self):
        features = [[1., 0., 0.]] * 8 + [[0., 1., 0.]] * 5 + [[0., 0., 1.]] * 4
        scores = [.92] * 6 + [.24] * 2 + [.90] * 3 + [.40] * 2 + [.80, .30, .30, .20]
        q = [1.] * 17
        q[13] = 10.
        config = JointConfig(k=8, num_anchors=1, anchor_radius=17, outside_ratio=0,
                             cell_size=32, theta=.6, tau_I=.6, peak_threshold=.6, protect_cap=3)
        for cfg, new, totals in [(config, [2, 2, 1], [3, 3, 2]),
                (replace(config, variant='E4', gamma=1.), [3, 2, 0], [4, 3, 1])]:
            result = select_tokens(features, scores, q, (1, 17), cfg)
            region = result.diagnostics['regions'][0]
            self.assertEqual(region['protected_indices'], [13, 0, 8])
            self.assertEqual([g['new_quota'] for g in region['groups']], new)
            self.assertEqual([len(g['selected_indices']) for g in region['groups']], totals)
            self.assertEqual([g['high_count'] for g in region['groups']], [6, 3, 1])
            self.assertEqual([g['size'] for g in region['groups']], [8, 5, 4])
            for observed, expected in zip([g['importance'] for g in region['groups']], [.75, .70, .40]):
                self.assertAlmostEqual(observed, expected)

    def test_empty_and_full_regions_skip_group_and_peak_work(self):
        config = JointConfig(k=1, num_anchors=2, anchor_radius=0, outside_ratio=0)
        result = select_tokens([[1.]] * 5, [1, 2, 3, 4, 5], [9, 1, 8, 1, 1], (1, 5), config)
        self.assertEqual([r['budget'] for r in result.diagnostics['regions']], [1, 0])
        self.assertEqual([r['selection_mode'] for r in result.diagnostics['regions']],
                         ['full_region_budget', 'empty_region_budget'])
        self.assertTrue(all(r['groups'] == [] and r['visual_peaks'] == [] for r in result.diagnostics['regions']))

    def test_example_6_1_full_selector_keeps_5_4_3_and_restores_order(self):
        result = select_tokens([[1., 0.]] * 48, WEIGHTS_6_1, WEIGHTS_6_1, (6, 8),
                               JointConfig(variant='E1', k=12, num_anchors=3))
        self.assertEqual(result.diagnostics['anchors'], [9, 10, 38])
        self.assertEqual([region['budget'] for region in result.diagnostics['regions']], [5, 4])
        self.assertEqual(result.diagnostics['outside']['budget'], 3)
        self.assertEqual(len(result.selected_indices), 12)
        self.assertEqual(result.selected_indices, sorted(set(result.selected_indices)))

    def test_zero_and_full_budgets_skip_spatial_selection(self):
        for k in (0, 6):
            result = select_tokens([[1., 0.]] * 6, [1.] * 6, [1.] * 6, (2, 3), JointConfig(k=k))
            self.assertEqual(result.selected_indices, list(range(k)))
            self.assertEqual(result.diagnostics['regions'], [])

    def test_e0_uses_question_scores_and_stable_ties(self):
        result = select_tokens([[1.]] * 6, [6, 5, 4, 3, 2, 1], [0, 2, 2, 0, 0, 1], (2, 3),
                               JointConfig(variant='E0', k=2))
        self.assertEqual(result.selected_indices, [1, 2])

    def test_unreliable_question_scores_fall_back_to_visual_topk(self):
        for relevance in ([1.] * 6, [0.] * 6, [math.nan, 1, 0, 0, 0, 0], [-1, 1, 2, 3, 4, 5]):
            result = select_tokens([[1.]] * 6, [1, 2, 4, 3, 4, 0], relevance, (2, 3), JointConfig(k=3))
            self.assertEqual(result.selected_indices, [2, 3, 4])
            self.assertEqual(result.diagnostics['selection_mode'], 'visual_topk_fallback')
            self.assertTrue(result.diagnostics['fallback_reasons'])
            json.dumps(result.diagnostics, allow_nan=False)

    def test_zero_and_nan_features_fall_back_without_undefined_cosine(self):
        for bad in ([0., 0.], [math.nan, 1.]):
            result = select_tokens([[1., 0.], bad, [0., 1.]], [1, 2, 3], [3, 2, 1], (1, 3),
                                   JointConfig(k=2))
            self.assertEqual(result.selected_indices, [1, 2])
            self.assertIn('invalid_features', result.diagnostics['fallback_reasons'])
            json.dumps(result.diagnostics, allow_nan=False)

    def test_invalid_salience_is_sanitized_for_safe_fixed_budget_fallback(self):
        result = select_tokens([[1.]] * 4, [math.nan, 3, math.inf, -1], [1, 2, 3, 4], (2, 2),
                               JointConfig(k=2))
        self.assertEqual(result.selected_indices, [0, 1])
        self.assertIn('invalid_salience', result.diagnostics['fallback_reasons'])
        json.dumps(result.diagnostics, allow_nan=False)

    def test_invalid_grid_budget_and_shapes_fail_explicitly(self):
        for grid in ((2, 2), (0, 3), (1, 3, 1), (1.5, 2), (True, 3)):
            with self.subTest(grid=grid):
                with self.assertRaises(ValueError):
                    select_tokens([[1.]] * 3, [1, 2, 3], [3, 2, 1], grid, JointConfig(k=2))
        with self.assertRaises(ValueError):
            select_tokens([[1.]] * 3, [1, 2, 3], [3, 2, 1], (1, 3), JointConfig(k=4))
        with self.assertRaises(ValueError):
            select_tokens([[1.], [1., 0.]], [1, 2], [2, 1], (1, 2), JointConfig(k=1))

    def test_text_anchor_and_visual_peak_charge_one_budget(self):
        result = select_tokens([[1., 0.]] * 5, [4, 1, 2, 1, 3], [5, 1, 1, 1, 1], (1, 5),
                               JointConfig(k=3, num_anchors=1, anchor_radius=5, outside_ratio=0,
                                           cell_size=8, protect_cap=2))
        region = result.diagnostics['regions'][0]
        self.assertEqual(region['text_candidates'], [0])
        self.assertIn(0, region['visual_peaks'])
        self.assertEqual(region['protected_indices'], [0, 4])
        self.assertEqual(region['remaining_budget'], 1)
        self.assertEqual(region['groups'][0]['protected_count'], 2)
        self.assertEqual(region['groups'][0]['remaining_capacity'], 3)
        self.assertEqual(region['groups'][0]['new_quota'], 1)

    def test_text_has_priority_over_higher_salience_peak_when_protection_full(self):
        result = select_tokens([[1.]] * 3, [1, 2, 5], [5, 2, 1], (1, 3),
                               JointConfig(k=1, num_anchors=1, anchor_radius=3, outside_ratio=0,
                                           protect_cap=9))
        self.assertEqual(result.selected_indices, [0])
        self.assertEqual(result.diagnostics['regions'][0]['protected_indices'], [0])

    def test_e2_protects_text_without_grouping_or_visual_peak_protection(self):
        config = JointConfig(variant='E2', k=2, num_anchors=1, anchor_radius=5, outside_ratio=0)
        result = select_tokens([[1.]] * 5, [1, 5, 4, 3, 2], [9, 1, 1, 1, 1], (1, 5), config)
        self.assertEqual(result.selected_indices, [0, 1])
        region = result.diagnostics['regions'][0]
        self.assertEqual(region['protected_indices'], [0])
        self.assertEqual(region['groups'], [])
        self.assertEqual(region['visual_peaks'], [])

    def test_local_dedup_keeps_distant_evidence_then_backfills_by_salience(self):
        config = JointConfig(k=4, num_anchors=1, anchor_radius=5, outside_ratio=0,
                             protect_cap=1, cell_size=8, dedup_radius=2)
        result = select_tokens([[1., 0.]] * 5, [5, 4, 3, 2, 1], [5, 1, 1, 1, 1], (1, 5), config)
        group = result.diagnostics['regions'][0]['groups'][0]
        self.assertEqual(group['dedup_skipped_indices'], [1, 2, 4])
        self.assertEqual(group['backfill_indices'], [1, 2])
        self.assertEqual(result.selected_indices, [0, 1, 2, 3])

    def test_uniform_salience_disables_uninformative_quantity_bonus(self):
        config = JointConfig(variant='E4', k=2, num_anchors=1, anchor_radius=4,
                             theta=.5, tau_I=.5, protect_cap=0)
        result = select_tokens([[1.]] * 4, [1.] * 4, [4, 3, 2, 1], (1, 4), config)
        self.assertEqual(result.diagnostics['effective_gamma'], 0.)
        self.assertIn('uniform_salience', result.diagnostics['quantity_disabled_reasons'])

    def test_e3_and_e4_share_regions_groups_and_protection(self):
        rng = random.Random(47)
        features = [[1., (i // 4) % 2] for i in range(36)]
        salience = [.2 + 1.8 * rng.random() for _ in features]
        q = [rng.random() for _ in features]
        config = JointConfig(k=16, num_anchors=4, anchor_radius=2)
        e3 = select_tokens(features, salience, q, (6, 6), config).diagnostics
        e4 = select_tokens(features, salience, q, (6, 6), replace(config, variant='E4', gamma=1.)).diagnostics
        self.assertEqual(e3['anchors'], e4['anchors'])
        for r3, r4 in zip(e3['regions'], e4['regions']):
            for key in ('indices', 'budget', 'protected_indices', 'text_candidates', 'visual_peaks'):
                self.assertEqual(r3[key], r4[key])
            for g3, g4 in zip(r3['groups'], r4['groups']):
                for key in ('indices', 'importance', 'high_count', 'protected_count', 'remaining_capacity'):
                    self.assertEqual(g3[key], g4[key])

    def test_random_small_grids_conserve_global_region_and_group_budgets(self):
        rng = random.Random(134)
        for _ in range(100):
            h, w = rng.randrange(1, 9), rng.randrange(1, 9)
            n = h * w
            features = [[rng.random(), rng.random(), rng.random()] for _ in range(n)]
            scores = [.1 + 2 * rng.random() for _ in range(n)]
            q = [rng.random() for _ in range(n)]
            config = JointConfig(variant=rng.choice(['E0', 'E1', 'E2', 'E3', 'E4']),
                                 k=rng.randrange(n + 1), num_anchors=rng.randrange(6),
                                 anchor_radius=rng.randrange(3), protect_cap=rng.randrange(5))
            result = select_tokens(features, scores, q, (h, w), config)
            self.assertEqual(len(result.selected_indices), config.k)
            self.assertEqual(result.selected_indices, sorted(set(result.selected_indices)))
            self.assertTrue(all(0 <= i < n for i in result.selected_indices))
            json.dumps(result.diagnostics, allow_nan=False)
            for region in result.diagnostics['regions']:
                self.assertEqual(len(region['selected_indices']), region['budget'])
                for group in region['groups']:
                    self.assertEqual(len(group['selected_indices']), group['protected_count'] + group['new_quota'])
                    self.assertTrue(group['new_quota'] <= group['remaining_capacity'])


if __name__ == '__main__':
    unittest.main()
