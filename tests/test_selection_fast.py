"""Exact decision/diagnostic parity for the optional NumPy selector backend."""

from dataclasses import replace
import json
import math
import unittest

try:
    import numpy as np
except ImportError:
    np = None

from joint_pruning.config import JointConfig
from joint_pruning.selection import _unit_features, select_tokens
from joint_pruning.spatial import cosine_unit


@unittest.skipIf(np is None, 'NumPy is only required by the optional fast backend')
class FastSelectionTests(unittest.TestCase):
    def assert_equivalent(self, features, salience, relevance, shape, config):
        reference = select_tokens(features, salience, relevance, shape, config)
        fast = select_tokens(features, salience, relevance, shape, config, backend='numpy')
        # Include every quota, protection, group, skip, and backfill diagnostic.
        self.assertEqual(fast, reference)
        self.assertEqual(fast.selected_indices, sorted(set(fast.selected_indices)))
        self.assertEqual(len(fast.selected_indices), config.k)
        json.dumps(fast.diagnostics, allow_nan=False)
        for region in fast.diagnostics['regions']:
            self.assertEqual(len(region['selected_indices']), region['budget'])
            for group in region['groups']:
                self.assertEqual(len(group['selected_indices']),
                                 group['protected_count'] + group['new_quota'])
        return fast

    def test_default_remains_reference_and_unknown_backend_is_rejected(self):
        args = ([[1.], [2.]], [2, 1], [1, 2], (1, 2), JointConfig(k=1))
        self.assertEqual(select_tokens(*args), select_tokens(*args, backend='reference'))
        with self.assertRaisesRegex(ValueError, 'backend'):
            select_tokens(*args, backend='automatic')

    def test_random_grids_variants_and_budgets_have_identical_diagnostics(self):
        rng = np.random.default_rng(713)
        for case in range(35):
            height, width = (int(x) for x in rng.integers(1, 9, 2))
            n = height * width
            features = rng.normal(size=(n, [3, 17, 128, 1024][case % 4]))
            if case % 2:
                features = features.astype(np.float32)
            config = JointConfig(variant=['E0', 'E1', 'E2', 'E3', 'E4'][case % 5],
                                 k=int(rng.integers(n + 1)),
                                 num_anchors=int(rng.integers(6)),
                                 anchor_radius=int(rng.integers(4)),
                                 outside_selection='diverse' if case % 2 else 'topk',
                                 protect_cap=int(rng.integers(5)))
            with self.subTest(case=case, config=config):
                self.assert_equivalent(features, rng.uniform(.1, 2, n),
                                       rng.uniform(.01, 1, n), (height, width), config)

    def test_real_feature_shape_and_noncontiguous_packed_input(self):
        rng = np.random.default_rng(809)
        packed = rng.normal(size=(576, 1026)).astype(np.float32)
        before = packed.copy()
        self.assert_equivalent(packed[:, :-2], np.abs(packed[:, -2]),
                               np.abs(packed[:, -1]), (24, 24), JointConfig(variant='E4'))
        np.testing.assert_array_equal(packed, before)

    def test_similar_groups_ties_quantity_and_backfill_are_preserved(self):
        features = np.array([[1., 0., 0.]] * 8 + [[0., 1., 0.]] * 5 +
                            [[0., 0., 1.]] * 4)
        scores = [.92] * 6 + [.24] * 2 + [.90] * 3 + [.40] * 2 + [.80, .30, .30, .20]
        q = [1.] * 17
        q[13] = 10.
        config = JointConfig(variant='E4', k=8, num_anchors=1, anchor_radius=17,
                             outside_ratio=0, cell_size=32, theta=.6, tau_I=.6,
                             peak_threshold=.6, protect_cap=3, dedup_radius=17)
        result = self.assert_equivalent(features, scores, q, (1, 17), config)
        region = result.diagnostics['regions'][0]
        self.assertEqual(region['protected_indices'], [13, 0, 8])
        self.assertEqual([g['new_quota'] for g in region['groups']], [3, 2, 0])
        self.assertEqual([g['size'] for g in region['groups']], [8, 5, 4])
        self.assertGreater(sum(g['backfill_count'] for g in region['groups']), 0)

    def boundary_features(self):
        rng = np.random.default_rng(922)
        a = rng.normal(size=1024)
        a /= np.linalg.norm(a)
        b = rng.normal(size=1024)
        b -= np.dot(a, b) * a
        b /= np.linalg.norm(b)
        features = np.array([a, .8 * a + .6 * b, -a])
        threshold = cosine_unit(_unit_features(features.tolist()), 0, 1)
        return features, threshold

    def test_group_threshold_at_reference_value_and_adjacent_floats(self):
        features, threshold = self.boundary_features()
        config = JointConfig(variant='E4', k=2, num_anchors=1, anchor_radius=3,
                             outside_ratio=0, cell_size=4, protect_cap=1,
                             peak_threshold=99)
        group_counts = []
        for value in [math.nextafter(threshold, -math.inf), threshold,
                      math.nextafter(threshold, math.inf)]:
            result = self.assert_equivalent(features, [3, 2, 1], [3, 1, 1],
                                           (1, 3), replace(config, group_similarity=value))
            group_counts.append(len(result.diagnostics['regions'][0]['groups']))
        self.assertEqual(group_counts, [2, 2, 3])

    def test_dedup_threshold_at_reference_value_and_adjacent_floats(self):
        features, threshold = self.boundary_features()
        config = JointConfig(variant='E4', k=2, num_anchors=1, anchor_radius=3,
                             outside_ratio=0, cell_size=4, protect_cap=1,
                             peak_threshold=99, group_similarity=-1, dedup_radius=3)
        selected = []
        for value in [math.nextafter(threshold, -math.inf), threshold,
                      math.nextafter(threshold, math.inf)]:
            result = self.assert_equivalent(features, [3, 2, 1], [3, 1, 1],
                                           (1, 3), replace(config, dedup_similarity=value))
            selected.append(result.selected_indices)
        self.assertEqual(selected, [[0, 2], [0, 2], [0, 1]])

    def test_opposite_identical_and_orthogonal_rows_at_endpoint_thresholds(self):
        features = np.array([[1., 0.], [1., 0.], [-1., 0.], [0., 1.]])
        for threshold in (-1., 0., 1.):
            config = JointConfig(variant='E4', k=2, num_anchors=1, anchor_radius=4,
                                 outside_ratio=0, cell_size=4, group_similarity=threshold,
                                 dedup_similarity=threshold, dedup_radius=4)
            self.assert_equivalent(features, [4, 3, 2, 1], [4, 1, 1, 1], (1, 4), config)

    def test_finite_extreme_scales_and_nonarray_numeric_inputs(self):
        features = [[1e308, -1e308], [5e-324, 5e-324], [1e-300, 1e300],
                    [3., 4.], [-3., -4.], [1., 0.]]
        for values in (features, np.array(features), np.array(features, dtype=object),
                       np.array([['1', '2'], ['3', '4'], ['5', '6'],
                                 ['7', '8'], ['9', '10'], ['11', '12']])):
            self.assert_equivalent(values, [1e308, 1, 1e-308, 4, 3, 2],
                                   [1e308, 4, 3, 2, 1, 0], (2, 3),
                                   JointConfig(variant='E4', k=3, anchor_radius=3))

    def test_invalid_features_scores_and_relevance_use_same_fallback(self):
        valid = np.ones((4, 3))
        config = JointConfig(variant='E4', k=2)
        for bad in (0., math.nan, math.inf, -math.inf):
            features = valid.copy()
            features[2] = bad
            self.assert_equivalent(features, [1, 3, 3, 2], [4, 3, 2, 1], (2, 2), config)
        for bad in ([math.nan, 1, 2, 3], [math.inf, 1, 2, 3], [-1, 1, 2, 3],
                    [0, 0, 0, 0], [1, 1, 1, 1]):
            self.assert_equivalent(valid, bad, [4, 3, 2, 1], (2, 2), config)
            self.assert_equivalent(valid, [1, 3, 3, 2], bad, (2, 2), config)
        for k in (0, 4):
            self.assert_equivalent(np.zeros((4, 2)), [1, 3, 3, 2], [1] * 4,
                                   (2, 2), replace(config, k=k))

    def test_structural_errors_preserve_exception_type_and_message(self):
        config = JointConfig(k=1)
        args = (np.ones((3, 2)), [1, 2, 3], [3, 2, 1], (1, 3), config)
        cases = [(bad,) + args[1:] for bad in
                 (None, 1., [], [[]], [[1.], [1., 2.]], np.ones((3,)),
                  np.ones((3, 2, 2)), np.array([[1j], [2j], [3j]]),
                  np.array([['bad'], ['2'], ['3']]))]
        cases += [(args[0], bad, args[2], args[3], config)
                  for bad in (None, [1, 2], [[1, 2]], ['bad', 1, 2])]
        cases += [(args[0], args[1], args[2], grid, config)
                  for grid in (None, (2, 2), (0, 3), (1, 3, 1), (1.5, 2), (True, 3))]
        cases += [args[:-1] + (JointConfig(k=4),), args[:-1] + ({},)]
        for case in cases:
            failures = []
            for backend in ('reference', 'numpy'):
                try:
                    select_tokens(*case, backend=backend)
                except Exception as exc:
                    failures.append((type(exc), str(exc)))
                else:
                    self.fail(f'{backend} accepted malformed input')
            self.assertEqual(failures[0], failures[1])


if __name__ == '__main__':
    unittest.main()
