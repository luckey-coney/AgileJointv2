"""Single-variable outside diversity diagnostic; fixed regions and budgets."""
from dataclasses import replace
import unittest

from joint_pruning.config import JointConfig
from joint_pruning.selection import select_tokens


class OutsideSelectionTests(unittest.TestCase):
    def test_outside_checks_region_and_earlier_outside_selections(self):
        features = [[1., 0., 0.], [1., 0., 0.], [0., 1., 0.],
                    [0., 1., 0.], [0., 0., 1.], [-1., 0., 0.]]
        scores, relevance = [1, 6, 5, 4, 3, 2], [9, 1, 1, 1, 1, 1]
        original = JointConfig(variant='E4', k=3, num_anchors=1,
                               anchor_radius=0, outside_ratio=2/3)
        diverse = replace(original, outside_selection='diverse')
        left = select_tokens(features, scores, relevance, (1, 6), original)
        for backend in ('reference', 'numpy'):
            right = select_tokens(features, scores, relevance, (1, 6), diverse, backend=backend)
            self.assertEqual(left.selected_indices, [0, 1, 2])
            self.assertEqual(right.selected_indices, [0, 2, 4])
            self.assertEqual(right.diagnostics['regions'], left.diagnostics['regions'])
            self.assertEqual(right.diagnostics['outside']['budget'], 2)
            self.assertEqual(right.diagnostics['outside']['dedup_skipped_indices'], [1, 3])

    def test_backfill_preserves_budget_when_all_features_are_similar(self):
        cfg = JointConfig(variant='E4', k=3, num_anchors=1, anchor_radius=0,
                          outside_ratio=2/3, outside_selection='diverse')
        for backend in ('reference', 'numpy'):
            result = select_tokens([[1., 0.]] * 5, [1, 5, 4, 3, 2], [9, 1, 1, 1, 1],
                                   (1, 5), cfg, backend=backend)
            self.assertEqual(result.selected_indices, [0, 1, 2])
            self.assertEqual(result.diagnostics['outside']['backfill_indices'], [1, 2])

    def test_default_topk_and_invalid_policy(self):
        self.assertEqual(JointConfig().outside_selection, 'topk')
        with self.assertRaisesRegex(ValueError, 'outside_selection'):
            JointConfig(outside_selection='automatic')


if __name__ == '__main__':
    unittest.main()
