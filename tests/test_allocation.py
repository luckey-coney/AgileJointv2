"""Small synthetic checks of the proposal's budget equations (no model)."""

import math
import random
import unittest

from joint_pruning.allocation import allocate_capped, allocate_region_budgets, quantity_weights
from joint_pruning.config import JointConfig


class AllocationTests(unittest.TestCase):
    def test_proposal_section_6_1_region_budget(self):
        allocation, outside = allocate_region_budgets([72 / 190, 62 / 190], [12, 9], 27, 12, .25)
        self.assertEqual((allocation.quotas, outside), ([5, 4], 3))
        self.assertAlmostEqual(allocation.real_quotas[0], 9 * 72 / 134)

    def test_proposal_section_6_2_quantity_changes_only_new_quotas(self):
        # Each group already protects one token: remaining capacities are 7/4/3.
        importance, high_counts = [.75, .70, .40], [6, 3, 1]
        for gamma, expected in [(0, [2, 2, 1]), (1, [3, 2, 0])]:
            weights = quantity_weights(importance, high_counts, gamma, .6)
            allocation = allocate_capped(weights, [7, 4, 3], 5)
            self.assertEqual(allocation.quotas, expected)
            self.assertEqual(weights[2], .40)

    def test_saturation_reflows_to_remaining_capacity(self):
        allocation = allocate_capped([100, 1, 1], [1, 5, 5], 8)
        self.assertEqual(allocation.real_quotas, [1., 3.5, 3.5])
        self.assertEqual(allocation.quotas, [1, 4, 3])

    def test_zero_mass_after_saturation_uses_uniform_remaining_pools(self):
        allocation = allocate_capped([9, 0, 0], [1, 2, 8], 7)
        self.assertEqual(allocation.quotas, [1, 2, 4])
        self.assertTrue(allocation.used_uniform_fallback)

    def test_equal_fraction_ties_follow_original_pool_order(self):
        self.assertEqual(allocate_capped([1, 1, 1], [5, 5, 5], 2).quotas, [1, 1, 0])

    def test_outside_clip_respects_both_pool_capacities(self):
        self.assertEqual(allocate_region_budgets([1], [2], 8, 8, .0)[1], 6)
        self.assertEqual(allocate_region_budgets([1], [8], 2, 8, 1.)[1], 2)
        self.assertEqual(allocate_region_budgets([], [], 5, 4, .25)[1], 4)
        self.assertEqual(allocate_region_budgets([1], [5], 0, 4, .25)[1], 0)

    def test_zero_and_full_budget(self):
        self.assertEqual(allocate_capped([], [], 0).quotas, [])
        self.assertEqual(allocate_capped([0, 0, 0], [1, 0, 3], 4).quotas, [1, 0, 3])
        self.assertEqual(allocate_capped([2, 1], [3, 2], 0).quotas, [0, 0])

    def test_invalid_budgets_weights_and_capacity_fail_explicitly(self):
        for weights, capacities, budget in [([1], [1], 2), ([1], [-1], 0),
                ([math.nan], [2], 1), ([-1], [2], 1), ([1], [1.5], 1),
                ([1], [2], True), ([1], [2, 1], 1), ([1], [2], -1)]:
            with self.subTest(weights=weights, capacities=capacities, budget=budget):
                with self.assertRaises(ValueError):
                    allocate_capped(weights, capacities, budget)

    def test_random_allocations_preserve_exact_budget_and_capacity(self):
        rng = random.Random(20261030)
        for _ in range(300):
            capacities = [rng.randrange(9) for _ in range(rng.randrange(1, 15))]
            weights = [rng.choice([0., rng.random(), 10 ** rng.uniform(-12, 12)]) for _ in capacities]
            budget = rng.randrange(sum(capacities) + 1)
            allocation = allocate_capped(weights, capacities, budget)
            self.assertEqual(sum(allocation.quotas), budget)
            self.assertAlmostEqual(sum(allocation.real_quotas), budget)
            for quota, real, capacity in zip(allocation.quotas, allocation.real_quotas, capacities):
                self.assertTrue(0 <= quota <= capacity)
                self.assertTrue(0 <= real <= capacity)


class ConfigTests(unittest.TestCase):
    def test_e3_e4_share_defaults_except_variant_and_gamma(self):
        from dataclasses import asdict
        e3, e4 = asdict(JointConfig(variant='E3')), asdict(JointConfig(variant='E4'))
        self.assertEqual(e3.pop('gamma'), 0.)
        self.assertEqual(e4.pop('gamma'), 1.)
        e3.pop('variant')
        e4.pop('variant')
        self.assertEqual(e3, e4)

    def test_config_from_dict_rejects_typos(self):
        self.assertEqual(JointConfig.from_dict({'k': 12}).k, 12)
        with self.assertRaises(ValueError):
            JointConfig.from_dict({'keep_tokens': 12})

    def test_invalid_config_is_rejected(self):
        for kwargs in [{'k': -1}, {'k': True}, {'prune_layer': 0}, {'variant': 'E5'},
                {'outside_ratio': math.nan}, {'group_similarity': 2}, {'cell_size': 0},
                {'gamma': -1}, {'variant': 'E3', 'gamma': 1}, {'theta': -1}]:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    JointConfig(**kwargs)


if __name__ == '__main__':
    unittest.main()
