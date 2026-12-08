"""Small aggregation checks and forward/backward checks for both input sizes."""
import unittest

import numpy as np
import torch

from transformer_3 import aggregate_connectivity, Pipeline


class AggregationTest(unittest.TestCase):
    def test_signed_means_exclude_self_connections(self):
        graph = np.array([
            [100, -2, 1, 3, 5],
            [-2, 100, -1, 5, 7],
            [1, -1, 100, 4, 9],
            [3, 5, 4, 100, 11],
            [5, 7, 9, 11, 100],
        ], dtype=float)
        # Non-contiguous IDs, unequal group sizes and a singleton.
        result = aggregate_connectivity([graph, graph * 2], [10, 10, 20, 20, 30])
        expected = np.array([[-2, 2, 6], [2, 4, 10], [6, 10, 0]])
        np.testing.assert_allclose(result[0], expected)
        np.testing.assert_allclose(result[1], expected * 2)
        # The first group has 3 ROIs; its diagonal averages 3 distinct pairs.
        unequal = aggregate_connectivity([graph], [0, 0, 0, 1, 1])
        self.assertAlmostEqual(float(unequal[0, 0, 0]), -2 / 3, places=6)

    def test_both_model_sizes_support_training(self):
        for n_nodes in [17, 54]:
            with self.subTest(n_nodes=n_nodes):
                model = Pipeline(n_nodes, 4)
                logits, loss = model(
                    torch.randn(2, n_nodes, n_nodes),
                    torch.randn(2, 4), torch.tensor([0., 1.]),
                )
                self.assertEqual(tuple(logits.shape), (2,))
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                self.assertTrue(torch.isfinite(model.tok_emb_table.weight.grad).all())


if __name__ == '__main__':
    unittest.main()
