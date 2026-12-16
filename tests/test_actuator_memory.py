"""Optional physics integration tests; skipped when MuJoCo is not installed."""
import importlib.util
import unittest

if importlib.util.find_spec("mujoco"):
    import numpy as np
    from experiments.actuator_memory import Simulator, experiment


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional MuJoCo dependency")
class ActuatorMemoryTests(unittest.TestCase):
    def test_intervention_and_exact_restore(self):
        sim = Simulator()
        low, high = [0.0, 0.0, -0.8], [0.0, 0.0, 0.8]
        sim.reset(low)
        np.testing.assert_array_equal(sim.state(), low)
        a = sim.rollout(low, [0.0] * 5)
        b = sim.rollout(high, [0.0] * 5)
        np.testing.assert_array_equal(a, sim.rollout(low, [0.0] * 5))
        self.assertGreater(abs(a[-1, 1] - b[-1, 1]), 1e-3)

    def test_small_grid_and_nonnegative_regret(self):
        r = experiment(n_train=50, n_contexts=3, train_seeds=(100,))
        self.assertEqual(len(r["rows"]), 3 * 2 * 4 * 2)
        self.assertEqual(len(r["mechanism"]), 3 * 4)
        self.assertTrue(all(x["regret"] >= 0 for x in r["rows"]))
        self.assertEqual(r, experiment(n_train=50, n_contexts=3, train_seeds=(100,)))
