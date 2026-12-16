"""Optional physics integration tests for reachable-state history estimates."""
import importlib.util
import unittest

if importlib.util.find_spec("mujoco"):
    import numpy as np
    from experiments.history_observer import (
        ACTIONS, HORIZONS, MODES, Simulator, advance_activation,
        episode, estimate, experiment, fit_models,
    )


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional MuJoCo dependency")
class HistoryObserverTests(unittest.TestCase):
    def test_command_dynamics_and_exact_restore(self):
        sim = Simulator()
        initial = np.array([-.1, .2, .3, -.2, .5, -.8])
        sim.reset(initial)
        np.testing.assert_array_equal(sim.state(), initial)
        action = np.array([-.8, .2])
        result = sim.rollout(initial, action, 5)
        np.testing.assert_array_equal(result, sim.rollout(initial, action, 5))
        np.testing.assert_allclose(result[0, 4:], advance_activation(initial[4:], action), atol=1e-12)

    def test_observer_does_not_read_activation_labels_at_inference(self):
        sim = Simulator()
        states, commands = episode(sim, np.random.default_rng(42), 16)
        _, _, observer = fit_models(sim, 100, episodes=4)
        original = estimate(observer, states[None], commands[None], 12, "observer")
        modified = states.copy()
        modified[:, 4:] = 12345
        np.testing.assert_array_equal(original,
            estimate(observer, modified[None], commands[None], 12, "observer"))
        self.assertEqual(original.shape, (1, 2))

    def test_evaluation_grid_and_regret(self):
        report = experiment(n_episodes=5, n_contexts=2, train_seeds=(100,))
        self.assertEqual(len(report["rows"]), 2 * len(MODES) * len(HORIZONS))
        self.assertEqual(len(report["estimates"]), 2 * len(MODES))
        self.assertTrue(all(r["regret"] >= 0 for r in report["rows"]))
        self.assertTrue(all(0 <= r["chosen_action"] < len(ACTIONS) for r in report["rows"]))
        self.assertTrue(all(0 <= r["clipped_step_fraction"] <= 1 for r in report["rows"]))
