"""Tests for actuator shift identification and paired evaluation."""
import importlib.util
import unittest

if importlib.util.find_spec("mujoco"):
    import numpy as np
    from experiments.actuator_shift import (
        ShiftSimulator, identify_decay, trajectory_fit, estimate, fit, experiment, MODES, REGIMES,
    )
    from experiments.history_observer import DT, TAU, HORIZONS, episode


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional MuJoCo dependency")
class ActuatorShiftTests(unittest.TestCase):
    def test_exact_identification_with_simulator_labels(self):
        tau = np.array([.06, .4])
        states, commands = episode(ShiftSimulator(tau), np.random.default_rng(42), 40)
        decay = identify_decay(states[None, :-1, 4:], commands[None])
        np.testing.assert_allclose(decay[0], np.exp(-DT/tau), atol=1e-12)

    def test_trajectory_fit_recovers_exact_candidate(self):
        tau = np.array([.06, .4])
        states, commands = episode(ShiftSimulator(tau), np.random.default_rng(42), 40)
        candidates = np.exp(-DT/np.array([[.12,.2],[.06,.4],[.3,.1]]))[:,None,:]
        decay, w = trajectory_fit(states[None,:-1,4:], commands[None], candidates)
        np.testing.assert_allclose(decay[0], np.exp(-DT/tau), atol=1e-12)
        np.testing.assert_allclose(w[0], states[-1,4:], atol=1e-12)

    def test_no_excitation_falls_back_to_nominal(self):
        w = np.zeros((2, 24, 2))
        np.testing.assert_allclose(identify_decay(w, w), np.tile(np.exp(-DT/TAU), (2,1)))

    def test_estimation_does_not_consume_hidden_labels(self):
        _, _, observer = fit(100, 4)
        states, commands = episode(ShiftSimulator([.06, .4]), np.random.default_rng(5), 24)
        a = estimate(observer, states[None], commands[None])
        states[:, 4:] = 999
        b = estimate(observer, states[None], commands[None])
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x,y)

    def test_grid_and_reference_invariance(self):
        report = experiment(episodes=4, contexts=2, seeds=(100,))
        rows = report["rows"]
        self.assertEqual(len(rows), len(REGIMES)*2*len(MODES)*len(HORIZONS)*2)
        self.assertTrue(all(r["regret"] >= 0 and 0 <= r["clipped_fraction"] <= 1 for r in rows))
        oracle = [r for r in rows if r["mode"] == "oracle"]
        self.assertTrue(all(r["activation_rmse"] == 0 for r in oracle))
        for r in oracle:
            np.testing.assert_allclose([r["tau1"],r["tau2"]], REGIMES[r["regime"]])
        for mode in ("state_only", "command_nominal", "oracle"):
            clean = [r for r in rows if r["mode"] == mode and r["noise"] == 0]
            noisy = [r for r in rows if r["mode"] == mode and r["noise"] == .01]
            for a,b in zip(clean,noisy):
                self.assertEqual({k:v for k,v in a.items() if k != "noise"},
                                 {k:v for k,v in b.items() if k != "noise"})
