import importlib.util
import unittest

if importlib.util.find_spec("mujoco"):
    import numpy as np
    from experiments.history_observer import Simulator, DT, episode
    from experiments.label_free_actuator import InverseObserver, integrated_fit, gate, experiment, MODES, REGIMES, NOISE, HORIZONS


@unittest.skipUnless(importlib.util.find_spec("mujoco"),"optional MuJoCo dependency")
class LabelFreeTests(unittest.TestCase):
    def test_inverse_recovers_pre_activation_and_ignores_labels(self):
        states,u=episode(Simulator(),np.random.default_rng(42),30)
        observer=InverseObserver()
        estimate=observer.estimate(states[None])
        np.testing.assert_allclose(estimate[0],states[:-1,4:],atol=1e-12)
        states[:,4:]=999
        np.testing.assert_array_equal(estimate,observer.estimate(states[None]))

    def test_integrated_fit_recovers_exact_candidate(self):
        states,u=episode(Simulator(),np.random.default_rng(42),30)
        grid=np.exp(-DT/np.array([[.12,.2],[.06,.4]]))[:,None,:]
        d,w=integrated_fit(states[None,:-1,4:],u[None],grid)
        np.testing.assert_allclose(d,grid[0],atol=1e-12)
        np.testing.assert_allclose(w[0],states[-1,4:],atol=1e-12)

    def test_small_grid(self):
        r=experiment(episodes=3,contexts=2,seeds=(120,))
        self.assertEqual(len(r["rows"]),len(MODES)*len(REGIMES)*len(NOISE)*len(HORIZONS)*2)
        self.assertTrue(all(x["regret"]>=0 for x in r["rows"]))
        self.assertTrue(all(0<=x["gate_joint_fraction"]<=1 for x in r["rows"] if x["mode"]=="physics_gated"))
