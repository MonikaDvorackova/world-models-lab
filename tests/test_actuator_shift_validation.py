import importlib.util
import unittest

if importlib.util.find_spec("mujoco"):
    from experiments.actuator_shift_validation import paired_effect
    from experiments.actuator_shift import experiment


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional MuJoCo dependency")
class ValidationTests(unittest.TestCase):
    def test_paired_context_bootstrap(self):
        p = dict(train_seeds=[1,2], contexts=3, baseline_mode="base", adaptive_mode="adapt",
                 bootstrap_seed=99, bootstrap_draws=100)
        rows = [dict(regime=r, seed=s, context=c, noise=.01, horizon=15, mode=m,
                     correct=int(m=="adapt"), regret=int(m=="base"))
                for r in ("a","b") for s in p["train_seeds"] for c in range(3)
                for m in ("base","adapt")]
        a = paired_effect(rows,p,["a","b"],.01,15)
        self.assertEqual(a["correct"]["ci95"],[1.,1.])
        self.assertEqual(a["regret"]["ci95"],[-1.,-1.])
        self.assertEqual(a["paired_cells"],12)
        self.assertEqual(a["independent_context_blocks"],3)
        with self.assertRaises(ValueError):
            paired_effect(rows[:-1],p,["a","b"],.01,15)

    def test_parameterized_grid(self):
        r = experiment(episodes=3, contexts=2, seeds=(110,), eval_seed=901,
                       regimes={"new": (.09,.31)}, noise_levels=(.025,))
        self.assertEqual({q["regime"] for q in r["rows"]},{"new"})
        self.assertEqual({q["noise"] for q in r["rows"]},{.025})
        with self.assertRaises(ValueError):
            experiment(regimes={"bad": (0,.1)})
