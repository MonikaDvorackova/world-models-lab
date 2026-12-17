import unittest
import numpy as np
from experiments.neural_rollout import dataset, Neural, features, run, REGIMES, HORIZONS

class NeuralTests(unittest.TestCase):
    def test_future_action_causality(self):
        h,c,u,y=dataset(42,4,.15)
        x=features(h,c,True)
        m=Neural(x.shape[1],5)
        p,_=m.forward(x,u)
        u[:,5:]=0
        q,_=m.forward(x,u)
        np.testing.assert_array_equal(p[:,:5],q[:,:5])

    def test_train_changes_parameters_and_reduces_loss(self):
        h,c,u,y=dataset(42,32,.15)
        x=features(h,c,True); y=y-c[:,None]
        m=Neural(x.shape[1],5)
        before=np.mean((m.forward(x,u)[0]-y)**2)
        m.train(x,u,y,epochs=20,seed=1)
        self.assertLess(np.mean((m.forward(x,u)[0]-y)**2),before)

    def test_small_grid_reproducible(self):
        a=run(n_train=24,n_test=4,epochs=2,seeds=(51,))
        b=run(n_train=24,n_test=4,epochs=2,seeds=(51,))
        self.assertEqual(a,b)
        self.assertEqual(len(a["rows"]),4*len(REGIMES)*len(HORIZONS)*4)
