import numpy as np
import pytest

pytest.importorskip("mujoco")
from experiments import selective_adaptation as sa


def test_proxy_only_depends_on_commands():
    u = np.ones((3, 10, 2))
    w = sa.command_proxy(u)
    assert w.shape == (3, 11, 2)
    np.testing.assert_allclose(w[:, -1], np.broadcast_to(1-sa.NOMINAL**10, (3,2)))


def test_training_rejects_privileged_columns():
    with pytest.raises(ValueError, match="observed"):
        sa.fit_observed(np.zeros((2, 4, 6)), np.zeros((2, 3, 2)), 1, burn=1)


def test_gate_threshold_boundary():
    np.testing.assert_array_equal(sa.choose_adaptation([-1, 0, .25, .2501], .25),
                                  [False, False, False, True])
    np.testing.assert_array_equal(sa.choose_adaptation([-.1, 0, .1], -.2),
                                  [False, False, True])


def test_observations_do_not_use_hidden_activation_and_noise_current():
    hist = np.zeros((3, 41, 6))
    original = sa.noisy_observations(hist, .015, 1)
    hist[..., 4:] = 999
    np.testing.assert_array_equal(sa.noisy_observations(hist, .015, 1), original)
    assert np.any(original[:, -1, 2:4] != 0)


def test_paired_blocks():
    rows = [dict(context=i, horizon=15, mode=m, correct=int(m=="a"))
            for i in range(4) for m in ("a","b") for _ in range(3)]
    result = sa.paired_effect(rows, 4, "a", "b", reps=100)
    assert result["effect"] == 1
    assert result["conditional_interval"] == [1, 1]


def test_gate_history_rejects_privileged_columns():
    with pytest.raises(ValueError, match="q/v"):
        sa.fit_history(None, np.zeros((2, 41, 6)), np.zeros((2, 40, 2)))
