import numpy as np

from modelre import stats


def test_auc_basic():
    assert stats.auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]) == 1.0
    assert stats.auc([1, 1, 1, 1], [0, 1, 0, 1]) == 0.5


def test_paired_diff_rule():
    rng = np.random.default_rng(0)
    a = rng.normal(size=200)
    assert stats.paired_diff(a, a + 0.5)["lo"] > 0
    assert stats.paired_diff(a, a + rng.normal(scale=0.01, size=200))["lo"] < 0


def test_cluster_bootstrap_wider():
    rng = np.random.default_rng(1)
    g = np.repeat(np.arange(20), 10)
    x = np.repeat(rng.normal(size=20), 10) + rng.normal(scale=0.1, size=200)
    w_row = stats.bootstrap_mean(x)["hi"] - stats.bootstrap_mean(x)["lo"]
    w_cl = stats.bootstrap_mean(x, g)["hi"] - stats.bootstrap_mean(x, g)["lo"]
    assert w_cl > 2 * w_row


def test_mcnemar():
    a = np.array([1] * 10 + [0] * 10)
    b = np.array([1] * 10 + [1] * 10)
    assert stats.mcnemar_exact(a, b)["p_value"] < 0.01
    assert stats.mcnemar_exact(a, a)["p_value"] == 1.0


def test_holm():
    adj = stats.holm([0.01, 0.04, 0.03])
    assert adj[0] == 0.03 and max(adj) <= 1
