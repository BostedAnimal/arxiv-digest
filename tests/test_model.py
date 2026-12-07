import numpy as np

from arxiv_digest.rank.model import BayesLinear


def test_sequential_updates_equal_batch_fit():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 6))
    y = np.sign(rng.normal(size=30))
    seq = BayesLinear(6, prior_var=0.5, noise_var=1.0)
    for x, t in zip(X, y):
        seq.update(x, t)
    batch = BayesLinear.fit(X, y, prior_var=0.5, noise_var=1.0)
    assert np.allclose(seq.mean, batch.mean)
    assert np.allclose(seq.cov, batch.cov)
    assert seq.n == batch.n == 30


def test_closed_form_matches_textbook_posterior():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(20, 4))
    y = rng.normal(size=20)
    m = BayesLinear.fit(X, y, prior_var=2.0, noise_var=0.5)
    cov = np.linalg.inv(np.eye(4) / 2.0 + X.T @ X / 0.5)
    mu = cov @ X.T @ y / 0.5
    assert np.allclose(m.cov, cov) and np.allclose(m.mean, mu)


def test_downdate_undoes_update():
    m = BayesLinear(3, 1.0, 1.0)
    m.update(np.array([1.0, 2.0, 0.5]), 1)
    before_mu, before_cov = m.mean.copy(), m.cov.copy()
    m.update(np.array([0.3, -1.0, 2.0]), -1)
    m.downdate(np.array([0.3, -1.0, 2.0]), -1)
    assert np.allclose(m.mean, before_mu) and np.allclose(m.cov, before_cov)


def test_learns_true_direction_and_uncertainty_shrinks():
    rng = np.random.default_rng(2)
    w_true = rng.normal(size=8)
    m = BayesLinear(8, prior_var=1.0, noise_var=1.0)
    trace0 = np.trace(m.cov)
    X = rng.normal(size=(400, 8))
    for x in X:
        m.update(x, float(np.sign(x @ w_true)))
    cos = m.mean @ w_true / (np.linalg.norm(m.mean) * np.linalg.norm(w_true))
    assert cos > 0.9
    assert np.trace(m.cov) < trace0 / 20


def test_thompson_samples_follow_posterior():
    m = BayesLinear.fit(np.eye(2), np.array([1.0, -1.0]), prior_var=1.0, noise_var=1.0)
    draws = np.array([m.sample(np.random.default_rng(i)) for i in range(4000)])
    assert np.allclose(draws.mean(axis=0), m.mean, atol=0.05)
    assert np.allclose(np.cov(draws.T), m.cov, atol=0.05)
