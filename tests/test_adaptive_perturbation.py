import numpy as np
from PyDMB.methods.adaptive_perturbation import adaptive_perturbation

def test_adaptive_perturbation():
    X = np.random.rand(100, 5)
    F = lambda x: np.sum(x**2)
    K = np.eye(5)
    alpha = 0.01
    R = 0.5
    u, K_new = adaptive_perturbation(X, F, K, alpha, R)
    assert u.shape == X.shape, "Perturbation vector should match the shape of the input"