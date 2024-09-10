import numpy as np
from PyDMB.methods.dysfunction_index import dysfunction_index

def test_dysfunction_index():
    X = np.random.rand(100, 5)
    S = np.random.rand(100, 5)
    B = np.random.rand(100, 5)
    threshold = 0.5
    psi = dysfunction_index(X, S, B, threshold)
    assert psi >= 0, "Dysfunction index should be non-negative"