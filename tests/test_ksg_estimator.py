import numpy as np
from PyDMB.methods.ksg_estimator import ksg_estimator

def test_ksg_estimator():
    X = np.random.rand(100, 1)
    Y = np.random.rand(100, 1)
    mi = ksg_estimator(X, Y)
    assert mi >= 0, "Mutual information should be non-negative"