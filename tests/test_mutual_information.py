import numpy as np
from PyDMB.methods.mutual_information import calculate_mutual_information

def test_calculate_mutual_information():
    X = np.random.rand(100, 1)
    Y = np.random.rand(100, 1)
    mi = calculate_mutual_information(X, Y)
    assert mi >= 0, "Mutual information should be non-negative"