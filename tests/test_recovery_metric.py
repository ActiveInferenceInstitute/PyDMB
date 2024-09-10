from PyDMB.methods.recovery_metric import recovery_metric

def test_recovery_metric():
    psi = 0.5
    R = recovery_metric(psi)
    assert 0 <= R <= 1, "Recovery metric should be between 0 and 1"