import numpy as np
from noisenet_revision.coherence import coherence_audit


def test_exact_pair_denominator_and_identical_waveforms():
    result = coherence_audit(np.ones((5, 9)), block_size=2)
    assert result["ordered_pairs"] == 20
    assert result["high_coherence_pairs"] == 20
    assert result["P_N_percent"] == 100


def test_orthogonal_and_scale_phase_invariance():
    bank = np.eye(5, dtype=complex)
    bank *= np.array([1, 3j, -5, 7, 2j])[:, None]
    result = coherence_audit(bank, block_size=1)
    assert result["P_N_percent"] == 0


def test_blocked_matrix_matches_independent_pair_loop():
    rng = np.random.default_rng(10)
    bank = rng.normal(size=(8, 11)) + 1j * rng.normal(size=(8, 11))
    values = []
    for i in range(len(bank)):
        for j in range(len(bank)):
            if i != j:
                values.append(abs(np.vdot(bank[i], bank[j])) ** 2 /
                              (np.vdot(bank[i], bank[i]).real * np.vdot(bank[j], bank[j]).real))
    result = coherence_audit(bank, threshold=0.1, block_size=3)
    assert result["high_coherence_pairs"] == int(np.sum(np.asarray(values) > 0.1))
    np.testing.assert_allclose(result["mean_squared_coherence"], np.mean(values), rtol=1e-14)
