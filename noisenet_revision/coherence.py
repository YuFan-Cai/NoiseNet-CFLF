"""Exact all-pairs P_N with bounded matrix memory; no random-pair approximation."""
import numpy as np


def coherence_audit(tx_bank, threshold=0.01, block_size=128):
    signals = np.asarray(tx_bank, dtype=np.complex128)
    if signals.ndim != 2 or len(signals) < 2 or signals.shape[1] < 1:
        raise ValueError("At least two nonempty waveforms are required")
    if not np.isfinite(signals).all() or not 0 <= threshold <= 1 or block_size < 1:
        raise ValueError("Invalid signals, threshold or block size")
    energies = np.sum(np.abs(signals) ** 2, axis=1)
    if np.any(energies <= 0):
        raise ValueError("Zero-energy waveform")
    normalized = signals / np.sqrt(energies[:, None])
    count, exceeded, total, maximum = len(signals), 0, 0.0, 0.0
    for start in range(0, count, block_size):
        stop = min(start + block_size, count)
        values = np.abs(normalized[start:stop] @ normalized.conj().T) ** 2
        values[np.arange(stop - start), np.arange(start, stop)] = 0
        exceeded += int(np.count_nonzero(values > threshold))
        total += float(values.sum())
        maximum = max(maximum, float(values.max()))
    denominator = count * (count - 1)
    return {"waveform_count": count, "ordered_pairs": denominator,
            "excluded_self_pairs": count, "squared_coherence_threshold": threshold,
            "high_coherence_pairs": exceeded,
            "P_N_fraction": exceeded / denominator,
            "P_N_percent": 100 * exceeded / denominator,
            "mean_squared_coherence": total / denominator,
            "maximum_squared_coherence": maximum,
            "sampled_pairs": False,
            "independent_training_runs": 1,
            "max_waveform_energy_ratio": float(energies.max() / energies.min())}
