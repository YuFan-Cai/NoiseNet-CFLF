"""Evaluate constrained waveform–receiver pairs on the refined delay grid.

Pass an NPZ with tx/rx (or x/g) arrays of shape (J, N) or (B, J, N).
The evaluator uses the supplied amplitudes and receivers unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noisenet_revision import refined_metrics as fine


def load_pairs(path):
    with np.load(path, allow_pickle=False) as data:
        txkey = "tx" if "tx" in data else "x"
        rxkey = "rx" if "rx" in data else "g"
        if txkey not in data or rxkey not in data:
            raise ValueError("NPZ must contain tx/rx or x/g.")
        tx = np.asarray(data[txkey], dtype=np.complex128)
        rx = np.asarray(data[rxkey], dtype=np.complex128)
        metadata = {key: float(np.asarray(data[key]).item()) for key in
                    ("fs_hz", "amplitude_limit") if key in data}
    if tx.ndim == 1:
        tx, rx = tx[None, :], rx[None, :]
    if tx.shape != rx.shape or tx.ndim not in (2, 3) or min(tx.shape) < 1:
        raise ValueError("Equal nonempty (J,N) or (B,J,N) tx/rx arrays required.")
    if not np.isfinite(tx).all() or not np.isfinite(rx).all():
        raise ValueError("Waveforms and receivers must be finite.")
    own = np.sum(tx * rx.conj(), axis=-1)
    if np.any(np.abs(own) == 0):
        raise ValueError("Each associated pair needs a nonzero target response.")
    return tx, rx, metadata


def maximum_group(matrix, threshold_db=-13.26):
    """Find the largest group passing the threshold in both directions (Eq. (14))."""
    matrix = np.asarray(matrix, dtype=float)
    count = len(matrix)
    if matrix.shape != (count, count) or not np.isfinite(matrix).all():
        raise ValueError("A finite square directed-power matrix is required.")
    if not 2 <= count <= 20:
        raise ValueError("Exact subset search supports 2–20 candidates.")
    adjacency = np.maximum(matrix, matrix.T) < 10. ** (threshold_db / 10.)
    np.fill_diagonal(adjacency, False)
    for size in range(count, 1, -1):
        for indices in combinations(range(count), size):
            if all(adjacency[i, j] for i, j in combinations(indices, 2)):
                return {"maximum_group_size": size, "group_percent": 100. * size / count,
                        "selected_indices": list(indices)}
    # An isolated singleton does not demonstrate mutual separation.
    return {"maximum_group_size": 1, "group_percent": 0., "selected_indices": [0]}


def directed_cross_peaks(tx, rx, q=32):
    """Entry [i, j] is the peak from waveform j relative to receiver i's target power."""
    count, length = tx.shape
    result = np.empty((count, count), dtype=float)
    guard = fine.guard_length(length)
    width = (length - 1) * q
    for i in range(count):
        reference = np.vdot(rx[i], tx[i])
        for j in range(count):
            response = fine.fine_response(tx[j], rx[i], q=q, m=guard, reference=reference)
            interval = np.concatenate((response[-width:], response[:width + 1]))
            result[i, j] = np.max(np.abs(interval) ** 2)
    return result


def compatible_groups(tx, rx, *, policy, q=32, candidates=10, batches=5,
                      threshold_db=-13.26):
    if policy == "none":
        return None
    if policy == "fixed":
        return {"policy": policy, "display": "×", "mean_group_percent": None,
                "reason": "Fixed-waveform classification supplied by the caller."}
    expected_batches = 1 if policy == "repeated" else batches
    length = tx.shape[-1]
    if tx.ndim == 2:
        if len(tx) != expected_batches * candidates:
            raise ValueError(f"{policy} Q{candidates} requires exactly "
                             f"{expected_batches*candidates} prescribed pairs; no candidate selection is performed.")
        tx = tx.reshape(expected_batches, candidates, length)
        rx = rx.reshape(expected_batches, candidates, length)
    elif tx.shape[:2] != (expected_batches, candidates):
        raise ValueError("Candidate bank shape differs from the declared batches/candidates.")
    details = []
    for x, g in zip(tx, rx):
        matrix = directed_cross_peaks(x, g, q=q)
        details.append({**maximum_group(matrix, threshold_db),
                        "directed_peak_power_ratios": matrix.tolist()})
    ratios = np.asarray([row["group_percent"] for row in details])
    return {"policy": policy, "metric": f"Q{candidates}", "candidates_per_batch": candidates,
            "batch_count": expected_batches, "threshold_db": threshold_db,
            "comparison": "strictly less than, in both directions",
            "delay_interval_samples": [-(length - 1), length - 1],
            "mean_group_percent": float(ratios.mean()),
            "std_group_percentage_points": float(ratios.std(ddof=1)) if len(ratios) > 1 else None,
            "batches": details,
            "interpretation": "Largest mutually compatible subset fraction in the prescribed bank; not a detection probability."}


def target_doppler(tx, rx, fs_hz, frequencies):
    """Average linear power ratios across pairs before taking the worst loss (Eq. (13))."""
    phase = np.exp(2j * np.pi * frequencies[:, None] * np.arange(tx.shape[-1])[None, :] / fs_hz)
    own = np.sum(tx * rx.conj(), axis=-1)
    ratios = np.abs((tx * rx.conj()) @ phase.T / own[:, None]) ** 2
    mean_ratio = ratios.mean(axis=0)
    minimum = float(mean_ratio.min())
    return {"frequencies_hz": frequencies.tolist(), "mean_target_power_ratio": mean_ratio.tolist(),
            "target_delay_loss_db": float(-10 * np.log10(minimum)) if minimum > 0 else None,
            "population_count": len(tx),
            "aggregation": "Mean linear true-delay power ratio over all supplied pairs, then worst-frequency dB loss; fixed zero-Doppler reference."}


def evaluate(tx, rx, fs_hz, amplitude_limit, *, q=32, q10_policy="none", candidates=10,
             batches=5, threshold_db=-13.26, doppler=False, doppler_limit_hz=5300.,
             doppler_points=401, doppler_shape_count=0):
    if q < 1 or fs_hz <= 0 or amplitude_limit <= 0 or not np.isfinite([fs_hz, amplitude_limit]).all():
        raise ValueError("Positive finite sampling rate, amplitude limit and grid factor required.")
    original_shape = list(tx.shape)
    bank_x, bank_g = tx.reshape(-1, tx.shape[-1]), rx.reshape(-1, rx.shape[-1])
    pair_results = [fine.evaluate_pair(x, g, fs_hz, amplitude_limit, q=q)
                    for x, g in zip(bank_x, bank_g)]
    noise = np.asarray([row["noise_by_level_raw_sum"] for row in pair_results])
    avg_by_noise = noise.mean(axis=0)
    pslr = np.asarray([row["pslr_linear"] for row in pair_results])
    result = {"grid_factor": q, "input_shape": original_shape,
              "fs_hz": fs_hz, "amplitude_limit_for_noise_reference": amplitude_limit,
              "population_count": len(bank_x), "length": bank_x.shape[-1],
              "fft_guard_length": fine.guard_length(bank_x.shape[-1]),
              "noise_reference_db": list(range(31)),
              "omega_q_by_noise_level_mean": avg_by_noise.tolist(),
              "omega_q_low_noise_mean_rho16_30": float(noise[:, 16:31].mean()),
              "omega_q_high_noise_mean_rho0_15": float(noise[:, :16].mean()),
              "omega_q_31level_mean": float(noise.mean()),
              "zero_doppler_pslr_worst_output_db": fine.db10(float(pslr.max())),
              "zero_doppler_pslr_db_mean_linear": fine.db10(float(pslr.mean())),
              "width_3db_ns_mean": float(np.mean([row["mainlobe_width_ns"] for row in pair_results])),
              "mismatch_loss_db_mean": float(np.mean([row["mismatch_loss_db"] for row in pair_results])),
              "output_snr_db_at_rho0_mean": float(np.mean([row["output_snr_db_at_rho0"] for row in pair_results])),
              "observed_tx_peak": float(np.abs(bank_x).max()),
              "receive_energy_range": [float(np.sum(abs(bank_g)**2, axis=-1).min()),
                                       float(np.sum(abs(bank_g)**2, axis=-1).max())],
              "definition": "Raw power-delta error sum on the q-times refined grid, including the exact expectation of the original N-sample proper complex Gaussian receive noise. No division by q and no independent qN-sample noise.",
              "input_processing": "No rescaling, spectral projection, equalization, receiver refit or candidate reselection."}
    result["compatibility"] = compatible_groups(tx, rx, policy=q10_policy, q=q,
                                                candidates=candidates, batches=batches,
                                                threshold_db=threshold_db)
    if doppler:
        if doppler_points < 3 or doppler_points % 2 != 1 or doppler_limit_hz <= 0:
            raise ValueError("Use an odd number of at least three Doppler points and a positive limit.")
        frequencies = np.linspace(-doppler_limit_hz, doppler_limit_hz, doppler_points)
        values = target_doppler(bank_x, bank_g, fs_hz, frequencies)
        if doppler_shape_count < 0:
            raise ValueError("Doppler shape count cannot be negative.")
        count = min(doppler_shape_count, len(bank_x))
        if count:
            maxima = []
            for freq in frequencies:
                phase = np.exp(2j * np.pi * freq * np.arange(bank_x.shape[-1]) / fs_hz)
                ratios = []
                for x, g in zip(bank_x[:count], bank_g[:count]):
                    response = fine.fine_response(x * phase, g, q=q, reference=np.vdot(g, x))
                    ratios.append(fine.shape_metrics(abs(response)**2, q, fs_hz)["pslr_linear"])
                maxima.append(float(max(ratios)))
            values.update(full_delay_input_indices=list(range(count)),
                          worst_output_pslr_power_by_frequency=maxima,
                          pslr_max_db=fine.db10(max(maxima)),
                          pslr_aggregation="Maximum over all specified frequencies and the prescribed first inputs; local-minimum mainlobe boundaries.")
        else:
            values["full_delay_pslr_evaluated"] = False
        result["doppler"] = values
    else:
        result["doppler"] = None
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fs-hz", type=float, help="Overrides NPZ metadata; otherwise 245.6 MHz.")
    parser.add_argument("--amplitude-limit", type=float, help="Noise reference A; overrides metadata, otherwise 2000.")
    parser.add_argument("--q", type=int, default=32)
    parser.add_argument("--q10-policy", choices=["none", "fixed", "repeated", "multi"], default="none")
    parser.add_argument("--candidates", type=int, default=10)
    parser.add_argument("--batches", type=int, default=5)
    parser.add_argument("--threshold-db", type=float, default=-13.26)
    parser.add_argument("--doppler", action="store_true", help="Evaluate true-delay power loss.")
    parser.add_argument("--doppler-limit-hz", type=float, default=5300.)
    parser.add_argument("--doppler-points", type=int, default=401)
    parser.add_argument("--doppler-shape-count", type=int, default=0,
                        help="First inputs for full-delay PSLR; paper uses 32. Can be slow on CPU.")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("Input and output must be different files.")
    if args.batches < 1 or not 2 <= args.candidates <= 20 or not np.isfinite(args.threshold_db):
        parser.error("Positive batch count, 2–20 candidates and finite threshold required.")
    if args.doppler_shape_count and not args.doppler:
        parser.error("--doppler-shape-count requires --doppler.")
    tx, rx, metadata = load_pairs(args.input)
    fs = args.fs_hz if args.fs_hz is not None else metadata.get("fs_hz", 245.6e6)
    amplitude = args.amplitude_limit if args.amplitude_limit is not None else metadata.get("amplitude_limit", 2000.)
    result = evaluate(tx, rx, fs, amplitude, q=args.q, q10_policy=args.q10_policy,
                      candidates=args.candidates, batches=args.batches, threshold_db=args.threshold_db,
                      doppler=args.doppler, doppler_limit_hz=args.doppler_limit_hz,
                      doppler_points=args.doppler_points, doppler_shape_count=args.doppler_shape_count)
    result["input_file"] = args.input.name
    result["input_sha256"] = hashlib.sha256(args.input.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "q": args.q,
                      "omega_q_31level_mean": result["omega_q_31level_mean"],
                      "population_count": result["population_count"]}))


if __name__ == "__main__":
    main()
