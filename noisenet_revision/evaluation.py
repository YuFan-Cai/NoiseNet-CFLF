"""Publication-oriented outputs, preserving per-condition numerical data."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import scipy
import torch

from .config import Experiment
from .coherence import coherence_audit
from .metrics import evaluate_pair, diversity_metrics, robustness_metrics
from .models import make_model
from .physics import system_mask, constrain_pair, expected_focusing_error
from .training import write_json, device_for


EVALUATION_SCHEMA_VERSION = 1
_EVALUATION_ARTIFACTS = ("noise_by_level.csv", "pair_metrics.csv", "coherence_full.json")


def file_sha256(path):
    """Hash large waveform/checkpoint files without reading them into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evaluation_source_hashes():
    root = Path(__file__).parent
    names = ("evaluation.py", "metrics.py", "coherence.py", "physics.py",
             "models.py", "config.py", "training.py")
    return {name: file_sha256(root / name) for name in names}


def evaluation_provenance(run_dir, config, parameters):
    """Identify the exact evaluator, inputs and requested evaluation protocol."""
    files = ["config.json", "complete.json", "waveforms.npz"]
    if parameters["include_robustness"] and config.architecture != "direct":
        files.append("best.pt")
    record = {"schema_version": EVALUATION_SCHEMA_VERSION,
              "source_sha256": evaluation_source_hashes(),
              "input_sha256": {name: file_sha256(Path(run_dir) / name) for name in files},
              "parameters": parameters,
              "runtime": {"numpy": np.__version__, "scipy": scipy.__version__,
                          "torch": str(torch.__version__)}}
    canonical = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {**record, "fingerprint_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest()}


def _valid_cached_evaluation(run_dir, provenance):
    """Old, incomplete, mismatched or damaged caches are recomputed."""
    path = Path(run_dir) / "evaluation.json"
    if not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if result.get("evaluation_provenance") != provenance:
            return None
        artifacts = result.get("evaluation_artifacts_sha256", {})
        if set(artifacts) != set(_EVALUATION_ARTIFACTS):
            return None
        for name, expected in artifacts.items():
            artifact = Path(run_dir) / name
            if not artifact.is_file() or file_sha256(artifact) != expected:
                return None
        return result
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def write_csv(path, rows):
    if not rows:
        return
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def latent_robustness(run_dir, config):
    if config.architecture == "direct":
        return {"applicable": False, "reason": "Finite directly optimized bank has no random-input generator"}
    device = device_for(config)
    model = make_model(config).to(device)
    checkpoint = torch.load(Path(run_dir) / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    generator = torch.Generator(device=device).manual_seed(370000 + config.seed)
    latent = torch.randn(16, config.length, device=device, generator=generator)
    perturbation = torch.randn(16, config.length, device=device, generator=generator)
    mask = system_mask(config.length, config.fs_hz, config.stopbands_hz, device=device)
    results = []
    settings = [("additive", scale) for scale in [0, 0.01, 0.1, 0.5]] + \
               [("distribution_std", scale) for scale in [0.5, 2.0]]
    for kind, scale in settings:
        z = latent + scale * perturbation if kind == "additive" else latent * scale
        values, energies = [], []
        for chunk in z.split(config.batch_size):
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=config.amp and device.type == "cuda"):
                a, b = model(chunk)
            tx, rx = constrain_pair(a, b, mask, config.amplitude_limit, config.receive_bandlimited)
            values.extend(expected_focusing_error(tx, rx, config.noise_db,
                                                  config.amplitude_limit).mean(-1).cpu().tolist())
            energies.extend(tx.abs().square().sum(-1).cpu().tolist())
        results.append({"type": kind, "scale": scale, "inputs": len(values),
                        "mean_focusing_error": float(np.mean(values)),
                        "p95_focusing_error": float(np.quantile(values, 0.95)),
                        "min_energy": float(min(energies)), "max_energy": float(max(energies))})
    return {"applicable": True, "interpretation": "Waveform performance, not output identity, is tested", "results": results}


def evaluate_run(run_dir, representative_pairs=None, max_diversity_pairs=1000, include_robustness=True,
                 *, coherence_threshold=0.01, coherence_block_size=128, use_cache=True):
    """Evaluate completed exports, reusing only a matching, complete cache.

    P_N is audited on all distinct ordered transmit pairs, independently of
    the optional cap on cross-delay/interference pair evaluations.  The latter
    retain their original pair counts, sampled flag and descriptive zero-delay
    statistics; they must not be presented as the all-pairs audit.
    """
    run_dir = Path(run_dir)
    config = Experiment.load(run_dir / "config.json")
    if not (run_dir / "complete.json").exists():
        raise ValueError("Evaluate a completed run with best-checkpoint waveform exports")
    if representative_pairs is None:
        # A finite optimized bank can be evaluated in full. Random generator
        # inputs remain an explicitly sized sample of an unbounded distribution.
        representative_pairs = config.direct_bank_size if config.architecture == "direct" else 20
    for name, value in (("representative_pairs", representative_pairs),
                        ("max_diversity_pairs", max_diversity_pairs),
                        ("coherence_block_size", coherence_block_size)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not math.isfinite(coherence_threshold) or not 0 <= coherence_threshold <= 1:
        raise ValueError("coherence_threshold must be finite and within [0, 1]")
    parameters = {"representative_pairs": int(representative_pairs),
                  "max_diversity_pairs": int(max_diversity_pairs),
                  "include_robustness": bool(include_robustness),
                  "coherence_threshold": float(coherence_threshold),
                  "coherence_block_size": int(coherence_block_size)}
    provenance = evaluation_provenance(run_dir, config, parameters)
    if use_cache:
        cached = _valid_cached_evaluation(run_dir, provenance)
        if cached is not None:
            return cached
    with np.load(run_dir / "waveforms.npz", allow_pickle=False) as arrays:
        tx, rx = arrays["tx"], arrays["rx"]
        mask = arrays["mask"]
    count = min(representative_pairs, len(tx))
    doppler = np.linspace(-config.doppler_limit_hz, config.doppler_limit_hz,
                          config.evaluation_doppler_points)
    pairs = [evaluate_pair(tx[i], rx[i], config.fs_hz, config.amplitude_limit,
                            config.noise_db, config.evaluation_mc_trials, 470000 + config.seed,
                            doppler) for i in range(count)]
    stop_energy = np.sum(np.abs(np.fft.fft(tx, axis=-1))[:, mask == 0] ** 2, axis=-1)
    total_energy = np.sum(np.abs(np.fft.fft(tx, axis=-1)) ** 2, axis=-1)
    constraints = {"max_peak_ratio": float(np.max(np.abs(tx)) / config.amplitude_limit),
                   "max_stopband_energy_fraction": float(np.max(stop_energy / total_energy)),
                   "scope": "all exported outputs; finite precision tolerance, not a hardware certification"}
    if constraints["max_peak_ratio"] > 1 + 2e-5 or constraints["max_stopband_energy_fraction"] > 1e-10:
        raise ValueError("Exported waveform violates final amplitude or frequency constraint")
    noise_rows = []
    for j, level in enumerate(config.noise_db):
        row = {"reference_noise_db": level, "pairs": count}
        for key in ["effective_input_snr_db", "output_snr_db", "mismatch_loss_db", "analytic_focusing_error"]:
            values = np.array([p["noise"][j][key] for p in pairs], dtype=float)
            row[key + "_mean"] = float(values.mean())
            row[key + "_std_within_model"] = float(values.std(ddof=1)) if count > 1 else 0.0
        noise_rows.append(row)
    write_csv(run_dir / "noise_by_level.csv", noise_rows)
    pair_rows = [{"pair": i, **{key: p[key] for key in ["peak_ratio", "Pavg", "noise_free_focusing_error",
                                                     "mismatch_loss_db", "mainlobe_width_3db_s", "pslr_db", "islr_db"]}}
                 for i, p in enumerate(pairs)]
    write_csv(run_dir / "pair_metrics.csv", pair_rows)
    diversity = diversity_metrics(tx, rx, max_pairs=max_diversity_pairs, seed=570000 + config.seed) \
        if len(tx) > 1 else {"applicable": False, "reason": "Only one optimized pair"}
    coherence = coherence_audit(tx, threshold=coherence_threshold, block_size=coherence_block_size) \
        if len(tx) > 1 else {"applicable": False, "reason": "Only one optimized pair"}
    write_json(run_dir / "coherence_full.json", coherence)
    result = {"run": config.name, "seed": config.seed, "config": config.dict(),
              "representative_pairs": count, "exported_pairs": len(tx),
              "independent_training_runs": 1,
              "constraint_audit": constraints, "pairs": pairs, "noise_by_level": noise_rows,
              "diversity": diversity,
              "coherence_audit": coherence,
              "diversity_scope": {"primary_P_N": "coherence_audit: all distinct ordered pairs",
                                  "cross_delay_and_receiver_statistics": "diversity: its own evaluated_pairs and sampled flag",
                                  "diversity_zero_delay_fraction": "descriptive statistic on that same possibly sampled pair set"},
              "aggregate_focusing_error": float(np.mean([r["analytic_focusing_error_mean"] for r in noise_rows]))}
    if include_robustness:
        result["system_robustness"] = robustness_metrics(tx[0], rx[0], config.fs_hz,
                                                         amplitude_limit=config.amplitude_limit,
                                                         reference_noise_db=config.noise_db)
        result["latent_robustness"] = latent_robustness(run_dir, config)
    # Do not label a result with inputs or source files that changed while the
    # evaluation was running.  The old evaluation.json remains invalid for a
    # future cache check and the caller can rerun once the inputs are stable.
    if evaluation_provenance(run_dir, config, parameters) != provenance:
        raise RuntimeError("Evaluation inputs or source files changed during evaluation; rerun with stable inputs")
    result["evaluation_provenance"] = provenance
    result["evaluation_artifacts_sha256"] = {
        name: file_sha256(run_dir / name) for name in _EVALUATION_ARTIFACTS
    }
    write_json(run_dir / "evaluation.json", result)
    return result
