"""CPU-only evaluation exports from small synthetic completed direct runs."""

import csv
import json
import sys

import numpy as np
import pytest

from noisenet_revision.config import Experiment
from noisenet_revision import evaluation as evaluation_module
from noisenet_revision.evaluation import evaluate_run


def _completed_run(tmp_path, *, amplitude_scale=1.0, stopband_violation=False):
    config = Experiment(name="synthetic_direct", length=3, fs_hz=3.0,
                        amplitude_limit=1.0, architecture="direct", device="cpu",
                        direct_bank_size=2, noise_db=[0, 10],
                        doppler_limit_hz=0.2, evaluation_doppler_points=3,
                        evaluation_mc_trials=0)
    tx = np.array([[1, 0, 0], [0, 1, 0]], complex) * amplitude_scale
    # First pair has a stronger peak at the support boundary, making its
    # half-power width undefined. Second pair has exactly zero sidelobes.
    rx = np.array([[0.1, 0, 1], [0, 1, 0]], complex)
    mask = np.ones(3)
    if stopband_violation:
        config.stopbands_hz = [[0.5, 1.5]]
        mask[1:] = 0
    (tmp_path / "config.json").write_text(json.dumps(config.dict()), encoding="utf-8")
    (tmp_path / "complete.json").write_text("{}", encoding="utf-8")
    np.savez(tmp_path / "waveforms.npz", tx=tx, rx=rx, mask=mask)
    return tx, rx


def _reject_nonfinite_json(value):
    raise AssertionError(f"Nonstandard JSON numeric value: {value}")


def test_evaluation_json_csv_and_constraint_audit_end_to_end(tmp_path):
    _completed_run(tmp_path)
    result = evaluate_run(tmp_path, representative_pairs=20,
                          max_diversity_pairs=10, include_robustness=False)
    assert result["representative_pairs"] == 2
    assert result["exported_pairs"] == 2
    assert result["independent_training_runs"] == 1
    assert result["constraint_audit"]["max_peak_ratio"] == pytest.approx(1)
    assert result["constraint_audit"]["max_stopband_energy_fraction"] == 0
    assert result["diversity"]["evaluated_pairs"] == 2
    assert result["coherence_audit"]["ordered_pairs"] == 2
    assert result["coherence_audit"]["sampled_pairs"] is False
    assert result["evaluation_provenance"]["parameters"]["include_robustness"] is False
    assert "best.pt" not in result["evaluation_provenance"]["input_sha256"]
    assert {"evaluation.py", "metrics.py", "coherence.py", "physics.py", "models.py"} <= set(
        result["evaluation_provenance"]["source_sha256"])
    assert "system_robustness" not in result
    assert "latent_robustness" not in result
    # No model checkpoint exists: evaluation must use the exported direct bank.
    assert not (tmp_path / "best.pt").exists()

    saved = json.loads((tmp_path / "evaluation.json").read_text(encoding="utf-8"),
                       parse_constant=_reject_nonfinite_json)
    assert saved["pairs"][0]["mainlobe_width_3db_s"] is None
    assert saved["pairs"][1]["pslr_db"] is None
    assert saved["pairs"][1]["islr_db"] is None
    assert saved["pairs"][1]["pslr_linear"] == 0
    assert len(saved["pairs"][0]["doppler"]) == 3

    with (tmp_path / "noise_by_level.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [float(r["reference_noise_db"]) for r in rows] == [0, 10]
    assert [int(r["pairs"]) for r in rows] == [2, 2]
    for j, row in enumerate(rows):
        mean = np.mean([p["noise"][j]["analytic_focusing_error"] for p in saved["pairs"]])
        assert float(row["analytic_focusing_error_mean"]) == pytest.approx(mean)
        assert np.isfinite(float(row["output_snr_db_mean"]))
    assert saved["aggregate_focusing_error"] == pytest.approx(
        np.mean([float(r["analytic_focusing_error_mean"]) for r in rows]))

    with (tmp_path / "pair_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        pair_rows = list(csv.DictReader(stream))
    assert pair_rows[0]["mainlobe_width_3db_s"] == ""
    assert pair_rows[1]["pslr_db"] == ""
    assert pair_rows[1]["islr_db"] == ""
    assert float(pair_rows[1]["Pavg"]) == pytest.approx(1 / 3)


@pytest.mark.parametrize("violation", ["amplitude", "stopband"])
def test_evaluation_rejects_final_constraint_violation(tmp_path, violation):
    _completed_run(tmp_path, amplitude_scale=2.0 if violation == "amplitude" else 1.0,
                   stopband_violation=violation == "stopband")
    with pytest.raises(ValueError, match="violates final amplitude or frequency constraint"):
        evaluate_run(tmp_path, include_robustness=False)
    assert not (tmp_path / "evaluation.json").exists()


def test_evaluation_requires_completed_run(tmp_path):
    _completed_run(tmp_path)
    (tmp_path / "complete.json").unlink()
    with pytest.raises(ValueError, match="completed run"):
        evaluate_run(tmp_path, include_robustness=False)


def test_default_evaluation_covers_direct_bank_larger_than_twenty(tmp_path):
    tx, rx = _completed_run(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text(encoding="utf-8"))
    config["direct_bank_size"] = 26
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    np.savez(tmp_path / "waveforms.npz", tx=np.tile(tx, (13, 1)),
             rx=np.tile(rx, (13, 1)), mask=np.ones(3))
    result = evaluate_run(tmp_path, include_robustness=False)
    assert result["representative_pairs"] == 26
    assert result["exported_pairs"] == 26
    assert result["coherence_audit"]["ordered_pairs"] == 26 * 25
    limited = evaluate_run(tmp_path, representative_pairs=1, include_robustness=False)
    assert limited["representative_pairs"] == 1


def test_full_pair_pn_is_separate_from_capped_cross_delay_statistics(tmp_path):
    _completed_run(tmp_path)
    # Two identical transmit vectors and one orthogonal vector give exactly
    # two high-coherence ordered pairs out of six, regardless of pair sampling.
    tx = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0]], complex)
    np.savez(tmp_path / "waveforms.npz", tx=tx, rx=tx, mask=np.ones(3))
    result = evaluate_run(tmp_path, representative_pairs=1, max_diversity_pairs=1,
                          include_robustness=False, coherence_block_size=1)
    assert result["coherence_audit"]["ordered_pairs"] == 6
    assert result["coherence_audit"]["high_coherence_pairs"] == 2
    assert result["coherence_audit"]["P_N_fraction"] == pytest.approx(1 / 3)
    assert result["coherence_audit"]["sampled_pairs"] is False
    assert result["diversity"]["evaluated_pairs"] == 1
    assert result["diversity"]["sampled"] is True
    # Preserve the sampled quantity's original meaning and count; do not
    # overwrite it with a full-pair fraction while leaving sampled metadata.
    assert result["diversity"]["zero_delay_exceedance_fraction"] in (0.0, 1.0)
    saved_full = json.loads((tmp_path / "coherence_full.json").read_text())
    assert saved_full == result["coherence_audit"]


def test_matching_cache_avoids_metric_recomputation_and_unneeded_checkpoint(tmp_path, monkeypatch):
    _completed_run(tmp_path)
    first = evaluate_run(tmp_path, include_robustness=False)
    (tmp_path / "best.pt").write_bytes(b"unused by exported-bank evaluation")

    def unexpected(*args, **kwargs):
        raise AssertionError("A matching complete cache should avoid metric recomputation")

    monkeypatch.setattr(evaluation_module, "evaluate_pair", unexpected)
    second = evaluate_run(tmp_path, include_robustness=False)
    assert second["evaluation_provenance"] == first["evaluation_provenance"]
    assert second["aggregate_focusing_error"] == first["aggregate_focusing_error"]


@pytest.mark.parametrize("change", ["waveforms", "config", "source", "parameters", "artifact", "legacy_cache"])
def test_evaluation_cache_invalidates_when_evidence_or_protocol_changes(tmp_path, monkeypatch, change):
    _completed_run(tmp_path)
    first = evaluate_run(tmp_path, include_robustness=False)
    original_evaluate_pair = evaluation_module.evaluate_pair
    calls = []

    def observed(*args, **kwargs):
        calls.append(1)
        return original_evaluate_pair(*args, **kwargs)

    monkeypatch.setattr(evaluation_module, "evaluate_pair", observed)
    kwargs = {"include_robustness": False}
    if change == "waveforms":
        with np.load(tmp_path / "waveforms.npz") as data:
            tx, rx, mask = data["tx"].copy(), data["rx"], data["mask"]
        tx[1] *= 0.5
        np.savez(tmp_path / "waveforms.npz", tx=tx, rx=rx, mask=mask)
    elif change == "config":
        data = json.loads((tmp_path / "config.json").read_text())
        data["noise_db"] = [0, 5, 10]
        (tmp_path / "config.json").write_text(json.dumps(data))
    elif change == "source":
        hashes = evaluation_module.evaluation_source_hashes()
        hashes["coherence.py"] = "different coherence implementation"
        monkeypatch.setattr(evaluation_module, "evaluation_source_hashes", lambda: dict(hashes))
    elif change == "parameters":
        kwargs["representative_pairs"] = 1
    elif change == "artifact":
        (tmp_path / "coherence_full.json").unlink()
    else:
        (tmp_path / "evaluation.json").write_text(json.dumps({"aggregate_focusing_error": -123}))
    second = evaluate_run(tmp_path, **kwargs)
    assert calls, "Changed or incomplete evidence must trigger recomputation"
    assert second["aggregate_focusing_error"] >= 0
    assert (tmp_path / "coherence_full.json").exists()
    if change not in {"artifact", "legacy_cache"}:
        assert second["evaluation_provenance"] != first["evaluation_provenance"]


def test_latent_robustness_cache_fingerprints_required_checkpoint(tmp_path, monkeypatch):
    _completed_run(tmp_path)
    data = json.loads((tmp_path / "config.json").read_text())
    data["architecture"] = "compact_mlp"
    (tmp_path / "config.json").write_text(json.dumps(data))
    (tmp_path / "best.pt").write_bytes(b"first synthetic checkpoint")
    calls = []

    def synthetic_latent(*args, **kwargs):
        calls.append(1)
        return {"applicable": True, "synthetic_test": True}

    monkeypatch.setattr(evaluation_module, "latent_robustness", synthetic_latent)
    first = evaluate_run(tmp_path, include_robustness=True)
    assert "best.pt" in first["evaluation_provenance"]["input_sha256"]
    evaluate_run(tmp_path, include_robustness=True)
    assert len(calls) == 1
    (tmp_path / "best.pt").write_bytes(b"second synthetic checkpoint")
    second = evaluate_run(tmp_path, include_robustness=True)
    assert len(calls) == 2
    assert second["evaluation_provenance"] != first["evaluation_provenance"]


def test_suite_does_not_trust_an_unfingerprinted_evaluation_file(tmp_path, monkeypatch):
    from noisenet_revision import cli

    output = tmp_path / "suite"
    run_dir = output / "synthetic_direct_seed0"
    run_dir.mkdir(parents=True)
    _completed_run(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"runs": [config]}))
    (run_dir / "evaluation.json").write_text(json.dumps({"aggregate_focusing_error": -123}))
    monkeypatch.setattr(cli, "train", lambda *args, **kwargs: {"elapsed_seconds": 0.0})
    monkeypatch.setattr(sys, "argv", ["noisenet", "suite", str(plan), str(output), "--resume",
                                      "--no-robustness", "--pairs", "1", "--max-diversity-pairs", "1"])
    cli.main()
    summary = json.loads((output / "summary.json").read_text())
    assert summary[0]["focusing_error"] >= 0
    result = json.loads((run_dir / "evaluation.json").read_text())
    assert result["evaluation_provenance"]["parameters"]["representative_pairs"] == 1
    assert result["coherence_audit"]["ordered_pairs"] == 2


def test_suite_default_evaluates_every_direct_bank_member(tmp_path, monkeypatch):
    from noisenet_revision import cli

    output = tmp_path / "suite"
    run_dir = output / "synthetic_direct_seed0"
    run_dir.mkdir(parents=True)
    tx, rx = _completed_run(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    config["direct_bank_size"] = 26
    (run_dir / "config.json").write_text(json.dumps(config))
    np.savez(run_dir / "waveforms.npz", tx=np.tile(tx, (13, 1)),
             rx=np.tile(rx, (13, 1)), mask=np.ones(3))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"runs": [config]}))
    monkeypatch.setattr(cli, "train", lambda *args, **kwargs: {"elapsed_seconds": 0.0})
    monkeypatch.setattr(sys, "argv", ["noisenet", "suite", str(plan), str(output), "--resume", "--no-robustness"])
    cli.main()
    result = json.loads((run_dir / "evaluation.json").read_text())
    assert result["representative_pairs"] == 26
