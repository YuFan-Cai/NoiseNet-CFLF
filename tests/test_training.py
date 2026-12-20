import csv
import json
import sys
import numpy as np
import pytest
import torch

from noisenet_revision.config import Experiment
from noisenet_revision import cli, training as training_module
from noisenet_revision.training import train, validate, frequencies_for
from noisenet_revision.models import make_model
from noisenet_revision.physics import (system_mask, constrain_pair, expected_focusing_error,
                                      doppler_similarity, diversity_penalty)


def tiny(**kwargs):
    return Experiment(length=9, architecture="compact_mlp", compact_width=8,
                      steps=4, batch_size=2, validation_inputs=2, validation_every=2,
                      export_inputs=3, device="cpu", noise_db=[0, 10], **kwargs)


def test_no_doppler_grid_when_term_disabled(tmp_path, monkeypatch):
    def unexpected_grid(*args):
        pytest.fail("Disabled Doppler term requested a frequency grid")

    monkeypatch.setattr(training_module, "frequencies_for", unexpected_grid)
    train(tiny(doppler_weight=0.0, cpu_threads=1), tmp_path, stop_after=1)


def test_resume_reproduces_uninterrupted_run(tmp_path):
    config = tiny()
    full = tmp_path / "full"
    resumed = tmp_path / "resumed"
    train(config, full)
    interrupted = train(config, resumed, stop_after=3)
    assert interrupted["state"] == "checkpointed"
    train(config, resumed, resume=True)
    a = torch.load(full / "best.pt", weights_only=True)
    b = torch.load(resumed / "best.pt", weights_only=True)
    assert a["step"] == b["step"]
    for key in a["model"]:
        torch.testing.assert_close(a["model"][key], b["model"][key], rtol=0, atol=0)
    with np.load(resumed / "waveforms.npz") as exported:
        assert exported["tx"].shape == (3, 9)
        assert np.max(np.abs(exported["tx"])) <= config.amplitude_limit * (1 + 1e-6)
    assert not (resumed / "last.pt").exists()
    # Comparing only best weights could hide a changed trajectory when step 0
    # wins. Every logged loss/gradient/validation value must also match exactly.
    histories = []
    for directory in (full, resumed):
        with (directory / "history.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["step"] for row in rows].count("0") == 1
        histories.append([{key: value for key, value in row.items() if key != "elapsed_seconds"}
                          for row in rows])
    assert histories[0] == histories[1]


def test_step_zero_preserves_training_rng_and_is_not_revalidated_on_resume(tmp_path, monkeypatch):
    config = tiny(cpu_threads=1)
    actual_validate = training_module.validate
    calls = []

    def tracked_validate(*args, **kwargs):
        calls.append(1)
        return actual_validate(*args, **kwargs)

    monkeypatch.setattr(training_module, "validate", tracked_validate)
    first = train(config, tmp_path, stop_after=0)
    assert first["step"] == 0 and len(calls) == 1
    saved = torch.load(tmp_path / "last.pt", weights_only=True)
    expected_rng = torch.Generator(device="cpu").manual_seed(config.seed + 10000).get_state()
    assert torch.equal(saved["generator_state"], expected_rng)
    assert saved["step"] == saved["attempts"] == saved["amp_skipped_updates"] == 0
    assert saved["optimizer"]["state"] == {}
    assert np.isfinite(saved["best"])
    train(config, tmp_path, resume=True, stop_after=0)
    assert len(calls) == 1
    train(config, tmp_path, resume=True)
    assert len(calls) == 4  # Initial state, then updates 1, 2 and 4.
    with (tmp_path / "history.csv").open(newline="") as stream:
        history = list(csv.DictReader(stream))
    assert [row["step"] for row in history] == ["0", "1", "2", "4"]
    assert history[0]["train_objective"] == ""
    assert history[0]["gradient_norm_before_clip"] == ""
    assert history[0]["attempts"] == history[0]["amp_skipped_updates"] == "0"


def test_initial_p4_is_exported_when_every_update_worsens_real_validation(tmp_path, monkeypatch):
    config = Experiment(length=9, fs_hz=9, amplitude_limit=2, architecture="direct",
                        prior="p4", direct_bank_size=1, freeze_transmit=True,
                        steps=3, batch_size=2, validation_every=1, noise_db=[0, 10],
                        export_inputs=1, device="cpu", cpu_threads=1)
    initial = make_model(config)
    initial_state = {name: value.clone() for name, value in initial.state_dict().items()}
    updated_receivers = []

    # Deliberately ascend the actual differentiable focusing objective. Keep
    # the production validate() and its data unchanged, so the assertion tests
    # real candidate quality rather than a mocked ranking.
    @torch.no_grad()
    def worsening_step(optimizer, closure=None):
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    parameter.add_(parameter.grad, alpha=.02)
                    updated_receivers.append(parameter.detach().clone())

    monkeypatch.setattr(torch.optim.RAdam, "step", worsening_step)
    result = train(config, tmp_path)
    with (tmp_path / "history.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    scores = [float(row["validation_objective"]) for row in rows]
    assert len(scores) == 4
    assert np.all(np.diff(scores) > 0)
    assert len(updated_receivers) == 3
    assert not torch.equal(updated_receivers[-1], initial_state["rx"])
    assert result["best_step"] == 0
    best = torch.load(tmp_path / "best.pt", weights_only=True)
    assert best["step"] == 0
    for name, value in initial_state.items():
        assert torch.equal(best["model"][name], value)
    mask = system_mask(config.length, config.fs_hz, config.stopbands_hz)
    with torch.no_grad():
        tx, rx = initial(torch.tensor([0]))
        expected_tx, expected_rx = constrain_pair(tx, rx, mask, config.amplitude_limit)
    with np.load(tmp_path / "waveforms.npz") as exported:
        np.testing.assert_array_equal(exported["tx"], expected_tx.numpy())
        np.testing.assert_array_equal(exported["rx"], expected_rx.numpy())


def test_changed_configuration_cannot_reuse_completed_run(tmp_path):
    config = tiny()
    train(config, tmp_path)
    config.learning_rate *= 2
    with pytest.raises(ValueError, match="different configuration"):
        train(config, tmp_path, resume=True)


def test_changed_implementation_cannot_reuse_complete(tmp_path):
    config = tiny()
    train(config, tmp_path)
    p = tmp_path / "metadata.json"
    meta = json.loads(p.read_text())
    meta["implementation_sha256"]["physics.py"] = "old version"
    p.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="earlier implementation"):
        train(config, tmp_path, resume=True)


def test_resume_is_explicit_and_checks_run_before_writing(tmp_path, monkeypatch):
    config = tiny(cpu_threads=1)
    config_file = tmp_path / "input.json"
    config_file.write_text(json.dumps(config.dict()), encoding="utf-8")
    out = tmp_path / "run"
    argv = ["noisenet", "train", str(config_file), str(out)]
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    with pytest.raises(ValueError, match="last.pt"):
        cli.main()
    assert not out.exists()
    monkeypatch.setattr(sys, "argv", argv + ["--stop-after", "1"])
    cli.main()
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with monkeypatch.context() as m:
        m.setattr(sys, "argv", argv)
        m.setattr(torch, "load", lambda *a, **kw: pytest.fail("Unexpected checkpoint load"))
        with pytest.raises(ValueError, match="--resume"):
            cli.main()
    assert before == {p.name: p.read_bytes() for p in out.iterdir()}
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    cli.main()
    assert (out / "complete.json").is_file() and not (out / "last.pt").exists()
    with pytest.raises(ValueError, match="--resume"):
        train(config, out)


def test_suite_resume_reuses_completed_and_starts_remaining(tmp_path, monkeypatch):
    plan = tmp_path / "plan.json"
    out = tmp_path / "local-suite"
    runs = [tiny(name="sample", seed=i, cpu_threads=1).dict() for i in (1, 2)]
    plan.write_text(json.dumps({"runs": runs}), encoding="utf-8")
    argv = ["noisenet", "suite", str(plan), str(out), "--pairs", "1", "--no-robustness"]
    monkeypatch.setattr(sys, "argv", argv + ["--limit", "1"])
    cli.main()
    history = out / "sample_seed1" / "history.csv"
    first = history.read_bytes()
    status = out / "suite_status.json"
    before = status.read_bytes()
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="--resume"):
        cli.main()
    assert status.read_bytes() == before
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    cli.main()
    assert history.read_bytes() == first
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert [row["output"] for row in summary] == ["sample_seed1", "sample_seed2"]
    assert json.loads(status.read_text(encoding="utf-8"))["state"] == "complete"


@pytest.mark.parametrize("mode", ["symmetric", "legacy_first", "paper_second"])
def test_direct_validation_covers_entire_bank_and_distinct_pairs(mode):
    config = Experiment(length=9, architecture="direct", direct_bank_size=5,
                        device="cpu", validation_inputs=1, amplitude_limit=2,
                        fs_hz=9, stopbands_hz=[[1, 2]], noise_db=[0, 10],
                        doppler_limit_hz=0.2, doppler_fft_reference=91,
                        doppler_weight=0.3, diversity_weight=0.7, diversity_mode=mode)
    model = make_model(config)
    mask = system_mask(config.length, config.fs_hz, config.stopbands_hz)
    frequencies = frequencies_for(config, torch.device("cpu"))
    with torch.no_grad():
        a, b = model(torch.arange(model.count))
        tx, rx = constrain_pair(a, b, mask, config.amplitude_limit)
        # Exhaustive, separately evaluated members/pairs expose any selection
        # of only validation_inputs members or accidental inclusion of self.
        focus = torch.stack([expected_focusing_error(tx[i], rx[i], config.noise_db,
                            config.amplitude_limit).mean() for i in range(model.count)]).mean()
        doppler = torch.stack([(1 - doppler_similarity(tx[i], frequencies,
                              config.fs_hz)).sum() for i in range(model.count)]).mean()
        diversity = torch.stack([diversity_penalty(tx[i], tx[j], mode)
                                 for i in range(model.count) for j in range(model.count)
                                 if i != j]).mean()
    scores = validate(model, config, mask, frequencies)
    assert scores["focus"] == pytest.approx(float(focus), rel=2e-6)
    assert scores["diversity"] == pytest.approx(float(diversity), rel=2e-6)
    expected = focus + config.doppler_weight * doppler + config.diversity_weight * diversity
    assert scores["objective"] == pytest.approx(float(expected), rel=2e-6)
    config.validation_inputs = 100
    assert validate(model, config, mask, frequencies) == scores
