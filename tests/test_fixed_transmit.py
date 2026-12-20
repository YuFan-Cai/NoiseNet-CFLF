"""Receive-only control: freeze raw P4 while preserving shared export physics."""

import json

import numpy as np
import pytest
import torch

from noisenet_revision.config import Experiment
from noisenet_revision.models import DirectPairs, make_model, p4_tensor
from noisenet_revision.training import train


def fixed_case(**overrides):
    values = dict(length=15, fs_hz=15.0, amplitude_limit=2.0,
                  architecture="direct", prior="p4", direct_bank_size=1,
                  freeze_transmit=True, device="cpu", cpu_threads=1,
                  steps=6, batch_size=2, validation_every=2,
                  validation_inputs=1, export_inputs=1, noise_db=[0, 10],
                  stopbands_hz=[[2.5, 3.5]], learning_rate=.01)
    values.update(overrides)
    return Experiment(**values)


@pytest.mark.parametrize("architecture", ["noisenet", "compact_mlp"])
def test_freezing_rejected_for_network_architectures(architecture):
    config = fixed_case(architecture=architecture)
    with pytest.raises(ValueError, match="only for architecture=direct"):
        config.validate()
    with pytest.raises(ValueError, match="only for architecture=direct"):
        make_model(config)


@pytest.mark.parametrize("value", [0, 1, "false", None])
def test_freeze_setting_requires_a_boolean(value):
    with pytest.raises(ValueError, match="must be a boolean"):
        fixed_case(freeze_transmit=value).validate()


def test_default_keeps_legacy_direct_initialization_and_both_trainable():
    assert Experiment().freeze_transmit is False
    config = Experiment(length=15, architecture="direct", prior="p4", seed=7,
                        direct_bank_size=1, device="cpu")
    current = make_model(config)
    previous = DirectPairs(config.length, config.direct_bank_size, config.prior, config.seed)
    assert current.tx.requires_grad and current.rx.requires_grad
    for name, value in previous.state_dict().items():
        assert torch.equal(current.state_dict()[name], value)


@pytest.mark.parametrize("stopbands", [[], [[2.5, 3.5]]])
def test_cpu_training_and_resume_keep_p4_exact_but_update_receive(tmp_path, stopbands):
    config = fixed_case(stopbands_hz=stopbands).validate()
    initial = make_model(config)
    initial_tx = initial.tx.detach().clone()
    initial_rx = initial.rx.detach().clone()
    assert not initial.tx.requires_grad and initial.rx.requires_grad
    assert torch.equal(torch.view_as_complex(initial_tx)[0], p4_tensor(config.length))

    partial = train(config, tmp_path, stop_after=3)
    assert partial["state"] == "checkpointed"
    saved = torch.load(tmp_path / "last.pt", map_location="cpu", weights_only=True)
    assert torch.equal(saved["model"]["tx"], initial_tx)
    assert not torch.equal(saved["model"]["rx"], initial_rx)
    # RAdam receives the unchanged parameter list but allocates state only for
    # the receiver: a frozen transmit must never acquire momentum or a gradient.
    assert len(saved["optimizer"]["state"]) == 1

    completed = train(config, tmp_path, resume=True)
    best = torch.load(tmp_path / "best.pt", map_location="cpu", weights_only=True)
    assert torch.equal(best["model"]["tx"], initial_tx)
    assert not torch.equal(best["model"]["rx"], initial_rx)
    reloaded = make_model(Experiment(**best["config"]))
    reloaded.load_state_dict(best["model"])
    assert not reloaded.tx.requires_grad and reloaded.rx.requires_grad

    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["parameter_count"] == 4 * config.length
    assert metadata["trainable_parameter_count"] == 2 * config.length
    assert metadata["freeze_transmit"] is True
    assert "shared final band/peak constraints" in metadata["transmit_optimization"]
    assert completed["parameter_count"] == 4 * config.length
    assert completed["trainable_parameter_count"] == 2 * config.length

    # Independently reconstruct projection/normalization with NumPy, rather
    # than calling the same constrain_pair helper as the exporter.
    with np.load(tmp_path / "waveforms.npz") as exported:
        tx, rx, mask = exported["tx"], exported["rx"], exported["mask"]
    raw_tx = torch.view_as_complex(initial_tx).numpy()
    raw_rx = torch.view_as_complex(best["model"]["rx"]).numpy()
    projected_tx = np.fft.ifft(np.fft.fft(raw_tx, axis=-1) * mask, axis=-1)
    projected_rx = np.fft.ifft(np.fft.fft(raw_rx, axis=-1) * mask, axis=-1)
    expected_tx = projected_tx / np.max(np.abs(projected_tx), axis=-1, keepdims=True) * config.amplitude_limit
    expected_rx = projected_rx / np.linalg.norm(projected_rx, axis=-1, keepdims=True)
    np.testing.assert_allclose(tx, expected_tx, rtol=2e-6, atol=5e-7)
    np.testing.assert_allclose(rx, expected_rx, rtol=2e-6, atol=5e-7)
    assert np.max(np.abs(tx)) == pytest.approx(config.amplitude_limit, rel=2e-6)
    np.testing.assert_allclose(np.linalg.norm(rx, axis=-1), 1.0, atol=2e-7)
    if stopbands:
        assert np.count_nonzero(mask == 0) == 2
        for waveform in (tx, rx):
            assert np.max(np.abs(np.fft.fft(waveform, axis=-1)[..., mask == 0])) < 2e-6


def test_joint_default_metadata_counts_all_parameters_as_trainable(tmp_path):
    config = fixed_case(freeze_transmit=False, steps=1, stopbands_hz=[])
    completed = train(config, tmp_path)
    metadata = json.loads((tmp_path / "metadata.json").read_text())
    assert metadata["freeze_transmit"] is False
    assert metadata["trainable_parameter_count"] == metadata["parameter_count"] == 4 * config.length
    assert completed["trainable_parameter_count"] == completed["parameter_count"]
