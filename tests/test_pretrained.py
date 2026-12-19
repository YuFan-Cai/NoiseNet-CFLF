"""Check every published model and the two fixed-seed separation examples."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.demo_pretrained import run_demo
from scripts.export_pairs import export_pairs


ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / "pretrained/manifest.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", ["247_P", "247_S", "247_SM", "247_FSC_P", "247_FSC_SM"])
def test_export_pretrained(name, tmp_path):
    entry = MODELS[name]
    assert entry["config"] == f"configs/paper/{name}.json"
    model = ROOT / entry["checkpoint"]
    assert model.stat().st_size == entry["bytes"]
    assert hashlib.sha256(model.read_bytes()).hexdigest() == entry["sha256"]
    state = torch.load(model, map_location="cpu", weights_only=True)
    assert set(state) == {"model", "release_config_sha256"}
    out = tmp_path / "pairs.npz"
    export_pairs(ROOT / entry["config"], model, out, count=3, batch_size=2)
    with np.load(out, allow_pickle=False) as data:
        tx, rx = data["tx"], data["rx"]
        assert tx.shape == rx.shape == (3, 247)
        np.testing.assert_allclose(np.max(np.abs(tx), axis=1), 2000, rtol=2e-6)
        np.testing.assert_allclose(np.linalg.norm(rx, axis=1), 1, rtol=2e-6)
        excluded = data["mask"] == 0
        assert bool(excluded.any()) == ("FSC" in name)
        if excluded.any():
            for x in (tx, rx):
                spectrum = np.abs(np.fft.fft(x, axis=-1))
                assert spectrum[:, excluded].max() < 2e-6 * spectrum.max()


def test_reject_wrong_spectral_mask(tmp_path):
    with pytest.raises(ValueError, match="Checkpoint/config mismatch"):
        export_pairs(ROOT / "configs/paper/247_SM.json", ROOT / "pretrained/247_FSC_SM.pt",
                     tmp_path / "wrong.npz", count=1)
    assert not (tmp_path / "wrong.npz").exists()


def test_separation_demo_matches_table_iii(tmp_path):
    scores = run_demo(tmp_path)
    assert json.loads((tmp_path / "compatibility.json").read_text(encoding="utf-8")) == scores
    for case in ("247", "247_FSC"):
        with (ROOT / f"results/table_III_{case}.csv").open(encoding="utf-8-sig", newline="") as fh:
            row = next(r for r in csv.DictReader(fh) if r["Method"] == "NoiseNet-SM")
        score = scores[f"{case}_SM"]
        assert len(score["batches"]) == 5
        assert score["mean_group_percent"] == float(row["Q10_percent"])
