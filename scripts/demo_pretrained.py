"""Recompute the two 247-sample NoiseNet-SM separation results on CPU."""
from __future__ import annotations

import argparse
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.export_pairs import export_pairs
from scripts.evaluate_pairs import compatible_groups, load_pairs


def run_demo(output: Path):
    manifest = json.loads((ROOT / "pretrained/manifest.json").read_text(encoding="utf-8"))
    scores = {}
    for name in ("247_SM", "247_FSC_SM"):
        entry = manifest[name]
        weights = ROOT / entry["checkpoint"]
        if hashlib.sha256(weights.read_bytes()).hexdigest() != entry["sha256"]:
            raise ValueError(f"Checksum mismatch for {weights.name}. Download the checkpoint again.")
        signals = output / f"{name}.npz"
        export_pairs(ROOT / entry["config"], weights, signals, device="cpu",
                     count=50, latent_seed=810000, independent_input_seeds=True)
        tx, rx, _ = load_pairs(signals)
        result = compatible_groups(tx, rx, policy="multi", q=32, threshold_db=-13.26)
        scores[name] = result
        fractions = ", ".join(f"{batch['group_percent']:.0f}%" for batch in result["batches"])
        print(f"{name}  Q10 by batch [{fractions}]  mean {result['mean_group_percent']:.1f}%")

    report = output / "compatibility.json"
    report.write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Saved the group indices and directed peak ratios to {report}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pretrained"))
    run_demo(parser.parse_args().output_dir)
