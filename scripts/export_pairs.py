"""Regenerate paired outputs from a saved NoiseNet checkpoint and input seeds."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from noisenet_revision.config import Experiment
from noisenet_revision.models import make_model
from noisenet_revision.physics import system_mask, constrain_pair


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("config", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--count", type=int, default=1001)
    p.add_argument("--latent-seed", type=int, default=270041)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--independent-input-seeds", action="store_true",
                   help="Use seed, seed+1, ... with one CPU input per seed (paper multi-output candidate protocol).")
    a = p.parse_args(argv)
    try:
        export_pairs(a.config, a.checkpoint, a.output, device=a.device, count=a.count,
                     latent_seed=a.latent_seed, batch_size=a.batch_size,
                     independent_input_seeds=a.independent_input_seeds)
    except ValueError as exc:
        p.error(str(exc))


def export_pairs(config: Path, checkpoint: Path, output: Path, *, device="cpu",
                 count=1001, latent_seed=270041, batch_size=8,
                 independent_input_seeds=False):
    """Save constrained transmit and receive pairs, preserving their row order."""
    if min(count, batch_size) < 1:
        raise ValueError("Positive count and batch size required.")
    if output.resolve() in [config.resolve(), checkpoint.resolve()]:
        raise ValueError("Output must not overwrite config or checkpoint.")
    c = Experiment.load(config)
    if c.architecture == "direct":
        raise ValueError("Direct training already exports its complete finite bank.")
    if independent_input_seeds and device != "cpu":
        raise ValueError("The independent-input-seed protocol uses CPU generation.")
    torch.set_num_threads(c.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    # Stopband masks are applied outside the network. Models from different
    # spectral cases can have identical tensor shapes, so check the config too.
    expected = state.get("release_config_sha256")
    if expected is not None and c.fingerprint() != expected:
        raise ValueError("Checkpoint/config mismatch. Use the corresponding JSON from configs/paper/.")
    model = make_model(c).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    mask = system_mask(c.length, c.fs_hz, c.stopbands_hz, device=device)
    xs, gs = [], []
    generator = torch.Generator(device=device).manual_seed(latent_seed)
    with torch.no_grad():
        step = 1 if independent_input_seeds else batch_size
        for start in range(0, count, step):
            n = min(step, count-start)
            if independent_input_seeds:
                generator = torch.Generator(device="cpu").manual_seed(latent_seed+start)
            latent = torch.randn(n, c.length, generator=generator, device=device)
            x, g = constrain_pair(*model(latent), mask, c.amplitude_limit, c.receive_bandlimited)
            xs.append(x.cpu().numpy())
            gs.append(g.cpu().numpy())
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, tx=np.concatenate(xs), rx=np.concatenate(gs),
                        mask=mask.cpu().numpy(), fs_hz=c.fs_hz, amplitude_limit=c.amplitude_limit,
                        training_seed=c.seed, latent_seed=latent_seed,
                        independent_input_seeds=independent_input_seeds,
                        generation_batch_size=step, generation_device=str(device))
    print(f"Exported {count} paired outputs to {output}")


if __name__ == "__main__":
    main()
