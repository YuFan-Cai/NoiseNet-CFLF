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


def main():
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
    a = p.parse_args()
    if min(a.count, a.batch_size) < 1:
        p.error("Positive count and batch size required.")
    if a.output.resolve() in [a.config.resolve(), a.checkpoint.resolve()]:
        p.error("Output must not overwrite config or checkpoint.")
    c = Experiment.load(a.config)
    if c.architecture == "direct":
        p.error("This generator exporter is for NoiseNet; direct training already exports its complete finite bank.")
    if a.independent_input_seeds and a.device != "cpu":
        p.error("The declared independent-input-seed protocol uses CPU generation.")
    torch.set_num_threads(c.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(a.device)
    state = torch.load(a.checkpoint, map_location=device, weights_only=True)
    model = make_model(c).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    mask = system_mask(c.length, c.fs_hz, c.stopbands_hz, device=device)
    xs, gs = [], []
    generator = torch.Generator(device=device).manual_seed(a.latent_seed)
    with torch.no_grad():
        step = 1 if a.independent_input_seeds else a.batch_size
        for start in range(0, a.count, step):
            count = min(step, a.count-start)
            if a.independent_input_seeds:
                generator = torch.Generator(device="cpu").manual_seed(a.latent_seed+start)
            latent = torch.randn(count, c.length, generator=generator, device=device)
            x, g = constrain_pair(*model(latent), mask, c.amplitude_limit, c.receive_bandlimited)
            xs.append(x.cpu().numpy()); gs.append(g.cpu().numpy())
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output, tx=np.concatenate(xs), rx=np.concatenate(gs),
                        mask=mask.cpu().numpy(), fs_hz=c.fs_hz, amplitude_limit=c.amplitude_limit,
                        training_seed=c.seed, latent_seed=a.latent_seed,
                        independent_input_seeds=a.independent_input_seeds,
                        generation_batch_size=step, generation_device=a.device)
    print(f"Exported {a.count} paired outputs to {a.output}")


if __name__ == "__main__":
    main()
