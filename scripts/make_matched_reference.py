"""Construct an untrained A1/B1 matched reference from an ablation config."""
from pathlib import Path
import argparse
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
    p.add_argument("output", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    c = Experiment.load(a.config)
    if c.architecture != "direct" or not c.freeze_transmit or c.direct_bank_size != 1:
        p.error("Reference config must specify one fixed direct waveform.")
    if a.output.resolve() == a.config.resolve():
        p.error("Output must not overwrite config.")
    device = torch.device(a.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        model = make_model(c).to(device)
        mask = system_mask(c.length, c.fs_hz, c.stopbands_hz, device=device)
        x, _ = constrain_pair(*model(torch.arange(1, device=device)), mask,
                               c.amplitude_limit, c.receive_bandlimited)
    tx = x.cpu().numpy()
    rx = tx.astype(np.complex128)
    rx /= np.sqrt(np.sum(abs(rx)**2, axis=-1, keepdims=True))
    a.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.output, tx=tx, rx=rx, mask=mask.cpu().numpy(),
                        fs_hz=c.fs_hz, amplitude_limit=c.amplitude_limit,
                        seed=c.seed, training_updates=0)
    print(f"Saved untrained matched reference to {a.output}")


if __name__ == "__main__":
    main()
