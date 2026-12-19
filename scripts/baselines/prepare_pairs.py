"""Apply the common system constraints to native baseline exports.

The input contains raw_tx (or tx) and optionally raw_rx. Matched reception is
constructed from the projected transmit waveform when no receiver is supplied.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from noisenet_revision.physics import system_mask, constrain_pair


def prepare(raw_tx, raw_rx=None, *, fs_hz=245.6e6, amplitude_limit=2000., stopbands=()):
    tx = np.asarray(raw_tx, np.complex128)
    if tx.ndim == 1:
        tx = tx[None, :]
    if tx.ndim != 2:
        raise ValueError('Expected [waveform, sample]; select a joint bank explicitly before adapting')
    rx = tx.copy() if raw_rx is None else np.asarray(raw_rx, np.complex128)
    if rx.ndim == 1:
        rx = rx[None, :]
    if rx.shape != tx.shape:
        raise ValueError('Transmit and receiver arrays must have the same shape')
    mask = system_mask(tx.shape[-1], fs_hz, stopbands, dtype=torch.float64)
    x, g = constrain_pair(torch.from_numpy(tx), torch.from_numpy(rx), mask,
                          amplitude_limit=amplitude_limit, receive_bandlimited=True)
    return x.numpy(), g.numpy()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--tx-key', default=None)
    p.add_argument('--rx-key', default=None)
    p.add_argument('--fs-hz', type=float, default=245.6e6)
    p.add_argument('--amplitude-limit', type=float, default=2000.)
    p.add_argument('--stopband', nargs=2, type=float, action='append', default=[])
    args = p.parse_args()
    if args.output.exists() or args.output.with_suffix('.json').exists():
        raise FileExistsError(args.output)
    with np.load(args.input, allow_pickle=False) as bank:
        tx_key = args.tx_key or ('raw_tx' if 'raw_tx' in bank else 'tx')
        rx_key = args.rx_key or ('raw_rx' if 'raw_rx' in bank else None)
        x, g = prepare(bank[tx_key], bank[rx_key] if rx_key else None,
                       fs_hz=args.fs_hz, amplitude_limit=args.amplitude_limit, stopbands=args.stopband)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, tx=x, rx=g, fs_hz=args.fs_hz, amplitude_limit=args.amplitude_limit)
    record = {'source_file': args.input.name, 'source_sha256': hashlib.sha256(args.input.read_bytes()).hexdigest(),
              'tx_key': tx_key, 'rx_key': rx_key, 'matched_reception': rx_key is None,
              'stopbands_hz': args.stopband, 'fs_hz': args.fs_hz, 'amplitude_limit': args.amplitude_limit,
              'projection_stage': 'postgeneration', 'receiver_l2_normalized': True, 'pairs': len(x)}
    args.output.with_suffix('.json').write_text(json.dumps(record, indent=2)+'\n')
    print(args.output)


if __name__ == '__main__':
    main()
