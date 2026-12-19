"""Portable native generator for the 17 traditional comparison methods.

No spectral postprocessing is performed here. Use prepare_pairs.py afterwards.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from noisenet_revision import traditional_references as refs
from noisenet_revision import traditional_optimizers as opt
from noisenet_revision import traditional_extended_v2 as ext
from noisenet_revision import lmga2021 as lmga

METHODS = ('LFM', 'P4', 'M', 'Noise-FM', 'CWGN', 'FMeth',
           'CAN', 'MISL', 'FCGA', 'LM_BFGS', 'LMGA',
           'ADMM', 'Barker', 'Frank', 'ZC', 'NLFM', 'Golomb')


def generate(method, length, config, *, seed=None, quick_check=False):
    seed = config['seed'] if seed is None else seed
    receiver = None
    if method in opt.METHODS:
        settings = opt.OptimizerConfig(**config['optimizer_config'])
        if quick_check:
            settings = replace(settings, max_iterations=2)
        initial = np.exp(1j * np.random.default_rng(seed).uniform(-np.pi, np.pi, length))
        result = opt.optimize_sequence(method, initial, settings)
        tx = result.tx
        detail = {'config': result.config, 'iterations': result.iterations,
                  'stop_reason': result.stop_reason, 'diagnostics': result.diagnostics}
    elif method == 'LMGA':
        settings = lmga.LMGAConfig(**config['lmga'])
        mmf = lmga.MMFConfig(**config['mmf'])
        if quick_check:
            settings = replace(settings, max_generations=2)
            mmf = replace(mmf, max_iterations=20, check_every=10)
        result = lmga.run_lmga(length, settings, seed=seed)
        tx = result.tx
        receive = lmga.solve_mmf(tx, mmf)
        receiver = receive.rx
        detail = {'ga': result.config, 'mmf': receive.config,
                  'ga_stop': result.stop_reason, 'mmf_stop': receive.stop_reason,
                  'mmf_certificate': receive.certificate}
    elif method in ext.METHODS:
        settings = ext.ADMMConfig(**config['admm'])
        if quick_check:
            settings = replace(settings, iterations=2, history_every=1)
        result = ext.generate(method, length, seed, admm_config=settings, fs_hz=config['fs_hz'])
        tx, detail = result['tx'], result['metadata']
    else:
        result = refs.generate_reference(method, length, seed=seed, fs_hz=config['fs_hz'],
            fmeth_iterations=2 if quick_check else config['fmeth']['iterations'],
            fmeth_negative_psd_policy=config['fmeth']['negative_psd_policy'])
        tx, detail = result['tx'], result['metadata']
    return np.asarray(tx, np.complex128), receiver, detail


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, complex):
        return {'real': value.real, 'imag': value.imag}
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--length', type=int, choices=[247, 2457], required=True)
    p.add_argument('--config', type=Path, default=ROOT/'configs/baselines/traditional.json')
    p.add_argument('--seed', type=int)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--quick-check', action='store_true', help='Diagnostic 2-iteration budget; not a paper result')
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    config = json.loads(args.config.read_text(encoding='utf-8'))
    tx, rx, detail = generate(args.method, args.length, config, seed=args.seed, quick_check=args.quick_check)
    args.output.mkdir(parents=True)
    arrays = {'raw_tx': tx[None, :]}
    if rx is not None:
        arrays['raw_rx'] = np.asarray(rx, np.complex128)[None, :]
    np.savez_compressed(args.output/'native.npz', **arrays)
    source_hashes = {Path(m.__file__).name: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()
                     for m in (refs, opt, ext, lmga)}
    record = {'method': args.method, 'length': args.length,
              'seed': config['seed'] if args.seed is None else args.seed,
              'quick_check': args.quick_check, 'native_receiver': 'mismatched' if rx is not None else 'matched',
              'spectral_projection': False, 'config': config, 'details': detail,
              'source_hashes': source_hashes}
    (args.output/'metadata.json').write_text(json.dumps(json_safe(record), indent=2, allow_nan=False)+'\n')
    print(args.output/'native.npz')


if __name__ == '__main__':
    main()
