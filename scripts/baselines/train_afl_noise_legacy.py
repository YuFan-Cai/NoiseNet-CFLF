"""Train/export the declared repair of supplied AFL-Noise; explicit device only."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path, PureWindowsPath
import shutil
import sys
import time
from datetime import datetime, timezone
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from noisenet_revision import afl_noise_legacy as afl


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def inputs(config, count, rng):
    return afl.sample_inputs(config['length'], count, rng, fs_hz=config['fs_hz'],
        bandwidth_hz=config['input_bandwidth_hz'], nominal_duration_s=config['nominal_duration_s'],
        phase_coefficient=config['phase_coefficient'], rayleigh_scale=config['rayleigh_scale'])


@torch.no_grad()
def validate(model, bank, device, alpha):
    was_training = model.training
    model.eval()
    rows = []
    # Keep separate single-input calls: no cross-input attention or normalization.
    for x in bank:
        terms = afl.afl_terms(model(torch.from_numpy(x[None]).to(device)), alpha)
        rows.append({k: float(v.item()) for k, v in terms.items()})
    model.train(was_training)
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def checkpoint(path, model, config, step, validation, sources):
    torch.save({'schema': 1, 'model_state': model.state_dict(), 'config': config,
                'step': step, 'validation': validation, 'source_sha256': sources,
                'selection_metric': 'fixed_held_out_mean_legacy_range_selection'}, path)


def export_checkpoint(checkpoint_path, output, count, seed, device='cpu'):
    checkpoint_path, output = Path(checkpoint_path).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    before = sha(checkpoint_path)
    saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    config = saved['config']
    model = afl.AFLNoiseLegacy(config['length'])
    model.load_state_dict(saved['model_state'], strict=True)
    del saved['model_state']
    model.to(device).eval()
    bank = inputs(config, count, np.random.default_rng(seed))
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    raw = []
    with torch.inference_mode():
        for x in bank:
            raw.append(model(torch.from_numpy(x[None]).to(device)).cpu().numpy()[0])
    raw = np.stack(raw)
    if not np.isfinite(raw).all() or np.any(np.sum(abs(raw) ** 2, axis=1) <= 0):
        raise RuntimeError('Export contains a nonfinite or zero waveform')
    np.savez_compressed(output / 'native.npz', raw_tx=raw, native_input=bank,
                        source_indices=np.arange(count))
    # Older checkpoints recorded full source paths, including Windows paths.
    training_sources = {
        (key if PureWindowsPath(key).name == key else f'{i:02d}_{PureWindowsPath(key).name}'): digest
        for i, (key, digest) in enumerate(saved['source_sha256'].items())
    }
    manifest = {'state': 'complete', 'method': 'AFL-Noise Eq7 / supplied CTF repair',
        'checkpoint': checkpoint_path.name, 'checkpoint_sha256': before,
        'checkpoint_step': saved['step'], 'config': config, 'count': count,
        'input_seed': seed, 'device': str(device), 'eval_mode': True,
        'native_receiver': None, 'band_projection': False, 'peak_rescaling': False,
        'training_source_sha256': training_sources,
        'export_source_sha256': {Path(p).name: sha(p) for p in (__file__, afl.__file__)},
        'native_sha256': sha(output / 'native.npz'), 'seconds': time.perf_counter() - started}
    if sha(checkpoint_path) != before:
        raise RuntimeError('Checkpoint changed during export')
    write(output / 'manifest.json', manifest)
    return manifest


def train(config, output, device='cpu', extra_sources=()):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    if config['batch_size'] != 1:
        raise ValueError('The frozen supplied-code training protocol has batch_size=1')
    if config['steps'] < 1 or config['validation_count'] < 1 or config['validation_every'] < 1:
        raise ValueError('Invalid training/validation count')
    paths = {f'{i:02d}_{Path(p).name}': Path(p).resolve()
             for i, p in enumerate((__file__, afl.__file__, *extra_sources))}
    sources = {name: sha(path) for name, path in paths.items()}
    output.mkdir(parents=True, exist_ok=False)
    snapshot = output / 'source_snapshot'
    snapshot.mkdir()
    for name, path in paths.items():
        shutil.copyfile(path, snapshot / name)
    write(output / 'config.json', config)
    write(output / 'provenance.json', {'source_sha256': sources, 'device': str(device),
        'torch': torch.__version__, 'numpy': np.__version__, 'python': sys.version,
        'started_utc': datetime.now(timezone.utc).isoformat(),
        'optimizer': 'Adam, foreach=False; no AMP or TF32; no scheduler',
        'new_train_time_fsc': False, 'native_learned_rx': False})
    torch.manual_seed(config['seed'])
    if str(device).startswith('cuda'):
        torch.cuda.manual_seed_all(config['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    model = afl.AFLNoiseLegacy(config['length']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'], foreach=False)
    rng = np.random.default_rng(config['seed'])
    validation = inputs(config, config['validation_count'], np.random.default_rng(config['validation_seed']))
    np.savez_compressed(output / 'validation_inputs.npz', native_input=validation)
    started = time.perf_counter()
    best, best_step, history = math_inf(), 0, []
    logs = output / 'history.jsonl'
    validation_row = None
    for step in range(config['steps'] + 1):
        training_terms = None
        if step:
            model.train()
            x = torch.from_numpy(inputs(config, 1, rng)).to(device)
            terms = afl.afl_terms(model(x), config['alpha'])
            optimizer.zero_grad(set_to_none=True)
            terms['combined'].mean().backward()
            if not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                raise FloatingPointError(f'Nonfinite gradient at step {step}')
            optimizer.step()
            training_terms = {k: float(v.detach().item()) for k, v in terms.items()}
        if step in (0, 1, config['steps']) or step % config['validation_every'] == 0:
            validation_row = validate(model, validation, device, config['alpha'])
            score = validation_row['legacy_range_selection']
            if not all(np.isfinite(list(validation_row.values()))):
                raise FloatingPointError('Nonfinite validation objective')
            if score < best:
                best, best_step = score, step
                checkpoint(output / 'best.pt', model, config, step, validation_row, sources)
            row = {'step': step, 'training_terms': training_terms, 'validation': validation_row,
                   'best_step': best_step, 'best_score': best, 'elapsed_seconds': time.perf_counter() - started}
            history.append(row)
            with logs.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, allow_nan=False) + '\n')
            write(output / 'status.json', {'state': 'training', **row, 'steps': config['steps']})
            print(json.dumps({'step': step, 'best_step': best_step, 'range_score': score, 'seconds': row['elapsed_seconds']}), flush=True)
    checkpoint(output / 'final.pt', model, config, config['steps'], validation_row, sources)
    parameter_count = sum(p.numel() for p in model.parameters())
    training_seconds = time.perf_counter() - started
    del model, optimizer
    gc.collect()
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    export = export_checkpoint(output / 'best.pt', output / 'export_best', config['export_count'], config['export_seed'], device)
    if any(sha(paths[name]) != h for name, h in sources.items()):
        raise RuntimeError('Source changed during run')
    summary = {'state': 'complete', 'best_step': best_step, 'steps': config['steps'],
               'best_range_score': best, 'final_validation': validation_row,
               'training_seconds': training_seconds, 'parameter_count': parameter_count,
               'independent_training_runs': 1, 'source_sha256': sources, 'export': export,
               'best_sha256': sha(output / 'best.pt'), 'final_sha256': sha(output / 'final.pt')}
    write(output / 'complete.json', summary)
    write(output / 'status.json', {'state': 'complete', 'steps': config['steps'], 'best_step': best_step})
    return summary


def math_inf():
    return float('inf')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=ROOT / 'configs/baselines/afl_noise.json')
    p.add_argument('--length', type=int, choices=[247, 2457])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--cpu-threads', type=int, default=1)
    p.add_argument('--export-checkpoint', type=Path)
    p.add_argument('--export-count', type=int, default=128)
    p.add_argument('--export-seed', type=int, default=670041)
    a = p.parse_args()
    torch.set_num_threads(a.cpu_threads)
    if a.export_checkpoint:
        result = export_checkpoint(a.export_checkpoint, a.output, a.export_count, a.export_seed, a.device)
    else:
        plan = json.loads(a.plan.read_text(encoding='utf-8'))
        if a.length is None:
            p.error('--length is required for training')
        config = {**plan['common_training'], **plan['length_configs'][str(a.length)]}
        result = train(config, a.output, a.device, [a.plan])
    print(json.dumps({'state': result['state'], 'output': a.output.name}), flush=True)


if __name__ == '__main__':
    main()
