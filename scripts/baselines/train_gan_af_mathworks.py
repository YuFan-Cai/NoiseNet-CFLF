"""Fixed-budget GAN-AF training; CPU tests and explicit GPU preflight supported."""
from __future__ import annotations
import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from noisenet_revision import gan_af_mathworks as gan


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8'
    )


def models(config, device):
    g = gan.Generator(config['length'], **config.get('generator', {})).to(device)
    d = gan.Critic(config['length'], config['doppler_points'], **config.get('critic', {})).to(
        device
    )
    return g, d


def setup(seed):
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def set_gradient(model, enabled):
    for p in model.parameters():
        p.requires_grad_(enabled)


def finite_gradients(model):
    return all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())


class Sampler:
    def __init__(self, n, seed):
        self.n = n
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(n)
        self.position = 0

    def next(self, count):
        ids = []
        while len(ids) < count:
            take = min(count - len(ids), self.n - self.position)
            ids.extend(self.order[self.position : self.position + take].tolist())
            self.position += take
            if self.position == self.n:
                self.order = self.rng.permutation(self.n)
                self.position = 0
        return ids


def discriminator_update(g, d, optimizer, bank, sampler, config, nu, device):
    optimizer.zero_grad(set_to_none=True)
    totals = {'loss': 0.0, 'wasserstein': 0.0, 'gradient_penalty': 0.0, 'gradient_norm_mean': 0.0}
    micro = config['microbatch']
    batch = config['effective_batch']
    if batch % micro:
        raise ValueError('effective_batch must be divisible by microbatch')
    for _ in range(batch // micro):
        ids = sampler.next(micro)
        real = torch.from_numpy(np.asarray(bank[ids]).copy()).to(device)
        with torch.no_grad():
            z = torch.randn(micro, g.latent_dim, device=device)
            fake = g(z)
            a = gan.ambiguity_magnitude(real, nu)
            b = gan.ambiguity_magnitude(fake, nu)
        loss, terms = gan.critic_loss(d, a, b, config['gradient_penalty'])
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite D loss')
        (loss * (micro / batch)).backward()
        for k, v in {'loss': loss, **terms}.items():
            totals[k] += float(v.detach()) * micro / batch
    if not finite_gradients(d):
        raise FloatingPointError('Nonfinite D gradient')
    optimizer.step()
    return totals


def generator_update(g, d, optimizer, config, nu, device):
    optimizer.zero_grad(set_to_none=True)
    set_gradient(d, False)
    value = 0.0
    micro = config['microbatch']
    batch = config['effective_batch']
    try:
        for _ in range(batch // micro):
            z = torch.randn(micro, g.latent_dim, device=device)
            loss = gan.generator_loss(g, d, z, nu)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite G loss')
            (loss * (micro / batch)).backward()
            value += float(loss.detach()) * micro / batch
        if not finite_gradients(g):
            raise FloatingPointError('Nonfinite G gradient')
        optimizer.step()
    finally:
        set_gradient(d, True)
    return value


@torch.no_grad()
def native_validation(g, latent, device):
    g.eval()
    rows = []
    for z in latent:
        x = g(torch.from_numpy(z[None]).to(device)).cpu().numpy()[0].astype(np.complex128)
        r = np.correlate(x, x, 'full')
        n = len(x)
        p0 = abs(r[n - 1]) ** 2
        side = np.concatenate((abs(r[: n - 1]) ** 2, abs(r[n:]) ** 2))
        rows.append(
            (float(side.sum() / p0), float(side.max() / p0), float(np.max(abs(abs(x) - 1))))
        )
    g.train()
    return {
        'count': len(rows),
        'all_nonzero_delay_isl_mean': float(np.mean([x[0] for x in rows])),
        'all_nonzero_delay_pslr_mean_linear': float(np.mean([x[1] for x in rows])),
        'constant_modulus_max_error': max(x[2] for x in rows),
        'selection': 'monitor only; final checkpoint is preselected',
    }


def export_generator(g, output, count, seed, config, checkpoint_path, source_hashes, device):
    output = Path(output)
    if output.exists():
        raise FileExistsError(str(output))
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((count, g.latent_dim)).astype(np.float32)
    g.eval()
    raw = []
    with torch.inference_mode():
        for z in latent:
            raw.append(g(torch.from_numpy(z[None]).to(device)).cpu().numpy()[0])
    raw = np.stack(raw)
    if not np.isfinite(raw).all():
        raise FloatingPointError('Nonfinite exported Tx')
    output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        output / 'native.npz', raw_tx=raw, latent=latent, source_indices=np.arange(count)
    )
    record = {
        'state': 'complete',
        'method': 'GAN-AF MathWorks engineering adaptation',
        'count': count,
        'config': config,
        'input_seed': seed,
        'checkpoint': Path(checkpoint_path).name,
        'checkpoint_sha256': sha(checkpoint_path),
        'checkpoint_role': 'final',
        'generator_updates': config['generator_updates'],
        'discriminator_updates': config['generator_updates'] * config['d_per_g'],
        'native_receiver': None,
        'band_projection': False,
        'peak_rescaling': False,
        'eval_mode': True,
        'native_sha256': sha(output / 'native.npz'),
        'source_sha256': source_hashes,
        'constant_modulus_max_error': float(np.max(abs(abs(raw) - 1.0))),
    }
    write(output / 'manifest.json', record)
    return record


def run(config, output, device='cpu', extra_sources=(), preflight=False):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    setup(config['seed'])
    output.mkdir(parents=True, exist_ok=False)
    files = {f'{i:02d}_{Path(p).name}': Path(p).resolve()
             for i, p in enumerate((__file__, gan.__file__, *extra_sources))}
    source = {name: sha(path) for name, path in files.items()}
    snap = output / 'source_snapshot'
    snap.mkdir()
    for name, path in files.items():
        shutil.copyfile(path, snap / name)
    write(output / 'config.json', config)
    write(output / 'source_hashes.json', source)
    bank_count = min(32, config['training_count']) if preflight else config['training_count']
    bank, families, roots = gan.create_training_bank(
        config['length'], bank_count, config['data_seed']
    )
    np.save(output / 'training_bank.npy', bank)
    np.savez_compressed(output / 'training_labels.npz', family_id=families, zc_root=roots)
    bank_hash = sha(output / 'training_bank.npy')
    del bank
    bank = np.load(output / 'training_bank.npy', mmap_mode='r')
    nu = np.linspace(
        -config['doppler_nu_limit'], config['doppler_nu_limit'], config['doppler_points']
    )
    np.save(output / 'af_nu_grid.npy', nu)
    g, d = models(config, device)
    if any(
        isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
        for m in list(g.modules()) + list(d.modules())
    ):
        raise AssertionError('Microbatch equivalence requires no BatchNorm')
    optimizer_g = torch.optim.Adam(
        g.parameters(),
        lr=config['g_lr'],
        betas=tuple(config['betas']),
        weight_decay=config['weight_decay'],
        foreach=False,
    )
    optimizer_d = torch.optim.Adam(
        d.parameters(),
        lr=config['d_lr'],
        betas=tuple(config['betas']),
        weight_decay=config['weight_decay'],
        foreach=False,
    )
    sampler = Sampler(len(bank), config['sample_seed'])
    latent = (
        np.random.default_rng(config['validation_seed'])
        .standard_normal((config['validation_count'], g.latent_dim))
        .astype(np.float32)
    )
    np.save(output / 'validation_latent.npy', latent)
    if str(device).startswith('cuda'):
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    iterations = 1 if preflight else config['generator_updates']
    ratios = 1 if preflight else config['d_per_g']
    dc = 0
    initial = None if preflight else native_validation(g, latent, device)
    if initial is not None:
        write(output / 'validation_initial.json', initial)
    for step in range(1, iterations + 1):
        for _ in range(ratios):
            dresult = discriminator_update(g, d, optimizer_d, bank, sampler, config, nu, device)
            dc += 1
        gloss = generator_update(g, d, optimizer_g, config, nu, device)
        if step == 1 or step % config['log_every'] == 0 or step == iterations:
            row = {
                'g_updates': step,
                'd_updates': dc,
                'g_loss': gloss,
                'd_terms': dresult,
                'elapsed_seconds': time.perf_counter() - start,
            }
            with (output / 'history.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, allow_nan=False) + '\n')
            write(output / 'status.json', {'state': 'training', **row})
            print(json.dumps(row), flush=True)
        if not preflight and (step % config['validation_every'] == 0 or step == iterations):
            v = {'g_updates': step, **native_validation(g, latent, device)}
            with (output / 'validation.jsonl').open('a', encoding='utf-8') as f:
                f.write(json.dumps(v, allow_nan=False) + '\n')
    if str(device).startswith('cuda'):
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = {
        'state': 'preflight_complete' if preflight else 'complete',
        'device': str(device),
        'generator_updates': iterations,
        'discriminator_updates': dc,
        'seconds': elapsed,
        'effective_batch': config['effective_batch'],
        'microbatch': config['microbatch'],
        'generator_parameters': sum(p.numel() for p in g.parameters()),
        'critic_parameters': sum(p.numel() for p in d.parameters()),
        'cuda_peak_allocated_bytes': torch.cuda.max_memory_allocated()
        if str(device).startswith('cuda')
        else None,
        'cuda_peak_reserved_bytes': torch.cuda.max_memory_reserved()
        if str(device).startswith('cuda')
        else None,
        'source_sha256': source,
        'training_bank_sha256': bank_hash,
        'finite_gradients': finite_gradients(g) and finite_gradients(d),
        'new_original_paper_replication_claim': False,
    }
    if not preflight:
        checkpoint = output / 'generator_final.pt'
        torch.save(
            {
                'state_dict': g.state_dict(),
                'config': config,
                'g_updates': iterations,
                'd_updates': dc,
                'source_sha256': source,
            },
            checkpoint,
        )
        torch.save(
            {
                'state_dict': d.state_dict(),
                'config': config,
                'd_updates': dc,
                'source_sha256': source,
            },
            output / 'critic_final.pt',
        )
        del optimizer_d, optimizer_g, d
        gc.collect()
        if str(device).startswith('cuda'):
            torch.cuda.empty_cache()
        result['export'] = export_generator(
            g,
            output / 'export_final',
            config['export_count'],
            config['export_seed'],
            config,
            checkpoint,
            source,
            device,
        )
    if (
        any(sha(files[name]) != h for name, h in source.items())
        or sha(output / 'training_bank.npy') != bank_hash
    ):
        raise RuntimeError('Run source or fixed training bank changed')
    write(output / 'complete.json', result)
    write(
        output / 'status.json',
        {'state': result['state'], 'generator_updates': iterations, 'discriminator_updates': dc},
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, default=ROOT / 'configs/baselines/gan_af.json')
    p.add_argument('--length', type=int, choices=[247, 2457], required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--preflight', action='store_true')
    p.add_argument('--cpu-threads', type=int, default=1)
    a = p.parse_args()
    torch.set_num_threads(a.cpu_threads)
    plan = json.loads(a.plan.read_text(encoding='utf-8'))
    config = {**plan['training'], 'length': a.length}
    result = run(config, a.output, a.device, [a.plan], a.preflight)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
