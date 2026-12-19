"""Train and export a P4-conditioned CWGAN with checkpoint resumption.

By default, the first 7,000 generator updates use the adversarial objective.
The final 3,000 updates add the ambiguity-function terms.
"""
from dataclasses import asdict, dataclass, field
import csv
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from .cwgan_lpd2024 import (CWGANConfig, P4ConditionalGenerator, ConditionalCritic,
                           p4_conditioned_batch, conditional_gradient_penalty,
                           ambiguity_loss_and_iq_gradient, iq_to_complex,
                           parameter_counts)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    directory = Path(__file__).resolve().parent
    return {name: sha256(directory / name) for name in
            ("cwgan_lpd2024.py", "cwgan_lpd_training.py")}


def write_json(path, value):
    target = Path(path)
    temp = target.with_name(target.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(target)


@dataclass(frozen=True)
class CWGANTrainConfig:
    model: dict = field(default_factory=lambda: CWGANConfig().to_dict())
    generator_steps: int = 10000
    pretrain_generator_steps: int = 7000
    critic_steps_per_generator: int = 5
    batch_size: int = 8
    seed: int = 41
    device: str = "cuda"
    cpu_threads: int = 4
    generator_lr: float = 1e-5
    critic_lr: float = 5e-5
    adam_beta1: float = .9
    adam_beta2: float = .999
    adam_eps: float = 1e-8
    rmsprop_alpha: float = .99
    rmsprop_eps: float = 1e-8
    rmsprop_momentum: float = 0.
    rmsprop_centered: bool = False
    validation_every: int = 500
    validation_count: int = 32
    export_count: int = 1000
    inference_batch_size: int = 8
    validation_seed: int = 270041
    export_seed: int = 370041
    deterministic: bool = True
    note: str = "P4-conditioned independent adaptation; not RF-background LPD reproduction."

    def __post_init__(self):
        CWGANConfig(**self.model)
        if self.generator_steps < 1 or not 0 <= self.pretrain_generator_steps <= self.generator_steps:
            raise ValueError("Invalid fixed two-stage budget")
        if self.batch_size < 2:  # Generator's dense BatchNorm needs >=2 samples.
            raise ValueError("Generator BatchNorm requires batch_size>=2")
        if min(self.critic_steps_per_generator, self.validation_every,
               self.validation_count, self.export_count, self.inference_batch_size) < 1:
            raise ValueError("Counts must be positive")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8-sig")))


def build_optimizers(generator, critic, config):
    g = torch.optim.Adam(generator.parameters(), lr=config.generator_lr,
                         betas=(config.adam_beta1, config.adam_beta2), eps=config.adam_eps)
    d = torch.optim.RMSprop(critic.parameters(), lr=config.critic_lr,
                            alpha=config.rmsprop_alpha, eps=config.rmsprop_eps,
                            momentum=config.rmsprop_momentum, centered=config.rmsprop_centered)
    return g, d


def train_update(generator, critic, g_optimizer, d_optimizer, config, rng, next_step):
    """Five independent D draws, then one G draw; no autocast/gradient scaling."""
    model = generator.config
    generator.train()
    critic.train()
    for p in critic.parameters():
        p.requires_grad_(True)
    d_values = []
    for _ in range(config.critic_steps_per_generator):
        real, condition, latent, _ = p4_conditioned_batch(
            model, config.batch_size, generator=rng, device=config.device)
        with torch.no_grad():
            fake = generator(latent, condition)
        d_optimizer.zero_grad(set_to_none=True)
        distance = critic(fake, condition).mean() - critic(real, condition).mean()
        gp = conditional_gradient_penalty(critic, real, fake, condition, generator=rng)
        loss = distance + model.gp_weight * gp
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite critic loss")
        loss.backward()
        d_optimizer.step()
        d_values.append((float(loss.detach()), float(gp.detach())))
    for p in critic.parameters():
        p.requires_grad_(False)
    _, condition, latent, _ = p4_conditioned_batch(
        model, config.batch_size, generator=rng, device=config.device)
    g_optimizer.zero_grad(set_to_none=True)
    fake = generator(latent, condition)
    # Critic and AF graphs terminate at a temporary waveform leaf. Their exact
    # gradients are accumulated before a single backward through the generator.
    leaf = fake.detach().requires_grad_(True)
    adversarial = -critic(leaf, condition).mean()
    gradient, = torch.autograd.grad(adversarial, leaf)
    af = {key: fake.new_zeros(()) for key in ("main", "side", "total")}
    af_active = next_step > config.pretrain_generator_steps
    if af_active:
        af, af_gradient = ambiguity_loss_and_iq_gradient(fake, model)
        gradient = gradient + model.af_eta * af_gradient
    total = adversarial.detach() + (model.af_eta * af["total"] if af_active else 0.)
    if not torch.isfinite(total) or not torch.isfinite(gradient).all():
        raise FloatingPointError("Non-finite generator loss/gradient")
    fake.backward(gradient)
    g_optimizer.step()
    return {"G": next_step, "D": next_step * config.critic_steps_per_generator,
            "af_active": af_active, "critic_loss": sum(v[0] for v in d_values) / len(d_values),
            "gradient_penalty": sum(v[1] for v in d_values) / len(d_values),
            "generator_loss": float(total), "adversarial_loss": float(adversarial.detach()),
            "af_main": float(af["main"]), "af_side": float(af["side"])}


def infer_fixed(generator, count, seed, batch_size, device):
    rng = torch.Generator(device="cpu").manual_seed(seed)
    generator.eval()
    outputs, conditions, latent_values, snrs = [], [], [], []
    with torch.no_grad():
        for start in range(0, count, batch_size):
            _, condition, latent, snr = p4_conditioned_batch(
                generator.config, min(batch_size, count-start), generator=rng, device=device)
            outputs.append(iq_to_complex(generator(latent, condition)).cpu().numpy())
            conditions.append(condition.cpu().numpy())
            latent_values.append(latent.cpu().numpy())
            snrs.append(snr.cpu().numpy())
    return {"tx": np.concatenate(outputs), "conditions_iq": np.concatenate(conditions),
            "latent": np.concatenate(latent_values), "condition_snr_db": np.concatenate(snrs)}


def diagnostics(tx):
    x = torch.as_tensor(tx)
    n = x.shape[-1]
    correlation = torch.fft.ifft(torch.fft.fft(x, n=2*n-1).abs().square())
    energy = x.abs().square().sum(-1)
    power = correlation[:, 1:].abs().square() / energy[:, None].square().clamp_min(1e-30)
    return {"energy_mean": float(energy.mean()), "component_peak": float(torch.maximum(x.real.abs(),x.imag.abs()).max()),
            "aperiodic_all_nonzero_delay_ISL_mean": float(power.sum(-1).mean()),
            "aperiodic_PSLR_power_mean": float(power.max(-1).values.mean())}


def export_checkpoint(checkpoint, output, *, count=1000, seed=370041, batch_size=8, device="cpu"):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if state["source_hashes"] != sources():
        raise RuntimeError("Checkpoint training source does not match current source")
    model = CWGANConfig(**state["config"]["model"])
    generator = P4ConditionalGenerator(model).to(device)
    generator.load_state_dict(state["generator"])
    started = time.perf_counter()
    arrays = infer_fixed(generator, count, seed, batch_size, device)
    elapsed = time.perf_counter()-started
    output.mkdir(parents=True)
    np.savez_compressed(output/"waveforms.npz", **arrays)
    metadata = {"method":"P4-conditioned CWGAN-GP independent adaptation", "checkpoint":str(Path(checkpoint).resolve()),
                "checkpoint_sha256":sha256(checkpoint),"generator_updates":state["step"],
                "critic_updates":state["step"]*state["config"]["critic_steps_per_generator"],
                "model_config":model.to_dict(), "seed":seed,"count":count,"inference_batch_size":batch_size,
                "checkpoint_selection":"explicit path; default formal export is final", "raw_output":True,
                "band_projection":False,"amplitude_rescaling":False,"receiver":"none; match actual postprocessed Tx in common evaluation",
                "condition":"clean fixed P4 plus independent AWGN; not RF background", "generation_seconds":elapsed,
                "source_hashes_at_training":state["source_hashes"],"source_hashes_at_export":sources(),
                "waveforms_sha256":sha256(output/"waveforms.npz"),"diagnostics":diagnostics(arrays["tx"])}
    write_json(output/"export.json",metadata)
    return metadata


def _same_saved_value(left, right):
    """Exact checkpoint-state comparison without constructing models or RNGs."""
    if isinstance(left, torch.Tensor):
        return (isinstance(right, torch.Tensor) and left.dtype == right.dtype
                and left.shape == right.shape and torch.equal(left, right))
    if isinstance(left, dict):
        return (isinstance(right, dict) and left.keys() == right.keys()
                and all(_same_saved_value(value, right[key]) for key, value in left.items()))
    if isinstance(left, (list, tuple)):
        return (isinstance(right, (list, tuple)) and len(left) == len(right)
                and all(_same_saved_value(a, b) for a, b in zip(left, right)))
    return left == right


def _resume_completed_export(config, output, stop_after):
    """Validate terminal artifacts before any write, model allocation, or RNG reset.

    A complete final/export pair is immutable. An interruption before summary may
    be completed using that pair; any partial or inconsistent pair is preserved
    for inspection and rejected, rather than regenerated or overwritten.
    """
    terminal_names = ('final.pt', 'final.pt.tmp', 'export', 'summary.json', 'summary.json.tmp')
    if not any((output/name).exists() for name in terminal_names):
        return None

    def require(condition, reason):
        if not condition:
            raise ValueError('Unsafe terminal resume: ' + reason)

    if stop_after is not None:
        require(stop_after >= config.generator_steps, 'stop_after is before saved final step')
    require(not (output/'final.pt.tmp').exists() and not (output/'summary.json.tmp').exists(),
            'partial terminal temporary file exists')
    required = ('last.pt', 'final.pt', 'config.json', 'manifest.json',
                'export/export.json', 'export/waveforms.npz')
    require(all((output/name).is_file() for name in required), 'incomplete final/export bundle')
    require({p.name for p in (output/'export').iterdir()} == {'export.json', 'waveforms.npz'},
            'unexpected or incomplete export artifact')
    canonical = lambda value: json.dumps(value, sort_keys=True)
    read_json = lambda name: json.loads((output/name).read_text(encoding='utf-8-sig'))
    expected_sources = sources()
    require(canonical(read_json('config.json')) == canonical(config.to_dict()),
            'saved configuration differs')
    require(read_json('manifest.json')['source_hashes'] == expected_sources,
            'manifest source mismatch')
    final = torch.load(output/'final.pt', map_location='cpu', weights_only=False)
    last = torch.load(output/'last.pt', map_location='cpu', weights_only=False)
    for name, state in (('final', final), ('last', last)):
        require(state['step'] == config.generator_steps, name + ' is not at final step')
        require(canonical(state['config']) == canonical(config.to_dict()), name + ' configuration differs')
        require(state['source_hashes'] == expected_sources, name + ' source mismatch')
        require(np.isfinite(state['elapsed_seconds']) and state['elapsed_seconds'] >= 0,
                name + ' timing is invalid')
    for key in ('generator', 'critic', 'g_optimizer', 'd_optimizer',
                'train_rng', 'torch_rng', 'cuda_rng'):
        require(_same_saved_value(final[key], last[key]), 'final/last state differs: ' + key)
    exported = read_json('export/export.json')
    model = CWGANConfig(**config.model)
    expected_export = {
        'checkpoint_sha256': sha256(output/'final.pt'),
        'waveforms_sha256': sha256(output/'export/waveforms.npz'),
        'generator_updates': config.generator_steps,
        'critic_updates': config.generator_steps*config.critic_steps_per_generator,
        'model_config': model.to_dict(),
        'seed': config.export_seed, 'count': config.export_count,
        'inference_batch_size': config.inference_batch_size,
        'raw_output': True, 'band_projection': False, 'amplitude_rescaling': False,
        'source_hashes_at_training': expected_sources, 'source_hashes_at_export': expected_sources,
    }
    for key, expected in expected_export.items():
        require(canonical(exported.get(key)) == canonical(expected), 'export mismatch: ' + key)
    require(Path(exported['checkpoint']).resolve() == (output/'final.pt').resolve(),
            'export refers to another checkpoint path')
    require(np.isfinite(exported['generation_seconds']) and exported['generation_seconds'] >= 0,
            'export timing is invalid')
    shapes = {'tx': (config.export_count, model.length),
              'conditions_iq': (config.export_count, 2, model.length),
              'latent': (config.export_count, model.latent_size),
              'condition_snr_db': (config.export_count,)}
    with np.load(output/'export/waveforms.npz', allow_pickle=False) as arrays:
        require(set(arrays.files) == set(shapes), 'export array keys differ')
        for key, shape in shapes.items():
            require(arrays[key].shape == shape and np.isfinite(arrays[key]).all(),
                    'invalid export array: ' + key)
        require(np.iscomplexobj(arrays['tx']), 'export Tx is not complex')
    diagnostic_keys = {'energy_mean', 'component_peak', 'aperiodic_all_nonzero_delay_ISL_mean',
                       'aperiodic_PSLR_power_mean'}
    require(set(exported['diagnostics']) == diagnostic_keys
            and all(np.isfinite(v) and v >= 0 for v in exported['diagnostics'].values()),
            'invalid export diagnostics')
    invariants = {
        'state': 'complete', 'generator_updates': config.generator_steps,
        'critic_updates': config.generator_steps*config.critic_steps_per_generator,
        'pretrain_generator_updates': config.pretrain_generator_steps,
        'AF_generator_updates': config.generator_steps-config.pretrain_generator_steps,
        'export_waveforms': config.export_count, 'source_hashes': expected_sources,
        'checkpoint_exported': 'final.pt', 'published_performance_reproduced': False,
        'author_performance_verification': 'not independently verifiable from available information',
        'export_diagnostics': exported['diagnostics'],
    }
    if (output/'summary.json').exists():
        summary = read_json('summary.json')
        for key, expected in invariants.items():
            require(canonical(summary.get(key)) == canonical(expected), 'summary mismatch: ' + key)
        require(np.isfinite(summary['elapsed_seconds']) and summary['elapsed_seconds'] >= 0,
                'summary timing is invalid')
        return summary  # Fully completed run: strictly read-only, including status.
    summary = dict(invariants,
                   elapsed_seconds=final['elapsed_seconds']+exported['generation_seconds'],
                   elapsed_seconds_accounting='saved final checkpoint time plus saved export generation time',
                   peak_allocated_cuda_bytes=None, peak_reserved_cuda_bytes=None,
                   terminal_resume='reused verified immutable final/export; original GPU peak was not saved')
    write_json(output/'summary.json', summary)
    write_json(output/'status.json', summary)
    return summary


def train(config, output, *, resume=False, stop_after=None):
    output = Path(output)
    if not resume and output.exists():
        raise FileExistsError(output)
    if resume and not (output / "last.pt").is_file():
        raise FileNotFoundError(output / "last.pt")
    if resume:
        completed = _resume_completed_export(config, output, stop_after)
        if completed is not None:
            return completed
    torch.set_num_threads(config.cpu_threads)
    torch.use_deterministic_algorithms(config.deterministic)
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if config.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = config.deterministic
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(config.seed)
    model = CWGANConfig(**config.model)
    generator = P4ConditionalGenerator(model).to(config.device)
    critic = ConditionalCritic(model).to(config.device)
    g_optimizer, d_optimizer = build_optimizers(generator, critic, config)
    rng = torch.Generator(device="cpu").manual_seed(config.seed + 100000)
    step = 0
    prior_elapsed = 0.0
    if resume:
        state = torch.load(output / "last.pt", map_location="cpu", weights_only=False)
        # JSON canonicalization treats tuple/list choices equivalently.
        if json.dumps(state['config'], sort_keys=True) != json.dumps(config.to_dict(), sort_keys=True):
            raise ValueError("Resume configuration differs from checkpoint")
        if state['source_hashes'] != sources():
            raise ValueError("Resume training source mismatch")
        generator.load_state_dict(state['generator'])
        critic.load_state_dict(state['critic'])
        g_optimizer.load_state_dict(state['g_optimizer'])
        d_optimizer.load_state_dict(state['d_optimizer'])
        rng.set_state(state['train_rng'].cpu())
        torch.set_rng_state(state['torch_rng'].cpu())
        if config.device.startswith('cuda') and state.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        step = state['step']
        prior_elapsed = state['elapsed_seconds']
    else:
        output.mkdir(parents=True)
        write_json(output / 'config.json', config.to_dict())
        write_json(
            output / 'manifest.json',
            {
                'method': 'P4-conditioned CWGAN-GP independent adaptation',
                'source_hashes': sources(),
                'parameter_counts': parameter_counts(generator, critic),
                'model_padded_length': model.padded_length,
                'author_parameter_count_equivalence_claimed': False,
                'validation_selection': 'diagnostics only; no checkpoint optimization',
                'inference_batch_partition_frozen': config.inference_batch_size,
                'generator_BN_updates': 'D fake generation is train-mode under no_grad; running statistics update during D and G steps',
                'paper_pretrain_convergence_claimed': False,
                'RF_LPD_reproduction_claimed': False,
            },
        )
    started = time.perf_counter()

    def save(name):
        state = {
            'step': step,
            'config': config.to_dict(),
            'source_hashes': sources(),
            'generator': generator.state_dict(),
            'critic': critic.state_dict(),
            'g_optimizer': g_optimizer.state_dict(),
            'd_optimizer': d_optimizer.state_dict(),
            'train_rng': rng.get_state(),
            'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all() if config.device.startswith('cuda') else None,
            'elapsed_seconds': prior_elapsed + time.perf_counter() - started,
        }
        temporary = output / (name + '.tmp')
        torch.save(state, temporary)
        temporary.replace(output / name)

    if not resume:
        save('initial.pt')
        save('last.pt')
        write_json(output / 'status.json', {'state': 'running', 'G': 0, 'D': 0})
    limit = config.generator_steps if stop_after is None else min(config.generator_steps, stop_after)
    if limit < step:
        raise ValueError("stop_after is before saved step")
    try:
        while step < limit:
            row = train_update(generator, critic, g_optimizer, d_optimizer, config, rng, step + 1)
            step += 1
            if step % config.validation_every == 0 or step == limit:
                arrays = infer_fixed(
                    generator,
                    config.validation_count,
                    config.validation_seed,
                    config.inference_batch_size,
                    config.device,
                )
                diag = diagnostics(arrays['tx'])
                row.update(diag)
                row['elapsed_seconds'] = prior_elapsed + time.perf_counter() - started
                path = output / 'history.csv'
                exists = path.exists()
                with path.open('a', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=list(row))
                    if not exists:
                        writer.writeheader()
                    writer.writerow(row)
                write_json(output / f'diagnostics_step_{step:07d}.json', row)
                save('last.pt')
                write_json(
                    output / 'status.json',
                    {
                        'state': 'running',
                        'G': step,
                        'D': step * config.critic_steps_per_generator,
                        'elapsed_seconds': row['elapsed_seconds'],
                    },
                )
                print(json.dumps(row), flush=True)
        if step < config.generator_steps:
            write_json(
                output / 'status.json',
                {
                    'state': 'paused_at_explicit_stop_after',
                    'G': step,
                    'D': step * config.critic_steps_per_generator,
                },
            )
            return {'state': 'paused_at_explicit_stop_after', 'G': step}
        save('final.pt')
        exported = export_checkpoint(
            output / 'final.pt',
            output / 'export',
            count=config.export_count,
            seed=config.export_seed,
            batch_size=config.inference_batch_size,
            device=config.device,
        )
        summary = {
            'state': 'complete',
            'generator_updates': step,
            'critic_updates': step * config.critic_steps_per_generator,
            'pretrain_generator_updates': config.pretrain_generator_steps,
            'AF_generator_updates': step - config.pretrain_generator_steps,
            'export_waveforms': config.export_count,
            'elapsed_seconds': prior_elapsed + time.perf_counter() - started,
            'source_hashes': sources(),
            'peak_allocated_cuda_bytes': torch.cuda.max_memory_allocated()
            if config.device.startswith('cuda')
            else None,
            'peak_reserved_cuda_bytes': torch.cuda.max_memory_reserved()
            if config.device.startswith('cuda')
            else None,
            'checkpoint_exported': 'final.pt',
            'published_performance_reproduced': False,
            'author_performance_verification': 'not independently verifiable from available information',
            'export_diagnostics': exported['diagnostics'],
        }
        write_json(output / 'summary.json', summary)
        write_json(output / 'status.json', summary)
        return summary
    except Exception as exc:
        write_json(output / 'status.json', {'state': 'failed', 'G': step, 'error': repr(exc)})
        raise
