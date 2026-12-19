"""Finite-budget training and traceable exports for the independent MLSP23 GAN.

The paper does not specify a total training budget or checkpoint-selection rule.
Budgets must be supplied explicitly. Diagnostic runs export the final generator;
the moving adversarial loss is never used to select a purported best checkpoint.
No NoiseNet objective, receiver optimization, or frequency mask enters training.
"""
from dataclasses import asdict, dataclass, field
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time
import uuid

import numpy as np
import torch

from .mimo_gan2023 import (
    MIMOGAN2023Config, MIMOGAN2023Generator, MIMOGAN2023Critic,
    make_oppermann_dataset, sample_generator_inputs, iq_to_complex,
    add_critic_noise, gradient_penalty, critic_objective,
    generator_objective, PAPER_DOI,
)


@dataclass(frozen=True)
class TrainConfig:
    generator_steps: int
    model: dict = field(default_factory=lambda: MIMOGAN2023Config().to_dict())
    seed: int = 41
    device: str = "cuda"
    cpu_threads: int = 4
    validation_every: int = 100
    validation_batches: int = 2
    export_batches: int = 2
    validation_seed: int = 270041
    export_seed: int = 370041
    rmsprop_alpha: float = 0.99
    rmsprop_eps: float = 1e-8
    rmsprop_momentum: float = 0.0
    rmsprop_centered: bool = False
    deterministic: bool = True
    note: str = "Independent implementation; no claim of reproduced published performance."

    def __post_init__(self):
        MIMOGAN2023Config(**self.model)
        for name in ("generator_steps", "cpu_threads", "validation_every",
                     "validation_batches", "export_batches"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("seed", "validation_seed", "export_seed"):
            if isinstance(getattr(self, name), bool) or not isinstance(getattr(self, name), int):
                raise ValueError(f"{name} must be an integer")
        if not (0 <= self.rmsprop_alpha < 1 and self.rmsprop_eps > 0
                and self.rmsprop_momentum >= 0):
            raise ValueError("Invalid RMSprop parameters")
        if not all(math.isfinite(v) for v in
                   (self.rmsprop_alpha, self.rmsprop_eps, self.rmsprop_momentum)):
            raise ValueError("Nonfinite RMSprop parameter")
        if not isinstance(self.deterministic, bool) or not isinstance(self.rmsprop_centered, bool):
            raise ValueError("deterministic and rmsprop_centered must be boolean")
        if torch.device(self.device).type not in ("cpu", "cuda"):
            raise ValueError("Only CPU and CUDA are supported")

    def to_dict(self):
        return asdict(self)

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8-sig")))


def _json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                   encoding="utf-8")
    os.replace(tmp, path)


def _save(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def source_hashes():
    root = Path(__file__).resolve().parent
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (root / "mimo_gan2023.py", root / "mimo_gan_training.py")}


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _device(name):
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; explicitly select --device cpu")
    return device


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def generate_batches(model, *, seed, batches, device):
    """Independent generation RNG; every batch contains each class once."""
    if batches < 1:
        raise ValueError("batches must be positive")
    rng = torch.Generator(device=device).manual_seed(seed)
    training = model.training
    model.eval()
    values, zs, labels = [], [], []
    try:
        for _ in range(batches):
            z, k = sample_generator_inputs(model.config, device=device, generator=rng)
            values.append(model(z, k).cpu())
            zs.append(z.cpu())
            labels.append(k.cpu())
    finally:
        model.train(training)
    return torch.cat(values), torch.cat(zs), torch.cat(labels)


def native_diagnostics(iq, *, batch_size):
    """Unmasked native CM/Gram and phase-sensitive aperiodic AF zero-Doppler cut.

    These are diagnostics, not a checkpoint-selection objective. All nonzero
    lags are included in the explicitly named aperiodic sidelobe measures.
    """
    x = iq_to_complex(iq).numpy().astype(np.complex128)
    if len(x) % batch_size:
        raise ValueError("Diagnostics require complete distinct-label batches")
    n = x.shape[1]
    grams, eigenvalues, off_max = [], [], []
    for batch in x.reshape(-1, batch_size, n):
        gram = batch.conj() @ batch.T / n
        grams.append(np.linalg.norm(gram - np.eye(batch_size)))
        eigenvalues.append(np.linalg.eigvalsh(gram))
        off = np.abs(gram - np.diag(np.diag(gram))) ** 2
        off_max.append(np.max(off))
    fft_size = 2 * n - 1
    response = np.fft.ifft(np.fft.fft(x, fft_size) *
                           np.fft.fft(x.conj()[:, ::-1], fft_size))
    power = np.abs(response) ** 2 / np.sum(np.abs(x) ** 2, axis=1)[:, None] ** 2
    side = np.concatenate((power[:, :n-1], power[:, n:]), axis=1)
    ev = np.asarray(eigenvalues)
    return {
        "waveforms": len(x), "batches": len(grams),
        "constant_modulus_max_abs_error": float(np.max(np.abs(np.abs(x) - 1))),
        "gram_unsquared_frobenius_mean": float(np.mean(grams)),
        "gram_eigenvalues_mean_sorted": ev.mean(axis=0).tolist(),
        "gram_rank_mean_absolute_tol_1e_6": float(np.mean(np.sum(ev > 1e-6, axis=1))),
        "max_cross_zero_delay_power_ratio_mean": float(np.mean(off_max)),
        "aperiodic_all_nonzero_lags_isl_ratio_mean": float(side.sum(axis=1).mean()),
        "aperiodic_all_nonzero_lags_peak_ratio_mean": float(side.max(axis=1).mean()),
        "mean_zero_doppler_af_power_cut": power.mean(axis=0).tolist(),
        "af_delay_samples": list(range(-n+1, n)),
    }


def export_checkpoint(checkpoint, output, *, seed=370041, batches=2, device="cpu"):
    """Export native generator IQ only, preserving latent inputs and class labels."""
    checkpoint, out = Path(checkpoint), Path(output)
    if out.exists():
        raise FileExistsError(f"Export directory must not exist: {out}")
    dev = _device(device)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = MIMOGAN2023Config(**saved["config"]["model"])
    model = MIMOGAN2023Generator(config).to(dev)
    model.load_state_dict(saved["generator"])
    _sync(dev)
    started = time.perf_counter()
    iq, z, k = generate_batches(model, seed=seed, batches=batches, device=dev)
    _sync(dev)
    seconds = time.perf_counter() - started
    if not bool(torch.isfinite(iq).all()):
        raise FloatingPointError("Nonfinite native generator export")
    # A partially written export is never presented as a complete output. Stale
    # staging directories after interruption are retained for diagnosis.
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = out.parent / (out.name + ".inprogress-" + uuid.uuid4().hex)
    stage.mkdir()
    np.savez_compressed(stage / "waveforms.npz", raw_iq=iq.numpy(),
                        raw_tx=iq_to_complex(iq).numpy(), latent=z.numpy(), labels=k.numpy())
    result = {
        "method": "independent_mimo_gan2023", "paper_doi": PAPER_DOI,
        "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": _sha(checkpoint),
        "checkpoint_selection": "explicit checkpoint path; default training export is final",
        "generator_updates": saved["generator_updates"],
        "critic_updates": saved["critic_updates"], "model_config": config.to_dict(),
        "seed": seed, "batches": batches, "classes_once_per_batch": config.num_classes,
        "export_device": str(dev), "generation_seconds_including_cpu_transfer": seconds,
        "receiver": None, "band_projection": False, "amplitude_rescaling": False,
        "generator_outputs_are_not_paired_receivers": True,
        "source_hashes_at_training": saved["source_hashes"],
        "source_hashes_at_export": source_hashes(),
        "weights_file_source_match": saved["source_hashes"] == source_hashes(),
        "waveforms_sha256": _sha(stage / "waveforms.npz"),
        "diagnostics": native_diagnostics(iq, batch_size=config.num_classes),
    }
    _json(stage / "export.json", result)
    os.replace(stage, out)
    return result


def _history(path, rows):
    # Rewriting from the checkpointed list avoids duplicated rows after resume.
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_gan(config, output, *, stop_after=None):
    """Train up to an explicit G budget; resume only at committed G boundaries.

    last.pt contains both networks/optimizers/RNGs and the complete log. An abrupt
    interruption inside a D:G cycle replays from the preceding saved boundary.
    Initial/final are retained; no adversarial 'best' checkpoint is fabricated.
    """
    if not isinstance(config, TrainConfig):
        raise TypeError("config must be TrainConfig")
    cfg = MIMOGAN2023Config(**config.model)
    device = _device(config.device)
    out = Path(output)
    expected = config.to_dict()
    hashes = source_hashes()
    if out.exists() and any(out.iterdir()):
        if not (out / "config.json").exists() or not (out / "last.pt").exists():
            raise FileExistsError("Nonempty output lacks resumable config.json/last.pt")
        if json.loads((out / "config.json").read_text(encoding="utf-8")) != expected:
            raise ValueError("Resume configuration mismatch; use a new output directory")
        state = torch.load(out / "last.pt", map_location="cpu", weights_only=True)
        if state["config"] != expected or state.get("config_sha256") != _config_hash(expected):
            raise ValueError("Checkpoint configuration mismatch")
        if state["source_hashes"] != hashes:
            raise ValueError("Resume source hash mismatch; preserve original implementation")
        if not 0 <= state["generator_updates"] <= config.generator_steps:
            raise ValueError("Checkpoint update count is outside the fixed budget")
        if state["critic_updates"] != state["generator_updates"] * cfg.critic_steps:
            raise ValueError("Checkpoint G/D counts are inconsistent")
        if (out / "summary.json").exists():
            return json.loads((out / "summary.json").read_text(encoding="utf-8"))
    else:
        state = None
    if stop_after is not None and (isinstance(stop_after, bool) or not isinstance(stop_after, int)
                                   or not 0 <= stop_after <= config.generator_steps):
        raise ValueError("stop_after must be a G update count within the fixed budget")
    torch.set_num_threads(config.cpu_threads)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config.deterministic
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    generator = MIMOGAN2023Generator(cfg).to(device)
    critic = MIMOGAN2023Critic(cfg).to(device)
    options = dict(lr=cfg.learning_rate, alpha=config.rmsprop_alpha,
                   eps=config.rmsprop_eps, momentum=config.rmsprop_momentum,
                   centered=config.rmsprop_centered, weight_decay=0, foreach=False)
    optim_g = torch.optim.RMSprop(generator.parameters(), **options)
    optim_d = torch.optim.RMSprop(critic.parameters(), **options)
    rng = torch.Generator(device=device).manual_seed(config.seed + 10000)
    dataset = make_oppermann_dataset(cfg, device=device)
    step, d_steps, elapsed, rows = 0, 0, 0.0, []
    if state:
        generator.load_state_dict(state["generator"])
        critic.load_state_dict(state["critic"])
        optim_g.load_state_dict(state["optimizer_g"])
        optim_d.load_state_dict(state["optimizer_d"])
        rng.set_state(state["training_rng_state"])
        torch.set_rng_state(state["cpu_rng_state"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng_states"])
        step, d_steps = state["generator_updates"], state["critic_updates"]
        elapsed, rows = state["elapsed_seconds"], state["history"]
        if d_steps != step * cfg.critic_steps:
            raise ValueError("Checkpoint G/D counts are inconsistent")
    out.mkdir(parents=True, exist_ok=True)
    if not state:
        _json(out / "config.json", expected)
        _json(out / "manifest.json", {
            "paper_doi": PAPER_DOI, "method_status": "independent_implementation_unvalidated_performance",
            "source_hashes": hashes, "python": platform.python_version(),
            "torch": str(torch.__version__), "cuda": torch.version.cuda,
            "device": str(device), "device_name": torch.cuda.get_device_name(device)
            if device.type == "cuda" else platform.processor(),
            "generator_parameters": sum(p.numel() for p in generator.parameters()),
            "critic_parameters": sum(p.numel() for p in critic.parameters()),
            "training_data_shape": list(dataset.shape),
            "training_data_sha256": hashlib.sha256(dataset.cpu().numpy().tobytes()).hexdigest(),
            "precision": "float32; no autocast; TF32 disabled", "optimizer": options,
            "checkpoint_policy": "initial, resumable last, final; no best selection from adversarial loss",
            "input_noise_augmentation": f"independent Gaussian per IQ component, std={cfg.critic_noise_std}",
            "gradient_penalty_endpoints": "augmented real and fake, convex interpolation",
        })
    _sync(device)
    started = time.perf_counter()

    def capture():
        _sync(device)
        return dict(config=expected, config_sha256=_config_hash(expected), source_hashes=hashes,
                    generator=generator.state_dict(), critic=critic.state_dict(),
                    optimizer_g=optim_g.state_dict(), optimizer_d=optim_d.state_dict(),
                    generator_updates=step, critic_updates=d_steps,
                    training_rng_state=rng.get_state(), cpu_rng_state=torch.get_rng_state(),
                    cuda_rng_states=torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                    elapsed_seconds=elapsed + time.perf_counter() - started, history=rows)

    def validate_record(g_loss=None, d_loss=None, gp_value=None):
        iq, _, _ = generate_batches(generator, seed=config.validation_seed,
                                     batches=config.validation_batches, device=device)
        diagnostic = native_diagnostics(iq, batch_size=cfg.num_classes)
        row = {"generator_updates": step, "critic_updates": d_steps,
               "g_train_loss": g_loss, "d_train_loss": d_loss, "gradient_penalty": gp_value,
               "gram_unsquared_frobenius": diagnostic["gram_unsquared_frobenius_mean"],
               "gram_rank_absolute_tol_1e_6": diagnostic["gram_rank_mean_absolute_tol_1e_6"],
               "aperiodic_all_nonzero_lags_isl": diagnostic["aperiodic_all_nonzero_lags_isl_ratio_mean"],
               "constant_modulus_error": diagnostic["constant_modulus_max_abs_error"],
               "elapsed_seconds": elapsed + time.perf_counter() - started}
        rows.append(row)
        _json(out / f"diagnostics_step_{step:07d}.json", diagnostic)
        _history(out / "history.csv", rows)
        print(json.dumps(row, allow_nan=False), flush=True)

    if not state:
        validate_record()
        _save(out / "initial.pt", capture())
        _save(out / "last.pt", capture())
    target = config.generator_steps if stop_after is None else min(stop_after, config.generator_steps)
    try:
        while step < target:
            critic.requires_grad_(True)
            d_total, gp_total = 0.0, 0.0
            for _ in range(cfg.critic_steps):
                optim_d.zero_grad(set_to_none=True)
                index = torch.randint(len(dataset), (cfg.num_classes,), device=device, generator=rng)
                z, k = sample_generator_inputs(cfg, device=device, generator=rng)
                with torch.no_grad():
                    fake = generator(z, k)
                real = add_critic_noise(dataset[index], cfg.critic_noise_std, generator=rng)
                fake = add_critic_noise(fake, cfg.critic_noise_std, generator=rng)
                gp = gradient_penalty(critic, real, fake, generator=rng)
                loss_d = critic_objective(critic(real), critic(fake), gp, cfg.lambda_gp)
                if not bool(torch.isfinite(loss_d)):
                    raise FloatingPointError("Nonfinite critic loss")
                loss_d.backward()
                grad_d = torch.nn.utils.clip_grad_norm_(critic.parameters(), float("inf"),
                                                        error_if_nonfinite=True)
                optim_d.step()
                d_steps += 1
                d_total += float(loss_d.detach())
                gp_total += float(gp.detach())
            critic.requires_grad_(False)
            optim_g.zero_grad(set_to_none=True)
            z, k = sample_generator_inputs(cfg, device=device, generator=rng)
            fake = generator(z, k)
            fake_scores = critic(add_critic_noise(fake, cfg.critic_noise_std, generator=rng))
            loss_g = generator_objective(fake_scores, fake, cfg.lambda_orth)
            if not bool(torch.isfinite(loss_g)):
                raise FloatingPointError("Nonfinite generator loss")
            loss_g.backward()
            grad_g = torch.nn.utils.clip_grad_norm_(generator.parameters(), float("inf"),
                                                    error_if_nonfinite=True)
            optim_g.step()
            step += 1
            critic.requires_grad_(True)
            if step % config.validation_every == 0 or step == target:
                validate_record(float(loss_g.detach()), d_total/cfg.critic_steps, gp_total/cfg.critic_steps)
                _save(out / "last.pt", capture())
        if step < config.generator_steps:
            _json(out / "status.json", {"state": "checkpointed", "generator_updates": step,
                                       "critic_updates": d_steps})
            return {"state": "checkpointed", "generator_updates": step, "critic_updates": d_steps}
        if (out / "final.pt").exists():
            # Recover interruption after final save, without changing its hash.
            final = torch.load(out / "final.pt", map_location="cpu", weights_only=True)
            if (final["config"] != expected or final.get("config_sha256") != _config_hash(expected)
                    or final["source_hashes"] != hashes or final["generator_updates"] != step
                    or final["critic_updates"] != d_steps):
                raise ValueError("Existing final checkpoint does not match the completed run")
            for name, model in (("generator", generator), ("critic", critic)):
                if any(not torch.equal(value.cpu(), final[name][key])
                       for key, value in model.state_dict().items()):
                    raise ValueError("Existing final checkpoint weights differ from last checkpoint")
        else:
            final = capture()
            _save(out / "final.pt", final)
        if (out / "export").exists():
            # Atomic export is complete; validate it before reusing it on resume.
            result = json.loads((out / "export/export.json").read_text(encoding="utf-8"))
            if (result["checkpoint_sha256"] != _sha(out / "final.pt")
                    or result["waveforms_sha256"] != _sha(out / "export/waveforms.npz")
                    or result["seed"] != config.export_seed or result["batches"] != config.export_batches):
                raise ValueError("Existing final export provenance mismatch")
        else:
            result = export_checkpoint(out / "final.pt", out / "export", seed=config.export_seed,
                                       batches=config.export_batches, device=str(device))
        summary = {
            "state": "complete", "method": "independent_mimo_gan2023",
            "published_performance_reproduced": False,
            "generator_updates": step, "critic_updates": d_steps,
            "checkpoint_exported": "final.pt", "elapsed_seconds": final["elapsed_seconds"],
            "peak_allocated_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
            "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
            "initial_diagnostics": rows[0], "final_diagnostics": rows[-1],
            "export": "export/waveforms.npz", "export_waveforms": result["diagnostics"]["waveforms"],
            "source_hashes": hashes,
        }
        _json(out / "summary.json", summary)
        _json(out / "status.json", summary)
        return summary
    except Exception as exc:
        _json(out / "status.json", {"state": "failed", "error_type": type(exc).__name__,
                                   "error": str(exc), "last_committed_checkpoint": "last.pt"})
        raise
