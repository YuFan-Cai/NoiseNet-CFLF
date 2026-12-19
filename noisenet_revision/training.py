"""Seeded training, explicit validation, atomic checkpoints and numerical exports."""
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import torch

from .config import Experiment
from .models import make_model
from .physics import (system_mask, constrain_pair, focusing_error,
                      doppler_similarity, diversity_penalty,
                      expected_focusing_error, validation_checks)


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def save_checkpoint(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def implementation_hashes():
    root = Path(__file__).parent
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ["config.py", "models.py", "physics.py", "training.py", "baselines.py"]}


def device_for(config):
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; set device=cpu explicitly for a CPU run")
    return torch.device(config.device)


def frequencies_for(config, device):
    spacing = config.fs_hz / config.doppler_fft_reference
    count = math.floor(config.doppler_limit_hz / spacing)
    return torch.arange(-count, count + 1, device=device, dtype=torch.float32) * spacing


def sample_pairs(model, config, size, generator, device, second=False, indices=None):
    if config.architecture == "direct":
        if indices is None:
            indices = torch.randint(model.count, (size,), generator=generator, device=device)
        elif second:
            offset = torch.randint(1, model.count, (size,), generator=generator, device=device)
            indices = (indices + offset) % model.count
        return (*model(indices), indices)
    latent = torch.randn(size, config.length, generator=generator, device=device)
    with torch.autocast(device_type=device.type, dtype=torch.float16,
                        enabled=config.amp and device.type == "cuda"):
        a, b = model(latent)
    return a, b, None


def objective(model, config, mask, frequencies, generator, size, rho=None, exact=None):
    device = mask.device
    a, b, indices = sample_pairs(model, config, size, generator, device)
    tx, rx = constrain_pair(a, b, mask, config.amplitude_limit, config.receive_bandlimited)
    if exact is None:
        exact = config.noise_objective == "exact"
    if config.noise_objective == "noiseless":
        # Explicit zero-noise design; rho=0 dB would mean strong noise instead.
        # This takes priority over validate()'s exact=True evaluation request.
        focus = focusing_error(tx, rx, noise=None).mean()
    elif exact:
        focus = expected_focusing_error(tx, rx, config.noise_db, config.amplitude_limit).mean()
    else:
        if rho is None:
            levels = torch.tensor(config.noise_db, device=device, dtype=torch.float32)
            rho = levels[torch.randint(len(levels), (size,), generator=generator, device=device)]
        rho = torch.as_tensor(rho, device=device, dtype=torch.float32)
        noise = torch.complex(torch.randn(tx.shape, generator=generator, device=device),
                              torch.randn(tx.shape, generator=generator, device=device)) / math.sqrt(2)
        noise = noise * (config.amplitude_limit * 10 ** (-rho[:, None] / 20))
        focus = focusing_error(tx, rx, noise).mean()
    doppler = (1 - doppler_similarity(tx, frequencies, config.fs_hz)).sum(-1).mean() \
        if config.doppler_weight else focus.new_zeros(())
    diversity = focus.new_zeros(())
    if config.diversity_weight:
        a2, b2, _ = sample_pairs(model, config, size, generator, device, True, indices)
        tx2, _ = constrain_pair(a2, b2, mask, config.amplitude_limit, config.receive_bandlimited)
        diversity = diversity_penalty(tx, tx2, config.diversity_mode).mean()
    loss = focus + config.doppler_weight * doppler + config.diversity_weight * diversity
    return loss, {"focus": focus, "doppler_sum": doppler, "diversity": diversity}


@torch.no_grad()
def validate(model, config, mask, frequencies):
    model.eval()
    if config.architecture == "direct":
        # A finite optimized bank has no unseen random inputs. Evaluate every
        # member and every distinct ordered pair, rather than repeatedly
        # selecting a small random subset for checkpoint selection.
        indices = torch.arange(model.count, device=mask.device)
        a, b = model(indices)
        tx, rx = constrain_pair(a, b, mask, config.amplitude_limit, config.receive_bandlimited)
        focus = (focusing_error(tx, rx, noise=None).mean()
                 if config.noise_objective == "noiseless" else
                 expected_focusing_error(tx, rx, config.noise_db, config.amplitude_limit).mean())
        doppler = (1 - doppler_similarity(tx, frequencies, config.fs_hz)).sum(-1).mean() \
            if config.doppler_weight else focus.new_zeros(())
        diversity = focus.new_zeros(())
        if config.diversity_weight:
            energy = tx.abs().square().sum(-1)
            unit = tx / energy.sqrt().unsqueeze(-1)
            pair_loss = (unit @ unit.conj().transpose(-1, -2)).abs().square()
            if config.diversity_mode == "legacy_first":
                pair_loss = pair_loss * (energy[None, :] / energy[:, None])
            elif config.diversity_mode == "paper_second":
                pair_loss = pair_loss * (energy[:, None] / energy[None, :])
            distinct = ~torch.eye(model.count, device=mask.device, dtype=torch.bool)
            diversity = pair_loss[distinct].mean()
        loss = focus + config.doppler_weight * doppler + config.diversity_weight * diversity
        return {"objective": float(loss), "focus": float(focus),
                "doppler_sum": float(doppler), "diversity": float(diversity)}
    generator = torch.Generator(device=mask.device).manual_seed(170000 + config.seed)
    # Fixed held-out generator inputs; noiseless training selects by the zero-noise
    # objective, while exact/MC noise training selects by exact noise expectation.
    loss, terms = objective(model, config, mask, frequencies, generator,
                            config.validation_inputs, exact=True)
    return {"objective": float(loss), **{key: float(value) for key, value in terms.items()}}


@torch.no_grad()
def export_pairs(model, config, mask, output_dir):
    model.eval()
    generator = torch.Generator(device=mask.device).manual_seed(270000 + config.seed)
    count = config.direct_bank_size if config.architecture == "direct" else config.export_inputs
    all_tx, all_rx = [], []
    for start in range(0, count, config.batch_size):
        size = min(config.batch_size, count - start)
        indices = torch.arange(start, start + size, device=mask.device) \
            if config.architecture == "direct" else None
        a, b, _ = sample_pairs(model, config, size, generator, mask.device, indices=indices)
        tx, rx = constrain_pair(a, b, mask, config.amplitude_limit, config.receive_bandlimited)
        all_tx.append(tx.cpu().numpy())
        all_rx.append(rx.cpu().numpy())
    np.savez_compressed(Path(output_dir) / "waveforms.npz", tx=np.concatenate(all_tx),
                        rx=np.concatenate(all_rx), mask=mask.cpu().numpy(),
                        seed=config.seed, fs_hz=config.fs_hz,
                        amplitude_limit=config.amplitude_limit,
                        sampling="finite_optimized_bank" if config.architecture == "direct"
                        else "different_inputs_one_model_not_independent_training_runs")


@torch.no_grad()
def preserve_direct_initialization(model, config, mask, output_dir):
    """Save and verify the untrained pair, before loading any resumed weights."""
    if config.architecture != "direct":
        return None
    output_dir = Path(output_dir)
    path = output_dir / "initial_waveforms.npz"
    raw_tx, raw_rx = model(torch.arange(model.count, device=mask.device))
    tx, rx = constrain_pair(raw_tx, raw_rx, mask, config.amplitude_limit,
                            config.receive_bandlimited)
    arrays = {key: value.detach().cpu().numpy() for key, value in
              {"raw_tx": raw_tx, "raw_rx": raw_rx, "tx": tx, "rx": rx}.items()}
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["config_sha256"]) != config.fingerprint() or any(
                    not np.array_equal(saved[key], value) for key, value in arrays.items()):
                raise ValueError("Saved direct initialization differs from the current configuration")
    else:
        if (output_dir / "last.pt").exists():
            raise ValueError("Cannot resume direct run without its saved initialization")
        np.savez_compressed(path, **arrays, mask=mask.cpu().numpy(),
                            config_sha256=config.fingerprint(),
                            direct_initialization=config.direct_initialization,
                            prior=config.prior, seed=config.seed)
    return {"file": path.name, "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "config_sha256": config.fingerprint(),
            "arrays": {key: {"sha256": hashlib.sha256(value.tobytes()).hexdigest(),
                             "shape": list(value.shape), "dtype": str(value.dtype)}
                       for key, value in arrays.items()}}


def train(config, output_dir, resume=True, stop_after=None):
    config.validate()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "complete.json").exists():
        stored = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
        if stored != config.dict():
            raise ValueError("Completed output belongs to a different configuration")
        metadata = json.loads((output_dir / "metadata.json").read_text(encoding="utf-8"))
        if metadata["implementation_sha256"] != implementation_hashes():
            raise ValueError("Completed output belongs to an earlier implementation; use a fresh directory")
        initial = metadata.get("initial_waveforms")
        if initial and hashlib.sha256((output_dir / initial["file"]).read_bytes()).hexdigest() != initial["file_sha256"]:
            raise ValueError("Completed output has a changed direct initialization artifact")
        return json.loads((output_dir / "complete.json").read_text(encoding="utf-8"))
    if (output_dir / "config.json").exists():
        stored = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
        if stored != config.dict():
            raise ValueError("Output directory already belongs to a different configuration")
    write_json(output_dir / "config.json", config.dict())
    device = device_for(config)
    # CUDA optimizer intermediates may outlive a run until cyclic garbage
    # collection even after model/optimizer references have been released.
    # Collect before allocating the next model and resetting its peak counter.
    # Keep the CUDA allocator cache available for reuse.
    gc.collect()
    torch.set_num_threads(config.cpu_threads)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
        torch.cuda.reset_peak_memory_stats(device)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    model = make_model(config).to(device)
    optimizer = torch.optim.RAdam(model.parameters(), lr=config.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and device.type == "cuda", init_scale=128)
    generator = torch.Generator(device=device).manual_seed(config.seed + 10000)
    mask = system_mask(config.length, config.fs_hz, config.stopbands_hz, device=device)
    # A disabled Doppler term never consumes a grid, even at validation.
    frequencies = frequencies_for(config, device) if config.doppler_weight else None
    initial_waveforms = preserve_direct_initialization(model, config, mask, output_dir)
    code_hashes = implementation_hashes()
    metadata = {"config_sha256": config.fingerprint(), "implementation_sha256": code_hashes,
                "torch": torch.__version__, "python": platform.python_version(),
                "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                "parameter_count": sum(p.numel() for p in model.parameters()),
                "trainable_parameter_count": sum(p.numel() for p in model.parameters() if p.requires_grad),
                "freeze_transmit": config.freeze_transmit,
                "transmit_optimization": "fixed initialized direct waveform; receive variables train; shared final band/peak constraints remain active"
                                         if config.freeze_transmit else "joint transmit and receive training",
                "checkpoint_selection": "minimum full finite-bank composite objective" if config.architecture == "direct"
                                        else "minimum fixed-seed held-out composite objective",
                "checkpoint_includes_initialization": True,
                "validation_steps": "0, 1, every validation_every updates, and the final update",
                "design_objective": "zero-noise focusing" if config.noise_objective == "noiseless"
                                    else "noisy focusing expectation",
                "noise_objective": config.noise_objective,
                "direct_initialization": config.direct_initialization,
                "initial_waveforms": initial_waveforms,
                "precision": {"amp": config.amp, "matmul_tf32": False, "cudnn_tf32": False},
                "validation_scope": {"members": config.direct_bank_size,
                                     "diversity_pairs": config.direct_bank_size * (config.direct_bank_size - 1)
                                        if config.diversity_weight else 0,
                                     "sampling": "all finite-bank members and distinct ordered pairs"}
                                    if config.architecture == "direct" else
                                    {"inputs": config.validation_inputs, "sampling": "fixed held-out Gaussian inputs"},
                "amplitude_constraint": "final band-projected transmit peak",
                "noise_model": "zero receiver noise during design; noisy evaluation levels remain configured"
                               if config.noise_objective == "noiseless" else
                               "proper iid complex Gaussian before effective receive filter",
                "legacy_result_reproduction": False}
    step, best, elapsed_before = 0, float("inf"), 0.0
    attempts, amp_skipped_updates = 0, 0
    last_path = output_dir / "last.pt"
    if last_path.exists():
        if not resume:
            raise ValueError("Existing checkpoint; use resume or a fresh output directory")
        # This checkpoint is produced by this program, not an external pickled model.
        saved = torch.load(last_path, map_location=device, weights_only=False)
        if saved["config_sha256"] != config.fingerprint() or saved["implementation_sha256"] != code_hashes:
            raise ValueError("Refusing to resume after configuration/implementation changes")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        generator.set_state(saved["generator_state"].cpu())
        torch.set_rng_state(saved["torch_rng"].cpu())
        if device.type == "cuda":
            torch.cuda.set_rng_state_all([s.cpu() for s in saved["cuda_rng"]])
        step, best, elapsed_before = saved["step"], saved["best"], saved["elapsed_seconds"]
        attempts, amp_skipped_updates = saved["attempts"], saved["amp_skipped_updates"]
    write_json(output_dir / "metadata.json", metadata)
    started = time.perf_counter()
    end_step = config.steps if stop_after is None else min(config.steps, step + stop_after)

    def checkpoint():
        save_checkpoint(last_path, {"config_sha256": config.fingerprint(),
                                    "implementation_sha256": code_hashes,
                                    "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                                    "scaler": scaler.state_dict(),
                                    "generator_state": generator.get_state(),
                                    "torch_rng": torch.get_rng_state(),
                                    "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
                                    "step": step, "best": best,
                                    "attempts": attempts, "amp_skipped_updates": amp_skipped_updates,
                                    "elapsed_seconds": elapsed_before + time.perf_counter() - started})

    def log_validation(scores, train_objective=None, gradient_norm=None):
        elapsed = elapsed_before + time.perf_counter() - started
        row = {"step": step, "elapsed_seconds": elapsed, "train_objective": train_objective,
               "attempts": attempts, "amp_skipped_updates": amp_skipped_updates,
               "gradient_norm_before_clip": gradient_norm,
               **{"validation_" + k: v for k, v in scores.items()}}
        log_path = output_dir / "history.csv"
        new_log = not log_path.exists()
        with log_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if new_log:
                writer.writeheader()
            writer.writerow(row)
        return elapsed

    try:
        if not last_path.exists():
            # Initialization competes under exactly the same validation objective
            # as every later candidate. validate owns its RNG; do not evaluate a
            # training loss or consume the training generator at step zero.
            scores = validate(model, config, mask, frequencies)
            best = scores["objective"]
            if not math.isfinite(best):
                raise FloatingPointError("Nonfinite initial validation objective")
            save_checkpoint(output_dir / "best.pt", {"model": model.state_dict(),
                                                     "step": 0, "validation": scores,
                                                     "config": config.dict()})
            log_validation(scores)
            checkpoint()
        while step < end_step:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with validation_checks(False):
                loss, terms = objective(model, config, mask, frequencies, generator, config.batch_size)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite training objective")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip,
                                                       error_if_nonfinite=not scaler.is_enabled())
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            attempts += 1
            if scaler.is_enabled() and scaler.get_scale() < old_scale:
                amp_skipped_updates += 1
                if amp_skipped_updates > 100:
                    raise FloatingPointError("Repeated AMP overflow; use full precision")
                continue
            step += 1
            if step == 1 or step % config.validation_every == 0 or step == config.steps:
                scores = validate(model, config, mask, frequencies)
                if scores["objective"] < best:
                    best = scores["objective"]
                    save_checkpoint(output_dir / "best.pt", {"model": model.state_dict(),
                                                             "step": step, "validation": scores,
                                                             "config": config.dict()})
                elapsed = log_validation(scores, float(loss),
                                         float(grad_norm) if bool(torch.isfinite(grad_norm)) else None)
                checkpoint()
                status = {"state": "training", "name": config.name, "seed": config.seed,
                          "step": step, "target_steps": config.steps, "best_validation": best,
                          "elapsed_seconds": elapsed,
                          "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}
                write_json(output_dir / "status.json", status)
                print(json.dumps(status), flush=True)
        if step < config.steps:
            # A requested stop at a completed-update boundary does not introduce
            # an extra validation/checkpoint-selection opportunity.
            checkpoint()
            return {"state": "checkpointed", "step": step, "target_steps": config.steps}
        best_state = torch.load(output_dir / "best.pt", map_location=device, weights_only=True)
        model.load_state_dict(best_state["model"])
        export_pairs(model, config, mask, output_dir)
        result = {"state": "complete", "steps": step, "best_step": best_state["step"],
                  "attempts": attempts, "amp_skipped_updates": amp_skipped_updates,
                  "validation": best_state["validation"],
                  "elapsed_seconds": elapsed_before + time.perf_counter() - started,
                  "parameter_count": metadata["parameter_count"],
                  "trainable_parameter_count": metadata["trainable_parameter_count"],
                  "freeze_transmit": metadata["freeze_transmit"],
                  "peak_gpu_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0}
        write_json(output_dir / "complete.json", result)
        write_json(output_dir / "status.json", result)
        # A completed run keeps its best weights and exported pairs. The optimizer
        # checkpoint is only needed while a run is unfinished (large for L=2457).
        last_path.unlink()
        # torch.save's temporary pickler classes can retain underlying CUDA
        # storages in Python cycles even after tensor wrappers are released.
        # Break those cycles while this run's model is still in scope, so the
        # ordinary references can release its storage when this function exits.
        gc.collect()
        return result
    except BaseException as exc:
        # Never serialize possibly half-applied optimizer updates or consumed
        # random samples. Keep the last known safe checkpoint for exact replay.
        write_json(output_dir / "status.json", {"state": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                                "step": step, "error": str(exc)})
        raise
