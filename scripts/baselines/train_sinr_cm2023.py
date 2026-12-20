"""Train SINR-CM jointly across all transmit channels using one fixed input.

Export every channel at the final update in antenna order. Each channel
belongs to the same optimization run. Spectral projection and single-channel
matched-filter evaluation are separate downstream steps.
"""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "1"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import uuid

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from noisenet_revision import sinr_cm2023 as core


@dataclass(frozen=True)
class TrainConfig:
    model: dict = field(default_factory=lambda: core.SINRCMConfig().to_dict())
    steps: int = 10000
    seed: int = 41
    input_seed: int = 41
    device: str = "cpu"
    learning_rate: float = .01
    adam_betas: tuple = (.9, .999)
    adam_eps: float = 1e-8
    history_every: int = 500
    checkpoint_policy: str = "final"
    input_policy: str = "one_fixed_uniform_0_1_joint_input"
    export_policy: str = "all_joint_transmit_channels_no_selection"

    def __post_init__(self):
        core.SINRCMConfig(**self.model)
        for key in ("steps", "history_every"):
            if isinstance(getattr(self,key),bool) or not isinstance(getattr(self,key),int) or getattr(self,key)<1:
                raise ValueError(f"Invalid {key}")
        if self.learning_rate <= 0 or self.adam_eps <= 0 or not np.isfinite([self.learning_rate,self.adam_eps]).all():
            raise ValueError("Invalid Adam parameters")
        if len(self.adam_betas)!=2 or any(not 0<=v<1 for v in self.adam_betas):
            raise ValueError("Invalid Adam betas")
        if self.device not in ("cpu","cuda"):
            raise ValueError("Only CPU and CUDA are supported")
        if self.checkpoint_policy!="final" or self.input_policy!="one_fixed_uniform_0_1_joint_input" or self.export_policy!="all_joint_transmit_channels_no_selection":
            raise ValueError("Only the frozen final/fixed-input/all-channel protocol is supported")

    def to_dict(self):
        # Canonical JSON representation also normalizes tuple/list roundtrips.
        return json.loads(json.dumps(asdict(self),allow_nan=False))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def configuration_hash(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True,allow_nan=False).encode()).hexdigest()


SOURCE_FILES = (Path(__file__).resolve(), Path(core.__file__).resolve())


def sources():
    return {p.name: sha(p) for p in SOURCE_FILES}


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def read_checkpoint(path):
    return torch.load(path,map_location="cpu",weights_only=True)


def check_checkpoint(state,config,hashes):
    if state["config"]!=config or state["config_sha256"]!=configuration_hash(config) or state["source_sha256"]!=hashes:
        raise ValueError("Checkpoint configuration or source conflict")
    if not isinstance(state["updates"],int) or not 0<=state["updates"]<=config["steps"]:
        raise ValueError("Invalid checkpoint count")


def diagnostics(model, fixed):
    model.eval()
    with torch.no_grad():
        raw=model.forward_raw(fixed)
        normalized=core.normalize_phase(raw,model.config.phase_normalization)
        wave=core.phase_to_waveforms(normalized,model.config)
        powers=core.sinr_powers(wave,model.config)
        data={key:float(value.item()) for key,value in powers.items()}
        data["sinr_db"]=float(10*np.log10(data["sinr"]))
        data["printed_eq20_sinr_diagnostic"]=float(core.printed_eq20_diagnostic(wave,model.config).item())
        data["unit_modulus_max_error"]=float((wave.abs()-1).abs().max().item())
        data["raw_abs_max"]=float(raw.abs().max())
        data["raw_abs_min"]=float(raw.abs().min())
        data["raw_span_float64"]=float((raw.double().amax(-1)-raw.double().amin(-1)).max())
        data["normalized_phase_min"]=float(normalized.min())
        data["normalized_phase_max"]=float(normalized.max())
        data["normalized_phase_std"]=float(normalized.std(unbiased=False))
        data["normalized_phase_unique_count"]=int(normalized.unique().numel())
        data["raw_finite"]=bool(torch.isfinite(raw).all())
        grads=[p.grad.detach() for p in model.parameters() if p.grad is not None]
        data["gradient_available"]=bool(grads)
        data["gradient_finite"]=bool(torch.stack([torch.isfinite(g).all() for g in grads]).all()) if grads else True
        data["gradient_abs_max"]=float(torch.stack([g.abs().max() for g in grads]).max()) if grads else 0.
    if not np.isfinite(list(data.values())).all():
        raise FloatingPointError("Nonfinite native diagnostics")
    return data


def optimizer_finite(optimizer):
    moments=[value for state in optimizer.state.values() for key,value in state.items()
             if key in ("exp_avg","exp_avg_sq")]
    return bool(torch.stack([torch.isfinite(value).all() for value in moments]).all()) if moments else True


def export_checkpoint(checkpoint, output):
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).resolve()
    state = read_checkpoint(checkpoint)
    cfg = state["config"]
    hashes = sources()
    check_checkpoint(state, cfg, hashes)
    if state["updates"] != cfg["steps"]:
        raise ValueError("Only the declared final update may be exported")
    if output.exists():
        manifest = read(output / "export.json")
        if (
            manifest["checkpoint"] != checkpoint.name
            or manifest["checkpoint_sha256"] != sha(checkpoint)
            or manifest["config_sha256"] != configuration_hash(cfg)
            or manifest["source_sha256"] != hashes
            or manifest["updates"] != cfg["steps"]
        ):
            raise ValueError("Existing export conflicts with final checkpoint")
        if manifest["artifacts_sha256"] != {"waveforms.npz": sha(output / "waveforms.npz")}:
            raise ValueError("Existing export artifact changed")
        return manifest
    device = torch.device(cfg["device"])
    model = core.SINRCMNetwork(core.SINRCMConfig(**cfg["model"])).to(device)
    model.load_state_dict(state["model"])
    model.eval()
    fixed = state["fixed_input"].to(device)
    with torch.no_grad():
        normalized = model(fixed)
        wave = core.phase_to_waveforms(normalized, model.config)
    raw = wave.cpu().numpy()
    if not np.isfinite(raw).all():
        raise FloatingPointError("Nonfinite export")
    staging = output.with_name(output.name + ".staging-" + uuid.uuid4().hex)
    staging.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(
        staging / "waveforms.npz",
        raw_tx=raw[0],
        raw_joint_tx=raw,
        raw_iq=np.stack([raw[0].real, raw[0].imag], axis=-1),
        normalized_phase=normalized.cpu().numpy(),
        normalized_input=state["fixed_input"].numpy(),
        channel_indices=np.arange(raw.shape[1]),
        joint_group_indices=np.zeros(raw.shape[1], dtype=np.int64),
    )
    manifest = {
        "method": "SINR-CM2023 independent Algorithm1 implementation",
        "paper_doi": core.PAPER_DOI,
        "checkpoint": checkpoint.name,
        "checkpoint_sha256": sha(checkpoint),
        "updates": state["updates"],
        "config": cfg,
        "config_sha256": configuration_hash(cfg),
        "source_sha256": hashes,
        "native_diagnostics": diagnostics(model, fixed),
        "waveforms": raw.shape[1],
        "length": raw.shape[2],
        "joint_groups": 1,
        "input_count": 1,
        "receiver": None,
        "band_projection": False,
        "amplitude_rescaling": False,
        "selection": "All transmit channels from the one fixed-input final joint solution, ordered by antenna index",
        "independent_model_count": 1,
        "independent_training_replicates": 1,
        "downstream_scope": "SISO matched-filter evaluation scores each channel separately after joint spatial MIMO SINR training.",
        "published_performance_reproduced": False,
        "artifacts_sha256": {"waveforms.npz": sha(staging / "waveforms.npz")},
    }
    write(staging / "export.json", manifest)
    os.replace(staging, output)
    return manifest


def train(config: TrainConfig, output, *, resume=False, stop_after=None):
    output = Path(output).resolve()
    if output.exists() and not resume:
        raise FileExistsError("Use a fresh output directory or --resume for a trusted run")
    if resume and not output.is_dir():
        raise FileNotFoundError("Resuming requires an existing run directory")
    cfg = config.to_dict()
    hashes = sources()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    if config.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no silent backend change")
    if stop_after is not None and (
        not isinstance(stop_after, int) or stop_after < 1 or stop_after > config.steps
    ):
        raise ValueError("stop_after must be an absolute positive update <= steps")
    if resume:
        if not (output / "config.json").exists() or read(output / "config.json") != cfg:
            raise ValueError("Existing run configuration conflict")
        if read(output / "manifest.json")["source_sha256"] != hashes:
            raise ValueError("Existing run source conflict")
        if (output / "summary.json").exists():
            summary = read(output / "summary.json")
            if (
                summary["state"] != "complete"
                or summary["updates"] != config.steps
                or summary["source_sha256"] != hashes
                or summary["config_sha256"] != configuration_hash(cfg)
            ):
                raise ValueError("Invalid completed summary")
            export_checkpoint(output / "final.pt", output / "export")
            if summary["export_manifest_sha256"] != sha(output / "export/export.json"):
                raise ValueError("Completed export manifest changed")
            return summary
        if not (output / "last.pt").exists():
            raise RuntimeError("Incomplete initialization: no saved resumable state")
        state = read_checkpoint(output / "last.pt")
        check_checkpoint(state, cfg, hashes)
    else:
        output.mkdir(parents=True, exist_ok=False)
        write(output / "config.json", cfg)
        snapshot = output / "source_snapshot"
        snapshot.mkdir()
        for path in SOURCE_FILES:
            (snapshot / path.name).write_bytes(path.read_bytes())
        write(
            output / "manifest.json",
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "config_sha256": configuration_hash(cfg),
                "source_sha256": hashes,
                "torch_version": torch.__version__,
                "numpy_version": np.__version__,
                "python_version": platform.python_version(),
                "threads": 1,
                "fixed_input_seed": config.input_seed,
                "scope": "One joint MIMO design uses a fixed input. All channels are exported at the final update.",
            },
        )
        state = None
    torch.manual_seed(config.seed)
    device = torch.device(config.device)
    model = core.SINRCMNetwork(core.SINRCMConfig(**config.model)).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate, betas=tuple(config.adam_betas), eps=config.adam_eps
    )
    fixed = core.fixed_input(model.config, config.input_seed).to(device)
    history = []
    updates = 0
    elapsed = 0.0
    if state is not None:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        if not torch.equal(fixed.cpu(), state["fixed_input"]):
            raise ValueError("Fixed input provenance mismatch")
        updates = state["updates"]
        history = state["history"]
        elapsed = state["elapsed_seconds"]
        torch.set_rng_state(state["torch_rng_cpu"])
        if config.device == "cuda":
            torch.cuda.set_rng_state_all(state["torch_rng_cuda"])
        steps = {int(v["step"]) for v in optimizer.state.values()}
        if updates and steps != {updates}:
            raise ValueError("Optimizer update counters conflict")
    started = time.perf_counter()

    def checkpoint():
        return {
            "config": cfg,
            "config_sha256": configuration_hash(cfg),
            "source_sha256": hashes,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "fixed_input": fixed.detach().cpu(),
            "updates": updates,
            "history": history,
            "elapsed_seconds": elapsed + time.perf_counter() - started,
            "torch_rng_cpu": torch.get_rng_state(),
            "torch_rng_cuda": torch.cuda.get_rng_state_all() if config.device == "cuda" else [],
        }

    def log():
        if history and history[-1]["updates"] == updates:
            return
        history.append(
            {
                "updates": updates,
                **diagnostics(model, fixed),
                "optimizer_moments_finite": optimizer_finite(optimizer),
            }
        )
        write(output / "history.json", history)
        with (output / "history.csv").open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0]))
            writer.writeheader()
            writer.writerows(history)

    if state is None:
        log()
        save(output / "initial.pt", checkpoint())
        save(output / "last.pt", checkpoint())
    target = min(config.steps, stop_after if stop_after is not None else config.steps)
    try:
        while updates < target:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            raw = model.forward_raw(fixed)
            normalized = core.normalize_phase(raw, model.config.phase_normalization)
            if model.config.phase_normalization == "minmax_joint" and bool(
                (normalized.amax(-1) == normalized.amin(-1)).any()
            ):
                raise FloatingPointError("Degenerate constant joint phase-normalization span")
            loss = core.inverse_sinr_loss(core.phase_to_waveforms(normalized, model.config), model.config)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite loss")
            loss.backward()
            if not bool(
                torch.stack(
                    [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                ).all()
            ):
                raise FloatingPointError("Nonfinite gradient")
            optimizer.step()
            updates += 1
            if not optimizer_finite(optimizer):
                raise FloatingPointError("Nonfinite Adam moment state after update")
            if not bool(torch.stack([torch.isfinite(p).all() for p in model.parameters()]).all()):
                raise FloatingPointError("Nonfinite model parameter after update")
            if updates % config.history_every == 0 or updates == config.steps:
                log()
                save(output / "last.pt", checkpoint())
                write(
                    output / "status.json",
                    {
                        "state": "running",
                        "updates": updates,
                        "total_updates": config.steps,
                        "native_inverse_sinr": history[-1]["inverse_sinr"],
                        "wall_seconds": elapsed + time.perf_counter() - started,
                    },
                )
                print(
                    json.dumps(
                        {
                            "updates": updates,
                            "inverse_sinr": history[-1]["inverse_sinr"],
                            "sinr_db": history[-1]["sinr_db"],
                        }
                    ),
                    flush=True,
                )
        # An interruption does not create an off-schedule diagnostic or alter RNG.
        save(output / "last.pt", checkpoint())
        if updates < config.steps:
            write(
                output / "status.json",
                {"state": "partial", "updates": updates, "total_updates": config.steps},
            )
            return {"state": "partial", "updates": updates}
        if sources() != hashes:
            raise RuntimeError("Source changed during training")
        if (output / "final.pt").exists():
            final = read_checkpoint(output / "final.pt")
            check_checkpoint(final, cfg, hashes)
            if final["updates"] != updates or any(
                not torch.equal(v.cpu(), final["model"][k].cpu()) for k, v in model.state_dict().items()
            ):
                raise ValueError("Final checkpoint conflicts with current last state")
        else:
            save(output / "final.pt", checkpoint())
        export = export_checkpoint(output / "final.pt", output / "export")
        summary = {
            "state": "complete",
            "updates": updates,
            "source_sha256": hashes,
            "config_sha256": configuration_hash(cfg),
            "checkpoint_exported": "final.pt",
            "parameters": sum(p.numel() for p in model.parameters()),
            "elapsed_seconds": elapsed + time.perf_counter() - started,
            "native_initial": history[0],
            "native_final": history[-1],
            "export_waveforms": model.config.transmit_antennas,
            "export_groups": 1,
            "independent_training_runs": 1,
            "published_performance_reproduced": False,
            "export_manifest_sha256": sha(output / "export/export.json"),
            "FSC_scope": "No native FSC; short FSC uses the same exported joint waveforms with common downstream processing.",
        }
        write(output / "summary.json", summary)
        write(output / "status.json", summary)
        return summary
    except Exception as exc:
        write(
            output / "failure.json",
            {
                "state": "failed",
                "updates": updates,
                "exception": type(exc).__name__,
                "numerical_failure": isinstance(exc, FloatingPointError),
                "source_sha256": hashes,
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, choices=[16, 247, 2457], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--history-every", type=int, default=500)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--resume", action="store_true",
                        help="Continue a trusted local run with the same settings")
    parser.add_argument(
        "--phase-normalization", choices=["minmax_joint", "modulo_one"], default="minmax_joint"
    )
    args = parser.parse_args()
    config = TrainConfig(
        model=core.SINRCMConfig(
            length=args.length, phase_normalization=args.phase_normalization
        ).to_dict(),
        steps=args.steps,
        seed=args.seed,
        input_seed=args.seed,
        device=args.device,
        history_every=args.history_every,
    )
    result = train(config, args.output, resume=args.resume, stop_after=args.stop_after)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
