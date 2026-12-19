from dataclasses import dataclass, field, asdict
import hashlib
import json
from pathlib import Path


@dataclass
class Experiment:
    name: str = "short_S"
    length: int = 247
    fs_hz: float = 245.6e6
    amplitude_limit: float = 2000.0
    stopbands_hz: list = field(default_factory=list)
    architecture: str = "noisenet"
    prior: str = "none"
    freeze_transmit: bool = False
    direct_initialization: str = "legacy"
    seed: int = 0
    steps: int = 100000
    batch_size: int = 8
    learning_rate: float = 0.001
    doppler_weight: float = 0.0
    diversity_weight: float = 0.0
    diversity_mode: str = "symmetric"
    doppler_limit_hz: float = 5300.0
    doppler_fft_reference: int = 2000001
    receive_bandlimited: bool = True
    noise_db: list = field(default_factory=lambda: list(range(31)))
    validation_every: int = 500
    validation_inputs: int = 4
    validation_noise_per_level: int = 4
    export_inputs: int = 20
    direct_bank_size: int = 1
    device: str = "cuda"
    cpu_threads: int = 4
    compact_width: int = 128
    gradient_clip: float = 10.0
    noise_objective: str = "exact"
    amp: bool = False
    evaluation_mc_trials: int = 0
    evaluation_doppler_points: int = 101
    note: str = "Corrected implementation; results are not the original manuscript results."

    def validate(self):
        if self.length < 3 or self.fs_hz <= 0 or self.amplitude_limit <= 0:
            raise ValueError("Invalid physical configuration")
        if self.architecture not in {"noisenet", "compact_mlp", "direct"}:
            raise ValueError("Unknown architecture")
        if not isinstance(self.freeze_transmit, bool):
            raise ValueError("freeze_transmit must be a boolean")
        if self.freeze_transmit and self.architecture != "direct":
            raise ValueError("freeze_transmit is supported only for architecture=direct")
        if self.direct_initialization not in {"legacy", "gaussian"}:
            raise ValueError("Unknown direct initialization")
        if self.direct_initialization == "gaussian" and (
                self.architecture != "direct" or self.prior != "none"):
            raise ValueError("Gaussian initialization requires architecture=direct and prior=none")
        if self.prior not in {"none", "p4"}:
            raise ValueError("Unknown prior")
        if self.diversity_mode not in {"symmetric", "legacy_first", "paper_second"}:
            raise ValueError("Unknown diversity normalization")
        if self.noise_objective not in {"exact", "monte_carlo", "noiseless"}:
            raise ValueError("Unknown noise objective evaluation")
        if min(self.steps, self.batch_size, self.validation_every,
               self.validation_inputs, self.validation_noise_per_level, self.export_inputs) < 1:
            raise ValueError("Counts must be positive")
        if not self.noise_db or min(self.doppler_weight, self.diversity_weight) < 0:
            raise ValueError("Invalid loss settings")
        if self.architecture == "direct" and self.diversity_weight and self.direct_bank_size < 2:
            raise ValueError("Diversity needs at least two directly optimized pairs")
        for low, high in self.stopbands_hz:
            if not 0 <= low < high <= self.fs_hz / 2:
                raise ValueError("Stopbands must lie within the Nyquist interval")
        return self

    def dict(self):
        return asdict(self)

    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def load(cls, path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8-sig"))).validate()
