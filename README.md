# NoiseNet-CFLF

**Joint transmit waveform and receive filter design for pulsed noise radar**

NoiseNet generates a transmit waveform and its associated receive filter in one forward pass. The composite focusing loss function (CFLF) minimizes the expected range focusing error under receiver noise. Two optional terms address Doppler shifts and interference between co-site waveforms.

[Training and evaluation](docs/CORE_REPRODUCTION.md) · [Baseline methods](docs/BASELINES.md) · [Reported results](results/README.md) · [MIT license](LICENSE)

## Choose a mode

| Mode | P4 phase prior | Doppler weight | Diversity weight | Intended use |
|:-----|:--------------:|---------------:|-----------------:|:-------------|
| P | Yes | 0 | 0 | Noise-aware focusing with a structured prior |
| S | No | 0 | 0 | Focusing without a prior, with independent runs for co-site candidates |
| SM | No | 0 | 1 | Multiple candidate pairs from one model |
| V | No | 2 | 0 | Power retention at the true target delay under Doppler shifts |
| VM | No | 2 | 1 | Doppler tolerance and multiple candidate pairs |

For co-site operation, test each waveform against the other receivers in both directions. A different input seed can produce a new candidate, but it does not guarantee separation. Save the weights and seeds for the pairs that pass screening.

## Run a small example

Use Python 3.10 and PyTorch 2.6.0. From the repository root, these PowerShell commands set up a CPU environment. On Linux or macOS, activate the environment with `source .venv/bin/activate` in place of the second command.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
```

For a CUDA 12.4 installation, replace `/whl/cpu` with `/whl/cu124` in the PyTorch command. A compatible existing environment also works.

```powershell
python -m noisenet_revision.cli train configs/smoke/cpu_2step.json outputs/cpu_smoke
python scripts/evaluate_pairs.py outputs/cpu_smoke/waveforms.npz --output outputs/cpu_smoke/refined.json --doppler --doppler-points 5 --doppler-shape-count 1
```

This example trains a 17-sample model for two updates. It writes the paired signals to `waveforms.npz` and the refined-delay metrics to `refined.json`. The example checks the pipeline. For a full test run, use `python -m pytest -q`.

## Reproduce the experiments

The [15 paper configurations](configs/paper/) cover five modes at 247 samples, 247 samples with frequency-stopband constraints (FSC), and 2457 samples. Each uses 10,000 updates. Use these JSON files explicitly because the historical Python defaults differ. Full training is intended for a CUDA GPU.

```powershell
python -m noisenet_revision.cli train configs/paper/247_SM.json outputs/247_SM
```

The [reproduction guide](docs/CORE_REPRODUCTION.md) explains checkpoint selection, waveform export, the 14-group ablation, and the input populations for each metric. The release includes training code and configurations. It excludes pretrained weights and raw hardware recordings. Resume training only from trusted local runs because some optimizers restore serialized Python state.

- **Focusing.** Use `scripts/evaluate_pairs.py` for the 32-fold refined delay grid. The high-noise and low-noise means cover reference levels 0–15 dB and 16–30 dB, respectively. The overall mean gives equal weight to all 31 levels. The CLI's `evaluate` subcommand is an integer-grid diagnostic.
- **Doppler.** The full evaluation spans 401 frequencies from −5.3 to +5.3 kHz. Enable the delay–Doppler search described in the guide to reproduce the worst tested sidelobe ratio.
- **Co-site separation.** A compatible pair must keep both directed cross-response peaks strictly below −13.26 dB. Class 2 uses ten independent optimizations. Class 3 reports the mean over five batches of ten candidates. Class 1 has no candidate-library score.

## Results and implementation details

The [results directory](results/) contains machine-readable tables for 27 methods across the three cases, including per-noise-level errors. The [supplementary configurations](docs/SUPPLEMENTARY_CONFIGS.md) cover the normalization study and the 600-sample hardware experiment. The measured results come from a static AD9361 loopback. The Doppler sweep of the recording used digital replay.

The [baseline guide](docs/BASELINES.md) documents the comparison settings and implementation choices. See [sources and third-party notices](docs/THIRD_PARTY_NOTICES.md) for attribution and scope.

## Citation

YuFan Cai, Jing-Yuan Wang, Yuki Yoshimoto, YuCheng Huang, Nur Mohammad Farda, and Josaphat Tetuko Sri Sumantyo, “NoiseNet-CFLF: Waveform Generation for Improved Range Focusing in Pulsed Noise Radar,” accepted for publication in *IEEE Access*.

## License

The authors' code is available under the [MIT License](LICENSE). The paper and third-party materials retain their own licenses.
