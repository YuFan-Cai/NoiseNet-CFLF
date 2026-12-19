# NoiseNet-CFLF

**Waveform Generation for Improved Range Focusing in Pulsed Noise Radar**

Accepted for publication in *IEEE Access* · [DOI 10.1109/ACCESS.2026.3766689](https://doi.org/10.1109/ACCESS.2026.3766689)

[Quick start](#quick-start) · [Pretrained models](#pretrained-models) · [Results](#selected-results) · [Reproduction guide](docs/CORE_REPRODUCTION.md) · [Citation](#citation)

NoiseNet generates a transmit waveform and its receive filter together. The composite focusing loss function (CFLF) minimizes the expected focusing error under receiver noise. Two optional terms help preserve the response at the target delay as Doppler shifts vary and separate waveforms transmitted at the same site.

![A shared network produces two phase vectors. Spectral projection and normalization yield the transmit waveform x and receive template g.](docs/figures/architecture.png)

## Quick start

**Run a paper experiment on CPU.** The example uses two pretrained NoiseNet-SM models to test how frequency-stopband constraints (FSC) affect waveform separation. It requires no training or additional data downloads.

Use Python 3.10 in a fresh environment. From the repository root, run these commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . --no-deps
python scripts/demo_pretrained.py
```

On Linux, activate the environment with `source .venv/bin/activate`. For the CUDA 12.4 build, replace `/whl/cpu` with `/whl/cu124` in the PyTorch command.

Each model generates five batches of ten waveform–receiver pairs from the same 50 input seeds. In each batch, Q₁₀ is the percentage of candidates in the largest mutually compatible group. Both directed interference peaks must fall strictly below −13.26 dB on the 32-fold refined delay grid. A singleton scores zero.

| 247-sample NoiseNet-SM | Compatible pairs per batch, out of 10 | Mean Q₁₀ |
|:---|:---|---:|
| [Without stopbands](results/table_III_247.csv) | 8, 9, 10, 8, 8 | **86%** |
| [With stopbands](results/table_III_247_FSC.csv) | 2, 2, 2, 2, 2 | **20%** |

The script writes both signal banks and `compatibility.json` to `outputs/pretrained/`. The report lists the selected indices and directed peak ratios for each batch. The results above use the supplied checkpoints and seeds.

## Pretrained models

The [five 247-sample checkpoints](pretrained/) cover P, S and SM without stopbands and P and SM with stopbands (19.6 MB total). All use a 245.6 MHz sampling rate. The two FSC models exclude 40–50 MHz and 100–105 MHz on both sides of zero frequency.

| Mode | Purpose | Without stopbands | With stopbands |
|:---|:---|:---:|:---:|
| P | Focus under receiver noise with a P4 phase prior | [247_P.pt](pretrained/247_P.pt) | [247_FSC_P.pt](pretrained/247_FSC_P.pt) |
| S | Focus without a prior and obtain additional pairs through independent training runs | [247_S.pt](pretrained/247_S.pt) | — |
| SM | Generate multiple candidates from a single trained model | [247_SM.pt](pretrained/247_SM.pt) | [247_FSC_SM.pt](pretrained/247_FSC_SM.pt) |

To generate one waveform and its receiver, choose a checkpoint and the JSON file with the same name.

```bash
python scripts/export_pairs.py configs/paper/247_FSC_P.json pretrained/247_FSC_P.pt outputs/pair.npz --device cpu --count 1
python scripts/evaluate_pairs.py outputs/pair.npz --output outputs/pair.json
```

The NPZ stores complex arrays `tx` and `rx`. Use `tx[i]` with `rx[i]` for focusing. For co-site screening, test each waveform against the other receivers in both directions. [The model guide](pretrained/README.md) explains how to regenerate the 1,001-pair focusing population and reproduce the table means.

## Selected results

### Range focusing under receiver noise

Across 31 equally weighted reference noise levels, NoiseNet-P gave its largest improvement over P4 in the 247-sample FSC case. Lower mean Ω₃₂ indicates a smaller focusing error.

| Simulation | P4 | NoiseNet-P | Reduction |
|:---|---:|---:|---:|
| 247 samples | 37.334 | 36.245 | 2.92% |
| 247 samples with FSC | 49.120 | 40.672 | **17.20%** |
| 2,457 samples | 36.432 | 36.178 | 0.70% |

The [full-precision results](results/comparison_81_rows_full_precision.csv) cover 27 methods in each case. The [per-level results](results/noise_levels_81_methods_cases.csv) show how the differences vary with noise.

### Doppler tolerance

At each of 401 Doppler frequencies, we average the linear power ratios at the true target delay across waveform–receiver pairs. The lowest mean ratio determines the loss in dB.

For 2,457 samples, the loss fell from **0.0391 dB** for S to **0.0136 dB** for V. With diversity enabled, the loss fell from **0.0430 dB** for SM to **0.0167 dB** for VM. Both improvements came with higher zero-Doppler focusing error. See [Table III(C)](results/table_III_2457.csv).

<p align="center">
  <img src="docs/figures/doppler_maps.png" width="650" alt="Delay–Doppler power maps for LFM, P, S and V. The LFM ridge shifts in delay. Mode V retains more power near zero delay than S.">
</p>

The dashed lines mark the ±5.3 kHz design interval. The wider plot shows how the responses evolve beyond that interval.

### Hardware loopback

<p align="center">
  <img src="docs/figures/S_cross_receiver.png" width="620" alt="The same AD9361 loopback echo focuses with its associated S receiver and shows a much weaker response with an independently trained S receiver.">
</p>

Both panels use the same static AD9361 recording after coherent averaging over 16 windows. Switching to an independently trained S receiver suppresses the main peak. The experiment used 600 samples at 60 MHz with a 20 MHz digital passband. [Table IV](results/table_IV_hardware_loopback.csv) also reports a digital Doppler replay of the static recording.

## Training and evaluation

The [15 paper configurations](configs/paper/) cover five modes in three cases. V adds a Doppler penalty to S. VM combines the Doppler and diversity penalties. Each full run uses 10,000 updates on a CUDA GPU.

```bash
python -m noisenet_revision.cli train configs/paper/247_SM.json outputs/247_SM
```

- [Reproduction guide](docs/CORE_REPRODUCTION.md) — training, checkpoint selection, 14-group ablation, and refined-delay metrics.
- [Baseline implementations](docs/BASELINES.md) — conventional and learned comparisons, commands, and implementation choices.
- [Supplementary configurations](docs/SUPPLEMENTARY_CONFIGS.md) — normalization and band-limited hardware settings.
- [Result tables](results/README.md) — all 14 CSV files and the evaluation conventions.

Use `scripts/evaluate_pairs.py` for the paper's 32-fold refined delay grid. The CLI `evaluate` subcommand uses integer delays. Run `python -m pytest -q` to test the implementation and the published examples. Resume training only from trusted runs because optimizer checkpoints can contain serialized Python objects.

## Citation

YuFan Cai, Jing-Yuan Wang, Yuki Yoshimoto, YuCheng Huang, Nur Mohammad Farda, and Josaphat Tetuko Sri Sumantyo, “NoiseNet-CFLF: Waveform Generation for Improved Range Focusing in Pulsed Noise Radar,” accepted for publication in *IEEE Access*, doi: [10.1109/ACCESS.2026.3766689](https://doi.org/10.1109/ACCESS.2026.3766689).

```bibtex
@article{cai_noisenet_cflf,
  author  = {Cai, YuFan and Wang, Jing-Yuan and Yoshimoto, Yuki and
             Huang, YuCheng and Farda, Nur Mohammad and Sumantyo, Josaphat Tetuko Sri},
  title   = {{NoiseNet-CFLF}: Waveform Generation for Improved Range Focusing in Pulsed Noise Radar},
  journal = {IEEE Access},
  doi     = {10.1109/ACCESS.2026.3766689},
  note    = {Accepted for publication}
}
```

## License and attribution

The authors' code is available under the [MIT License](LICENSE). Figures 1–3 are reproduced unchanged from the article by Cai et al. cited above under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [sources and third-party notices](docs/THIRD_PARTY_NOTICES.md) for the comparison methods.
