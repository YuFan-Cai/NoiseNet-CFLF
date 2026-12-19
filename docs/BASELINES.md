# Baseline implementations

The paper compares 27 methods: 17 traditional references, five external learned
implementations, and five NoiseNet modes. This directory supplies the traditional
and external learned implementations used in the comparisons. These are the
authors' independent implementations or repairs of their supplied historical
code; they are not the original external authors' software.

Run the commands below from the repository root. The core dependencies are
NumPy, SciPy, and PyTorch; Matplotlib is only needed for plotting, and pytest for
tests. The recorded environment used NumPy 1.26.4, SciPy 1.14.1 and PyTorch 2.6.0.
The SciPy pin requires Python 3.10 or later. No MATLAB installation, third-party
pretrained weights, downloaded training data, or private paper PDFs are required.

## Traditional references

| Methods | Implementation | Main settings |
|---|---|---|
| LFM, P4, M8/M12, Noise-FM, CWGN, FMeth | `traditional_references.py` and core `baselines.py` | LFM bandwidth = fs/2; M selects M8 at 247 and M12 at 2457; FMeth uses 2,000 updates and nonnegative spectrum projection |
| CAN, MISL, FCGA, LM-BFGS | `traditional_optimizers.py` | Native phase-only ISL design, 10,000-update limit, identical seeded initialization |
| LMGA + mismatched receiver | `lmga2021.py` | Genetic phase design, population 64, followed by the equal-length convex receiver problem |
| ADMM, Barker, Frank, Zadoff–Chu, NLFM, Golomb | `traditional_extended_v2.py` | Explicit code construction, sample mapping, and truncation as recorded by each generator |

All module paths in this table are relative to `noisenet_revision/`. Exact
settings are in `configs/baselines/traditional.json`. The public wrapper calls
the same mathematical modules as the revision experiments and records numerical
stop status and, for LMGA, the receiver solver's primal/dual certificate.

```powershell
python scripts/baselines/generate_traditional.py --method P4 --length 247 --output runs/P4_247
python scripts/baselines/generate_traditional.py --method FCGA --length 2457 --output runs/FCGA_2457
python scripts/baselines/generate_traditional.py --method LMGA --length 247 --output runs/LMGA_247
```

Use the method names shown by `--help`; the CLI spelling for LM-BFGS is
`LM_BFGS`. `--seed` selects another independent optimization or random waveform.
`--quick-check` reduces iterative methods to two updates (20 for the LMGA
receiver). It is solely an installation check, not a paper configuration.
Outputs are `native.npz` and `metadata.json`; LMGA additionally provides `raw_rx`.
No spectral projection or final peak normalization is applied in this stage.

The Barker reference oversamples 13 chips. The Frank reference oversamples a
10-by-10 code and takes a prefix. Golomb first constructs a complete two-phase
m-sequence and then takes the declared prefix. NLFM is the historical quartic
phase law, not a newly optimized stationary-phase design. ADMM follows the
supplied quadratic/constant-modulus split; its original paper's unavailable
full text was not verified line by line. These choices are exposed in metadata
and should not be inferred from a method name alone.

## Learned methods

| Method | Training entry point under `scripts/baselines/` | Configuration | Native output |
|---|---|---|---|
| MIMO-GAN | `train_mimo_gan2023.py` | `mimo_gan_247.json`, `mimo_gan_2457.json` | `export/waveforms.npz`, key `raw_tx` |
| CWGAN-GP | `train_cwgan_lpd2024.py` | `cwgan_gp_247.json`, `cwgan_gp_2457.json` | `export/waveforms.npz`, key `tx` |
| GAN-AF | `train_gan_af_mathworks.py` | `gan_af.json` plus `--length` | `export_final/native.npz`, key `raw_tx` |
| AFL-Noise | `train_afl_noise_legacy.py` | `afl_noise.json` plus `--length` | `export_best/native.npz`, key `raw_tx` |
| SINR-CM | `train_sinr_cm2023.py` | Explicit CLI length/steps/seed; defaults below | `export/waveforms.npz`, key `raw_tx` |

Configuration names are relative to `configs/baselines/`. These commands use
the formal budgets and full architectures:

```powershell
python scripts/baselines/train_mimo_gan2023.py train --config configs/baselines/mimo_gan_247.json --allow-length-adaptation --output runs/MIMO_GAN_247
python scripts/baselines/train_cwgan_lpd2024.py train --config configs/baselines/cwgan_gp_247.json --output runs/CWGAN_GP_247
python scripts/baselines/train_gan_af_mathworks.py --length 247 --device cuda --output runs/GAN_AF_247
python scripts/baselines/train_afl_noise_legacy.py --length 247 --device cuda --output runs/AFL_Noise_247
python scripts/baselines/train_sinr_cm2023.py --length 247 --steps 10000 --seed 41 --phase-normalization minmax_joint --device cuda --output runs/SINR_CM_247
```

For 2457 samples, change `--length` or select the corresponding length-specific
configuration. MIMO-GAN and CWGAN-GP configs set `device` to `cuda`; a separate
copy can select `cpu`. All trainers refuse accidental overwrite of a new run.
MIMO-GAN and CWGAN-GP expose `resume` subcommands. SINR-CM resumes a compatible
existing output directory. AFL-Noise and GAN-AF public training commands start
fresh runs and do not offer interruption/resumption support.

- **MIMO-GAN:** conditional LSTM generator with Gram-matrix orthogonality,
  independently implemented from Saarinen and Koivunen (MLSP 2023). The length
  is adapted to 247/2457 and the number of labels to 10. Training uses 10,000
  generator and 50,000 critic updates. Oppermann training sequences are generated
  internally. The selected critic layout resolves an underspecified detail.
- **CWGAN-GP:** a P4-conditioned adaptation of Ziemann and Metzler, not their
  RF-background low-probability-of-detection experiment. Internal channel counts
  follow the supplied historical implementation. The first 7,000 generator
  updates use the adversarial objective; the last 3,000 add the ambiguity-function
  terms. One generator update includes five critic updates. P4 and conditioning
  noise are generated internally.
- **GAN-AF:** an independent PyTorch adaptation of the MathWorks engineering
  example. The critic sees normalized ambiguity-function magnitude images.
  Training uses 13,700 internally synthesized phase-coded waveforms, a 129-point
  central Doppler window, all linear delays, and 10,000/40,000 generator/critic
  updates. This declared window and length adaptation differ from the original
  256-sample example. The final checkpoint is exported.
- **AFL-Noise:** repairs the authors' supplied complex Transformer implementation
  for Chen, Sumantyo, and Cai (JSPRS 2023). The one-token architecture and complex
  layer conventions are retained. The paper's full phase perturbation is used.
  Training uses Adam, 10,000 updates, batch 1, and a held-out native-objective
  checkpoint. The formal config exports 1,000 outputs.
- **SINR-CM:** independently implements Zheng et al. (Remote Sensing 2023),
  Algorithm 1's coherent multipath formulation. The defaults are 20 transmit
  channels, 10 residual blocks, hidden width 128, min-max joint phase
  normalization, 10,000 Adam updates, and one fixed joint input. All 20 channels
  are exported from the final model; they are a joint solution, not 20 separately
  optimized runs.

These five methods generate transmit waveforms. Their common focusing
comparisons use matched reception after the common final constraints. They do
not learn a NoiseNet receive template. Native 247-sample training is shared
between the unrestricted and FSC evaluations; stopbands are applied after
generation for these external baselines.

## Common spectral projection and receiver preparation

```powershell
python scripts/baselines/prepare_pairs.py --input runs/P4_247/native.npz --output runs/P4_247/pairs.npz
python scripts/baselines/prepare_pairs.py --input runs/MIMO_GAN_247/export/waveforms.npz --output runs/MIMO_GAN_247/pairs_fsc.npz --stopband 40000000 50000000 --stopband 100000000 105000000
```

The adapter uses fs = 245.6 MHz, transmit peak 2000, and unit-L2 receivers by
default. It reads `raw_tx` or `tx`, and uses `raw_rx` when present. Otherwise it
constructs matched reception from the projected transmit waveform. The result
contains `tx`, `rx`, `fs_hz`, and `amplitude_limit` for `scripts/evaluate_pairs.py`.
Projection is postprocessing and does not rerun a baseline optimizer. Native
export arrays must have shape `[waveforms, samples]`; multidimensional joint
banks require an explicitly selected bank instead of silent flattening.

The external baselines train from scratch. Replaying an exact external
training run requires its checkpoint or exported waveform bank and input
seeds. This release includes [five NoiseNet models](../pretrained/README.md)
and the reported external comparison tables. Fresh training can give slightly
different results across GPU and software versions.

## Verification

```powershell
python -m pytest tests/baselines/test_portable_baselines.py -q
```

The public-package checks cover CLI use from another directory, all 17
traditional generators, common FSC/peak/receiver constraints, and one reduced
CPU training-and-export run for each of the five learned methods. They do not
rerun the full 10,000-update experiments. Source hashes and the exact portability
edits are recorded in `docs/baseline_source_audit.json`. See
`THIRD_PARTY_NOTICES.md` for attribution and excluded third-party files.
