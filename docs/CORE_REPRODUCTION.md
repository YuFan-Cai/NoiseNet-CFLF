# Core reproduction guide

Run commands from the repository root, after installing the dependencies in
the root README. Python 3.10 and PyTorch 2.6.0 were used for the archived core
experiments. The CUDA wheel must match the local environment. The commands
below also work in PowerShell; activate the intended environment first.

## Check the installation without a full training run

```powershell
python -m noisenet_revision.cli train configs/smoke/cpu_2step.json outputs/cpu_smoke
python scripts/evaluate_pairs.py outputs/cpu_smoke/waveforms.npz --output outputs/cpu_smoke/refined.json --doppler --doppler-points 5 --doppler-shape-count 1
python -m pytest tests/test_portable_metrics.py tests/test_training.py -q
```

This two-update CPU run checks training and export on a 17-sample network.

## Train one of the five modes

`configs/paper` contains 15 configurations: five modes for each of `247`,
`247_FSC`, and `2457`. The numerical settings match the saved experiments.
[Configuration provenance](core_config_provenance.json) records source IDs,
archive and release hashes, and source revisions. The public trainer skips
the unused frequency grid when the Doppler weight is zero.
Only descriptive notes and file formatting may differ from the original
configurations. Use the same configuration file throughout a run.

| Mode | Prior | Doppler weight v | Diversity weight u |
|---|---|---:|---:|
| P | P4 | 0 | 0 |
| S | None | 0 | 0 |
| SM | None | 0 | 1 |
| V | None | 2 | 0 |
| VM | None | 2 | 1 |

All three cases use 245.6 MHz sampling and a final transmit peak limit of
2000. The FSC case excludes both signs of 40–50 MHz and 100–105 MHz. The
receive template is projected to the same allowed band and normalized to
unit energy. Training uses RAdam, learning rate 0.001, batch size 8, 10,000
updates, and seed 41. FP16 and TF32 are disabled in these configs. The
noise-aware term uses the exact Gaussian expectation over reference levels
0–30 dB. Validation uses 32 held-out inputs and selects the best corresponding
composite loss on the integer-sample delay grid. The archived validation
schedule includes initialization, update 1, every 500 updates, and the final
update.

```powershell
python -m noisenet_revision.cli train configs/paper/247_P.json outputs/247_P
python -m noisenet_revision.cli train configs/paper/247_SM.json outputs/247_SM
python -m noisenet_revision.cli train configs/paper/247_FSC_SM.json outputs/247_FSC_SM
python -m noisenet_revision.cli train configs/paper/2457_VM.json outputs/2457_VM
```

The commands above train new models. Choose an empty output directory for
each run. For example, the 2,457-sample model uses a different input size
and different layer dimensions from the 247-sample model. To evaluate it,
first train the desired configuration, then use its own `best.pt`. If you
already have a matching trained model, you can proceed directly to evaluation.

### Resume a local run

Training and suite commands require an explicit `--resume` to reuse a run.
Only resume your own trusted checkpoints, with the original source revision
and configuration. For an interrupted run of the 2,457-sample example above,
use the same directory and add the flag.

```powershell
python -m noisenet_revision.cli train configs/paper/2457_VM.json outputs/2457_VM --resume
```

The trainer checks the source and configuration hashes. A checkpoint from
an older revision requires the matching earlier code. An interrupted
run retains `last.pt` with optimizer and random generator state. A completed
run removes this file and retains `best.pt`, `config.json`, `history.csv`,
`metadata.json` and `waveforms.npz` locally. The five files in `pretrained/`
support inference and do not contain the state needed for an exact restart.

Use the CLI `evaluate` command for integer-grid diagnostics and
`scripts/evaluate_pairs.py` for the refined-delay metrics in the paper.

For the paper runs, use the supplied JSON files. SM and VM use
`legacy_first` in `diversity_penalty`, which divides the squared inner
product by the first waveform's squared energy (Eq. (10)). With u=0 the
normalization setting has no effect. Some training notes refer to the
14-group ablation because the main comparison reuses those P and S models.
The focusing evaluation below generates a separate 1,001-pair population.

## Load weights and regenerate associated pairs

The [five pretrained 247-sample models](../pretrained/README.md) can be
used immediately. Run `python scripts/demo_pretrained.py` for the two SM
separation cases. Each inference file contains the original model tensors
and a configuration fingerprint. Its release hash differs from the archived
training checkpoint hash in `core_config_provenance.json`. The
[manifest](../pretrained/manifest.json) lists both hashes.

The commands below use the supplied SM weights. To evaluate a model that you
trained yourself, substitute `outputs/247_SM/best.pt` for `pretrained/247_SM.pt`
and use the configuration from your run. Each 2457-sample model has about
96.6 million parameters and requires approximately 386.5 MB for its weights.

For the paper focusing population, use 1001 outputs from the CUDA latent
stream seeded with 270041, in batches of eight:

```powershell
python scripts/export_pairs.py configs/paper/247_SM.json pretrained/247_SM.pt outputs/247_SM/focus_pairs.npz --device cuda --count 1001 --latent-seed 270041 --batch-size 8
```

For a predetermined five-batch candidate population from one SM/VM model,
generate one CPU input from each of seeds 810000 through 810049:

```powershell
python scripts/export_pairs.py configs/paper/247_SM.json pretrained/247_SM.pt outputs/247_SM/candidates.npz --device cpu --count 50 --latent-seed 810000 --independent-input-seeds
```

Preserving the input seed, device and generation batch shape matters when
replaying archived outputs. The same random seed is not a guarantee of
bitwise-identical training or outputs across all GPU/PyTorch versions.

## Refined focusing, Doppler, and compatibility

The input NPZ must contain final constrained `tx`/`rx`, or the aliases `x`/`g`.
Use shapes `(J,N)` or `(B,J,N)`. Optional scalar `fs_hz` and `amplitude_limit`
metadata specify the physical sampling rate and noise-reference amplitude;
explicit CLI arguments override these. Defaults are 245.6 MHz and 2000.
For normalized hardware waveforms, explicitly use their actual sampling
rate and amplitude convention. Evaluation never rescales a waveform,
projects its spectrum, substitutes a matched receiver, or refits a receiver.

```powershell
python scripts/evaluate_pairs.py outputs/247_SM/focus_pairs.npz --output outputs/247_SM/focusing.json
python scripts/evaluate_pairs.py outputs/247_SM/focus_pairs.npz --output outputs/247_SM/doppler.json --doppler --doppler-shape-count 32
python scripts/evaluate_pairs.py outputs/247_SM/candidates.npz --output outputs/247_SM/compatibility.json --q10-policy multi
```

## Evaluation conventions

The three simulation cases are short (247 samples), short with frequency
stopbands (247 FSC) and long (2,457 samples). The paper and supplement
report the comparison tables. The scripts above compute the values from
waveform–receiver pairs locally, with no precomputed result files required.

The first command computes the q=32 focusing error, using the original
N-sample proper complex Gaussian receiver noise and its exact propagated
expectation. Sum the refined-grid power-delta errors without dividing
by 32. Low noise averages reference levels 16–30 dB, high noise
averages 0–15 dB, and the overall mean weights all 31 levels equally. The
reference level ρ uses the peak transmit amplitude. Output SNR is measured
separately. Lower focusing error, worst-case PSLR and Doppler loss are
preferable. Higher Q₁₀ indicates a larger compatible group. The
original own-pair, noise-free target response remains the normalization
reference. Reconstruction uses the archived FFT/sinc kernel, including its
even-length Nyquist split and guards 4096 for N=247 and 32768 for N=2457.

`--doppler` adds true-delay power retention over 401 frequencies in ±5.3 kHz.
It first averages linear power ratios over all supplied pairs, then takes the
worst-frequency loss in dB. `--doppler-shape-count 32` additionally searches
the full refined delay response of the prescribed first 32 pairs and reports
the maximum PSLR over pairs and frequencies. This can be slow on CPU. Without
that option the output's zero-Doppler PSLR is **not** the paper's full
delay–Doppler `PSLRmax`. Mainlobe boundaries use the nearest local minima.

Q10 uses the strict threshold `< −13.26 dB` on both directed cross-receiver
peak power ratios. Receiver i is normalized by its own associated waveform's
target response, and interference is searched over delays −(N−1) to N−1
at spacing 1/32 sample. The threshold uses the approximate first sinc
sidelobe as a reference. The largest mutually compatible subset is found by
exhaustive subset search. A singleton yields 0%; Q10 is a finite candidate
group fraction, not a detection probability.

Candidate acquisition is a separate experimental choice:

- Class 1 (`--q10-policy fixed`) records × for a fixed waveform.
- Class 2 (`--q10-policy repeated`) requires exactly ten prescribed pairs, one from
  each independent optimization. The paper uses the first ten training
  seeds 41–50, with the first output of the common CUDA input batch
  (latent seed 270041, batch size eight). The script cannot infer or verify
  independence from an NPZ alone; preserve that acquisition provenance.
- Class 3 (`--q10-policy multi`) requires exactly 50 prescribed pairs, grouped in their
  original order into five batches of ten, or an explicit `(5,10,N)` bank.
  It reports the mean of the five group fractions. The focusing population
  of 1001 outputs is deliberately rejected as an implicit candidate pool.
  The supplement reports the mean and standard deviation of the five
  batch percentages.

The three commands above reproduce metrics for supplied pairs. They do not
automatically reconstruct all repeated runs, external baselines, archived
population choices, or hardware measurements in the paper.

## Fourteen-group ablation

`configs/ablation14/index.json` describes all 42 cells across the three cases:
36 optimized configurations and six **untrained matched references**. Each
case has two seven-row branches: A uses P4 and B uses a fixed complex-Gaussian
reference. The archived JSON configurations are preserved.

| Row | P4 branch A / Gaussian branch B |
|---|---|
| 1 | Fixed waveform, matched receiver; no optimization |
| 2 | Fixed waveform, noise-free receiver-only optimization |
| 3 | Fixed waveform, noise-aware receiver-only optimization |
| 4 | Direct joint waveform/receiver optimization, noise-free |
| 5 | Direct joint waveform/receiver optimization, noise-aware |
| 6 | NoiseNet-P / NoiseNet-S, noise-free |
| 7 | NoiseNet-P / NoiseNet-S, noise-aware |

```powershell
python scripts/make_matched_reference.py configs/ablation14/247/A1.json outputs/ablation/247/A1.npz --device cuda
python -m noisenet_revision.cli train configs/ablation14/247/A2.json outputs/ablation/247/A2
python scripts/evaluate_pairs.py outputs/ablation/247/A2/waveforms.npz --output outputs/ablation/247/A2/refined.json
```

Generate A1 and B1 with `make_matched_reference.py`. Each config inherits a `steps`
field for shared physical settings, but those cells execute zero updates.
All optimized rows use 10,000 updates. Their final evaluation remains noisy,
including rows trained without noise. Direct/fixed optimized rows have one
pair; the ablation network rows export 128 held-out outputs. The default-mode
comparison's 1001-output population is a separate evaluation protocol.

`weight_sensitivity_config_index.json` indexes completed additional weight
configurations without packaging their checkpoint files.

## Supplementary and hardware model settings

The [supplementary configuration guide](SUPPLEMENTARY_CONFIGS.md) describes the saved normalization control and 600-sample hardware-model configurations.

Table IV uses a static AD9361 loopback at 5.8 GHz and coherent averaging
over 16 windows. Simulated focusing uses an estimated background noise
level. Measured focusing uses held-out receive windows. The Doppler replay
applies a digital shift to the recorded signal. Repeating the physical
measurement requires hardware, and the original recordings are outside
this release.
