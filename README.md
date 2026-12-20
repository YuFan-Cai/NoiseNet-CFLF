# NoiseNet-CFLF

**Waveform Generation for Improved Range Focusing in Pulsed Noise Radar**

Accepted for publication in *IEEE Access* · [DOI 10.1109/ACCESS.2026.3766689](https://doi.org/10.1109/ACCESS.2026.3766689)

[Quick start](#quick-start) · [Pretrained models](#pretrained-models) · [Reproducing the paper](#reproducing-the-paper) · [Training](#training-and-evaluation) · [Citation](#citation)

NoiseNet generates a transmit waveform and its receive filter together. The composite focusing loss function (CFLF) minimizes the expected focusing error under receiver noise. Two optional terms help preserve the response at the target delay as Doppler shifts vary and separate waveforms transmitted at the same site.

The five pretrained models are for **[non-commercial academic research only](#pretrained-weight-terms)**. The authors' code remains under the [MIT License](LICENSE).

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

The script writes both signal banks and `compatibility.json` to `outputs/pretrained/`. Compare the mean Q₁₀ with Table III in the paper. The expected values are **86% without stopbands** and **20% with stopbands**. The report includes the selected indices and directed peak ratios for each batch.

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

## Reproducing the paper

The scripts generate waveforms and compute metrics locally. Use the paper and its supplement for the published tables. The [reproduction guide](docs/CORE_REPRODUCTION.md) describes the inputs, seeds and [evaluation conventions](docs/CORE_REPRODUCTION.md#evaluation-conventions).

| Experiment | How to reproduce it |
| --- | --- |
| Focusing with the five released models | Use the [CUDA example](pretrained/README.md#recompute-the-focusing-means-on-cuda) to generate 1,001 pairs per model and compute mean Ω₃₂ across 31 noise levels. |
| Separation in Table III | The [CPU demo](#quick-start) covers both 247-sample SM models. The S protocol requires ten independent training runs. Drawing ten inputs from a single S model does not reproduce this protocol. |
| 2,457-sample models and other configurations without weights | [Train the requested configuration](#training-and-evaluation) and evaluate its selected checkpoint. The network dimensions depend on sequence length, so the 247-sample weights cannot initialize a 2,457-sample network. |
| Ablation in Table I | Generate A1 and B1 directly with `scripts/make_matched_reference.py`. Follow the [ablation guide](docs/CORE_REPRODUCTION.md#fourteen-group-ablation) to optimize the remaining variants or evaluate a matching trained model. |
| Hardware loopback in Table IV | The [600-sample configurations](docs/SUPPLEMENTARY_CONFIGS.md) allow training the models. Repeating the measurement requires RF hardware. The original recordings are outside this release. |

### Doppler tolerance

The Doppler loss in Table III uses 401 frequencies within ±5.3 kHz. At each frequency, we average the linear power ratios at the true target delay across waveform–receiver pairs. The lowest mean ratio determines the loss in dB.

<p align="center">
  <img src="docs/figures/doppler_maps.png" width="650" alt="Delay–Doppler power maps for LFM, P, S and V. The LFM ridge shifts in delay. Mode V retains more power near zero delay than S.">
</p>

The dashed lines mark the ±5.3 kHz design interval. The wider plot shows how the responses evolve beyond that interval.

### Hardware loopback

<p align="center">
  <img src="docs/figures/S_cross_receiver.png" width="620" alt="The same AD9361 loopback echo focuses with its associated S receiver and shows a much weaker response with an independently trained S receiver.">
</p>

Both panels use the same static AD9361 recording after coherent averaging over 16 windows. Switching to an independently trained S receiver suppresses the main peak. The experiment used 600 samples at 60 MHz with a 20 MHz digital passband. Table IV also reports a digital Doppler replay of the static recording.

## Training and evaluation

The [15 paper configurations](configs/paper/) cover five modes in three cases. V adds a Doppler penalty to S. VM combines the Doppler and diversity penalties. Each full run uses 10,000 updates on a CUDA GPU. For example, to train the 2,457-sample SM model, install the CUDA build of PyTorch and run the following command from the repository root.

```bash
python -m noisenet_revision.cli train configs/paper/2457_SM.json outputs/2457_SM
```

Start with a fresh output directory. To continue an interrupted run you trust, append `--resume` to the original training command. Use the same configuration and code version.

- [Reproduction guide](docs/CORE_REPRODUCTION.md) — training, checkpoint selection, 14-group ablation, and refined-delay metrics.
- [Baseline implementations](docs/BASELINES.md) — conventional and learned comparisons, commands, and implementation choices.
- [Supplementary configurations](docs/SUPPLEMENTARY_CONFIGS.md) — normalization and band-limited hardware settings.

Use `scripts/evaluate_pairs.py` for the paper's 32-fold refined delay grid. The CLI `evaluate` subcommand uses integer delays. Run `python -m pytest -q` to test the implementation and the published examples.

## Citation

If you use the NoiseNet-CFLF method, code or pretrained weights in your research, please cite our [IEEE Access paper](https://doi.org/10.1109/ACCESS.2026.3766689).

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

### Pretrained weight terms

These terms apply only to the five `.pt` files listed under [Pretrained models](#pretrained-models) and identified in the [weight manifest](pretrained/manifest.json).

You may use these weights **only for non-commercial academic research**, including reproducing the paper's experiments, evaluating the models and fine-tuning them for research. Obtain separate permission from the rights holders for any commercial use or for redistribution of the files outside GitHub. This notice preserves any rights previously granted.

---

*Codex (GPT-6) assisted with optimizing, maintaining and verifying the original code in this repository.*
