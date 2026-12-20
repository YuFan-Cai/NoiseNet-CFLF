# Pretrained 247-sample models

The five `.pt` files below are for **[non-commercial academic research only](../README.md#pretrained-weight-terms)**, including reproduction, evaluation and research fine-tuning. Obtain separate permission from the rights holders for any commercial use or for redistribution of the files outside GitHub. This notice preserves any rights previously granted.

Each file contains the 18 model tensors from a validation-selected checkpoint and a fingerprint of its public configuration. The release omits optimizer and random number generator states. The [manifest](manifest.json) records the file size, selected update, and separate SHA-256 checksums for the released file and the original training checkpoint.

| Download | Configuration | Selected update |
|:---|:---|---:|
| [247_P.pt](https://raw.githubusercontent.com/YuFan-Cai/NoiseNet-CFLF/main/pretrained/247_P.pt) | [P](../configs/paper/247_P.json) | 3,500 |
| [247_S.pt](https://raw.githubusercontent.com/YuFan-Cai/NoiseNet-CFLF/main/pretrained/247_S.pt) | [S](../configs/paper/247_S.json) | 9,000 |
| [247_SM.pt](https://raw.githubusercontent.com/YuFan-Cai/NoiseNet-CFLF/main/pretrained/247_SM.pt) | [SM](../configs/paper/247_SM.json) | 7,000 |
| [247_FSC_P.pt](https://raw.githubusercontent.com/YuFan-Cai/NoiseNet-CFLF/main/pretrained/247_FSC_P.pt) | [P with FSC](../configs/paper/247_FSC_P.json) | 10,000 |
| [247_FSC_SM.pt](https://raw.githubusercontent.com/YuFan-Cai/NoiseNet-CFLF/main/pretrained/247_FSC_SM.pt) | [SM with FSC](../configs/paper/247_FSC_SM.json) | 4,000 |

Each file is approximately 3.92 MB. A checkout of `main` already includes all five. To evaluate the 2,457-sample models, V, VM or other modes without released weights, [train the corresponding configuration](../docs/CORE_REPRODUCTION.md#train-one-of-the-five-modes) first. External baseline checkpoints and raw RF recordings are outside this release.

## Generate an associated waveform and receiver

After [installation](../README.md#quick-start), run the commands from the repository root. Select a JSON file and a checkpoint with the same stem. A spectral mask changes how the network outputs are processed even when all tensor dimensions match. The exporter verifies the configuration fingerprint on each released checkpoint.

```bash
python scripts/export_pairs.py configs/paper/247_S.json pretrained/247_S.pt outputs/247_S/example.npz --device cpu --count 1 --latent-seed 810000
```

```python
import numpy as np

with np.load("outputs/247_S/example.npz", allow_pickle=False) as pairs:
    x = pairs["tx"][0]
    g = pairs["rx"][0]

response = np.correlate(x, g, mode="full")
zero_lag = len(g) - 1
power = np.abs(response / response[zero_lag]) ** 2
print(x.shape, g.shape, power[zero_lag])
```

The example computes the normalized response at integer delays. The waveform has peak amplitude 2,000 and the associated receive template has unit energy. Use the refined evaluator below for paper comparisons.

## Recompute the focusing means on CUDA

The paper uses 1,001 outputs for each main model, the CUDA latent stream with seed 270041, and batches of eight. To reproduce the FSC result for NoiseNet-P, run the following commands.

```bash
python scripts/export_pairs.py configs/paper/247_FSC_P.json pretrained/247_FSC_P.pt outputs/247_FSC_P/focus.npz --device cuda --count 1001 --latent-seed 270041 --batch-size 8
python scripts/evaluate_pairs.py outputs/247_FSC_P/focus.npz --output outputs/247_FSC_P/focus.json
```

The expected `omega_q_31level_mean` is approximately **40.672**. Replace `247_FSC_P` in both commands to evaluate another row. CPU and CUDA random streams may produce different inputs for the same seed. The 128 outputs in the ablation protocol are a separate population.

## Recompute separation on CPU

```bash
python scripts/demo_pretrained.py
```

For each SM model, the demo generates one pair per seed from 810000 through 810049. It partitions the pairs in order into five groups of ten and reports the largest mutually compatible subset in each group. The [evaluation guide](../docs/CORE_REPRODUCTION.md#refined-focusing-doppler-and-compatibility) defines the threshold and delay grid.

NoiseNet-S uses one model per independent optimization. The single S checkpoint here supports focusing evaluation. Reproducing its ten-run separation score requires all ten optimizations. NoiseNet-P has no separation score under the paper protocol.
