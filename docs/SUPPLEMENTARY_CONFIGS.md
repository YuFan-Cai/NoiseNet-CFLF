# Supplementary and hardware configurations

`configs/supplement/` preserves the final symmetric-normalization control and
the five 600-sample, 60 MHz, 20 MHz-passband NoiseNet configurations used with
the hardware study. The independently optimized S receiver uses the recorded
seed-42 configuration. The optimizer and loss settings are unchanged. Descriptive notes have
been edited for clarity.

Use the same training entry point, for example:

```powershell
python -m noisenet_revision.cli train configs/supplement/normalization_symmetric.json outputs/normalization_symmetric
python -m noisenet_revision.cli train configs/supplement/loopback600_S.json outputs/loopback600_S
python -m noisenet_revision.cli train configs/supplement/loopback600_S_independent_seed42.json outputs/loopback600_S_seed42
```

These commands train waveform–receiver models; they do not recreate an RF
measurement. Hardware captures remain outside the public repository. Exported
pairs must undergo the stated quantization and cross-receiver screening before
they can represent the hardware experiment. The selected recorded pair is not
a guarantee that every new training run will pass the separation criterion.

The one-sided normalization and diversity-disabled settings are already covered
by the main configurations. The saved loss-weight configurations are embedded
in `weight_sensitivity_config_index.json` in this directory.
