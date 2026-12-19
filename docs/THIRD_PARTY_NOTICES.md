# Sources and third-party notices

The repository's MIT license covers the authors' released Python implementation.
It does not relicense the cited articles, upstream datasets, vendor software,
or installed Python dependencies. No external paper PDF, MATLAB toolbox source,
MathWorks dataset/model file, or upstream NNGD source is included.

## Learned baselines

- **MIMO-GAN:** V. Saarinen and V. Koivunen, “MIMO Radar Waveform Synthesis Using
  Generative Adversarial Networks,” MLSP 2023,
  [doi:10.1109/MLSP55844.2023.10285933](https://doi.org/10.1109/MLSP55844.2023.10285933).
  `mimo_gan2023.py` and `mimo_gan_training.py` are independent implementations,
  not copies of the original authors' code.
- **SINR-CM:** Zheng et al., “MIMO radar waveform design for multipath
  exploitation using deep learning,” Remote Sensing 15, 2747 (2023),
  [doi:10.3390/rs15112747](https://doi.org/10.3390/rs15112747).
  `sinr_cm2023.py` follows the published algorithm with the stated formula
  interpretation and contains no imported author implementation.
- **CWGAN-GP:** Ziemann and Metzler, “Adaptive LPD radar waveform design with
  generative deep learning,” [arXiv:2403.12254](https://arxiv.org/abs/2403.12254).
  `cwgan_lpd2024.py` is the authors' P4-conditioned implementation, with disclosed
  architecture choices inherited from their supplied historical version. It is
  not the external authors' original RF-background experiment or code.
- **AFL-Noise:** K. Chen, J. T. S. Sumantyo, and Y. Cai, “Low Sidelobe Noise-LFM
  Radar Waveform Design,” JSPRS Annual Conference, 2023, pp. 85–88.
  `afl_noise_legacy.py` repairs the supplied implementation of the authors'
  preceding work; its original layer semantics are documented in the module.
- **GAN-AF:** [MathWorks, “Generate Novel Radar Waveforms Using GAN”](https://www.mathworks.com/help/radar/ug/generate-novel-radar-waveforms-using-GAN.html).
  `gan_af_mathworks.py` is an independent PyTorch implementation of the example's
  described architecture, phase-code recipe, and AF-domain objective, with the
  adaptations documented in `BASELINES.md`. It does not import MATLAB or ship
  MathWorks source, weights, or data. The original example cites Saarinen and
  Koivunen (RadarConf 2020),
  [doi:10.1109/RadarConf2043947.2020.9266709](https://doi.org/10.1109/RadarConf2043947.2020.9266709).
  The downloadable MathWorks dataset has its own copyright, attribution, and
  redistribution terms. Its license is not a blanket license for this project;
  no such dataset is redistributed here.

## Traditional implementations

`traditional_optimizers.py` implements CAN (Stoica, He, and Li, 2009), MISL
(Song, Babu, and Palomar, 2015), FCGA (Tang, Zhu, and Fu, 2018), and LM-BFGS/LBSD
(Savci, 2022) from their stated mathematical updates. `lmga2021.py` implements
Pishrow, Abouei, and Ghaferi (2021), with an independent matrix-free solver for
the receiver problem. Each module identifies the algorithm/equation used and
records implementation choices where source descriptions are incomplete.

The remaining generators implement mathematical phase-code, modulation, and
noise-sequence definitions. ADMM and selected sample mappings retain the
authors' supplied historical conventions. Golomb's two-phase construction is
independently derived from the m-sequence correlation counts; see
[doi:10.1109/7.144563](https://doi.org/10.1109/7.144563). Method names do not imply
that a truncated/oversampled sequence preserves full-period correlation results.

## Excluded code and dependency licenses

The former working tree also contained a GPL-2.0-only NNGD implementation and
downloaded upstream NNGD sources. NNGD is not one of the reported 27 methods and
neither that module nor the upstream files are included in this release.

NumPy, SciPy, PyTorch, Matplotlib, and pytest are installed separately and retain
their respective licenses and notices. This release does not bundle an installed
Python environment. Citation of an algorithm should be retained when using its
implementation, alongside the repository's MIT copyright and permission notice.
