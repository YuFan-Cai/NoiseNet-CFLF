"""CPU integration checks for public wrappers; reduced budgets are diagnostics."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def load_script(name):
    path = ROOT/'scripts/baselines'/name
    tag = 'public_' + path.stem
    spec = importlib.util.spec_from_file_location(tag, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[tag] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def single_cpu_thread():
    torch.set_num_threads(1)


@pytest.mark.parametrize('name', ['train_mimo_gan2023.py', 'train_cwgan_lpd2024.py',
    'train_gan_af_mathworks.py', 'train_afl_noise_legacy.py', 'train_sinr_cm2023.py',
    'generate_traditional.py', 'prepare_pairs.py'])
def test_help_from_other_directory(name, tmp_path):
    result = subprocess.run([sys.executable, str(ROOT/'scripts/baselines'/name), '--help'],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('method', load_script('generate_traditional.py').METHODS)
def test_all_traditional_wrappers(method):
    cli = load_script('generate_traditional.py')
    config = json.loads((ROOT/'configs/baselines/traditional.json').read_text())
    x, g, detail = cli.generate(method, 247, config, quick_check=True)
    assert x.shape == (247,) and np.isfinite(x).all() and np.max(abs(x)) > 0
    adapter = load_script('prepare_pairs.py')
    tx, rx = adapter.prepare(x, g, stopbands=[(40e6,50e6),(100e6,105e6)])
    assert tx.shape == rx.shape == (1,247)
    np.testing.assert_allclose(np.max(abs(tx), axis=-1), 2000., rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(rx, axis=-1), 1., rtol=1e-12)
    f = abs(np.fft.fftfreq(247, 1/245.6e6))
    mask = ((f >= 40e6)&(f <= 50e6))|((f >= 100e6)&(f <= 105e6))
    assert abs(np.fft.fft(tx)[...,mask]).max() < 1e-8
    json.dumps(cli.json_safe(detail), allow_nan=False)


def test_mimo_training_export(tmp_path):
    from noisenet_revision.mimo_gan2023 import MIMOGAN2023Config
    from noisenet_revision.mimo_gan_training import TrainConfig, train_gan
    config = TrainConfig(generator_steps=1,
        model=MIMOGAN2023Config(hidden_size=8,critic_channels=4).to_dict(),
        device='cpu',cpu_threads=1,validation_every=1,validation_batches=1,export_batches=1)
    result = train_gan(config,tmp_path/'mimo')
    assert result['generator_updates'] == 1 and result['critic_updates'] == 5
    assert (tmp_path/'mimo/final.pt').exists()


def test_cwgan_training_export(tmp_path):
    from noisenet_revision.cwgan_lpd2024 import CWGANConfig
    from noisenet_revision.cwgan_lpd_training import CWGANTrainConfig, train
    model = CWGANConfig(length=17, channel_divisor=64, cardinality=1,
                       af_doppler_points=5,af_doppler_chunk=2).to_dict()
    cfg = CWGANTrainConfig(model=model,generator_steps=1,pretrain_generator_steps=0,
        critic_steps_per_generator=1,batch_size=2,device='cpu',cpu_threads=1,
        validation_every=1,validation_count=2,export_count=3,inference_batch_size=2)
    result = train(cfg,tmp_path/'cwgan')
    assert result['generator_updates'] == 1 and result['critic_updates'] == 1
    assert (tmp_path/'cwgan/export/waveforms.npz').exists()


def test_gan_af_training_export(tmp_path):
    cli = load_script('train_gan_af_mathworks.py')
    config = json.loads((ROOT/'configs/baselines/gan_af.json').read_text())['training']
    config.update(length=17,generator_updates=1,d_per_g=2,effective_batch=2,microbatch=1,
                  training_count=12,doppler_points=33,validation_count=2,validation_every=1,
                  log_every=1,export_count=3,
                  generator={'latent_dim':7,'fc_width':16,'project_channels':2,'channels':[8,8,4,4,2]},
                  critic={'base_channels':2,'dropout':.3})
    result = cli.run(config,tmp_path/'ganaf')
    assert result['state'] == 'complete' and result['generator_updates'] == 1
    assert (tmp_path/'ganaf/export_final/native.npz').exists()


def test_afl_training_export(tmp_path):
    cli = load_script('train_afl_noise_legacy.py')
    plan = json.loads((ROOT/'configs/baselines/afl_noise.json').read_text())
    config = {**plan['common_training'],**plan['length_configs']['247']}
    config.update(length=17,steps=1,validation_count=2,validation_every=1,export_count=3)
    result = cli.train(config,tmp_path/'afl',device='cpu')
    assert result['state'] == 'complete'
    assert (tmp_path/'afl/export_best/native.npz').exists()


def test_sinr_training_export(tmp_path):
    cli = load_script('train_sinr_cm2023.py')
    from noisenet_revision.sinr_cm2023 import SINRCMConfig
    cfg = cli.TrainConfig(model=SINRCMConfig(length=16,hidden_size=8,residual_blocks=2).to_dict(),
                          steps=1,device='cpu',history_every=1)
    result = cli.train(cfg,tmp_path/'sinr')
    assert (tmp_path/'sinr/final.pt').exists()
    assert (tmp_path/'sinr/export/waveforms.npz').exists()
