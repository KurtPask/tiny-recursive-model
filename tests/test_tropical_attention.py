import subprocess
import torch

from tiny_recursive_model import TinyRecursiveModel, TropicalTransformer1D


def test_tropical_attention_forward_shape():
    net = TropicalTransformer1D(dim=32, seq_len=17, depth=1, heads=4)
    x = torch.randn(2, 17, 32)
    y = net(x)
    assert y.shape == x.shape


def test_tropical_attention_backward():
    net = TropicalTransformer1D(dim=32, seq_len=11, depth=1, heads=4)
    x = torch.randn(2, 11, 32, requires_grad=True)
    y = net(x).sum()
    y.backward()
    assert x.grad is not None


def test_trm_tropical_forward_backward():
    net = TropicalTransformer1D(dim=32, seq_len=9, depth=1, heads=4)
    trm = TinyRecursiveModel(dim=32, num_tokens=16, network=net)
    seq = torch.randint(0, 16, (2, 9))
    labels = torch.randint(0, 16, (2, 9))
    outputs, latents = trm.get_initial()
    loss, *_ = trm(seq, outputs, latents, labels=labels)
    loss.backward()


def test_cli_smoke():
    subprocess.run([
        'python', '-m', 'scripts.run_trm_tropical_experiment', '--smoke-test', '--network', 'tropical_attention', '--device', 'cpu', '--epochs', '1', '--batch-size', '2', '--dim', '32', '--depth', '1', '--save-dir', 'outputs/test-smoke'
    ], check=True)
