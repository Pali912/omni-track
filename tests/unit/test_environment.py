import sys

import torch


def test_python_version():
    assert sys.version_info >= (3, 11)


def test_pytorch_import():
    assert torch.__version__


def test_pytorch_cuda_build():
    assert torch.version.cuda is not None