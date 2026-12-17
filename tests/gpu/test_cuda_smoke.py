import torch


def test_cuda_available():
    assert torch.cuda.is_available()


def test_cuda_device_name():
    assert "RTX 4050" in torch.cuda.get_device_name(0)


def test_cuda_matrix_multiplication():
    device = torch.device("cuda:0")

    x = torch.randn(512, 512, device=device)
    y = torch.randn(512, 512, device=device)

    result = x @ y

    torch.cuda.synchronize()

    assert result.device.type == "cuda"
    assert result.shape == (512, 512)
    assert torch.isfinite(result).all().item()