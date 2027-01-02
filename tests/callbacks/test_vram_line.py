"""The info panel's VRAM line reads the GPU a bare ``cuda`` device runs on."""

from unittest.mock import patch

from praxis.callbacks.terminal import _cuda_index


def test_an_indexed_device_names_its_gpu():
    assert _cuda_index("cuda:1") == 1


def test_a_bare_cuda_device_reads_the_current_gpu():
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.current_device", return_value=0
    ):
        assert _cuda_index("cuda") == 0


def test_a_cpu_run_has_no_vram_line():
    assert _cuda_index("cpu") is None and _cuda_index(None) is None
