"""The exact mode must match the JAX code, whose values make_reference.py computes."""

import pathlib

import numpy as np
import pytest
import torch

from ..tract import BACKENDS, VocalTract, process_diams
from ..utils.audio import melspec
from ..utils.misc import mse, preloss_log


@pytest.fixture(params=["cpu", "cuda"])
def reference(request) -> dict[str, torch.Tensor]:
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    with np.load(pathlib.Path(__file__).with_name("reference.npz")) as data:
        return {k: torch.tensor(v, device=request.param) for k, v in data.items()}


@pytest.fixture(autouse=True)
def double_precision():
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(torch.float32)


def assert_close(value, expected):
    assert (value - expected).norm() < 1e-8 * expected.norm()


@pytest.mark.parametrize("backend", BACKENDS)
def test_tract(reference, backend):
    source = reference["source"].requires_grad_()
    diams = reference["diams"].requires_grad_()
    audio = process_diams(
        source,
        diams,
        frame_size=int(reference["tract_frame"]),
        exact=True,
        backend=backend,
    )
    grads = torch.autograd.grad(audio, (source, diams), reference["cotangent"])
    assert_close(audio, reference["audio"])
    assert_close(grads[0], reference["g_source"])
    assert_close(grads[1], reference["g_diams"])


def test_training_loss(reference):
    """The whole model and loss, and the gradient of every parameter."""
    f0 = reference["f0"]
    model = VocalTract(len(f0), f0, 8, 1024, 44100, exact=True)
    model.to(f0.device)
    physical = model.physical
    params = {
        "tongue_diam": physical.tongue.tongue_diam,
        "tongue_idx": physical.tongue.tongue_idx,
        "throat": physical.throatconstriction.constr_val,
        "lip": physical.lipconstriction.constr_val,
        "tenses": model.tenseness,
    }
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(reference[f"p_{name}"])

    def transform(audio):
        mel = melspec(audio, 512, 512, 256, 0, 2.0, 64, 44100, 60.0, 7800.0)
        return preloss_log(mel)

    loss = mse(transform(model(reference["noise"])), transform(reference["target"]))
    loss.backward()
    assert_close(loss, reference["loss"])
    for name, param in params.items():
        assert_close(param.grad, reference[f"g_{name}"])
