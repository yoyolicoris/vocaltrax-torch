# Copyright (c) 2025
# Manuel Cherep <mcherep@mit.edu>
# Nikhil Singh <nsingh1@mit.edu>
# Luke Mo <lukemo@mit.edu>
# Quinn Langford <langford@mit.edu>

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Differentiable vocal tract.

The tract is a tube of 44 sections. For every audio sample, the original JAX code
updates all of its junctions twice, holding the reflection coefficients ``k`` and
the input ``x`` for both updates. It adds the two outputs at the lips and scales
the audio by 0.25 overall. This is philtorch's waveguide run at twice the audio
rate. All backends give the JAX output to rounding error.

A wave crosses one section per update, so the waves split into two halves that
never meet. philtorch and the ``"associative_scan"`` backend run them as a batch
of two models, with one state per section and one step per audio sample.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from philtorch.lpv import waveguide
from philtorch.lti import wg2ss
from torch import Tensor, nn
from torch._higher_order_ops.associative_scan import associative_scan
from torch._higher_order_ops.scan import scan

from .constriction import LipConstriction, ThroatConstriction
from .glottis import glottal_phase, glottis_make_waveform
from .tongue import Tongue
from .utils.misc import unnormalize_params, upsample_frames

BACKENDS = ("philtorch", "scan", "associative_scan")
# attenuation of a wave each time it enters a section
DAMPING = 0.999


class PhysicalTract(nn.Module):
    """Diameters of the tube sections for every frame."""

    min_diam = 0.2
    max_diam = 1.5
    base_diams = [0.6] * 7 + [1.1] * 5 + [1.5] * 32

    def __init__(self, num_frames: int):
        super().__init__()
        self.num_frames = num_frames
        base = unnormalize_params(
            torch.tensor(self.base_diams), self.min_diam, self.max_diam
        )
        self.register_buffer("base", base, persistent=False)
        self.tongue = Tongue(num_frames)
        self.throatconstriction = ThroatConstriction(num_frames)
        self.lipconstriction = LipConstriction(num_frames)

    def forward(self) -> Tensor:
        diams = self.tongue(self.base.expand(self.num_frames, -1))
        return self.lipconstriction(self.throatconstriction(diams))


class VocalTract(nn.Module):
    """Glottis and tract. All learnable parameters are normalised to [0, 1].

    Args:
        num_frames: number of frames, at least 2.
        f0s: f0 in Hz of shape (num_frames, 1), 0 when unvoiced.
        upsample_factor: glottis sub-frames per frame.
        frame_len: samples per frame.
        sample_rate: sampling rate in Hz.
        backend: one of :data:`BACKENDS`.
    """

    min_tenseness = 0.1
    max_tenseness = 1.0
    glottal_reflection = 0.75
    lip_reflection = -0.85

    def __init__(
        self,
        num_frames: int,
        f0s: Tensor,
        upsample_factor: int,
        frame_len: int,
        sample_rate: int,
        backend: str = "philtorch",
    ):
        super().__init__()
        if num_frames < 2:
            raise ValueError(f"need at least 2 frames, got {num_frames}")
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}, choose from {BACKENDS}")
        self.upsample_factor = upsample_factor
        self.frame_len = frame_len
        self.backend = backend
        self.scan_fn = compile_scan(backend)

        self.physical = PhysicalTract(num_frames)
        self.tenseness = nn.Parameter(torch.ones(num_frames, 1))

        f0s = upsample_frames(f0s, upsample_factor)
        phase = glottal_phase(f0s, frame_len // upsample_factor, sample_rate)
        self.register_buffer("phase", phase, persistent=False)

    def source(self, noise: Tensor | None = None) -> Tensor:
        """Glottal waveform. ``noise`` is uniform with the shape of ``phase``."""
        tenseness = unnormalize_params(
            self.tenseness, self.min_tenseness, self.max_tenseness
        )
        if noise is None:
            noise = torch.rand_like(self.phase)
        return glottis_make_waveform(
            upsample_frames(tenseness, self.upsample_factor), self.phase, noise
        )

    def forward(self, noise: Tensor | None = None) -> Tensor:
        """Audio of ``(num_frames - 1) * frame_len`` samples."""
        return process_diams(
            self.source(noise),
            self.physical(),
            self.glottal_reflection,
            self.lip_reflection,
            frame_size=self.frame_len,
            backend=self.backend,
            scan_fn=self.scan_fn,
        )

    def flax_params(self) -> dict:
        """Parameters as nested lists, laid out like the JAX parameter tree."""
        physical = self.physical

        def leaf(**params):
            return {"params": {k: v.tolist() for k, v in params.items()}}

        return {
            "params": {
                "physical": {
                    "params": {
                        "tongue": leaf(
                            tongue_diam=physical.tongue.tongue_diam,
                            tongue_idx=physical.tongue.tongue_idx,
                        ),
                        "throatconstriction": leaf(
                            constr_val=physical.throatconstriction.constr_val
                        ),
                        "lipconstriction": leaf(
                            constr_val=physical.lipconstriction.constr_val
                        ),
                    }
                },
                "tenses": self.tenseness.tolist(),
            }
        }


def process_diams(
    input: Tensor,
    diameters: Tensor,
    glottal_reflection: float = 0.75,
    lip_reflection: float = -0.85,
    frame_size: int = 1024,
    backend: str = "philtorch",
    scan_fn: Callable | None = None,
) -> Tensor:
    """Filter the glottal source through the tract.

    Args:
        input: source of at most ``(n_frames - 1) * frame_size`` samples.
        diameters: (n_frames, n_segments).
        glottal_reflection: reflection at the glottis.
        lip_reflection: reflection at the lips.
        frame_size: samples per frame.
        backend: ``"philtorch"``, ``"scan"`` (a step-by-step counterpart of the
            JAX simulation) or ``"associative_scan"``.
        scan_fn: compiled scan from :func:`compile_scan`. Default: run eagerly.

    Returns:
        ``(n_frames - 1) * frame_size`` samples.
    """
    if backend not in BACKENDS:
        raise ValueError(f"unknown backend {backend!r}, choose from {BACKENDS}")
    A = diameters**2
    reflections = (A[:, :-1] - A[:, 1:]) / (A[:, :-1] + A[:, 1:] + 1e-12)
    reflections = upsample_frames(reflections, frame_size)
    n = reflections.size(0)
    input = F.pad(input, (0, n - input.numel()))

    if backend == "scan":
        scan_fn = scan_fn or _scan_simulation
        return scan_fn(reflections, input, glottal_reflection, lip_reflection)

    # Junction coefficients k_0..k_S. philtorch's left-going waves have the opposite sign
    # of the original's, which flips every reflection but the glottal one.
    k = torch.cat(
        [
            reflections.new_full((n, 1), glottal_reflection),
            -reflections,
            reflections.new_full((n, 1), -lip_reflection),
        ],
        1,
    )
    # Two updates per sample, holding k and the input
    k = k.repeat_interleave(2, 0)
    x = input.repeat_interleave(2)
    gain = k.new_full((k.size(1) - 1,), DAMPING)
    if backend == "philtorch":
        lips = _run_philtorch(k, x, gain)
    else:
        lips = _run_associative_scan(k, x, gain, scan_fn or _associative_states)
    return lips.view(-1, 2).sum(1) * 0.25


def _run_philtorch(k: Tensor, x: Tensor, gain: Tensor) -> Tensor:
    """The wave that arrives at the lips after each update, of shape (2N,).

    ``k`` (2N, S + 1) and the input ``x`` (2N,) at junction 0 have one row per update.
    """
    # The output at step m is read before update m, so run one more step.
    # Its k and x are never used.
    k = F.pad(k, (0, 0, 0, 1))
    x = F.pad(x, (0, 1))
    y = waveguide(
        k, x[:, None], out_idx=None, right_out_idx=-1, gain=gain.expand(len(k), -1)
    )
    return y[1:, 0]


def _compose(first: tuple[Tensor, Tensor], second: tuple[Tensor, Tensor]):
    """The affine map h -> A h + b of ``first`` followed by ``second``."""
    A1, b1 = first
    A2, b2 = second
    return A2 @ A1, A2 @ b1 + b2


def _associative_states(A: Tensor, b: Tensor) -> Tensor:
    """States after each step of h -> A h + b, starting from rest."""
    return associative_scan(_compose, (A, b), 0, combine_mode="generic")[1]


def _run_associative_scan(
    k: Tensor, x: Tensor, gain: Tensor, scan_fn: Callable
) -> Tensor:
    """Same as :func:`_run_philtorch`, by composing the state updates in parallel.

    A state of the whole tube would need an 88x88 matrix per update. Instead, the two
    halves of the waves run as a batch of two half-rate models of 44 states.
    """
    sections = k.size(1) - 1
    if sections % 2:
        raise ValueError(f"the number of sections must be even, got {sections}")

    # The first half starts one update earlier, from rest: (2N, 2, S + 1) and (2N, 2)
    k = torch.stack([F.pad(k, (0, 0, 1, -1)), k], 1)
    x = torch.stack([F.pad(x, (1, -1)), x], 1)
    # even junctions scatter at the first update of a pair, odd ones at the second
    odd_junction = torch.arange(sections + 1, device=k.device) % 2 == 1
    k = torch.where(odd_junction, k[1::2], k[::2])
    A, B, _, _ = wg2ss(
        k.flatten(0, 1), out_idx=None, right_out_idx=-1, gain=gain, half_rate=True
    )
    A, B = A.unflatten(0, (-1, 2)), B.unflatten(0, (-1, 2))
    states = scan_fn(A, B * x[::2, :, None, None])
    # the last state is the wave that arrives at the lips
    return states[..., -1, 0].flatten()


def _scan_simulation(
    reflections: Tensor, input: Tensor, glottal_reflection: float, lip_reflection: float
) -> Tensor:
    """The JAX simulation: two updates of the whole lattice per sample."""

    def simulation_step(carry, x):
        R, L = carry
        reflection, sample = x
        output = 0
        for _ in range(2):
            w = reflection * (R[:-1] + L[1:])
            R, L = (
                torch.cat([L[:1] * glottal_reflection + sample, R[:-1] - w]) * DAMPING,
                torch.cat([L[1:] + w, R[-1:] * lip_reflection]) * DAMPING,
            )
            output = output + R[-1]
        return (R, L), output * 0.25

    zeros = reflections.new_zeros(reflections.size(1) + 1)
    return scan(simulation_step, (zeros, zeros.clone()), (reflections, input[:, None]))[
        1
    ]


def compile_scan(backend: str) -> Callable | None:
    """The compiled scan of ``backend``, or None for ``"philtorch"``, which has none."""
    if backend == "philtorch":
        return None
    fn = _scan_simulation if backend == "scan" else _associative_states
    # without fullgraph=True, training with "scan" crashes in inductor
    # (DataDependentOutputException)
    return torch.compile(fn, fullgraph=True)
