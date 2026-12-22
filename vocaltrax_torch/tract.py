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

The tract is a lattice of 44 tube sections. The original JAX code updates all of
its junctions twice per audio sample, holding the reflection coefficients ``k``
and the input ``x`` for both updates, and averages the two outputs. In such a
lattice the waves split into two sets that never interact (a wave crosses one
section per update, so junction index plus update count keeps its parity), and
holding ``x`` excites both. Each set is an ordinary half-rate waveguide
(one state per section at the audio rate) as computed by philtorch:

* ``exact=True`` runs both, as a batch of two. Both use ``k[n]`` at the even
  junctions; at the odd ones one uses ``k[n]`` and the other ``k[n + 1]``.
  This reproduces the JAX output to rounding error.
* ``exact=False`` runs one, with ``k[n + 1/2]`` at the odd junctions. The sets
  differ only through the change of ``k`` within a sample, which is tiny.

Both end with the 2-tap average of consecutive samples.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from philtorch.lpv import waveguide
from philtorch.lti.conversions import wg2ss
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
        exact: see the module docstring. Ignored by the ``"scan"`` backend.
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
        exact: bool = False,
        backend: str = "philtorch",
    ):
        super().__init__()
        if num_frames < 2:
            raise ValueError(f"need at least 2 frames, got {num_frames}")
        if backend not in BACKENDS:
            raise ValueError(f"unknown backend {backend!r}, choose from {BACKENDS}")
        self.upsample_factor = upsample_factor
        self.frame_len = frame_len
        self.exact = exact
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
            exact=self.exact,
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
    exact: bool = False,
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
        exact: see the module docstring. Ignored by ``backend="scan"``.
        backend: ``"philtorch"``, ``"scan"`` (a step-by-step counterpart of the
            JAX simulation, always exact) or ``"associative_scan"``.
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

    # junction coefficients k_0..k_S
    k = torch.cat(
        [
            reflections.new_full((n, 1), glottal_reflection),
            -reflections,
            reflections.new_full((n, 1), -lip_reflection),
        ],
        1,
    )
    next_k = torch.cat([k[1:], k[-1:]])
    odd = torch.arange(k.size(1), device=k.device) % 2 == 1
    if exact:
        k = torch.stack([k, torch.where(odd, next_k, k)])
    else:
        k = torch.where(odd, torch.lerp(k, next_k, 0.5), k)
    # The wave that reaches the lips at the end of a sample is read at the next step,
    # so run one more. Its k and x are never used.
    k = F.pad(k, (0, 0, 0, 1))
    x = F.pad(input, (0, 1))
    gain = k.new_full((k.size(-1) - 1,), DAMPING)

    if backend == "philtorch":
        y = _run_philtorch(k, x, gain)
    else:
        y = _run_associative_scan(k, x, gain, scan_fn or _associative_states)
    first, second = y if exact else (y, y)
    return (first[1:] + second[:-1]) * 0.25


def _run_philtorch(k: Tensor, x: Tensor, gain: Tensor) -> Tensor:
    """R_S of the waveguide(s) ``k`` (..., N, S + 1) driven at junction 0 by ``x`` (N,)."""
    y = waveguide(
        k,
        x[:, None].expand(*k.shape[:-1], 1),
        right_in_idx=0,
        out_idx=None,
        right_out_idx=-1,
        gain=gain.expand(k.size(-2), -1),
    )
    return y[..., 0]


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
    """Same as :func:`_run_philtorch`, by composing the state updates in parallel."""
    k = k.movedim(-2, 0)  # time first: (N, [batch,] S + 1)
    batch = k.shape[:-1]
    order = k.size(-1) - 1
    A, B, C, D = wg2ss(
        k.reshape(-1, order + 1),
        right_in_idx=0,
        out_idx=None,
        right_out_idx=-1,
        gain=gain,
    )
    x = x.view(-1, *[1] * (len(batch) - 1), 1, 1)
    A = A.reshape(*batch, order, order)
    b = B.reshape(*batch, order, 1) * x
    states = scan_fn(A, b)
    # state before each step, starting from rest
    states = torch.cat([torch.zeros_like(states[:1]), states[:-1]])
    C = C.expand(batch.numel(), -1, -1).reshape(*batch, 1, order)
    y = C @ states
    if D is not None:
        y = y + D.expand(batch.numel(), -1, -1).reshape(*batch, 1, 1) * x
    return y[..., 0, 0].movedim(0, -1)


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
