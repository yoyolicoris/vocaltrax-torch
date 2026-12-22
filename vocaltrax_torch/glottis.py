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

import torch
from torch import Tensor

from .utils.misc import upsample_frames


def glottal_phase(freqs: Tensor, frame_len: int, sample_rate: int) -> Tensor:
    """Position within the glottal cycle of every sample.

    It loops over the samples but only depends on f0, which is not optimised, so call
    it once.

    Args:
        freqs: f0 in Hz of shape (n_frames + 1, 1), 0 when unvoiced.
        frame_len: samples per frame.
        sample_rate: sampling rate in Hz.

    Returns:
        Tensor of shape (n_frames, frame_len).
    """
    periods = 1 / upsample_frames(freqs, frame_len)[:, 0]
    accumulate = 0.0
    phase = []
    for i, period in enumerate(periods.tolist()):
        t = i / sample_rate
        if t + accumulate > period:
            accumulate -= period
        phase.append((t + accumulate) / period)
    return freqs.new_tensor(phase).view(-1, frame_len)


def glottis_make_waveform(tenseness: Tensor, phase: Tensor, noise: Tensor) -> Tensor:
    """LF-model glottal source plus aspiration noise.

    Args:
        tenseness: (n_frames + 1, 1). The last frame is unused.
        phase: (n_frames, frame_len), from :func:`glottal_phase`.
        noise: (n_frames, frame_len), uniform in [0, 1).

    Returns:
        (n_frames * frame_len,)
    """
    tenseness = tenseness[:-1]
    params = setup_lf(tenseness)
    result = torch.where(
        phase > params["Te"],
        (-torch.exp(-params["epsilon"] * (phase - params["Te"])) + params["shift"])
        / params["delta"],
        params["EO"]
        * torch.exp(params["alpha"] * phase)
        * torch.sin(params["omega"] * phase),
    )
    result = result * tenseness**0.25
    aspiration = (1 - torch.sqrt(tenseness)) * 0.2 * (noise - 0.5) * 0.2
    return (result + aspiration).flatten()


def setup_lf(tenseness: Tensor) -> dict[str, Tensor]:
    """
    Returns parameters of Liljencrants-Fant (LF) model of GFD waveform based on tenseness.
    https://www.tara.tcd.ie/bitstream/handle/2262/92586/Gobl%20-%20Reshaping%20the%20transformed%20LF%20model%20-%20Interspeech2017.pdf;jsessionid=766CC7D94CED11EDA65F1098918A18D1?sequence=1
    """
    Rd = torch.clip(3 * (1 - tenseness), 0.5, 2.7)

    Ra = -0.01 + 0.048 * Rd
    Rk = 0.224 + 0.118 * Rd
    Rg = (Rk / 4) * (0.5 + 1.2 * Rk) / (0.11 * Rd - Ra * (0.5 + 1.2 * Rk))

    Ta = Ra
    Tp = 1 / (2 * Rg)
    Te = Tp + Tp * Rk

    epsilon = 1 / Ta
    shift = torch.exp(-epsilon * (1 - Te))
    delta = 1 - shift

    rhs_integral = (1 / epsilon) * (shift - 1) + (1 - Te) * shift
    rhs_integral = rhs_integral / delta

    lower_integral = -(Te - Tp) / 2 + rhs_integral
    upper_integral = -lower_integral

    omega = torch.pi / Tp
    s = torch.sin(omega * Te)
    y = -torch.pi * s * upper_integral / (Tp * 2)
    z = torch.log(y)
    alpha = z / (Tp / 2 - Te)
    EO = -1 / (s * torch.exp(alpha * Te))

    return {
        "alpha": alpha,
        "EO": EO,
        "epsilon": epsilon,
        "shift": shift,
        "delta": delta,
        "Te": Te,
        "omega": omega,
    }
