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


def upsample_frames(frames: Tensor, upsample_factor: int) -> Tensor:
    """Linear interpolation: (n_frames, dims) -> ((n_frames - 1) * factor, dims)."""
    w = (
        torch.arange(upsample_factor, dtype=frames.dtype, device=frames.device)
        / upsample_factor
    )
    w = w[None, :, None]
    return (frames[:-1, None] * (1 - w) + frames[1:, None] * w).flatten(0, 1)


def unnormalize_params(normalized_params, minimum, maximum):
    return minimum + normalized_params * (maximum - minimum)


def preloss_norm(spec: Tensor) -> Tensor:
    return spec


def preloss_log(spec: Tensor) -> Tensor:
    return torch.log10(torch.abs(spec) + 1e-6)


def mse(pred: Tensor, target: Tensor) -> Tensor:
    return torch.mean(torch.square(pred - target))
