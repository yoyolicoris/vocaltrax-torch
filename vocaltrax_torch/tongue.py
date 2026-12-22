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
from torch import Tensor, nn

from .utils.misc import unnormalize_params


class Tongue(nn.Module):
    """Raised-cosine tongue body, one position and diameter per frame."""

    tongue_diam_min = 2.05
    tongue_diam_max = 3.5
    tongue_idx_min = 12
    tongue_idx_max = 29

    blade_start = 10
    lip_start = 39
    tip_start = 32
    grid_offset = 1.7

    def __init__(self, num_frames: int):
        super().__init__()
        self.tongue_diam = nn.Parameter(torch.full((num_frames,), 0.5))
        self.tongue_idx = nn.Parameter(torch.full((num_frames,), 0.5))
        curve_mod = torch.ones(self.lip_start - self.blade_start)
        curve_mod[0], curve_mod[-1], curve_mod[-2] = 0.94, 0.8, 0.94
        self.register_buffer("curve_mod", curve_mod, persistent=False)
        idxs = torch.arange(self.blade_start, self.lip_start)
        self.register_buffer("idxs", idxs, persistent=False)

    def forward(self, base_diam: Tensor) -> Tensor:
        """Put the tongue into ``base_diam`` of shape (frames, segments)."""
        idx = unnormalize_params(
            self.tongue_idx, self.tongue_idx_min, self.tongue_idx_max
        )
        diam = unnormalize_params(
            self.tongue_diam, self.tongue_diam_min, self.tongue_diam_max
        )

        t = (
            1.1
            * torch.pi
            * (idx[:, None] - self.idxs)
            / (self.tip_start - self.blade_start)
        )
        fixed_diam = 2 + (diam[:, None] - 2) / 1.5
        curve = (1.5 - fixed_diam + self.grid_offset) * torch.cos(t) * self.curve_mod
        return torch.cat(
            [
                base_diam[:, : self.blade_start],
                1.5 - curve,
                base_diam[:, self.lip_start :],
            ],
            1,
        )
