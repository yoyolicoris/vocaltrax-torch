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


class Constriction(nn.Module):
    """Scale the diameters of some segments by ``1 - value``, one value per frame."""

    constr_idx: int
    constr_val_min = -0.99
    constr_val_max = 0.99

    def __init__(self, num_frames: int):
        super().__init__()
        self.constr_val = nn.Parameter(torch.full((num_frames,), 0.5))

    def affected(self, indices: Tensor) -> Tensor:
        raise NotImplementedError

    def forward(self, curr_diam: Tensor) -> Tensor:
        value = unnormalize_params(
            self.constr_val, self.constr_val_min, self.constr_val_max
        )
        indices = torch.arange(curr_diam.size(1), device=curr_diam.device)
        return torch.where(
            self.affected(indices), curr_diam * (1 - value[:, None]), curr_diam
        )


class ThroatConstriction(Constriction):
    constr_idx = 12

    def affected(self, indices: Tensor) -> Tensor:
        return indices <= self.constr_idx


class LipConstriction(Constriction):
    constr_idx = 39

    def affected(self, indices: Tensor) -> Tensor:
        return indices >= self.constr_idx
