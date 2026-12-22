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

"""Schema of the Hydra config."""

from dataclasses import dataclass
from typing import Any


@dataclass
class General:
    # Directory to log results
    log_dir: str
    # Log frequency
    log_every: int
    # Path to target sound
    target: str

    # Sampling rate for the target
    sample_rate: int
    # Frame length
    frame_length: int
    # Hop length
    hop_length: int
    # Upsample glottis
    upsample_glottis: int

    # Number of iterations
    iters: int
    # Learning rate
    lr: float

    # Smoothing blend
    blend: float
    # Smoothing frequency
    smooth_every: int

    # Audio processing parameters
    n_fft: int
    win_length: int
    audio_hop_length: int
    pad: int
    power: float
    n_mels: int
    f_min: float
    f_max: float


@dataclass
class Spectrogram:
    name: str
    fun: Any


@dataclass
class Preloss:
    name: str
    fun: Any


@dataclass
class Optimizer:
    name: str
    fun: Any


@dataclass
class Tract:
    # Simulation backend: "philtorch", "scan" or "associative_scan"
    backend: str
    # Reproduce the JAX model exactly (ignored by "scan", which always does)
    exact: bool


@dataclass
class System:
    # Random seed for reproducibility
    seed: int
    # Device to run process on. Options: ["cpu", "cuda"]
    device: str


@dataclass
class Config:
    spectrogram: Spectrogram
    preloss: Preloss
    optimizer: Optimizer
    general: General
    tract: Tract
    system: System
