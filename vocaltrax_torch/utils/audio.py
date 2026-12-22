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

"""Spectrograms with the output of the audax ones: (batch, frames, bins)."""

import math
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch import Tensor

CHUNK = 100000


@lru_cache
def _window(size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    return torch.hann_window(size, periodic=False, dtype=dtype, device=device)


@lru_cache
def _fbank(n_freqs, n_mels, sample_rate, f_min, f_max, device, dtype) -> Tensor:
    """HTK mel filterbank of shape (n_freqs, n_mels), without normalisation."""
    all_freqs = torch.linspace(0, sample_rate // 2, n_freqs, dtype=dtype, device=device)
    m_min, m_max = (2595 * math.log10(1 + f / 700) for f in (f_min, f_max))
    m_pts = torch.linspace(m_min, m_max, n_mels + 2, dtype=dtype, device=device)
    f_pts = 700 * (10 ** (m_pts / 2595) - 1)
    f_diff = f_pts.diff()
    slopes = f_pts[None] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return torch.minimum(down, up).clamp_min(0)


def _spectrogram(x: Tensor, n_fft, win_length, hop_length, pad, power) -> Tensor:
    """Spectrogram of (batch, time) signals.

    As in audax and unlike ``torch.stft``, a window longer than ``n_fft`` still
    sets the framing, but only the first ``n_fft`` windowed samples are
    transformed.
    """
    if pad > 0:
        x = F.pad(x, (pad, pad))
    x = F.pad(x[:, None], (n_fft // 2, n_fft // 2), mode="reflect")[:, 0]
    frames = x.unfold(-1, win_length, hop_length) * _window(
        win_length, x.device, x.dtype
    )
    return torch.fft.rfft(frames, n=n_fft).abs() ** power


def _mel(spec: Tensor, n_mels, sample_rate, f_min, f_max) -> Tensor:
    fb = _fbank(
        spec.size(-1), n_mels, sample_rate, f_min, f_max, spec.device, spec.dtype
    )
    return spec @ fb


def _chunk(audio_input: Tensor) -> Tensor:
    """Zero-pad to a multiple of CHUNK samples and stack the chunks."""
    return F.pad(audio_input, (0, -audio_input.numel() % CHUNK)).view(-1, CHUNK)


def spec(audio_input: Tensor, n_fft, win_length, hop_length, pad, power) -> Tensor:
    return _spectrogram(_chunk(audio_input), n_fft, win_length, hop_length, pad, power)


def melspec(
    audio_input: Tensor,
    n_fft,
    win_length,
    hop_length,
    pad,
    power,
    n_mels,
    sample_rate,
    f_min,
    f_max,
) -> Tensor:
    s = spec(audio_input, n_fft, win_length, hop_length, pad, power)
    return _mel(s, n_mels, sample_rate, f_min, f_max)


def multiscalemel(
    audio_input: Tensor, n_fft, pad, power, n_mels, sample_rate, f_min, f_max
) -> Tensor:
    """Mel spectrograms with windows of 512, 1024 and 2048, concatenated in time."""
    return torch.cat(
        [
            _mel(
                _spectrogram(audio_input[None], n_fft, size, size // 2, pad, power),
                n_mels,
                sample_rate,
                f_min,
                f_max,
            )
            for size in (512, 1024, 2048)
        ],
        1,
    )


def combined(
    audio_input: Tensor,
    n_fft,
    win_length,
    hop_length,
    pad,
    power,
    n_mels,
    sample_rate,
    f_min,
    f_max,
) -> Tensor:
    """Linear and mel spectrograms, concatenated in frequency."""
    # as in the original, without the chunking of spec and melspec
    s = _spectrogram(audio_input[None], n_fft, win_length, hop_length, pad, power)
    return torch.cat([s, _mel(s, n_mels, sample_rate, f_min, f_max)], 2)
