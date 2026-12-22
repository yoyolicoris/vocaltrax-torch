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

"""Fit articulatory parameters to a target sound.

Run from the repository root: ``python -m vocaltrax_torch.synthesize``.
"""

import json
import os
import warnings
from datetime import datetime

import hydra
import numpy as np
import scipy.signal
import soundfile
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from .config import Config
from .tract import VocalTract
from .utils.hydra import print_config
from .utils.misc import mse
from .utils.pitch import estimate_f0

config_store = hydra.core.config_store.ConfigStore.instance()
config_store.store(name="base_config", node=Config)


def resolve_device(name: str) -> str:
    if name.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA is not available, running on the CPU")
        return "cpu"
    return name


def load_target(
    path: str, sample_rate: int, frame_length: int
) -> tuple[np.ndarray, int]:
    """Mono float32 audio, zero-padded as in the original.

    With ``k`` samples missing to a multiple of ``frame_length``, ``k`` zeros are
    added at the start as well as at the end.
    """
    target, sr = soundfile.read(path, dtype="float32")
    if sr != sample_rate:
        raise ValueError(
            f"{path} is sampled at {sr} Hz but general.sample_rate is {sample_rate}; "
            f"pass general.sample_rate={sr}"
        )
    if target.ndim == 2:
        target = target.mean(axis=1)
    # a scalar width pads both sides, like the original's jnp.pad
    return np.pad(target, -len(target) % frame_length), sr


@torch.no_grad()
def smooth(params, blend: float) -> None:
    """Blend every parameter with its Savitzky-Golay filtered version over frames."""
    for p in params:
        filtered = scipy.signal.savgol_filter(p.cpu().numpy(), 10, 7, axis=0)
        p.lerp_(torch.from_numpy(filtered).to(p), blend)


@hydra.main(config_path="conf", config_name="config", version_base="1.3")
def main(cfg: Config) -> None:
    OmegaConf.resolve(cfg)
    print_config(cfg)

    torch.manual_seed(cfg.system.seed)
    device = resolve_device(cfg.system.device)

    # Load the target and count its frames
    frame_length, hop_length = cfg.general.frame_length, cfg.general.hop_length
    target, sr = load_target(cfg.general.target, cfg.general.sample_rate, frame_length)
    n_frames = max(0, (len(target) - frame_length) // hop_length + 1)
    if n_frames < 2:
        raise ValueError(
            f"{cfg.general.target} has {n_frames} frame(s), need at least 2"
        )

    log_dir = os.path.join(
        cfg.general.log_dir,
        os.path.splitext(os.path.basename(cfg.general.target))[0],  # Target name
        cfg.optimizer.name,
        cfg.spectrogram.name,
        cfg.preloss.name,
        datetime.now().strftime("%a-%b-%d-%Y_%I-%M%p"),
    )
    os.makedirs(log_dir, exist_ok=True)

    target = torch.from_numpy(target).to(device)

    # Fundamental frequency of each frame, 0 when unvoiced
    step_size = np.floor((hop_length / sr) * 1000)
    freqs, conf = estimate_f0(target, sr, step_size)
    freqs = (freqs * (conf > 0.5))[:n_frames]

    tract = VocalTract(
        num_frames=n_frames,
        upsample_factor=cfg.general.upsample_glottis,
        frame_len=frame_length,
        sample_rate=cfg.general.sample_rate,
        f0s=freqs[:, None],
        exact=cfg.tract.exact,
        backend=cfg.tract.backend,
    ).to(device)

    optimizer = hydra.utils.instantiate(cfg.optimizer.fun, _partial_=True)(
        tract.parameters(), lr=cfg.general.lr
    )
    preloss_func = hydra.utils.instantiate(cfg.preloss.fun, _partial_=True)
    spec_func = hydra.utils.instantiate(cfg.spectrogram.fun, _partial_=True)

    def write(name, audio):
        soundfile.write(os.path.join(log_dir, name), audio.detach().cpu().numpy(), sr)

    with torch.no_grad():
        audio = tract()
        loss_target = preloss_func(spec_func(target[: len(audio)]))

    # Log initial params
    write("0.wav", audio)

    pbar = tqdm(range(cfg.general.iters))
    for i in pbar:
        if (i + 1) % cfg.general.smooth_every == 0:
            smooth(tract.parameters(), cfg.general.blend)

        optimizer.zero_grad()
        audio = tract()
        loss = mse(preloss_func(spec_func(audio)), loss_target)
        loss.backward()
        optimizer.step()

        # Clip parameters between [0, 1]
        with torch.no_grad():
            for p in tract.parameters():
                p.clamp_(0, 1)

        pbar.set_postfix({"loss": loss.item()})
        if (i + 1) % cfg.general.log_every == 0:
            write(f"{i + 1}.wav", audio)

    with open(os.path.join(log_dir, "params.json"), "w") as f:
        json.dump(tract.flax_params(), f, indent=4)


if __name__ == "__main__":
    main()
