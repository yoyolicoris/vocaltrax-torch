"""f0 estimation matching ``crepe.predict`` (no Viterbi), with torchcrepe's network."""

import torch
import torch.nn.functional as F
import torchcrepe
from torch import Tensor

WINDOW = 1024


def estimate_f0(
    audio: Tensor,
    sample_rate: int,
    step_size: float,
    batch_size: int = 512,
) -> tuple[Tensor, Tensor]:
    """f0 in Hz and voicing confidence every ``step_size`` milliseconds.

    torchcrepe's own ``predict`` normalises frames and decodes slightly
    differently from crepe, so only its network is used here.
    """
    device = audio.device
    if sample_rate != torchcrepe.SAMPLE_RATE:
        audio = torchcrepe.resample(audio[None], sample_rate)[0]
    hop = int(torchcrepe.SAMPLE_RATE * step_size / 1000)
    frames = F.pad(audio, (WINDOW // 2, WINDOW // 2)).unfold(0, WINDOW, hop)

    probs = []
    with torch.no_grad():
        for batch in frames.split(batch_size):
            batch = batch - batch.mean(1, keepdim=True)
            batch = batch / batch.std(1, correction=0, keepdim=True).clamp_min(1e-8)
            probs.append(torchcrepe.infer(batch, "full", device))
    probs = torch.cat(probs)

    # average of the bins around the argmax, weighted by their activations
    confidence, center = probs.max(1)
    bins = torch.arange(probs.size(1), device=device)
    weights = probs * ((bins >= center[:, None] - 4) & (bins < center[:, None] + 5))
    cents = 1997.3794084376191 + torch.linspace(0, 7180, probs.size(1), device=device)
    freqs = 10 * 2 ** (weights @ cents / weights.sum(1) / 1200)
    return freqs, confidence
