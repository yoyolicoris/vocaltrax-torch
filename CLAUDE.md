# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

VocalTrax is the code for the NeurIPS Audio Imagination 2024 paper "Articulatory Synthesis of Speech and Diverse Vocal Sounds via Optimization".
It inverts a target recording into articulatory parameters by gradient descent through a differentiable JAX/Flax vocal tract model (derived from Pink Trombone and [vocal-tract-grad](https://github.com/dsuedholt/vocal-tract-grad)).
There is no dataset and no trained network: each run optimizes per-frame parameters for a single audio file.

The repository is a fork with two implementations:

- `vocaltrax/`: the original JAX code, plus an optional `associative_scan` tract (`tract_associative.py`).
  Its default settings must keep reproducing upstream's output and gradients to rounding error.
- `vocaltrax_torch/`: the PyTorch port, tested against reference values from the JAX code.

Keep changes in `vocaltrax/` to the minimum that a fair comparison needs, and report other problems there instead of fixing them.
Give both folders the same structure, commands and options: when one gets a command or an option, add it to the other.

## Commands

[Pixi](https://pixi.sh) manages one environment for both implementations; the tasks of the JAX code end in `-jax`.
Python stays at 3.13 and numpy below 2.5 because of Hydra and TensorFlow, which CREPE needs; `pixi.toml` has the details.

```bash
# Fit a target; Hydra overrides are passed through
pixi run synthesize general.iters=999                 # PyTorch
JAX_PLATFORMS=cpu pixi run synthesize-jax general.iters=999   # JAX; the default scan is about 10x slower on the GPU

# Swap config groups
pixi run synthesize spectrogram=spec preloss=norm optimizer=adam

# Tests that every backend of the port matches JAX (on CPU, and on CUDA if available)
pixi run test
pixi run pytest vocaltrax_torch/tests -k philtorch

# Regenerate the reference values, after a change to the JAX model
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 pixi run python vocaltrax_torch/tests/make_reference.py

# Time one tract backend, with the same flags for both
pixi run benchmark --backend associative_scan --device cuda
pixi run benchmark-jax --backend associative_scan --device cuda

# Format the port (not vocaltrax/, which keeps upstream's style)
pixi exec ruff format vocaltrax_torch
```

There is no linter config or build step.
The tests don't cover `associative_scan` in JAX, so after a change to it, compare it with `scan` in float64.
`philtorch` comes from an index that only keeps its newest development build, so if the locked wheel is gone, run `pixi update philtorch`.

`vocaltrax/` is not a package: its imports (`from tract import ...`), Hydra `_target_` paths and default paths assume that directory as the working directory, which the pixi task sets.
`vocaltrax_torch/` is a package with relative imports and runs from the repository root.

Results go to `logs/` (`vocaltrax/logs/` for JAX), in `<target>/<optimizer>/<spectrogram>/<preloss>/<datetime>/`: `0.wav` (initial parameters), `<i>.wav` every `general.log_every` iterations, and the final `params.json`.

## Architecture

Both implementations share this structure and most file names; the details below describe the JAX code.
`synthesize.py` holds the whole pipeline:

1. Load the target, mix it to mono and pad it.
   The zeros that complete the last frame are added at the start as well, an upstream slip that the port copies to train on the same signal.
2. Estimate one f0 per frame with CREPE, setting it to 0 where confidence is at most 0.5.
   The f0 is a fixed input to the model and is not optimized, so the glottal phase, which needs a loop over the samples, is computed once from it (`glottis_make_phase`, `glottal_phase` in the port).
3. Initialize `VocalTract` (`tract.py`), whose `__call__` takes no input: the parameters alone determine the audio.
4. Minimize the MSE between `preloss(spectrogram(audio))` and the same transform of the target.

Forward model in `VocalTract.__call__`:

- `PhysicalTract` produces 44 tube diameters per frame by applying `Tongue`, then `ThroatConstriction`, then `LipConstriction` to the base diameters.
  These submodules are written for a single frame, and `PhysicalTract` applies `vmap` over frames to both their `init` and `apply`, storing the resulting parameter trees as its own `self.param` entries.
- `glottis_make_waveform` (`glottis.py`) generates the LF-model glottal source plus aspiration noise from tenseness and the phase.
  Tenseness and f0 are first upsampled by `upsample_glottis`, so the glottis runs on sub-frames of `frame_length // upsample_glottis` samples.
- `process_diams` converts diameters to reflection coefficients, interpolates them to the sample rate and runs the waveguide with `jax.lax.scan`, taking two simulation steps per sample.

### Tract backends

`tract.backend` selects how the waveguide runs: `scan` (default) or `associative_scan` in JAX, and `philtorch` (default), `scan` or `associative_scan` in PyTorch.
All of them must give the same output to rounding error.
The original updates the tube twice per sample with the same reflections and source, so `philtorch` runs its native-rate waveguide for two steps per sample, with both repeated.
Running it for one step per sample would double the length of the tube and halve its resonances.
These updates split the waves into two halves that never meet, which all the parallel backends run as a batch of two.
The parallel backends store two 44x44 matrices per sample, one for each half, so memory grows with the length of the target.
PyTorch's `associative_scan` needs the most: training on the default target only fits a 16 GB GPU with `PYTORCH_ALLOC_CONF=expandable_segments:True`, which avoids memory fragmentation.

### Parameter conventions

- Every learnable parameter is stored normalized to [0, 1] and mapped to its physical range with `unnormalize_params` inside the module.
  The training loop clips the entire parameter tree to [0, 1] after each update, so new parameters must follow this convention.
- Every `smooth_every` iterations, parameters whose first dimension equals the number of frames are blended with a Savitzky-Golay smoothed version (`general.blend`).
  The filter window is 10 frames, so targets shorter than 10 frames fail at that step.
  The loss jumps at that step and takes a while to recover, so don't stop or compare losses at a multiple of `smooth_every`.

### Frame and length conventions

- `upsample_frames` interpolates between consecutive frames, so N frames produce `(N - 1) * factor` samples.
  The synthesized audio is therefore one frame shorter than the target, which is truncated to match before computing the loss.
- The synthesizer advances by `frame_length` per frame and never sees `hop_length`, which only affects framing and CREPE.
  Setting them to different values misaligns the output with the target.
- `frame_length` must be divisible by `upsample_glottis`.

## Configuration

Hydra config lives in the `conf/` of each folder, and its defaults are the ones used for the paper.
To add a spectrogram, preloss or optimizer, write the function and add a YAML file with `name` and `fun._target_` in the matching group.
Spectrogram and preloss functions are instantiated with `_partial_=True` and take the array as their only remaining argument, while optimizers receive the learning rate from `general.lr`.

- `general.sample_rate` is not checked against the file and there is no resampling.
  The PyTorch port raises an error on a mismatch.
  The `data/example_*.wav` files are 48 kHz while the default is 44100, so pass `general.sample_rate=48000` for them.
- `general.hop_length` is the synthesis frame hop, while `general.audio_hop_length` is the spectrogram hop.
- `system.device` only works in the PyTorch port. In JAX, select the device through JAX itself (e.g. `JAX_PLATFORMS`).
- In `vocaltrax/`, the dataclasses in `config.py` are registered as `base_config`, but `config.yaml` does not list it in its defaults, so they document the schema without enforcing it.
  The PyTorch port has no such file.
