# VocalTrax in PyTorch

A PyTorch port of [VocalTrax](https://github.com/PapayaResearch/vocaltrax) by Luke Mo, Manuel Cherep, Nikhil Singh, Quinn Langford and Pattie Maes, from the paper [Articulatory Synthesis of Speech and Diverse Vocal Sounds via Optimization](https://openreview.net/forum?id=kIDxwvWznF) ([sound examples](https://vocaltrax.media.mit.edu/)).

VocalTrax fits the controls of a vocal tract model (tongue, throat, lips and glottis) to a recording by gradient descent through the synthesizer.
The original simulates the tract with a loop over audio samples, which is slow on GPUs.
This port runs it as a time-varying waveguide filter with [philtorch](https://github.com/yoyolicoris/philtorch), whose GPU kernels work in parallel over time.
One training step on a 4.5 s recording takes 0.11 s on a consumer GPU, against 0.35 s for the original on its fastest device, the CPU.

- [`vocaltrax_torch/`](vocaltrax_torch) is the port, tested against the original.
- [`vocaltrax/`](vocaltrax) is the original JAX code with [a few additions](#changes-to-the-original-code) for a fair comparison.

## Installation

You need Linux (x86-64), [Pixi](https://pixi.sh), and an NVIDIA GPU with a driver for CUDA 13 to get the speeds below.
Pixi installs everything else on first use.
PyTorch and JAX live in separate environments, `default` and `jax`.

philtorch comes from an index that only keeps its latest development build.
If the locked build is gone, run `pixi update philtorch`.

## Usage

```bash
# PyTorch
pixi run synthesize general.target=vocaltrax/data/valentine.wav general.iters=1000

# JAX, where paths are relative to vocaltrax/
pixi run -e jax synthesize general.target=data/valentine.wav general.iters=1000
```

The audio and the fitted parameters (`params.json`) are saved under `logs/`, inside `vocaltrax/` for JAX.

Both versions are configured with [Hydra](https://hydra.cc/) and share the same options, listed in `conf/config.yaml` of each folder.
Set `general.sample_rate` to the rate of your file, for example 48000 for `data/example_*.wav`.

### Tract options

| Option          | PyTorch                                           | JAX                                  |
| --------------- | ------------------------------------------------- | ------------------------------------ |
| `tract.backend` | `philtorch` (default), `scan`, `associative_scan` | `scan` (default), `associative_scan` |
| `tract.exact`   | `false` (default), `true`                         | `false` (default), `true`            |

- `scan` is the original algorithm, a loop over samples. It is always exact.
- `philtorch` and `associative_scan` are parallel over time. They store a 44 × 44 matrix per sample, so their memory grows with the length of the recording.

The original updates the tract twice per sample, which amounts to two waveguides that differ by half a sample.
With `tract.exact=true`, the parallel backends run both and match the original to rounding error.
By default they run one that stands for both, at half the time and memory.
Its output differs from the original's by about 0.1 % at most in our tests, and the loss it reaches in the benchmark below is the same.

## Benchmarks

Measured on an NVIDIA RTX 5060 Ti (16 GB) and an Intel i7-7700K in single precision, with PyTorch 2.16, philtorch 0.9.1.dev33 and JAX 0.6.2.

### Training

Median time of a full training step on `valentine.wav` (4.5 s), and the loss after 60 steps:

| Implementation    | Backend                   | Device | Time per step | Loss  |
| ----------------- | ------------------------- | ------ | ------------- | ----- |
| **PyTorch**       | **`philtorch`**           | GPU    | **0.106 s**   | 0.963 |
| JAX               | `associative_scan`        | GPU    | 0.123 s       | 0.960 |
| PyTorch           | `associative_scan`        | GPU    | 0.140 s       | 0.962 |
| PyTorch           | `philtorch`, exact        | GPU    | 0.204 s       | 0.967 |
| JAX               | `associative_scan`, exact | GPU    | 0.278 s       | 0.961 |
| JAX               | `scan`                    | CPU    | 0.335 s       | 0.969 |
| Original JAX code | `scan`                    | CPU    | 0.354 s       | 0.958 |
| JAX               | `scan`                    | GPU    | 2.82 s        | –     |
| Original JAX code | `scan`                    | GPU    | 4.17 s        | –     |

"Original JAX code" is the upstream repository without the changes below.
The two `scan` runs on the GPU were stopped after 8 steps, so they have no comparable loss.
The other losses are equal within the variation between random seeds, about 0.01.

### Tract only

Median time of the forward and backward pass on 199,680 samples (4.5 s), without the compilation in the first call:

| Implementation | Backend            | Device | Folded: time | Folded: memory | Exact: time | Exact: memory |
| -------------- | ------------------ | ------ | ------------ | -------------- | ----------- | ------------- |
| **PyTorch**    | **`philtorch`**    | GPU    | **0.103 s**  | 5.3 GB         | **0.201 s** | 10.6 GB       |
| JAX            | `associative_scan` | GPU    | 0.116 s      | 6.3 GB         | 0.273 s     | 11.8 GB       |
| PyTorch        | `associative_scan` | GPU    | 0.138 s      | 5.3 GB         | N.A.       | > 16 GB       |
| JAX            | `scan` (original)  | CPU    | –            | –              | 0.314 s     | –             |
| JAX            | `scan` (original)  | GPU    | –            | –              | 2.89 s      | 0.1 GB        |
| PyTorch        | `scan`             | CPU    | –            | –              | 24.7 s      | –             |
| PyTorch        | `scan`             | GPU    | –            | –              | 94.2 s      | 0.2 GB        |

"Folded" is the default `tract.exact=false`, "exact" is `tract.exact=true`, and memory is the peak on the GPU.
Everything is compiled, with `torch.compile` in PyTorch and `jax.jit` in JAX, except `philtorch`, which has its own kernels.

To repeat a row:

```bash
pixi run benchmark --backend philtorch --exact --device cuda
pixi run -e jax benchmark --backend associative_scan --exact --device cuda
```

## Changes to the original code

`vocaltrax/` still runs the original algorithm by default, with these changes:

- the `associative_scan` backend, with the options above;
- the phase of the glottal source is the cumulative sum of the pitch; the original found it with a loop over samples that rescaled the current cycle whenever the pitch changed, so its pulses land at slightly different times;
- interpolating between frames and shaping the glottal pulses run in parallel instead of in loops, since their steps don't depend on each other;
- `benchmark.py`, which times the tract.

The port differs from the original in one behaviour: it raises an error if `general.sample_rate` doesn't match the file, where the original would continue with the wrong pitch.

## Tests

```bash
pixi run test
```

The tests check that the exact mode of the port matches the JAX code in double precision: the tract with every backend, and the gradients of the full training loss.
`vocaltrax_torch/tests/make_reference.py` computes the expected values.

## Credits

All credit for the method goes to the authors of VocalTrax.
Please cite their paper if you use this code:

```bibtex
@inproceedings{mo2024articulatory,
  title={Articulatory Synthesis of Speech and Diverse Vocal Sounds via Optimization},
  author={Mo*, Luke and Cherep*, Manuel and Singh*, Nikhil and Langford, Quinn and Maes, Patricia},
  booktitle={Audio Imagination: NeurIPS 2024 Workshop AI-Driven Speech, Music, and Sound Generation}
}
```

The PyTorch port relies on philtorch, described in [Accelerating Automatic Differentiation of Direct Form Digital Filters](https://openreview.net/forum?id=ZhwIyvtBNB):

```bibtex
@inproceedings{yu2025accelerating,
  title={Accelerating Automatic Differentiation of Direct Form Digital Filters},
  author={Yu, Chin-Yun and Fazekas, György},
  booktitle={Differentiable Systems and Scientific Machine Learning Workshop at EurIPS 2025},
  year={2025},
  url={https://openreview.net/forum?id=ZhwIyvtBNB}
}
```

VocalTrax itself builds on [Vocal Tract Area Estimation by Gradient Descent](https://github.com/dsuedholt/vocal-tract-grad) and [Pink Trombone](https://dood.al/pinktrombone/).
The code is under the original's [MIT License](LICENSE).
