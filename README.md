# VocalTrax in PyTorch

A PyTorch port of [VocalTrax](https://github.com/PapayaResearch/vocaltrax), which fits the controls of a vocal tract model to a recording by gradient descent.

- [`vocaltrax_torch/`](vocaltrax_torch): the port.
- [`vocaltrax/`](vocaltrax): the original JAX code, with [a few changes](#changes-to-the-original-code) for a fair comparison.

## How it works

### The original system
VocalTrax models the tract as a tube of 44 sections, each carrying a wave $`f_j^+`$ towards the lips and a wave $`f_j^-`$ towards the glottis.
At every step, each junction between two sections transmits and reflects both waves, by a coefficient $`k_j`$ that follows from their areas:

```math
\begin{aligned}
f_{j+1}^+[n+1] &= (1 + k_j[n])\,f_j^+[n] - k_j[n]\,f_{j+1}^-[n], \\
f_j^-[n+1] &= k_j[n]\,f_j^+[n] + (1 - k_j[n])\,f_{j+1}^-[n].
\end{aligned}
```

Each step also damps the waves slightly, which is left out here.

The original runs two steps per audio sample in a loop, both with the same coefficients and source.
The steps are tiny and each one waits for the last, so a GPU can't speed them up.

### As a state space
A step is linear, and moves every wave to a neighbouring junction: from an even one to an odd one, or the other way round.
With $`\mathbf{h}_e`$ the waves that arrive at the even junctions, $`\mathbf{h}_o`$ those that arrive at the odd ones, and $`x`$ the glottal source,

```math
\begin{bmatrix} \mathbf{h}_e[n+1] \\ \mathbf{h}_o[n+1] \end{bmatrix}
=
\begin{bmatrix} 0 & A_o[n] \\ A_e[n] & 0 \end{bmatrix}
\begin{bmatrix} \mathbf{h}_e[n] \\ \mathbf{h}_o[n] \end{bmatrix}
+
\begin{bmatrix} 0 \\ B_e \end{bmatrix} x[n],
```

where $`A_e`$ scatters at the even junctions, $`A_o`$ at the odd ones, and $`B_e`$ feeds in the source at the glottis.
Audio sample $`m`$ comes from the wave that arrives at the lips after each of its two steps:

```math
y[m] = \frac{f_{44}^+[2m+1] + f_{44}^+[2m+2]}{4}.
```

This is the waveguide filter of [philtorch](https://philtorch.readthedocs.io/en/latest/api/generated/philtorch.lpv.waveguide.html), run at twice the audio rate with every coefficient and source sample repeated.
The port therefore matches the original to rounding error.

### Parallel over time
In this form the steps no longer have to run one by one: philtorch computes them using parallel scan on the GPU, along with their gradients.
It also uses that two steps in a row combine into a block-diagonal matrix:

```math
\begin{bmatrix} 0 & A_o[n+1] \\ A_e[n+1] & 0 \end{bmatrix}
\begin{bmatrix} 0 & A_o[n] \\ A_e[n] & 0 \end{bmatrix}
=
\begin{bmatrix} A_o[n+1]\,A_e[n] & 0 \\ 0 & A_e[n+1]\,A_o[n] \end{bmatrix}.
```

The 88 waves are two halves that never meet, so they run as a batch of two filters with 44 states and one step per audio sample.

## Usage

```bash
pixi install

# PyTorch
pixi run synthesize general.target=vocaltrax/data/valentine.wav general.iters=999

# JAX, with paths relative to vocaltrax/; its default backend is faster on the CPU
JAX_PLATFORMS=cpu pixi run synthesize-jax general.target=data/valentine.wav general.iters=999
```

If `pixi install` can't find philtorch, run `pixi update philtorch`; its index only keeps the newest build.

Results are saved under `logs/`.
Options are listed in `conf/config.yaml`; set `general.sample_rate` to the rate of your file.
The parameters are smoothed every 200 steps, which raises the loss for a while, so avoid stopping at a multiple of 200.

### Tract options

| Option          | PyTorch                                           | JAX                                  |
| --------------- | ------------------------------------------------- | ------------------------------------ |
| `tract.backend` | `philtorch` (default), `scan`, `associative_scan` | `scan` (default), `associative_scan` |

`scan` is the original loop.
`associative_scan` is the same parallel scan as philtorch's, using the framework's own function.

## Benchmarks

NVIDIA RTX 5060 Ti (16 GB) and Intel i7-7700K, single precision, PyTorch 2.16, philtorch 0.9.1.dev37, JAX 0.12.2.
Everything but `philtorch` is compiled; compile time is excluded.
PyTorch's `associative_scan` ran with `PYTORCH_ALLOC_CONF=expandable_segments:True`; without it, it runs out of memory.

### Training

Median time per step on `valentine.wav` (4.5 s), and the loss after 999 steps (– if stopped earlier).
"Patched" is the original with only the two fixes that it needs to run on current versions of Python and JAX.

#### GPU

| Implementation             | Backend            | Time per step | Loss  |
| -------------------------- | ------------------ | ------------- | ----- |
| **PyTorch**                | **`philtorch`**    | **0.188 s**   | 0.715 |
| JAX                        | `associative_scan` | 0.223 s       | 0.714 |
| PyTorch                    | `associative_scan` | 0.287 s       | 0.717 |
| JAX                        | `scan`             | 2.58 s        | –     |
| Original JAX code, patched | `scan`             | 5.33 s        | –     |

#### CPU

| Implementation             | Backend | Time per step | Loss  |
| -------------------------- | ------- | ------------- | ----- |
| JAX                        | `scan`  | 0.266 s       | 0.712 |
| Original JAX code, patched | `scan`  | 0.517 s       | 0.715 |

### Tract only

Median time of the forward and backward pass on 199,680 samples (4.5 s), and its peak memory on the GPU.

#### GPU

| Implementation | Backend            | Time        | Memory  |
| -------------- | ------------------ | ----------- | ------- |
| **PyTorch**    | **`philtorch`**    | **0.186 s** | 10.5 GB |
| JAX            | `associative_scan` | 0.216 s     | 11.8 GB |
| PyTorch        | `associative_scan` | 0.284 s     | 13.4 GB |
| JAX            | `scan`             | 3.07 s      | 0.3 GB  |
| PyTorch        | `scan`             | 94.2 s      | 0.2 GB  |

#### CPU

| Implementation | Backend | Time    |
| -------------- | ------- | ------- |
| JAX            | `scan`  | 0.230 s |
| PyTorch        | `scan`  | 24.7 s  |

### Repeat a tract-only row

Use `--device cpu` for the CPU.

```bash
pixi run benchmark --backend philtorch --device cuda
PYTORCH_ALLOC_CONF=expandable_segments:True pixi run benchmark --backend associative_scan --device cuda
pixi run benchmark-jax --backend associative_scan --device cuda
```

## Changes to the original code

- Added the `associative_scan` backend and a benchmark.
- The glottal phase is computed once instead of at every step.
- Frame interpolation and glottal pulse shaping run in parallel.
- The `scan` loop builds its arrays with `concatenate` instead of index updates, which are slow in JAX 0.12.
- Two small fixes for current versions of Python and JAX.

## Credits

The method is by the authors of VocalTrax, which builds on [vocal-tract-grad](https://github.com/dsuedholt/vocal-tract-grad) and [Pink Trombone](https://dood.al/pinktrombone/).
Please cite their paper, and philtorch's for the port:

```bibtex
@inproceedings{mo2024articulatory,
  title={Articulatory Synthesis of Speech and Diverse Vocal Sounds via Optimization},
  author={Mo*, Luke and Cherep*, Manuel and Singh*, Nikhil and Langford, Quinn and Maes, Patricia},
  booktitle={Audio Imagination: NeurIPS 2024 Workshop AI-Driven Speech, Music, and Sound Generation}
}

@inproceedings{yu2025accelerating,
  title={Accelerating Automatic Differentiation of Direct Form Digital Filters},
  author={Yu, Chin-Yun and Fazekas, György},
  booktitle={Differentiable Systems and Scientific Machine Learning Workshop at EurIPS 2025},
  year={2025},
  url={https://openreview.net/forum?id=ZhwIyvtBNB}
}
```

Released under the original's [MIT License](LICENSE).
