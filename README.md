# VocalTrax in PyTorch

A PyTorch port of [VocalTrax](https://github.com/PapayaResearch/vocaltrax), which fits the controls of a vocal tract model to a recording by gradient descent.

- [`vocaltrax_torch/`](vocaltrax_torch): the port.
- [`vocaltrax/`](vocaltrax): the original JAX code, with [a few changes](#changes-to-the-original-code) for a fair comparison.

## How it works

### The original system
VocalTrax models the tract as a tube of 44 sections, each carrying a wave $`R_j`$ towards the lips and a wave $`L_j`$ towards the glottis.
Every junction between two sections reflects part of both waves, by a coefficient $`r_j`$ that follows from their areas (leaving out a small damping):

```math
\begin{aligned}
R_{j+1} &\leftarrow R_j - r_j\,(R_j + L_{j+1}), \\
L_j &\leftarrow L_{j+1} + r_j\,(R_j + L_{j+1}).
\end{aligned}
```

All 88 waves are updated twice per audio sample, at $`n`$ and $`n + 1/2`$, in a loop.
The updates are tiny and each one waits for the last, so a GPU can't speed them up.

### As a state space
An update is linear, and moves every wave to a neighbouring junction: from an even one to an odd one, or the other way round.
With $`\mathbf{z}_\text{e}`$ the waves that arrive at the even junctions and $`\mathbf{z}_\text{o}`$ those that arrive at the odd ones,

```math
\begin{bmatrix} \mathbf{z}_\text{e} \\ \mathbf{z}_\text{o} \end{bmatrix}\!\left[n + \tfrac{1}{2}\right]
=
\begin{bmatrix} \mathbf{0} & \mathbf{O}[n] \\ \mathbf{E}[n] & \mathbf{0} \end{bmatrix}
\begin{bmatrix} \mathbf{z}_\text{e} \\ \mathbf{z}_\text{o} \end{bmatrix}\![n]
+
\begin{bmatrix} \mathbf{0} \\ \mathbf{b} \end{bmatrix} x[n],
```

where $`\mathbf{E}`$ scatters at the even junctions and $`\mathbf{O}`$ at the odd ones.

### One step per sample
The updates at $`n`$ and $`n + 1/2`$ combine into a block-diagonal matrix:

```math
\begin{bmatrix} \mathbf{0} & \mathbf{O}[n + \tfrac{1}{2}] \\ \mathbf{E}[n + \tfrac{1}{2}] & \mathbf{0} \end{bmatrix}
\begin{bmatrix} \mathbf{0} & \mathbf{O}[n] \\ \mathbf{E}[n] & \mathbf{0} \end{bmatrix}
=
\begin{bmatrix} \mathbf{O}[n + \tfrac{1}{2}]\,\mathbf{E}[n] & \mathbf{0} \\ \mathbf{0} & \mathbf{E}[n + \tfrac{1}{2}]\,\mathbf{O}[n] \end{bmatrix}.
```

The 88 waves are therefore two sets of 44 that never meet, and the tract is a state space with one step per sample, $`\mathbf{h}[n+1] = \mathbf{A}[n]\,\mathbf{h}[n] + \mathbf{B}[n]\,x[n]`$.
In this form the steps no longer have to run one by one.
[philtorch](https://github.com/yoyolicoris/philtorch) computes them using parallel scan on the GPU, along with their gradients.

### Exact version
The original uses the same reflections and source for both updates of a sample.
The state is all 88 waves, $`\mathbf{h} = (\mathbf{z}_\text{e}, \mathbf{z}_\text{o})`$, with

```math
\mathbf{A}[n] = \begin{bmatrix} \mathbf{O}[n]\,\mathbf{E}[n] & \mathbf{0} \\ \mathbf{0} & \mathbf{E}[n]\,\mathbf{O}[n] \end{bmatrix},
\qquad
\mathbf{B}[n] = \begin{bmatrix} \mathbf{O}[n]\,\mathbf{b} \\ \mathbf{b} \end{bmatrix}.
```

With $`s`$ the wave that arrives at the lips, the output is

```math
y[n] = \frac{s[n + \tfrac{1}{2}] + s[n+1]}{4}.
```


### Folded version
The two blocks apply the same matrices in a different order, so they are nearly the same filter.
We keep only the first one, with $`\mathbf{O}`$ taken halfway to the next sample.
The state is 44 waves, $`\mathbf{h} = \mathbf{z}_\text{e}`$, with

```math
\mathbf{A}[n] = \mathbf{O}[n + \tfrac{1}{2}]\,\mathbf{E}[n],
\qquad
\mathbf{B}[n] = \mathbf{O}[n + \tfrac{1}{2}]\,\mathbf{b},
\qquad
y[n] = \frac{s[n] + s[n+1]}{4}.
```

This takes half the time and memory, and in our tests the output differs from the original's by at most 0.3 %, when the tract jumps to a random shape every frame.

### Running the exact version with philtorch  
The waveguide filter of philtorch always scatters at the even junctions first, but the second block starts at the odd ones.
We therefore track its waves half a sample later, $`\mathbf{h}_2[n] = \mathbf{O}[n]\,\mathbf{z}_\text{o}[n]`$, which turns its $`A`$ and $`B`$ matrices into $`\mathbf{O}[n+1]\,\mathbf{E}[n]`$ and $`\mathbf{O}[n+1]\,\mathbf{b}`$.
Both blocks then have the same form and run as a batch of two.

## Usage

```bash
pixi install

# PyTorch
pixi run synthesize general.target=vocaltrax/data/valentine.wav general.iters=999

# JAX, with paths relative to vocaltrax/; its default backend is faster on the CPU
JAX_PLATFORMS=cpu pixi run -e jax synthesize general.target=data/valentine.wav general.iters=999
```

Results are saved under `logs/`.
Options are listed in `conf/config.yaml`; set `general.sample_rate` to the rate of your file.
The parameters are smoothed every 200 steps, which raises the loss for a while, so avoid stopping at a multiple of 200.
If the locked philtorch build is gone, run `pixi update philtorch`.

### Tract options

| Option          | PyTorch                                           | JAX                                  |
| --------------- | ------------------------------------------------- | ------------------------------------ |
| `tract.backend` | `philtorch` (default), `scan`, `associative_scan` | `scan` (default), `associative_scan` |
| `tract.exact`   | `false` (default), `true`                         | `false` (default), `true`            |

`scan` is the original loop, and always exact.

## Benchmarks

NVIDIA RTX 5060 Ti (16 GB) and Intel i7-7700K, single precision, PyTorch 2.16, philtorch 0.9.1.dev33, JAX 0.6.2.
Everything but `philtorch` is compiled; compile time is excluded.

### Training

Median time per step on `valentine.wav` (4.5 s), and the loss after 999 steps (– if stopped earlier).

#### GPU

| Implementation    | Backend                   | Time per step | Loss  |
| ----------------- | ------------------------- | ------------- | ----- |
| **PyTorch**       | **`philtorch`**           | **0.105 s**   | 0.707 |
| JAX               | `associative_scan`        | 0.124 s       | 0.722 |
| PyTorch           | `associative_scan`        | 0.140 s       | 0.710 |
| PyTorch           | `philtorch`, exact        | 0.204 s       | 0.717 |
| JAX               | `associative_scan`, exact | 0.278 s       | 0.726 |
| JAX               | `scan`                    | 2.97 s        | –     |
| Original JAX code | `scan`                    | 4.17 s        | –     |

#### CPU

| Implementation    | Backend | Time per step | Loss  |
| ----------------- | ------- | ------------- | ----- |
| JAX               | `scan`  | 0.342 s       | 0.723 |
| Original JAX code | `scan`  | 0.354 s       | 0.724 |

### Tract only

Median time of the forward and backward pass on 199,680 samples (4.5 s).

#### GPU

| Implementation | Backend            | Folded: time | Folded: memory | Exact: time | Exact: memory |
| -------------- | ------------------ | ------------ | -------------- | ----------- | ------------- |
| **PyTorch**    | **`philtorch`**    | **0.103 s**  | 5.3 GB         | **0.201 s** | 10.6 GB       |
| JAX            | `associative_scan` | 0.116 s      | 6.3 GB         | 0.273 s     | 11.8 GB       |
| PyTorch        | `associative_scan` | 0.138 s      | 5.3 GB         | N.A.        | > 16 GB       |
| JAX            | `scan`             | –            | –              | 2.89 s      | 0.1 GB        |
| PyTorch        | `scan`             | –            | –              | 94.2 s      | 0.2 GB        |

#### CPU

| Implementation | Backend | Time    | Memory  |
| -------------- | ------- | ------- | ------- |
| JAX            | `scan`  | 0.314 s | 0.15 GB |
| PyTorch        | `scan`  | 24.7 s  | 0.29 GB |

To repeat a row:

```bash
pixi run benchmark --backend philtorch --exact --device cuda
pixi run -e jax benchmark --backend associative_scan --exact --device cuda
```

## Changes to the original code

- Added the `associative_scan` backend and a benchmark.
- The glottal phase is computed once instead of at every step.
- Frame interpolation and glottal pulse shaping run in parallel.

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
