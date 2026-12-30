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

from functools import partial
import jax
import jax.numpy as jnp
import chex
from utils.misc import upsample_frames

DAMPING = 0.999


def _sample(state, even, odd, source, glottal_reflection, lip_reflection):
    """
    Two consecutive updates of tract.process_diams, on one of its two sets of waves. For the set
    fed at the first update of a sample these are the two updates of that sample, and for the set
    fed at the second they are that update and the first one of the next sample.

    R[i] leaves junction i and L[i] junction i + 1, and each update moves every wave by one
    junction. Before and after the two updates, the waves of a set have all just left an odd
    junction, so the state is R at the odd indices, then L at the even ones; the other half of the
    2 * size waves belong to the other set.

    Args:
        even: reflections at the inner even junctions, which scatter first
        odd: reflections at the odd junctions, which scatter second
    """
    R, L = jnp.split(state, 2)
    w = even * (R[:-1] + L[1:])
    R, L = (
        DAMPING * jnp.concatenate([L[:1] * glottal_reflection + source, R[:-1] - w]),
        DAMPING * jnp.concatenate([L[1:] + w, R[-1:] * lip_reflection])
    )
    w = odd * (R + L)
    return DAMPING * jnp.concatenate([R - w, L + w])


def _affine_map(even, odd, source, glottal_reflection, lip_reflection):
    """A and b of _sample as the map h -> A h + b."""
    size = 2 * odd.size
    ends = (glottal_reflection, lip_reflection)
    A = jax.vmap(lambda h: _sample(h, even, odd, 0.0, *ends), out_axes=1)(jnp.eye(size, dtype=odd.dtype))
    return A, _sample(jnp.zeros(size, odd.dtype), even, odd, source, *ends)


def _compose(first, second):
    A1, b1 = first
    A2, b2 = second
    # JAX multiplies float32 matrices in TF32 on recent GPUs, which costs three digits here
    with jax.default_matmul_precision("highest"):
        return A2 @ A1, jnp.einsum("...ij,...j->...i", A2, b1) + b2


# flax runs the model eagerly in init, where the intermediates would not fit on a GPU without jit
@partial(jax.jit, static_argnames=("frame_size",))
def process_diams_associative(
    input: chex.Array,
    diameters: chex.Array,
    glottal_reflection: float = 0.75,
    lip_reflection: float = -0.85,
    frame_size: int = 1024
) -> chex.Array:
    """
    tract.process_diams with jax.lax.associative_scan, which is parallel over time.

    process_diams updates the tube twice per sample and feeds it both times. The two inputs excite
    two sets of waves that never meet. For the input of sample n, the first set scatters at the even
    and at the odd junctions with the reflections r[n], and the second set with r[n] at the even
    junctions and r[n + 1] at the odd ones. Both sets run here, which reproduces process_diams to
    rounding error.
    """
    size = diameters.shape[1]
    if size % 2:
        raise ValueError(f"The number of segments must be even, got {size}.")
    A = diameters**2
    reflections = (A[:, :-1] - A[:, 1:]) / (A[:, :-1] + A[:, 1:] + 1e-12)
    r = upsample_frames(reflections, frame_size)
    r_next = jnp.concatenate([r[1:], r[-1:]])
    input = jnp.pad(input, (0, len(r) - input.size))

    def lip_wave(odd):
        # reflections[i] is at junction i + 1
        maps = jax.vmap(_affine_map, in_axes=(0, 0, 0, None, None))(
            r[:, 1::2], odd[:, ::2], input, glottal_reflection, lip_reflection
        )
        # From a zero initial state, the composed offsets are the states after each sample
        _, h = jax.lax.associative_scan(_compose, maps)
        return h[:, size // 2 - 1]  # R[size - 1]

    first, second = jax.vmap(lip_wave)(jnp.stack([r, r_next]))
    # The second set reaches the lips in the first half of the next sample
    return (first + jnp.concatenate([jnp.zeros(1, second.dtype), second[:-1]])) * 0.25
