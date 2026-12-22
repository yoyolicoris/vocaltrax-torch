"""Dump reference values from the original JAX code into ``reference.npz``.

Run from the repository root::

    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 pixi run -e jax python vocaltrax_torch/tests/make_reference.py
"""

import pathlib
import sys

sys.dont_write_bytecode = True  # leave vocaltrax/ untouched
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "vocaltrax"))

import jax
import jax.numpy as jnp
import numpy as np

from glottis import glottis_make_phase
from tract import VocalTract, process_diams
from utils import audio
from utils.misc import mse, preloss_log, upsample_frames

assert jax.config.jax_enable_x64, "set JAX_ENABLE_X64=1"

SR, FRAME, UP, N = 44100, 1024, 8, 5
TRACT_FRAME = 64  # short, because the torch scan runs eagerly in the test
rng = np.random.default_rng(0)
out = {}


def uniform(low, high, shape):
    return jnp.asarray(rng.uniform(low, high, shape))


# The gradient of the full loss
f0 = jnp.asarray([[120.0], [180.0], [0.0], [150.0], [200.0]])
phase = glottis_make_phase(upsample_frames(f0, UP), jnp.zeros(FRAME // UP), SR)
model = VocalTract(
    num_frames=N, upsample_factor=UP, frame_len=FRAME, sample_rate=SR, phase=phase
)
key = jax.random.PRNGKey(1)
params = model.init(jax.random.PRNGKey(0))
params = jax.tree_util.tree_map(lambda x: uniform(0.1, 0.9, x.shape), params)
model_key = model.apply(params, method=lambda m: m.key, rngs={"params": key})
noise = jax.vmap(lambda k: jax.random.uniform(k, (FRAME // UP,)))(
    jax.random.split(model_key, (N - 1) * UP - 1)
)

physical = params["params"]["physical"]["params"]
diams = model.apply(
    params,
    method=lambda m: m.physical_apply(m.physical_params),
    rngs={"params": key},
)
target = uniform(-0.5, 0.5, ((N - 1) * FRAME,))
mel = dict(
    n_fft=512, win_length=512, hop_length=256, pad=0, power=2.0,
    n_mels=64, sample_rate=SR, f_min=60.0, f_max=7800.0,
)  # fmt: skip


def loss_fn(params):
    transform = lambda x: preloss_log(audio.melspec(x, **mel))
    return mse(transform(model.apply(params, rngs={"params": key})), transform(target))


loss, grads = jax.value_and_grad(loss_fn)(params)
grad_physical = grads["params"]["physical"]["params"]

names = {
    "tongue_diam": ("tongue", "tongue_diam"),
    "tongue_idx": ("tongue", "tongue_idx"),
    "throat": ("throatconstriction", "constr_val"),
    "lip": ("lipconstriction", "constr_val"),
}
for name, (module, leaf) in names.items():
    out[f"p_{name}"] = physical[module]["params"][leaf]
    out[f"g_{name}"] = grad_physical[module]["params"][leaf]
out["p_tenses"] = params["params"]["tenses"]
out["g_tenses"] = grads["params"]["tenses"]
out.update(f0=f0, noise=noise, target=target, loss=loss)

# The tract alone, with its vector-Jacobian product
n = (N - 1) * TRACT_FRAME
source = uniform(-1, 1, (n,))
cotangent = jnp.asarray(rng.standard_normal(n))
audio_out, vjp = jax.vjp(
    lambda s, d: process_diams(s, d, frame_size=TRACT_FRAME), source, diams
)
g_source, g_diams = vjp(cotangent)
out.update(source=source, diams=diams, cotangent=cotangent, audio=audio_out)
out.update(g_source=g_source, g_diams=g_diams, tract_frame=TRACT_FRAME)

np.savez_compressed(
    HERE / "reference.npz", **{k: np.asarray(v) for k, v in out.items()}
)
print(f"loss {loss}, {(HERE / 'reference.npz').stat().st_size / 1e6:.2f} MB")
