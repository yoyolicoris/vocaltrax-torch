"""Time the tract simulation alone (no glottis, spectrogram or optimizer).

The counterpart of vocaltrax_torch/benchmark.py: ``python benchmark.py --backend scan --device cuda``
"""

import argparse
import statistics
import time

import jax

from tract import process_diams
from tract_associative import process_diams_associative

FRAME_SIZE = 1024


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("scan", "associative_scan"), default="scan")
    parser.add_argument("--exact", action="store_true", help="ignored by scan (always exact)")
    parser.add_argument("--device", help="cpu or cuda, by default the one JAX picks")
    parser.add_argument("--frames", type=int, default=196)
    args = parser.parse_args()

    device = jax.devices(args.device)[0]
    jax.config.update("jax_default_device", device)
    samples = (args.frames - 1) * FRAME_SIZE
    header = (
        f"backend={args.backend} exact={args.exact or args.backend == 'scan'} "
        f"device={device.platform} frames={args.frames} samples={samples}"
    )

    diams_key, source_key = jax.random.split(jax.random.PRNGKey(0))
    diams = jax.random.uniform(diams_key, (args.frames, 44)) * 2 + 0.4
    source = jax.random.normal(source_key, (samples,))

    def simulate(diams, source):
        if args.backend == "scan":
            return process_diams(source, diams, frame_size=FRAME_SIZE)
        return process_diams_associative(source, diams, frame_size=FRAME_SIZE, exact=args.exact)

    def loss(diams, source):
        return (simulate(diams, source) ** 2).mean()

    def median_time(fn, min_run_time=0.5):
        jax.block_until_ready(fn(diams, source))  # compile
        times = []
        while len(times) < 3 or sum(times) < min_run_time:
            start = time.perf_counter()
            jax.block_until_ready(fn(diams, source))
            times.append(time.perf_counter() - start)
        return statistics.median(times)

    forward, forward_backward = jax.jit(simulate), jax.jit(jax.grad(loss, argnums=(0, 1)))
    for stage, fn in (("forward", forward), ("forward+backward", forward_backward)):
        try:
            median = median_time(fn)
        except jax.errors.JaxRuntimeError as e:
            if "RESOURCE_EXHAUSTED" not in str(e):
                raise
            print(f"{header} | {stage}: out of memory", flush=True)
            break
        stats = device.memory_stats()
        memory = f" peak {stats['peak_bytes_in_use'] / 1e9:.2f} GB" if stats else ""
        print(f"{header} | {stage}: median {median:.4f}s{memory}", flush=True)


if __name__ == "__main__":
    main()
