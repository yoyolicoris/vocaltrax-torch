"""Time the tract simulation alone (no glottis, spectrogram or optimizer).

The counterpart of vocaltrax/benchmark.py:
``python -m vocaltrax_torch.benchmark --backend philtorch --device cuda``
"""

import argparse

import torch
from torch.profiler import ProfilerActivity, profile
from torch.utils.benchmark import Timer

from .tract import BACKENDS, compile_scan, process_diams

FRAME_SIZE = 1024


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="philtorch")
    parser.add_argument(
        "--exact", action="store_true", help="ignored by scan (always exact)"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--frames", type=int, default=196)
    parser.add_argument(
        "--profile", action="store_true", help="also print the costliest operators"
    )
    args = parser.parse_args()

    cuda = args.device == "cuda"
    samples = (args.frames - 1) * FRAME_SIZE
    header = (
        f"backend={args.backend} exact={args.exact or args.backend == 'scan'} "
        f"device={args.device} frames={args.frames} samples={samples}"
    )

    torch.manual_seed(0)
    diams = (torch.rand(args.frames, 44, device=args.device) * 2 + 0.4).requires_grad_()
    source = torch.randn(samples, device=args.device).requires_grad_()
    scan_fn = compile_scan(args.backend)

    def simulate():
        return process_diams(
            source,
            diams,
            frame_size=FRAME_SIZE,
            exact=args.exact,
            backend=args.backend,
            scan_fn=scan_fn,
        )

    def forward():
        with torch.no_grad():
            simulate()

    def forward_backward():
        torch.autograd.grad(simulate().square().mean(), (diams, source))

    for stage, fn in (("forward", forward), ("forward+backward", forward_backward)):
        try:
            fn()  # compile
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            # the timer synchronizes CUDA
            timer = Timer(
                "fn()", globals={"fn": fn}, num_threads=torch.get_num_threads()
            )
            median = timer.blocked_autorange(min_run_time=0.5).median
        except torch.OutOfMemoryError:
            print(f"{header} | {stage}: out of memory", flush=True)
            break
        memory = (
            f" peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if cuda else ""
        )
        print(f"{header} | {stage}: median {median:.4f}s{memory}", flush=True)

        if args.profile:
            activities = [ProfilerActivity.CPU] + [ProfilerActivity.CUDA] * cuda
            with profile(activities=activities, profile_memory=True) as prof:
                fn()
            sort_by = f"self_{args.device}_time_total"
            print(prof.key_averages().table(sort_by=sort_by, row_limit=10))


if __name__ == "__main__":
    main()
