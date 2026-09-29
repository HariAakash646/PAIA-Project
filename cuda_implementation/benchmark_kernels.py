# Times each kernel on its own: CUDA vs Triton vs plain PyTorch, on the shapes training uses.
# Run:  python cuda_implementation/benchmark_kernels.py

import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))
sys.path.insert(0, os.path.join(HERE, "..", "triton_baseline"))
import cuda_sae
from test_kernels import check, ref_sparse_decode
from triton_sae import sparse_decode as triton_sparse_decode

WARMUP, ITERS = 10, 100

# (label, B, K, D, N)
SHAPES = [
    ("train k=32", 4096, 32, 640, 16_384),
    ("train k=64", 4096, 64, 640, 16_384),
    ("train k=128", 4096, 128, 640, 16_384),
    ("AuxK k=320", 4096, 320, 640, 16_384),
    ("wide k=64", 4096, 64, 640, 65_536),
]


def torch_sparse_decode(idx, vals, W):
    return torch.bmm(vals.unsqueeze(1), W[idx]).squeeze(1)   # materialises W[idx]: B*K*D*4 bytes


def time_ms(fn, *args):
    """Median time of one call, in ms, measured with CUDA events."""
    for _ in range(WARMUP):
        fn(*args)
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(ITERS)]
    for s, e in zip(starts, ends):
        s.record()
        fn(*args)
        e.record()
    torch.cuda.synchronize()
    return sorted(s.elapsed_time(e) for s, e in zip(starts, ends))[ITERS // 2]


def peak_bandwidth_gbs():
    p = torch.cuda.get_device_properties(0)
    return 2 * p.memory_clock_rate * 1e3 * p.memory_bus_width / 8 / 1e9   # DDR: two transfers per clock


def bench_sparse_decode():
    peak = peak_bandwidth_gbs()
    print(f"\nsparse_decode   (GB/s = bytes the kernel must move / time; this GPU's peak is ~{peak:.0f} GB/s)")
    print(f"{'shape':>12} {'B':>5} {'K':>4} {'N':>6} | {'torch ms':>9} {'triton ms':>9} {'cuda ms':>8} | "
          f"{'cuda GB/s':>9} {'% peak':>6} | {'cuda vs triton':>14}")
    for label, B, K, D, N in SHAPES:
        torch.manual_seed(0)
        idx = torch.randint(0, N, (B, K), device="cuda")
        vals = torch.randn(B, K, device="cuda").relu()
        W = torch.randn(N, D, device="cuda")

        ref = ref_sparse_decode(idx, vals, W)       # never time a kernel that gives the wrong answer
        check(cuda_sae.sparse_decode(idx, vals, W), ref, f"cuda {label}")
        check(triton_sparse_decode(idx, vals, W), ref, f"triton {label}")
        del ref

        try:
            t_torch = time_ms(torch_sparse_decode, idx, vals, W)
        except torch.OutOfMemoryError:
            t_torch = None
        torch.cuda.empty_cache()
        t_triton = time_ms(triton_sparse_decode, idx, vals, W)
        t_cuda = time_ms(cuda_sae.sparse_decode, idx, vals, W)

        # every gathered W row (B*K*D floats) + idx + vals + the output; assumes no reuse of W rows in cache
        bytes_moved = B * K * D * 4 + B * K * (idx.element_size() + 4) + B * D * 4
        gbs = bytes_moved / (t_cuda * 1e-3) / 1e9
        torch_str = f"{'OOM':>9}" if t_torch is None else f"{t_torch:>9.3f}"
        print(f"{label:>12} {B:>5} {K:>4} {N:>6} | {torch_str} {t_triton:>9.3f} {t_cuda:>8.3f} | "
              f"{gbs:>9.0f} {100 * gbs / peak:>5.0f}% | {t_triton / t_cuda:>13.2f}x")


if __name__ == "__main__":
    print(f"GPU: {torch.cuda.get_device_name()}")
    bench_sparse_decode()
