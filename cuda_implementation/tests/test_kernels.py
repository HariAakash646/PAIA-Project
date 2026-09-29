# Tests each CUDA kernel against a float64 PyTorch reference.
# Run:  python cuda_implementation/tests/test_kernels.py        (or: pytest cuda_implementation/tests)
# Memory checks:  compute-sanitizer --tool memcheck python cuda_implementation/tests/test_kernels.py

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import cuda_sae

DEV = "cuda"
U = 2.0 ** -24   # float32 unit roundoff

# (B, K, D, N): tokens, active latents per token, d_in, d_sae
SHAPES = [
    (4096, 64, 640, 16_384),   # the training shape
    (4096, 320, 640, 16_384),  # AuxK: k_aux = d_in // 2
    (37, 320, 640, 65_536),    # wide SAE
    (1, 1, 640, 16_384),       # smallest
    (3, 17, 641, 1_000),       # nothing is a multiple of the block size
    (5, 64, 1, 10),            # D = 1: one thread per block does work
    (7, 0, 640, 100),          # K = 0: output must be all zeros
    (0, 64, 640, 100),         # no tokens
]


def ref_sparse_decode(idx, vals, W, chunk=256):
    """float64 result, plus the worst-case float32 rounding error of any summation order:
    (K + 1) * U * sum_j |vals[b, j] * W[idx[b, j], d]|. A correct kernel is always within it;
    a missing or wrong term is far outside it."""
    W = W.double()
    out = torch.empty(idx.shape[0], W.shape[1], device=DEV, dtype=torch.float64)
    abs_sum = torch.empty_like(out)
    for s in range(0, idx.shape[0], chunk):   # in chunks: W[idx] as float64 is 6.7 GB for the AuxK shape
        terms = vals[s:s + chunk].double().unsqueeze(-1) * W[idx[s:s + chunk].long()]
        out[s:s + chunk] = terms.sum(1)
        abs_sum[s:s + chunk] = terms.abs().sum(1)
    return out, (idx.shape[1] + 1) * U * abs_sum


def make_inputs(B, K, D, N, index_dtype=torch.int64, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    idx = torch.randint(0, N, (B, K), device=DEV, generator=g, dtype=index_dtype)
    if B > 0 and K > 0:
        idx[0, 0] = N - 1          # the last row, to catch off-by-one addressing
        idx[-1, -1] = 0
    vals = torch.randn(B, K, device=DEV, generator=g).relu()   # like TopK activations: >= 0
    W = torch.randn(N, D, device=DEV, generator=g)
    return idx, vals, W


def check(out, ref_and_bound, what):
    ref, bound = ref_and_bound
    assert out.dtype == torch.float32, f"{what}: got {out.dtype}"
    assert out.shape == ref.shape, f"{what}: shape {tuple(out.shape)} != {tuple(ref.shape)}"
    err = (out.double() - ref).abs()
    bad = err > bound + 1e-30   # the tiny constant only matters where every term is exactly 0
    if bad.any():
        i = tuple(bad.nonzero()[0].tolist())
        raise AssertionError(f"{what}: {int(bad.sum())} elements outside the fp32 rounding bound, first at {i}: "
                             f"got {out[i].item():.8g}, expected {ref[i].item():.8g}, "
                             f"error {err[i].item():.3g} > bound {bound[i].item():.3g}")


# ---------------------------------------------------------------- sparse_decode

def test_sparse_decode_shapes():
    for B, K, D, N in SHAPES:
        for index_dtype in (torch.int64, torch.int32):
            idx, vals, W = make_inputs(B, K, D, N, index_dtype)
            check(cuda_sae.sparse_decode(idx, vals, W), ref_sparse_decode(idx, vals, W),
                  f"sparse_decode B={B} K={K} D={D} N={N} idx={index_dtype}")


def test_sparse_decode_repeated_indices():
    # sae_lens never selects a latent twice per token, but the kernel should still just add them up
    idx, vals, W = make_inputs(64, 32, 640, 50)
    idx[:, 16:] = idx[:, :16]
    check(cuda_sae.sparse_decode(idx, vals, W), ref_sparse_decode(idx, vals, W), "sparse_decode repeated indices")


def test_sparse_decode_deterministic():
    idx, vals, W = make_inputs(4096, 64, 640, 16_384)
    a, b = cuda_sae.sparse_decode(idx, vals, W), cuda_sae.sparse_decode(idx, vals, W)
    assert torch.equal(a, b), "sparse_decode: two runs on the same inputs differ"


def test_sparse_decode_matches_triton():
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "triton_baseline"))
        from triton_sae import sparse_decode as triton_sparse_decode
    except ImportError as e:
        print(f"  (skipped: could not import the Triton kernels: {e})")
        return
    for K in (64, 320):
        idx, vals, W = make_inputs(4096, K, 640, 16_384)
        ref, bound = ref_sparse_decode(idx, vals, W)
        # both are fp32, each within `bound` of the exact result, so they can differ by up to 2 * bound
        check(cuda_sae.sparse_decode(idx, vals, W), (triton_sparse_decode(idx, vals, W).double(), 2 * bound),
              f"sparse_decode cuda vs triton K={K}")


def test_sparse_decode_rejects_bad_inputs():
    idx, vals, W = make_inputs(8, 16, 640, 100)
    bad = {
        "CPU tensor": (idx.cpu(), vals.cpu(), W.cpu()),
        "float64 W": (idx, vals, W.double()),
        "float16 vals": (idx, vals.half(), W),
        "float idx": (idx.float(), vals, W),
        "non-contiguous vals": (idx, torch.randn(16, 8, device=DEV).t(), W),
        "non-contiguous W": (idx, vals, torch.randn(640, 100, device=DEV).t()),
        "shape mismatch": (idx, vals[:, :8].contiguous(), W),
        "1-D idx": (idx.flatten(), vals.flatten(), W),
    }
    for what, args in bad.items():
        try:
            cuda_sae.sparse_decode(*args)
        except RuntimeError:
            continue
        raise AssertionError(f"sparse_decode accepted bad input: {what}")


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:   # keep going so one failure does not hide the others
            failed += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
