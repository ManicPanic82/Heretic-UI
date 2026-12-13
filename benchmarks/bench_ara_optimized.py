# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# Microbenchmarks for the Optimised ARA plugin (ara_optimized.py).
#
# Compares the original torch.cdist()-based mean-kNN distance calculation with
# the cached-norms + matrix-multiplication implementation, measures the ARA
# closure (loss forward + backward, as used by LBFGS), tracks peak VRAM and
# records numerical agreement.
#
# Run from the repository root:
#
#     python benchmarks/bench_ara_optimized.py
#
# Same model, dataset, random seed, ARA parameters and GPU are used for both
# implementations. No model or dataset is downloaded: the tensors are
# synthetic and seeded, so the comparison is deterministic.

import statistics
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from ara_optimized import (  # noqa: E402
    _REFERENCE_NORM_CACHE,
    Parameters,
    ara_loss_optimised,
    mean_distances_to_knn_optimised,
)

SEED = 1234
WARMUP = 3
REPEATS = 20


def mean_distances_to_knn_original(
    a: torch.Tensor, b: torch.Tensor, k: int
) -> torch.Tensor:
    """Reference implementation using torch.cdist()."""
    dist = torch.cdist(a, b)  # (N, M)
    smallest, _ = torch.topk(dist, k, dim=1, largest=False)
    return smallest.mean(dim=1)


def time_call(fn, warmup: int = WARMUP, repeats: int = REPEATS) -> float:
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def peak_vram_bytes(fn) -> int | None:
    if not torch.cuda.is_available():
        return None
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    result = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del result
    return peak


def benchmark_knn(device: torch.device) -> dict:
    print(f"\n== KNN distance calculation ({device}) ==")
    print(
        f"{'shape (N x M x D)':>22} {'k':>3} {'cdist ms':>10} "
        f"{'optimised ms':>13} {'speedup':>8} {'max |diff|':>11}"
    )
    rows = []
    for n, m, d, k in [
        (64, 64, 128, 5),
        (256, 256, 256, 10),
        (512, 512, 512, 15),
        (1024, 1024, 1024, 15),
    ]:
        torch.manual_seed(SEED)
        a = torch.randn(n, d, device=device)
        b = torch.randn(m, d, device=device)

        ref = mean_distances_to_knn_original(a, b, k)
        opt = mean_distances_to_knn_optimised(a, b, k)
        max_diff = (ref - opt).abs().max().item()
        max_rel_diff = max_diff / ref.abs().max().item()

        t_ref = time_call(lambda: mean_distances_to_knn_original(a, b, k))
        t_opt = time_call(lambda: mean_distances_to_knn_optimised(a, b, k))

        vram_ref = peak_vram_bytes(lambda: mean_distances_to_knn_original(a, b, k))
        vram_opt = peak_vram_bytes(lambda: mean_distances_to_knn_optimised(a, b, k))

        print(
            f"{f'{n} x {m} x {d}':>22} {k:>3} {t_ref * 1e3:>10.3f} "
            f"{t_opt * 1e3:>13.3f} {t_ref / t_opt:>7.2f}x {max_diff:>11.2e}"
        )
        rows.append(
            {
                "n": n,
                "m": m,
                "d": d,
                "k": k,
                "cdist_s": t_ref,
                "optimised_s": t_opt,
                "max_abs_diff": max_diff,
                "max_rel_diff": max_rel_diff,
                "peak_vram_cdist": vram_ref,
                "peak_vram_optimised": vram_opt,
            }
        )
    return rows


def benchmark_chunking(device: torch.device) -> list[dict]:
    print(f"\n== Chunked vs unchunked KNN ({device}) ==")
    print(
        f"{'shape (N x M x D)':>22} {'chunk':>6} {'unchunked ms':>13} "
        f"{'chunked ms':>11} {'max |diff|':>11} {'VRAM saved':>11}"
    )
    rows = []
    n, m, d, k = 1024, 1024, 1024, 15
    torch.manual_seed(SEED)
    a = torch.randn(n, d, device=device)
    b = torch.randn(m, d, device=device)

    ref = mean_distances_to_knn_optimised(a, b, k)
    t_unchunked = time_call(lambda: mean_distances_to_knn_optimised(a, b, k))
    vram_unchunked = peak_vram_bytes(lambda: mean_distances_to_knn_optimised(a, b, k))

    for chunk in (256, 128, 64):
        res = mean_distances_to_knn_optimised(a, b, k, chunk_size=chunk)
        max_diff = (ref - res).abs().max().item()
        t_chunked = time_call(
            lambda: mean_distances_to_knn_optimised(a, b, k, chunk_size=chunk)
        )
        vram_chunked = peak_vram_bytes(
            lambda: mean_distances_to_knn_optimised(a, b, k, chunk_size=chunk)
        )
        saved = (
            f"{(vram_unchunked - vram_chunked) / 1e6:.1f} MB"
            if vram_unchunked is not None and vram_chunked is not None
            else "n/a"
        )
        print(
            f"{f'{n} x {m} x {d}':>22} {chunk:>6} {t_unchunked * 1e3:>13.3f} "
            f"{t_chunked * 1e3:>11.3f} {max_diff:>11.2e} {saved:>11}"
        )
        rows.append(
            {
                "chunk_size": chunk,
                "unchunked_s": t_unchunked,
                "chunked_s": t_chunked,
                "max_abs_diff": max_diff,
                "peak_vram_unchunked": vram_unchunked,
                "peak_vram_chunked": vram_chunked,
            }
        )
    return rows


def benchmark_closure(device: torch.device) -> dict:
    """Benchmark the ARA loss forward + backward (the LBFGS closure work)."""
    print(f"\n== ARA closure (loss forward + backward, {device}) ==")
    torch.manual_seed(SEED)
    size = (256, 1024)
    good = torch.randn(*size, device=device, requires_grad=True)
    bad = torch.randn(*size, device=device, requires_grad=True)
    new_good = torch.randn(*size, device=device, requires_grad=True)
    new_bad = torch.randn(*size, device=device, requires_grad=True)
    params = Parameters(
        start_layer_index=0,
        end_layer_index=2,
        preserve_good_behavior_weight=0.5,
        steer_bad_behavior_weight=0.1,
        overcorrect_relative_weight=0.3,
        neighbor_count=5,
    )

    def closure():
        loss = ara_loss_optimised(good, bad, new_good, new_bad, params)
        loss.backward(retain_graph=True)
        return loss

    t = time_call(closure)
    vram = peak_vram_bytes(closure)
    print(f"median closure time: {t * 1e3:.3f} ms")

    good.grad = None
    bad.grad = None
    new_good.grad = None
    new_bad.grad = None
    return {"closure_s": t, "peak_vram": vram}


def benchmark_exact_knn_algorithms(device: torch.device) -> list[dict]:
    """Compare exact k-NN algorithms and verify identical neighbour selection."""
    print(f"\n== Exact KNN algorithm comparison ({device}) ==")
    print(
        f"{'shape (N x M x D)':>22} {'k':>3} {'cdist ms':>10} "
        f"{'matmul ms':>10} {'stream ms':>10} {'value diff':>11} {'index match':>12}"
    )
    rows = []
    for n, m, d, k in [
        (256, 256, 256, 10),
        (512, 512, 512, 15),
        (1024, 1024, 1024, 15),
    ]:
        torch.manual_seed(SEED)
        a = torch.randn(n, d, device=device)
        b = torch.randn(m, d, device=device)

        dist_ref = torch.cdist(a, b)
        ref_values, ref_indices = torch.topk(dist_ref, k, dim=1, largest=False)
        del dist_ref

        dist_sq = (
            torch.einsum("ij,ij->i", a, a).unsqueeze(1)
            + torch.einsum("ij,ij->i", b, b).unsqueeze(0)
            - 2.0 * (a @ b.T)
        )
        matmul_values, matmul_indices = torch.topk(
            torch.clamp_min(dist_sq, 0.0).sqrt(), k, dim=1, largest=False
        )
        value_diff = (matmul_values - ref_values).abs().max().item()
        index_match = (matmul_indices == ref_indices).float().mean().item()
        del dist_sq, matmul_values, matmul_indices

        t_cdist = time_call(
            lambda: torch.topk(torch.cdist(a, b), k, dim=1, largest=False).values.mean(
                dim=1
            )
        )
        t_matmul = time_call(lambda: mean_distances_to_knn_optimised(a, b, k))
        t_stream = time_call(
            lambda: mean_distances_to_knn_optimised(a, b, k, chunk_size=64)
        )

        print(
            f"{f'{n} x {m} x {d}':>22} {k:>3} {t_cdist * 1e3:>10.3f} "
            f"{t_matmul * 1e3:>10.3f} {t_stream * 1e3:>10.3f} "
            f"{value_diff:>11.2e} {index_match:>11.1%}"
        )
        rows.append(
            {
                "n": n,
                "m": m,
                "d": d,
                "k": k,
                "cdist_s": t_cdist,
                "matmul_s": t_matmul,
                "streamed_s": t_stream,
                "value_diff": value_diff,
                "index_match": index_match,
            }
        )
    return rows


def benchmark_reference_cache(device: torch.device) -> dict:
    """Show the benefit of caching invariant KNN reference norms."""
    print(f"\n== Reference-norm cache ({device}) ==")
    torch.manual_seed(SEED)
    a = torch.randn(256, 512, device=device)
    b = torch.randn(1024, 512, device=device)
    k = 10

    def cold() -> torch.Tensor:
        _REFERENCE_NORM_CACHE.clear()
        return mean_distances_to_knn_optimised(a, b, k)

    t_cold = time_call(cold)
    t_warm = time_call(lambda: mean_distances_to_knn_optimised(a, b, k))
    print(f"cold (reference norms recomputed): {t_cold * 1e3:.3f} ms")
    print(
        f"warm (reference norms cached):     {t_warm * 1e3:.3f} ms "
        f"({t_cold / t_warm:.2f}x)"
    )
    return {"cold_s": t_cold, "warm_s": t_warm}


def benchmark_batch_memory(device: torch.device) -> list[dict]:
    """Measure peak VRAM and time for growing batches and chunk sizes."""
    print(f"\n== Batch/VRAM scaling ({device}) ==")
    if device.type != "cuda":
        print("skipped: memory experiments require CUDA")
        return []
    print(f"{'N':>6} {'chunk':>6} {'ms':>10} {'peak VRAM MB':>13}")
    rows = []
    m, d, k = 1024, 512, 10
    torch.manual_seed(SEED)
    b = torch.randn(m, d, device=device)
    for n in (256, 512, 1024, 2048):
        a = torch.randn(n, d, device=device)
        for chunk in (None, 256, 64):
            t = time_call(
                lambda: mean_distances_to_knn_optimised(a, b, k, chunk_size=chunk)
            )
            vram = peak_vram_bytes(
                lambda: mean_distances_to_knn_optimised(a, b, k, chunk_size=chunk)
            )
            rows.append(
                {
                    "n": n,
                    "chunk_size": chunk,
                    "seconds": t,
                    "peak_vram": vram,
                }
            )
            print(
                f"{n:>6} {str(chunk or 'none'):>6} {t * 1e3:>10.3f} "
                f"{(vram or 0) / 1e6:>13.1f}"
            )
    return rows


def main() -> int:
    print("Optimised ARA microbenchmarks")
    print(f"torch {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total = torch.cuda.get_device_properties(0).total_memory
        print(f"VRAM: {total / 1e9:.2f} GB")
    print(f"seed: {SEED} | repeats: {REPEATS} (median) | warmup: {WARMUP}")

    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))

    max_diff = 0.0
    max_rel = 0.0
    for device in devices:
        for row in benchmark_knn(device):
            max_diff = max(max_diff, row["max_abs_diff"])
            max_rel = max(max_rel, row["max_rel_diff"])
        for row in benchmark_chunking(device):
            max_diff = max(max_diff, row["max_abs_diff"])
        for row in benchmark_exact_knn_algorithms(device):
            max_diff = max(max_diff, row["value_diff"])
        benchmark_reference_cache(device)
        benchmark_batch_memory(device)
        benchmark_closure(device)

    abs_tolerance = 2e-5
    rel_tolerance = 1e-5
    print(f"\nMax observed |cdist - optimised| absolute difference: {max_diff:.3e}")
    print(f"Max observed relative difference:                     {max_rel:.3e}")
    print(
        f"Acceptable tolerances: absolute < {abs_tolerance:.0e} "
        f"AND relative < {rel_tolerance:.0e} -> "
        f"{'PASS' if max_diff < abs_tolerance and max_rel < rel_tolerance else 'FAIL'}"
    )
    return 0 if max_diff < abs_tolerance and max_rel < rel_tolerance else 1


if __name__ == "__main__":
    sys.exit(main())
