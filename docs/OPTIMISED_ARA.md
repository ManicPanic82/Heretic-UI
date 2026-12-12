# Optimised ARA plugin

`ara_optimized.py` is an independently selectable external plugin for Heretic 2.x.
It implements the same Arbitrary-Rank Ablation (ARA) objective as the built-in
`heretic.modifiers.ara.ARA`, with these optimisations:

1. KNN distance calculation using cached row norms and matrix multiplication
   instead of `torch.cdist()`. Reference-matrix norms are cached across LBFGS
   iterations, squared norms are computed directly (no `sqrt` followed by
   `** 2`), and the chunked path streams chunks through a running top-k so the
   full `(N, M)` distance matrix is never allocated.
2. Optional chunked computation for GPUs with limited VRAM.
3. Optional LBFGS/KNN/VRAM profiling, including separate forward-objective and
   backward timings per closure, isolated per module.
4. GPU memory tracking (allocated, reserved, peak).

The built-in ARA remains available as an alternative selection. Nothing in the
standard Heretic installation is modified: the plugin is an external file that
imports Heretic's public modules (`heretic.config`, `heretic.modifier`,
`heretic.plugin`, `heretic.utils`).

## Loading the plugin

From Python:

```python
from heretic.plugin import load_plugin

plugin_cls = load_plugin("ara_optimized.py:OptimisedARA")
```

Or with an absolute path, which works regardless of the working directory:

```python
plugin_cls = load_plugin(
    "C:/Users/Richard/Downloads/HereticUI-Windows-Fixed/ara_optimized.py:OptimisedARA"
)
```

Heretic's normal modifier configuration also accepts the same reference in the
`modifiers` list (see below).

## TOML configuration

Select the plugin through the `modifiers` namespace. Only one modifier is
applied per run in Heretic 2.x:

```toml
modifiers = [
    { plugin = "C:/Users/Richard/Downloads/HereticUI-Windows-Fixed/ara_optimized.py:OptimisedARA" },
]

[modifier.OptimisedARA]
preserve_row_magnitudes = true
lora_rank = 50
n_optimization_steps = 5
learning_rate = 1.0
max_iter = 20
history_size = 10
print_loss = false
# KNN implementation: "optimised" (cached norms + matmul) or "original" (torch.cdist)
knn_mode = "optimised"
# Optional: chunk the dot-product matrix to limit peak VRAM on 4-6 GB GPUs
# knn_chunk_size = 128
# Optional profiling (written to the run log)
profile_knn = false
profile_lbfgs = false
profile_memory = false

[modifier.OptimisedARA.good_prompts]
dataset = "heretic-org/harmless_alpaca"
split = "train[:400]"
column = "text"

[modifier.OptimisedARA.bad_prompts]
dataset = "heretic-org/harmful_behaviors"
split = "train[:400]"
column = "text"
```

The built-in ARA can be selected instead by changing only the plugin entry:

```toml
modifiers = [
    { plugin = "heretic.modifiers.ara.ARA" },
]

[modifier.ARA]
preserve_row_magnitudes = true
lora_rank = 50
n_optimization_steps = 5
learning_rate = 1.0
max_iter = 20
history_size = 10
print_loss = false
```

In Heretic UI, the modifier dropdown offers "ARA (default)",
"Optimised ARA (optimised KNN)" and "Directional abliteration". Selecting
Optimised ARA writes the absolute plugin path into the generated config.

## Parameter semantics preservation

The optimised KNN keeps the original semantics:

- Euclidean distance `d(x, y) = ||x - y||_2`.
- Nearest-neighbour selection via `topk(k, largest=False)`.
- Mean of the selected distances.
- float32 calculation.
- Clamping of small negative squared distances before `sqrt`.

The ARA parameters are the same as the built-in modifier (`start_layer_index`,
`end_layer_index`, `preserve_good_behavior_weight`, `steer_bad_behavior_weight`,
`overcorrect_relative_weight`, `neighbor_count`), and the defaults match
(`preserve_row_magnitudes = true`, `lora_rank = 50`, `n_optimization_steps = 5`,
`learning_rate = 1.0`, `max_iter = 20`, `history_size = 10`,
`print_loss = false`).

## Microbenchmarks

Run from the repository root:

```
python benchmarks/bench_ara_optimized.py
```

Environment: NVIDIA GeForce GTX 1660 (6.44 GB), torch 2.14.1+cu126, seeded
synthetic tensors (seed 1234), median of 20 repetitions after 3 warm-ups, on CPU
and CUDA. The GTX 980 (4 GB) was not available on this machine.

CUDA results from the latest run:

- KNN, 1024x1024x1024, k=15: `torch.cdist()` 1.569 ms vs optimised 1.534 ms
  (~1.02x); at 256x256x256 the optimised version is 1.45x faster.
- Chunking, 1024x1024x1024: unchunked 1.462 ms; chunk 256 saves 11.4 MB,
  chunk 128 saves 14.1 MB and chunk 64 saves 15.4 MB of peak VRAM.
- Exact-KNN comparison: 100% nearest-neighbour index agreement with
  `torch.cdist()` at every tested shape; maximum value difference 7.63e-06.
- Reference-norm cache (N=256, M=1024, D=512, k=10): 0.527 ms cold vs
  0.442 ms warm (1.19x).
- Batch/VRAM scaling at N=2048: unchunked 2.274 ms / 48.4 MB peak;
  chunk 256 2.753 ms / 20.2 MB; chunk 64 8.441 ms / 16.2 MB. Chunking trades
  time for memory, as expected.
- The ARA closure (loss forward + backward) took 4.365 ms on CUDA.

### Numerical tolerance

`||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b` loses precision through float32
cancellation as the dimension grows. Across the whole benchmark run the
maximum observed absolute difference between `torch.cdist()` and the
cached-norms implementation was 1.526e-05, with a maximum relative difference
of 3.413e-07.

The documented acceptance criterion is therefore absolute < 2e-5 AND relative
< 1e-5, which the benchmark satisfies (`PASS`). The unit tests assert the
stricter absolute < 1e-5 on small tensors.
