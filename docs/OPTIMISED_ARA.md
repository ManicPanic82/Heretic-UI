# Optimised ARA plugin

`ara_optimized.py` is an independently selectable external plugin for Heretic 2.x.
It implements the same Arbitrary-Rank Ablation (ARA) objective as the built-in
`heretic.modifiers.ara.ARA`, with these optimisations:

1. KNN distance calculation using cached row norms and matrix multiplication
   instead of `torch.cdist()`.
2. Optional chunked computation for GPUs with limited VRAM.
3. Optional LBFGS/KNN/VRAM profiling.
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

CUDA, 1024x1024x1024, k=15: `torch.cdist()` 1.542 ms vs optimised 1.436 ms
(~1.07x). Chunking the dot product saved 4.2 MB (chunk 256), 5.5 MB (128) and
6.1 MB (64) of peak VRAM, at some cost in execution time. The ARA closure
(loss forward + backward) took 3.441 ms on CUDA and 10.749 ms on CPU.

### Numerical tolerance

`||a - b||^2 = ||a||^2 + ||b||^2 - 2 a.b` loses precision through float32
cancellation as the dimension grows. Observed maximum absolute difference
between `torch.cdist()` and the cached-norms implementation:

- D <= 512 (unit-test shapes): at most 5.72e-06, i.e. below 1e-5.
- D = 1024, N = M = 1024: 1.144e-05 absolute, but only 2.565e-07 relative.

The documented acceptance criterion is therefore absolute < 2e-5 AND relative
< 1e-5, which the benchmark satisfies (`PASS`). The unit tests assert the
stricter absolute < 1e-5 on small tensors.
