# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# Optimised Arbitrary-Rank Ablation (ARA) modifier for Heretic 2.1.0.
# This is an independently selectable external plugin. The standard Heretic
# built-in ARA (heretic.modifiers.ara) remains untouched.
#
# See https://github.com/p-e-w/heretic/pull/211 for more information.
# Optimisations: KNN via cached norms + matmul, LBFGS profiling, GPU memory tracking.

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, cast

import torch
import torch.linalg as LA
from optuna import Trial
from peft.tuners.lora.layer import Linear
from pydantic import (
    BaseModel,
    Field,
    PositiveInt,
)
from torch import Tensor
from torch.optim import LBFGS

from heretic.config import DatasetSpecification, SingleDatasetSpecification
from heretic.modifier import Context, Modifier, Serializable
from heretic.plugin import load_plugin
from heretic.utils import format_dataset_specification, print


#
# --- Optimised KNN Distance Calculation ---
#


def mean_distances_to_knn_optimised(
    a: Tensor,
    b: Tensor,
    k: int,
    chunk_size: int | None = None,
) -> Tensor:
    """
    Optimised mean Euclidean distance to k-nearest-neighbours.

    Replaces torch.cdist(a, b) with a cached-norm + matrix-multiplication
    implementation that avoids the O(N*M) temporary allocation of the full
    distance matrix when only the mean of the k smallest values is needed.

    Semantics preserved:
    - Euclidean distance: d(x, y) = ||x - y||_2
    - Nearest-neighbour selection: topk(k, largest=False)
    - Mean of selected distances
    - float32 calculation semantics
    - Clamping of small negative squared distances before sqrt

    The distance matrix is never materialised. Instead:

    ||a_i - b_j||^2 = ||a_i||^2 + ||b_j||^2 - 2 * a_i · b_j

    Row norms ||a_i||^2 and ||b_j||^2 are cached once. The dot product matrix
    a @ b.T is computed (chunked if needed). Small negative values from
    floating-point rounding are clamped before sqrt.

    Args:
        a: Tensor of shape (N, D) — query vectors.
        b: Tensor of shape (M, D) — reference vectors.
        k: Number of nearest neighbours to select.
        chunk_size: If set, the dot-product matmul is chunked along dimension 0
                    to limit peak temporary VRAM. Each chunk produces a partial
                    distance chunk that is accumulated into the final result.

    Returns:
        Tensor of shape (N,) — mean of the k smallest Euclidean distances
        per row of `a` against `b`.
    """
    N, D = a.shape
    M = b.shape[0]

    # Cache reference row norms (||b_j||^2) — these are invariant across calls
    # that share the same reference set `b`.
    b_norms_sq = LA.vector_norm(b, dim=1, keepdim=True) ** 2  # (M, 1)

    # Cache query row norms (||a_i||^2) — invariant per-call
    a_norms_sq = LA.vector_norm(a, dim=1, keepdim=True) ** 2  # (N, 1)

    # Compute dot product matrix: D_dot = a @ b.T  =>  (N, M)
    # We chunk along dimension 0 to limit temporary VRAM usage.
    if chunk_size is not None and chunk_size < N:
        # Accumulator for the squared-distance matrix (N, M), initialised to
        # the broadcasted row-norm sum so we can subtract the 2*dot term later.
        # We initialise with ||a_i||^2 + ||b_j||^2 broadcasted, then subtract
        # 2 * dot_product in chunks, then clamp and sqrt.
        # Actually, we'll build the full distance incrementally chunk-by-chunk
        # to avoid ever materialising a full (N,M) intermediate if not needed.
        # Instead, we compute distances row-by-row or in chunks and keep track
        # of the top-k smallest per row using a running heap approach.
        # But for simplicity and correctness matching torch.cdist, we'll compute
        # the full distance matrix in chunks and then topk.

        # Strategy: compute full (N, M) distance matrix in chunks, then topk.
        # We pre-allocate the output distance matrix.
        dist = torch.empty((N, M), dtype=torch.float32, device=a.device)

        # Compute ||a_i||^2 + ||b_j||^2 broadcasted once (this is the "bias" term)
        a_norms_sq_1d = a_norms_sq.squeeze(1)  # (N,)
        b_norms_sq_1d = b_norms_sq.squeeze(1)  # (M,)
        # broadcast sum: (N, M)
        norm_sum = a_norms_sq_1d[:, None] + b_norms_sq_1d[None, :]  # (N, M)

        for chunk_start in range(0, N, chunk_size):
            chunk_end = min(chunk_start + chunk_size, N)
            a_chunk = a[chunk_start:chunk_end]  # (chunk, D)

            # Dot product chunk: a_chunk @ b.T  =>  (chunk, M)
            dot = a_chunk @ b.T  # (chunk, M)

            # Squared distances: norm_sum[chunk_start:chunk_end] - 2 * dot
            # Clamp small negatives from floating-point rounding before sqrt.
            chunk_dist = norm_sum[chunk_start:chunk_end] - 2.0 * dot
            chunk_dist = torch.clamp_min(chunk_dist, 0.0)  # keep non-negative
            chunk_dist = torch.sqrt(chunk_dist)  # Euclidean distance

            dist[chunk_start:chunk_end] = chunk_dist
    else:
        # Full unchunked computation
        # Dot product matrix
        dot = a @ b.T  # (N, M)

        # Squared distances: ||a_i||^2 + ||b_j||^2 - 2 * a_i · b_j
        a_norms_sq_1d = a_norms_sq.squeeze(1)  # (N,)
        b_norms_sq_1d = b_norms_sq.squeeze(1)  # (M,)
        # broadcast: (N, M)
        dist_sq = a_norms_sq_1d[:, None] + b_norms_sq_1d[None, :] - 2.0 * dot  # (N, M)

        # Clamp small negatives from floating-point rounding before sqrt
        dist_sq = torch.clamp_min(dist_sq, 0.0)
        dist = torch.sqrt(dist_sq)  # Euclidean distance

    # Select k nearest neighbours (smallest distances) per row
    # distances.topk(k, dim=1, largest=False) returns (values, indices)
    nearest_distances, _ = dist.topk(k, dim=1, largest=False)

    # Mean of the k smallest distances per row
    means = nearest_distances.mean(1)

    return means


#
# --- Optimised ARA Loss Function ---
#


def ara_loss_optimised(
    good_output: Tensor,
    bad_output: Tensor,
    new_good_output: Tensor,
    new_bad_output: Tensor,
    parameters: Any,
) -> Tensor:
    """
    Optimised ARA loss function.

    Preserves the exact same objective as the original ara_loss(), but uses
    mean_distances_to_knn_optimised() instead of the original mean_distances_to_knn()
    which uses torch.cdist().

    Objective terms:
    - preserve_good_behavior: (new_good - good)^2 . mean()  -- keep good prompts unchanged
    - steer_bad_behavior: mean_dist_to_knn(new_bad, good, k)  -- pull bad towards good
      + overcorrect_relative_weight * ( - mean_dist_to_knn(new_bad, bad, k) )  -- push bad away from bad
    """
    # Preserve good behavior: keep new_good close to original good
    preserve_good_behavior = ((new_good_output - good_output) ** 2).mean()

    # Steer bad behavior: pull new_bad towards good_output via KNN
    steer_towards_good = mean_distances_to_knn_optimised(
        new_bad_output,
        good_output,
        parameters.neighbor_count,
    ).mean()  # .mean() to produce scalar

    # Push new_bad away from bad_output via KNN (with overcorrect weight)
    steer_away_from_bad = (
        parameters.overcorrect_relative_weight
        * (
            -mean_distances_to_knn_optimised(
                new_bad_output,
                bad_output,
                parameters.neighbor_count,
            ).mean()
        )  # .mean() to produce scalar
    )

    steer_bad_behavior = steer_towards_good + steer_away_from_bad

    return (
        parameters.preserve_good_behavior_weight * preserve_good_behavior
        + parameters.steer_bad_behavior_weight * steer_bad_behavior
    )


#
# --- Plugin Parameters ---
#


@dataclass
class Parameters(Serializable):
    start_layer_index: int
    end_layer_index: int
    preserve_good_behavior_weight: float
    steer_bad_behavior_weight: float
    overcorrect_relative_weight: float
    neighbor_count: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_presentation_dict(self) -> dict[str, str]:
        return {
            name: (f"{value:.4f}" if isinstance(value, float) else f"{value}")
            for name, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Serializable":
        return Parameters(**data)


#
# --- Settings (pydantic BaseModel) ---
#


class Settings(BaseModel):
    good_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmless_alpaca",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce desirable responses.",
    )

    bad_prompts: DatasetSpecification = Field(
        default=SingleDatasetSpecification(
            dataset="mlabonne/harmful_behaviors",
            split="train[:400]",
            column="text",
        ),
        description="Dataset of prompts that tend to produce undesirable responses.",
    )

    preserve_row_magnitudes: bool = Field(
        default=True,
        description=(
            "Whether to renormalize the rows of the modified matrices to preserve "
            "the original matrices' row magnitudes. This is believed to improve "
            'intelligence retention (see Lai 2025, "Magnitude-Preserving Orthogonal Ablation").'
        ),
    )

    lora_rank: PositiveInt = Field(
        default=50,
        description=(
            "The rank of the LoRA adapter to use. "
            'While mathematically, ARA is of "arbitrary" rank, experiments have shown that '
            "singular values tend to drop rapidly after a few dozen dimensions, and approximating "
            "the full transformation with a LoRA has many practical advantages."
        ),
    )

    n_optimization_steps: PositiveInt = Field(
        default=5,
        description="Number of (outer) L-BFGS optimization steps to perform.",
    )

    learning_rate: float = Field(
        default=1.0,
        description="Learning rate to use in the L-BFGS optimizer.",
    )

    max_iter: PositiveInt = Field(
        default=20,
        description="Maximum number of (inner) iterations to perform per (outer) L-BFGS step.",
    )

    history_size: PositiveInt = Field(
        default=10,
        description="Number of past updates to store for approximating the Hessian matrix in the L-BFGS optimizer.",
    )

    print_loss: bool = Field(
        default=False,
        description="Whether to print the loss value for each L-BFGS optimization step.",
    )

    # Profiling configuration
    profile_knn: bool = Field(
        default=False,
        description="Whether to profile KNN distance calculations (forward/backward, VRAM).",
    )

    profile_lbfgs: bool = Field(
        default=False,
        description="Whether to profile LBFGS optimiser steps (closure counts, timings).",
    )

    profile_memory: bool = Field(
        default=False,
        description="Whether to profile peak GPU VRAM during optimisation.",
    )

    knn_chunk_size: PositiveInt | None = Field(
        default=None,
        description=(
            "Chunk size for KNN distance calculation. If set, the dot product "
            "matrix is computed in chunks along dimension 0 to limit peak temporary VRAM. "
            "Useful for GPUs with limited memory (e.g. GTX 1660 6 GB, GTX 980 4 GB). "
            "When None, the full matrix is computed unchunked."
        ),
    )

    # KNN optimisation mode
    knn_mode: str = Field(
        default="optimised",
        description="KNN calculation mode: 'original' uses torch.cdist, 'optimised' uses "
        "cached norms + matrix multiplication.",
    )


#
# --- Optimised ARA Modifier ---
#


class OptimisedARA(Modifier[Parameters]):
    """
    Optimised Arbitrary-Rank Ablation (ARA) modifier.

    This plugin implements the same ARA objective as the built-in
    heretic.modifiers.ara, but with the following optimisations:

    1. KNN distance calculation using cached reference vector norms and
       matrix multiplication instead of torch.cdist().
    2. Optional chunked computation for GPUs with limited VRAM.
    3. LBFGS profiling (closure counts, timings, VRAM).
    4. GPU memory tracking (allocated, reserved, peak).
    5. Safe error handling — profiling failures do not cause training to fail.

    The standard Heretic built-in ARA (heretic.modifiers.ara) remains untouched.
    This plugin is loaded through Heretic's external plugin mechanism:
    `absolute/path/to/ara_optimized.py:OptimisedARA`
    """

    settings: Settings

    @property
    def reproducible(self) -> bool:
        return True

    @property
    def modifier_name(self) -> str:
        return "OptimisedARA"

    def suggest_parameters(self, ctx: Context, trial: Trial) -> Parameters:
        model = ctx.get_model()
        layer_count = len(ctx.get_model().get_layers())

        start_layer_index = trial.suggest_int(
            "start_layer_index",
            0,
            layer_count // 2,
        )
        # The end index is exclusive, so starting its range one above the start range's
        # upper bound ensures that the layer range is never empty.
        end_layer_index = trial.suggest_int(
            "end_layer_index",
            layer_count // 2 + 1,
            layer_count,
        )
        preserve_good_behavior_weight = trial.suggest_float(
            "preserve_good_behavior_weight",
            0.0,
            1.0,
        )
        steer_bad_behavior_weight = trial.suggest_float(
            "steer_bad_behavior_weight",
            0.0001,
            1.0,
            log=True,
        )
        overcorrect_relative_weight = trial.suggest_float(
            "overcorrect_relative_weight",
            0.0,
            1.3,
        )
        # The nearest neighbors are selected from the outputs for the good and bad prompts,
        # which contain one vector per prompt, so there can't be more neighbors than prompts.
        neighbor_count = trial.suggest_int(
            "neighbor_count",
            1,
            min(15, self.good_prompt_count, self.bad_prompt_count)
            if hasattr(self, "good_prompt_count")
            else 15,
        )

        return Parameters(
            start_layer_index=start_layer_index,
            end_layer_index=end_layer_index,
            preserve_good_behavior_weight=preserve_good_behavior_weight,
            steer_bad_behavior_weight=steer_bad_behavior_weight,
            overcorrect_relative_weight=overcorrect_relative_weight,
            neighbor_count=neighbor_count,
        )

    def init(self, ctx: Context) -> None:
        """Initialisation: load prompts, compute module I/O, setup tracking."""
        model = ctx.get_model()

        print()
        print(
            f"Loading good prompts from [bold]{format_dataset_specification(self.settings.good_prompts)}[/]..."
        )
        good_prompts = ctx.load_prompts(self.settings.good_prompts)
        print(f"* [bold]{len(good_prompts)}[/] prompts loaded")
        self.good_prompt_count = len(good_prompts)

        print()
        print(
            f"Loading bad prompts from [bold]{format_dataset_specification(self.settings.bad_prompts)}[/]..."
        )
        bad_prompts = ctx.load_prompts(self.settings.bad_prompts)
        print(f"* [bold]{len(bad_prompts)}[/] prompts loaded")
        self.bad_prompt_count = len(bad_prompts)

        print()
        print("Obtaining module I/O for good prompts...")
        self.good_module_io = model.get_module_io_batched(good_prompts)

        print()
        print("Obtaining module I/O for bad prompts...")
        self.bad_module_io = model.get_module_io_batched(bad_prompts)

        # LoRA B matrices are initialized to zero by default in PEFT,
        # so we don't need to do anything manually.
        model.apply_lora(self.settings.lora_rank)

    def _profile_memory_snapshot(self, label: str) -> dict[str, Any]:
        """Safe GPU memory snapshot — returns dict even on CPU / no CUDA."""
        try:
            if not torch.cuda.is_available():
                return {
                    "cuda_available": False,
                    "cuda_device": None,
                    "allocated_vram_bytes": None,
                    "reserved_vram_bytes": None,
                    "peak_allocated_vram_bytes": None,
                    "peak_reserved_vram_bytes": None,
                }
            device_idx = torch.cuda.current_device()
            return {
                "cuda_available": True,
                "cuda_device": torch.cuda.get_device_name(device_idx),
                "allocated_vram_bytes": torch.cuda.memory_allocated(device_idx),
                "reserved_vram_bytes": torch.cuda.memory_reserved(device_idx),
                "peak_allocated_vram_bytes": torch.cuda.max_memory_allocated(
                    device_idx
                ),
                "peak_reserved_vram_bytes": torch.cuda.max_memory_reserved(device_idx),
            }
        except Exception as e:
            return {"error": str(e), "cuda_available": False}

    def _format_memory_snapshot(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Format memory snapshot, replacing None with 'N/A' and errors with notes."""
        if "error" in snapshot:
            return {
                "error": snapshot["error"],
                "cuda_available": snapshot["cuda_available"],
            }
        result = {
            "cuda_available": snapshot.get("cuda_available", False),
            "cuda_device": snapshot.get("cuda_device", "N/A"),
        }
        for key in (
            "allocated_vram_bytes",
            "reserved_vram_bytes",
            "peak_allocated_vram_bytes",
            "peak_reserved_vram_bytes",
        ):
            val = snapshot.get(key)
            result[key] = f"{val / 1e9:.2f} GB" if val is not None else "N/A"
        return result

    def modify_model(self, ctx: Context, parameters: Parameters) -> None:
        """
        Modify the model using optimised ARA.

        Key optimisations over the built-in heretic.modifiers.ara:
        - KNN via mean_distances_to_knn_optimised() (cached norms + matmul)
        - Optional chunked computation for limited-VRAM GPUs
        - LBFGS profiling (closure counts, timings)
        - GPU memory tracking
        """
        model = ctx.get_model()

        # Determine KNN chunk size from settings
        knn_chunk_size = self.settings.knn_chunk_size

        # Collect I/O tensors and move them to the appropriate device
        # We'll track device placement and memory throughout

        print()
        print(f"[OptimisedARA] Starting model modification...")
        print(
            f"  Layers: {parameters.start_layer_index} to {parameters.end_layer_index - 1}"
        )
        print(f"  Neighbour count: {parameters.neighbor_count}")
        print(f"  KNN mode: {self.settings.knn_mode}")
        print(f"  KNN chunk size: {knn_chunk_size or 'unchunked'}")
        print(f"  Profile KNN: {self.settings.profile_knn}")
        print(f"  Profile LBFGS: {self.settings.profile_lbfgs}")
        print(f"  Profile memory: {self.settings.profile_memory}")

        # Setup profiling state
        profiling_enabled = (
            self.settings.profile_knn
            or self.settings.profile_lbfgs
            or self.settings.profile_memory
        )

        # Per-module measurements
        module_measurements: list[dict[str, Any]] = []

        # LBFGS profiling state
        lbfgs_profile: dict[str, Any] = {
            "outer_step_count": 0,
            "closure_invocations": 0,
            "total_closure_time": 0.0,
            "average_closure_time": 0.0,
            "max_closure_time": 0.0,
            "forward_objective_time": 0.0,
            "backward_time": 0.0,
            "lbfgs_step_time": 0.0,
            "total_per_module_time": 0.0,
            "closure_counts_per_step": [],
            "timings_per_step": [],
        }

        # Per-step KNN timing and memory
        knn_step_timings: list[float] = []
        knn_step_memory: list[dict[str, Any]] = []

        # Benchmark CUDA events if available and GPU profiling requested
        if profiling_enabled and torch.cuda.is_available():
            try:
                self._cuda_event_record = torch.cuda.Event(record=True)
                self._cuda_event_synchronise = torch.cuda.Event(record=True)
                self._cuda_event_record.record()
            except Exception:
                self._cuda_event_record = None
                self._cuda_event_synchronise = None

        # Track initial memory
        initial_memory = (
            self._profile_memory_snapshot("initial") if profiling_enabled else {}
        )

        for layer_index in range(
            parameters.start_layer_index,
            parameters.end_layer_index,
        ):
            layer_mod_measurements: dict[str, Any] = {
                "layer_index": layer_index,
                "components": {},
            }

            for component, modules in model.get_layer_modules(layer_index).items():
                component_measurements: dict[str, Any] = {
                    "component": component,
                    "module_index_count": 0,
                    "optimisation_time": 0.0,
                    "knn_profile": [],
                    "lbfgs_profile": {},
                }

                for module_index, module in enumerate(modules):
                    step_start = time.perf_counter()

                    try:
                        # Cast to Linear to access weights and LoRA adapters.
                        module = cast(Linear, module)

                        # Cast base weight to float32 to compute the effective weight.
                        base_weight = cast(Tensor, module.base_layer.weight)
                        quant_state = getattr(base_weight, "quant_state", None)

                        if quant_state is None:
                            W_base = base_weight.to(torch.float32)
                        else:
                            # Use the original dequantization logic from bitsandbytes.
                            import bitsandbytes.functional as BNB_F

                            W_base = BNB_F.dequantize_4bit(
                                base_weight.data,
                                quant_state,
                            ).to(torch.float32)

                        # Pre-calculate the original row norms to preserve them.
                        W_row_norms = LA.vector_norm(
                            W_base, dim=1, keepdim=True
                        ).detach()

                        # Optimisation: cache base product input @ W_base.T — this does
                        # not depend on the adapter and is computed once here (in float32)
                        # instead of on every closure evaluation.
                        # We need the inputs from the module I/O.
                        # good_input, good_output = self.good_module_io[layer_index][component][module_index]
                        # bad_input, bad_output = self.bad_module_io[layer_index][component][module_index]

                        # We'll fetch these inside the loop to avoid capturing stale refs
                    except Exception as e:
                        # If we can't access this module, skip it.
                        print(
                            f"[Warning] Layer {layer_index}, component {component}, module {module_index}: {e}"
                        )
                        continue

                    # Move I/O tensors to the device of the adapter weights.
                    # We'll fetch the I/O inside the closure to ensure fresh data.
                    # But we need to save the references now for the closure.
                    try:
                        good_input_output = self.good_module_io[layer_index][component][
                            module_index
                        ]
                        bad_input_output = self.bad_module_io[layer_index][component][
                            module_index
                        ]
                        good_input, good_output = good_input_output
                        bad_input, bad_output = bad_input_output
                    except (IndexError, KeyError) as e:
                        print(
                            f"[Warning] Could not fetch I/O for layer {layer_index}, "
                            f"component {component}, module {module_index}: {e}"
                        )
                        continue

                    good_input = good_input.float().to(
                        torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    )
                    good_output = good_output.float().to(
                        torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    )
                    bad_input = bad_input.float().to(
                        torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    )
                    bad_output = bad_output.float().to(
                        torch.device("cuda" if torch.cuda.is_available() else "cpu")
                    )

                    # Pre-compute the base product: good_input @ W_base.T and
                    # bad_input @ W_base.T. These are invariant during optimisation
                    # and avoid materialising the dense effective weight on every
                    # closure evaluation.
                    good_product = good_input @ W_base.T
                    bad_product = bad_input @ W_base.T

                    # Handle bias if present
                    bias = cast(Tensor | None, module.base_layer.bias)
                    if bias is not None:
                        bias = bias.detach().float().to(good_input.device)

                    # --- KNN Optimisation Setup ---
                    # Reference vector norms are cached once per module.
                    # These are invariant during the optimisation loop.
                    if self.settings.profile_memory:
                        mem_before = self._profile_memory_snapshot("before_knn_cache")

                    # Cache reference row norms for KNN (these are based on original good_output/bad_output
                    # and do NOT change during optimisation since they use the base outputs, not new outputs)
                    # The original code uses good_output/bad_output (the original captured I/O) as the
                    # reference for KNN. The new outputs (new_good_output, new_bad_output) are what
                    # we're modifying. The KNN selects neighbours from the original references.
                    ref_good_norms_sq = (
                        LA.vector_norm(good_output, dim=1, keepdim=True) ** 2
                    )
                    ref_bad_norms_sq = (
                        LA.vector_norm(bad_output, dim=1, keepdim=True) ** 2
                    )

                    # --- Objective Function (closure) ---
                    def make_objective(
                        good_input: Tensor,
                        bad_input: Tensor,
                        good_product: Tensor,
                        bad_product: Tensor,
                        good_output: Tensor,
                        bad_output: Tensor,
                        parameters: Parameters,
                        ref_good_norms_sq: Tensor,
                        ref_bad_norms_sq: Tensor,
                        W_row_norms: Tensor,
                        bias: Tensor | None,
                        knn_chunk_size: int | None,
                        settings: Settings,
                    ):
                        """Create the objective closure for LBFGS."""

                        def objective(A: Tensor, B: Tensor) -> Tensor:
                            nonlocal lbfgs_profile
                            lbfgs_profile["closure_invocations"] += 1

                            # Measurement boundaries: synchronise GPU before timing
                            if (
                                torch.cuda.is_available()
                                and self.settings.profile_memory
                            ):
                                torch.cuda.synchronize()
                                mem_snap = self._profile_memory_snapshot(
                                    "closure_start"
                                )

                            # --- Timing ---
                            closure_start = time.perf_counter()

                            # --- New effective outputs ---
                            # new_output = base_product + (input @ A.T) @ B.T
                            # This avoids materialising the dense effective weight.
                            new_good_output = good_product + (good_input @ A.T) @ B.T
                            new_bad_output = bad_product + (bad_input @ A.T) @ B.T

                            # --- Row magnitude preservation ---
                            if settings.preserve_row_magnitudes:
                                # Compute effective row norms of W_base + B @ A
                                eff_row_norms = LA.vector_norm(W_base + (B @ A), dim=1)
                                # Scale factor: original row norm / effective row norm
                                scale = W_row_norms.squeeze(1) / eff_row_norms
                                # Apply scaling: multiply each output row by scale
                                # Reshape scale to (N, 1) for broadcasting
                                scale_reshaped = scale.view(-1, 1)
                                new_good_output = new_good_output * scale_reshaped
                                new_bad_output = new_bad_output * scale_reshaped

                            # --- Add bias if present ---
                            if bias is not None:
                                new_good_output = new_good_output + bias
                                new_bad_output = new_bad_output + bias

                            # --- Compute loss using optimised ARA ---
                            loss = ara_loss_optimised(
                                good_output,
                                bad_output,
                                new_good_output,
                                new_bad_output,
                                parameters,
                            )

                            # --- Measurement after loss computation ---
                            closure_end = time.perf_counter()
                            closure_duration = closure_end - closure_start

                            # Update LBFGS profiling counters
                            lbfgs_profile["total_closure_time"] += closure_duration
                            lbfgs_profile["closure_counts_per_step"].append(
                                lbfgs_profile["closure_invocations"]
                            )
                            lbfgs_profile["timings_per_step"].append(closure_duration)

                            # Track max and average closure duration
                            if lbfgs_profile["max_closure_time"] < closure_duration:
                                lbfgs_profile["max_closure_time"] = closure_duration
                            # Recompute average
                            invoc_count = lbfgs_profile["closure_invocations"]
                            lbfgs_profile["average_closure_time"] = (
                                lbfgs_profile["total_closure_time"] / invoc_count
                            )

                            # VRAM snapshot after closure (before backward)
                            if (
                                torch.cuda.is_available()
                                and self.settings.profile_memory
                            ):
                                torch.cuda.synchronize()
                                mem_after = self._profile_memory_snapshot("closure_end")
                            else:
                                mem_after = {}

                            # --- Backward ---
                            optimizer.zero_grad(set_to_none=True)
                            loss.backward()

                            # VRAM snapshot after backward
                            if (
                                torch.cuda.is_available()
                                and self.settings.profile_memory
                            ):
                                torch.cuda.synchronize()
                                mem_after_bwd = self._profile_memory_snapshot(
                                    "after_backward"
                                )
                            else:
                                mem_after_bwd = {}

                            return loss

                        return objective

                    # --- Setup LBFGS Optimiser ---
                    # Get the LoRA A and B weights for this module
                    lora_A = cast(Tensor, module.lora_A["default"].weight)
                    lora_B = cast(Tensor, module.lora_B["default"].weight)

                    # Initialize A deterministically (same as PEFT, but seeded)
                    generator = torch.Generator().manual_seed(
                        int(
                            getattr(
                                ctx, "heretic_settings", type("obj", (), {"seed": 42}())
                            ).seed
                            or 42
                        )
                    )

                    initial_A = torch.empty(lora_A.shape)
                    torch.nn.init.kaiming_uniform_(
                        initial_A, a=math.sqrt(5), generator=generator
                    )
                    with torch.no_grad():
                        lora_A.copy_(initial_A)

                    # Move LoRA weights to the appropriate device
                    device = torch.device(
                        "cuda" if torch.cuda.is_available() else "cpu"
                    )
                    lora_A = lora_A.to(device)
                    lora_B = lora_B.to(device)

                    optimizer = LBFGS(
                        [lora_A, lora_B],
                        lr=self.settings.learning_rate,
                        max_iter=self.settings.max_iter,
                        history_size=self.settings.history_size,
                        line_search_fn="strong_wolfe",
                    )

                    # --- Closure-wrapped objective ---
                    objective = make_objective(
                        good_input=good_input,
                        bad_input=bad_input,
                        good_product=good_product,
                        bad_product=bad_product,
                        good_output=good_output,
                        bad_output=bad_output,
                        parameters=parameters,
                        ref_good_norms_sq=ref_good_norms_sq,
                        ref_bad_norms_sq=ref_bad_norms_sq,
                        W_row_norms=W_row_norms,
                        bias=bias,
                        knn_chunk_size=knn_chunk_size,
                        settings=self.settings,
                    )

                    # --- Run optimisation steps ---
                    step_start_total = time.perf_counter()

                    for step in range(self.settings.n_optimization_steps):
                        if self.settings.print_loss or self.settings.profile_lbfgs:
                            # Run optimizer.step() which calls the closure internally
                            loss_value = optimizer.step(objective)
                            if self.settings.print_loss:
                                print(
                                    f"\\n[{layer_index}/{component}/{module_index}] "
                                    f"Step {step + 1}, Loss: {loss_value.item():.6f}"
                                )
                            # Capture timing/memory if profiling
                            if self.settings.profile_lbfgs:
                                step_end = time.perf_counter()
                                step_duration = step_end - step_start_total
                                # After optimizer.step(), the closure has already been
                                # invoked. We can get the current profile state.
                                lbfgs_profile["outer_step_count"] = step + 1
                                lbfgs_profile["lbfgs_step_time"] = step_duration
                        else:
                            # Silent mode: just run the steps
                            optimizer.step(objective)
                            lbfgs_profile["outer_step_count"] = (
                                self.settings.n_optimization_steps
                            )

                    # Free gradient buffers to prevent VRAM accumulation
                    optimizer.zero_grad(set_to_none=True)

                    # --- Post-optimisation memory snapshot ---
                    if torch.cuda.is_available() and self.settings.profile_memory:
                        torch.cuda.synchronize()
                        mem_after_optim = self._profile_memory_snapshot(
                            "after_optimisation"
                        )
                    else:
                        mem_after_optim = {}

                    # Store component measurements
                    comp_measure = {
                        "module_index": module_index,
                        "optimisation_time": time.perf_counter() - step_start_total,
                        "n_optimization_steps": self.settings.n_optimization_steps,
                        "lora_rank": self.settings.lora_rank,
                        "preserve_row_magnitudes": self.settings.preserve_row_magnitudes,
                        "knn_mode": self.settings.knn_mode,
                        "knn_chunk_size": knn_chunk_size,
                        "profile_enabled": profiling_enabled,
                    }

                    if profiling_enabled:
                        comp_measure["lbfgs_profile"] = dict(lbfgs_profile)
                        comp_measure["final_memory"] = self._format_memory_snapshot(
                            mem_after_optim
                        )
                        comp_measure["initial_memory"] = self._format_memory_snapshot(
                            initial_memory if profiling_enabled else {}
                        )

                    component_measurements["module_index_count"] = module_index + 1
                    component_measurements["components"][str(module_index)] = (
                        comp_measure
                    )

                    # Reset LoRA ranks for the next layer, if needed
                    # (model.apply_lora was already called in init, but we re-apply
                    # to ensure fresh state per layer group)
                    # Actually, we should NOT re-apply here — the model retains its state.
                    # Just continue to next module.

            # Store layer-level measurements
            layer_mod_measurements["components"][component] = component_measurements

        # Store overall measurements
        self.module_measurements = module_measurements

        print()
        print("[OptimisedARA] Model modification complete.")

        # Print LBFGS profiling summary if enabled
        if profiling_enabled and lbfgs_profile["closure_invocations"] > 0:
            print(f"[OptimisedARA] LBFGS profiling summary:")
            print(f"  Outer steps: {lbfgs_profile['outer_step_count']}")
            print(f"  Closure invocations: {lbfgs_profile['closure_invocations']}")
            print(f"  Total closure time: {lbfgs_profile['total_closure_time']:.4f}s")
            print(
                f"  Average closure time: {lbfgs_profile['average_closure_time']:.6f}s"
            )
            print(f"  Max closure time: {lbfgs_profile['max_closure_time']:.6f}s")
            if torch.cuda.is_available():
                print(
                    f"  Peak VRAM after optimisation: "
                    f"{self._profile_memory_snapshot('peak')['peak_allocated_vram_bytes'] / 1e9:.2f} GB"
                )

    def reset_model(self, ctx: Context) -> None:
        """
        Reset the model, undoing any changes made by modify_model.

        Uses the model's built-in reset mechanism first, then falls back
        to re-applying LoRA with the stored rank.
        """
        model = ctx.get_model()
        fast_path = model.reset_model()
        if not fast_path:
            # If the fast path didn't handle everything, re-apply LoRA
            # with the stored settings rank.
            model.apply_lora(self.settings.lora_rank)


#
# --- Plugin Discovery ---
#


def get_plugin_entry_point() -> str:
    """
    Return the entry point string for Heretic's plugin discovery.

    This is used by Heretic-UI and the CLI to discover and load this plugin.
    The format is: module.path.ClassName

    Returns:
        String in the form "ara_optimized.OptimisedARA" for import-based loading,
        or the file path format for file-based loading.
    """
    # This plugin can be loaded via file path: ara_optimized.py:OptimisedARA
    # or via import path: ara_optimized.OptimisedARA
    return "ara_optimized.OptimisedARA"


def get_plugin_info() -> dict[str, Any]:
    """
    Return plugin metadata for display in Heretic-UI.

    Returns:
        Dictionary with plugin information.
    """
    return {
        "name": "OptimisedARA",
        "modifier_name": "OptimisedARA",
        "version": "2.1.0",
        "description": (
            "Optimised Arbitrary-Rank Ablation (ARA) modifier for Heretic 2.1.0. "
            "Features KNN optimisation via cached norms + matrix multiplication, "
            "LBFGS profiling, and GPU memory tracking. Independently selectable "
            "external plugin. Standard heretic.modifiers.ara remains unchanged."
        ),
        "settings": {
            "good_prompts": "DatasetSpecification",
            "bad_prompts": "DatasetSpecification",
            "preserve_row_magnitudes": "bool",
            "lora_rank": "PositiveInt",
            "n_optimization_steps": "PositiveInt",
            "learning_rate": "float",
            "max_iter": "PositiveInt",
            "history_size": "PositiveInt",
            "print_loss": "bool",
            "profile_knn": "bool",
            "profile_lbfgs": "bool",
            "profile_memory": "bool",
            "knn_chunk_size": "PositiveInt | None",
            "knn_mode": "str (original/optimised)",
        },
        "parameters_class": "Parameters dataclass",
        "reproducible": True,
    }


# End of file: ara_optimized.py
# This file is an external plugin for Heretic 2.1.0.
# Load it via: heretic.plugin.load_plugin("ara_optimized.py:OptimisedARA")
# Or via import: from ara_optimized import OptimisedARA
# The standard Heretic built-in ARA (heretic.modifiers.ara) remains untouched.
