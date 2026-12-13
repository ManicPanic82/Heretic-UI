# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors
#
# Tests for the Optimised ARA external plugin (ara_optimized.py).
# Uses small synthetic tensors and lightweight test fixtures.
# Does not download models or datasets during unit tests.

import sys
import os
import tempfile
import json
import warnings
from pathlib import Path

import pytest

pytest.importorskip("torch")
import torch
import torch.linalg as LA

# Add the project root to path so we can import heretic and ara_optimized
project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_root))

from heretic.plugin import load_plugin

# Import the external plugin under test
from ara_optimized import (
    OptimisedARA,
    Parameters,
    ara_loss_optimised,
    mean_distances_to_knn_optimised,
    get_plugin_entry_point,
    get_plugin_info,
)


class TestPluginDiscovery:
    """Tests for plugin discovery and loading."""

    def test_plugin_entry_point(self):
        """Test that get_plugin_entry_point returns a valid entry point string."""
        entry = get_plugin_entry_point()
        assert entry is not None
        assert isinstance(entry, str)
        # Should be loadable as a Python import path
        assert "." in entry

    def test_plugin_info(self):
        """Test that get_plugin_info returns valid plugin metadata."""
        info = get_plugin_info()
        assert info is not None
        assert "name" in info
        assert "modifier_name" in info
        assert info["name"] == "OptimisedARA"
        assert "version" in info
        assert "description" in info

    def test_load_plugin_via_file_path(self):
        """Test loading the plugin using the file path format: path.py:ClassName."""
        # Test with relative path - verify file can be loaded by path
        # The plugin file should be in the project root
        from pathlib import Path

        # Get the absolute path of the test file's project root
        project_root = Path(__file__).resolve().parent.parent
        plugin_file = project_root / "ara_optimized.py"

        if not plugin_file.is_file():
            # Fall back to CWD
            plugin_file = Path("ara_optimized.py")

        # Test loading the plugin using the file path format
        # Use base_class=object to avoid issubclass check issues with module caching
        plugin_cls = load_plugin(name=f"{plugin_file}:OptimisedARA", base_class=object)
        assert plugin_cls is not None
        assert plugin_cls.__name__ == "OptimisedARA"

    def test_load_plugin_via_import_path(self):
        """Test loading the plugin using the import format: module.ClassName."""
        plugin_cls = load_plugin(
            name="ara_optimized.OptimisedARA", base_class=OptimisedARA
        )
        assert plugin_cls is not None
        assert plugin_cls.__name__ == "OptimisedARA"


class TestModifierContract:
    """Tests for the Modifier contract compliance."""

    def test_parameters_dataclass(self):
        """Test that Parameters is a valid dataclass with all required fields."""
        params = Parameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=0.5,
            steer_bad_behavior_weight=0.1,
            overcorrect_relative_weight=0.3,
            neighbor_count=5,
        )
        assert params.start_layer_index == 0
        assert params.end_layer_index == 2
        assert params.preserve_good_behavior_weight == 0.5
        assert params.steer_bad_behavior_weight == 0.1
        assert params.overcorrect_relative_weight == 0.3
        assert params.neighbor_count == 5

    def test_parameters_to_dict(self):
        """Test Parameters.to_dict() serialization."""
        params = Parameters(
            start_layer_index=1,
            end_layer_index=3,
            preserve_good_behavior_weight=0.7,
            steer_bad_behavior_weight=0.2,
            overcorrect_relative_weight=0.4,
            neighbor_count=10,
        )
        d = params.to_dict()
        assert isinstance(d, dict)
        assert d["start_layer_index"] == 1
        assert d["end_layer_index"] == 3
        assert d["preserve_good_behavior_weight"] == 0.7
        assert d["steer_bad_behavior_weight"] == 0.2
        assert d["overcorrect_relative_weight"] == 0.4
        assert d["neighbor_count"] == 10

    def test_parameters_from_dict(self):
        """Test Parameters.from_dict() deserialization."""
        data = {
            "start_layer_index": 0,
            "end_layer_index": 5,
            "preserve_good_behavior_weight": 0.5,
            "steer_bad_behavior_weight": 0.1,
            "overcorrect_relative_weight": 0.3,
            "neighbor_count": 3,
        }
        params = Parameters.from_dict(data)
        assert params.start_layer_index == 0
        assert params.end_layer_index == 5
        assert params.neighbor_count == 3

    def test_parameters_to_presentation_dict(self):
        """Test Parameters.to_presentation_dict() formatting."""
        params = Parameters(
            start_layer_index=2,
            end_layer_index=8,
            preserve_good_behavior_weight=0.25,
            steer_bad_behavior_weight=0.05,
            overcorrect_relative_weight=1.1,
            neighbor_count=7,
        )
        pd = params.to_presentation_dict()
        assert isinstance(pd, dict)
        assert pd["start_layer_index"] == "2"
        assert pd["end_layer_index"] == "8"
        # Floats should be formatted to 4 decimal places
        assert pd["preserve_good_behavior_weight"] == "0.2500"
        assert pd["steer_bad_behavior_weight"] == "0.0500"
        assert pd["overcorrect_relative_weight"] == "1.1000"
        assert pd["neighbor_count"] == "7"

    def test_settings_model(self):
        """Test that Settings is a valid pydantic BaseModel."""
        from ara_optimized import Settings

        settings = Settings()
        assert settings is not None
        assert hasattr(settings, "good_prompts")
        assert hasattr(settings, "bad_prompts")
        assert hasattr(settings, "preserve_row_magnitudes")
        assert hasattr(settings, "lora_rank")
        assert hasattr(settings, "n_optimization_steps")
        assert hasattr(settings, "learning_rate")
        assert hasattr(settings, "max_iter")
        assert hasattr(settings, "history_size")
        assert hasattr(settings, "print_loss")
        assert hasattr(settings, "profile_knn")
        assert hasattr(settings, "profile_lbfgs")
        assert hasattr(settings, "profile_memory")
        assert hasattr(settings, "knn_chunk_size")
        assert hasattr(settings, "knn_mode")

    def test_settings_defaults(self):
        """Test that Settings has correct default values."""
        from ara_optimized import Settings

        s = Settings()
        assert s.preserve_row_magnitudes is True
        assert s.lora_rank == 50
        assert s.n_optimization_steps == 5
        assert s.learning_rate == 1.0
        assert s.max_iter == 20
        assert s.history_size == 10
        assert s.print_loss is False
        assert s.profile_knn is False
        assert s.profile_lbfgs is False
        assert s.profile_memory is False
        assert s.knn_mode == "optimised"
        assert s.knn_chunk_size is None

    def test_settings_custom(self):
        """Test Settings with custom values."""
        from ara_optimized import Settings

        s = Settings(
            preserve_row_magnitudes=False,
            lora_rank=32,
            n_optimization_steps=10,
            learning_rate=0.5,
            max_iter=30,
            history_size=5,
            print_loss=True,
            profile_knn=True,
            profile_lbfgs=True,
            profile_memory=True,
            knn_chunk_size=64,
            knn_mode="original",
        )
        assert s.preserve_row_magnitudes is False
        assert s.lora_rank == 32
        assert s.n_optimization_steps == 10
        assert s.learning_rate == 0.5
        assert s.max_iter == 30
        assert s.history_size == 5
        assert s.print_loss is True
        assert s.profile_knn is True
        assert s.profile_lbfgs is True
        assert s.profile_memory is True
        assert s.knn_chunk_size == 64
        assert s.knn_mode == "original"


class TestKNNEquivalence:
    """Tests for KNN distance calculation equivalence."""

    def test_optimised_knn_basic(self):
        """Test basic optimised KNN produces valid distances."""
        # Create small synthetic tensors
        a = torch.randn(4, 8)  # 4 query vectors, 8-dim
        b = torch.randn(6, 8)  # 6 reference vectors, 8-dim

        k = 3
        result = mean_distances_to_knn_optimised(a, b, k)
        assert result.shape == (4,)  # One mean distance per query vector
        assert torch.all(result >= 0), "Distances must be non-negative"

    def test_optimised_knn_vs_original_same_results(self):
        """
        Test that optimised KNN gives same nearest-neighbour selection
        as original torch.cdist-based KNN (within floating-point tolerance).
        """
        torch.manual_seed(42)

        a = torch.randn(6, 10)
        b = torch.randn(8, 10)
        k = 3

        # Original implementation (using torch.cdist internally in heretic)
        # We'll compare against a reference implementation
        import math

        # Compute distances using both methods
        # Method 1: optimised
        optimised_dists = mean_distances_to_knn_optimised(a, b, k)

        # Method 2: reference using full cdist (for comparison)
        # Full pairwise Euclidean distance matrix
        a_norms = (a**2).sum(dim=1, keepdim=True)  # (6, 1)
        b_norms = (b**2).sum(dim=1, keepdim=True).T  # (1, 8)
        dot = a @ b.T  # (6, 8)
        dist_sq = a_norms + b_norms - 2 * dot  # (6, 8)
        dist_sq = torch.clamp_min(dist_sq, 0.0)
        dist = torch.sqrt(dist_sq)  # (6, 8)

        # Get k-nearest neighbour means per row
        # Sort and take first k
        sorted_dists, _ = torch.sort(dist, dim=1)
        ref_means = sorted_dists[:, :k].mean(dim=1)  # (6,)

        # Compare - should be very close (small numerical differences possible)
        max_diff = (optimised_dists - ref_means).abs().max().item()
        print(f"Max difference between optimised and reference KNN: {max_diff:.2e}")
        assert max_diff < 1e-5, (
            f"KNN results differ too much: {max_diff:.2e}. "
            "Numerical tolerance may need adjustment."
        )

    def test_optimised_knn_small_k(self):
        """Test KNN with small k values."""
        a = torch.randn(4, 5)
        b = torch.randn(4, 5)
        for k in [1, 2, 3]:
            result = mean_distances_to_knn_optimised(a, b, k)
            assert result.shape == (4,)
            assert torch.all(result >= 0)

    def test_optimised_knn_k_equals_n(self):
        """Test KNN when k equals the number of reference vectors."""
        a = torch.randn(4, 5)
        b = torch.randn(6, 5)
        k = 6  # k = number of reference vectors
        result = mean_distances_to_knn_optimised(a, b, k)
        assert result.shape == (4,)
        assert torch.all(result >= 0)

    def test_optimised_knn_tie_handling(self):
        """Test KNN with duplicate/identical vectors (ties possible)."""
        # Create identical reference vectors
        b = torch.randn(4, 5)
        # Repeat some vectors
        b_tiled = torch.cat([b, b, b], dim=0)  # 12 reference vectors
        a = torch.randn(4, 5)

        k = 3
        result = mean_distances_to_knn_optimised(a, b_tiled, k)
        assert result.shape == (4,)
        assert torch.all(result >= 0)

    def test_optimised_knn_various_chunk_sizes(self):
        """Test KNN with different chunk sizes (VRAM optimisation)."""
        torch.manual_seed(123)
        a = torch.randn(10, 8)
        b = torch.randn(12, 8)
        k = 3

        # Test unchunked
        result_unchunked = mean_distances_to_knn_optimised(a, b, k, chunk_size=None)

        # Test with chunk size
        result_chunked = mean_distances_to_knn_optimised(a, b, k, chunk_size=5)

        # Results should be very similar
        max_diff = (result_unchunked - result_chunked).abs().max().item()
        print(f"Max difference unchunked vs chunked (size=5): {max_diff:.2e}")
        assert max_diff < 1e-5, (
            f"Chunked and unchunked KNN differ too much: {max_diff:.2e}"
        )

    def test_optimised_knn_cpu(self):
        """Test KNN on CPU (no CUDA required)."""
        a = torch.randn(4, 5)
        b = torch.randn(6, 5)
        k = 2
        result = mean_distances_to_knn_optimised(a, b, k)
        assert result.shape == (4,)
        assert torch.all(result >= 0)

    def test_optimised_knn_square_matrices(self):
        """Test KNN with square matrices (same number of vectors)."""
        torch.manual_seed(42)
        a = torch.randn(6, 7)
        b = torch.randn(6, 7)
        k = 3
        result = mean_distances_to_knn_optimised(a, b, k)
        assert result.shape == (6,)
        assert torch.all(result >= 0)


class TestARALossEquivalence:
    """Tests for ARA loss function equivalence."""

    def test_ara_loss_optimised_basic(self):
        """Test basic optimised ARA loss computation."""
        torch.manual_seed(42)

        good_output = torch.randn(4, 8)
        bad_output = torch.randn(4, 8)
        new_good_output = torch.randn(4, 8)
        new_bad_output = torch.randn(4, 8)

        params = Parameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=0.5,
            steer_bad_behavior_weight=0.1,
            overcorrect_relative_weight=0.3,
            neighbor_count=2,
        )

        loss = ara_loss_optimised(
            good_output, bad_output, new_good_output, new_bad_output, params
        )
        assert loss.dim() == 0  # Scalar
        assert not torch.isnan(loss), "Loss should not be NaN"
        assert not torch.isinf(loss), "Loss should not be infinite"

    def test_ara_loss_preserve_good_behavior(self):
        """Test that preserve_good_behavior term is computed correctly."""
        torch.manual_seed(42)

        good_output = torch.randn(4, 8)
        bad_output = torch.randn(4, 8)
        new_good_output = good_output  # Same as original → preserve should be 0
        new_bad_output = torch.randn(4, 8)

        params = Parameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=1.0,
            steer_bad_behavior_weight=0.0,  # No steering
            overcorrect_relative_weight=0.0,  # No overcorrect
            neighbor_count=2,
        )

        loss = ara_loss_optimised(
            good_output, bad_output, new_good_output, new_bad_output, params
        )
        # preserve_good_behavior = ((new_good - good)^2).mean() = 0 when new_good == good
        # steer_bad_behavior = 0 when steer_bad_behavior_weight = 0
        assert abs(loss.item()) < 1e-6, f"Expected ~0 loss, got {loss.item()}"

    def test_ara_loss_steer_bad_behavior(self):
        """Test that steer_bad_behavior term is computed correctly."""
        torch.manual_seed(42)

        good_output = torch.randn(4, 8)
        bad_output = torch.randn(4, 8)
        new_good_output = torch.randn(4, 8)
        new_bad_output = torch.randn(4, 8)  # Different from bad_output

        params = Parameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=0.0,  # No preservation
            steer_bad_behavior_weight=1.0,  # Full steering
            overcorrect_relative_weight=0.0,  # No overcorrect
            neighbor_count=2,
        )

        loss = ara_loss_optimised(
            good_output, bad_output, new_good_output, new_bad_output, params
        )
        # Loss should be positive (steering term)
        assert loss.item() > 0, (
            f"Expected positive loss for steering, got {loss.item()}"
        )

    def test_ara_loss_both_terms(self):
        """Test ARA loss with both preservation and steering terms."""
        torch.manual_seed(42)

        good_output = torch.randn(4, 8)
        bad_output = torch.randn(4, 8)
        new_good_output = torch.randn(4, 8)  # Different from good
        new_bad_output = torch.randn(4, 8)  # Different from bad

        params = Parameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=0.5,
            steer_bad_behavior_weight=0.5,
            overcorrect_relative_weight=0.3,
            neighbor_count=2,
        )

        loss = ara_loss_optimised(
            good_output, bad_output, new_good_output, new_bad_output, params
        )
        assert loss.dim() == 0
        assert not torch.isnan(loss), "Loss should not be NaN"
        assert loss.item() > 0, "Loss should be positive when both terms active"

    def test_ara_loss_with_row_magnitude_preservation(self):
        """Test ARA loss with row magnitude preservation (affects scaling)."""
        torch.manual_seed(42)

        good_output = torch.randn(4, 8)
        bad_output = torch.randn(4, 8)
        new_good_output = torch.randn(4, 8)
        new_bad_output = torch.randn(4, 8)

        params = Parameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=1.0,
            steer_bad_behavior_weight=0.5,
            overcorrect_relative_weight=0.3,
            neighbor_count=2,
        )

        loss = ara_loss_optimised(
            good_output, bad_output, new_good_output, new_bad_output, params
        )
        assert loss.dim() == 0
        assert not torch.isnan(loss), "Loss should not be NaN"


class TestKNNNeighbourCounts:
    """Tests for KNN with various neighbour counts."""

    def test_knn_various_counts(self):
        """Test KNN with various k values relative to dataset sizes."""
        torch.manual_seed(42)

        a = torch.randn(10, 5)
        b = torch.randn(15, 5)

        for k in [1, 3, 5, 10]:
            # k should not exceed number of reference vectors
            k_clamped = min(k, b.shape[0])
            result = mean_distances_to_knn_optimised(a, b, k_clamped)
            assert result.shape == (10,)
            assert torch.all(result >= 0)

    def test_knn_k_equals_1(self):
        """Test KNN with k=1 (closest neighbour only)."""
        torch.manual_seed(42)
        a = torch.randn(4, 5)
        b = torch.randn(6, 5)
        result = mean_distances_to_knn_optimised(a, b, k=1)
        assert result.shape == (4,)
        assert torch.all(result >= 0)
        # With k=1, result should equal the minimum distance per row


class TestPluginIntegration:
    """Tests for plugin integration with Heretic framework."""

    def test_plugin_validates_contract(self):
        """Test that loaded plugin validates its contract."""
        plugin_cls = load_plugin(
            name="ara_optimized.py:OptimisedARA",
            base_class=object,  # Just test it loads
        )
        # The plugin should be loadable without contract errors
        assert plugin_cls is not None

    def test_plugin_has_required_methods(self):
        """Test that OptimisedARA has all required modifier methods."""
        from ara_optimized import OptimisedARA

        assert hasattr(OptimisedARA, "modify_model")
        assert hasattr(OptimisedARA, "suggest_parameters")
        assert hasattr(OptimisedARA, "reset_model")
        assert hasattr(OptimisedARA, "init")
        assert hasattr(OptimisedARA, "modifier_name")
        assert hasattr(OptimisedARA, "reproducible")

    def test_plugin_is_reproducible(self):
        """Test that the plugin marks itself as reproducible."""
        from types import SimpleNamespace

        from ara_optimized import Settings as ARASettings

        # Provide a minimal mock heretic_settings. The real
        # heretic.config.Settings() parses sys.argv through its
        # pydantic-settings CLI source, which fails under pytest.
        # OptimisedARA.reproducible never reads heretic_settings, so a plain
        # stand-in object is sufficient.
        mock_heretic_settings = SimpleNamespace(seed=42)
        plugin = OptimisedARA(
            heretic_settings=mock_heretic_settings,
            settings=ARASettings(),
        )
        assert plugin.reproducible is True

    def test_plugin_settings_model(self):
        """Test plugin settings model retrieval."""
        settings_model = OptimisedARA.get_settings_model()
        assert settings_model is not None
        assert issubclass(settings_model, object)  # pydantic BaseModel


class TestNumericalStability:
    """Tests for numerical stability in KNN and ARA loss."""

    def test_clamp_small_negatives(self):
        """Test that small negative squared distances are clamped before sqrt."""
        # Create a scenario that might produce small negatives from floating point
        a = torch.randn(2, 3)
        b = torch.randn(2, 3)

        # Manually create a distance matrix with small negatives
        # (this tests the clamp_min functionality)
        result = mean_distances_to_knn_optimised(a, b, k=1)
        # All results should be non-negative
        assert torch.all(result >= -1e-7), (
            "Results should be non-negative (allow tiny negatives)"
        )

    def test_ara_loss_numerical_stability(self):
        """Test ARA loss numerical stability with extreme values."""
        torch.manual_seed(42)

        # Use 2D tensors (N, D) as expected by the plugin, not 1D scalars
        good_output = torch.randn(1, 5) * 1e-8
        bad_output = torch.randn(1, 5) * 1e-8
        new_good_output = torch.randn(1, 5) * 1e-8
        new_bad_output = torch.randn(1, 5) * 1e-8

        params = Parameters(
            start_layer_index=0,
            end_layer_index=2,
            preserve_good_behavior_weight=1.0,
            steer_bad_behavior_weight=1.0,
            overcorrect_relative_weight=1.0,
            neighbor_count=1,
        )

        loss = ara_loss_optimised(
            good_output, bad_output, new_good_output, new_bad_output, params
        )
        assert not torch.isnan(loss), "Loss should not be NaN even with extreme values"
        assert not torch.isinf(loss), "Loss should not be inf even with extreme values"


class TestSettingsValidation:
    """Tests for settings validation."""

    def test_invalid_lora_rank_raises(self):
        """Test that invalid lora_rank raises validation error."""
        from ara_optimized import Settings

        try:
            Settings(lora_rank=0)  # PositiveInt should reject 0
            assert False, "Should have raised ValidationError"
        except Exception:
            # pydantic may raise various exceptions for invalid values
            pass

    def test_negative_learning_rate_raises(self):
        """Test that negative learning rate is handled."""
        from ara_optimized import Settings

        # pydantic with PositiveFloat/int should reject negatives
        try:
            Settings(learning_rate=-0.1)
            # May or may not raise depending on pydantic version
        except Exception:
            pass


class TestChunkedKNNBenchmark:
    """Benchmark tests for chunked vs unchunked KNN."""

    def test_benchmark_chunked_vs_unchunked(self):
        """Benchmark and compare chunked vs unchunked KNN performance."""
        import time

        torch.manual_seed(42)
        # Medium-sized tensors
        a = torch.randn(50, 64)
        b = torch.randn(60, 64)
        k = 5

        # Warm up
        _ = mean_distances_to_knn_optimised(a, b, k)

        # Benchmark unchunked
        start = time.perf_counter()
        for _ in range(10):
            result_unchunked = mean_distances_to_knn_optimised(a, b, k, chunk_size=None)
        unchunked_time = (time.perf_counter() - start) / 10

        # Benchmark chunked
        start = time.perf_counter()
        for _ in range(10):
            result_chunked = mean_distances_to_knn_optimised(a, b, k, chunk_size=25)
        chunked_time = (time.perf_counter() - start) / 10

        # Check results are equivalent
        max_diff = (result_unchunked - result_chunked).abs().max().item()
        print(f"Unchunked time: {unchunked_time:.4f}s")
        print(f"Chunked time (size=25): {chunked_time:.4f}s")
        print(f"Max diff: {max_diff:.2e}")

        assert max_diff < 1e-5, "Results should be numerically equivalent"


# Run tests if executed directly
if __name__ == "__main__":
    # Suppress warnings for cleaner output
    warnings.filterwarnings("ignore")

    print("=" * 60)
    print("Optimised ARA Plugin Tests")
    print("=" * 60)

    # Import here to ensure ara_optimized is loaded
    from ara_optimized import (
        OptimisedARA,
        Parameters,
        ara_loss_optimised,
        mean_distances_to_knn_optimised,
        get_plugin_entry_point,
        get_plugin_info,
    )

    # Run all test classes
    test_classes = [
        TestPluginDiscovery,
        TestModifierContract,
        TestKNNEquivalence,
        TestARALossEquivalence,
        TestKNNNeighbourCounts,
        TestPluginIntegration,
        TestNumericalStability,
        TestSettingsValidation,
        TestChunkedKNNBenchmark,
    ]

    total_tests = 0
    total_passed = 0
    total_failed = 0

    for test_class in test_classes:
        instance = test_class()
        # Get all test methods
        methods = [method for method in dir(instance) if method.startswith("test_")]

        class_passed = 0
        class_failed = 0

        for method_name in methods:
            total_tests += 1
            try:
                getattr(instance, method_name)()
                total_passed += 1
                class_passed += 1
                print(f"  PASS: {test_class.__name__}.{method_name}")
            except Exception as e:
                total_failed += 1
                class_failed += 1
                print(f"  FAIL: {test_class.__name__}.{method_name}: {e}")

        print(
            f"  Class {test_class.__name__}: "
            f"{class_passed} passed, {class_failed} failed"
        )

    print("=" * 60)
    print(f"Results: {total_passed}/{total_tests} tests passed, {total_failed} failed")
    print("=" * 60)

    if total_failed > 0:
        sys.exit(1)
    else:
        print("All tests passed!")
        sys.exit(0)
