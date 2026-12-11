"""UI-side performance telemetry for Heretic subprocess runs.

This module observes logs and host metrics only. It does not alter Heretic's
optimizer, tensor math, dtype, batching, or CUDA execution.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict
from typing import Any

TRIAL_RE = re.compile(r"Running trial\s+(\d+)\s+of\s+(\d+)", re.IGNORECASE)
PHASES = (
    ("loading model", "Loading model"),
    ("determining optimal batch size", "Sizing batches"),
    ("response prefix", "Checking response prefix"),
    ("initializing scorers", "Preparing scorers"),
    ("initializing modifiers", "Preparing modifier"),
    ("running trial", "Optimizing"),
    ("optimization finished", "Choosing a trial"),
    ("restoring model", "Restoring selected trial"),
    ("saving", "Exporting model"),
    ("uploading", "Uploading model"),
    ("running benchmark", "Benchmarking"),
)


class RunProfiler:
    """Collect elapsed time, log-derived phases/trials, and sampled resources."""

    def __init__(self) -> None:
        self.started = time.perf_counter()
        self.finished: float | None = None
        self.current_phase: str | None = None
        self.phase_started = self.started
        self.phase_seconds: dict[str, float] = defaultdict(float)
        self.trial_numbers: list[int] = []
        self.trial_total: int | None = None
        self.last_trial_at: float | None = None
        self.trial_seconds: list[float] = []
        self.samples: list[dict[str, float]] = []

    def _change_phase(self, phase: str, now: float) -> None:
        if phase == self.current_phase:
            return
        if self.current_phase is not None:
            self.phase_seconds[self.current_phase] += max(0.0, now - self.phase_started)
        self.current_phase = phase
        self.phase_started = now

    def record_log(self, line: str) -> None:
        now = time.perf_counter()
        lowered = line.lower()
        for token, label in PHASES:
            if token in lowered:
                self._change_phase(label, now)
                break
        match = TRIAL_RE.search(line)
        if match:
            current, total = int(match.group(1)), int(match.group(2))
            self.trial_total = total
            previous = self.trial_numbers[-1] if self.trial_numbers else 0
            if current > previous:
                if self.last_trial_at is not None:
                    self.trial_seconds.append(max(0.0, now - self.last_trial_at))
                self.trial_numbers.append(current)
                self.last_trial_at = now

    def record_resource_sample(self, **metrics: float) -> None:
        sample = {
            str(key): float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        }
        if sample:
            sample["elapsed_seconds"] = max(0.0, time.perf_counter() - self.started)
            self.samples.append(sample)

    def finish(self) -> dict[str, Any]:
        if self.finished is None:
            self.finished = time.perf_counter()
            if self.current_phase is not None:
                self.phase_seconds[self.current_phase] += max(
                    0.0, self.finished - self.phase_started
                )
        elapsed = max(0.0, (self.finished or time.perf_counter()) - self.started)
        trial_average = (
            sum(self.trial_seconds) / len(self.trial_seconds)
            if self.trial_seconds else None
        )
        resource_summary: dict[str, dict[str, float]] = {}
        keys = sorted({key for sample in self.samples for key in sample if key != "elapsed_seconds"})
        for key in keys:
            values = [sample[key] for sample in self.samples if key in sample]
            if values:
                resource_summary[key] = {
                    "average": round(sum(values) / len(values), 3),
                    "maximum": round(max(values), 3),
                }
        return {
            "schema_version": 1,
            "measurement_scope": "Heretic UI subprocess wall-clock and host telemetry; not optimizer-internal profiling",
            "elapsed_seconds": round(elapsed, 3),
            "phase_seconds": {key: round(value, 3) for key, value in sorted(self.phase_seconds.items())},
            "trials_observed": len(self.trial_numbers),
            "last_trial_observed": self.trial_numbers[-1] if self.trial_numbers else None,
            "configured_trial_total": self.trial_total,
            "average_seconds_between_trial_starts": round(trial_average, 3) if trial_average is not None else None,
            "resource_sample_count": len(self.samples),
            "resource_summary": resource_summary,
            "resource_samples": self.samples,
        }


SPEED_PROFILES: dict[str, dict[str, Any]] = {
    "quick": {"label": "Quick experiment", "n_trials": 10, "n_startup_trials": 5, "fast_eval": True},
    "balanced": {"label": "Balanced", "n_trials": 50, "n_startup_trials": 15, "fast_eval": True},
    "quality": {"label": "Quality", "n_trials": 100, "n_startup_trials": 30, "fast_eval": False},
}


def speed_profile_values(name: str) -> dict[str, Any]:
    """Return a copy of supported UI controls for a named speed profile."""
    if name not in SPEED_PROFILES:
        raise ValueError(f"Unknown speed profile: {name}")
    profile = SPEED_PROFILES[name]
    return {key: profile[key] for key in ("n_trials", "n_startup_trials", "fast_eval")}
