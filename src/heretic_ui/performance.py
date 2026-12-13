"""UI-side performance telemetry for Heretic subprocess runs.

This module observes logs and host metrics only. It does not alter Heretic's
optimizer, tensor math, dtype, batching, or CUDA execution.
"""
from __future__ import annotations

import re
import time
from collections import defaultdict, deque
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

    def __init__(self, max_resource_samples: int = 2000) -> None:
        if not isinstance(max_resource_samples, int) or max_resource_samples < 1:
            raise ValueError("max_resource_samples must be a positive integer")
        self.max_resource_samples = max_resource_samples
        self.total_resource_samples = 0
        self.resource_totals: dict[str, float] = defaultdict(float)
        self.resource_counts: dict[str, int] = defaultdict(int)
        self.resource_maxima: dict[str, float] = {}
        self.started = time.perf_counter()
        self.finished: float | None = None
        self.current_phase: str | None = None
        self.phase_started = self.started
        self.phase_seconds: dict[str, float] = defaultdict(float)
        self.trial_numbers: list[int] = []
        self.trial_total: int | None = None
        self.last_trial_at: float | None = None
        self.trial_seconds: list[float] = []
        self.samples: deque[dict[str, float]] = deque(maxlen=max_resource_samples)
        self.events: deque[dict[str, Any]] = deque(maxlen=500)

    def _record_event(self, label: str, now: float) -> None:
        self.events.append({
            "elapsed_seconds": round(max(0.0, now - self.started), 3),
            "label": label,
        })

    def _change_phase(self, phase: str, now: float) -> None:
        if phase == self.current_phase:
            return
        if self.current_phase is not None:
            self.phase_seconds[self.current_phase] += max(0.0, now - self.phase_started)
        self.current_phase = phase
        self.phase_started = now
        self._record_event(phase, now)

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
                self._record_event(f"Trial {current} of {total}", now)

    def record_resource_sample(self, **metrics: float) -> None:
        sample = {
            str(key): float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        }
        if sample:
            sample["elapsed_seconds"] = max(0.0, time.perf_counter() - self.started)
            self.samples.append(sample)
            self.total_resource_samples += 1
            for key, value in metrics.items():
                if not isinstance(value, (int, float)):
                    continue
                numeric = float(value)
                metric = str(key)
                self.resource_totals[metric] += numeric
                self.resource_counts[metric] += 1
                self.resource_maxima[metric] = max(numeric, self.resource_maxima.get(metric, numeric))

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
        for key in sorted(self.resource_counts):
            count = self.resource_counts[key]
            if count:
                resource_summary[key] = {
                    "average": round(self.resource_totals[key] / count, 3),
                    "maximum": round(self.resource_maxima[key], 3),
                    "sample_count": count,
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
            "resource_sample_count": self.total_resource_samples,
            "resource_samples_retained": len(self.samples),
            "resource_sample_limit": self.max_resource_samples,
            "resource_summary_scope": "all samples observed during this run",
            "resource_summary": resource_summary,
            "resource_samples": list(self.samples),
            "events": list(self.events),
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
