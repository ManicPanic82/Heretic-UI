from heretic_ui.performance import RunProfiler, SPEED_PROFILES, speed_profile_values


def test_speed_profiles_are_explicit_and_do_not_change_unrelated_settings():
    assert speed_profile_values("quick") == {
        "n_trials": 10, "n_startup_trials": 5, "fast_eval": True
    }
    assert speed_profile_values("balanced")["n_trials"] == 50
    assert speed_profile_values("quality")["fast_eval"] is False
    assert set(SPEED_PROFILES) == {"quick", "balanced", "quality"}


def test_profiler_records_phase_transitions_and_trial_timing():
    profiler = RunProfiler()
    profiler.record_log("Loading model")
    profiler.record_log("Running trial 1 of 3")
    profiler.record_log("Running trial 2 of 3")
    profiler.record_log("Optimization finished")
    profiler.record_resource_sample(cpu_percent=42, ram_percent=60, gpu_percent=85)
    report = profiler.finish()

    assert report["elapsed_seconds"] >= 0
    assert report["trials_observed"] == 2
    assert report["last_trial_observed"] == 2
    assert report["configured_trial_total"] == 3
    assert "Loading model" in report["phase_seconds"]
    assert report["resource_sample_count"] == 1
    assert report["resource_summary"]["gpu_percent"]["maximum"] == 85


def test_profiler_handles_no_logs_or_samples():
    report = RunProfiler().finish()
    assert report["trials_observed"] == 0
    assert report["resource_sample_count"] == 0
    assert report["average_seconds_between_trial_starts"] is None


def test_profiler_bounds_samples_but_keeps_all_run_aggregates():
    profiler = RunProfiler(max_resource_samples=3)
    for value in range(10):
        profiler.record_resource_sample(gpu_percent=value)

    report = profiler.finish()
    assert report["resource_sample_count"] == 10
    assert report["resource_samples_retained"] == 3
    assert report["resource_sample_limit"] == 3
    assert [item["gpu_percent"] for item in report["resource_samples"]] == [7.0, 8.0, 9.0]
    assert report["resource_summary"]["gpu_percent"] == {
        "average": 4.5, "maximum": 9.0, "sample_count": 10
    }


def test_profiler_rejects_invalid_sample_limit():
    import pytest

    with pytest.raises(ValueError):
        RunProfiler(max_resource_samples=0)


def test_profiler_records_events_for_mind_lab_timeline():
    profiler = RunProfiler()
    profiler.record_log("Loading model")
    profiler.record_log("Running trial 1 of 2")
    profiler.record_log("Running trial 2 of 2")
    report = profiler.finish()

    assert [event["label"] for event in report["events"]] == [
        "Loading model", "Optimizing", "Trial 1 of 2", "Trial 2 of 2"
    ]
    assert report["events"][-1]["elapsed_seconds"] >= 0
