import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QVBoxLayout,
)

from heretic_ui.app import MainWindow


def test_main_window_builds_all_pages_and_controls():
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("Heretic UI Tests")
    app.setOrganizationName("Tests")

    window = MainWindow()

    assert window.nav.count() == 11
    assert window.pages.count() == 11
    assert [window.nav.item(i).text() for i in range(window.nav.count())] == [
        "Overview",
        "Install",
        "Models",
        "New Run",
        "Advanced Config",
        "Run Monitor",
        "Run History",
        "Benchmark",
        "Reproduction Tools",
        "Chat",
        "Mind Lab",
    ]
    assert window.models_table.columnCount() == 2
    assert window.progress.value() == 0
    assert window.config_editor.toPlainText()
    assert window.history_list.count() >= 0
    assert window.run_log.document().maximumBlockCount() == 20_000
    window.fast_eval.setChecked(True)
    assert window._run_values()["fast_eval"] is True
    window.fast_eval.setChecked(False)
    window.config_editor.setPlainText(
        'custom_top_level = "preserved"\n' + window.config_editor.toPlainText()
    )
    window.config_editor_manual = True
    window.speed_profile_combo.setCurrentIndex(1)
    assert window.config_editor_manual is True
    try:
        import tomllib
    except ModuleNotFoundError:  # Python 3.10
        import tomli as tomllib

    rewritten = tomllib.loads(window.config_editor.toPlainText())
    assert rewritten["custom_top_level"] == "preserved"
    assert window.trials.value() == 10
    assert window.startup_trials.value() == 5
    assert window.fast_eval.isChecked() is True
    window.speed_profile_combo.setCurrentIndex(2)
    assert window.trials.value() == 50
    assert window.startup_trials.value() == 15
    window.speed_profile_combo.setCurrentIndex(3)
    assert window.trials.value() == 100
    assert window.fast_eval.isChecked() is False
    window.speed_profile_combo.setCurrentIndex(0)

    dialog = QDialog(window)
    layout = QVBoxLayout(dialog)
    intro = QLabel("Will verify 2 dataset split(s):")
    progress = QLabel("Loading…")
    layout.addWidget(intro)
    layout.addWidget(progress)
    buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
    buttons.button(QDialogButtonBox.StandardButton.Close).setEnabled(False)
    layout.addWidget(buttons)

    window._on_verification_finished(
        dialog,
        buttons,
        progress,
        [("dataset/a", True, "OK"), ("dataset/b", False, "Not found")],
    )
    assert intro.text() == "Will verify 2 dataset split(s):"
    assert "1/2 succeeded" in progress.text()
    assert buttons.button(QDialogButtonBox.StandardButton.Close).isEnabled()

    # Clearing while display output is queued must not allow those lines to reappear.
    window.append_run_log("queued line that should be discarded")
    assert window._display_log_buffer
    window.clear_run_log()
    app.processEvents()
    assert window.run_log.toPlainText() == ""
    assert window._display_log_buffer == []

    window.close()
    app.processEvents()


def test_supported_cuda_devices_returns_visibility_and_indices(monkeypatch):
    from types import SimpleNamespace

    from heretic_ui import app as app_module

    payload = '{"supported": [1], "total": 2, "uuids": ["GPU-a", "GPU-b"]}'
    monkeypatch.setattr(
        app_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0, stdout=payload, stderr=""
        ),
    )

    visibility, indices = app_module.supported_cuda_devices(Path("python"))

    assert visibility == "GPU-b"
    assert indices == [1]
