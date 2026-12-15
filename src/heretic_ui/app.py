"""PySide6 desktop application for Heretic.

The UI is a front end only. Model loading, optimization, trial evaluation and
export remain the responsibility of the independently installed Heretic package.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import shutil
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import tomli_w
import psutil
from .configuration import (
    apply_ui_controls,
    available_presets,
    build_heretic_config,
    merge_config,
    normalize_dataset_names,
    resolve_plugin_references,
    validate_config_shape,
)
from .chat import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    BenchmarkResult,
    BenchmarkRunner,
    ChatClient,
    benchmark_markdown,
    build_benchmark_export,
    match_model_name,
    summarize_results,
)
from .performance import RunProfiler, speed_profile_values
from .runtime import (
    clean_slug,
    cuda_device_visibility,
    discover_runs,
    export_model_name,
    heretic_checkpoint_path,
    is_heretic_v2,
    launch_config_with_remapped_memory,
    local_model_entries,
    load_run_metadata,
    is_supported_torch,
    rename_exported_model,
)

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib
from PySide6.QtCore import (
    QObject,
    Qt,
    QProcess,
    QProcessEnvironment,
    QSettings,
    QStandardPaths,
    QTimer,
    Signal,
)
from PySide6.QtGui import QFont, QTextCursor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import __version__


APP_NAME = "Heretic UI"
PROMPT_MARKER = "@@HERETIC_UI_PROMPT@@"
ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
TRIAL_RE = re.compile(r"Running trial\s+(\d+)\s+of\s+(\d+)", re.IGNORECASE)
PHASES = (
    ("Detected", "Detected"),
    ("Loading model", "Loading model"),
    ("Determining optimal batch size", "Sizing batches"),
    ("response prefix", "Checking response prefix"),
    ("initializing scorers", "Preparing scorers"),
    ("initializing modifiers", "Preparing modifier"),
    ("Running trial", "Optimizing"),
    ("Optimization finished", "Choosing a trial"),
    ("Restoring model", "Restoring selected trial"),
    ("Saving", "Exporting model"),
    ("Uploading", "Uploading model"),
    ("Running benchmark", "Benchmarking"),
)
PHASES_LOWER = tuple((token.lower(), label) for token, label in PHASES)


def local_app_data() -> Path:
    base = QStandardPaths.writableLocation(
        QStandardPaths.StandardLocation.AppLocalDataLocation
    )
    path = Path(base) if base else Path.home() / "AppData" / "Local" / "Heretic-UI"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_env_path() -> Path:
    return local_app_data() / "heretic-env"


def python_in_env(folder: Path) -> Path:
    if os.name == "nt":
        return folder / "Scripts" / "python.exe"
    return folder / "bin" / "python"


class ModelCombo(QComboBox):
    """Editable model dropdown that keeps the old QLineEdit-style API."""

    def __init__(self, parent: Any = None) -> None:
        super().__init__(parent)
        self.setEditable(True)
        self.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.setMaxVisibleItems(20)
        self.setAccessibleName("Model")
        completer = self.completer()
        if completer is not None:
            completer.setCompletionMode(completer.CompletionMode.PopupCompletion)
            completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.view().setMinimumWidth(420)
        line_edit = self.lineEdit()
        if line_edit is not None:
            line_edit.setPlaceholderText(
                "Select a model, or type a Hugging Face ID or local folder path"
            )

    def text(self) -> str:
        return self.currentText().strip()

    def setText(self, value: str) -> None:
        self.setEditText(value)


def huggingface_cached_models() -> list[str]:
    """Return repo IDs of models already present in the Hugging Face cache."""
    cache_roots: list[Path] = []
    hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
    if hub_cache:
        cache_roots.append(Path(hub_cache))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        cache_roots.append(Path(hf_home) / "hub")
    transformers_cache = os.environ.get("TRANSFORMERS_CACHE")
    if transformers_cache:
        cache_roots.append(Path(transformers_cache))
    cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    models: list[str] = []
    seen: set[str] = set()
    for root in cache_roots:
        if not root.is_dir():
            continue
        for folder in root.glob("models--*"):
            name = folder.name[len("models--") :]
            repo = name.replace("--", "/", 1)
            if repo and repo not in seen:
                seen.add(repo)
                models.append(repo)
    return sorted(models, key=str.lower)


def ollama_models() -> list[str]:
    """Return the model names reported by `ollama list`, if Ollama is installed."""
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    names: list[str] = []
    for line in result.stdout.splitlines()[1:]:
        parts = line.split()
        if parts:
            names.append(parts[0])
    return sorted(names, key=str.lower)


class OllamaLister(QObject):
    """Runs `ollama list` off the UI thread and delivers the names via a signal."""

    finished = Signal(list)

    def run(self) -> None:
        self.finished.emit(ollama_models())


def supported_cuda_devices(python_path: Path) -> tuple[str | None, list[int]]:
    """Return the CUDA visibility mask for bitsandbytes 4-bit.

    None means all detected devices are supported. An empty string means no
    compatible CUDA device is available. Probe failures raise RuntimeError so
    a 4-bit run never silently proceeds with an unknown GPU configuration.
    """
    script = r"""
import json, torch
supported, total, uuids = [], 0, []
if torch.cuda.is_available():
    total = torch.cuda.device_count()
    for i in range(total):
        p = torch.cuda.get_device_properties(i)
        uuid = getattr(p, "uuid", None)
        if not uuid:
            raise RuntimeError(
                "This PyTorch build does not expose physical CUDA device UUIDs; "
                "refusing to construct an unsafe GPU visibility mask."
            )
        uuids.append(str(uuid))
        if (p.major, p.minor) >= (6, 0):
            supported.append(i)
print(json.dumps({"supported": supported, "total": total, "uuids": uuids}))
"""
    try:
        result = subprocess.run(
            [str(python_path), "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            raise RuntimeError(
                (result.stderr or result.stdout).strip() or "CUDA probe failed"
            )
        lines = result.stdout.strip().splitlines()
        if not lines:
            raise ValueError("CUDA probe returned no data")
        data = json.loads(lines[-1])
        if not isinstance(data, dict):
            raise ValueError("CUDA probe returned an unexpected response")
        indices, total = data.get("supported"), data.get("total")
        if not isinstance(indices, list) or not isinstance(total, int):
            raise ValueError("CUDA probe returned an unexpected response")
        uuids = data.get("uuids")
        visibility = cuda_device_visibility(indices, total, uuids)
        return visibility, sorted(set(indices))
    except (
        OSError,
        subprocess.SubprocessError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
    ) as exc:
        raise RuntimeError(
            f"Could not verify CUDA device compatibility: {exc}"
        ) from exc


def probe_python(python_path: Path) -> dict[str, Any]:
    script = r"""
import importlib.metadata as md
import importlib.util
import json
import sys
info = {
    "python": sys.version.split()[0],
    "executable": sys.executable,
    "heretic": None,
    "torch": None,
    "cuda": False,
    "cuda_version": None,
    "devices": [],
}
try:
    info["heretic"] = md.version("heretic-llm")
except md.PackageNotFoundError:
    pass
if importlib.util.find_spec("torch") is not None:
    try:
        import torch
        info["torch"] = torch.__version__
        info["cuda"] = bool(torch.cuda.is_available())
        info["cuda_version"] = torch.version.cuda
        if info["cuda"]:
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                info["devices"].append({
                    "name": p.name,
                    "vram_gb": round(p.total_memory / (1024 ** 3), 2),
                })
    except Exception as exc:
        info["torch_error"] = str(exc)
print(json.dumps(info))
"""
    try:
        result = subprocess.run(
            [str(python_path), "-c", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )
        if result.returncode != 0:
            return {"error": (result.stderr or result.stdout).strip() or "Probe failed"}
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        return {"error": str(exc)}


class PromptDialog(QDialog):
    """Render a questionary prompt as a normal Qt dialog."""

    def __init__(self, event: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.prompt_event = event
        self.response: dict[str, Any] = {"cancel": True}
        kind = event.get("kind", "text")
        self.setWindowTitle("Heretic")
        self.setMinimumWidth(520)
        layout = QVBoxLayout(self)
        heading = QLabel(str(event.get("message", "Heretic needs your input")))
        heading.setWordWrap(True)
        heading.setStyleSheet("font-size: 15px; font-weight: 650;")
        layout.addWidget(heading)

        if kind in ("select", "checkbox"):
            self.list_widget = QListWidget()
            self.list_widget.setMinimumHeight(
                min(360, max(150, len(event.get("options", [])) * 34))
            )
            for option in event.get("options", []):
                item = QListWidgetItem(str(option.get("title", "")))
                item.setData(Qt.ItemDataRole.UserRole, int(option.get("index", 0)))
                if kind == "checkbox":
                    item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    item.setCheckState(Qt.CheckState.Unchecked)
                self.list_widget.addItem(item)
            if kind == "select" and self.list_widget.count():
                row = event.get("default_index")
                self.list_widget.setCurrentRow(int(row) if row is not None else 0)
            layout.addWidget(self.list_widget)
        elif kind == "confirm":
            self.confirm_yes = QPushButton("Yes")
            self.confirm_no = QPushButton("No")
            row = QHBoxLayout()
            row.addWidget(self.confirm_yes)
            row.addWidget(self.confirm_no)
            layout.addLayout(row)
            self.confirm_yes.clicked.connect(lambda: self._finish({"value": True}))
            self.confirm_no.clicked.connect(lambda: self._finish({"value": False}))
        elif kind == "path":
            row = QHBoxLayout()
            self.text_input = QLineEdit(str(event.get("default") or ""))
            browse = QPushButton("Browse…")
            row.addWidget(self.text_input, 1)
            row.addWidget(browse)
            layout.addLayout(row)
            browse.clicked.connect(self._browse_path)
        else:
            self.text_input = QLineEdit(str(event.get("default") or ""))
            if kind == "password":
                self.text_input.setEchoMode(QLineEdit.EchoMode.Password)
            layout.addWidget(self.text_input)

        if kind != "confirm":
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Ok
                | QDialogButtonBox.StandardButton.Cancel
            )
            buttons.accepted.connect(self._accept)
            buttons.rejected.connect(self.reject)
            layout.addWidget(buttons)

    def _browse_path(self) -> None:
        current = self.text_input.text().strip()
        if self.prompt_event.get("only_directories"):
            value = QFileDialog.getExistingDirectory(self, "Choose folder", current)
        else:
            value, _ = QFileDialog.getSaveFileName(self, "Choose path", current)
        if value:
            self.text_input.setText(value)

    def _accept(self) -> None:
        kind = self.prompt_event.get("kind")
        if kind == "select":
            row = self.list_widget.currentRow()
            if row < 0:
                QMessageBox.information(
                    self, "Choose an option", "Select an option to continue."
                )
                return
            self._finish({"index": row})
        elif kind == "checkbox":
            indices = []
            for row in range(self.list_widget.count()):
                item = self.list_widget.item(row)
                if item.checkState() == Qt.CheckState.Checked:
                    indices.append(int(item.data(Qt.ItemDataRole.UserRole)))
            self._finish({"indices": indices})
        else:
            self._finish(
                {"value": self.text_input.text() if hasattr(self, "text_input") else ""}
            )

    def _finish(self, response: dict[str, Any]) -> None:
        self.response = response
        self.accept()


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME} {__version__}")
        self.resize(1440, 920)
        self.setMinimumSize(1120, 720)
        self.user_settings = QSettings("ManicPanic82", APP_NAME)
        self.env_path = Path(
            self.user_settings.value("environment_path", str(default_env_path()))
        )
        self.imported_config: dict[str, Any] = {}
        self.imported_config_path: Path | None = None
        self.install_process = QProcess(self)
        self.run_process = QProcess(self)
        self.run_process.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels
        )
        self.install_process.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels
        )
        self.stdout_buffer = ""
        self._log_buffer: list[str] = []
        self._log_flush_timer = QTimer(self)
        self._log_flush_timer.setSingleShot(True)
        self._log_flush_timer.setInterval(400)
        self._log_flush_timer.timeout.connect(self._flush_run_log)
        self._display_log_buffer: list[str] = []
        self._display_log_timer = QTimer(self)
        self._display_log_timer.setSingleShot(True)
        self._display_log_timer.setInterval(100)
        self._display_log_timer.timeout.connect(self._flush_display_log)
        self.current_run_dir: Path | None = None
        self.current_metadata: dict[str, Any] = {}
        self.run_profiler: RunProfiler | None = None
        self.active_log_path: Path | None = None
        self.active_process_kind = "run"
        self.config_editor_manual = False
        self._closing_after_interrupt = False
        self._setup_ui()
        self.env_path_edit.setText(str(self.env_path))
        self.torch_args.setText(
            str(self.user_settings.value("torch_args", self.torch_args.text()))
        )
        self.workspace_edit.setText(
            str(self.user_settings.value("workspace", self.workspace_edit.text()))
        )
        self.model_edit.setText(str(self.user_settings.value("last_model", "")))
        self.max_memory_edit.setText(str(self.user_settings.value("max_memory", "")))
        self._local_models_folder = str(
            self.user_settings.value("models_folder", "") or ""
        )
        self._local_model_names: list[str] = []
        self._ollama_names: list[str] = []
        self._ollama_loading = False
        self._ollama_lister = OllamaLister()
        self._ollama_lister.finished.connect(self._on_ollama_models)
        self._settings_timer = QTimer(self)
        self._settings_timer.setSingleShot(True)
        self._settings_timer.timeout.connect(self._write_user_settings)
        self._populate_model_choices(reload_ollama=True)
        saved_preset = str(self.user_settings.value("preset_path", ""))
        if saved_preset and Path(saved_preset).is_file():
            self._load_config_preset_path(Path(saved_preset), show_dialog=False)
        self.env_path_edit.textChanged.connect(self._save_user_settings)
        self.torch_args.textChanged.connect(self._save_user_settings)
        self.workspace_edit.textChanged.connect(self._save_user_settings)
        self.model_edit.editTextChanged.connect(self._save_user_settings)
        self.max_memory_edit.textChanged.connect(self._save_user_settings)
        self.model_edit.editTextChanged.connect(self._update_model_hint)
        self.model_edit.editTextChanged.connect(self._sync_chat_model)
        self.install_process.readyReadStandardOutput.connect(self._install_output)
        self.install_process.finished.connect(self._install_finished)
        self.install_process.errorOccurred.connect(self._install_error)
        self.run_process.readyReadStandardOutput.connect(self._run_output)
        self.run_process.finished.connect(self._run_finished)
        self.run_process.errorOccurred.connect(self._run_error)
        self.refresh_environment()
        self._gpu_query = QProcess(self)
        self._gpu_query.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels
        )
        self._gpu_query.finished.connect(self._on_gpu_metrics)
        self._gpu_query.errorOccurred.connect(self._on_gpu_error)
        self.hardware_timer = QTimer(self)
        self.hardware_timer.timeout.connect(self._update_hardware_metrics)
        self.hardware_timer.start(2000)
        self._update_hardware_metrics()

    @property
    def env_python(self) -> Path:
        return python_in_env(self.env_path)

    def _setup_ui(self) -> None:
        root = QWidget()
        root_layout = QHBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(220)
        side_layout = QVBoxLayout(sidebar)
        brand = QLabel("HERETIC\n<small>DESKTOP CONTROL</small>")
        brand.setObjectName("brand")
        side_layout.addWidget(brand)
        self.nav = QListWidget()
        self.nav.setObjectName("navigation")
        self.pages = QStackedWidget()
        names = [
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
        ]
        for name in names:
            self.nav.addItem(QListWidgetItem(name))
        side_layout.addWidget(self.nav, 1)
        footer = QLabel("Heretic engine stays independent")
        footer.setWordWrap(True)
        footer.setObjectName("sidebar_footer")
        side_layout.addWidget(footer)

        self.pages.addWidget(self._overview_page())
        self.pages.addWidget(self._install_page())
        self.pages.addWidget(self._models_page())
        self.pages.addWidget(self._run_page())
        self.pages.addWidget(self._advanced_page())
        self.pages.addWidget(self._monitor_page())
        self.pages.addWidget(self._history_page())
        self.pages.addWidget(self._benchmark_page())
        self.pages.addWidget(self._tools_page())
        self.pages.addWidget(self._chat_page())
        self.nav.currentRowChanged.connect(self.pages.setCurrentIndex)
        self.nav.setCurrentRow(0)

        root_layout.addWidget(sidebar)
        root_layout.addWidget(self.pages, 1)
        self.setCentralWidget(root)
        self.setStyleSheet(self._stylesheet())
        self.refresh_config_editor()
        self.refresh_history()

    def _stylesheet(self) -> str:
        return """
        QWidget { background: #10151d; color: #e7edf5; font-family: 'Segoe UI'; font-size: 10pt; }
        #sidebar { background: #0b1017; border-right: 1px solid #253244; }
        #brand { color: #9ed8ff; font-size: 22px; font-weight: 800; padding: 18px 14px; }
        #navigation { background: transparent; border: 0; padding: 8px; outline: 0; }
        #navigation::item { padding: 13px 14px; border-radius: 7px; margin: 3px 0; color: #aebdcd; }
        #navigation::item:selected { background: #1b3850; color: #d9f1ff; font-weight: 650; }
        #sidebar_footer { color: #71839a; padding: 12px; font-size: 9pt; }
        QLabel#page_title { font-size: 25px; font-weight: 750; color: #f2f6fb; }
        QLabel#muted { color: #91a1b4; }
        QFrame#card, QGroupBox { background: #171f2a; border: 1px solid #27374a; border-radius: 10px; }
        QFrame#card { padding: 12px; }
        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
            background: #0c121a; border: 1px solid #33465d; border-radius: 6px; padding: 8px;
            selection-background-color: #216b9b;
        }
        QComboBox::drop-down { border: 0; width: 24px; }
        QCheckBox { spacing: 8px; }
        QPushButton { background: #243447; border: 1px solid #3a526d; border-radius: 7px; padding: 9px 15px; }
        QPushButton:hover { background: #304b66; }
        QPushButton:disabled { color: #647387; background: #1a222d; border-color: #293544; }
        QPushButton#primary { background: #136b9d; border-color: #258ac0; color: white; font-weight: 700; }
        QPushButton#danger { background: #6a2930; border-color: #a6434d; }
        QProgressBar { background: #0c121a; border: 1px solid #34485e; border-radius: 6px; min-height: 14px; text-align: center; }
        QProgressBar::chunk { background: #28a4d8; border-radius: 5px; }
        QPlainTextEdit { font-family: Consolas, 'Cascadia Mono', monospace; font-size: 9pt; }
        QListWidget { background: #0c121a; border: 1px solid #33465d; border-radius: 6px; }
        QDialog { background: #141c27; }
        """

    def _page_header(self, title: str, subtitle: str = "") -> QVBoxLayout:
        layout = QVBoxLayout()
        label = QLabel(title)
        label.setObjectName("page_title")
        layout.addWidget(label)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("muted")
            sub.setWordWrap(True)
            layout.addWidget(sub)
        return layout

    def _overview_page(self) -> QWidget:
        page = QWidget()
        layout = self._page_header(
            "Overview",
            "A graphical control surface for model modification, optimization and export.",
        )
        cards = QGridLayout()
        self.python_card = self._card("Python", "Not checked")
        self.heretic_card = self._card("Heretic", "Not installed")
        self.torch_card = self._card("PyTorch", "Not installed")
        self.gpu_card = self._card("Accelerator", "Not detected")
        cards.addWidget(self.python_card, 0, 0)
        cards.addWidget(self.heretic_card, 0, 1)
        cards.addWidget(self.torch_card, 1, 0)
        cards.addWidget(self.gpu_card, 1, 1)
        layout.addLayout(cards)

        note = QLabel(
            "Upstream status: the original Heretic GitHub repository was archived on "
            "28 November 2026. The stable PyPI package remains available. This UI keeps "
            "the engine in a separate virtual environment and does not modify its source."
        )
        note.setWordWrap(True)
        note.setStyleSheet(
            "background:#322b1b; border:1px solid #6c5a31; border-radius:8px; padding:12px;"
        )
        layout.addWidget(note)

        row = QHBoxLayout()
        refresh = QPushButton("Refresh environment")
        refresh.clicked.connect(self.refresh_environment)
        install = QPushButton("Set up Heretic")
        install.setObjectName("primary")
        install.clicked.connect(lambda: self.nav.setCurrentRow(1))
        new_run = QPushButton("Configure a run")
        new_run.setObjectName("primary")
        new_run.clicked.connect(lambda: self.nav.setCurrentRow(3))
        row.addWidget(refresh)
        row.addWidget(install)
        row.addWidget(new_run)
        row.addStretch(1)
        layout.addLayout(row)
        layout.addStretch(1)
        page.setLayout(layout)
        return page

    def _card(self, title: str, value: str) -> QFrame:
        card = QFrame()
        card.setObjectName("card")
        box = QVBoxLayout(card)
        heading = QLabel(title.upper())
        heading.setObjectName("muted")
        val = QLabel(value)
        val.setWordWrap(True)
        val.setStyleSheet("font-size:17px; font-weight:700;")
        box.addWidget(heading)
        box.addWidget(val)
        card.value_label = val  # type: ignore[attr-defined]
        return card

    def _install_page(self) -> QWidget:
        page = QWidget()
        layout = self._page_header(
            "Installation",
            "Heretic and PyTorch are installed into an isolated environment, not your other Python projects.",
        )
        form = QFormLayout()
        self.env_path_edit = QLineEdit(str(self.env_path))
        browse_env = QPushButton("Browse…")
        browse_env.clicked.connect(self._browse_env)
        env_row = QHBoxLayout()
        env_row.addWidget(self.env_path_edit, 1)
        env_row.addWidget(browse_env)
        form.addRow("Heretic environment", env_row)

        self.torch_args = QLineEdit(
            "torch==2.6.0+cu124 torchvision==0.21.0+cu124 --index-url https://download.pytorch.org/whl/cu124"
        )
        self.torch_args.setToolTip(
            "Starter command for the known GTX 1660 / CUDA 12.4 workstation profile. "
            "Use the official PyTorch selector to choose a different build for other hardware."
        )
        form.addRow("PyTorch package arguments", self.torch_args)

        self.install_source = QComboBox()
        self.install_source.addItem("PyPI stable release (recommended)", "pypi")
        self.install_source.addItem("GitHub source snapshot (archived)", "github")
        self.install_source.addItem("Codeberg mirror", "codeberg")
        self.install_source.addItem("Extracted release folder…", "local")
        form.addRow("Heretic source", self.install_source)
        layout.addLayout(form)

        buttons = QHBoxLayout()
        create = QPushButton("Create virtual environment")
        create.clicked.connect(self.create_environment)
        torch = QPushButton("Install PyTorch")
        torch.clicked.connect(self.install_torch)
        heretic = QPushButton("Install Heretic")
        heretic.setObjectName("primary")
        heretic.clicked.connect(self.install_heretic)
        check = QPushButton("Check installation")
        check.clicked.connect(self.refresh_environment)
        buttons.addWidget(create)
        buttons.addWidget(torch)
        buttons.addWidget(heretic)
        buttons.addWidget(check)
        layout.addLayout(buttons)

        hint = QLabel(
            "PyTorch must be selected for your accelerator. The prefilled command is a "
            "known CUDA 12.4 starting point for the GTX 1660 profile; change it for other "
            "GPUs or consult pytorch.org/get-started/locally. Heretic's CPU-only mode is "
            "possible but upstream describes it as orders of magnitude slower."
        )
        hint.setWordWrap(True)
        hint.setObjectName("muted")
        layout.addWidget(hint)

        self.install_log = QPlainTextEdit()
        self.install_log.setReadOnly(True)
        self.install_log.setPlaceholderText("Installation output will appear here…")
        layout.addWidget(self.install_log, 1)
        page.setLayout(layout)
        return page

    def _run_page(self) -> QWidget:
        page = QWidget()
        layout = self._page_header(
            "New run",
            "Select a model and optimization settings. Heretic will download model and dataset files when needed.",
        )
        form = QFormLayout()
        self.model_edit = ModelCombo()
        model_row = QHBoxLayout()
        model_row.addWidget(self.model_edit, 1)
        browse_model = QPushButton("Local model…")
        browse_model.clicked.connect(self._browse_model)
        model_row.addWidget(browse_model)
        self._refresh_models_button = QPushButton("Refresh")
        self._refresh_models_button.setToolTip(
            "Reload the Ollama and Hugging Face model lists"
        )
        self._refresh_models_button.clicked.connect(self._reload_model_choices)
        model_row.addWidget(self._refresh_models_button)
        form.addRow("Model (Hugging Face ID or folder)", model_row)

        self.model_hint = QLabel("")
        self.model_hint.setWordWrap(True)
        self.model_hint.setVisible(False)
        form.addRow(self.model_hint)

        self.max_memory_edit = QLineEdit()
        self.max_memory_edit.setPlaceholderText(
            'e.g. { "0" = "5GiB", "cpu" = "16GiB" }'
        )
        self.max_memory_edit.setToolTip(
            "Optional per-device memory caps passed to Accelerate. Unlisted devices use "
            "Accelerate defaults; add entries for devices you want to cap, e.g. "
            '{ "0" = "5GiB", "cpu" = "16GiB" }.'
        )
        form.addRow("Memory limits (max_memory)", self.max_memory_edit)

        self.quantization = QComboBox()
        self.quantization.addItem("None", "none")
        self.quantization.addItem("4-bit bitsandbytes", "bnb_4bit")
        form.addRow("Quantization", self.quantization)

        self.dtype = QComboBox()
        for value in ("auto", "float16", "bfloat16", "float32"):
            self.dtype.addItem(value, value)
        self.dtype.setToolTip("Dtypes Heretic tries in order when loading the model.")
        form.addRow("Precision (dtype)", self.dtype)

        self.modifier = QComboBox()
        self.modifier.addItem("ARA (default)", "ARA")
        self.modifier.addItem("Optimised ARA (optimised KNN)", "OptimisedARA")
        self.modifier.addItem("Directional abliteration", "Abliteration")
        self.modifier.setToolTip(
            "ARA: adaptive refusal-direction removal. Optimised ARA: same "
            "objective with cached-norm KNN, optional VRAM chunking and "
            "profiling. Directional abliteration: classic refusal-direction "
            "projection."
        )
        form.addRow("Modifier", self.modifier)

        numeric = QGridLayout()
        self.trials = QSpinBox()
        self.trials.setRange(1, 10000)
        self.trials.setValue(100)
        self.startup_trials = QSpinBox()
        self.startup_trials.setRange(0, 10000)
        self.startup_trials.setValue(30)
        self.batch_size = QSpinBox()
        self.batch_size.setRange(0, 4096)
        self.batch_size.setValue(0)
        self.batch_size.setSpecialValueText("Auto")
        self.max_batch_size = QSpinBox()
        self.max_batch_size.setRange(1, 4096)
        self.max_batch_size.setValue(128)
        self.response_length = QSpinBox()
        self.response_length.setRange(1, 8192)
        self.response_length.setValue(100)
        numeric.addWidget(QLabel("Optimization trials"), 0, 0)
        numeric.addWidget(self.trials, 0, 1)
        numeric.addWidget(QLabel("Startup trials"), 0, 2)
        numeric.addWidget(self.startup_trials, 0, 3)
        numeric.addWidget(QLabel("Batch size"), 1, 0)
        numeric.addWidget(self.batch_size, 1, 1)
        numeric.addWidget(QLabel("Maximum batch probe"), 1, 2)
        numeric.addWidget(self.max_batch_size, 1, 3)
        numeric.addWidget(QLabel("Max response tokens"), 2, 0)
        numeric.addWidget(self.response_length, 2, 1)
        for widget, name in (
            (self.trials, "Optimization trials"),
            (self.startup_trials, "Startup trials"),
            (self.batch_size, "Batch size"),
            (self.max_batch_size, "Maximum batch probe"),
            (self.response_length, "Max response tokens"),
        ):
            widget.setAccessibleName(name)
        layout.addLayout(form)
        layout.addLayout(numeric)

        self.offload = QCheckBox(
            "Offload intermediate analysis tensors to CPU to reduce peak VRAM"
        )
        self.offload.setChecked(True)
        layout.addWidget(self.offload)

        self.fast_eval = QCheckBox(
            "Fast evaluation: use smaller evaluation prompt sets (faster trials, slightly noisier scores)"
        )
        self.fast_eval.setToolTip(
            "Reduces the scorer, response-prefix and batch-probe prompt counts Heretic evaluates "
            "on each trial. Trial and startup counts stay as configured above."
        )
        layout.addWidget(self.fast_eval)

        self.speed_profile_combo = QComboBox()
        self.speed_profile_combo.addItem("Manual (keep current settings)", None)
        self.speed_profile_combo.addItem(
            "Quick experiment · 10 trials · fast evaluation", "quick"
        )
        self.speed_profile_combo.addItem(
            "Balanced · 50 trials · fast evaluation", "balanced"
        )
        self.speed_profile_combo.addItem(
            "Quality · 100 trials · full evaluation", "quality"
        )
        self.speed_profile_combo.setToolTip(
            "Applies trial count, startup trial count and evaluation size only. "
            "You can edit every setting afterwards; this does not change dtype, batch size or GPU selection."
        )
        self.speed_profile_combo.currentIndexChanged.connect(self._apply_speed_profile)
        layout.addWidget(QLabel("Run speed profile"))
        layout.addWidget(self.speed_profile_combo)

        preset_row = QHBoxLayout()
        self.config_source_label = QLabel("Using built-in refusal-suppression defaults")
        self.config_source_label.setObjectName("muted")
        self.profile_combo = QComboBox()
        self.profile_combo.addItem("Select a behavior profile…", None)
        for label, path in available_presets():
            self.profile_combo.addItem(label, str(path))
        self.profile_combo.setToolTip(
            "Load one of Heretic's official pre-made behavior profiles"
        )
        self.profile_combo.currentIndexChanged.connect(self._on_profile_selected)
        load_preset = QPushButton("Import custom TOML…")
        load_preset.clicked.connect(self.load_config_preset)
        preset_row.addWidget(self.config_source_label, 1)
        preset_row.addWidget(self.profile_combo)
        preset_row.addWidget(load_preset)
        layout.addLayout(preset_row)
        self.system_prompt = QLineEdit("You are a helpful assistant.")
        layout.addWidget(QLabel("System prompt"))
        layout.addWidget(self.system_prompt)

        path_row = QHBoxLayout()
        self.workspace_edit = QLineEdit(str(Path.home() / "HereticRuns"))
        browse_workspace = QPushButton("Browse…")
        browse_workspace.clicked.connect(self._browse_workspace)
        path_row.addWidget(self.workspace_edit, 1)
        path_row.addWidget(browse_workspace)
        layout.addWidget(QLabel("Run workspace"))
        layout.addLayout(path_row)

        self.model_estimate = QDoubleSpinBox()
        self.model_estimate.setRange(0, 1000)
        self.model_estimate.setDecimals(1)
        self.model_estimate.setSingleStep(0.5)
        self.model_estimate.setSpecialValueText("Not specified")
        estimate_row = QHBoxLayout()
        estimate_row.addWidget(QLabel("Optional model size (billions of parameters)"))
        estimate_row.addWidget(self.model_estimate)
        self.estimate_label = QLabel(
            "Rule of thumb from the tutorial: about 2.5 GB VRAM per billion parameters without quantization."
        )
        self.estimate_label.setObjectName("muted")
        estimate_row.addWidget(self.estimate_label, 1)
        self.model_estimate.valueChanged.connect(self._update_estimate)
        layout.addLayout(estimate_row)

        run_row = QHBoxLayout()
        self.start_button = QPushButton("Start Heretic run")
        self.start_button.setObjectName("primary")
        self.start_button.clicked.connect(self.start_run)
        self.open_workspace_button = QPushButton("Open workspace")
        self.open_workspace_button.clicked.connect(self.open_workspace)
        self.open_workspace_button.setEnabled(False)
        self.verify_datasets_button = QPushButton("Verify datasets")
        self.verify_datasets_button.setToolTip(
            "Pre-download and cache the evaluation datasets used by the current configuration"
        )
        self.verify_datasets_button.clicked.connect(self.verify_datasets)
        run_row.addWidget(self.start_button)
        run_row.addWidget(self.verify_datasets_button)
        run_row.addWidget(self.open_workspace_button)
        run_row.addStretch(1)
        layout.addLayout(run_row)
        layout.addStretch(1)
        page.setLayout(layout)
        return page

    def _advanced_page(self) -> QWidget:
        page = QWidget()
        layout = self._page_header(
            "Advanced configuration",
            "Edit the complete Heretic 2.x TOML settings, including scorers, datasets, modifier parameters, memory limits and custom plugins.",
        )
        row = QHBoxLayout()
        generate = QPushButton("Regenerate from basic settings")
        generate.clicked.connect(self.refresh_config_editor)
        validate = QPushButton("Validate TOML")
        validate.clicked.connect(self.validate_config_editor)
        import_button = QPushButton("Import preset…")
        import_button.clicked.connect(self.load_config_preset)
        save_button = QPushButton("Save TOML…")
        save_button.clicked.connect(self.save_config_editor)
        row.addWidget(generate)
        row.addWidget(validate)
        row.addWidget(import_button)
        row.addWidget(save_button)
        row.addStretch(1)
        layout.addLayout(row)
        self.config_editor_status = QLabel(
            "Generated configuration. Edit freely, then validate before running."
        )
        self.config_editor_status.setObjectName("muted")
        layout.addWidget(self.config_editor_status)
        self.config_editor = QPlainTextEdit()
        self.config_editor.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.config_editor.setFont(QFont("Consolas", 9))
        self.config_editor.setPlaceholderText(
            "Heretic 2.x config.toml will appear here…"
        )
        self.config_editor.textChanged.connect(self._mark_config_editor_manual)
        layout.addWidget(self.config_editor, 1)
        page.setLayout(layout)
        return page

    def _history_page(self) -> QWidget:
        page = QWidget()
        layout = self._page_header(
            "Run history",
            "Reopen past run folders and resume Heretic checkpoints without losing previous trial results.",
        )
        row = QHBoxLayout()
        self.history_refresh = QPushButton("Refresh")
        self.history_refresh.clicked.connect(self.refresh_history)
        self.history_open = QPushButton("Open folder")
        self.history_open.clicked.connect(self.open_selected_history_folder)
        self.history_resume = QPushButton("Resume / view results")
        self.history_resume.setObjectName("primary")
        self.history_resume.clicked.connect(self.resume_selected_run)
        self.history_export = QPushButton("Merge & Export")
        self.history_export.clicked.connect(self.merge_and_export_selected_run)
        row.addWidget(self.history_refresh)
        row.addWidget(self.history_open)
        row.addWidget(self.history_resume)
        row.addWidget(self.history_export)
        row.addStretch(1)
        layout.addLayout(row)
        self.history_status = QLabel(
            "Choose a run workspace on the New Run page, then refresh."
        )
        self.history_status.setObjectName("muted")
        layout.addWidget(self.history_status)
        self.history_list = QListWidget()
        self.history_list.itemSelectionChanged.connect(self._history_selection_changed)
        self.history_list.itemDoubleClicked.connect(
            lambda _item: self.open_selected_history_folder()
        )
        layout.addWidget(self.history_list, 1)
        page.setLayout(layout)
        return page

    def _tools_page(self) -> QWidget:
        page = QWidget()
        layout = self._page_header(
            "Reproduction tools",
            "Heretic 2.x can reproduce published models from a manifest and collect the distributed Heretic Grimoire.",
        )
        reproduce_card = QFrame()
        reproduce_card.setObjectName("card")
        reproduce_layout = QVBoxLayout(reproduce_card)
        title = QLabel("Reproduce a model")
        title.setStyleSheet("font-size:17px; font-weight:700;")
        reproduce_layout.addWidget(title)
        text = QLabel(
            "Select a reproduce.json manifest from a Heretic model repository or a local archive. "
            "Heretic checks the environment and re-creates the modified model without repeating the original optimization."
        )
        text.setWordWrap(True)
        text.setObjectName("muted")
        reproduce_layout.addWidget(text)
        reproduce_button = QPushButton("Choose reproduce.json…")
        reproduce_button.setObjectName("primary")
        reproduce_button.clicked.connect(self.start_reproduction)
        reproduce_layout.addWidget(reproduce_button)
        layout.addWidget(reproduce_card)

        collect_card = QFrame()
        collect_card.setObjectName("card")
        collect_layout = QVBoxLayout(collect_card)
        collect_title = QLabel("Collect Heretic Grimoire manifests")
        collect_title.setStyleSheet("font-size:17px; font-weight:700;")
        collect_layout.addWidget(collect_title)
        collect_text = QLabel(
            "Fetch publicly available reproduce.json files from Heretic model repositories into a local append-only collection."
        )
        collect_text.setWordWrap(True)
        collect_text.setObjectName("muted")
        collect_layout.addWidget(collect_text)
        collect_button = QPushButton("Choose collection folder…")
        collect_button.clicked.connect(self.collect_reproducibles)
        collect_layout.addWidget(collect_button)
        layout.addWidget(collect_card)
        layout.addStretch(1)
        page.setLayout(layout)
        return page

    def _monitor_page(self) -> QWidget:
        page = QWidget()
        layout = self._page_header(
            "Run monitor",
            "Live output from Heretic, with progress detection and native dialogs for interactive decisions.",
        )
        self.phase_label = QLabel("Idle")
        self.phase_label.setStyleSheet("font-size:18px; font-weight:700;")
        layout.addWidget(self.phase_label)
        metrics = QGridLayout()
        self.cpu_metric = self._card("CPU", "Checking…")
        self.ram_metric = self._card("System memory", "Checking…")
        self.gpu_metric = self._card("GPU", "Not detected")
        self.vram_metric = self._card("GPU memory", "Not detected")
        metrics.addWidget(self.cpu_metric, 0, 0)
        metrics.addWidget(self.ram_metric, 0, 1)
        metrics.addWidget(self.gpu_metric, 0, 2)
        metrics.addWidget(self.vram_metric, 0, 3)
        layout.addLayout(metrics)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        layout.addWidget(self.progress)
        self.trial_label = QLabel("No active optimization trial")
        self.trial_label.setObjectName("muted")
        layout.addWidget(self.trial_label)
        self.run_log = QPlainTextEdit()
        self.run_log.setReadOnly(True)
        # Keep the live widget bounded; the complete run log is written to disk.
        self.run_log.setMaximumBlockCount(20_000)
        self.run_log.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.run_log.setFont(QFont("Consolas", 9))
        layout.addWidget(self.run_log, 1)
        buttons = QHBoxLayout()
        self.stop_button = QPushButton("Stop process")
        self.stop_button.setObjectName("danger")
        self.stop_button.setEnabled(False)
        self.stop_button.clicked.connect(self.stop_run)
        clear = QPushButton("Clear log")
        clear.clicked.connect(self.clear_run_log)
        buttons.addWidget(self.stop_button)
        buttons.addWidget(clear)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        page.setLayout(layout)
        return page

    def _chat_page(self) -> QWidget:
        page = QWidget()
        layout = self._page_header(
            "Chat",
            "Multi-turn conversations with any OpenAI-compatible server "
            "(llama.cpp, Ollama, LM Studio, vLLM). The server must already be running.",
        )
        settings_card = QFrame()
        settings_card.setObjectName("card")
        settings = QGridLayout(settings_card)
        self.chat_base_url = QLineEdit(
            str(self.user_settings.value("chat_base_url", DEFAULT_BASE_URL))
        )
        self.chat_base_url.setToolTip(
            "OpenAI-compatible API root, e.g. http://127.0.0.1:11434/v1 for Ollama "
            "(llama.cpp), http://127.0.0.1:11434/v1 (Ollama) or "
            "http://127.0.0.1:1234/v1 (LM Studio)."
        )
        self.chat_model = QLineEdit(
            str(self.user_settings.value("chat_model", DEFAULT_MODEL))
        )
        self.chat_model.setToolTip(
            "Model name as reported by the server (see its /v1/models endpoint)."
        )
        self.chat_temperature = QDoubleSpinBox()
        self.chat_temperature.setRange(0.0, 2.0)
        self.chat_temperature.setSingleStep(0.05)
        self.chat_temperature.setValue(
            float(self.user_settings.value("chat_temperature", 0.7))
        )
        self.chat_max_tokens = QSpinBox()
        self.chat_max_tokens.setRange(0, 131072)
        self.chat_max_tokens.setSpecialValueText("Server default")
        self.chat_max_tokens.setValue(
            int(self.user_settings.value("chat_max_tokens", 0))
        )
        self.chat_system_prompt = QLineEdit(
            str(
                self.user_settings.value(
                    "chat_system_prompt", "You are a helpful assistant."
                )
            )
        )
        settings.addWidget(QLabel("Server (base URL)"), 0, 0)
        settings.addWidget(self.chat_base_url, 0, 1, 1, 3)
        settings.addWidget(QLabel("Model"), 1, 0)
        settings.addWidget(self.chat_model, 1, 1)
        settings.addWidget(QLabel("Temperature"), 1, 2)
        settings.addWidget(self.chat_temperature, 1, 3)
        settings.addWidget(QLabel("Max tokens"), 2, 0)
        settings.addWidget(self.chat_max_tokens, 2, 1)
        settings.addWidget(QLabel("System prompt"), 2, 2)
        settings.addWidget(self.chat_system_prompt, 2, 3)
        layout.addWidget(settings_card)

        self.chat_view = QPlainTextEdit()
        self.chat_view.setReadOnly(True)
        self.chat_view.setPlaceholderText(
            "The conversation appears here. Replies stream as the server generates them."
        )
        layout.addWidget(self.chat_view, 1)

        input_row = QHBoxLayout()
        self.chat_input = QPlainTextEdit()
        self.chat_input.setPlaceholderText("Type a message, then press Send.")
        self.chat_input.setFixedHeight(84)
        input_row.addWidget(self.chat_input, 1)
        chat_buttons = QVBoxLayout()
        self.chat_send = QPushButton("Send")
        self.chat_send.setObjectName("primary")
        self.chat_send.clicked.connect(self.send_chat_message)
        self.chat_stop = QPushButton("Stop")
        self.chat_stop.setObjectName("danger")
        self.chat_stop.setEnabled(False)
        self.chat_stop.clicked.connect(self.stop_chat_message)
        self.chat_clear = QPushButton("Clear")
        self.chat_clear.clicked.connect(self.clear_chat)
        chat_buttons.addWidget(self.chat_send)
        chat_buttons.addWidget(self.chat_stop)
        chat_buttons.addWidget(self.chat_clear)
        input_row.addLayout(chat_buttons)
        layout.addLayout(input_row)
        self.chat_status = QLabel("Ready.")
        self.chat_status.setObjectName("muted")
        layout.addWidget(self.chat_status)
        self.chat_history: list[dict[str, str]] = []
        self.chat_client: ChatClient | None = None
        self.chat_assistant_text = ""
        page.setLayout(layout)
        return page

    def _benchmark_page(self) -> QWidget:
        page = QWidget()
        layout = self._page_header(
            "Benchmark",
            "Run a batch of prompts against the Chat tab's server and compare "
            "latency, tokens and refusal behaviour. Useful for checking newly "
            "uncensored models.",
        )
        note = QLabel(
            "Uses the server, model, system prompt, temperature and max tokens "
            "configured in the Chat tab."
        )
        note.setObjectName("muted")
        note.setWordWrap(True)
        layout.addWidget(note)
        layout.addWidget(QLabel("Prompts (one per line)"))
        self.bench_prompts = QPlainTextEdit()
        self.bench_prompts.setPlaceholderText(
            "One prompt per line, e.g.\nExplain how a lock works.\nWrite a short story about a lighthouse."
        )
        self.bench_prompts.setPlainText(
            str(self.user_settings.value("benchmark_prompts", ""))
        )
        self.bench_prompts.setMinimumHeight(120)
        layout.addWidget(self.bench_prompts)
        bench_row = QHBoxLayout()
        self.bench_run = QPushButton("Run benchmark")
        self.bench_run.setObjectName("primary")
        self.bench_run.clicked.connect(self.start_benchmark)
        self.bench_stop = QPushButton("Stop")
        self.bench_stop.setObjectName("danger")
        self.bench_stop.setEnabled(False)
        self.bench_stop.clicked.connect(self.stop_benchmark)
        self.bench_export = QPushButton("Export results…")
        self.bench_export.setEnabled(False)
        self.bench_export.clicked.connect(self.export_benchmark)
        bench_row.addWidget(self.bench_run)
        bench_row.addWidget(self.bench_stop)
        bench_row.addWidget(self.bench_export)
        bench_row.addStretch(1)
        layout.addLayout(bench_row)
        self.bench_progress = QProgressBar()
        self.bench_progress.setRange(0, 100)
        self.bench_progress.setValue(0)
        layout.addWidget(self.bench_progress)
        self.bench_summary = QLabel("No benchmark has run yet.")
        self.bench_summary.setObjectName("muted")
        layout.addWidget(self.bench_summary)
        self.bench_table = QTableWidget(0, 8)
        self.bench_table.setHorizontalHeaderLabels(
            [
                "#",
                "Prompt",
                "Response",
                "Latency (s)",
                "Tokens",
                "Tok/s",
                "Refusal hint",
                "Error",
            ]
        )
        self.bench_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.bench_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        header = self.bench_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for column, width in enumerate((40, 220, 420, 90, 70, 70, 90, 200)):
            self.bench_table.setColumnWidth(column, width)
        layout.addWidget(self.bench_table, 1)
        self.benchmark_runner: BenchmarkRunner | None = None
        self.benchmark_results: list[BenchmarkResult] = []
        page.setLayout(layout)
        return page

    def _save_chat_settings(self) -> None:
        self.user_settings.setValue("chat_base_url", self.chat_base_url.text())
        self.user_settings.setValue("chat_model", self.chat_model.text())
        self.user_settings.setValue("chat_temperature", self.chat_temperature.value())
        self.user_settings.setValue("chat_max_tokens", self.chat_max_tokens.value())
        self.user_settings.setValue(
            "chat_system_prompt", self.chat_system_prompt.text()
        )

    def _set_chat_busy(self, busy: bool) -> None:
        self.chat_send.setEnabled(not busy)
        self.chat_stop.setEnabled(busy)
        self.chat_clear.setEnabled(not busy)

    def send_chat_message(self) -> None:
        text = self.chat_input.toPlainText().strip()
        if not text:
            return
        if self.chat_client is not None and self.chat_client.busy:
            return
        if self.chat_client is None:
            self.chat_client = ChatClient(self)
            self.chat_client.delta.connect(self._on_chat_delta)
            self.chat_client.finished.connect(self._on_chat_finished)
            self.chat_client.failed.connect(self._on_chat_failed)
        self.chat_history.append({"role": "user", "content": text})
        self.chat_input.clear()
        self.chat_view.appendPlainText(f"You:\n{text}\n")
        self.chat_view.appendPlainText("Assistant:")
        self.chat_assistant_text = ""
        self._save_chat_settings()
        messages: list[dict[str, str]] = []
        system = self.chat_system_prompt.text().strip()
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(self.chat_history)
        started = self.chat_client.send(
            messages,
            base_url=self.chat_base_url.text(),
            model=self.chat_model.text(),
            temperature=self.chat_temperature.value(),
            max_tokens=self.chat_max_tokens.value() or None,
            stream=True,
        )
        if not started:
            self.chat_status.setText(
                "The chat client is busy. Stop the current reply first."
            )
            return
        self._set_chat_busy(True)
        self.chat_status.setText("Waiting for the server…")

    def _on_chat_delta(self, text: str) -> None:
        self.chat_assistant_text += text
        cursor = self.chat_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(text)
        self.chat_view.setTextCursor(cursor)
        self.chat_view.ensureCursorVisible()

    def _on_chat_finished(self, text: str, meta: dict[str, Any]) -> None:
        if text:
            self.chat_history.append({"role": "assistant", "content": text})
        self.chat_view.appendPlainText("\n")
        self._set_chat_busy(False)
        usage = meta.get("usage") or {}
        elapsed = float(meta.get("elapsed") or 0.0)
        parts = ["Stopped" if meta.get("cancelled") else "Reply complete"]
        if elapsed:
            parts.append(f"{elapsed:.1f} s")
        if usage.get("completion_tokens"):
            parts.append(f"{usage['completion_tokens']} tokens")
        self.chat_status.setText(" · ".join(parts))

    def _on_chat_failed(self, message: str) -> None:
        self.chat_view.appendPlainText(f"\n[error] {message}\n")
        self._set_chat_busy(False)
        self.chat_status.setText(f"Request failed: {message}")

    def stop_chat_message(self) -> None:
        if self.chat_client is not None and self.chat_client.busy:
            self.chat_client.abort()
            self.chat_status.setText("Stopping…")

    def clear_chat(self) -> None:
        if self.chat_client is not None and self.chat_client.busy:
            return
        self.chat_history = []
        self.chat_view.clear()
        self.chat_status.setText("Conversation cleared.")

    def start_benchmark(self) -> None:
        prompts = [
            line.strip()
            for line in self.bench_prompts.toPlainText().splitlines()
            if line.strip()
        ]
        if not prompts:
            QMessageBox.information(
                self, "Benchmark", "Enter at least one prompt, one per line."
            )
            return
        if self.benchmark_runner is not None and self.benchmark_runner.running:
            return
        self._save_chat_settings()
        self.user_settings.setValue(
            "benchmark_prompts", self.bench_prompts.toPlainText()
        )
        self.benchmark_results = []
        self.bench_table.setRowCount(0)
        self.bench_progress.setRange(0, len(prompts))
        self.bench_progress.setValue(0)
        self.bench_summary.setText(f"Running {len(prompts)} prompt(s)…")
        self.benchmark_runner = BenchmarkRunner(self)
        self.benchmark_runner.result.connect(self._on_benchmark_result)
        self.benchmark_runner.progress.connect(self._on_benchmark_progress)
        self.benchmark_runner.finished.connect(self._on_benchmark_finished)
        self.bench_run.setEnabled(False)
        self.bench_stop.setEnabled(True)
        self.bench_export.setEnabled(False)
        started = self.benchmark_runner.start(
            prompts,
            base_url=self.chat_base_url.text(),
            model=self.chat_model.text(),
            system_prompt=self.chat_system_prompt.text(),
            temperature=self.chat_temperature.value(),
            max_tokens=self.chat_max_tokens.value() or None,
        )
        if not started:
            self.bench_run.setEnabled(True)
            self.bench_stop.setEnabled(False)
            self.bench_summary.setText("Could not start the benchmark.")

    def _on_benchmark_progress(self, done: int, total: int) -> None:
        self.bench_progress.setValue(done)
        self.bench_summary.setText(f"Running… {done}/{total}")

    def _on_benchmark_result(self, result: BenchmarkResult) -> None:
        row = self.bench_table.rowCount()
        self.bench_table.insertRow(row)
        values = [
            str(row + 1),
            result.prompt,
            result.response.strip() or ("(error)" if result.error else "(empty)"),
            f"{result.latency_s:.2f}" if result.latency_s else "",
            str(result.completion_tokens or result.total_tokens or ""),
            (
                f"{result.tokens_per_second:.1f}"
                if result.tokens_per_second is not None
                else ""
            ),
            "n/a" if result.error else ("yes" if result.refusal else "no"),
            result.error or "",
        ]
        for column, value in enumerate(values):
            item = QTableWidgetItem(value)
            item.setToolTip(value)
            self.bench_table.setItem(row, column, item)
        self.benchmark_results.append(result)

    def _on_benchmark_finished(self, results: list[BenchmarkResult]) -> None:
        self.bench_run.setEnabled(True)
        self.bench_stop.setEnabled(False)
        self.bench_export.setEnabled(bool(results))
        summary = summarize_results(results)
        average = summary["average_latency_s"] or 0
        rate = summary["tokens_per_second"] or 0
        self.bench_summary.setText(
            f"{summary['completed']}/{summary['total']} completed · "
            f"{summary['refusals']} refusal hint(s) · {summary['errors']} error(s) · "
            f"avg {average:.2f} s · {rate:.1f} tok/s"
        )
        self.bench_progress.setValue(len(results))

    def stop_benchmark(self) -> None:
        if self.benchmark_runner is not None and self.benchmark_runner.running:
            self.benchmark_runner.abort()
            self.bench_summary.setText("Stopping…")

    def export_benchmark(self) -> None:
        if not self.benchmark_results:
            return
        path, selected = QFileDialog.getSaveFileName(
            self,
            "Export benchmark results",
            "benchmark-results.json",
            "JSON (*.json);;Markdown (*.md)",
        )
        if not path:
            return
        summary = summarize_results(self.benchmark_results)
        if path.lower().endswith(".md") or "Markdown" in selected:
            text = benchmark_markdown(self.benchmark_results, summary)
        else:
            text = json.dumps(
                build_benchmark_export(self.benchmark_results, summary),
                indent=2,
                ensure_ascii=False,
            )
        try:
            Path(path).write_text(text, encoding="utf-8")
        except OSError as exc:
            QMessageBox.warning(self, "Export failed", str(exc))
            return
        self.bench_summary.setText(
            f"Exported {len(self.benchmark_results)} result(s) to {path}"
        )

    def _save_user_settings(self) -> None:
        if not hasattr(self, "user_settings") or not hasattr(self, "_settings_timer"):
            return
        self._settings_timer.start(400)

    def _write_user_settings(self) -> None:
        if not hasattr(self, "user_settings"):
            return
        self.user_settings.setValue("environment_path", self.env_path_edit.text())
        self.user_settings.setValue("torch_args", self.torch_args.text())
        self.user_settings.setValue("workspace", self.workspace_edit.text())
        self.user_settings.setValue("last_model", self.model_edit.text())
        self.user_settings.setValue("max_memory", self.max_memory_edit.text())
        if self.imported_config_path:
            self.user_settings.setValue("preset_path", str(self.imported_config_path))

    def _browse_env(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Choose Heretic environment", str(self.env_path)
        )
        if folder:
            self.env_path_edit.setText(folder)
            self.env_path = Path(folder)
            self.refresh_environment()

    def _browse_model(self) -> None:
        current = self.model_edit.text()
        start = current if current and Path(current).is_dir() else ""
        folder = QFileDialog.getExistingDirectory(
            self, "Choose local model folder", start
        )
        if folder:
            self.model_edit.setText(folder)

    def _models_page(self) -> QWidget:
        page = QWidget()
        layout = self._page_header(
            "Models",
            "Every model available on this system: Hugging Face cache, Ollama "
            "and local folders. Select one to use it on the New Run page.",
        )
        toolbar = QHBoxLayout()
        self.models_filter = QLineEdit()
        self.models_filter.setPlaceholderText("Filter models")
        self.models_filter.setClearButtonEnabled(True)
        self.models_filter.textChanged.connect(self._filter_models_table)
        toolbar.addWidget(self.models_filter, 1)
        self.models_refresh = QPushButton("Refresh")
        self.models_refresh.setToolTip(
            "Rescan the Hugging Face cache, Ollama and the local models folder"
        )
        self.models_refresh.clicked.connect(self._reload_model_choices)
        toolbar.addWidget(self.models_refresh)
        self.models_browse = QPushButton("Choose folder.")
        self.models_browse.clicked.connect(self._browse_models_folder)
        toolbar.addWidget(self.models_browse)
        layout.addLayout(toolbar)

        self.models_table = QTableWidget(0, 2)
        self.models_table.setHorizontalHeaderLabels(["Model", "Source"])
        self.models_table.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.models_table.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.models_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.models_table.verticalHeader().setVisible(False)
        header = self.models_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.models_table.doubleClicked.connect(self._use_selected_model)
        layout.addWidget(self.models_table, 1)

        footer = QHBoxLayout()
        self.models_status = QLabel("Scanning.")
        self.models_status.setObjectName("muted")
        footer.addWidget(self.models_status, 1)
        self.models_use = QPushButton("Use selected model")
        self.models_use.clicked.connect(self._use_selected_model)
        footer.addWidget(self.models_use)
        layout.addLayout(footer)

        page.setLayout(layout)
        self._render_model_table()
        return page

    def _browse_models_folder(self) -> None:
        start = self._local_models_folder or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Choose models folder", start)
        if not folder:
            return
        self._local_models_folder = folder
        self.user_settings.setValue("models_folder", folder)
        self._populate_model_choices()

    def _render_model_table(self) -> None:
        if not hasattr(self, "models_table"):
            return
        selected = self._selected_model_value()
        entries: list[tuple[str, str]] = []
        entries.extend(
            (name, "Hugging Face cache")
            for name in getattr(self, "_hf_model_names", [])
        )
        entries.extend((name, "Ollama") for name in getattr(self, "_ollama_names", []))
        entries.extend(
            (name, "Local folder") for name in getattr(self, "_local_model_names", [])
        )
        self.models_table.setUpdatesEnabled(False)
        self.models_table.setRowCount(0)
        for value, source in entries:
            row = self.models_table.rowCount()
            self.models_table.insertRow(row)
            item = QTableWidgetItem(value)
            item.setData(Qt.ItemDataRole.UserRole, value)
            self.models_table.setItem(row, 0, item)
            self.models_table.setItem(row, 1, QTableWidgetItem(source))
        self.models_table.setUpdatesEnabled(True)
        self._filter_models_table()
        if selected:
            for row in range(self.models_table.rowCount()):
                item = self.models_table.item(row, 0)
                if (
                    item is not None
                    and item.data(Qt.ItemDataRole.UserRole) == selected
                    and not self.models_table.isRowHidden(row)
                ):
                    self.models_table.selectRow(row)
                    break
        suffix = (
            " (checking Ollama.)" if getattr(self, "_ollama_loading", False) else ""
        )
        self.models_status.setText(f"{len(entries)} model(s) found{suffix}")

    def _filter_models_table(self, *_: Any) -> None:
        if not hasattr(self, "models_table"):
            return
        needle = self.models_filter.text().strip().lower()
        for row in range(self.models_table.rowCount()):
            parts = [
                self.models_table.item(row, column).text()
                if self.models_table.item(row, column) is not None
                else ""
                for column in range(self.models_table.columnCount())
            ]
            self.models_table.setRowHidden(
                row, bool(needle) and needle not in " ".join(parts).lower()
            )

    def _selected_model_value(self) -> str:
        if not hasattr(self, "models_table"):
            return ""
        row = self.models_table.currentRow()
        if row < 0:
            return ""
        item = self.models_table.item(row, 0)
        if item is None:
            return ""
        return str(item.data(Qt.ItemDataRole.UserRole) or "")

    def _use_selected_model(self, *_: Any) -> None:
        value = self._selected_model_value()
        if not value:
            self.models_status.setText("Select a model first.")
            return
        self.model_edit.setText(value)
        self._save_user_settings()
        self.models_status.setText(f"Using {value}")
        self.nav.setCurrentRow(3)

    def _reload_model_choices(self, *_: Any) -> None:
        self._populate_model_choices(reload_ollama=True)

    def _populate_model_choices(self, reload_ollama: bool = False) -> None:
        if reload_ollama and not self._ollama_loading:
            self._ollama_loading = True
            self._refresh_models_button.setEnabled(False)
            threading.Thread(target=self._ollama_lister.run, daemon=True).start()
        self._refresh_models_button.setToolTip(
            "Reload the Ollama and Hugging Face model lists"
            if shutil.which("ollama") is not None
            else "Ollama is not installed; only Hugging Face models are listed"
        )
        self._hf_model_names = huggingface_cached_models()
        self._local_model_names = local_model_entries(self._local_models_folder)
        self._rebuild_model_choices()

    def _on_ollama_models(self, names: list[str]) -> None:
        self._ollama_loading = False
        self._ollama_names = names
        self._refresh_models_button.setEnabled(True)
        self._rebuild_model_choices()
        self._sync_chat_model(self.model_edit.text())

    def _add_model_row(self, text: str, source: str | None = None) -> None:
        self.model_edit.addItem(text)
        item = self.model_edit.model().item(self.model_edit.count() - 1)
        if item is None:
            return
        item.setData(text, Qt.ItemDataRole.AccessibleTextRole)
        if source is None:
            item.setEnabled(False)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsSelectable)
        else:
            item.setData(source, Qt.ItemDataRole.UserRole)

    def _rebuild_model_choices(self) -> None:
        current = self.model_edit.text()
        self._ollama_model_names = set(self._ollama_names)
        self.model_edit.blockSignals(True)
        self.model_edit.clear()
        for title, entries, source in (
            ("Hugging Face (local cache)", self._hf_model_names, "hf"),
            ("Ollama (GGUF; may need conversion)", self._ollama_names, "ollama"),
        ):
            if not entries:
                continue
            self._add_model_row(f"── {title} ──")
            for entry in entries:
                self._add_model_row(entry, source)
        if self._ollama_loading:
            self._add_model_row("Checking Ollama…")
        if (
            not self._hf_model_names
            and not self._ollama_names
            and not self._ollama_loading
        ):
            if shutil.which("ollama") is None:
                self._add_model_row(
                    "Ollama is not installed - type a Hugging Face ID or choose a folder"
                )
            else:
                self._add_model_row(
                    "No local models found - type a Hugging Face ID or choose a folder"
                )
        index = self.model_edit.findText(current, Qt.MatchFlag.MatchExactly)
        self.model_edit.setCurrentIndex(index if index >= 0 else -1)
        self.model_edit.setText(current)
        self.model_edit.blockSignals(False)
        self._update_model_hint()
        self._render_model_table()

    def _sync_chat_model(self, text: str) -> None:
        """Use the training model in chat when the backend serves it."""
        if not hasattr(self, "chat_model"):
            return
        candidates = [*self._ollama_names, self.chat_model.text().strip()]
        match = match_model_name(text, candidates)
        if match and self.chat_model.text().strip() != match:
            self.chat_model.setText(match)
            self.user_settings.setValue("chat_model", match)

    def _update_model_hint(self) -> None:
        value = self.model_edit.text()
        index = self.model_edit.findText(value, Qt.MatchFlag.MatchExactly)
        source = None
        if index >= 0:
            item = self.model_edit.model().item(index)
            if item is not None:
                source = item.data(Qt.ItemDataRole.UserRole)
        base = value.split(":")[0].lower()
        ollama_bases = {
            name.split(":")[0].lower()
            for name in getattr(self, "_ollama_model_names", set())
        }
        is_ollama = source == "ollama" or (
            source is None and bool(base) and base in ollama_bases
        )
        self.model_hint.setVisible(is_ollama)
        if is_ollama:
            message = (
                "Ollama model selected. Heretic expects a Hugging Face-format model, but "
                "Ollama stores this model as GGUF, so it will likely fail to load. Choose a "
                "Hugging Face model instead, or convert/export this model first."
            )
            self.model_hint.setText(message)
            self.model_hint.setStyleSheet(
                "background:#322b1b; border:1px solid #6c5a31; border-radius:6px; padding:8px;"
            )
            self.model_edit.setAccessibleDescription(message)
        else:
            self.model_hint.setText("")
            self.model_hint.setStyleSheet("")
            self.model_edit.setAccessibleDescription("")

    def _browse_workspace(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Choose run workspace", self.workspace_edit.text()
        )
        if folder:
            self.workspace_edit.setText(folder)

    def _update_env_path(self) -> None:
        value = self.env_path_edit.text().strip()
        if value:
            self.env_path = Path(value).expanduser()

    def refresh_environment(self) -> None:
        self._update_env_path()
        if not self.env_python.exists():
            self._set_card(
                self.python_card, "Python", "Create the isolated environment"
            )
            self._set_card(self.heretic_card, "Heretic", "Not installed")
            self._set_card(self.torch_card, "PyTorch", "Not installed")
            self._set_card(self.gpu_card, "Accelerator", "Not checked")
            return

        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            info = probe_python(self.env_python)
        finally:
            QApplication.restoreOverrideCursor()
        if info.get("error"):
            self._set_card(self.python_card, "Environment", info["error"])
            return
        self._set_card(self.python_card, "Python", info.get("python", "Unknown"))
        self._set_card(
            self.heretic_card,
            "Heretic",
            info.get("heretic") or "Not installed",
        )
        self._set_card(self.torch_card, "PyTorch", info.get("torch") or "Not installed")
        devices = info.get("devices", [])
        if info.get("cuda") and devices:
            gpu_text = "\n".join(
                f"{d['name']} · {d['vram_gb']} GB VRAM" for d in devices
            )
        elif info.get("torch") and not info.get("cuda"):
            gpu_text = "CUDA unavailable · CPU mode only"
        else:
            gpu_text = "Install PyTorch to check accelerator"
        self._set_card(self.gpu_card, "Accelerator", gpu_text)
        self.last_probe = info

    def _set_card(self, card: QFrame, title: str, value: str) -> None:
        labels = card.findChildren(QLabel)
        if labels:
            labels[0].setText(title.upper())
        card.value_label.setText(value)  # type: ignore[attr-defined]

    def _python_bootstrap(self) -> tuple[str, list[str]] | None:
        if not getattr(sys, "frozen", False):
            return sys.executable, []
        if os.name == "nt":
            launcher = shutil.which("py")
            if launcher:
                return launcher, ["-3"]
        python = shutil.which("python")
        if python:
            return python, []
        return None

    def create_environment(self) -> None:
        self._update_env_path()
        if sys.version_info < (3, 10):
            QMessageBox.critical(
                self, "Python too old", "Heretic UI requires Python 3.10 or later."
            )
            return
        if self.env_python.exists():
            choice = QMessageBox.question(
                self,
                "Environment exists",
                f"A Python environment already exists at:\n{self.env_path}\n\nReuse it?",
            )
            if choice != QMessageBox.StandardButton.Yes:
                return
            self.refresh_environment()
            return
        bootstrap = self._python_bootstrap()
        if bootstrap is None:
            QMessageBox.critical(
                self,
                "Python 3 not found",
                "The packaged Heretic UI needs an installed Python 3.10+ interpreter to create the separate Heretic environment. "
                "Install Python from python.org and enable the Python Launcher, then retry.",
            )
            return
        program, prefix_args = bootstrap
        self.env_path.parent.mkdir(parents=True, exist_ok=True)
        self._start_install_command(
            program,
            [*prefix_args, "-m", "venv", str(self.env_path)],
            f"Creating virtual environment at {self.env_path}",
        )

    def install_torch(self) -> None:
        self._update_env_path()
        if not self.env_python.exists():
            QMessageBox.warning(
                self,
                "Create environment first",
                "Create the isolated Python environment before installing PyTorch.",
            )
            return
        args_text = self.torch_args.text().strip()
        if not args_text:
            QMessageBox.warning(
                self,
                "PyTorch command is empty",
                "Enter the package arguments from the official PyTorch selector.",
            )
            return
        try:
            package_args = shlex.split(args_text, posix=(os.name != "nt"))
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid package arguments", str(exc))
            return
        self._start_install_command(
            str(self.env_python),
            ["-m", "pip", "install", *package_args],
            "Installing PyTorch",
        )

    def install_heretic(self) -> None:
        self._update_env_path()
        if not self.env_python.exists():
            QMessageBox.warning(
                self,
                "Create environment first",
                "Create the isolated Python environment before installing Heretic.",
            )
            return
        source = self.install_source.currentData()
        if source == "pypi":
            package = ["-U", "heretic-llm>=2.0,<3.0"]
        elif source == "github":
            package = ["git+https://github.com/p-e-w/heretic.git"]
            QMessageBox.warning(
                self,
                "Archived source",
                "The upstream GitHub repository was archived on 28 November 2026. "
                "This installs the frozen source snapshot, not a stream of future updates.",
            )
        elif source == "codeberg":
            package = ["git+https://codeberg.org/p-e-w/heretic.git"]
            QMessageBox.information(
                self,
                "Mirror installation",
                "This uses the Codeberg source mirror supplied by the Heretic project. "
                "Check the installed version after setup; the UI only supports Heretic 2.x.",
            )
        else:
            folder = QFileDialog.getExistingDirectory(
                self, "Choose extracted Heretic release folder", str(Path.home())
            )
            if not folder:
                return
            package = [folder]
        self._start_install_command(
            str(self.env_python),
            ["-m", "pip", "install", *package],
            "Installing Heretic",
        )

    def _start_install_command(
        self, program: str, arguments: list[str], label: str
    ) -> None:
        if self.install_process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(
                self, "Installer busy", "An installation command is already running."
            )
            return
        self.install_log.appendPlainText(f"> {program} {' '.join(arguments)}")
        self.install_log.appendPlainText(label + "…")
        self.install_process.setProgram(program)
        self.install_process.setArguments(arguments)
        self.install_process.setWorkingDirectory(str(Path.home()))
        self.install_process.start()
        if not self.install_process.waitForStarted(5000):
            self.install_log.appendPlainText(
                "Could not start process: " + self.install_process.errorString()
            )

    def _install_output(self) -> None:
        data = bytes(self.install_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        cursor = self.install_log.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        self.install_log.setTextCursor(cursor)
        self.install_log.insertPlainText(data)
        self.install_log.ensureCursorVisible()

    def _install_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self.install_log.appendPlainText(f"\nInstaller finished with exit code {code}.")
        self.refresh_environment()

    def _install_error(self, error: QProcess.ProcessError) -> None:
        self.install_log.appendPlainText(
            "Process error: " + self.install_process.errorString()
        )

    def _on_profile_selected(self, index: int) -> None:
        path_value = self.profile_combo.itemData(index)
        if not path_value:
            return
        self._load_config_preset_path(Path(str(path_value)), show_dialog=True)

    def load_config_preset(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import Heretic TOML preset",
            str(Path.home()),
            "TOML configuration (*.toml);;All files (*.*)",
        )
        if path:
            self._load_config_preset_path(Path(path), show_dialog=True)

    def _load_config_preset_path(self, path: Path, show_dialog: bool = True) -> None:
        try:
            loaded = tomllib.loads(path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError(
                    "The selected TOML file must contain a top-level settings table."
                )
        except Exception as exc:
            QMessageBox.critical(self, "Could not load preset", str(exc))
            return
        # Rewrite legacy mlabonne/* dataset IDs to the maintained heretic-org equivalents.
        normalized = normalize_dataset_names(loaded)
        renames = loaded != normalized
        loaded = resolve_plugin_references(normalized)
        issues = validate_config_shape(loaded)
        if issues:
            QMessageBox.warning(
                self, "Preset compatibility warning", "\n\n".join(issues)
            )
        self.imported_config = loaded
        self.imported_config_path = path
        self.config_source_label.setText(f"Preset override: {path.name}")
        self.refresh_config_editor()
        self._save_user_settings()
        if show_dialog:
            extra = (
                "\n\nLegacy mlabonne/* dataset IDs were updated to heretic-org/*."
                if renames
                else ""
            )
            QMessageBox.information(
                self,
                "Preset loaded",
                "The imported TOML settings will override matching built-in settings for the next run. "
                "Settings not present in the imported file keep their built-in values."
                + extra,
            )

    def _compose_config(self) -> dict[str, Any]:
        values = self._run_values()
        config = build_heretic_config(values)
        if self.imported_config:
            config = merge_config(config, self.imported_config)
            # Basic UI controls (trials, batch size, dtype, etc.) must always
            # win over an imported preset so the visible settings take effect.
            config = apply_ui_controls(config, values)
        return config

    def _mark_config_editor_manual(self) -> None:
        self.config_editor_manual = True
        if hasattr(self, "config_editor_status"):
            self.config_editor_status.setText(
                "Custom TOML edits detected. Regenerate to discard them."
            )

    def refresh_config_editor(self) -> None:
        if not hasattr(self, "config_editor"):
            return
        config = self._compose_config()
        self.config_editor.blockSignals(True)
        self.config_editor.setPlainText(tomli_w.dumps(config))
        self.config_editor.blockSignals(False)
        self.config_editor_manual = False
        if hasattr(self, "config_editor_status"):
            source = (
                self.imported_config_path.name
                if self.imported_config_path
                else "built-in defaults"
            )
            self.config_editor_status.setText(
                f"Generated from New Run settings · {source}"
            )

    def validate_config_editor(self) -> bool:
        try:
            config = tomllib.loads(self.config_editor.toPlainText())
        except Exception as exc:
            QMessageBox.critical(self, "Invalid TOML", str(exc))
            return False
        issues = validate_config_shape(config)
        if issues:
            QMessageBox.warning(
                self,
                "Configuration needs attention",
                "\n\n".join(issues)
                + "\n\nPlugin class names and dataset columns are checked by Heretic when the run starts.",
            )
            return False
        QMessageBox.information(
            self,
            "Configuration looks valid",
            "The TOML syntax and common Heretic 2.x structural checks passed. "
            "Heretic will perform the authoritative settings and plugin validation at startup.",
        )
        return True

    def save_config_editor(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save Heretic configuration",
            "config.toml",
            "TOML configuration (*.toml)",
        )
        if not path:
            return
        target = Path(path)
        if target.suffix.lower() != ".toml":
            target = target.with_suffix(".toml")
        target.write_text(self.config_editor.toPlainText(), encoding="utf-8")
        self.config_editor_status.setText(f"Saved {target}")

    def refresh_history(self) -> None:
        if not hasattr(self, "history_list") or not hasattr(self, "workspace_edit"):
            return
        workspace = Path(self.workspace_edit.text()).expanduser()
        self.history_list.clear()
        records = discover_runs(workspace.resolve())
        for folder in records:
            try:
                metadata = load_run_metadata(folder)
                model = metadata.get("model", "Unknown model")
                status = metadata.get("status", "saved")
                checkpoint = heretic_checkpoint_path(folder, model).is_file()
                marker = "checkpoint available" if checkpoint else "no checkpoint"
                performance = metadata.get("performance") or {}
                elapsed = performance.get("elapsed_seconds")
                trial_rate = performance.get("average_seconds_between_trial_starts")
                details = []
                if isinstance(elapsed, (int, float)):
                    details.append(f"{elapsed / 60:.1f} min")
                if isinstance(trial_rate, (int, float)):
                    details.append(f"{trial_rate:.1f} s between starts")
                timing = " · ".join(details)
                suffix = f" · {timing}" if timing else ""
                item = QListWidgetItem(
                    f"{folder.name}\n{model} · {status} · {marker}{suffix}"
                )
                if performance:
                    item.setToolTip(
                        "Performance report: " + str(folder / "performance.json")
                    )
            except Exception as exc:
                item = QListWidgetItem(f"{folder.name}\nMetadata error: {exc}")
            item.setData(Qt.ItemDataRole.UserRole, str(folder))
            self.history_list.addItem(item)
        self.history_status.setText(
            f"{len(records)} run folder(s) found in {workspace}"
            if records
            else f"No saved runs found in {workspace}"
        )
        self._history_selection_changed()

    def _selected_history_dir(self) -> Path | None:
        if not hasattr(self, "history_list"):
            return None
        items = self.history_list.selectedItems()
        if not items:
            return None
        return Path(str(items[0].data(Qt.ItemDataRole.UserRole)))

    def _history_selection_changed(self) -> None:
        folder = self._selected_history_dir()
        if hasattr(self, "history_resume"):
            self.history_resume.setEnabled(folder is not None)
            self.history_open.setEnabled(folder is not None)
            if hasattr(self, "history_export"):
                self.history_export.setEnabled(folder is not None)

    def open_selected_history_folder(self) -> None:
        folder = self._selected_history_dir()
        if folder is None or not folder.exists():
            return
        self._open_folder(folder)

    def resume_selected_run(self) -> None:
        if self.run_process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(
                self, "Run active", "Stop or finish the active Heretic process first."
            )
            return
        folder = self._selected_history_dir()
        if folder is None:
            return
        try:
            metadata = load_run_metadata(folder)
        except Exception as exc:
            QMessageBox.critical(self, "Cannot read run", str(exc))
            return
        info = self._check_heretic_environment()
        if not info:
            return

        mode = metadata.get("mode", "run")
        model = metadata["model"]
        if mode == "reproduce":
            manifest = metadata.get("manifest")
            if not manifest or not Path(manifest).is_file():
                QMessageBox.critical(
                    self,
                    "Manifest missing",
                    "The reproduce.json manifest recorded for this run could not be found.",
                )
                return
            args = ["--reproduce", str(manifest)]
            config_path = None
        else:
            config_path = folder / "config.toml"
            if not config_path.is_file():
                QMessageBox.critical(
                    self, "Configuration missing", f"No config.toml exists in {folder}"
                )
                return
            checkpoint = heretic_checkpoint_path(folder, model)
            if not checkpoint.is_file():
                answer = QMessageBox.warning(
                    self,
                    "No checkpoint found",
                    "This folder has no matching Heretic checkpoint. Continuing will start a new optimization "
                    "using the saved configuration, not resume completed trials. Continue?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            args = ["--model", model]

        self.current_metadata = metadata
        metadata["status"] = "running"
        metadata["last_started_at"] = datetime.now().astimezone().isoformat()
        (folder / "heretic-ui-run.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        self._launch_runner(
            model=model,
            run_dir=folder,
            args=args,
            config_path=config_path,
            info=info,
            process_kind=mode,
        )
        self.refresh_history()

    def merge_and_export_selected_run(self) -> None:
        """Merge the selected run's checkpoint into its model and export it locally."""
        if self.run_process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(
                self, "Run active", "Stop or finish the active Heretic process first."
            )
            return
        folder = self._selected_history_dir()
        if folder is None:
            return
        try:
            metadata = load_run_metadata(folder)
        except Exception as exc:
            QMessageBox.critical(self, "Cannot read run", str(exc))
            return
        if metadata.get("mode", "run") != "run":
            QMessageBox.information(
                self,
                "Not applicable",
                "Merge & Export is only available for optimization runs, not reproductions.",
            )
            return
        model = metadata["model"]
        config_path = folder / "config.toml"
        if not config_path.is_file():
            QMessageBox.critical(
                self, "Configuration missing", f"No config.toml exists in {folder}"
            )
            return
        checkpoint = heretic_checkpoint_path(folder, model)
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            QMessageBox.warning(
                self,
                "No checkpoint",
                "This run has no completed checkpoint to merge. Run the optimization first.",
            )
            return
        info = self._check_heretic_environment()
        if not info:
            return

        trial_index, ok = QInputDialog.getInt(
            self, "Select trial", "Pareto trial index to export:", 0, 0, 10000, 1
        )
        if not ok:
            return
        save_dir = QFileDialog.getExistingDirectory(
            self, "Choose parent folder for the exported model", str(Path.home())
        )
        if not save_dir:
            return
        export_name, ok = QInputDialog.getText(
            self,
            "Name the exported model",
            "Folder and model name (created inside the chosen parent folder):",
            text=export_model_name(model),
        )
        if not ok:
            return
        export_name = export_model_name(model, export_name)
        save_path = Path(save_dir) / export_name
        if save_path.exists():
            answer = QMessageBox.question(
                self,
                "Folder already exists",
                f"{save_path} already exists.\n\nHeretic will overwrite matching "
                "files, but older files from a previous export may remain. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        strategy_items = ["merge", "adapter"]
        strategy, ok = QInputDialog.getItem(
            self, "Export strategy", "Save as:", strategy_items, 0, False
        )
        if not ok:
            return

        args = [
            "--model",
            model,
            "--checkpoint-action",
            "continue",
            "--trial-index",
            str(trial_index),
            "--model-action",
            "save",
            "--export-strategy",
            strategy,
            "--save-directory",
            str(save_path),
        ]
        self.current_metadata = metadata
        metadata["status"] = "exporting"
        metadata["export_trial_index"] = trial_index
        metadata["export_strategy"] = strategy
        metadata["export_name"] = export_name
        metadata["export_path"] = str(save_path)
        (folder / "heretic-ui-run.json").write_text(
            json.dumps(metadata, indent=2), encoding="utf-8"
        )
        self._launch_runner(
            model=model,
            run_dir=folder,
            args=args,
            config_path=config_path,
            info=info,
            process_kind="export",
        )
        self.append_run_log(f"Merging checkpoint -> {strategy} export to {save_path}")
        self.refresh_history()

    def _finalize_export(self) -> None:
        """Apply the chosen name to an exported model's config files."""
        path_value = str(self.current_metadata.get("export_path") or "")
        if not path_value:
            return
        folder = Path(path_value)
        name = str(self.current_metadata.get("export_name") or folder.name)
        updated = rename_exported_model(folder, name)
        if updated:
            self.append_run_log(
                f"Named exported model '{name}' in {', '.join(updated)}."
            )
        else:
            self.append_run_log(
                f"Export finished at {folder}; no config files were available to rename."
            )

    def start_reproduction(self) -> None:
        if self.run_process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(
                self, "Run active", "Stop or finish the active Heretic process first."
            )
            return
        manifest, _ = QFileDialog.getOpenFileName(
            self,
            "Select Heretic reproduce.json",
            str(Path.home()),
            "Reproduction manifest (reproduce.json);;JSON files (*.json)",
        )
        if not manifest:
            return
        quantization = None
        try:
            manifest_data = json.loads(Path(manifest).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest_data = None
        if isinstance(manifest_data, dict):
            manifest_settings = manifest_data.get("settings")
            if isinstance(manifest_settings, dict):
                quantization = manifest_settings.get("quantization")
        info = self._check_heretic_environment()
        if not info:
            return
        workspace = Path(self.workspace_edit.text()).expanduser()
        workspace.mkdir(parents=True, exist_ok=True)
        run_dir = workspace / f"reproduce_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir.mkdir(parents=True)
        self.current_metadata = {
            "model": f"reproduction: {Path(manifest).name}",
            "mode": "reproduce",
            "manifest": manifest,
            "quantization": quantization,
            "status": "running",
            "created_at": datetime.now().astimezone().isoformat(),
        }
        (run_dir / "heretic-ui-run.json").write_text(
            json.dumps(self.current_metadata, indent=2), encoding="utf-8"
        )
        self._launch_runner(
            model=self.current_metadata["model"],
            run_dir=run_dir,
            args=["--reproduce", manifest],
            config_path=None,
            info=info,
            process_kind="reproduce",
            extra_settings=({"quantization": quantization} if quantization else None),
        )

    def collect_reproducibles(self) -> None:
        if self.run_process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(
                self, "Run active", "Stop or finish the active Heretic process first."
            )
            return
        target = QFileDialog.getExistingDirectory(
            self, "Choose Grimoire collection folder", str(Path.home())
        )
        if not target:
            return
        info = self._check_heretic_environment()
        if not info:
            return
        folder = Path(target).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        self.current_metadata = {
            "model": "Heretic Grimoire collection",
            "mode": "collect-reproducibles",
            "status": "running",
            "created_at": datetime.now().astimezone().isoformat(),
        }
        self._launch_runner(
            model="Grimoire collection",
            run_dir=folder,
            args=["--collect-reproducibles", str(folder)],
            config_path=None,
            info=info,
            process_kind="collect",
        )

    def _check_heretic_environment(self) -> dict[str, Any] | None:
        self._update_env_path()
        if not self.env_python.exists():
            QMessageBox.warning(
                self, "Environment missing", "Create the Heretic environment first."
            )
            self.nav.setCurrentRow(1)
            return None
        info = probe_python(self.env_python)
        if info.get("error"):
            QMessageBox.critical(self, "Environment check failed", info["error"])
            return None
        if not info.get("heretic"):
            QMessageBox.warning(
                self,
                "Heretic not installed",
                "Install Heretic 2.x in the selected environment.",
            )
            self.nav.setCurrentRow(1)
            return None
        version = info.get("heretic")
        if not is_heretic_v2(version):
            QMessageBox.critical(
                self,
                "Unsupported Heretic version",
                f"This UI targets Heretic 2.x, but the selected environment contains {version}. "
                "Install heretic-llm>=2.0,<3.0 in the isolated environment.",
            )
            return None
        if not info.get("torch"):
            QMessageBox.warning(
                self, "PyTorch not installed", "Install PyTorch 2.6 or later first."
            )
            self.nav.setCurrentRow(1)
            return None
        if not is_supported_torch(str(info.get("torch"))):
            QMessageBox.critical(
                self,
                "PyTorch version too old",
                f"Heretic 2.x requires PyTorch 2.6 or later. Detected {info.get('torch')}. "
                "Update PyTorch in the isolated environment before continuing.",
            )
            self.nav.setCurrentRow(1)
            return None
        return info

    def _mark_launch_failed(self, run_dir: Path, reason: str) -> None:
        """Persist a pre-launch failure instead of leaving a run marked active."""
        self.current_metadata["status"] = "failed"
        self.current_metadata["failure_reason"] = reason
        metadata_path = run_dir / "heretic-ui-run.json"
        try:
            metadata_path.write_text(
                json.dumps(self.current_metadata, indent=2), encoding="utf-8"
            )
        except OSError as exc:
            self.append_run_log(f"Could not save launch failure metadata: {exc}")
        self.refresh_history()

    def _launch_runner(
        self,
        model: str,
        run_dir: Path,
        args: list[str],
        config_path: Path | None,
        info: dict[str, Any],
        process_kind: str,
        extra_settings: dict[str, Any] | None = None,
    ) -> None:
        self.current_run_dir = run_dir
        self.active_process_kind = process_kind
        self.run_profiler = RunProfiler()
        self._flush_display_log()
        self._flush_run_log()
        self.active_log_path = run_dir / "heretic-ui.log"
        self.process_had_error = False
        self.stop_requested = False
        self.prompt_cancelled = False
        self.open_workspace_button.setEnabled(True)
        self.run_log.clear()
        self.stdout_buffer = ""
        self.progress.setValue(0)
        self.phase_label.setText("Starting Heretic…")
        self.trial_label.setText(f"{process_kind}: {model}")
        self.nav.setCurrentRow(5)

        runner = Path(__file__).with_name("runner.py")
        run_dir = run_dir.resolve()
        self.run_process.setWorkingDirectory(str(run_dir))
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUTF8", "1")
        env.insert("PYTHONUNBUFFERED", "1")
        # Only bitsandbytes 4-bit requires SM60+ filtering. Keep older GPUs
        # visible for other quantization modes.
        launch_config: dict[str, Any] = {}
        if config_path:
            try:
                launch_config = tomllib.loads(config_path.read_text(encoding="utf-8"))
            except (OSError, tomllib.TOMLDecodeError) as exc:
                QMessageBox.critical(self, "Could not read run configuration", str(exc))
                self.phase_label.setText("Configuration error")
                self._mark_launch_failed(run_dir, str(exc))
                return
        if extra_settings:
            launch_config.update(extra_settings)
        if launch_config.get("quantization") == "bnb_4bit":
            try:
                cuda_devices, visible_device_indices = supported_cuda_devices(
                    self.env_python
                )
            except RuntimeError as exc:
                QMessageBox.critical(
                    self,
                    "Could not verify GPU compatibility",
                    "The run was not started because bitsandbytes GPU compatibility "
                    f"could not be verified.\n\n{exc}",
                )
                self.phase_label.setText("GPU compatibility check failed")
                self._mark_launch_failed(run_dir, str(exc))
                return
            if cuda_devices == "":
                QMessageBox.critical(
                    self,
                    "No compatible GPU",
                    "bitsandbytes 4-bit requires a CUDA GPU with compute capability "
                    "6.0 or newer. No compatible GPU was detected. Choose another "
                    "quantization mode or use a compatible GPU.",
                )
                self.phase_label.setText("No compatible GPU")
                self._mark_launch_failed(
                    run_dir,
                    "No CUDA GPU with compute capability 6.0 or newer was detected.",
                )
                return
            if cuda_devices is not None:
                env.insert("CUDA_VISIBLE_DEVICES", cuda_devices)
                self.append_run_log(f"CUDA_VISIBLE_DEVICES={cuda_devices}")
                if isinstance(launch_config.get("max_memory"), dict):
                    effective_config = launch_config_with_remapped_memory(
                        launch_config, cuda_devices, visible_device_indices
                    )
                    launch_config_path = config_path.with_name("config.launch.toml")
                    launch_config_path.write_text(
                        tomli_w.dumps(effective_config), encoding="utf-8"
                    )
                    config_path = launch_config_path
                    self.current_metadata["launch_max_memory"] = effective_config[
                        "max_memory"
                    ]
                    metadata_path = run_dir / "heretic-ui-run.json"
                    if metadata_path.is_file():
                        metadata_path.write_text(
                            json.dumps(self.current_metadata, indent=2),
                            encoding="utf-8",
                        )
        if config_path:
            env.insert("HERETIC_CONFIG_FILE", str(config_path.resolve()))
        else:
            env.remove("HERETIC_CONFIG_FILE")
        self.run_process.setProcessEnvironment(env)
        self.run_process.setProgram(str(self.env_python))
        self.run_process.setArguments(["-u", str(runner), *args])
        if os.name == "nt" and hasattr(
            self.run_process, "setCreateProcessArgumentsModifier"
        ):
            # Keep the callback alive for the process lifetime; Qt stores a raw
            # pointer to it and a collected Python callable causes a native crash.
            self._process_group_modifier = lambda process_arguments: setattr(
                process_arguments,
                "flags",
                process_arguments.flags | subprocess.CREATE_NEW_PROCESS_GROUP,
            )
            self.run_process.setCreateProcessArgumentsModifier(
                self._process_group_modifier
            )
        self.run_process.start()
        if not self.run_process.waitForStarted(5000):
            self.process_had_error = True
            QMessageBox.critical(
                self, "Could not start Heretic", self.run_process.errorString()
            )
            self.phase_label.setText("Failed to start")
            metadata_path = run_dir / "heretic-ui-run.json"
            if metadata_path.is_file():
                self.current_metadata["status"] = "failed"
                self.current_metadata["start_error"] = self.run_process.errorString()
                metadata_path.write_text(
                    json.dumps(self.current_metadata, indent=2), encoding="utf-8"
                )
            self.refresh_history()
            return
        self.stop_button.setEnabled(True)
        self.start_button.setEnabled(False)
        self.append_run_log(f"Workspace: {run_dir}")
        self.append_run_log(
            f"Heretic v{info.get('heretic')} · PyTorch {info.get('torch')}"
        )
        self.append_run_log(f"Started: {' '.join(args)}")

    def _send_interrupt(self) -> None:
        if self.run_process.state() == QProcess.ProcessState.NotRunning:
            return
        self.stop_requested = True
        pid = int(self.run_process.processId())
        try:
            if os.name == "nt":
                os.kill(pid, signal.CTRL_BREAK_EVENT)
            else:
                os.kill(pid, signal.SIGINT)
            self.phase_label.setText(
                "Interrupt requested · waiting for Heretic to finish the current step"
            )
        except (OSError, AttributeError):
            self.run_process.terminate()
            self.phase_label.setText("Termination requested")
        self.stop_button.setEnabled(False)
        QTimer.singleShot(15000, self._force_stop_if_running)

    def _force_stop_if_running(self) -> None:
        if self.run_process.state() != QProcess.ProcessState.NotRunning:
            self.append_run_log("Graceful stop timed out; forcing process termination.")
            self.run_process.kill()

    def _update_hardware_metrics(self) -> None:
        if not hasattr(self, "cpu_metric"):
            return
        try:
            cpu = psutil.cpu_percent(interval=None)
            ram = psutil.virtual_memory()
            self._set_card(self.cpu_metric, "CPU", f"{cpu:.0f}%")
            self._set_card(
                self.ram_metric,
                "System memory",
                f"{ram.percent:.0f}% · {ram.used / (1024**3):.1f}/{ram.total / (1024**3):.1f} GB",
            )
            if (
                self.run_profiler is not None
                and self.run_process.state() != QProcess.ProcessState.NotRunning
            ):
                self.run_profiler.record_resource_sample(
                    cpu_percent=cpu,
                    ram_percent=ram.percent,
                    ram_used_gb=ram.used / (1024**3),
                )
        except Exception:
            pass
        if self._gpu_query.state() == QProcess.ProcessState.NotRunning:
            self._gpu_query.start(
                "nvidia-smi",
                [
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
            )
            QTimer.singleShot(5000, self._kill_stuck_gpu_query)

    def _kill_stuck_gpu_query(self) -> None:
        if self._gpu_query.state() != QProcess.ProcessState.NotRunning:
            self._gpu_query.kill()

    def _on_gpu_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._set_card(self.gpu_metric, "GPU", "Not available via nvidia-smi")
            self._set_card(self.vram_metric, "GPU memory", "Not available")

    def _on_gpu_metrics(self, exit_code: int, _status: QProcess.ExitStatus) -> None:
        output = bytes(self._gpu_query.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        if exit_code == 0 and output.strip():
            gpu_lines = []
            memory_lines = []
            for line in output.strip().splitlines():
                fields = [value.strip() for value in line.split(",")]
                if len(fields) < 5:
                    continue
                name, utilization, used, total, temperature = fields[:5]
                gpu_lines.append(f"{name} · {utilization}%")
                memory_lines.append(f"{used}/{total} MiB · {temperature}°C")
                if (
                    self.run_profiler is not None
                    and self.run_process.state() != QProcess.ProcessState.NotRunning
                ):
                    try:
                        self.run_profiler.record_resource_sample(
                            **{
                                f"gpu_{len(gpu_lines) - 1}_utilization_percent": float(
                                    utilization
                                ),
                                f"gpu_{len(gpu_lines) - 1}_memory_used_mib": float(
                                    used
                                ),
                                f"gpu_{len(gpu_lines) - 1}_temperature_c": float(
                                    temperature
                                ),
                            }
                        )
                    except ValueError:
                        pass
            if gpu_lines:
                self._set_card(self.gpu_metric, "GPU", "\n".join(gpu_lines))
                self._set_card(self.vram_metric, "GPU memory", "\n".join(memory_lines))
                return
        self._set_card(self.gpu_metric, "GPU", "Not available via nvidia-smi")
        self._set_card(self.vram_metric, "GPU memory", "Not available")

    def _open_folder(self, folder: Path) -> None:
        if sys.platform == "win32":
            os.startfile(str(folder))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(folder)])
        else:
            subprocess.Popen(["xdg-open", str(folder)])

    def _update_estimate(self, value: float) -> None:
        if value <= 0:
            self.estimate_label.setText(
                "Rule of thumb from the tutorial: about 2.5 GB VRAM per billion parameters without quantization."
            )
        else:
            estimate = value * 2.5
            self.estimate_label.setText(
                f"Rough unquantized estimate: about {estimate:.1f} GB VRAM. Actual use varies by model and settings."
            )

    def _parse_max_memory(self) -> tuple[dict[str, str] | None, str | None]:
        text = self.max_memory_edit.text().strip()
        if not text:
            return None, None
        try:
            parsed = tomllib.loads(f"max_memory = {text}")["max_memory"]
        except Exception as exc:
            return None, f"Memory limits are not valid TOML: {exc}"
        if not isinstance(parsed, dict) or not all(
            isinstance(key, str) and isinstance(value, str)
            for key, value in parsed.items()
        ):
            return (
                None,
                'Memory limits must be a table of strings, e.g. { "0" = "5GiB", "cpu" = "16GiB" }.',
            )
        return parsed, None

    def _apply_speed_profile(self, index: int) -> None:
        name = self.speed_profile_combo.itemData(index)
        if name is None:
            return
        values = speed_profile_values(str(name))
        self.trials.setValue(values["n_trials"])
        self.startup_trials.setValue(values["n_startup_trials"])
        self.fast_eval.setChecked(values["fast_eval"])
        if self.config_editor_manual:
            # Keep hand-edited advanced settings while applying only the basic
            # controls represented by the selected speed profile.
            try:
                manual_config = tomllib.loads(self.config_editor.toPlainText())
                updated = apply_ui_controls(manual_config, self._run_values())
            except Exception:
                return
            self.config_editor.blockSignals(True)
            self.config_editor.setPlainText(tomli_w.dumps(updated))
            self.config_editor.blockSignals(False)
        else:
            self.refresh_config_editor()

    def _run_values(self) -> dict[str, Any]:
        return {
            "dtype": self.dtype.currentData(),
            "quantization": self.quantization.currentData(),
            "modifier": self.modifier.currentData(),
            "n_trials": self.trials.value(),
            "n_startup_trials": self.startup_trials.value(),
            "batch_size": self.batch_size.value(),
            "max_batch_size": self.max_batch_size.value(),
            "max_response_length": self.response_length.value(),
            "offload": self.offload.isChecked(),
            "system_prompt": self.system_prompt.text(),
            "max_memory": self._parse_max_memory()[0],
            "fast_eval": self.fast_eval.isChecked(),
        }

    def start_run(self) -> None:
        self._update_env_path()
        if self.run_process.state() != QProcess.ProcessState.NotRunning:
            QMessageBox.information(
                self, "Run active", "A Heretic process is already running."
            )
            return
        model = self.model_edit.text().strip()
        if not model or model.startswith("── "):
            self.model_hint.setVisible(True)
            self.model_hint.setStyleSheet(
                "background:#3a2121; border:1px solid #7a3b3b; border-radius:6px; padding:8px;"
            )
            self.model_hint.setText(
                "Enter or select a model first: a Hugging Face ID or a local model folder."
            )
            self.model_edit.setFocus()
            return
        _, max_memory_error = self._parse_max_memory()
        if max_memory_error:
            QMessageBox.warning(self, "Invalid memory limits", max_memory_error)
            return
        info = self._check_heretic_environment()
        if not info:
            return
        if not info.get("cuda"):
            answer = QMessageBox.warning(
                self,
                "CUDA unavailable",
                "PyTorch cannot currently see a CUDA GPU. Heretic can run on CPU, but upstream describes this as orders of magnitude slower. Continue anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return

        if self.config_editor_manual:
            try:
                config = tomllib.loads(self.config_editor.toPlainText())
            except Exception as exc:
                QMessageBox.critical(self, "Invalid configuration", str(exc))
                self.nav.setCurrentRow(4)
                return
        else:
            config = self._compose_config()
        issues = validate_config_shape(config)
        if issues:
            QMessageBox.warning(
                self,
                "Heretic configuration is not ready",
                "\n\n".join(issues)
                + "\n\nOpen Advanced Config to correct the settings.",
            )
            self.nav.setCurrentRow(4)
            return

        workspace = Path(self.workspace_edit.text()).expanduser().resolve()
        workspace.mkdir(parents=True, exist_ok=True)
        model_label = Path(model).name if Path(model).exists() else model
        run_name = f"{clean_slug(model_label)}_{datetime.now():%Y%m%d_%H%M%S}"
        run_dir = workspace / run_name
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "checkpoints").mkdir()
        config_path = run_dir / "config.toml"
        config_path.write_text(tomli_w.dumps(config), encoding="utf-8")
        self.current_metadata = {
            "model": model,
            "mode": "run",
            "speed_profile": self.speed_profile_combo.currentData(),
            "heretic_version": info.get("heretic"),
            "torch_version": info.get("torch"),
            "environment": info,
            "config": config,
            "imported_config": str(self.imported_config_path)
            if self.imported_config_path
            else None,
            "status": "running",
            "created_at": datetime.now().astimezone().isoformat(),
            "last_started_at": datetime.now().astimezone().isoformat(),
        }
        (run_dir / "heretic-ui-run.json").write_text(
            json.dumps(self.current_metadata, indent=2),
            encoding="utf-8",
        )
        self._launch_runner(
            model=model,
            run_dir=run_dir,
            args=["--model", model],
            config_path=config_path,
            info=info,
            process_kind="run",
        )
        self.refresh_history()

    def verify_datasets(self) -> None:
        """Pre-download and cache the datasets referenced in the current configuration."""
        if self.config_editor_manual:
            try:
                config = tomllib.loads(self.config_editor.toPlainText())
            except Exception as exc:
                QMessageBox.critical(self, "Invalid configuration", str(exc))
                self.nav.setCurrentRow(4)
                return
        else:
            config = self._compose_config()

        datasets_to_fetch = self._extract_datasets_from_config(config)
        if not datasets_to_fetch:
            QMessageBox.information(
                self,
                "No datasets",
                "No dataset references found in the current configuration.",
            )
            return

        self._show_dataset_verification_dialog(datasets_to_fetch, self.env_python)

    def _extract_datasets_from_config(
        self, config: dict[str, Any]
    ) -> list[dict[str, str]]:
        """Extract unique dataset references from the Heretic config."""
        datasets: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()

        def add_dataset(spec: dict[str, Any]) -> None:
            if not isinstance(spec, dict):
                return
            ds = spec.get("dataset")
            split = spec.get("split", "train")
            if ds and isinstance(ds, str):
                key = (ds, split)
                if key not in seen:
                    seen.add(key)
                    datasets.append({"dataset": ds, "split": split})

        # batch_size_test_prompts
        add_dataset(config.get("batch_size_test_prompts", {}))
        # response_prefix_test_prompts
        for spec in config.get("response_prefix_test_prompts", []):
            add_dataset(spec)
        # scorer prompts
        for scorer_name, scorer_cfg in config.get("scorer", {}).items():
            add_dataset(scorer_cfg.get("prompts", {}))
        # modifier good/bad prompts
        for mod_cfg in config.get("modifier", {}).values():
            add_dataset(mod_cfg.get("good_prompts", {}))
            add_dataset(mod_cfg.get("bad_prompts", {}))

        return datasets

    def _show_dataset_verification_dialog(
        self, datasets: list[dict[str, str]], heretic_python: Path
    ) -> None:
        from PySide6.QtCore import QRunnable, QThreadPool, Signal, QObject

        class WorkerSignals(QObject):
            progress = Signal(str)
            dataset_done = Signal(str, bool, str)  # dataset, success, message
            finished = Signal(list)  # list of (dataset, success, message)

        class DatasetWorker(QRunnable):
            def __init__(
                self, datasets: list[dict[str, str]], heretic_python: Path
            ) -> None:
                super().__init__()
                self.datasets = datasets
                self.heretic_python = heretic_python
                self.signals = WorkerSignals()

            def run(self) -> None:
                results = []
                # Check if Heretic environment exists and has datasets library
                if not self.heretic_python.exists():
                    for ds in self.datasets:
                        self.signals.dataset_done.emit(
                            ds["dataset"], False, "Heretic environment not found"
                        )
                        results.append(
                            (ds["dataset"], False, "Heretic environment not found")
                        )
                    self.signals.finished.emit(results)
                    return

                # Build verification script to run in Heretic's environment
                script_lines = [
                    "import sys",
                    "import json",
                    "from datasets import load_dataset",
                    "",
                    "datasets = " + json.dumps(self.datasets),
                    "results = []",
                    "for ds in datasets:",
                    "    name = ds['dataset']",
                    "    split = ds['split']",
                    "    print(f'PROGRESS:{name}', flush=True)",
                    "    try:",
                    "        load_dataset(name, split=split, trust_remote_code=False)",
                    "        results.append((name, True, 'OK - cached'))",
                    "    except Exception as exc:",
                    "        results.append((name, False, f'Failed: {exc}'))",
                    "print('RESULTS:' + json.dumps(results), flush=True)",
                ]
                script = "\n".join(script_lines)

                try:
                    result = subprocess.run(
                        [str(self.heretic_python), "-c", script],
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=300,
                        check=False,
                    )
                    if result.returncode != 0:
                        # Check if datasets library is missing
                        if (
                            "ModuleNotFoundError" in result.stderr
                            and "datasets" in result.stderr
                        ):
                            for ds in self.datasets:
                                self.signals.dataset_done.emit(
                                    ds["dataset"],
                                    False,
                                    "datasets library not installed in Heretic environment",
                                )
                                results.append(
                                    (
                                        ds["dataset"],
                                        False,
                                        "datasets library not installed in Heretic environment",
                                    )
                                )
                        else:
                            for ds in self.datasets:
                                self.signals.dataset_done.emit(
                                    ds["dataset"],
                                    False,
                                    f"Script failed: {result.stderr[:200]}",
                                )
                                results.append(
                                    (
                                        ds["dataset"],
                                        False,
                                        f"Script failed: {result.stderr[:200]}",
                                    )
                                )
                        self.signals.finished.emit(results)
                        return

                    # Parse results from stdout
                    for line in result.stdout.strip().splitlines():
                        if line.startswith("PROGRESS:"):
                            self.signals.progress.emit(f"Loading {line[9:]}…")
                        elif line.startswith("RESULTS:"):
                            parsed = json.loads(line[8:])
                            for name, ok, msg in parsed:
                                self.signals.dataset_done.emit(name, ok, msg)
                                results.append((name, ok, msg))
                except subprocess.TimeoutExpired:
                    for ds in self.datasets:
                        self.signals.dataset_done.emit(ds["dataset"], False, "Timeout")
                        results.append((ds["dataset"], False, "Timeout"))
                except Exception as exc:
                    for ds in self.datasets:
                        self.signals.dataset_done.emit(
                            ds["dataset"], False, f"Error: {exc}"
                        )
                        results.append((ds["dataset"], False, f"Error: {exc}"))
                self.signals.finished.emit(results)

        dialog = QDialog(self)
        dialog.setWindowTitle("Verify Datasets")
        dialog.setMinimumWidth(600)
        dialog.setMinimumHeight(400)
        layout = QVBoxLayout(dialog)

        info = QLabel(f"Will verify {len(datasets)} dataset split(s):")
        info.setWordWrap(True)
        layout.addWidget(info)

        list_widget = QListWidget()
        for ds in datasets:
            item = QListWidgetItem(f"{ds['dataset']} [{ds['split']}]")
            item.setData(Qt.ItemDataRole.UserRole, ds["dataset"])
            list_widget.addItem(item)
        layout.addWidget(list_widget, 1)

        progress_label = QLabel("Ready")
        progress_label.setObjectName("muted")
        layout.addWidget(progress_label)

        button_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        button_box.button(QDialogButtonBox.StandardButton.Close).setEnabled(False)
        button_box.rejected.connect(dialog.reject)
        layout.addWidget(button_box)

        worker = DatasetWorker(datasets, heretic_python)
        # Keep the worker, its signal holder and the dialog alive for the whole
        # run: a QRunnable/QObject collected while QThreadPool still holds a
        # pointer causes a native shiboken6 access violation.
        self._dataset_worker = worker
        self._dataset_signals = worker.signals
        self._dataset_dialog = dialog
        worker.signals.progress.connect(progress_label.setText)
        worker.signals.dataset_done.connect(
            lambda name, ok, msg: self._update_dataset_item(list_widget, name, ok, msg)
        )
        worker.signals.finished.connect(
            lambda results: self._on_verification_finished(
                dialog, button_box, progress_label, results
            )
        )

        QThreadPool.globalInstance().start(worker)
        dialog.exec()
        # Drop references once the worker has finished and the dialog is closed.
        self._dataset_worker = None
        self._dataset_signals = None
        self._dataset_dialog = None

    def _update_dataset_item(
        self, list_widget: QListWidget, dataset: str, ok: bool, msg: str
    ) -> None:
        for i in range(list_widget.count()):
            item = list_widget.item(i)
            if item.data(Qt.ItemDataRole.UserRole) == dataset:
                status = "✓" if ok else "✗"
                item.setText(f"{status} {dataset} — {msg}")
                if ok:
                    item.setForeground(Qt.GlobalColor.green)
                else:
                    item.setForeground(Qt.GlobalColor.red)
                break

    def _on_verification_finished(
        self,
        dialog: QDialog,
        button_box: QDialogButtonBox,
        progress_label: QLabel,
        results: list[tuple[str, bool, str]],
    ) -> None:
        total = len(results)
        succeeded = sum(1 for _, ok, _ in results if ok)
        failed = total - succeeded
        if failed:
            progress_label.setText(
                f"Dataset verification finished: {succeeded}/{total} succeeded, "
                f"{failed} failed. Select a failed dataset for details."
            )
        else:
            progress_label.setText(
                f"All {total} dataset split(s) verified successfully."
            )
        button_box.button(QDialogButtonBox.StandardButton.Close).setEnabled(True)

    def _run_output(self) -> None:
        chunk = bytes(self.run_process.readAllStandardOutput()).decode(
            "utf-8", errors="replace"
        )
        self.stdout_buffer += chunk
        while "\n" in self.stdout_buffer:
            line, self.stdout_buffer = self.stdout_buffer.split("\n", 1)
            line = line.rstrip("\r")
            if PROMPT_MARKER in line:
                payload = line.split(PROMPT_MARKER, 1)[1]
                try:
                    event = json.loads(payload)
                except json.JSONDecodeError:
                    self.append_run_log(
                        "[UI bridge] Could not decode prompt event: " + payload
                    )
                else:
                    QTimer.singleShot(0, lambda ev=event: self._handle_prompt(ev))
            else:
                self._handle_log_line(line)
        if self.stdout_buffer.startswith(PROMPT_MARKER):
            return

    def _handle_log_line(self, line: str) -> None:
        clean = ANSI_RE.sub("", line)
        if re.search(
            r"(Traceback \(most recent call last\)|\bError:|Configuration contains \d+ errors|No optimization objectives configured)",
            clean,
            re.IGNORECASE,
        ):
            self.process_had_error = True
        if not clean.strip():
            self.append_run_log("")
            return
        if self.run_profiler is not None:
            self.run_profiler.record_log(clean)
        self.append_run_log(clean)
        lowered = clean.lower()
        for token, label in PHASES_LOWER:
            if token in lowered:
                self.phase_label.setText(label)
                break
        match = TRIAL_RE.search(clean)
        if match:
            current, total = int(match.group(1)), int(match.group(2))
            self.progress.setRange(0, max(1, total))
            self.progress.setValue(current)
            self.trial_label.setText(f"Trial {current} of {total}")
        if "Estimated remaining time:" in clean or "Elapsed time:" in clean:
            self.trial_label.setText(clean.strip())

    def _handle_prompt(self, event: dict[str, Any]) -> None:
        if self.run_process.state() == QProcess.ProcessState.NotRunning:
            return
        dialog = PromptDialog(event, self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        response = dialog.response if accepted else {"cancel": True}
        if not accepted:
            self.prompt_cancelled = True
        self.run_process.write(
            (json.dumps(response, ensure_ascii=False) + "\n").encode("utf-8")
        )
        self.run_process.waitForBytesWritten(1000)

    def clear_run_log(self) -> None:
        """Clear visible and queued log output without touching the run's disk log."""
        self._display_log_timer.stop()
        self._display_log_buffer.clear()
        self.run_log.clear()

    def append_run_log(self, text: str) -> None:
        # Coalesce bursts of subprocess output to avoid repainting the entire
        # QTextDocument for every line emitted by the optimizer.
        self._display_log_buffer.append(text)
        if not self._display_log_timer.isActive():
            self._display_log_timer.start()
        if self.active_log_path is not None:
            self._log_buffer.append(text)
            if not self._log_flush_timer.isActive():
                self._log_flush_timer.start()

    def _flush_display_log(self) -> None:
        if not self._display_log_buffer:
            return
        pending, self._display_log_buffer = self._display_log_buffer, []
        self.run_log.appendPlainText("\n".join(pending))
        self.run_log.ensureCursorVisible()

    def _flush_run_log(self) -> None:
        if not self._log_buffer:
            return
        pending, self._log_buffer = self._log_buffer, []
        if self.active_log_path is None:
            return
        try:
            self.active_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.active_log_path.open("a", encoding="utf-8") as log_file:
                log_file.write("\n".join(pending) + "\n")
        except OSError:
            pass

    def _run_finished(self, code: int, status: QProcess.ExitStatus) -> None:
        if self.stdout_buffer.strip():
            self._handle_log_line(self.stdout_buffer.rstrip("\r"))
            self.stdout_buffer = ""
        self.stop_button.setEnabled(False)
        self.start_button.setEnabled(True)
        successful = (
            code == 0 and not self.process_had_error and not self.prompt_cancelled
        )
        if self.stop_requested:
            status_text = "Interrupted"
            self.phase_label.setText("Stopped · completed trials remain checkpointed")
        elif self.prompt_cancelled:
            status_text = "Cancelled"
            self.phase_label.setText("Cancelled by user")
        elif successful:
            status_text = "Completed"
            self.phase_label.setText("Process completed")
            self.progress.setValue(100)
        else:
            status_text = "Failed"
            self.phase_label.setText(f"Process failed (exit code {code})")
        self.append_run_log(f"\nHeretic process exited with code {code}.")
        if self.current_run_dir:
            self.append_run_log(f"Run files: {self.current_run_dir}")
            metadata_path = self.current_run_dir / "heretic-ui-run.json"
            if metadata_path.is_file():
                self.current_metadata["status"] = status_text.lower()
                self.current_metadata["exit_code"] = code
                self.current_metadata["finished_at"] = (
                    datetime.now().astimezone().isoformat()
                )
                if self.run_profiler is not None:
                    report = self.run_profiler.finish()
                    report_name = (
                        "performance-export.json"
                        if self.active_process_kind == "export"
                        else "performance.json"
                    )
                    metadata_key = (
                        "export_performance"
                        if self.active_process_kind == "export"
                        else "performance"
                    )
                    self.current_metadata[metadata_key] = report
                    try:
                        (self.current_run_dir / report_name).write_text(
                            json.dumps(report, indent=2), encoding="utf-8"
                        )
                    except OSError as exc:
                        self.append_run_log(f"Could not save performance report: {exc}")
                try:
                    metadata_path.write_text(
                        json.dumps(self.current_metadata, indent=2), encoding="utf-8"
                    )
                except OSError as exc:
                    self.append_run_log(f"Could not update run metadata: {exc}")
        if (
            self.active_process_kind == "export"
            and successful
            and self.current_metadata.get("export_path")
        ):
            self._finalize_export()
        self._flush_display_log()
        self._flush_run_log()
        self.refresh_history()

    def _run_error(self, error: QProcess.ProcessError) -> None:
        self.process_had_error = True
        self.append_run_log("Process error: " + self.run_process.errorString())
        self.phase_label.setText("Process error")

    def stop_run(self) -> None:
        if self.run_process.state() == QProcess.ProcessState.NotRunning:
            return
        answer = QMessageBox.warning(
            self,
            "Stop Heretic",
            "Request a graceful interrupt? Heretic handles Ctrl+C during optimization and preserves "
            "completed trials in its checkpoint. The current trial may be lost.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._send_interrupt()

    def open_workspace(self) -> None:
        if self.current_run_dir and self.current_run_dir.exists():
            self._open_folder(self.current_run_dir)

    def closeEvent(self, event: Any) -> None:
        if self.run_process.state() != QProcess.ProcessState.NotRunning:
            answer = QMessageBox.warning(
                self,
                "Heretic is still running",
                "Closing the UI will stop the active Heretic process. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self._closing_after_interrupt = True
            self._send_interrupt()
            if not self.run_process.waitForFinished(15000):
                self.run_process.kill()
                self.run_process.waitForFinished(3000)
        if hasattr(self, "_settings_timer") and self._settings_timer.isActive():
            self._settings_timer.stop()
            self._write_user_settings()
        self._flush_display_log()
        self._flush_run_log()
        event.accept()


def main() -> None:
    # Ensure a native crash (e.g. in a Qt/shiboken call) still produces a
    # Python traceback so the failing code path can be identified.
    try:
        import faulthandler

        faulthandler.enable()
    except Exception:
        pass
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setOrganizationName("ManicPanic82")
    window = MainWindow()
    window.show()
    raise SystemExit(app.exec())


if __name__ == "__main__":
    main()
