"""Mind Lab: live, evidence-backed visualisation of Heretic runs.

Charts use only UI-observed process telemetry and log-derived trial events.
They do not claim to expose hidden model activations or optimizer internals.
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QProgressBar,
    QVBoxLayout,
    QWidget,
)


PALETTE = {
    "background": "#0b111a",
    "panel": "#141e2b",
    "border": "#26384c",
    "text": "#e8f0f8",
    "muted": "#8fa3b8",
    "cyan": "#45c5ef",
    "blue": "#6c9eff",
    "green": "#55d6a0",
    "amber": "#f2b866",
    "purple": "#b69aff",
}


class TimelineChart(QWidget):
    """Small dependency-free Qt chart for timestamped run telemetry."""

    def __init__(
        self,
        title: str,
        parent: QWidget | None = None,
        *,
        x_axis_label: str = "Run start",
        x_suffix: str = "s",
        fixed_y_max: float | None = 100.0,
    ) -> None:
        super().__init__(parent)
        self.title = title
        self.x_axis_label = x_axis_label
        self.x_suffix = x_suffix
        self.fixed_y_max = fixed_y_max
        self.series: list[tuple[str, list[tuple[float, float]], str]] = []
        self.empty_message = "Waiting for measurements…"
        self.setMinimumHeight(220)
        self.setAutoFillBackground(False)

    def set_series(
        self,
        series: list[tuple[str, list[tuple[float, float]], str]],
        empty_message: str = "Waiting for measurements…",
    ) -> None:
        self.series = series
        self.empty_message = empty_message
        self.update()

    def paintEvent(self, _event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), QColor(PALETTE["panel"]))
        painter.setPen(QColor(PALETTE["border"]))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 10, 10)

        painter.setPen(QColor(PALETTE["text"]))
        title_font = QFont("Segoe UI", 10)
        title_font.setBold(True)
        painter.setFont(title_font)
        painter.drawText(16, 25, self.title)

        left, right, top, bottom = 48.0, self.width() - 18.0, 48.0, self.height() - 34.0
        plot_width, plot_height = max(1.0, right - left), max(1.0, bottom - top)
        values = [point for _, points, _ in self.series for point in points]
        if not values:
            painter.setPen(QColor(PALETTE["muted"]))
            painter.drawText(self.rect().adjusted(20, 35, -20, -20),
                             Qt.AlignmentFlag.AlignCenter, self.empty_message)
            painter.end()
            return

        max_x = max((point[0] for point in values), default=1.0) or 1.0
        max_y = max((point[1] for point in values), default=1.0)
        max_y = self.fixed_y_max or max(1.0, max_y * 1.12)
        grid_pen = QPen(QColor(PALETTE["border"]))
        grid_pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(grid_pen)
        label_font = QFont("Segoe UI", 8)
        painter.setFont(label_font)
        for index in range(5):
            y = top + plot_height * index / 4
            painter.drawLine(int(left), int(y), int(right), int(y))
            painter.setPen(QColor(PALETTE["muted"]))
            painter.drawText(8, int(y + 4), f"{max_y * (4-index) / 4:.0f}")
            painter.setPen(grid_pen)
        painter.setPen(QColor(PALETTE["muted"]))
        painter.drawText(int(left), self.height() - 10, self.x_axis_label)
        painter.drawText(
            int(right - 55), self.height() - 10, f"{max_x:.0f}{self.x_suffix}"
        )

        legend_x = int(left)
        for name, points, color in self.series:
            if not points:
                continue
            path = QPainterPath()
            for index, (x, y) in enumerate(points):
                px = left + (x / max_x) * plot_width
                py = bottom - (y / max_y) * plot_height
                if index == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            pen = QPen(QColor(color), 2.2)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawPath(path)
            painter.setPen(QColor(color))
            painter.drawText(legend_x, 42, name)
            legend_x += painter.fontMetrics().horizontalAdvance(name) + 34
        painter.end()


class MindLabPage(QWidget):
    """A live view over the RunProfiler's actual observations."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.profiler: Any = None
        self.model_name = "No model selected"
        self.run_status = "Idle"
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 20)
        root.setSpacing(14)

        heading = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("Mind Lab")
        title.setStyleSheet("font-size:26px;font-weight:800;color:#f2f7fc;")
        subtitle = QLabel(
            "A live, evidence-backed view of optimisation, resource use and trial history."
        )
        subtitle.setStyleSheet(f"color:{PALETTE['muted']};")
        subtitle.setWordWrap(True)
        titles.addWidget(title)
        titles.addWidget(subtitle)
        heading.addLayout(titles, 1)
        self.status_label = QLabel("● IDLE")
        self.status_label.setStyleSheet(f"color:{PALETTE['muted']};font-weight:700;")
        heading.addWidget(self.status_label, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(heading)

        self.model_label = QLabel("Model: No model selected")
        self.model_label.setStyleSheet(f"color:{PALETTE['muted']};")
        root.addWidget(self.model_label)

        cards = QGridLayout()
        cards.setSpacing(10)
        self.trial_value = self._metric_card(cards, 0, 0, "TRIAL PROGRESS", "0 / 0")
        self.elapsed_value = self._metric_card(cards, 0, 1, "ELAPSED", "00:00")
        self.phase_value = self._metric_card(cards, 0, 2, "CURRENT PHASE", "Waiting")
        self.samples_value = self._metric_card(cards, 0, 3, "TELEMETRY SAMPLES", "0")
        root.addLayout(cards)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFormat("Optimisation progress · %p%")
        root.addWidget(self.progress)

        self.resource_chart = TimelineChart("LIVE RESOURCE TIMELINE · UTILISATION (%)")
        self.trial_chart = TimelineChart(
            "TRIAL CADENCE · SECONDS BETWEEN TRIAL STARTS",
            x_axis_label="Trial number",
            x_suffix="",
            fixed_y_max=None,
        )
        root.addWidget(self.resource_chart, 2)
        root.addWidget(self.trial_chart, 1)

        bottom = QHBoxLayout()
        note = QLabel(
            "Evidence boundary: charts show host telemetry and events observed by Heretic UI. "
            "They are not a direct visualisation of model activations or hidden optimizer state."
        )
        note.setWordWrap(True)
        note.setStyleSheet(
            f"color:{PALETTE['muted']};background:{PALETTE['background']};"
            "border:1px solid #26384c;border-radius:7px;padding:10px;"
        )
        bottom.addWidget(note, 2)
        self.events = QListWidget()
        self.events.setMaximumHeight(120)
        self.events.setMinimumWidth(300)
        self.events.setStyleSheet(
            f"background:{PALETTE['background']};border:1px solid {PALETTE['border']};"
        )
        self.events.addItem("Run events will appear here.")
        bottom.addWidget(self.events, 1)
        root.addLayout(bottom)

    def _metric_card(
        self, grid: QGridLayout, row: int, column: int, heading: str, initial: str
    ) -> QLabel:
        frame = QFrame()
        frame.setStyleSheet(
            f"QFrame{{background:{PALETTE['panel']};border:1px solid {PALETTE['border']};"
            "border-radius:9px;}"
        )
        box = QVBoxLayout(frame)
        label = QLabel(heading)
        label.setStyleSheet(f"color:{PALETTE['muted']};font-size:8pt;font-weight:700;")
        value = QLabel(initial)
        value.setStyleSheet(f"color:{PALETTE['text']};font-size:17pt;font-weight:750;")
        box.addWidget(label)
        box.addWidget(value)
        grid.addWidget(frame, row, column)
        return value

    def set_run(self, profiler: Any, model: str, status: str = "Running") -> None:
        self.profiler = profiler
        self.model_name = model
        self.run_status = status
        self.events.clear()
        self.refresh()

    def set_status(self, status: str) -> None:
        self.run_status = status
        self.refresh()

    def refresh(self) -> None:
        profiler = self.profiler
        if profiler is None:
            self.status_label.setText("● IDLE")
            self.model_label.setText("Model: No model selected")
            return

        now = __import__("time").perf_counter()
        finished = getattr(profiler, "finished", None)
        elapsed = max(0.0, (finished or now) - profiler.started)
        trials = list(profiler.trial_numbers)
        total = profiler.trial_total or 0
        current = trials[-1] if trials else 0
        phase = profiler.current_phase or "Waiting for engine"
        self.model_label.setText(f"Model: {self.model_name}")
        self.status_label.setText(f"● {self.run_status.upper()}")
        self.status_label.setStyleSheet(
            f"color:{PALETTE['green'] if self.run_status.lower() == 'completed' else PALETTE['amber']};font-weight:700;"
        )
        self.trial_value.setText(f"{current} / {total}" if total else str(current))
        self.elapsed_value.setText(self._duration(elapsed))
        self.phase_value.setText(phase)
        self.samples_value.setText(str(profiler.total_resource_samples))
        if total:
            self.progress.setValue(min(100, int(current * 100 / total)))
        else:
            self.progress.setValue(0)

        samples = list(profiler.samples)
        series = []
        for key, label, color in (
            ("cpu_percent", "CPU", PALETTE["cyan"]),
            ("ram_percent", "RAM", PALETTE["purple"]),
            ("gpu_0_utilization_percent", "GPU 0", PALETTE["green"]),
            ("gpu_1_utilization_percent", "GPU 1", PALETTE["amber"]),
        ):
            points = [
                (float(item.get("elapsed_seconds", 0.0)), float(item[key]))
                for item in samples if key in item
            ]
            if points:
                series.append((label, points, color))
        self.resource_chart.set_series(
            series,
            "Waiting for CPU, memory and NVIDIA telemetry samples…",
        )

        cadence = [
            (float(index + 2), float(value))
            for index, value in enumerate(profiler.trial_seconds)
        ]
        self.trial_chart.set_series(
            [("Seconds between trial starts", cadence, PALETTE["blue"])] if cadence else [],
            "Trial cadence appears after the second trial starts.",
        )

        events = list(getattr(profiler, "events", []))
        if events:
            self.events.clear()
            for event in reversed(events[-12:]):
                self.events.addItem(
                    f"{self._duration(event['elapsed_seconds'])}  ·  {event['label']}"
                )
        elif self.events.count() == 0:
            self.events.addItem("Waiting for run events…")

    @staticmethod
    def _duration(seconds: float) -> str:
        seconds = max(0, int(seconds))
        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"
