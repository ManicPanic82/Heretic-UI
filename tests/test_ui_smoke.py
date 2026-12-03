import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from heretic_ui.app import MainWindow


def test_main_window_builds_all_pages_and_controls():
    app = QApplication.instance() or QApplication([])
    app.setApplicationName("Heretic UI Tests")
    app.setOrganizationName("Tests")

    window = MainWindow()

    assert window.nav.count() == 7
    assert window.pages.count() == 7
    assert window.progress.value() == 0
    assert window.config_editor.toPlainText()
    assert window.history_list.count() >= 0

    window.close()
    app.processEvents()
