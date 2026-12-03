"""Interaction regressions for the optional Qt desktop editor."""

from threading import Event
from time import monotonic

import numpy as np
from PIL import Image
import pytest

pytest.importorskip("PySide6.QtTest")
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QStyle, QStyleOptionSlider

from filmdiag.gui import MainWindow


def wait_until(predicate):
    deadline = monotonic() + 15
    while not predicate():
        assert monotonic() < deadline, "Timed out waiting for a Qt worker or event"
        QTest.qWait(10)


@pytest.fixture
def studio(tmp_path):
    app = QApplication.instance() or QApplication(["FilmDiag tests", "-platform", "offscreen"])
    window = MainWindow()
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.show()
    y, x = np.indices((180, 240))
    rgb = np.stack((x, y, x // 2 + y // 2), axis=-1).astype(np.uint8)
    for i in range(3):
        Image.fromarray(np.roll(rgb, i, axis=2)).save(tmp_path / f"IMG0{i}.png")
    yield window
    window.close()
    wait_until(lambda: not window.isVisible())
    app.processEvents()


def drop_folder(window, url):
    mime = QMimeData()
    mime.setUrls([url])
    args = (Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier)
    pos = QPointF(20, 20)
    try:
        enter = QDragEnterEvent(pos, *args)
    except TypeError:  # Earlier Qt 6 releases accept only an integer point.
        enter = QDragEnterEvent(pos.toPoint(), *args)
    QApplication.sendEvent(window, enter)
    drop = QDropEvent(pos, *args)
    QApplication.sendEvent(window, drop)
    return enter.isAccepted(), drop.isAccepted()


def click_frame(window, index, modifiers=Qt.KeyboardModifier.NoModifier):
    rect = window.grid.visualItemRect(window.grid.item(index))
    QTest.mouseClick(window.grid.viewport(), Qt.MouseButton.LeftButton,
                     modifiers, rect.center())


def test_drop_reset_and_multi_frame_history(studio, tmp_path):
    window = studio
    assert drop_folder(window, QUrl("https://example.invalid/roll")) == (False, False)
    assert window.session is None and not window.active_job
    assert drop_folder(window, QUrl.fromLocalFile(str(tmp_path))) == (True, True)
    wait_until(lambda: window.session is not None)
    assert window.grid.count() == 3

    window.group.setCurrentIndex(window.group.findData("daylight"))
    assert not window.adjustments["warmth"].isEnabled()
    window.group.setCurrentIndex(window.group.findData("indoor"))
    slider = window.adjustments["warmth"].slider
    QTest.keyClick(slider, Qt.Key.Key_Right)
    assert slider.value() == 41
    option = QStyleOptionSlider()
    slider.initStyleOption(option)
    handle = slider.style().subControlRect(QStyle.ComplexControl.CC_Slider, option,
                                            QStyle.SubControl.SC_SliderHandle, slider)
    QTest.mouseDClick(slider, Qt.MouseButton.LeftButton, pos=handle.center())
    first, second, third = window.session.frames
    assert slider.value() == 40 and window.session.settings(first).warmth == 40

    QTest.keyClick(window.adjustments["exposure"].slider, Qt.Key.Key_Right)
    QTest.mouseClick(window.copy_button, Qt.MouseButton.LeftButton)
    click_frame(window, 1)
    click_frame(window, 2, Qt.KeyboardModifier.ControlModifier)
    assert window.selected_indices() == [1, 2]
    for control, exposure in ((window.paste_button, .1), (window.undo_button, 0),
                              (window.redo_button, .1)):
        QTest.mouseClick(control, Qt.MouseButton.LeftButton)
        assert window.session.settings(first).exposure == .1
        assert [window.session.settings(f).exposure for f in (second, third)] == [exposure] * 2


def test_late_preview_never_paints_a_previous_frame(studio, tmp_path, monkeypatch):
    window = studio
    shown = []
    window.previewReady.connect(shown.append)
    window.open_roll(tmp_path)
    wait_until(lambda: shown == [0])
    original_preview = window.session.preview
    started, release = Event(), Event()
    _, slow, last = window.session.frames

    def gated_preview(name, *args, **kwargs):
        if name == slow:
            started.set()
            assert release.wait(15)
        return original_preview(name, *args, **kwargs)

    monkeypatch.setattr(window.session, "preview", gated_preview)
    try:
        click_frame(window, 1)
        wait_until(started.is_set)
        click_frame(window, 2)
    finally:
        release.set()
    wait_until(lambda: shown[-1] == 2)
    assert shown == [0, 2]
    expected, _ = original_preview(last)
    rendered = window.compare.panes[0].image.toImage().pixelColor(90, 25)
    assert rendered.getRgb()[:3] == tuple(expected[25, 90].tolist())
