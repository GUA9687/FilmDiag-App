"""Windows roll editor. The same window drives source and packaged launches."""

import argparse
from dataclasses import replace
from pathlib import Path
import sys
from threading import Event

from PySide6.QtCore import (
    QObject, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal, Slot,
)
from PySide6.QtGui import QAction, QIcon, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QComboBox, QDialog, QFileDialog, QFrame,
    QHBoxLayout, QLabel, QLineEdit, QListView, QListWidget, QListWidgetItem,
    QMainWindow, QMessageBox, QProgressBar, QScrollArea, QSplitter,
    QStackedWidget, QVBoxLayout, QWidget,
)

from .gui_controls import Adjustment, CompareView, STYLE, button, pixmap
from .gui_engine import RollSession
from .scans import IMAGE_SUFFIXES


DROP_HINT = "拖入卷文件夹或一组 TIFF、JPEG、PNG 图片。"

GROUPS = {"auto": "自动", "daylight": "日光", "indoor": "室内", "night": "夜景",
          "unknown": "未识别"}


def label(text="", style="subtle"):
    widget = QLabel(text)
    widget.setObjectName(style)
    return widget


def line():
    widget = QFrame()
    widget.setObjectName("rule")
    widget.setFixedHeight(1)
    return widget


def row(*widgets):
    layout = QHBoxLayout()
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(8)
    for widget in widgets:
        if widget is None:
            layout.addStretch()
        else:
            layout.addWidget(widget)
    return layout


class JobBus(QObject):
    progress = Signal(str, int, int, str)
    complete = Signal(str, int, object, str)


class Job(QRunnable):
    def __init__(self, bus, kind, serial, function):
        super().__init__()
        self.bus, self.kind, self.serial, self.function = bus, kind, serial, function

    def run(self):
        try:
            result = self.function()
        except Exception as exc:
            self.bus.complete.emit(self.kind, self.serial, None, str(exc) or type(exc).__name__)
        else:
            self.bus.complete.emit(self.kind, self.serial, result, "")


class ExportDialog(QDialog):
    def __init__(self, window, directory):
        super().__init__(window)
        self.setWindowTitle("导出照片")
        self.setObjectName("exportDialog")
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 18, 22, 18)
        layout.setSpacing(12)
        self.scope = QComboBox()
        self.scope.setObjectName("exportScope")
        self.scope.setAccessibleName("导出范围")
        self.scope.addItem(f"整卷（{len(window.session.frames)} 张）", False)
        selected = len(window.selected_indices())
        if selected:
            self.scope.addItem(f"选中的帧（{selected} 张）", True)
            self.scope.setCurrentIndex(1)
        self.fmt = QComboBox()
        self.fmt.setObjectName("exportFormat")
        self.fmt.setAccessibleName("文件格式")
        self.fmt.addItem("16 位 TIFF", "tiff")
        self.fmt.addItem("JPEG", "jpeg")
        layout.addLayout(row(label("范围"), self.scope, None, label("格式"), self.fmt))
        layout.addWidget(label("导出目录"))
        self.directory = QLineEdit(str(directory))
        self.directory.setObjectName("exportDirectory")
        self.directory.setAccessibleName("导出目录")
        browse = button("浏览…", "browseDirectory", "选择导出目录")
        browse.clicked.connect(self._browse)
        layout.addLayout(row(self.directory, browse))
        self.warning = label()
        self.warning.setWordWrap(True)
        self.warning.hide()
        layout.addWidget(self.warning)
        cancel = button("取消", "cancelExport")
        cancel.clicked.connect(self.reject)
        confirm = button("开始导出", "confirmExport")
        confirm.setDefault(True)
        confirm.clicked.connect(self._confirm)
        layout.addLayout(row(None, cancel, confirm))

    def _browse(self):
        destination = QFileDialog.getExistingDirectory(self, "选择导出目录", self.directory.text())
        if destination:
            self.directory.setText(destination)

    def _confirm(self):
        path = self.directory.text().strip()
        if path and Path(path).is_absolute() and not Path(path).is_file():
            self.accept()
            return
        self.warning.setText("请选择一个目录，或输入目录的完整路径。")
        self.warning.show()


class MainWindow(QMainWindow):
    rollLoaded = Signal()
    previewReady = Signal(int)
    exportFinished = Signal(object)
    operationFailed = Signal(str)

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FilmDiag · 胶片工作台")
        self.setAcceptDrops(True)
        self.resize(1380, 900)
        self.setMinimumSize(800, 550)
        self.setStyleSheet(STYLE)
        self.session = None
        self.current_index = -1
        self.active_job = ""
        self._loading_controls = False
        self._clipboard = None
        self._preview_serial = 0
        self._preview_running = False
        self._preview_request = None
        self._thumb_pending = {}
        self._thumb_running = None
        self._wait_to_close = False
        self._cancel_export = Event()
        self._export_directory = None
        self._source_directory = None
        self._bus = JobBus(self)
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(2)
        queued = Qt.ConnectionType.QueuedConnection
        self._bus.complete.connect(self._completed, queued)
        self._bus.progress.connect(self._progress, queued)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(35)
        self._preview_timer.timeout.connect(self._start_preview)
        central = QWidget()
        central.setObjectName("workspace")
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(self._header())
        self.pages = QStackedWidget()
        self.pages.addWidget(self._empty())
        self.pages.addWidget(self._studio())
        outer.addWidget(self.pages, 1)
        outer.addWidget(self._status_bar())
        self._actions()
        self._update_enabled()

    def _header(self):
        bar = QFrame()
        bar.setObjectName("appBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(18, 9, 18, 9)
        layout.setSpacing(12)
        layout.addWidget(label("FilmDiag", "brand"))
        self.roll_title = label("胶片工作台", "subtitle")
        layout.addWidget(self.roll_title, 1)
        self.open_button = button("打开卷…", "openRoll", "打开卷")
        self.open_button.clicked.connect(self.choose_roll)
        self.export_button = button("导出…", "exportRoll", "导出照片")
        self.export_button.clicked.connect(self.choose_export)
        layout.addWidget(self.open_button)
        layout.addWidget(self.export_button)
        return bar

    def _empty(self):
        page = QWidget()
        page.setObjectName("emptyPage")
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_title = label("打开一卷胶片", "headline")
        self.empty_detail = label(DROP_HINT)
        self.empty_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_detail.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.empty_title)
        layout.addWidget(self.empty_detail)
        layout.addSpacing(8)
        self.empty_button = button("选择卷文件夹…", "chooseEmpty")
        self.empty_button.clicked.connect(self.choose_roll)
        layout.addWidget(self.empty_button, 0, Qt.AlignmentFlag.AlignHCenter)
        return page

    def _studio(self):
        studio = QWidget()
        h = QHBoxLayout(studio)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(0)
        split = QSplitter(Qt.Orientation.Vertical)
        split.setChildrenCollapsible(False)
        workspace = QWidget()
        strip = QVBoxLayout(workspace)
        strip.setContentsMargins(14, 9, 14, 10)
        strip.setSpacing(8)
        self.frame_title = label("", "headline")
        self.frame_info = label()
        self.zoom_out = button("−", "zoomMinus", "缩小对比图")
        self.zoom_fit = button("适应", "zoomFit", "适应窗口")
        self.zoom_in = button("＋", "zoomPlus", "放大对比图")
        self.zoom_native = button("100%", "zoomNative", "一个扫描像素对应一个屏幕像素")
        self.zoom_label = label()
        self.zoom_label.setMinimumWidth(42)
        self.zoom_fit.setMinimumWidth(47)
        strip.addLayout(row(self.frame_title, self.frame_info, None,
                            self.zoom_label, self.zoom_out, self.zoom_in, self.zoom_fit, self.zoom_native))
        self.compare = CompareView()
        self.compare.setToolTip("滚轮缩放，放大后拖动平移，双击切换适应或放大。")
        self.zoom_fit.clicked.connect(self.compare.fit)
        self.zoom_out.clicked.connect(lambda: self.compare.change_zoom(.8))
        self.zoom_in.clicked.connect(lambda: self.compare.change_zoom(1.25))
        self.zoom_native.clicked.connect(lambda: self.compare.set_scale(1.))
        self.compare.zoomChanged.connect(lambda text: self.zoom_label.setText("" if text == "适应" else text))
        self.compare.viewportChanged.connect(self._viewport_changed)
        strip.addWidget(self.compare, 1)
        split.addWidget(workspace)

        tray = QWidget()
        film = QVBoxLayout(tray)
        film.setContentsMargins(14, 6, 14, 6)
        film.setSpacing(5)
        self.total_label = label("卷内照片", "section")
        self.selection_label = label()
        film.addLayout(row(self.total_label, None, self.selection_label))
        self.grid = QListWidget()
        self.grid.setObjectName("grid")
        self.grid.setAccessibleName("卷内照片")
        self.grid.setToolTip("Ctrl 点选、Shift 连选，或从缩略图间的空白处拖动框选")
        self.grid.setDragEnabled(False)
        self.grid.setAcceptDrops(False)
        self.grid.setViewMode(QListView.ViewMode.IconMode)
        self.grid.setMovement(QListView.Movement.Static)
        self.grid.setResizeMode(QListView.ResizeMode.Adjust)
        self.grid.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.grid.setDragDropMode(QAbstractItemView.DragDropMode.NoDragDrop)
        self.grid.setSelectionRectVisible(True)
        self.grid.setUniformItemSizes(True)
        self.grid.setIconSize(QSize(102, 66))
        self.grid.setGridSize(QSize(122, 98))
        self.grid.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.grid.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.grid.currentRowChanged.connect(self._frame_changed)
        self.grid.itemSelectionChanged.connect(self._update_enabled)
        film.addWidget(self.grid)
        split.addWidget(tray)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        split.setSizes([520, 205])
        h.addWidget(split, 1)
        h.addWidget(self._editor())
        return studio

    def _editor(self):
        panel = QFrame()
        panel.setObjectName("editorPanel")
        panel.setFixedWidth(244)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        form = QWidget()
        self.form = form
        layout = QVBoxLayout(form)
        layout.setContentsMargins(15, 13, 15, 14)
        layout.setSpacing(8)
        layout.addWidget(label("单帧调整", "headline"))
        layout.addSpacing(3)
        self.group = QComboBox()
        self.group.setObjectName("group")
        self.group.setAccessibleName("分组")
        for key in ("auto", "daylight", "indoor", "night"):
            self.group.addItem(GROUPS[key], key)
        self.group.currentIndexChanged.connect(self._commit_controls)
        layout.addLayout(row(label("分组"), None, self.group))
        self.adjustments = {}
        for key, title, low, high, default, scale, suffix in (
                ("warmth", "室内暖调保留", 0, 100, 40, 1, "%"),
                ("exposure", "曝光", -30, 30, 0, 10, " EV"),
                ("temperature", "色温", -100, 100, 0, 1, ""),
                ("tint", "色调", -100, 100, 0, 1, ""),
                ("contrast", "反差", -100, 100, 0, 1, ""),
                ("saturation", "饱和度", -100, 100, 0, 1, "")):
            if key == "exposure":
                layout.addWidget(line())
                layout.addWidget(label("基础微调", "section"))
            slider = Adjustment(key, title, low, high, default, scale, suffix)
            if key == "warmth":
                slider.slider.setToolTip("仅在室内分组生效。其他分组可调色温。双击恢复 40%。")
            slider.changed.connect(self._draft_controls)
            slider.committed.connect(self._commit_controls)
            layout.addWidget(slider)
            self.adjustments[key] = slider
        layout.addWidget(line())
        self.undo_button = button("撤销", "undo", "撤销上一步")
        self.redo_button = button("重做", "redo", "重做上一步")
        self.undo_button.clicked.connect(lambda: self._history(False))
        self.redo_button.clicked.connect(lambda: self._history(True))
        layout.addLayout(row(self.undo_button, self.redo_button))
        self.copy_button = button("复制本帧设置", "copySettings")
        self.paste_button = button("粘贴到所选", "pasteSettings")
        self.copy_button.clicked.connect(self._copy)
        self.paste_button.clicked.connect(self._paste)
        layout.addWidget(self.copy_button)
        layout.addWidget(self.paste_button)
        layout.addStretch()
        scroll.setWidget(form)
        outer.addWidget(scroll)
        return panel

    def _status_bar(self):
        bar = QFrame()
        bar.setObjectName("statusBar")
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(16, 4, 16, 5)
        self.status = label("就绪")
        self.status.setObjectName("statusText")
        self.status.setAccessibleName("工作状态")
        self.progress = QProgressBar()
        self.progress.setObjectName("progress")
        self.progress.setAccessibleName("处理进度")
        self.progress.setTextVisible(False)
        self.progress.setFixedWidth(160)
        self.progress.hide()
        layout.addWidget(self.status, 1)
        layout.addWidget(self.progress)
        self.stop_export = button("取消导出", "stopExport")
        self.stop_export.clicked.connect(self.cancel_export)
        self.stop_export.hide()
        layout.addWidget(self.stop_export)
        return bar

    def _actions(self):
        for keys, callback in (
                (QKeySequence.StandardKey.Open, self.choose_roll),
                (QKeySequence.StandardKey.Undo, lambda: self._history(False)),
                (QKeySequence.StandardKey.Redo, lambda: self._history(True)),
                ("Ctrl+Shift+Z", lambda: self._history(True)),
                (QKeySequence.StandardKey.Copy, self._copy),
                (QKeySequence.StandardKey.Paste, self._paste)):
            action = QAction(self)
            action.setShortcut(QKeySequence(keys))
            action.triggered.connect(callback)
            self.addAction(action)

    def _set_status(self, text):
        self.status.setText(text)
        self.status.setToolTip(text)

    def _fail(self, message):
        self._set_status(message)
        self.operationFailed.emit(message)

    def _update_enabled(self):
        ready = self.session is not None and self.current_index >= 0 and not self.active_job
        self.open_button.setEnabled(not self.active_job)
        self.empty_button.setEnabled(not self.active_job)
        self.export_button.setEnabled(ready)
        self.form.setEnabled(ready)
        self.grid.setEnabled(not self.active_job)
        self.undo_button.setEnabled(bool(ready and self.session.can_undo))
        self.redo_button.setEnabled(bool(ready and self.session.can_redo))
        self.copy_button.setEnabled(ready)
        count = len(self.selected_indices())
        self.paste_button.setEnabled(bool(ready and self._clipboard is not None and count))
        self.selection_label.setText(f"已选 {count} 张" if count else "")

    def choose_roll(self):
        if self.active_job:
            return
        source = QFileDialog.getExistingDirectory(self, "打开卷文件夹",
                                                  str(self._source_directory or Path.home()))
        if source:
            self.open_roll(source)

    def open_roll(self, folder):
        if self.active_job:
            return
        if isinstance(folder, (list, tuple)):
            source = [Path(path).resolve() for path in folder]
            if not source:
                return
            folder = source[0].parent
        else:
            source = folder = Path(folder).resolve()
        self.active_job = "open"
        self._preview_timer.stop()
        self._preview_request = None
        self._preview_serial += 1
        self._thumb_pending.clear()
        self.empty_title.setText("正在分析胶片")
        self.empty_detail.setText(folder.name)
        self._update_enabled()
        self._set_status(f"正在打开 {folder.name}…")
        self.progress.setRange(0, 0)
        self.progress.show()

        def load():
            def progress(done, total, name):
                self._bus.progress.emit("open", done, total, str(name))
            session = RollSession.open(source, progress=progress)
            thumbnails = [session.thumbnail(name, max_edge=140) for name in session.frames]
            return folder, session, thumbnails

        self._pool.start(Job(self._bus, "open", 0, load))

    def _show_roll(self, loaded):
        folder, self.session, thumbnails = loaded
        self.current_index = -1
        self._clipboard = None
        self._source_directory = folder.parent
        self._export_directory = folder.parent / (folder.name + "_FilmDiag_GUI")
        name = folder.parent.name if folder.name == "原图" else folder.name
        self.roll_title.setText(name)
        self.roll_title.setToolTip(str(folder))
        self.setWindowTitle(f"{name} · FilmDiag")
        self.grid.blockSignals(True)
        self.grid.clear()
        for frame, thumbnail in zip(self.session.frames, thumbnails):
            tile = QListWidgetItem(QIcon(pixmap(thumbnail)), Path(frame).stem)
            tile.setSizeHint(self.grid.gridSize() - QSize(4, 4))
            tile.setTextAlignment(Qt.AlignmentFlag.AlignHCenter)
            tile.setToolTip(frame)
            self.grid.addItem(tile)
        self.grid.blockSignals(False)
        total = len(thumbnails)
        self.total_label.setText(f"卷内照片  ·  {total} 张")
        self.pages.setCurrentIndex(1)
        origin = "已读取分析缓存" if self.session.cache_hit else "分析完成"
        self._set_status(f"{origin}   ·   {total} 张   ·   调整自动保存在图片所在文件夹")
        self.select_frame(0)
        # Opening shows the first frame without silently limiting export to it.
        self.grid.clearSelection()
        self.rollLoaded.emit()

    def select_frame(self, index):
        if self.session is not None and 0 <= index < len(self.session.frames):
            self.grid.setCurrentRow(index)
            self.grid.scrollToItem(self.grid.item(index))

    def selected_indices(self):
        return sorted(index.row() for index in self.grid.selectedIndexes())

    def _frame_changed(self, index):
        if self.session is None or not 0 <= index < len(self.session.frames):
            return
        self.current_index = index
        self.compare.set_images(None, None)
        self.compare.fit()
        self._sync_editor()

    def _sync_editor(self):
        name = self.session.frames[self.current_index]
        settings = self.session.settings(name)
        self._loading_controls = True
        try:
            group = self.session.auto_group(name)
            self.group.setItemText(0, f"自动（{GROUPS.get(group, group)}）")
            self.group.setCurrentIndex(self.group.findData(settings.group))
            for key, adjustment in self.adjustments.items():
                adjustment.set_value(getattr(settings, key))
            self.frame_title.setText(Path(name).stem)
            selected = group if settings.group == "auto" else settings.group
            self.adjustments["warmth"].setEnabled(selected == "indoor")
            self.frame_info.setText(f"{self.current_index + 1} / {len(self.session.frames)}"
                                    f"   ·   {GROUPS.get(selected, selected)}")
        finally:
            self._loading_controls = False
        self._request_preview(settings)
        self._update_enabled()

    def _settings_from_controls(self):
        current = self.session.settings(self.session.frames[self.current_index])
        return replace(current, group=self.group.currentData(),
                       **{k: a.value() for k, a in self.adjustments.items()})

    def _draft_controls(self):
        if self._loading_controls or self.active_job or self.current_index < 0:
            return
        self._request_preview(self._settings_from_controls())

    def _commit_controls(self):
        if self._loading_controls or self.active_job or self.current_index < 0:
            return
        name = self.session.frames[self.current_index]
        try:
            changes = self.session.set_settings(name, self._settings_from_controls())
        except (OSError, ValueError) as exc:
            self._sync_editor()
            return self._fail(f"保存调整失败 · {exc}")
        if changes:
            self._refresh_thumbs(changes)
            self._sync_editor()
            self._set_status(f"已保存 {Path(name).stem} 的调整")

    def _viewport_changed(self):
        if self.session is not None and self.current_index >= 0 and not self.compare.panes[0].image.isNull():
            self._request_preview(self._settings_from_controls())

    def _request_preview(self, settings):
        self._preview_serial += 1
        self._preview_request = (self.session, self.current_index, settings,
                                 self.compare.visible_bounds(), self._preview_serial)
        if not self._preview_timer.isActive():
            self._preview_timer.start()

    def _start_preview(self):
        if self._preview_running or self._preview_request is None or self._wait_to_close:
            return
        session, index, settings, bounds, serial = self._preview_request
        self._preview_request = None
        self._preview_running = True
        name = session.frames[index]
        def render():
            images = (session.preview(name, max_edge=900, settings=settings) if bounds is None
                      else session.native_preview(name, bounds, settings=settings))
            return session, index, bounds, images

        self._pool.start(Job(self._bus, "preview", serial, render))

    def _refresh_thumbs(self, changed):
        self._thumb_pending.update(dict.fromkeys(changed))
        self._start_thumb()

    def _start_thumb(self):
        if self._thumb_running or not self._thumb_pending or self._wait_to_close:
            return
        name = next(iter(self._thumb_pending))
        del self._thumb_pending[name]
        session = self.session
        self._thumb_running = (session, name, session.settings(name))
        self._pool.start(Job(self._bus, "thumb", 0, lambda: session.thumbnail(name)))

    def _copy(self):
        if self.active_job or self.current_index < 0:
            return
        name = self.session.frames[self.current_index]
        self._clipboard = self.session.settings(name)
        self._set_status(f"已复制 {Path(name).stem} 的设置   ·   在卷内选择目标照片后粘贴")
        self._update_enabled()

    def _paste(self):
        if self.active_job or self._clipboard is None or self.session is None:
            return
        names = [self.session.frames[i] for i in self.selected_indices()]
        if not names:
            return
        try:
            changed = self.session.apply_settings(names, self._clipboard)
        except (OSError, ValueError) as exc:
            return self._fail(f"保存调整失败 · {exc}")
        self._refresh_thumbs(changed)
        self._sync_editor()
        self._set_status(f"已粘贴到 {len(names)} 张照片   ·   更新 {len(changed)} 张")

    def _history(self, redo):
        if self.active_job or self.session is None:
            return
        try:
            changed = self.session.redo() if redo else self.session.undo()
        except (OSError, ValueError) as exc:
            return self._fail(f"保存调整失败 · {exc}")
        if changed:
            self._refresh_thumbs(changed)
            self._sync_editor()
            self._set_status(f"{'已重做' if redo else '已撤销'} {len(changed)} 张照片的调整")

    def choose_export(self):
        if self.session is None or self.active_job:
            return
        dialog = ExportDialog(self, self._export_directory)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            indices = self.selected_indices() if dialog.scope.currentData() else None
            self.export_frames(dialog.directory.text().strip(), dialog.fmt.currentData(), indices)

    def export_frames(self, directory, fmt="tiff", indices=None):
        if self.session is None or self.active_job:
            return
        session = self.session
        names = list(session.frames) if indices is None else [session.frames[i] for i in indices]
        if not names:
            return self._fail("请选择至少一张照片。")
        self.active_job = "export"
        self._cancel_export.clear()
        self.stop_export.setEnabled(True)
        self.stop_export.show()
        self._export_directory = Path(directory)
        self._update_enabled()
        self._set_status(f"正在导出 {len(names)} 张照片…")
        self.progress.setRange(0, len(names))
        self.progress.setValue(0)
        self.progress.show()

        def export():
            return session.export(names, directory, fmt, cancelled=self._cancel_export.is_set,
                                  progress=lambda n, total, msg: self._bus.progress.emit(
                                      "export", n, total, str(msg)))

        self._pool.start(Job(self._bus, "export", 0, export))

    def cancel_export(self):
        if self.active_job == "export":
            self._cancel_export.set()
            self.stop_export.setEnabled(False)
            self._set_status("正在取消，已导出的文件会保留…")

    @Slot(str, int, int, str)
    def _progress(self, kind, done, total, message):
        if kind != self.active_job or (kind == "export" and self._cancel_export.is_set()):
            return
        verb = "导出" if kind == "export" else "分析"
        self.progress.setRange(0, total)
        self.progress.setValue(done)
        self._set_status(f"{verb} {done}/{total}   ·   {message}")

    @Slot(str, int, object, str)
    def _completed(self, kind, serial, result, error):
        if kind == "thumb":
            session, name, settings = self._thumb_running
            self._thumb_running = None
            if session is self.session and session.settings(name) == settings and not self._wait_to_close:
                if error:
                    self._fail(f"缩略图失败 · {error}")
                else:
                    self.grid.item(session.frames.index(name)).setIcon(QIcon(pixmap(result)))
            self._start_thumb()
        elif kind == "preview":
            self._preview_running = False
            if not self._wait_to_close:
                latest = serial == self._preview_serial
                if latest and error:
                    self._fail(f"预览失败 · {error}")
                elif not error:
                    session, index, bounds, (original, adjusted) = result
                    # Keep painting completed previews during a long slider drag,
                    # even when the cursor already requested the next value.
                    dragging = any(item.slider.isSliderDown() for item in self.adjustments.values())
                    if (session is self.session and index == self.current_index
                            and bounds == self.compare.visible_bounds() and (latest or dragging)):
                        if bounds is None:
                            self.compare.set_images(original, adjusted, session.dimensions(session.frames[index]))
                        else:
                            self.compare.set_tiles(bounds, original, adjusted)
                        self.previewReady.emit(index)
            self._start_preview()
        else:
            self.active_job = ""
            self.progress.hide()
            self.stop_export.hide()
            self.empty_title.setText("打开一卷胶片")
            self.empty_detail.setText(DROP_HINT)
            if error:
                if self.session is not None and kind == "open":
                    self._sync_editor()
                self._fail(f"{'打开卷' if kind == 'open' else '导出'}失败 · {error}")
            elif kind == "open" and not self._wait_to_close:
                self._show_roll(result)
            elif kind == "export":
                action = "已取消，已导出" if self._cancel_export.is_set() else "已导出"
                self._set_status(f"{action} {len(result)} 张   ·   {self._export_directory}")
                self.exportFinished.emit(result)
            self._update_enabled()
        if self._wait_to_close and not (self._preview_running or self._thumb_running or self.active_job):
            self.close()

    def closeEvent(self, event):
        if self.active_job == "export" and not self._cancel_export.is_set():
            answer = QMessageBox.question(
                self, "正在导出", "中止本次导出并关闭窗口？已经写好的照片会保留。",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No)
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.cancel_export()
        self._preview_timer.stop()
        self._preview_request = None
        self._thumb_pending.clear()
        if self.active_job or self._preview_running or self._thumb_running:
            self._wait_to_close = True
            self.centralWidget().setEnabled(False)
            self._set_status("完成当前操作后将关闭窗口…")
            event.ignore()
        else:
            super().closeEvent(event)

    def _drop_source(self, event):
        urls = event.mimeData().urls()
        if self.active_job or not urls or any(not u.isLocalFile() or not u.toLocalFile() for u in urls):
            return None
        paths = [Path(url.toLocalFile()) for url in urls]
        if len(paths) == 1 and paths[0].is_dir():
            return paths[0]
        if all(path.suffix.lower() in IMAGE_SUFFIXES and path.is_file()
               for path in paths):
            return paths
        return None

    def dragEnterEvent(self, event):
        if self._drop_source(event) is not None:
            event.acceptProposedAction()

    def dropEvent(self, event):
        source = self._drop_source(event)
        if source is not None:
            event.acceptProposedAction()
            self.open_roll(source)


def main(argv=None):
    parser = argparse.ArgumentParser(description="FilmDiag 胶片工作台")
    parser.add_argument("paths", nargs="*", help="卷文件夹或一个或多个扫描文件")
    args = parser.parse_args(argv)
    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("FilmDiag")
    window = MainWindow()
    window.show()
    if args.paths:
        folder = len(args.paths) == 1 and Path(args.paths[0]).is_dir()
        QTimer.singleShot(0, lambda: window.open_roll(args.paths[0] if folder else args.paths))
    return app.exec()
