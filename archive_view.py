"""Grouped experiment browser for the desktop application."""

from collections import defaultdict
from math import ceil, floor, log10
from pathlib import Path

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSplitter,
    QTableView, QToolTip, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from experiment_archive import ARCHITECTURES, COLORS, COLUMNS, load_experiments, port_counts, write_excel


TABLE_COLUMNS = (
    ("run_id", "Прогон"), ("links", "Связей"), ("faulty", "Неиспр."),
    ("generated", "Поступило"), ("completed", "Выпущено"),
    ("rejection_rate", "Отказы, %"), ("worked_neurons", "Нейроны"),
)
METRICS = (
    ("completed", "Выпущенные заявки", "#66bb6a"),
    ("rejection_rate", "Отказы, %", "#ef5350"),
    ("worked_neurons", "Нейроны завершили", "#4fc3f7"),
)


class ExperimentTable(QAbstractTableModel):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict] = []

    def set_records(self, records: list[dict]) -> None:
        self.beginResetModel()
        self.records = records
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self.records)

    def columnCount(self, parent=QModelIndex()) -> int:
        return 0 if parent.isValid() else len(TABLE_COLUMNS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if orientation == Qt.Horizontal and 0 <= section < len(TABLE_COLUMNS):
            key, label = TABLE_COLUMNS[section]
            if role == Qt.DisplayRole:
                return label
            if role == Qt.ToolTipRole:
                return "Нейроны, завершившие хотя бы одну обработку" if key == "worked_neurons" else dict(COLUMNS)[key]
        return None

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid() and role == Qt.DisplayRole:
            key = TABLE_COLUMNS[index.column()][0]
            value = self.records[index.row()][key]
            return f"{value:.2%}" if key == "rejection_rate" else str(value)
        if role == Qt.TextAlignmentRole:
            return Qt.AlignRight | Qt.AlignVCenter
        return None


class DependencyChart(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(265, 238)
        self.records: list[dict] = []
        self.metric_index = 0
        self.axis = "faulty"
        self.axis_title = "Неисправных нейронов"
        self.setMouseTracking(True)
        self.targets: list[tuple[QPointF, str]] = []
        self.hovered = ""

    def mouseMoveEvent(self, event) -> None:
        cursor = event.position()

        def distance(target):
            return (cursor - target[0]).manhattanLength()

        nearest = min(reversed(self.targets), key=distance, default=None)
        hovered = nearest[1] if nearest is not None and distance(nearest) <= 14 else ""
        if hovered != self.hovered:
            self.hovered = hovered
            if hovered:
                QToolTip.showText(event.globalPosition().toPoint(), hovered, self)
            else:
                QToolTip.hideText()
            self.update()

    def leaveEvent(self, event) -> None:
        self.hovered = ""
        QToolTip.hideText()
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.fillRect(self.rect(), QColor("#20252c"))
        self.targets.clear()
        if not self.records:
            painter.setPen(QColor("#a8b2bf"))
            painter.drawText(self.rect(), Qt.AlignCenter, "В этой группе нет завершённых прогонов")
            return

        key, title, highlight = METRICS[self.metric_index]
        percent = key == "rejection_rate"
        groups = defaultdict(lambda: defaultdict(list))
        for row in self.records:
            y = row[key] * (100 if percent else 1)
            groups[row["architecture"]][row[self.axis]].append((row["run_id"], y))
        x_values = sorted({row[self.axis] for row in self.records})
        xmin, xmax = x_values[0], x_values[-1]
        peak = max(row[key] for row in self.records) * (100 if percent else 1)
        target_step = max(0.1 if percent else 1, peak / 4)
        magnitude = 10 ** floor(log10(target_step))
        step = next(multiple * magnitude for multiple in (1, 2, 5, 10) if multiple * magnitude >= target_step)
        divisions = max(1, ceil(peak / step))
        ymax = divisions * step
        area = QRectF(48, 36, max(1, self.width() - 69), max(1, self.height() - 98))

        def place(x, y):
            ratio = (x - xmin) / (xmax - xmin) if xmax != xmin else 0.5
            return QPointF(area.left() + ratio * area.width(), area.bottom() - y / ymax * area.height())

        def display(y):
            return f"{y:.2f}%" if percent else f"{y:.2f}".rstrip("0").rstrip(".")

        def marker(point, color, label, size):
            self.targets.append((point, label))
            painter.setBrush(color)
            painter.setPen(Qt.NoPen)
            radius = size + 3 if label == self.hovered else size
            painter.drawEllipse(point, radius, radius)

        painter.setPen(QColor("#dce4ec"))
        painter.drawText(QRectF(10, 4, self.width() - 20, 24), Qt.AlignCenter, title)
        for index in range(divisions + 1):
            y = place(xmin, index * step).y()
            painter.setPen(QColor("#3a4653"))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(QColor("#a8b2bf"))
            value = index * step
            text = f"{value:g}" if value < 1000 else f"{value / 1000:g}к"
            painter.drawText(QRectF(0, y - 10, area.left() - 6, 20), Qt.AlignRight | Qt.AlignVCenter, text)
        ticks = x_values if len(x_values) <= 7 else [x_values[round((len(x_values) - 1) * i / 6)] for i in range(7)]
        for x in ticks:
            px = place(x, 0).x()
            painter.drawText(QRectF(px - 15, area.bottom() + 4, 30, 18), Qt.AlignCenter, str(x))
        painter.drawText(QRectF(0, area.bottom() + 21, self.width(), 18), Qt.AlignCenter, self.axis_title)

        legend_left = 10
        for kind, group in groups.items():
            color = QColor(highlight if len(groups) == 1 else COLORS[kind])
            faint = QColor(color)
            faint.setAlpha(96)
            averages = []
            for x, runs in sorted(group.items()):
                ys = [y for _, y in runs]
                mean = sum(ys) / len(ys)
                point = place(x, mean)
                label = (f"{ARCHITECTURES[kind]} · {self.axis_title.lower()}: {x}\n"
                         f"Среднее: {display(mean)} · прогонов: {len(runs)}\n"
                         f"Мин: {display(min(ys))} · макс: {display(max(ys))}")
                averages.append((point, label))
                for run_id, y in runs:
                    marker(place(x, y), faint, f"Прогон №{run_id} · {title}: {display(y)}", 3)
            painter.setPen(QPen(color, 2.5))
            painter.drawPolyline(QPolygonF([point for point, _ in averages]))
            for point, label in averages:
                marker(point, color, label, 5)
            name = ARCHITECTURES[kind]
            painter.setPen(color)
            painter.drawText(legend_left, self.height() - 8, name)
            legend_left += painter.fontMetrics().horizontalAdvance(name) + 15


class AnalyticsPanel(QWidget):
    def __init__(self, recorder, parent=None):
        super().__init__(parent)
        self.recorder = recorder
        self.records: list[dict] = []
        self.selection: list[dict] = []
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.scope = QLabel("Архив экспериментов")
        self.scope.setObjectName("sectionTitle")
        header.addWidget(self.scope, 1)
        reload_button = QPushButton("Обновить")
        reload_button.clicked.connect(self.refresh)
        header.addWidget(reload_button)
        self.btn_export = QPushButton("Экспорт Excel…")
        self.btn_export.clicked.connect(self._export_excel)
        header.addWidget(self.btn_export)
        layout.addLayout(header)

        splitter = QSplitter(Qt.Horizontal)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabel("Группы экспериментов")
        self.tree.setMinimumWidth(178)
        self.tree.currentItemChanged.connect(self._select_group)
        splitter.addWidget(self.tree)

        table_panel = QWidget()
        table_layout = QVBoxLayout(table_panel)
        table_layout.setContentsMargins(0, 0, 0, 0)
        self.table = QTableView()
        self.table_model = ExperimentTable()
        self.table.setModel(self.table_model)
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.setSelectionMode(QTableView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().hide()
        columns = self.table.horizontalHeader()
        columns.setMinimumSectionSize(38)
        columns.setSectionResizeMode(QHeaderView.ResizeToContents)
        columns.setStretchLastSection(True)
        self.table.selectionModel().currentRowChanged.connect(self._show_details)
        table_layout.addWidget(self.table, 1)
        self.details = QLabel()
        self.details.setTextFormat(Qt.PlainText)
        self.details.setWordWrap(True)
        table_layout.addWidget(self.details)
        splitter.addWidget(table_panel)

        chart_panel = QWidget()
        chart_layout = QVBoxLayout(chart_panel)
        chart_layout.setContentsMargins(8, 0, 0, 0)
        self.chart = DependencyChart()
        self.metrics = QButtonGroup(self)
        for index, (_, title, _) in enumerate(METRICS):
            button = QPushButton(title)
            button.setCheckable(True)
            self.metrics.addButton(button, index)
            chart_layout.addWidget(button)
        self.metrics.button(0).setChecked(True)
        self.metrics.idClicked.connect(self._select_metric)
        self.axis = QComboBox()
        self.axis.addItem("Неисправных нейронов", "faulty")
        self.axis.addItem("Число связей", "links")
        self.axis.addItem("Число слоёв", "layers")
        self.axis.currentIndexChanged.connect(self._select_axis)
        self.axis.setToolTip("Ось X. Неисправные нейроны учитываются на последнем сохранённом состоянии.")
        chart_layout.addWidget(self.axis)
        chart_layout.addWidget(self.chart, 1)
        splitter.addWidget(chart_panel)
        splitter.setSizes([200, 610, 350])
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 1)
        layout.addWidget(splitter, 1)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()

    def refresh(self) -> None:
        records = load_experiments(self.recorder.db)
        if records == self.records and self.tree.topLevelItemCount():
            return
        self.records = records
        selected = self.tree.currentItem()
        old_key = selected.data(0, Qt.UserRole) if selected else ()
        self.tree.blockSignals(True)
        self.tree.clear()
        root = QTreeWidgetItem(self.tree, ["Все эксперименты"])
        root.setData(0, Qt.UserRole, ())
        items = {(): root}
        grouped = defaultdict(set)
        for row in records:
            grouped[row["architecture"], row["layers"]].add(row["faulty"])
        for kind, title in ARCHITECTURES.items():
            group = QTreeWidgetItem(root, [title])
            group.setData(0, Qt.UserRole, (kind,))
            items[(kind,)] = group
            layers = {layer for arch, layer in grouped if arch == kind}
            if kind == "matrix16":
                layers.update(range(12, 17))
            for layer in sorted(layers):
                child = QTreeWidgetItem(group, [f"{layer} слоёв"])
                child.setData(0, Qt.UserRole, (kind, layer))
                items[kind, layer] = child
                for faulty in sorted(grouped[kind, layer]):
                    leaf = QTreeWidgetItem(child, [f"Неисправно: {faulty}"])
                    leaf.setData(0, Qt.UserRole, (kind, layer, faulty))
                    items[kind, layer, faulty] = leaf
        root.setExpanded(True)
        item = items.get(old_key, root)
        parent = item.parent()
        while parent is not None:
            parent.setExpanded(True)
            parent = parent.parent()
        self.tree.setCurrentItem(item)
        self.tree.blockSignals(False)
        self._select_group(item)

    def _select_group(self, item, _previous=None) -> None:
        if item is None:
            return
        key = item.data(0, Qt.UserRole)
        self.selection = [
            row for row in self.records
            if (row["architecture"], row["layers"], row["faulty"])[:len(key)] == key
        ]
        parts = [item.text(0)]
        parent = item.parent()
        while parent is not None and parent.parent() is not None:
            parts.insert(0, parent.text(0))
            parent = parent.parent()
        self.scope.setText(" / ".join(parts))
        self.table_model.set_records(self.selection)
        self.chart.records = [row for row in self.selection if row["finished"]]
        self.chart.update()
        self.details.clear()
        self.btn_export.setEnabled(bool(self.selection))
        self._update_chart_status()
        if self.selection:
            self.table.selectRow(0)
            self._show_details(self.table_model.index(0, 0))

    def _update_chart_status(self) -> None:
        note = "Линии соединяют средние. Наведи курсор на точку, чтобы увидеть значения."
        if self.chart.records and len({row[self.chart.axis] for row in self.chart.records}) == 1:
            note = "В группе одно значение по оси X. Для линии выбери более широкую группу или другую ось."
        count = len(self.chart.records)
        if count:
            note = f" На графике завершённых: {count}. {note}"
        else:
            note = " На графике появятся завершённые прогоны."
        self.status.setText(f"Прогонов в группе: {len(self.selection)}.{note}")

    def _show_details(self, index, _previous=None) -> None:
        if index.isValid():
            row = self.selection[index.row()]
            inputs, outputs = port_counts(self.recorder.db, row)
            by_input = " · ".join(f"{port}: {received}" for port, received, _, _ in inputs)
            by_output = " · ".join(f"{port}: {released}" for port, released in outputs)
            bottom = "по выходам" if row["architecture"] == "matrix16" else "по нижнему слою"
            self.details.setText(
                f"Прогон №{row['run_id']} · {row['name']}\n"
                f"Ширины: {row['widths']} · отключённые входы: {row['disabled_inputs'] or '—'}\n"
                f"Отказано: {row['rejected']} · активно: {row['active']}\n"
                f"По входам: {by_input or '—'} · {bottom}: {by_output or '—'}"
            )

    def _select_metric(self, metric: int) -> None:
        self.chart.metric_index = metric
        self.chart.update()

    def _select_axis(self, _index: int) -> None:
        self.chart.axis = self.axis.currentData()
        self.chart.axis_title = self.axis.currentText()
        self.chart.update()
        self._update_chart_status()

    def _export_excel(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Сохранить выбранную группу", str(Path.home() / "Эксперименты.xlsx"), "Книга Excel (*.xlsx)",
        )
        if not path:
            return
        if not path.lower().endswith(".xlsx"):
            path += ".xlsx"
        try:
            write_excel(path, self.selection, self.recorder.db)
        except (OSError, ImportError) as exc:
            self.status.setText(f"Не удалось сохранить Excel: {exc}")
        else:
            self.status.setText(f"Сохранено {len(self.selection)} прогонов · {path}")
