"""Grouped experiment browser for the desktop application."""

import sqlite3
from collections import defaultdict
from contextlib import closing, contextmanager
from datetime import datetime
from math import ceil, floor, log10
from pathlib import Path
from statistics import mean

from PySide6.QtCore import QAbstractTableModel, QModelIndex, QPointF, QRectF, QSignalBlocker, Qt
from PySide6.QtGui import QColor, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QSplitter,
    QTableView, QToolTip, QTreeWidget, QTreeWidgetItem, QVBoxLayout, QWidget,
)

from experiment_archive import (
    ARCHITECTURES, CALIBRATION, COLORS, COLUMNS, SURVIVAL_TARGET,
    calibration_rows, load_experiments, port_counts, series_statistics, write_excel,
)


TABLE_COLUMNS = (
    ("run_id", "Прогон"), ("architecture_name", "Сеть"), ("layers", "Слоёв"),
    ("links", "Связей"), ("faulty", "Неиспр."),
    ("generated", "Поступило"), ("completed", "Выпущено"),
    ("rejection_rate", "Отказы, %"), ("worked_neurons", "Нейроны"),
    ("tick_probability", "p за такт"), ("survival_rate", "Уцелело, %"),
    ("method", "Метод"),
)
METRICS = (
    ("completed", "Выпущенные заявки", "#66bb6a"),
    ("rejection_rate", "Отказы, %", "#ef5350"),
    ("worked_neurons", "Нейроны завершили", "#4fc3f7"),
    ("survival_rate", "Уцелело среди уязвимых, %", "#4fc3f7"),
    ("completion_rate", "Доля выпуска, %", "#66bb6a"),
)
SURVIVAL_METRIC = next(i for i, (key, _, _) in enumerate(METRICS) if key == "survival_rate")
COMPLETION_METRIC = next(i for i, (key, _, _) in enumerate(METRICS) if key == "completion_rate")
LINK_COMPARISON = ("compare_links",)
LINK_FACTORS = {"Базовая конфигурация", "Число связей"}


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
                if key == "tick_probability":
                    return "Вероятность неисправности одного выбранного нейрона за один такт"
                return "Нейроны, завершившие хотя бы одну обработку" if key == "worked_neurons" else dict(COLUMNS)[key]
        return None

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid() and role == Qt.DisplayRole:
            key = TABLE_COLUMNS[index.column()][0]
            value = self.records[index.row()][key]
            if value is None:
                return "—"
            if key == "tick_probability":
                return f"{value:g}"
            return f"{value:.2%}" if key in ("rejection_rate", "survival_rate") else str(value)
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
        percent = key in ("rejection_rate", "survival_rate", "completion_rate")
        groups = defaultdict(lambda: defaultdict(list))
        for row in self.records:
            y = row[key] * (100 if percent else 1)
            groups[row["architecture"], row["method"]][row[self.axis]].append((row["run_id"], y))
        x_values = sorted({row[self.axis] for row in self.records})
        xmin, xmax = x_values[0], x_values[-1]
        # Для p уровни идут по порядку, включая контроль с p=0.
        discrete = self.axis == "tick_probability"
        positions = {x: i for i, x in enumerate(x_values)}
        peak = max(row[key] for row in self.records) * (100 if percent else 1)
        target_step = max(0.0001 if percent else 1, peak / 4)
        magnitude = 10 ** floor(log10(target_step))
        step = next(multiple * magnitude for multiple in (1, 2, 5, 10) if multiple * magnitude >= target_step)
        divisions = max(1, ceil(peak / step))
        if key in ("survival_rate", "completion_rate"):
            divisions, step = 4, 25
        ymax = divisions * step
        area = QRectF(56, 36, max(1, self.width() - 86), max(1, self.height() - 98))

        def place(x, y):
            ratio = (x - xmin) / (xmax - xmin) if xmax != xmin else 0.5
            if discrete and xmax != xmin:
                ratio = positions[x] / (len(x_values) - 1)
            return QPointF(area.left() + ratio * area.width(), area.bottom() - y / ymax * area.height())

        def display(y):
            return f"{y:.4f}%" if percent else f"{y:.2f}".rstrip("0").rstrip(".")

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
        if key == "survival_rate":
            y = place(xmin, SURVIVAL_TARGET * 100).y()
            painter.setPen(QPen(QColor("#ffca28"), 1.5, Qt.DashLine))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.drawText(QRectF(area.left(), y - 20, area.width(), 18),
                             Qt.AlignRight | Qt.AlignVCenter, f"Цель {SURVIVAL_TARGET:.0%}")
        limit = min(7, max(2, int(area.width() / (55 if discrete else 30)) + 1))
        ticks = x_values if len(x_values) <= limit else [
            x_values[round((len(x_values) - 1) * i / (limit - 1))] for i in range(limit)]
        for x in ticks:
            px = place(x, 0).x()
            painter.drawText(QRectF(px - 27, area.bottom() + 4, 54, 18), Qt.AlignCenter, f"{x:g}")
        painter.drawText(QRectF(0, area.bottom() + 21, self.width(), 18), Qt.AlignCenter, self.axis_title)

        legend_left = 10
        shown = set()
        for (kind, method), group in groups.items():
            color = QColor(highlight if len(groups) == 1 else COLORS[kind])
            faint = QColor(color)
            faint.setAlpha(96)
            averages = []
            for x, runs in sorted(group.items()):
                ys = [y for _, y in runs]
                mean = sum(ys) / len(ys)
                point = place(x, mean)
                label = (f"{ARCHITECTURES[kind]} · {method} · {self.axis_title.lower()}: {x}\n"
                         f"Среднее: {display(mean)} · прогонов: {len(runs)}\n"
                         f"Мин: {display(min(ys))} · макс: {display(max(ys))}")
                averages.append((point, label))
                for run_id, y in runs:
                    marker(place(x, y), faint, f"Прогон №{run_id} · {method} · {title}: {display(y)}", 3)
            painter.setPen(QPen(color, 2.5, Qt.DashLine if method == "Транзит" else Qt.SolidLine))
            painter.drawPolyline(QPolygonF([point for point, _ in averages]))
            for point, label in averages:
                marker(point, color, label, 5)
            if kind in shown:
                continue
            shown.add(kind)
            name = ARCHITECTURES[kind]
            painter.setPen(color)
            painter.drawText(legend_left, self.height() - 8, name)
            legend_left += painter.fontMetrics().horizontalAdvance(name) + 15


class AnalyticsPanel(QWidget):
    def __init__(self, recorder, parent=None):
        super().__init__(parent)
        self.recorder = recorder
        self._source_records: list[dict] = []
        self.records: list[dict] = []
        self.selection: list[dict] = []
        self._previous_chart = None
        self._init_ui()

    def _init_ui(self) -> None:
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        self.source = QComboBox()
        self.source.setAccessibleName("Источник статистики")
        self._list_sources()
        self.source.currentIndexChanged.connect(self.refresh)
        header.addWidget(self.source)
        self.include_flat = QCheckBox()
        self.include_flat.setToolTip("У этих пирамид и ромбов ширина всех слоёв одинакова, как у матрицы.")
        self.include_flat.hide()
        self.include_flat.toggled.connect(self._filter_records)
        header.addWidget(self.include_flat)
        header.addStretch()
        self.scope = QLabel("Архив экспериментов")
        self.scope.setObjectName("sectionTitle")
        self.scope.setWordWrap(True)
        reload_button = QPushButton("Обновить")
        reload_button.clicked.connect(self.refresh)
        header.addWidget(reload_button)
        self.btn_export = QPushButton("Экспорт Excel…")
        self.btn_export.clicked.connect(self._export_excel)
        header.addWidget(self.btn_export)
        layout.addLayout(header)
        layout.addWidget(self.scope)

        splitter = QSplitter(Qt.Horizontal)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabel("Группы экспериментов")
        self.tree.setIndentation(14)
        self.tree.setMinimumWidth(178)
        self.tree.currentItemChanged.connect(self._select_group)
        splitter.addWidget(self.tree)

        table_panel = QWidget()
        table_layout = QVBoxLayout(table_panel)
        table_layout.setContentsMargins(0, 0, 0, 0)
        self.link_summary = QLabel()
        self.link_summary.setTextFormat(Qt.RichText)
        self.link_summary.hide()
        table_layout.addWidget(self.link_summary)
        self.table = QTableView()
        self.table_model = ExperimentTable()
        self.table.setModel(self.table_model)
        self.table.setSelectionBehavior(QTableView.SelectRows)
        self.table.setSelectionMode(QTableView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.verticalHeader().hide()
        columns = self.table.horizontalHeader()
        columns.setMinimumSectionSize(38)
        columns.setSectionResizeMode(QHeaderView.ResizeToContents)
        columns.setResizeContentsPrecision(60)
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
        self.axis.addItem("Число входов", "input_count")
        self.axis.addItem("Отключено входов", "disabled_count")
        self.axis.addItem("Вероятность за такт", "tick_probability")
        self.axis.currentIndexChanged.connect(self._select_axis)
        self.axis.setToolTip("Ось X. Неисправные нейроны учитываются на последнем сохранённом состоянии.")
        chart_layout.addWidget(self.axis)
        chart_layout.addWidget(self.chart, 1)
        splitter.addWidget(chart_panel)
        splitter.setSizes([195, 700, 305])
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 1)
        layout.addWidget(splitter, 1)
        self.status = QLabel()
        self.status.setTextFormat(Qt.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

    def _list_sources(self) -> None:
        # Отдельные базы могут содержать совпадающие run_id.
        # Сначала предлагаем последний набор с защищёнными выходами.
        db_path = getattr(self.recorder, "db_path", None)
        if db_path is not None:
            for folder in sorted(Path(db_path).parent.glob("study-*"), reverse=True):
                try:
                    date = datetime.strptime(folder.name, "study-%Y%m%d").strftime("%d.%m.%Y")
                except ValueError:
                    continue
                for directory, label in ((folder / "protected", "Все выходы защищены"),
                                         (folder, "Защита выходов только у матрицы")):
                    path = directory / "full.sqlite"
                    if path.is_file():
                        self.source.addItem(f"{date} · {label}", str(path.resolve()))
                        self.source.setItemData(self.source.count() - 1, str(path), Qt.ToolTipRole)
        self.source.addItem("Рабочая история")
        self.source.setVisible(self.source.count() > 1)

    @contextmanager
    def _database(self):
        path = self.source.currentData()
        if not path:
            yield self.recorder.db
            return
        with closing(sqlite3.connect(Path(path).as_uri() + "?mode=ro", uri=True)) as db:
            db.row_factory = sqlite3.Row
            yield db

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self.source.currentData() or not self._source_records:
            self.refresh()

    def refresh(self) -> None:
        try:
            with self._database() as db:
                self._source_records = load_experiments(db)
        except sqlite3.Error as exc:
            self._source_records = []
            self._filter_records()
            self.status.setText(f"Не удалось прочитать архив «{self.source.currentText()}». {exc}")
            return
        self._filter_records()

    def _filter_records(self) -> None:
        records = self._source_records
        flat = sum(row["flat_shape"] for row in records) if self.source.currentData() else 0
        self.include_flat.setVisible(flat > 0)
        self.include_flat.setText(f"Включить прогоны без расширения ({flat})")
        if flat and not self.include_flat.isChecked():
            records = [row for row in records if not row["flat_shape"]]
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
        studies = defaultdict(dict)
        for row in records:
            group_key = row["architecture"], row["layers"]
            if row["case_id"]:
                studies[group_key][row["case_id"]] = row
            else:
                grouped[group_key].add(row["faulty"])
        for kind, title in ARCHITECTURES.items():
            group = QTreeWidgetItem(root, [title])
            group.setData(0, Qt.UserRole, (kind,))
            items[(kind,)] = group
            layers = {layer for arch, layer in grouped.keys() | studies.keys() if arch == kind}
            if kind == "matrix16":
                layers.update(range(12, 17))
            for layer in sorted(layers):
                child = QTreeWidgetItem(group, [f"{layer} слоёв"])
                child.setData(0, Qt.UserRole, (kind, layer))
                items[kind, layer] = child
                for case_id, record in sorted(studies[kind, layer].items(), key=lambda pair: pair[1]["factor"]):
                    section = (kind, layer, record["factor"])
                    if section not in items:
                        items[section] = QTreeWidgetItem(child, [record["factor"]])
                        items[section].setData(0, Qt.UserRole, section)
                        items[section].setToolTip(0, record["factor"])
                    key = (*section, case_id)
                    if record["disabled_count"]:
                        caption = f"Откл. {record['disabled_inputs']}"
                    elif record["turn"]:
                        caption = f"С ряда {record['turn']} · −{record['shrink']}"
                    elif record["growth"] and record["factor"] != "Число связей":
                        caption = f"{record['input_count']} вх. · +{record['growth']}"
                    else:
                        caption = f"{record['links']} св."
                    caption += f" · p={record['failure_probability']:g} · {case_id[:6]}"
                    leaf = QTreeWidgetItem(items[section], [caption])
                    leaf.setData(0, Qt.UserRole, key)
                    leaf.setToolTip(0, f"{record['widths']}\nОтключены: {record['disabled_inputs'] or '—'}")
                    items[key] = leaf
                for faulty in sorted(grouped[kind, layer]):
                    leaf = QTreeWidgetItem(child, [f"Неисправно: {faulty}"])
                    leaf.setData(0, Qt.UserRole, (kind, layer, faulty))
                    items[kind, layer, faulty] = leaf
        if self.source.currentData() and LINK_FACTORS <= {row["factor"] for row in records}:
            comparison = QTreeWidgetItem(self.tree, ["Сравнить связи"])
            comparison.setData(0, Qt.UserRole, LINK_COMPARISON)
            comparison.setToolTip(0, "Базовая серия с тремя связями и варианты с двумя и четырьмя связями")
            items[LINK_COMPARISON] = comparison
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
        def branch(row):
            prefix = row["architecture"], row["layers"]
            return (*prefix, row["factor"], row["case_id"]) if row["case_id"] else (*prefix, row["faulty"])

        self.link_summary.setVisible(key == LINK_COMPARISON)
        if key == LINK_COMPARISON:
            self.selection = [row for row in self.records if row["factor"] in LINK_FACTORS and row["finished"]]
            self._show_link_summary()
        else:
            self.selection = [row for row in self.records if branch(row)[:len(key)] == key]
        parts = [item.text(0)]
        parent = item.parent()
        while parent is not None and parent.parent() is not None:
            parts.insert(0, parent.text(0))
            parent = parent.parent()
        series = {row["case_id"] for row in self.selection if row["case_id"]}
        summary = f"серий {len(series)} · " if series else ""
        self.scope.setText(f"{' / '.join(parts)}   ·   {summary}прогонов {len(self.selection)}")
        self.table_model.set_records(self.selection)
        for field in ("architecture_name", "layers"):
            column = next(i for i, (name, _) in enumerate(TABLE_COLUMNS) if name == field)
            self.table.setColumnHidden(column, len({r[field] for r in self.selection}) <= 1)
        p_column = next(i for i, (name, _) in enumerate(TABLE_COLUMNS) if name == "tick_probability")
        self.table.setColumnHidden(p_column, not any(r["tick_probability"] is not None for r in self.selection))
        self.details.clear()
        self.btn_export.setEnabled(bool(self.selection))
        calibration = len(key) >= 3 and key[2] == CALIBRATION
        axis = self.axis.currentIndex()
        if calibration or key == LINK_COMPARISON:
            if self._previous_chart is None:
                self._previous_chart = self.chart.metric_index, axis
            self.chart.metric_index = SURVIVAL_METRIC if calibration else COMPLETION_METRIC
            self.metrics.button(self.chart.metric_index).setChecked(True)
            axis = self.axis.findData("tick_probability" if calibration else "links")
        elif self._previous_chart is not None:
            self.chart.metric_index, axis = self._previous_chart
            self.metrics.button(self.chart.metric_index).setChecked(True)
            self._previous_chart = None
        with QSignalBlocker(self.axis):
            self.axis.setCurrentIndex(axis)
        self._select_axis(axis)
        if self.selection:
            self.table.selectRow(0)

    def _show_link_summary(self) -> None:
        rates = defaultdict(list)
        for row in self.selection:
            inputs = row["input_count"] - row["disabled_count"]
            rates[row["architecture"], inputs, row["links"]].append(row["completion_rate"])
        lines = ['<table width="100%" cellpadding="3"><tr><th align="left">Средний выпуск</th>'
                 '<th>Входов</th><th>2 связи</th><th>3 связи</th><th>4 связи</th></tr>']
        for kind, inputs in sorted({(k, n) for k, n, _ in rates}):
            cells = []
            for links in (2, 3, 4):
                values = rates[kind, inputs, links]
                rate = f"{mean(values):.2%}" if values else "—"
                cells.append(f'<td align="center">{rate}</td>')
            lines.append(f'<tr><td style="color:{COLORS[kind]}">{ARCHITECTURES[kind]}</td>'
                         f'<td align="center">{inputs}</td>{"".join(cells)}</tr>')
        self.link_summary.setText("".join(lines) + "</table>")

    def _update_chart_status(self) -> None:
        note = "Линии соединяют средние. Наведи курсор на точку, чтобы увидеть значения."
        if self.chart.records and len({row[self.chart.axis] for row in self.chart.records}) == 1:
            note = "В группе одно значение по оси X. Для линии выбери более широкую группу или другую ось."
        count = len(self.chart.records)
        if any(row["method"] == "Транзит" for row in self.chart.records):
            note += " Пунктир — метод с транзитом."
        metric = METRICS[self.chart.metric_index][0]
        survival = metric == "survival_rate"
        if count and self.chart.records[0].get("case_id") and len({r["case_id"] for r in self.chart.records}) == 1:
            labels = {"survival_rate": "в среднем уцелело", "completion_rate": "средняя доля выпуска",
                      "rejection_rate": "средняя доля отказов"}
            if metric not in labels:
                metric = "rejection_rate"
            _, n, avg, low, high, sd, left, right = series_statistics(self.chart.records, metric)[0]
            label = labels[metric]
            text = f"Повторов {n} · {label} {avg:.3%} · диапазон {low:.3%}–{high:.3%}"
            if survival:
                text += f" · отклонение от {SURVIVAL_TARGET:.0%} {(avg - SURVIVAL_TARGET) * 100:+.2f} п. п."
            if sd is not None:
                text += f" · стандартное отклонение {sd:.3%}"
            if left is not None:
                text += f" · 95% ДИ [{left:.3%}, {right:.3%}]"
            self.status.setText(text)
            return
        if survival and count and all(r["factor"] == CALIBRATION for r in self.chart.records):
            pilots = calibration_rows(self.chart.records)
            if len({r[:3] for r in pilots}) == 1:
                _, _, _, probability, n, avg, *_ = pilots[0]
                if n >= 8:
                    self.status.setText(f"Ближе всего к {SURVIVAL_TARGET:.0%} среди серий от 8 повторов "
                                        f"· p = {probability:g} · уцелело в среднем {avg:.2%}")
                    return
        if count:
            note = f" На графике завершённых: {count}. {note}"
        else:
            note = (" Для этой оси нужны прогоны с вероятностью на каждом такте."
                    if self.chart.axis == "tick_probability" else " На графике появятся завершённые прогоны.")
        self.status.setText(f"Прогонов в группе: {len(self.selection)}.{note}")

    def _show_details(self, index, _previous=None) -> None:
        if index.isValid():
            row = self.selection[index.row()]
            try:
                with self._database() as db:
                    inputs, outputs = port_counts(db, row)
            except sqlite3.Error as exc:
                self.details.setText(f"Не удалось прочитать входы и выходы. {exc}")
                return
            by_input = " · ".join(f"{port}: {received} ({lost / received:.2%})" if received else f"{port}: 0"
                                  for port, received, _, lost in inputs)
            by_output = " · ".join(f"{port}: {released}" for port, released in outputs)
            survivors = (f" · уцелело {row['survived']} из {row['vulnerable']} уязвимых"
                         if row["survival_rate"] is not None else "")
            self.details.setText(
                f"Прогон №{row['run_id']} · {row['name']}\n"
                f"Ширины: {row['widths']} · отключённые входы: {row['disabled_inputs'] or '—'}\n"
                f"Отказано: {row['rejected']} · активно: {row['active']}{survivors}\n"
                f"По входам (доля отказов): {by_input or '—'} · по выходам: {by_output or '—'}"
            )

    def _select_metric(self, metric: int) -> None:
        self.chart.metric_index = metric
        self._select_axis(self.axis.currentIndex())

    def _select_axis(self, _index: int) -> None:
        self.chart.axis = self.axis.currentData()
        self.chart.axis_title = self.axis.currentText()
        metric = METRICS[self.chart.metric_index][0]
        self.chart.records = [row for row in self.selection
                              if row["finished"] and row[self.chart.axis] is not None and row[metric] is not None]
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
            with self._database() as db:
                write_excel(path, self.selection, db)
        except (OSError, ImportError, sqlite3.Error) as exc:
            self.status.setText(f"Не удалось сохранить Excel: {exc}")
        else:
            self.status.setText(f"Сохранено {len(self.selection)} прогонов · {path}")
