"""
Интерфейс самомаршрутизации НС АЦП на PySide6.
Поддерживает переключение топологий, пошаговую историю,
настройку потока заявок и моделирование случайных отказов нейронов.
Отрисовывает граф возможных путей (сплошные и пунктирные линии) и активные маршруты.
"""

from __future__ import annotations
from html import escape
import random
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from PySide6.QtCore import Qt, QTimer, QPoint
from PySide6.QtGui import QFont, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QPushButton, QLabel, QSpinBox, QDoubleSpinBox, QComboBox, QCheckBox,
    QTextEdit, QSlider, QSplitter, QTabWidget, QScrollArea, QDialog, QDialogButtonBox, QGroupBox
)

from models import BaseArchitecture, NeuronState, PlayState, RequestStatus
from topologies import Matrix16Architecture, PyramidalArchitecture, RhomboidArchitecture, vulnerable_count
from controller import SimulationController
from analytics_db import AnalyticsRecorder
from archive_view import AnalyticsPanel
from editors import ShapeSettings, edit_formulas, edit_shape
from formulas import FormulaSettings


class NeuronButton(QPushButton):
    """Интерактивная кнопка-узел нейрона."""

    def __init__(self, address: Tuple[int, int], label: str, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.address = address
        self.node_label = label
        self.setCursor(Qt.PointingHandCursor)
        self.setFont(QFont("Segoe UI", 8))
        self.update_view({
            "state": NeuronState.FREE,
            "ticks_left": 0,
            "remaining_time": 0,
            "q_stage": 0,
            "request_id": None,
            "request_color": None,
            "trail_color": None,
            "trail_request_id": None,
            "has_computed": False
        })

    def update_view(self, info: Dict[str, Any]) -> None:
        if getattr(self, "_last_info", None) == info:
            return
        self._last_info = info
        state: NeuronState = info.get("state", NeuronState.FREE)
        ticks_left: int = info.get("remaining_time", info.get("ticks_left", 0))
        q_stage: int = info.get("q_stage", 0)
        q = info.get("q_required")
        req_id = info.get("request_id")
        req_color = info.get("request_color")
        transit_id = info.get("transit_request_id")
        transit_time = info.get("transit_remaining_time")
        trail_color = info.get("trail_color")
        trail_req_id = info.get("trail_request_id")
        has_computed: bool = info.get("has_computed", False)
        pending_fault: bool = info.get("pending_fault", False)
        is_input: bool = info.get("is_input", self.address[0] == 0)
        is_output: bool = info.get("is_output", False)
        input_enabled: bool = info.get("input_stream_enabled", True)
        compact = ()

        if state == NeuronState.FAULTY:
            status = "Неисправен"
            bg, fg, border, hover = "#381b1d", "#ef5350", "1px solid #c62828", "background-color: #4a2225;"
        elif state == NeuronState.BUSY:
            c = req_color or info.get("transit_color") or "#00BCD4"
            # Непрозрачный фон скрывает линии маршрута под текстом.
            bg, fg, hover = QColor(c).darker(240).name(), "#ffffff", ""
            precision = f"·q{q}" if q is not None else ""
            if pending_fault:
                suffix, short = " [ОТЛ.]", "отл."
                border = "2px dashed #ef5350"
            else:
                suffix, short = (" [вход откл.]", "откл.") if is_input and not input_enabled else ("", f"T{ticks_left}")
                border = f"2px solid {c}"
            status = f"#{req_id}{precision} (T:{ticks_left}){suffix}"
            compact = (f"#{req_id}{precision}·{short}", f"#{req_id}·{short}", f"#{req_id}{precision}", f"#{req_id}")
            if transit_id:
                owner = f"#{req_id} " if req_id else ""
                status = f"{owner}→#{transit_id}{suffix}" if req_id else f"Транзит #{transit_id}{suffix}"
                compact = (f"{owner}→#{transit_id}",)
        elif is_input and not input_enabled:
            status = "Вход отключён"
            bg, fg, border, hover = "#302b1b", "#e8be57", "2px dashed #bb9239", "background-color: #40381e;"
        elif state == NeuronState.EXHAUSTED or has_computed:
            c = trail_color or "#546e7a"
            status = "Завершён"
            bg, fg, border, hover = self._hex_to_rgba(c, 0.14), "#90a4ae", f"1px solid {self._hex_to_rgba(c, 0.45)}", ""
        elif trail_req_id:
            c = trail_color or "#546e7a"
            status = f"След #{trail_req_id}"
            bg, fg, border, hover = self._hex_to_rgba(c, 0.08), "#a0a0a0", f"1px solid {self._hex_to_rgba(c, 0.25)}", f"background-color: {self._hex_to_rgba(c, 0.16)};"
        else:
            status = "Свободен"
            bg, fg, border, hover = "#21252b", "#888888", "1px solid #323842", "background-color: #2c313a; border-color: #525c6a; color: #dcdcdc;"

        hover_rule = f"QPushButton:hover {{ {hover} }}" if hover else ""
        self._statuses = (status, *compact)
        self.setStyleSheet(f"""
            QPushButton {{
                background-color: {bg};
                color: {fg};
                border: {border};
                border-radius: 5px;
                padding: 1px 1px;
                font-size: 7.5pt;
                font-weight: bold;
            }}
            {hover_rule}
        """)
        self._fit_label()

        is_operational = info.get("is_operational", state != NeuronState.FAULTY)
        processed = info.get("processed_requests_count", 0)
        unprocessed = info.get("unprocessed_requests_count", 0)

        if is_input:
            input_text = (
                f"Входной поток: {'включён' if input_enabled else 'отключён'}\n"
                "Нажмите, чтобы изменить состояние входа\n"
            )
        elif info.get("output_protected"):
            input_text = f"Индекс выхода: {self.address[1] + 1} · защищён от неисправностей\n"
        elif is_output:
            input_text = f"Индекс выхода: {self.address[1] + 1} · нажмите для изменения исправности\n"
        else:
            input_text = "Нажмите, чтобы изменить исправность нейрона\n"
        stage = f"звено {q_stage}" if q_stage else "выпуск" if is_output else "передача"
        current_request = f"#{req_id} (q={q}, {stage})" if req_id else "нет"
        lifetime = f"Осталось {ticks_left} из {info['service_time']} т.\n" if info.get("service_time") else ""
        transit = f"Транзит: #{transit_id} (осталось {transit_time} т.)\n" if transit_id else ""
        self.setToolTip(
            f"Адрес: {self.address}\n"
            f"Состояние: {'Исправен' if is_operational else 'Неисправен'}\n"
            f"{input_text}"
            f"Статус: {state.value}\n"
            f"Отложенная неисправность: {'да' if pending_fault else 'нет'}\n"
            f"Текущая заявка: {current_request}\n"
            f"{lifetime}{transit}"
            f"Обработано этим узлом: {processed}\n"
            f"Отказов на этом узле: {unprocessed}"
        )

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if len(self._statuses) > 1:
            self._fit_label()

    def _fit_label(self) -> None:
        # Номер и адрес видны всегда. Подробности заявки доступны в подсказке.
        status = self._statuses[0]
        if len(self._statuses) > 1:
            metrics = self.fontMetrics()
            status = next((s for s in self._statuses if metrics.horizontalAdvance(s) <= self.width() - 6),
                          self._statuses[-1])
        self.setText(f"{self.node_label}\n{status}")

    @staticmethod
    def _hex_to_rgba(hex_code: str, alpha: float) -> str:
        hex_code = hex_code.lstrip("#")
        if len(hex_code) == 6:
            r = int(hex_code[0:2], 16)
            g = int(hex_code[2:4], 16)
            b = int(hex_code[4:6], 16)
            return f"rgba({r}, {g}, {b}, {alpha})"
        return f"rgba(0, 188, 212, {alpha})"


class TopologyCanvasWidget(QWidget):
    """
    Адаптивный графический холст.
    Отрисовывает:
    - Сплошные магистральные связи (primary channels).
    - Пунктирные обходные/латеральные связи (lateral bypass lines).
    - Активные траектории движения заявок (подсветка цветом заявки).
    - Интерактивные кнопки нейронов поверх графа связей.
    """

    def __init__(self, ctrl: SimulationController, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.ctrl = ctrl
        self.buttons: Dict[Tuple[int, int], NeuronButton] = {}
        self.nodes_data: List[Dict[str, Any]] = []
        self.edges_data: List[Dict[str, Any]] = []
        self.node_positions: Dict[Tuple[int, int], QPoint] = {}
        self.setMinimumSize(540, 440)
        self.rebuild_canvas()

    def rebuild_canvas(self) -> None:
        """Перестроение кнопок и связей при смене топологии."""
        # Удаляем старые кнопки
        for btn in self.buttons.values():
            btn.setParent(None)
            btn.deleteLater()
        self.buttons.clear()
        self.node_positions.clear()

        topo = self.ctrl.arch.get_topology_info()
        self.setMinimumSize(max(540, topo["cols"] * 66 + 48), topo["rows"] * 48 + 44)
        self.nodes_data = topo.get("nodes", [])
        self.edges_data = topo.get("edges", [])

        # Создаем новые кнопки
        for node in self.nodes_data:
            addr = node["address"]
            label = node.get("label", f"[{addr[0]}, {addr[1]}]")
            if node.get("is_output"):
                label = f"Выход №{node['output_index']}\n{label}"
            btn = NeuronButton(address=addr, label=label, parent=self)
            if node.get("output_protected"):
                btn.setCursor(Qt.ArrowCursor)
            else:
                btn.clicked.connect(lambda ch=False, a=addr: self.ctrl.toggle_fault(a[0], a[1]))
            btn.show()
            self.buttons[addr] = btn

        self._calculate_positions()
        self.update()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._calculate_positions()

    def _calculate_positions(self) -> None:
        w = self.width()
        h = self.height()
        if w < 100 or h < 100 or not self.nodes_data:
            return

        pad_x = 24
        pad_y = 22
        avail_w = max(100, w - 2 * pad_x)
        avail_h = max(100, h - 2 * pad_y)

        btn_w = min(90, avail_w // self.ctrl.arch.cols - 6)

        self.node_positions.clear()
        for node in self.nodes_data:
            addr = node["address"]
            nx = node.get("x", 0.5)
            ny = node.get("y", 0.5)

            px = int(pad_x + nx * avail_w)
            py = int(pad_y + ny * avail_h)
            # Дополнительная строка номера занимает часть нижнего поля холста.
            extra = 14 if node["row"] == self.ctrl.arch.rows - 1 else 0
            btn_h = 40 + extra
            py += extra // 2
            self.node_positions[addr] = QPoint(px, py)

            btn = self.buttons.get(addr)
            if btn:
                btn.setFixedSize(btn_w, btn_h)
                btn.move(px - btn_w // 2, py - btn_h // 2)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)

        for edge in self.edges_data:
            p1 = self.node_positions.get(edge["from"])
            p2 = self.node_positions.get(edge["to"])
            if not p1 or not p2:
                continue

            # Связи через край рисуются между узлами, даже если пересекают весь граф.
            if not edge.get("wrap", False) and (
                abs(p1.x() - p2.x()) > self.width() * 0.7
                or abs(p1.y() - p2.y()) > self.height() * 0.7
            ):
                continue

            kind = edge.get("type", "primary")
            color = QColor(edge.get("color", "#444444"))

            if kind == "primary":
                pen = QPen(color, 2.2, Qt.SolidLine)
            elif kind == "secondary":
                pen = QPen(color, 1.4, Qt.DashLine)
            elif kind == "tertiary":
                pen = QPen(color, 1.0, Qt.DotLine)
            elif kind == "fallback":
                pen = QPen(color, 1.0, Qt.DashDotLine)
            else:
                pen = QPen(color, 1.2, Qt.DashLine)

            painter.setPen(pen)
            painter.drawLine(p1, p2)

        # 3. Отрисовка активных траекторий заявок
        for req in self.ctrl.arch.all_requests:
            if req.status == RequestStatus.IN_PROGRESS and len(req.path) > 1:
                glow_pen = QPen(QColor(req.color), 3.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
                transit = set(req.transit_path)
                for source, target in zip(req.path, req.path[1:]):
                    p1 = self.node_positions.get(source)
                    p2 = self.node_positions.get(target)
                    if p1 and p2:
                        glow_pen.setStyle(Qt.DashLine if target in transit else Qt.SolidLine)
                        painter.setPen(glow_pen)
                        painter.drawLine(p1, p2)

    def refresh_views(self) -> None:
        """Обновление состояний всех узлов из текущего снимка истории."""
        if not self.ctrl.arch.history:
            return

        snapshot = self.ctrl.arch.history[self.ctrl.arch.current_history_index]
        state_data = snapshot.neurons_state

        for addr, btn in self.buttons.items():
            if isinstance(state_data, dict):
                info = state_data.get(addr, {})
            else:
                r, c = addr
                info = state_data[r][c] if r < len(state_data) and c < len(state_data[r]) else {}
            btn.update_view(info)

        self.update()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Симулятор НС АЦП")
        self.resize(1260, 760)
        self.setMinimumSize(980, 580)

        self.shape_settings = {key: ShapeSettings() for key in ("matrix16", "pyramid", "rhombus")}
        self.shape_settings["rhombus"] = ShapeSettings(mirrored=True)
        self.formulas = FormulaSettings()
        self.input_settings: dict[str, dict[str, list]] = {}

        self.arch: BaseArchitecture = Matrix16Architecture(
            return_to_origin=False, formulas=self.formulas,
        )
        self.arch.set_random_q(True, min_q=4, max_q=self.arch.rows)
        self.ctrl = SimulationController(self.arch, speed_ms=400)
        self.analytics = AnalyticsRecorder(Path(__file__).with_name("analytics") / "simulation.sqlite")
        self.analytics.prepare_run({"experiment_name": "Матрица · ручной прогон", "failure_mode": "none"})

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._on_timer_tick)

        self.ctrl.subscribe("tick", self._on_controller_tick)
        self.ctrl.subscribe("state_change", self._on_controller_state_change)
        self.ctrl.subscribe("reset", self._on_controller_reset)

        self._init_ui()
        self._apply_styles()
        self.refresh_all()

    def _refresh_fault_controls(self) -> None:
        scheduled = self.combo_fault_mode.currentData() == "scheduled"
        available = self.arch.fault_candidate_count(exclude_scheduled=scheduled)
        self.include_disabled.setEnabled(not scheduled and self.arch.current_tick == 0)
        disabled = self._count_disabled_inputs()
        maximum = available + disabled
        minimum = max(disabled, int(available > 0))
        self.chk_fault_count.setText(f"От {max(minimum, 1)} до этого числа")
        if self.spin_faults.maximum() != maximum or self.spin_faults.minimum() != minimum:
            self.spin_faults.setRange(minimum, maximum)
            self.spin_faults.setSuffix(f" из {maximum}")
        for control in (self.spin_faults, self.btn_all_faults, self.chk_fault_count, self.btn_random_faults):
            control.setEnabled(available > 0)
        self.tick_sample.setMaximum(vulnerable_count(self.arch.widths, protect_outputs=self.arch.protect_outputs))
        process = self.arch.tick_faults
        self.stop_tick_faults.setEnabled(process is not None)
        self.tick_fault_status.setText(
            f"Включено · p = {process.probability:g} · узлов за такт: {process.sample_size or 'все'} · seed {process.seed}"
            if process else "Выключено. Проверка выполняется до поступления и движения заявок."
        )

    def _count_disabled_inputs(self) -> int:
        if self.include_disabled.isEnabled() and self.include_disabled.isChecked():
            return sum(not n.input_stream_enabled for n in self.arch.neurons[0])
        return 0

    def _set_tick_faults(self, enabled: bool) -> None:
        seed = self.spin_fault_seed.value()
        if seed < 0:
            seed = random.SystemRandom().randrange(2**31)
        probability = self.tick_probability.value() if enabled else None
        sample = self.tick_sample.value() or None
        self.ctrl.set_tick_faults(probability, seed=seed, sample_size=sample)
        try:
            self.analytics.record_action(self.arch, "tick_faults", {
                "probability": probability, "seed": seed, "sample_size": sample,
            })
        except (sqlite3.Error, OSError) as exc:
            self._report_save_error(exc)

    def _select_all_faults(self) -> None:
        self.chk_fault_count.setChecked(False)
        self.spin_faults.setValue(self.spin_faults.maximum())

    def _randomize_faults(self) -> None:
        seed = self.spin_fault_seed.value()
        seed = random.SystemRandom().randrange(2**31) if seed < 0 else seed
        limit = self.spin_faults.value()
        random_count = self.chk_fault_count.isChecked()
        mode = self.combo_fault_mode.currentData()
        disabled = self._count_disabled_inputs()
        upper = min(limit - disabled, self.arch.fault_candidate_count(exclude_scheduled=mode == "scheduled"))
        count = random.Random(f"{seed}:count").randint(int(not disabled), upper) if random_count and upper else upper
        probability = self.spin_fault_probability.value()
        payload = {"count": count, "count_limit": limit, "random_count": random_count,
                   "probability": probability, "seed": seed, "disabled_in_limit": disabled}
        if mode == "scheduled":
            plan = self.ctrl.schedule_random_faults(count=count, probability=probability, seed=seed)
            payload["plan"] = plan
            affected = sum(map(len, plan.values()))
            action = "scheduled_fault_plan"
            outcome = "Запланировано"
        else:
            affected = len(self.ctrl.randomize_faults(count=count, probability=probability, seed=seed))
            action = "random_faults_now"
            outcome = "Активировано или отложено"
        try:
            self.analytics.record_action(self.arch, action, {**payload, "affected": affected})
            if self.arch.tick_faults is None:
                self.analytics.update_run_metadata(
                    failure_mode=mode, failure_target_count=count, failure_probability=probability, failure_seed=seed,
                )
        except (sqlite3.Error, OSError) as exc:
            self._report_save_error(exc)
        self.lbl_fault_result.setText(f"Узлов проверено: {count} · {outcome.lower()}: {affected} · потоков в лимите: {disabled} · seed {seed}")
        self.refresh_all()

    def _init_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        self.workspace_tabs = QTabWidget()
        simulation_page = QWidget()
        simulation_layout = QVBoxLayout(simulation_page)
        simulation_layout.setContentsMargins(6, 8, 6, 4)
        simulation_layout.setSpacing(8)

        ctrl_bar = QHBoxLayout()
        ctrl_bar.setSpacing(6)

        # Свитчер топологий
        ctrl_bar.addWidget(QLabel("Топология:"))
        self.combo_topo = QComboBox()
        self.combo_topo.addItem("Матрица", "matrix16")
        self.combo_topo.addItem("Пирамида", "pyramid")
        self.combo_topo.addItem("Ромб", "rhombus")
        self.combo_topo.currentIndexChanged.connect(self._on_topo_changed)
        ctrl_bar.addWidget(self.combo_topo)
        ctrl_bar.addStretch(1)
        shape_button = QPushButton("Форма топологии")
        shape_button.clicked.connect(self._edit_shape)
        ctrl_bar.addWidget(shape_button)
        inputs_button = QPushButton("Настройки входов")
        inputs_button.clicked.connect(self._edit_input_limits)
        ctrl_bar.addWidget(inputs_button)
        formula_button = QPushButton("Формулы")
        formula_button.clicked.connect(self._edit_formulas)
        ctrl_bar.addWidget(formula_button)
        settings_button = QPushButton("Параметры")
        ctrl_bar.addWidget(settings_button)
        simulation_layout.addLayout(ctrl_bar)
        ctrl_bar = QHBoxLayout()

        self.btn_prev = QPushButton("Назад")
        self.btn_prev.clicked.connect(self.ctrl.step_backward)
        ctrl_bar.addWidget(self.btn_prev)

        self.btn_play = QPushButton("Пуск")
        self.btn_play.clicked.connect(self.toggle_play)
        ctrl_bar.addWidget(self.btn_play)

        self.btn_next = QPushButton("Вперед")
        self.btn_next.clicked.connect(self.ctrl.step_forward)
        ctrl_bar.addWidget(self.btn_next)

        self.btn_end = QPushButton("В конец")
        self.btn_end.clicked.connect(self._finish_simulation)
        ctrl_bar.addWidget(self.btn_end)

        self.btn_reset = QPushButton("Сброс")
        self.btn_reset.setToolTip("Начать новый прогон с новой последовательностью случайных разрядностей")
        self.btn_reset.clicked.connect(self.ctrl.reset)
        ctrl_bar.addWidget(self.btn_reset)

        self.timeline_slider = QSlider(Qt.Horizontal)
        self.timeline_slider.setRange(0, 0)
        self.timeline_slider.setValue(0)
        self.timeline_slider.valueChanged.connect(self._on_slider_moved)
        ctrl_bar.addWidget(self.timeline_slider, 2)

        self.lbl_tick = QLabel("Такт: 0 / 0")
        self.lbl_tick.setMinimumWidth(80)
        ctrl_bar.addWidget(self.lbl_tick)

        ctrl_bar.addWidget(QLabel("Интервал:"))
        self.spin_speed = QSpinBox()
        self.spin_speed.setRange(50, 2000)
        self.spin_speed.setSingleStep(50)
        self.spin_speed.setValue(400)
        self.spin_speed.setSuffix(" мс")
        self.spin_speed.valueChanged.connect(self._on_speed_changed)
        ctrl_bar.addWidget(self.spin_speed)

        simulation_layout.addLayout(ctrl_bar)

        # 2. Подпанель параметров симуляции (q, N, формула)
        params_bar = QHBoxLayout()
        params_bar.setSpacing(8)

        params_bar.addWidget(QLabel("Общий лимит N:"))
        self.spin_n = QSpinBox()
        self.spin_n.setRange(0, 24)
        self.spin_n.setSpecialValueText("По входам")
        self.spin_n.setToolTip("По входам — выполнить все заданные заявки. Число ограничивает их общее количество.")
        self.spin_n.setKeyboardTracking(False)
        self.spin_n.valueChanged.connect(self._on_topo_changed)
        params_bar.addWidget(self.spin_n)

        params_bar.addWidget(QLabel("После обхода:"))
        self.combo_mode = QComboBox()
        self.combo_mode.addItem("Возврат в исходный столбец", True)
        self.combo_mode.addItem("Вниз по новому столбцу", False)
        self.combo_mode.setCurrentIndex(self.combo_mode.findData(self.arch.return_to_origin))
        self.combo_mode.currentIndexChanged.connect(self._on_routing_mode_changed)
        params_bar.addWidget(self.combo_mode)

        params_bar.addWidget(QLabel("Связей:"))
        self.spin_connections = QSpinBox()
        self.spin_connections.setRange(2, 4)
        self.spin_connections.setValue(Matrix16Architecture.DEFAULT_CONNECTION_COUNT)
        self.spin_connections.setToolTip("Число исходящих связей на следующий слой")
        self.spin_connections.valueChanged.connect(
            lambda _count: self._on_topo_changed(self.combo_topo.currentIndex())
        )
        params_bar.addWidget(self.spin_connections)

        params_bar.addStretch(1)
        settings = QDialog(self)
        settings.setWindowTitle("Параметры симуляции")
        settings_layout = QVBoxLayout(settings)
        settings_tabs = QTabWidget()
        settings_layout.addWidget(settings_tabs)
        parameters = QWidget()
        parameter_layout = QVBoxLayout(parameters)
        parameter_layout.addLayout(params_bar)
        method_bar = QHBoxLayout()
        method_bar.addWidget(QLabel("Метод ОИН:"))
        self.combo_method = QComboBox()
        self.combo_method.addItem("По умолчанию", False)
        self.combo_method.addItem("Тестовый — с транзитом", True)
        self.combo_method.setToolTip(
            "На первой доступной связи нейрон вычисляет или передаёт сигнал без обработки, "
            "если оставшихся слоёв хватит для q."
        )
        self.combo_method.currentIndexChanged.connect(self._on_method_changed)
        method_bar.addWidget(self.combo_method)
        method_bar.addWidget(QLabel("Выберите до запуска или после сброса."))
        method_bar.addStretch()
        parameter_layout.addLayout(method_bar)
        settings_tabs.addTab(parameters, "Заявки и связи")
        settings_button.clicked.connect(settings.open)

        fault_bar = QHBoxLayout()
        fault_bar.setSpacing(8)
        fault_bar.addWidget(QLabel("Узлов для проверки:"))
        self.spin_faults = QSpinBox()
        self.spin_faults.setRange(0, 0)
        self.spin_faults.setToolTip("Количество выбранных узлов. В случайном режиме это верхняя граница.")
        fault_bar.addWidget(self.spin_faults)
        self.btn_all_faults = QPushButton("Все")
        self.btn_all_faults.setToolTip("Выбрать все доступные узлы для проверки с заданной вероятностью")
        self.btn_all_faults.clicked.connect(self._select_all_faults)
        fault_bar.addWidget(self.btn_all_faults)
        self.chk_fault_count = QCheckBox("От 1 до этого числа")
        self.chk_fault_count.setToolTip("Количество выбирается заново при каждом нажатии «Сгенерировать».")
        fault_bar.addWidget(self.chk_fault_count)
        fault_bar.addWidget(QLabel("Вероятность:"))
        self.spin_fault_probability = QDoubleSpinBox()
        self.spin_fault_probability.setRange(0.0, 1.0)
        self.spin_fault_probability.setSingleStep(0.00001)
        self.spin_fault_probability.setDecimals(10)
        self.spin_fault_probability.setValue(1.0)
        self.spin_fault_probability.setToolTip("Отдельная проверка каждого выбранного нейрона при нажатии «Сгенерировать»")
        fault_bar.addWidget(self.spin_fault_probability)
        fault_bar.addStretch(1)

        seed_bar = QHBoxLayout()
        seed_bar.addWidget(QLabel("Seed для обоих режимов"))
        self.spin_fault_seed = QSpinBox()
        self.spin_fault_seed.setRange(-1, 2_147_483_647)
        self.spin_fault_seed.setValue(-1)
        self.spin_fault_seed.setSpecialValueText("случайный")
        self.spin_fault_seed.setToolTip("Seed для обоих режимов. При значении «случайный» каждое включение даёт новый seed.")
        seed_bar.addWidget(self.spin_fault_seed)
        seed_bar.addStretch(1)
        generation_bar = QHBoxLayout()
        self.btn_random_faults = QPushButton("Сгенерировать")
        self.combo_fault_mode = QComboBox()
        self.combo_fault_mode.addItem("Сразу", "immediate")
        self.combo_fault_mode.addItem("Распределить по времени", "scheduled")
        self.combo_fault_mode.setToolTip("Сразу отключить выбранные узлы или запланировать их отказы на будущие такты")
        self.combo_fault_mode.currentIndexChanged.connect(self._refresh_fault_controls)
        generation_bar.addWidget(self.combo_fault_mode)
        generation_bar.addStretch(1)
        self.btn_random_faults.setToolTip("Сделать неисправными рабочие нейроны сейчас или на будущих тактах")
        self.btn_random_faults.clicked.connect(self._randomize_faults)
        generation_bar.addWidget(self.btn_random_faults)

        failures = QWidget()
        failures_layout = QVBoxLayout(failures)
        failures_layout.addLayout(seed_bar)
        once = QGroupBox("Разовая генерация")
        once_layout = QVBoxLayout(once)
        once_layout.addLayout(fault_bar)
        self.include_disabled = QCheckBox("На такте 0 учитывать отключённые потоки в общем лимите")
        self.include_disabled.toggled.connect(self._refresh_fault_controls)
        once_layout.addWidget(self.include_disabled)
        once_layout.addLayout(generation_bar)
        self.lbl_fault_result = QLabel()
        once_layout.addWidget(self.lbl_fault_result)
        failures_layout.addWidget(once)
        continuous = QGroupBox("На каждом такте")
        tick_layout = QVBoxLayout(continuous)
        tick_bar = QHBoxLayout()
        self.tick_sample = QSpinBox()
        self.tick_sample.setSpecialValueText("Все")
        self.tick_sample.setToolTip("При ограничении числа узлов выборка меняется каждый такт.")
        self.tick_probability = QDoubleSpinBox()
        self.tick_probability.setDecimals(10)
        self.tick_probability.setRange(0, 1)
        self.tick_probability.setSingleStep(0.00000001)
        self.tick_probability.setValue(0.00001)
        self.apply_tick_faults = QPushButton("Включить / обновить")
        self.apply_tick_faults.clicked.connect(lambda: self._set_tick_faults(True))
        self.stop_tick_faults = QPushButton("Выключить")
        self.stop_tick_faults.clicked.connect(lambda: self._set_tick_faults(False))
        for control in (QLabel("Узлов"), self.tick_sample, QLabel("Вероятность на узел"),
                        self.tick_probability, self.apply_tick_faults, self.stop_tick_faults):
            tick_bar.addWidget(control)
        tick_layout.addLayout(tick_bar)
        self.tick_fault_status = QLabel()
        tick_layout.addWidget(self.tick_fault_status)
        failures_layout.addWidget(continuous)
        settings_tabs.addTab(failures, "Неисправности")

        # 3. Рабочая область: Графический канвас слева, статистика и лог справа
        splitter = QSplitter(Qt.Horizontal)
        splitter.setHandleWidth(4)

        # Графический канвас топологии
        self.canvas = TopologyCanvasWidget(ctrl=self.ctrl, parent=self)
        self.canvas_scroll = QScrollArea()
        self.canvas_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        self.canvas_scroll.setWidgetResizable(True)
        self.canvas_scroll.setWidget(self.canvas)
        self.canvas_scroll.setMinimumWidth(
            self.canvas.minimumWidth() + self.canvas_scroll.verticalScrollBar().sizeHint().width()
        )
        splitter.addWidget(self.canvas_scroll)

        # Правая панель: KPI и консоль
        side_widget = QWidget()
        side_layout = QVBoxLayout(side_widget)
        side_layout.setContentsMargins(8, 0, 0, 0)
        side_layout.setSpacing(6)

        self.lbl_shape = QLabel()
        self.lbl_shape.setWordWrap(True)
        side_layout.addWidget(self.lbl_shape)

        stats_layout = QGridLayout()
        stats_layout.setContentsMargins(0, 0, 0, 0)
        stats_layout.setSpacing(4)

        self.kpi_total = QLabel("4")
        self.kpi_active = QLabel("0")
        self.kpi_completed = QLabel("0")
        self.kpi_rejected = QLabel("0")
        self.kpi_fail_rate = QLabel("0.0 %")
        self.kpi_faults = QLabel("0 / 24")

        stats_layout.addWidget(QLabel("Поступило:"), 0, 0)
        stats_layout.addWidget(self.kpi_total, 0, 1)

        stats_layout.addWidget(QLabel("Активно:"), 0, 2)
        stats_layout.addWidget(self.kpi_active, 0, 3)

        stats_layout.addWidget(QLabel("Завершено:"), 1, 0)
        stats_layout.addWidget(self.kpi_completed, 1, 1)

        stats_layout.addWidget(QLabel("Отказов:"), 1, 2)
        stats_layout.addWidget(self.kpi_rejected, 1, 3)

        stats_layout.addWidget(QLabel("P_отк:"), 2, 0)
        stats_layout.addWidget(self.kpi_fail_rate, 2, 1)

        stats_layout.addWidget(QLabel("Неисправно:"), 2, 2)
        stats_layout.addWidget(self.kpi_faults, 2, 3)

        side_layout.addLayout(stats_layout)

        arrival_bar = QHBoxLayout()
        arrival_bar.addWidget(QLabel("Первый такт (start):"))
        self.spin_arrival_start = QSpinBox()
        self.spin_arrival_start.setRange(1, 1000)
        self.spin_arrival_start.setValue(self.arch.generation_start_tick)
        self.spin_arrival_start.setMaximumWidth(90)
        self.spin_arrival_start.setKeyboardTracking(False)
        self.spin_arrival_start.setAccessibleName("Первый такт появления заявки")
        self.spin_arrival_start.setToolTip("Первый такт появления заявок; изменение влияет на будущие появления")
        arrival_bar.addWidget(self.spin_arrival_start)
        arrival_bar.addWidget(QLabel("Пауза (period), т.:"))
        self.spin_arrival_period = QSpinBox()
        self.spin_arrival_period.setRange(1, 1000)
        self.spin_arrival_period.setValue(self.arch.generation_period)
        self.spin_arrival_period.setMaximumWidth(90)
        self.spin_arrival_period.setKeyboardTracking(False)
        self.spin_arrival_period.setAccessibleName("Период появления заявок в тактах")
        self.spin_arrival_period.setToolTip("Пауза после выхода. Стандартное значение 3L + 3. Доступна в формулах как period.")
        arrival_bar.addWidget(self.spin_arrival_period)
        arrival_bar.addStretch(1)
        self.spin_arrival_start.valueChanged.connect(self._on_arrival_schedule_changed)
        self.spin_arrival_period.valueChanged.connect(self._on_arrival_schedule_changed)
        parameter_layout.addLayout(arrival_bar)
        done = QDialogButtonBox(QDialogButtonBox.Close)
        done.button(QDialogButtonBox.Close).setText("Закрыть")
        done.rejected.connect(settings.close)
        settings_layout.addWidget(done)

        jump_bar = QHBoxLayout()
        jump_bar.addWidget(QLabel("Рывок на:"))
        self.spin_jump = QSpinBox()
        self.spin_jump.setRange(1, 1000)
        self.spin_jump.setValue(10)
        self.spin_jump.setSuffix(" т.")
        self.spin_jump.setToolTip("Количество тактов для рывка")
        jump_bar.addWidget(self.spin_jump)
        self.btn_jump = QPushButton("Вперёд")
        self.btn_jump.setToolTip("Продвинуть симуляцию на указанное число тактов или до её завершения")
        self.btn_jump.clicked.connect(lambda _checked=False: self._run_ahead(self.spin_jump.value()))
        jump_bar.addWidget(self.btn_jump)
        jump_bar.addStretch(1)
        side_layout.addLayout(jump_bar)

        self.matrix_legend = QLabel()
        self.matrix_legend.setWordWrap(True)
        self.matrix_legend.setStyleSheet("color: #90a4ae; font-size: 8pt;")
        side_layout.addWidget(self.matrix_legend)

        self.log_view = QTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setFont(QFont("Consolas", 9))
        side_layout.addWidget(self.log_view, 1)

        splitter.addWidget(side_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([900, 310])

        simulation_layout.addWidget(splitter, 1)
        self.workspace_tabs.addTab(simulation_page, "Симуляция")

        self.analytics_panel = AnalyticsPanel(self.analytics)
        self.workspace_tabs.addTab(self.analytics_panel, "Аналитика")
        main_layout.addWidget(self.workspace_tabs, 1)

    def _apply_styles(self) -> None:
        self.setStyleSheet("""
            QWidget {
                background-color: #1a1a1a;
                color: #dcdcdc;
                font-family: 'Segoe UI', Arial, 'DejaVu Sans', sans-serif;
            }
            QLabel {
                background: transparent;
                color: #b0b0b0;
            }
            QLabel#sectionTitle {
                color: #dce4ec;
                font-weight: bold;
                padding: 4px;
            }
            QPushButton {
                background-color: #2b2b2b;
                border: 1px solid #3c3c3c;
                border-radius: 4px;
                padding: 4px 10px;
                color: #dcdcdc;
            }
            QPushButton:hover {
                background-color: #363636;
                border-color: #555555;
            }
            QPushButton:checked {
                background-color: #214456;
                border-color: #4fc3f7;
            }
            QComboBox {
                background-color: #242424;
                border: 1px solid #3c3c3c;
                border-radius: 4px;
                padding: 3px 8px;
                color: #ffffff;
                font-weight: 500;
            }
            QComboBox QAbstractItemView {
                background-color: #242424;
                selection-background-color: #37474f;
                color: #ffffff;
            }
            QSpinBox {
                background-color: #242424;
                border: 1px solid #3c3c3c;
                border-radius: 4px;
                padding: 2px 6px;
                color: #dcdcdc;
            }
            QSlider::groove:horizontal {
                height: 4px;
                background: #333333;
                border-radius: 2px;
            }
            QSlider::sub-page:horizontal {
                background: #555555;
                border-radius: 2px;
            }
            QSlider::handle:horizontal {
                background: #888888;
                width: 12px;
                margin: -4px 0;
                border-radius: 6px;
            }
            QTextEdit {
                background-color: #141414;
                border: 1px solid #2d2d2d;
                border-radius: 4px;
                color: #cccccc;
                padding: 4px;
            }
            QScrollBar:vertical {
                background: #181818;
                width: 6px;
            }
            QScrollBar::handle:vertical {
                background: #333333;
                border-radius: 3px;
            }
        """)

    def _on_method_changed(self, _index: int) -> None:
        self.arch.transit_enabled = self.combo_method.currentData()
        self.refresh_all()

    def _on_routing_mode_changed(self, index: int) -> None:
        """Переключение режима маршрутизации (возврат в ячейку / идти вниз при смещении)."""
        self.ctrl.set_return_to_origin(bool(self.combo_mode.currentData()))
        try:
            self.analytics.record_snapshot(
                self.arch, action_type="routing_mode",
                payload={"return_to_origin": self.arch.return_to_origin},
            )
        except (sqlite3.Error, OSError) as exc:
            self._report_save_error(exc)
        self.refresh_all()

    def _on_topo_changed(self, _index: int) -> None:
        key = self.combo_topo.currentData()
        profile = self.shape_settings[key]
        start, period = self.spin_arrival_start.value(), self.spin_arrival_period.value()
        if period == Matrix16Architecture.default_input_period(self.arch.rows):
            period = Matrix16Architecture.default_input_period(profile.layers)
        self.ctrl.pause()
        settings = self.input_settings.get(key, {})
        columns = Matrix16Architecture.COLS if key == "matrix16" else profile.inputs
        settings = {name: list(values[:columns]) + [None] * max(0, columns - len(values))
                    for name, values in settings.items()}
        cap = self.spin_n.value() or None
        if "input_request_limits" in settings:
            default_limit = cap or Matrix16Architecture.DEFAULT_REQUESTS_PER_INPUT
            settings["input_request_limits"] = [default_limit if value is None else value
                                                 for value in settings["input_request_limits"]]
        common = dict(q_required=min(4, profile.layers), total_initial_requests=cap,
                      transit_enabled=self.combo_method.currentData(), return_to_origin=self.arch.return_to_origin,
                      connection_count=self.spin_connections.value(), formulas=self.formulas, **settings)
        if key == "matrix16":
            self.arch = Matrix16Architecture(rows=profile.layers, **common)
        else:
            architecture = PyramidalArchitecture if key == "pyramid" else RhomboidArchitecture
            self.arch = architecture(widths=profile.widths(key), **common)
        self.arch.set_periodic_generation(start, period)
        self.arch.set_random_q(True, min_q=min(4, self.arch.rows), max_q=self.arch.rows)
        self.ctrl.set_architecture(self.arch)
        self.canvas.rebuild_canvas()
        self.canvas_scroll.verticalScrollBar().setValue(0)
        scrollbar = self.canvas_scroll.horizontalScrollBar()
        QTimer.singleShot(0, self, lambda: scrollbar.setValue(scrollbar.maximum() // 2))
        self.refresh_all()

    def _edit_shape(self) -> None:
        key = self.combo_topo.currentData()
        current = self.shape_settings[key]
        proposed = edit_shape(self, key, current)
        if proposed is not None and proposed != current:
            self.shape_settings[key] = proposed
            if proposed.widths(key) != current.widths(key):
                self._on_topo_changed(self.combo_topo.currentIndex())

    def _edit_formulas(self) -> None:
        proposed = edit_formulas(self, self.formulas, self.arch.formula_values(self.arch.neurons[0][0]))
        if proposed is not None and proposed != self.formulas:
            self.formulas = proposed
            self._on_topo_changed(self.combo_topo.currentIndex())

    def _on_timer_tick(self) -> None:
        if self.ctrl.state == PlayState.PLAYING:
            self.ctrl.step_forward()

    def toggle_play(self) -> None:
        self.ctrl.toggle_play()

    def _finish_simulation(self) -> None:
        history_left = len(self.arch.history) - 1 - self.arch.current_history_index
        values = [self.arch.formula_values(entry) for entry in self.arch.neurons[0]]
        first = max(self.formulas.first_tick(value) for value in values)
        max_pause = max(
            self.arch.input_periods[i] or self.formulas.pause_ticks(value)
            for i, value in enumerate(values)
        )
        max_service = self.arch.request_duration(self.arch.rows, self.arch.rows)
        budget = history_left + first + self.arch.total_initial_requests * (max_pause + max_service)
        self._run_ahead(max(500, budget))

    def _run_ahead(self, max_ticks: int) -> None:
        try:
            self.ctrl.fast_forward(max_ticks, on_new_tick=self._record_request_tick)
        except (sqlite3.Error, OSError) as exc:
            self.ctrl.pause()
            self._report_save_error(exc)

    def _report_save_error(self, error: Exception) -> None:
        self.statusBar().showMessage(f"Не удалось сохранить данные на такте {self.arch.current_tick}. {error}", 10000)

    def _record_request_tick(self) -> None:
        snapshot = self.arch.history[self.arch.current_history_index]
        types = {"INPUT", "ROUTE", "TRANSIT", "OUTPUT", "DONE", "REJECT"}
        if any(event["type"] in types or event["type"].startswith("FAULT") for event in snapshot.new_logs):
            self.analytics.record_snapshot(self.arch)

    def _edit_input_limits(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Настройки входов")
        layout = QVBoxLayout(dialog)
        cap = self.spin_n.value()
        layout.addWidget(QLabel("Задайте число заявок на каждом входе. Ноль отключает поступления."))
        layout.addWidget(QLabel("При каждом поступлении q рассчитывается заново. «По формуле» использует общую паузу."))
        fields = QWidget()
        grid = QGridLayout(fields)
        controls = []
        rows = self.arch.rows
        for column, title in enumerate(("Вход", "Заявок", "Пауза T, т.")):
            grid.addWidget(QLabel(title), 0, column)
        for col, (limit, period) in enumerate(zip(
            self.arch.input_request_limits, self.arch.input_periods,
        )):
            label = QLabel(f"Вход {col + 1}")
            quota = QSpinBox()
            quota.setRange(0, self.spin_n.maximum())
            quota.setValue(limit)
            delay = QSpinBox()
            delay.setRange(0, self.spin_arrival_period.maximum())
            delay.setSpecialValueText("По формуле")
            delay.setValue(period or 0)
            for i, widget in enumerate((label, quota, delay)):
                grid.addWidget(widget, col + 1, i)
            controls.append((quota, delay))
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(fields)
        scroll.setMinimumHeight(min(fields.sizeHint().height() + 4, 420))
        layout.addWidget(scroll)
        random_bar = QHBoxLayout()
        precision_button = QPushButton("Формула случайной q…")
        precision_button.setToolTip("Задать правило выбора разрядности для каждой будущей заявки.")
        proposed_formulas = self.formulas
        random_period = QPushButton("Случайная пауза для входов")
        base_period = Matrix16Architecture.default_input_period(rows)
        random_period.setToolTip(f"Заполнить паузы целыми числами от {base_period} до {2 * base_period} тактов")

        def edit_precision() -> None:
            nonlocal proposed_formulas
            values = self.arch.formula_values(self.arch.neurons[0][0])
            proposed = edit_formulas(dialog, proposed_formulas, values, precision_only=True)
            if proposed is not None:
                proposed_formulas = proposed

        def randomize_periods() -> None:
            for _, delay in controls:
                delay.setValue(random.randint(base_period, 2 * base_period))

        precision_button.clicked.connect(edit_precision)
        random_period.clicked.connect(randomize_periods)
        random_bar.addWidget(precision_button)
        random_bar.addWidget(random_period)
        layout.addLayout(random_bar)
        planned = QLabel()
        layout.addWidget(planned)

        def update_planned_count() -> None:
            count = sum(quota.value() for quota, _ in controls)
            if cap and cap < count:
                planned.setText(f"Задано {count}, поступит до {cap}. Для всех заявок выберите «По входам» в параметрах.")
            else:
                planned.setText(f"Всего заявок при включённых входах: {count}")

        for quota, _ in controls:
            quota.valueChanged.connect(update_planned_count)
        update_planned_count()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addWidget(buttons)
        if dialog.exec() == QDialog.Accepted:
            proposed = {"input_request_limits": [quota.value() for quota, _ in controls],
                        "input_periods": [delay.value() or None for _, delay in controls]}
            changed = {name: values for name, values in proposed.items() if values != list(getattr(self.arch, name))}
            if changed or proposed_formulas != self.formulas:
                self.formulas = proposed_formulas
                self.input_settings.setdefault(self.combo_topo.currentData(), {}).update(changed)
                self._on_topo_changed(self.combo_topo.currentIndex())

    def _on_speed_changed(self, val: int) -> None:
        self.ctrl.set_speed(val)
        if self.timer.isActive():
            self.timer.setInterval(val)

    def _on_arrival_schedule_changed(self, _value: int) -> None:
        first = self.spin_arrival_start.value()
        period = self.spin_arrival_period.value()
        self.ctrl.set_periodic_generation(first, period)
        try:
            self.analytics.record_action(self.arch, "arrival_schedule", {"first_tick": first, "period": period})
            self.analytics.update_run_metadata(generation_start_tick=first, generation_period=period)
        except (sqlite3.Error, OSError) as exc:
            self._report_save_error(exc)

    def _on_slider_moved(self, val: int) -> None:
        if val != self.arch.current_history_index:
            self.ctrl.go_to_tick(val)

    def _on_controller_tick(self, tick: int) -> None:
        if self.arch.current_history_index == len(self.arch.history) - 1:
            try:
                self.analytics.record_snapshot(self.arch)
            except (sqlite3.Error, OSError) as exc:
                if self.ctrl.state == PlayState.PLAYING:
                    self.ctrl.pause()
                self._report_save_error(exc)
        self.refresh_all()
        if self.arch.is_finished() and self.analytics_panel.isVisible():
            self.analytics_panel.refresh()

    def _on_controller_state_change(self, state: PlayState) -> None:
        if state == PlayState.PLAYING:
            self.btn_play.setText("Пауза")
            if not self.timer.isActive():
                self.timer.start(self.ctrl.speed_ms)
        elif state in (PlayState.PAUSED, PlayState.STOPPED, PlayState.FINISHED):
            self.btn_play.setText("Пуск")
            if self.timer.isActive():
                self.timer.stop()
        self.refresh_all()
        if state != PlayState.STOPPED:
            try:
                self.analytics.record_action(self.arch, "play_state", {"state": state.name})
            except sqlite3.Error as exc:
                self._report_save_error(exc)

    def _on_controller_reset(self) -> None:
        if self.timer.isActive():
            self.timer.stop()
        self.btn_play.setText("Пуск")
        self.lbl_fault_result.clear()
        title = self.combo_topo.currentText()
        self.analytics.prepare_run({"experiment_name": f"{title} · ручной прогон", "failure_mode": "none"})
        self.refresh_all()

    def refresh_all(self) -> None:
        if not self.arch.history:
            return

        self.canvas.refresh_views()
        self._refresh_fault_controls()

        total_hist = len(self.arch.history) - 1
        curr_idx = self.arch.current_history_index

        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setRange(0, total_hist)
        self.timeline_slider.setValue(curr_idx)
        self.timeline_slider.blockSignals(False)

        self.lbl_tick.setText(f"Такт: {self.arch.current_tick} ({curr_idx}/{total_hist})")
        self.combo_method.setEnabled(
            total_hist == 0 and self.analytics.run_id is None and self.ctrl.state != PlayState.PLAYING
        )

        if self.combo_mode.currentData() != self.arch.return_to_origin:
            self.combo_mode.blockSignals(True)
            self.combo_mode.setCurrentIndex(self.combo_mode.findData(self.arch.return_to_origin))
            self.combo_mode.blockSignals(False)

        bottom = "выходов" if self.arch.has_output_neurons else "снизу"
        self.lbl_shape.setText(
            f"{self.arch.rows} слоёв · до {self.arch.cols} в ряду · "
            f"{self.arch.input_columns_count} входов · {self.arch.widths[-1]} {bottom}"
        )
        directions = ("1 ↓", "2 ↙", "3 ↘", "4 ↙↙")
        legend = "   ".join(directions[:self.arch.connection_count])
        if self.arch.return_to_origin:
            legend += "   ·   С возвратом к исходному столбцу"
        if self.arch.transit_enabled:
            legend += "   ·   →# и цветной пунктир — транзит"
        self.matrix_legend.setText(legend)

        for control, value in (
            (self.spin_arrival_start, self.arch.generation_start_tick),
            (self.spin_arrival_period, self.arch.generation_period),
        ):
            if control.value() != value:
                control.blockSignals(True)
                control.setValue(value)
                control.blockSignals(False)

        kpi = self.ctrl.get_kpi()
        self.kpi_total.setText(f"{kpi['total']} / {self.arch.planned_requests}")
        self.kpi_active.setText(str(kpi["active"]))
        self.kpi_completed.setText(str(kpi["completed"]))
        self.kpi_rejected.setText(str(kpi["rejected"]))
        self.kpi_faults.setText(f"{kpi['faults_count']} / {kpi['total_neurons']}")
        self.kpi_fail_rate.setText(f"{kpi['fail_rate']:.1f} %")

        self._update_logs()

    def _update_logs(self) -> None:
        html_lines = []
        for entry in reversed(self.arch.logs):
            if entry["tick"] > self.arch.current_tick:
                continue

            etype = entry["type"]
            msg = escape(entry["msg"])
            t = entry["tick"]

            if etype in ("FAULT", "REJECT"):
                color = "#ef5350"
            elif etype in ("DONE", "OUTPUT"):
                color = "#66bb6a"
            elif etype == "BUILT":
                color = "#ab47bc"
            elif etype == "TRANSIT":
                color = "#4dd0b0"
            elif etype == "ROUTE":
                color = "#4fc3f7"
            elif etype == "INPUT":
                color = "#ffca28"
            else:
                color = "#9e9e9e"

            html_lines.append(
                f"<div style='margin-bottom: 2px;'>"
                f"<span style='color: #666666;'>[{t:02d}]</span> "
                f"<span style='color: {color};'>[{etype}]</span> "
                f"<span style='color: #cccccc;'>{msg}</span>"
                f"</div>"
            )
            if len(html_lines) == 160:
                break

        self.log_view.setHtml("".join(reversed(html_lines)))
        scrollbar = self.log_view.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def closeEvent(self, event) -> None:
        self.analytics.close()
        super().closeEvent(event)


def run_gui():
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    window = MainWindow()
    if "--analytics" in sys.argv:
        window.workspace_tabs.setCurrentWidget(window.analytics_panel)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run_gui())
