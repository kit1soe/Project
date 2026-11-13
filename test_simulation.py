"""
Модульные тесты для проверки НС АЦП (на базе unittest):
1. Абстрактный суперкласс BaseArchitecture.
2. Архитектура ToroidalGridArchitecture (тороид 6x6).
3. Архитектура RhomboidArchitecture (ромбовидная W=[4, 6, 8, 6, 4]).
4. Архитектура Star8Architecture (восьмиконечная звезда с 6 входами).
5. Формула времени жизни t = 2*q + q + 2.
6. Потактовое построение конвейера с уменьшением q_remaining.
7. Алгоритм возврата в исходный столбец (канал).
8. Машина времени (Memento) и ветвление сценариев.
9. Контроллер симуляции SimulationController и динамическое переключение архитектур.
10. Корректность инициализации и смены топологий в GUI (в headless-режиме).
"""

import os
import json
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from models import (
    BaseArchitecture, ToroidalGridArchitecture, RhomboidArchitecture,
    PyramidalArchitecture,
    Star8Architecture, HoneycombPipelineArchitecture, SymmetricStar8Architecture,
    Funnel8Architecture, ChordalFunnel8Architecture,
    SimulationEngine,
    NeuronState, RequestStatus, PlayState, Request, Neuron,
    ArrivalMode, PoissonRequestGenerator,
)
from controller import SimulationController
from analytics_db import AnalyticsRecorder, SCHEMA
from batch_experiments import run_batch, run_single


class TestSimulation(unittest.TestCase):

    def test_input_disconnect_preserves_busy_request_and_history(self):
        arch = ToroidalGridArchitecture(rows=3, cols=2, q_required=2, total_initial_requests=2)
        arch.step_forward()
        entry = arch.get_neuron((0, 0))
        first = arch.all_requests[0]
        self.assertEqual(entry.state, NeuronState.BUSY)

        self.assertTrue(arch.toggle_neuron_fault(0, 0))
        self.assertFalse(entry.input_stream_enabled)
        self.assertTrue(entry.is_operational)
        self.assertFalse(entry.pending_fault)
        arch.step_forward()
        arch.step_forward()
        self.assertEqual(arch.all_requests[1].input_neuron_index, (0, 1))
        self.assertNotEqual(first.status, RequestStatus.REJECTED)

        arch.step_backward()
        self.assertFalse(arch.get_neuron((0, 0)).input_stream_enabled)
        arch.step_forward()
        arch.fast_forward_to_end()
        self.assertTrue(arch.get_neuron((0, 0)).is_operational)
        self.assertEqual(arch.rejected_count, 0)

    def test_random_faults_never_select_input_neurons(self):
        arch = ToroidalGridArchitecture(rows=3, cols=3, q_required=2, total_initial_requests=1)
        changed = arch.randomize_faults(count=100, probability=1.0, seed=7)
        self.assertTrue(changed)
        self.assertTrue(all(row > 0 for row, _ in changed))
        self.assertTrue(all(n.is_operational and n.input_stream_enabled for n in arch.all_neurons() if n.row == 0))

    def test_random_q_is_per_request_and_reproducible(self):
        arch = ToroidalGridArchitecture(rows=6, cols=6, q_required=4, total_initial_requests=12)
        arch.set_random_q(True, min_q=2, max_q=4, seed=42)
        expected = list(arch.random_q_values)
        arch.fast_forward_to_end(max_ticks=200)
        self.assertEqual([r.q_required for r in arch.all_requests], expected)
        self.assertGreater(len(set(expected)), 1)
        self.assertTrue(all(2 <= r.q_required <= 4 and r.service_time == 3 * r.q_required + 2 for r in arch.all_requests))
        arch.go_to_history_tick(0)
        self.assertEqual(arch.random_q_values, expected)

    def test_pyramid_and_rhombus_have_three_downward_connections(self):
        for architecture in (PyramidalArchitecture(), RhomboidArchitecture()):
            with self.subTest(architecture=type(architecture).__name__):
                self.assertFalse(architecture.return_to_origin)
                topology = architecture.get_topology_info()
                self.assertTrue(topology["wrap_horizontal"])
                request = Request(1, q_required=4, input_neuron_index=(0, 0))
                for neuron in architecture.all_neurons():
                    candidates = architecture.get_candidate_neighbors(neuron, request)
                    edges = [edge for edge in topology["edges"] if edge["from"] == neuron.address]
                    targets = [neighbor.address for neighbor, _ in candidates]
                    self.assertEqual(targets, [edge["to"] for edge in edges])
                    if neuron.row == architecture.rows - 1:
                        self.assertEqual(targets, [])
                        continue
                    self.assertEqual(len(targets), 3)
                    self.assertEqual(len(set(targets)), 3)
                    self.assertTrue(all(row == neuron.row + 1 for row, _ in targets))
                self.assertTrue(any(edge.get("wrap") for edge in topology["edges"]))

    def test_layered_requests_can_wrap_in_both_directions(self):
        cases = (
            (PyramidalArchitecture, 0, [(1, 1), (2, 0)],
             [(0, 0), (1, 0), (2, 5), (3, 6)], ((1, 0), (2, 5))),
            (PyramidalArchitecture, 3, [(1, 4), (1, 3)],
             [(0, 3), (1, 0), (2, 0)], ((0, 3), (1, 0))),
            (RhomboidArchitecture, 0, [(1, 1), (2, 1), (3, 0)],
             [(0, 0), (1, 0), (2, 0), (3, 5)], ((2, 0), (3, 5))),
            (RhomboidArchitecture, 3, [(1, 4), (1, 3), (2, 6), (2, 5), (3, 5), (3, 4)],
             [(0, 3), (1, 5), (2, 7), (3, 0)], ((2, 7), (3, 0))),
        )
        for architecture_type, input_col, faults, expected_path, wrapped in cases:
            with self.subTest(architecture=architecture_type.__name__, input_col=input_col):
                arch = architecture_type(q_required=len(expected_path), total_initial_requests=1)
                arch.input_cursor = input_col
                for address in faults:
                    arch.toggle_neuron_fault(*address)
                for _ in expected_path:
                    arch.step_forward()
                request = arch.all_requests[0]
                self.assertEqual(request.path, expected_path)
                self.assertTrue(request.is_pipeline_built())
                self.assertNotEqual(request.status, RequestStatus.REJECTED)
                edge = next(edge for edge in arch.get_topology_info()["edges"]
                            if (edge["from"], edge["to"]) == wrapped)
                self.assertTrue(edge["wrap"])

    def test_layered_architecture_requires_three_distinct_targets(self):
        for architecture_type in (PyramidalArchitecture, RhomboidArchitecture):
            with self.subTest(architecture=architecture_type.__name__):
                with self.assertRaises(ValueError):
                    architecture_type(widths=[4, 2])

    def test_layered_paths_stay_vertical_after_local_bypass(self):
        for architecture_type in (PyramidalArchitecture, RhomboidArchitecture):
            for input_col in (0, 3):
                arch = architecture_type(q_required=4, total_initial_requests=1)
                arch.input_cursor = input_col
                arch.step_forward()
                req = arch.all_requests[0]
                positions = {tuple(node["address"]): node["x"] for node in arch.get_topology_info()["nodes"]}
                first = arch.get_neuron(req.path[-1])
                straight, _ = arch.get_candidate_neighbors(first, req)[0]
                self.assertAlmostEqual(positions[first.address], positions[straight.address])
                arch.toggle_neuron_fault(*straight.address)
                arch.step_forward()
                moved = req.path[-1]
                self.assertAlmostEqual(abs(positions[moved] - positions[first.address]), 1 / max(arch.widths))
                arch.step_forward()
                self.assertAlmostEqual(positions[req.path[-1]], positions[moved])

    def test_layered_unobstructed_requests_are_geometrically_vertical(self):
        for architecture_type in (PyramidalArchitecture, RhomboidArchitecture):
            for input_col in range(4):
                arch = architecture_type(q_required=5, total_initial_requests=1)
                arch.input_cursor = input_col
                for _ in range(5):
                    arch.step_forward()
                request = arch.all_requests[0]
                positions = {tuple(node["address"]): node["x"] for node in arch.get_topology_info()["nodes"]}
                self.assertEqual(len(request.path), 5)
                self.assertTrue(request.is_pipeline_built())
                for address in request.path:
                    self.assertAlmostEqual(positions[address], positions[request.path[0]])

    def test_disabled_inputs_do_not_cause_rejected_requests(self):
        arch = ToroidalGridArchitecture(rows=3, cols=2, q_required=2, total_initial_requests=3)
        arch.toggle_neuron_fault(0, 0)
        arch.toggle_neuron_fault(0, 1)
        arch.step_forward()
        self.assertTrue(arch.is_finished())
        self.assertEqual(arch.total_generated, 0)
        self.assertEqual(arch.rejected_count, 0)
        arch.toggle_neuron_fault(0, 1)
        arch.fast_forward_to_end(max_ticks=100)
        self.assertEqual(arch.total_generated, 3)
        self.assertTrue(all(r.input_neuron_index == (0, 1) for r in arch.all_requests))

    def test_poisson_request_generator_is_reproducible(self):
        """Одинаковый seed даёт одинаковое дискретное расписание заявок."""
        first = PoissonRequestGenerator(rate=0.5, seed=42).schedule(20)
        second = PoissonRequestGenerator(rate=0.5, seed=42).schedule(20)
        self.assertEqual(first, second)
        self.assertEqual(sum(first.values()), 20)
        self.assertTrue(all(tick >= 1 for tick in first))

    def test_poisson_arrival_mode_generates_requested_count(self):
        """Пуассоновский режим сохраняет число заявок и виден в конфигурации."""
        arch = ToroidalGridArchitecture(rows=6, cols=6, q_required=2, total_initial_requests=8)
        arch.set_arrival_process(ArrivalMode.POISSON, rate=0.75, seed=7)
        self.assertEqual(arch.get_arrival_config()["mode"], "poisson")
        self.assertEqual(sum(arch.poisson_schedule.values()), 8)

        controller = SimulationController(arch)
        for _ in range(max(arch.poisson_schedule) + arch.q_required * 3 + 8):
            if arch.is_finished():
                break
            controller.step_forward()
        self.assertEqual(arch.total_generated, 8)
        self.assertTrue(arch.is_finished())

    def test_headless_mode_does_not_build_history(self):
        """Пакетный режим сохраняет только начальный снимок."""
        arch = ToroidalGridArchitecture(rows=3, cols=3, q_required=2, total_initial_requests=2)
        arch.set_history_enabled(False)
        controller = SimulationController(arch)
        controller.fast_forward(max_ticks=100)
        self.assertEqual(len(arch.history), 1)
        self.assertTrue(arch.is_finished())

    def test_batch_experiment_exports_metrics(self):
        """Headless-прогон возвращает метрики и создаёт CSV/HTML."""
        with TemporaryDirectory() as tmp:
            rows, csv_path, html_path = run_batch(
                output_dir=Path(tmp),
                request_counts=[4],
                q_values=[2],
                arrival_rates=[0.8],
                failure_counts=[0, 1],
                topologies=["torus"],
                seed=11,
                max_ticks=500,
            )
            self.assertEqual(len(rows), 2)
            self.assertTrue(csv_path.exists())
            self.assertTrue(html_path.exists())
            self.assertTrue(all("rejection_probability" in row for row in rows))
            self.assertTrue(all(int(row["generated"]) == 4 for row in rows))

    def test_fast_forward_reports_timeout(self):
        """Ограниченный fast-forward не маскируется под завершённую симуляцию."""
        arch = ToroidalGridArchitecture(rows=6, cols=6, q_required=4, total_initial_requests=6)
        controller = SimulationController(arch)
        controller.fast_forward(max_ticks=1)
        self.assertFalse(arch.is_finished())
        self.assertEqual(controller.state, PlayState.PAUSED)

    def test_analytics_persists_arrival_configuration(self):
        """Параметры пуассоновского потока доступны в сводке запуска."""
        with TemporaryDirectory() as tmp:
            arch = ToroidalGridArchitecture(rows=3, cols=3, q_required=2, total_initial_requests=2)
            arch.set_arrival_process(ArrivalMode.POISSON, rate=0.75, seed=19)
            with AnalyticsRecorder(Path(tmp) / "analytics.sqlite") as recorder:
                run_id = recorder.start_run(arch)
                summary = recorder.get_run_summary(run_id)
            self.assertEqual(summary["arrival_mode"], "poisson")
            self.assertEqual(summary["arrival_rate"], 0.75)
            self.assertEqual(summary["arrival_seed"], 19)

    def test_analytics_persists_random_q_and_disconnected_input(self):
        with TemporaryDirectory() as tmp:
            arch = ToroidalGridArchitecture(rows=3, cols=3, q_required=3, total_initial_requests=2)
            arch.set_random_q(True, min_q=2, max_q=3, seed=23)
            with AnalyticsRecorder(Path(tmp) / "analytics.sqlite") as recorder:
                run_id = recorder.start_run(arch)
                arch.toggle_neuron_fault(0, 1)
                recorder.record_snapshot(arch)
                summary = recorder.get_run_summary(run_id)
                state = recorder.db.execute(
                    "SELECT input_stream_enabled,is_operational FROM neuron_states WHERE run_id=? AND row=0 AND col=1",
                    (run_id,),
                ).fetchone()
            self.assertTrue(summary["random_q_enabled"])
            self.assertEqual(summary["random_q_seed"], 23)
            self.assertEqual(tuple(state), (0, 1))

    def test_curator_experiment_summary_and_log(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "analytics.sqlite"
            arch = ToroidalGridArchitecture(rows=3, cols=3, q_required=2, total_initial_requests=3)
            arch.toggle_neuron_fault(0, 1)
            arch.toggle_neuron_fault(1, 0)
            with AnalyticsRecorder(db_path) as recorder:
                run_id = recorder.start_run(arch)
                while not arch.is_finished():
                    arch.step_forward()
                    recorder.record_snapshot(arch)
                row = recorder.db.execute("SELECT * FROM experiments WHERE id=?", (run_id,)).fetchone()
                self.assertEqual(row["architecture_type"], "toroidal_grid")
                self.assertEqual(json.loads(row["r_width"]), [3, 3, 3])
                self.assertEqual(json.loads(row["number_of_disconnected_input_streams"]), [0, 1, 0])
                self.assertEqual(row["number_of_application_completed"], arch.completed_count)
                self.assertEqual(row["number_of_application_dropped"], arch.rejected_count)
                self.assertEqual(row["number_of_malfunctioning_neurons"], 1)
                log_path = db_path.parent / row["name_file_log"]
                self.assertTrue(log_path.is_file())
                self.assertIn("INPUT", log_path.read_text(encoding="utf-8-sig"))

            # Старые архивы получают сводку из уже сохранённого снимка.
            db = sqlite3.connect(db_path)
            try:
                db.execute("DROP TABLE experiments")
                db.commit()
            finally:
                db.close()
            with AnalyticsRecorder(db_path) as recorder:
                row = recorder.db.execute("SELECT * FROM experiments WHERE id=?", (run_id,)).fetchone()
                self.assertEqual(json.loads(row["r_width"]), [3, 3, 3])
                self.assertEqual(json.loads(row["number_of_disconnected_input_streams"]), [0, 1, 0])
                self.assertEqual(row["number_of_malfunctioning_neurons"], 1)

    def test_existing_analytics_database_gains_input_and_q_columns(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.sqlite"
            legacy_schema = SCHEMA
            for line in (
                "    random_q_enabled INTEGER DEFAULT 0,\n",
                "    random_q_min INTEGER,\n",
                "    random_q_max INTEGER,\n",
                "    random_q_seed INTEGER,\n",
                "    input_stream_enabled INTEGER DEFAULT 1,\n",
            ):
                legacy_schema = legacy_schema.replace(line, "")
            db = sqlite3.connect(path)
            try:
                db.executescript(legacy_schema)
            finally:
                db.close()
            with AnalyticsRecorder(path) as recorder:
                run_columns = {row[1] for row in recorder.db.execute("PRAGMA table_info(runs)")}
                neuron_columns = {row[1] for row in recorder.db.execute("PRAGMA table_info(neuron_states)")}
                self.assertIn("random_q_seed", run_columns)
                self.assertIn("input_stream_enabled", neuron_columns)

    def test_base_architecture_is_abstract(self):
        """Проверка, что BaseArchitecture абстрактен и не может быть создан напрямую."""
        with self.assertRaises(TypeError):
            BaseArchitecture()

    def test_lifetime_formula(self):
        """Проверка формулы времени жизни заявки: t = 2*q + q + 2 (= 3*q + 2)."""
        for q in [2, 3, 4, 5, 6]:
            req = Request(request_id=1, q_required=q)
            expected_time = 2 * q + q + 2
            self.assertEqual(req.service_time, expected_time)
            self.assertEqual(req.remaining_service_time, expected_time)
            self.assertEqual(req.q_remaining, q)

    def test_pipeline_decrements_q(self):
        """
        Проверка, что по мере продвижения сквозь слои q_remaining уменьшается на 1 за такт,
        а цепочка ОИН успешно формируется.
        """
        arch = ToroidalGridArchitecture(rows=6, cols=4, q_required=4, total_initial_requests=1)
        ctrl = SimulationController(arch)

        # Такт 1: ввод Заявки #1 на [0, 0]
        ctrl.step_forward()
        self.assertEqual(len(arch.all_requests), 1)
        req = arch.all_requests[0]
        self.assertEqual(req.path, [(0, 0)])
        self.assertEqual(req.q_remaining, 3)  # Было 4, 1 занят на входе, 3 осталось
        self.assertEqual(req.status, RequestStatus.IN_PROGRESS)

        # Такт 2: переход на [1, 0]
        ctrl.step_forward()
        self.assertEqual(req.path, [(0, 0), (1, 0)])
        self.assertEqual(req.q_remaining, 2)

        # Такт 3: переход на [2, 0]
        ctrl.step_forward()
        self.assertEqual(req.path, [(0, 0), (1, 0), (2, 0)])
        self.assertEqual(req.q_remaining, 1)

        # Такт 4: переход на [3, 0] -> цепочка полностью построена!
        ctrl.step_forward()
        self.assertEqual(req.path, [(0, 0), (1, 0), (2, 0), (3, 0)])
        self.assertEqual(req.q_remaining, 0)
        self.assertTrue(req.is_pipeline_built())

    def test_return_to_origin_column(self):
        """
        Проверка, что при сбое нейрона заявка сдвигается в соседний столбец,
        а на следующем такте возвращается обратно в свой исходный столбец.
        """
        arch = ToroidalGridArchitecture(rows=6, cols=4, q_required=4, total_initial_requests=1)
        # Создаем сбой в [1, 0] (прямо на пути Заявки #1, входящей в [0, 0])
        arch.toggle_neuron_fault(1, 0)
        ctrl = SimulationController(arch)

        # Такт 1: Заявка #1 вошла в [0, 0]
        ctrl.step_forward()
        req = arch.all_requests[0]
        self.assertEqual(req.path, [(0, 0)])

        # Такт 2: [1, 0] в сбое! Заявка вынуждена повернуть.
        # Для [0, 0] соседи: центр=[1, 0](сбой), лево=[1, 3], право=[1, 1].
        # Приоритет в своем столбце: центр -> лево -> право. Значит идет в лево [1, 3]!
        ctrl.step_forward()
        self.assertEqual(req.path[-1], (1, 3))
        self.assertEqual(req.origin_col, 0)

        # Такт 3: Заявка находится в [1, 3] (левее исходного столбца 0).
        # До столбца 0: вправо 1 шаг, влево 3 шага.
        # Приоритет возврата: вправо ([2, 0]) -> центр ([2, 3]) -> лево ([2, 2]).
        # Должна успешно вернуться в свой исходный столбец 0: [2, 0]!
        ctrl.step_forward()
        self.assertEqual(req.path[-1], (2, 0))

        # Такт 4: Снова в своем столбце 0, идет прямо вниз в [3, 0]
        ctrl.step_forward()
        self.assertEqual(req.path[-1], (3, 0))
        self.assertTrue(req.is_pipeline_built())

    def test_torus_6x6_default(self):
        """Проверка дефолтной матрицы 6x6 (36 нейронов, 6 входов)."""
        torus = ToroidalGridArchitecture()
        self.assertEqual(torus.rows, 6)
        self.assertEqual(torus.cols, 6)
        self.assertEqual(len(torus.all_neurons()), 36)
        self.assertEqual(torus.input_columns_count, 6)
        info = torus.get_topology_info()
        self.assertEqual(len(info["nodes"]), 36)
        self.assertEqual(info["type"], "toroidal_grid")

    def test_torus_wrap_only_horizontal(self):
        """
        Проверка, что ToroidalGridArchitecture закольцована ТОЛЬКО по горизонтали,
        а по вертикали закольцовывание отсутствует (с последнего слоя нет переходов на нулевой).
        """
        torus = ToroidalGridArchitecture(rows=6, cols=6)
        req = Request(request_id=1, q_required=4, input_neuron_index=(0, 0))

        # Горизонтальное закольцовывание работает: из (0, 0) сосед слева - (1, 5)
        n_top_left = torus.get_neuron((0, 0))
        cands_top = torus.get_candidate_neighbors(n_top_left, req)
        cand_addresses = [n.address for n, _ in cands_top]
        self.assertIn((1, 0), cand_addresses)
        self.assertIn((1, 5), cand_addresses)  # (0 - 1) % 6 == 5
        self.assertIn((1, 1), cand_addresses)

        # Вертикальное закольцовывание отсутствует: из последнего слоя (5, c) нет переходов на слой 0
        n_bottom = torus.get_neuron((5, 0))
        cands_bottom = torus.get_candidate_neighbors(n_bottom, req)
        self.assertEqual(cands_bottom, [], "С последнего слоя не должно быть переходов на слой 0")

        # Проверка ребер топологии: ни одно ребро не ведет с 5-го слоя на 0-й
        info = torus.get_topology_info()
        edge_map = {(edge["from"], edge["to"]): edge for edge in info["edges"]}
        self.assertTrue(edge_map[((0, 0), (1, 5))]["wrap"])
        self.assertTrue(edge_map[((0, 5), (1, 0))]["wrap"])
        for edge in info["edges"]:
            self.assertNotEqual(
                (edge["from"][0], edge["to"][0]),
                (5, 0),
                "Ребро не должно закольцовываться с нижнего слоя на верхний"
            )

    def test_mvc_controller_separation(self):
        """
        Проверка, что SimulationController находится в отдельном модуле controller.py (MVC),
        а также доступен через models.py для обратной совместимости.
        """
        import controller
        import models
        self.assertTrue(hasattr(controller, "SimulationController"))
        self.assertTrue(hasattr(models, "SimulationController"))
        self.assertIs(controller.SimulationController, models.SimulationController)

    def test_rhomboid_architecture(self):
        """
        Проверка ромбовидной архитектуры (RhomboidArchitecture):
        1. Структура слоев W=[4, 6, 8, 6, 4] (28 нейронов).
        2. Потактовое построение конвейера с уменьшением q_remaining.
        3. Обход сбойного нейрона.
        4. Завершение работы алгоритма (fast forward).
        """
        arch = RhomboidArchitecture(widths=[4, 6, 8, 6, 4], q_required=3, total_initial_requests=2)
        self.assertEqual(len(arch.all_neurons()), 4 + 6 + 8 + 6 + 4)
        info = arch.get_topology_info()
        self.assertEqual(info["type"], "rhomboid")
        self.assertEqual(len(info["nodes"]), 28)

        # Искусственный сбой во 2-м слое
        arch.toggle_neuron_fault(1, 1)
        self.assertFalse(arch.get_neuron((1, 1)).is_operational)

        ctrl = SimulationController(arch)
        ctrl.step_forward()  # такт 1
        self.assertEqual(len(arch.all_requests), 1)
        req = arch.all_requests[0]
        self.assertEqual(req.path, [(0, 0)])

        # Проходим несколько шагов
        for _ in range(5):
            ctrl.step_forward()

        # Завершаем до конца
        ctrl.fast_forward()
        self.assertTrue(arch.is_finished())
        self.assertGreater(arch.completed_count, 0)

    def test_star8_architecture(self):
        """
        Проверка радиальной восьмиконечной архитектуры (Star8Architecture):
        1. 4 входных узла и глубина 4: 4 + 8*4 + 4 = 40 узлов.
        2. 6 входных узлов и глубина 4: 6 + 8*4 + 4 = 42 узла.
        3. Иерархия степеней: deg+(V0)=4..5 -> deg+(V1)=4 -> deg+(V2)=3 -> deg+(V3)=1 -> deg+(V4)=0.
        4. Обход локального сбоя луча через промежуточные мосты.
        5. Корректное завершение обработки.
        """
        # Конфигурация с 4 входами и глубиной 4 (40 узлов)
        arch4 = Star8Architecture(ray_depth=4, num_inputs=4, q_required=4, total_initial_requests=4)
        self.assertEqual(len(arch4.all_neurons()), 40)
        info4 = arch4.get_topology_info()
        self.assertEqual(info4["type"], "star8")
        self.assertEqual(len(info4["nodes"]), 40)
        self.assertEqual(info4["num_inputs"], 4)
        self.assertEqual(info4["ray_depth"], 4)

        # Конфигурация с 6 входами и глубиной 4 (42 узла)
        arch6 = Star8Architecture(ray_depth=4, num_inputs=6, q_required=4, total_initial_requests=6)
        self.assertEqual(len(arch6.all_neurons()), 42)
        info6 = arch6.get_topology_info()
        self.assertEqual(info6["type"], "star8")
        self.assertEqual(len(info6["nodes"]), 42)
        self.assertEqual(info6["num_inputs"], 6)

        # Проверяем, что узлы входов [0, 0]..[0, 5] присутствуют
        for c in range(6):
            n = arch6.get_neuron((0, c))
            self.assertIsNotNone(n)

        # Проверяем иерархию степеней (outgoing candidate count):
        req_dummy = Request(request_id=99, q_required=4, input_neuron_index=(0, 0))
        # Слой 3: строго 1 связь прямо в слой 4
        cands_v3 = arch6.get_candidate_neighbors(arch6.get_neuron((3, 0)), req_dummy)
        self.assertEqual(len(cands_v3), 1)
        self.assertEqual((cands_v3[0][0].row, cands_v3[0][0].col), (4, 0))

        # Слой 4 (терминальный): 0 связей
        cands_v4 = arch6.get_candidate_neighbors(arch6.get_neuron((4, 0)), req_dummy)
        self.assertEqual(len(cands_v4), 0)

        # Искусственный сбой на луче 0 первого кольца
        arch6.toggle_neuron_fault(1, 0)
        self.assertFalse(arch6.get_neuron((1, 0)).is_operational)

        ctrl = SimulationController(arch6)
        ctrl.step_forward()  # такт 1: первая заявка заходит в центр [0, 0]
        req1 = arch6.all_requests[0]
        self.assertEqual(req1.path[0], (0, 0))

        # Запускаем fast-forward и проверяем отказоустойчивость: заявки должны успешно завершиться
        ctrl.fast_forward()
        self.assertTrue(arch6.is_finished())
        self.assertGreater(arch6.completed_count, 0)

    def test_honeycomb_architecture(self):
        """
        Проверка гексагональной сотовой архитектуры (HoneycombPipelineArchitecture, deg=3):
        1. Размерность: 5 слоев x 6 колонок = 30 нейронов.
        2. Степень связности: строго deg = 3 для промежуточных узлов (вниз, влево-вниз, вправо-вниз).
        3. Обход сбоя: при выходе из строя узла [1, 0] заявка успешно обходит его по диагонали.
        4. Завершение симуляции без тупиков.
        """
        honey = HoneycombPipelineArchitecture(rows=5, cols=6, q_required=4, total_initial_requests=6)
        self.assertEqual(len(honey.all_neurons()), 30)
        info = honey.get_topology_info()
        self.assertEqual(info["type"], "honeycomb")
        self.assertEqual(len(info["nodes"]), 30)

        # Проверка степени связности deg=3 для внутренних узлов
        dummy = Request(request_id=1, q_required=4, input_neuron_index=(0, 0))
        cands_r1 = honey.get_candidate_neighbors(honey.get_neuron((1, 2)), dummy)
        self.assertEqual(len(cands_r1), 3)

        # Терминальный слой (слой 4) не имеет дальнейших переходов
        cands_r4 = honey.get_candidate_neighbors(honey.get_neuron((4, 2)), dummy)
        self.assertEqual(len(cands_r4), 0)

        # Тест обхода сбоя
        honey.toggle_neuron_fault(1, 0)
        self.assertFalse(honey.get_neuron((1, 0)).is_operational)

        ctrl = SimulationController(honey)
        ctrl.fast_forward()
        self.assertTrue(honey.is_finished())
        self.assertGreater(honey.completed_count, 0)

    def test_symmetric_star8_architecture(self):
        """
        Проверка симметричной радиальной архитектуры (SymmetricStar8Architecture, deg=3):
        1. Узлы: 6 входных + 8 лучей * 4 слоя = 38 узлов.
        2. Степень связности: строго deg = 3 для промежуточных узлов (радиально + 2 хорды кольца C8).
        3. Обход сбоя: при выходе из строя узла [2, 0] заявка обходит узел через хордовое кольцо.
        4. Завершение симуляции.
        """
        sym = SymmetricStar8Architecture(ray_depth=4, num_inputs=6, q_required=4, total_initial_requests=6)
        self.assertEqual(len(sym.all_neurons()), 38)
        info = sym.get_topology_info()
        self.assertEqual(info["type"], "sym_star8")
        self.assertEqual(len(info["nodes"]), 38)

        # Проверка степени связности deg=3 для узла на луче
        dummy = Request(request_id=1, q_required=4, input_neuron_index=(0, 0))
        cands = sym.get_candidate_neighbors(sym.get_neuron((2, 0)), dummy)
        self.assertEqual(len(cands), 3)

        # Искусственный сбой
        sym.toggle_neuron_fault(2, 0)
        self.assertFalse(sym.get_neuron((2, 0)).is_operational)

        ctrl = SimulationController(sym)
        ctrl.fast_forward()
        self.assertTrue(sym.is_finished())
        self.assertGreater(sym.completed_count, 0)

    def test_controller_architecture_switching(self):
        """
        Проверка динамической смены архитектуры в SimulationController:
        - Переключение между ToroidalGrid, Rhomboid и Star8.
        - Сброс тактов и состояния.
        """
        torus = ToroidalGridArchitecture(rows=6, cols=4, q_required=3, total_initial_requests=2)
        ctrl = SimulationController(torus)

        ctrl.step_forward()
        ctrl.step_forward()
        self.assertEqual(ctrl.current_tick, 2)

        # Переключаемся на Ромб
        rhombus = RhomboidArchitecture(widths=[4, 6, 8, 6, 4], q_required=3, total_initial_requests=2)
        ctrl.set_architecture(rhombus)
        self.assertIs(ctrl.architecture, rhombus)
        self.assertEqual(ctrl.current_tick, 0)
        self.assertEqual(ctrl.state, PlayState.STOPPED)

        ctrl.step_forward()
        self.assertEqual(ctrl.current_tick, 1)

        # Переключаемся на Звезду
        star8 = Star8Architecture(ray_depth=3, num_inputs=6, q_required=3, total_initial_requests=2)
        ctrl.set_architecture(star8)
        self.assertIs(ctrl.architecture, star8)
        self.assertEqual(ctrl.current_tick, 0)

        ctrl.step_forward()
        self.assertEqual(ctrl.current_tick, 1)

    def test_memento_time_travel(self):
        """Проверка машины времени: шаг назад, вперед, восстановление тактов."""
        arch = ToroidalGridArchitecture(rows=6, cols=4, q_required=4, total_initial_requests=4)
        ctrl = SimulationController(arch)

        for _ in range(10):
            ctrl.step_forward()

        tick_10 = arch.current_tick
        self.assertEqual(tick_10, 10)

        # Шаг назад
        ctrl.step_backward()
        self.assertEqual(arch.current_tick, 9)

        # Шаг назад
        ctrl.step_backward()
        self.assertEqual(arch.current_tick, 8)

        # Шаг вперед
        ctrl.step_forward()
        self.assertEqual(arch.current_tick, 9)

    def test_simulation_controller(self):
        """Проверка методов и событий контроллера."""
        arch = ToroidalGridArchitecture(rows=6, cols=4, q_required=4, total_initial_requests=2)
        ctrl = SimulationController(arch, speed_ms=200)

        events_received = []
        ctrl.subscribe("state_change", lambda s: events_received.append(("state", s)))
        ctrl.subscribe("tick", lambda t: events_received.append(("tick", t)))

        ctrl.play()
        self.assertEqual(ctrl.state, PlayState.PLAYING)

        ctrl.pause()
        self.assertEqual(ctrl.state, PlayState.PAUSED)

        ctrl.step_forward()
        self.assertTrue(any(e[0] == "tick" for e in events_received))

        ctrl.fast_forward()
        self.assertEqual(ctrl.state, PlayState.FINISHED)
        self.assertTrue(arch.is_finished())

        ctrl.reset()
        self.assertEqual(ctrl.state, PlayState.STOPPED)
        self.assertEqual(arch.current_tick, 0)

    def test_funnel8_architecture_fault_tolerance(self):
        """
        Проверка Funnel8Architecture: 6 заявок при сбое на слое 1.
        Благодаря резервным узлам (3 и 7) все 6 заявок успешно завершают обслуживание (0 отказов).
        """
        arch = Funnel8Architecture(q_required=4, total_initial_requests=6)
        arch.toggle_neuron_fault(1, 0)
        arch.fast_forward_to_end()
        
        self.assertEqual(arch.rejected_count, 0)
        self.assertEqual(arch.completed_count, 6)
        self.assertEqual(len(arch.all_requests), 6)

    def test_chordal_funnel8_architecture_fault_tolerance(self):
        """
        Проверка ChordalFunnel8Architecture: 6 заявок при сбое нейрона [1, 0].
        Хордовые и смежные связи обеспечивают 100% прохождение всех 6 заявок.
        """
        arch = ChordalFunnel8Architecture(q_required=4, total_initial_requests=6)
        arch.toggle_neuron_fault(1, 0)
        arch.fast_forward_to_end()

        self.assertEqual(arch.rejected_count, 0)
        self.assertEqual(arch.completed_count, 6)
        self.assertEqual(len(arch.all_requests), 6)

    def test_backwards_compatibility_simulation_engine(self):
        """Проверка, что класс SimulationEngine доступен и работает как наследник."""
        engine = SimulationEngine(rows=6, cols=4, q_required=4, total_initial_requests=4)
        self.assertIsInstance(engine, BaseArchitecture)
        engine.step_forward()
        self.assertEqual(engine.current_tick, 1)

    def test_gui_headless_switching(self):
        """
        Проверка GUI в headless-режиме:
        - Инициализация главного окна.
        - Переключение выпадающего списка QComboBox между всеми 4 топологиями:
          тороид, ромб, Star-8 (4 входа), Star-8 (6 входов).
        - Выполнение шагов симуляции и перерисовка канваса без ошибок.
        """
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from unittest.mock import patch
        from PySide6.QtWidgets import QApplication
        from gui import MainWindow

        app = QApplication.instance()
        if not app:
            app = QApplication(sys.argv)

        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        recorder_patch = patch(
            "gui.AnalyticsRecorder",
            side_effect=lambda *_args, **kwargs: AnalyticsRecorder(Path(tmp.name) / "analytics.sqlite", **kwargs),
        )
        recorder_patch.start()
        self.addCleanup(recorder_patch.stop)
        win = MainWindow()
        self.addCleanup(win.close)
        self.assertIsNotNone(win)
        self.assertEqual(win.combo_topo.count(), 9)

        # 1. Переключение на Пирамиду
        win.combo_topo.setCurrentIndex(1)
        self.assertEqual(win.ctrl.architecture.get_topology_info()["type"], "pyramidal")
        self.assertFalse(win.ctrl.architecture.return_to_origin)
        self.assertFalse(win.combo_mode.isEnabled())
        self.assertEqual(win.spin_q.maximum(), 5)
        win.ctrl.step_forward()

        # 2. Переключение на Ромб
        win.combo_topo.setCurrentIndex(2)
        self.assertEqual(win.ctrl.architecture.get_topology_info()["type"], "rhomboid")
        self.assertFalse(win.ctrl.architecture.return_to_origin)
        win.ctrl.step_forward()

        # 3. Переключение на Star-8 (4 входа)
        win.combo_topo.setCurrentIndex(3)
        info4 = win.ctrl.architecture.get_topology_info()
        self.assertEqual(info4["type"], "star8")
        self.assertEqual(info4["num_inputs"], 4)
        self.assertEqual(info4["ray_depth"], 4)
        win.ctrl.step_forward()

        # 4. Переключение на Star-8 (6 входов)
        win.combo_topo.setCurrentIndex(4)
        info6 = win.ctrl.architecture.get_topology_info()
        self.assertEqual(info6["type"], "star8")
        self.assertEqual(info6["num_inputs"], 6)
        self.assertEqual(info6["ray_depth"], 4)
        win.ctrl.step_forward()

        # 5. Переключение на Соту (Honeycomb)
        win.combo_topo.setCurrentIndex(5)
        info_honey = win.ctrl.architecture.get_topology_info()
        self.assertEqual(info_honey["type"], "honeycomb")
        win.ctrl.step_forward()

        # 6. Переключение на Симметричную звезду C8 (Sym-Star8)
        win.combo_topo.setCurrentIndex(6)
        info_sym = win.ctrl.architecture.get_topology_info()
        self.assertEqual(info_sym["type"], "sym_star8")
        win.ctrl.step_forward()

        # 7. Переключение на Funnel-8
        win.combo_topo.setCurrentIndex(7)
        info_f8 = win.ctrl.architecture.get_topology_info()
        self.assertEqual(info_f8["type"], "funnel8")
        win.ctrl.step_forward()

        # 8. Переключение на Chordal-Funnel-8
        win.combo_topo.setCurrentIndex(8)
        info_cf8 = win.ctrl.architecture.get_topology_info()
        self.assertEqual(info_cf8["type"], "chordal_funnel8")
        win.ctrl.step_forward()

        # 9. Возврат на Тороид 6x6
        win.combo_topo.setCurrentIndex(0)
        self.assertEqual(win.combo_topo.itemText(0), "Тороидальная матрица 6x6")
        self.assertEqual(win.ctrl.architecture.get_topology_info()["type"], "toroidal_grid")
        self.assertTrue(win.combo_mode.isEnabled())
        self.assertEqual(win.ctrl.architecture.cols, 6)
        win.ctrl.step_forward()
        self.assertFalse(hasattr(win, "combo_arrival_mode"))
        win.chk_random_q.setChecked(True)
        self.assertTrue(win.ctrl.architecture.random_q_enabled)
        win.canvas.buttons[(0, 0)].click()
        self.assertFalse(win.ctrl.architecture.get_neuron((0, 0)).input_stream_enabled)
        self.assertIn("отключён", win.canvas.buttons[(0, 0)].toolTip())
        self.assertEqual(win.analytics_panel.experiments_table.columnCount(), 8)
        self.assertEqual(
            win.analytics_panel.experiments_table.item(0, 3).text(),
            "[1,0,0,0,0,0]",
        )

    def test_gui_returns_from_large_analytics_archive_during_simulation(self):
        """Таблица архива не должна блокировать переход при идущей симуляции."""
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "analytics.sqlite"
            with AnalyticsRecorder(db_path) as recorder:
                recorder.db.executemany(
                    "INSERT INTO runs (run_id, created_at, architecture, topology_json) VALUES (?, '2026', 'torus', '{}')",
                    ((run_id,) for run_id in range(1, 401)),
                )
                recorder.db.executemany(
                    "INSERT INTO experiments (id, architecture_type, r_width, number_of_disconnected_input_streams) "
                    "VALUES (?, 'torus', '[6,6,6,6,6,6]', '[0,0,0,0,0,0]')",
                    ((run_id,) for run_id in range(1, 401)),
                )
                recorder.db.commit()

            script = r'''
import sys
import traceback
from pathlib import Path
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QTabWidget
import gui

db_path = Path(sys.argv[1])
recorder_type = gui.AnalyticsRecorder
gui.AnalyticsRecorder = lambda *args, **kwargs: recorder_type(db_path, **kwargs)
app = QApplication([])
win = gui.MainWindow()
win.show()
outer = next(tab for tab in win.findChildren(QTabWidget) if tab.indexOf(win.analytics_panel) >= 0)

def start():
    try:
        outer.setCurrentWidget(win.analytics_panel)
        win.analytics_panel.tabs.setCurrentWidget(win.analytics_panel.archive_table)
        win.ctrl.set_speed(50)
        win.ctrl.play()
        win.ctrl.step_forward()
        QTimer.singleShot(80, show_experiments)
        QTimer.singleShot(180, lambda: outer.setCurrentIndex(0))
        QTimer.singleShot(450, finish)
    except Exception:
        traceback.print_exc()
        app.exit(2)

def show_experiments():
    try:
        win.analytics_panel.tabs.setCurrentWidget(win.analytics_panel.experiments_table)
        win.ctrl.step_forward()
    except Exception:
        traceback.print_exc()
        app.exit(2)

def finish():
    try:
        assert outer.currentIndex() == 0
        assert win.ctrl.current_tick > 0
        assert win.analytics_panel.archive_table.rowCount() == 401
        assert int(win.analytics_panel.archive_table.item(0, 3).text()) == win.arch.total_generated
        assert win.analytics_panel.experiments_table.rowCount() == 401
        assert int(win.analytics_panel.experiments_table.item(0, 4).text()) == win.arch.completed_count
        assert int(win.analytics_panel.experiments_table.item(0, 5).text()) == win.arch.rejected_count
    except Exception:
        traceback.print_exc()
        app.exit(3)
        return
    win.close()
    app.quit()

QTimer.singleShot(0, start)
sys.exit(app.exec())
'''
            environment = os.environ.copy()
            environment["QT_QPA_PLATFORM"] = "offscreen"
            result = subprocess.run(
                [sys.executable, "-X", "faulthandler", "-c", script, str(db_path)],
                cwd=Path(__file__).resolve().parent,
                env=environment,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_analytics_recorder_persists_detailed_state(self):
        """SQLite stores run metadata, snapshots, events and every neuron state."""
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "analytics.sqlite"
            arch = ToroidalGridArchitecture(rows=3, cols=3, q_required=2, total_initial_requests=2)
            ctrl = SimulationController(arch)
            with AnalyticsRecorder(db_path) as recorder:
                run_id = recorder.start_run(arch)
                ctrl.step_forward()
                recorder.record_snapshot(arch)
                ctrl.toggle_fault(1, 0)
                recorder.record_snapshot(arch)

                summary = recorder.get_run_summary(run_id)
                self.assertEqual(summary["run_id"], run_id)
                self.assertGreaterEqual(summary["ticks"], 2)
                self.assertEqual(summary["neurons"], 9)
                self.assertGreaterEqual(summary["events"], 1)
                self.assertTrue(recorder.get_event_counts(run_id))
                self.assertEqual(len(recorder.get_neuron_heatmap(run_id)), 9)
                exported = recorder.export_csv(Path(tmp) / "csv", run_id)
                self.assertEqual(len(exported), 8)

            db = sqlite3.connect(db_path)
            try:
                self.assertGreater(db.execute("SELECT COUNT(*) FROM neuron_states").fetchone()[0], 0)
                self.assertGreater(db.execute("SELECT COUNT(*) FROM topology_edges").fetchone()[0], 0)
                self.assertGreater(db.execute("SELECT COUNT(*) FROM actions").fetchone()[0], 0)
            finally:
                db.close()

    def test_analytics_branch_keeps_history_indices(self):
        """Rewinding and changing a run leaves branch snapshots queryable."""
        with TemporaryDirectory() as tmp:
            arch = ToroidalGridArchitecture(rows=3, cols=3, q_required=2, total_initial_requests=3)
            ctrl = SimulationController(arch)
            with AnalyticsRecorder(Path(tmp) / "analytics.sqlite") as recorder:
                run_id = recorder.start_run(arch)
                for _ in range(4):
                    ctrl.step_forward()
                    recorder.record_snapshot(arch)
                ctrl.go_to_tick(2)
                recorder.record_snapshot(arch)
                ctrl.toggle_fault(1, 0)
                recorder.record_snapshot(arch)
                indices = [row["history_index"] for row in recorder.get_tick_metrics(run_id)]
                self.assertIn(2, indices)
                self.assertGreaterEqual(len(indices), 4)

    def test_scheduled_random_faults_apply_during_execution(self):
        """Scheduled mode keeps a plan in history and applies it on a future tick."""
        arch = ToroidalGridArchitecture(rows=3, cols=3, q_required=2, total_initial_requests=1)
        ctrl = SimulationController(arch)
        plan = ctrl.schedule_random_faults(count=2, probability=1.0, seed=7)
        self.assertEqual(sum(len(addresses) for addresses in plan.values()), 2)
        self.assertTrue(all(tick > arch.current_tick for tick in plan))
        self.assertTrue(arch.history[arch.current_history_index].scheduled_faults)

        for _ in range(max(plan) + 1):
            ctrl.step_forward()
        self.assertFalse(arch.scheduled_faults)
        self.assertTrue(any(entry["type"] == "FAULT" for entry in arch.logs))

    def test_analytics_request_duration_and_fault_metrics(self):
        """Final request metrics expose duration and completion through a fault."""
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "analytics.sqlite"
            arch = ToroidalGridArchitecture(rows=3, cols=3, q_required=2, total_initial_requests=1)
            ctrl = SimulationController(arch)
            with AnalyticsRecorder(path) as recorder:
                recorder.start_run(arch)
                ctrl.step_forward()
                recorder.record_snapshot(arch)
                ctrl.toggle_fault(1, 0)
                recorder.record_snapshot(arch)
                ctrl.fast_forward()
                recorder.record_snapshot(arch)
                metrics = recorder.db.execute(
                    "SELECT duration_ticks, path_length, waiting_ticks FROM request_metrics WHERE run_id=?",
                    (recorder.run_id,),
                ).fetchall()
                self.assertTrue(metrics)
                self.assertIsNotNone(metrics[-1][0])
                self.assertGreaterEqual(metrics[-1][1], 1)


    def test_neuron_invulnerability_during_request_processing(self):
        """
        Проверка принципа неуязвимости ОИН:
        Нейрон в процессе обработки заявки (BUSY) не может выйти из строя немедленно.
        Сбой переходит в отложенный режим (pending_fault) и вступает в силу строго
        после того, как заявка завершит обслуживание или уйдёт из системы по отказу.
        """
        arch = ToroidalGridArchitecture(rows=6, cols=6, q_required=4, total_initial_requests=1)
        ctrl = SimulationController(arch)

        # Заявка занимает рабочий узел на следующем слое.
        ctrl.step_forward()
        ctrl.step_forward()
        n10 = arch.get_neuron((1, 0))
        self.assertEqual(n10.state, NeuronState.BUSY)
        self.assertIsNotNone(n10.current_request)
        req = arch.all_requests[0]
        self.assertEqual(req.status, RequestStatus.IN_PROGRESS)

        # Инжектируем неисправность в занятый рабочий узел.
        is_active = arch.toggle_neuron_fault(1, 0)
        self.assertTrue(is_active)
        # Узел НЕ сбрасывает заявку и НЕ становится FAULTY немедленно!
        self.assertEqual(n10.state, NeuronState.BUSY)
        self.assertTrue(n10.pending_fault)
        self.assertTrue(n10.is_operational)
        self.assertEqual(req.status, RequestStatus.IN_PROGRESS)
        self.assertEqual(arch.rejected_count, 0)

        # Завершаем симуляцию
        ctrl.fast_forward()
        self.assertEqual(req.status, RequestStatus.COMPLETED)
        self.assertEqual(arch.completed_count, 1)
        self.assertEqual(arch.rejected_count, 0)

        self.assertEqual(n10.state, NeuronState.FAULTY)
        self.assertFalse(n10.is_operational)
        self.assertFalse(n10.pending_fault)
        self.assertFalse(n10.can_accept())

    def test_neuron_invulnerability_cancellation(self):
        """Проверка отмены отложенного сбоя при повторном клике по занятому узлу."""
        arch = ToroidalGridArchitecture(rows=6, cols=6, q_required=4, total_initial_requests=1)
        ctrl = SimulationController(arch)

        ctrl.step_forward()
        ctrl.step_forward()
        n10 = arch.get_neuron((1, 0))
        self.assertEqual(n10.state, NeuronState.BUSY)

        # Клик 1: планирование сбоя
        arch.toggle_neuron_fault(1, 0)
        self.assertTrue(n10.pending_fault)

        # Клик 2: отмена отложенного сбоя
        arch.toggle_neuron_fault(1, 0)
        self.assertFalse(n10.pending_fault)
        self.assertEqual(n10.state, NeuronState.BUSY)

        ctrl.fast_forward()
        # По завершении узел свободен и исправен
        self.assertEqual(n10.state, NeuronState.FREE)
        self.assertTrue(n10.is_operational)

    def test_neuron_invulnerability_on_rejected_request(self):
        """Проверка перехода в сбой после ухода заявки из системы по отказу."""
        arch = ToroidalGridArchitecture(rows=6, cols=6, q_required=4, total_initial_requests=1)
        # Блокируем следующий слой, оставляя рабочий узел слоя 1 исправным.
        for c in range(6):
            arch.toggle_neuron_fault(2, c)

        ctrl = SimulationController(arch)
        ctrl.step_forward()
        ctrl.step_forward()
        n10 = arch.get_neuron((1, 0))
        self.assertEqual(n10.state, NeuronState.BUSY)

        arch.toggle_neuron_fault(1, 0)
        self.assertTrue(n10.pending_fault)

        # Следующий шаг: тупик на слое 2, заявка сбрасывается.
        ctrl.step_forward()
        req = arch.all_requests[0]
        self.assertEqual(req.status, RequestStatus.REJECTED)

        self.assertEqual(n10.state, NeuronState.FAULTY)
        self.assertFalse(n10.is_operational)
        self.assertFalse(n10.pending_fault)

    def test_random_fault_preserves_busy_request_and_records_event(self):
        """Случайный сбой занятого ОИН откладывается и попадает в текущий снимок."""
        arch = ToroidalGridArchitecture(rows=2, cols=1, q_required=2, total_initial_requests=1)
        ctrl = SimulationController(arch)
        ctrl.step_forward()
        ctrl.step_forward()

        changed = arch.randomize_faults(count=1, probability=1.0, seed=0)
        n10 = arch.get_neuron((1, 0))
        self.assertIn((1, 0), changed)
        self.assertEqual(n10.state, NeuronState.BUSY)
        self.assertTrue(n10.pending_fault)
        self.assertTrue(any(log["type"] == "FAULT" for log in arch.history[-1].new_logs))

        ctrl.fast_forward()
        self.assertEqual(arch.completed_count, 1)
        self.assertEqual(n10.state, NeuronState.FAULTY)
        self.assertFalse(n10.is_operational)

    def test_random_fault_truncates_future_history(self):
        """Случайный отказ после перемотки создаёт новую ветку истории."""
        arch = ToroidalGridArchitecture(rows=6, cols=6, q_required=4, total_initial_requests=2)
        arch.step_forward()
        arch.step_forward()
        arch.step_backward()
        self.assertEqual(len(arch.history), 3)

        arch.randomize_faults(count=1, probability=1.0, seed=0)
        self.assertEqual(len(arch.history), 2)
        self.assertEqual(arch.current_history_index, 1)

    def test_random_fault_zero_probability_is_noop(self):
        """Нулевая вероятность не меняет состояние и не обрезает историю."""
        arch = ToroidalGridArchitecture(rows=6, cols=6, q_required=4, total_initial_requests=2)
        arch.step_forward()
        arch.step_forward()
        arch.step_backward()
        before_len = len(arch.history)

        self.assertEqual(arch.randomize_faults(count=1, probability=0.0, seed=0), [])
        self.assertEqual(len(arch.history), before_len)
        self.assertEqual(arch.current_history_index, 1)

    def test_generation_ticks_custom(self):
        """Проверка генерации заявок строго на заданных тактах симуляции (замечание руководителя Югова А.А.)."""
        arch = ToroidalGridArchitecture(rows=6, cols=4, q_required=3, total_initial_requests=3, generation_ticks=[2, 5, 8])
        ctrl = SimulationController(arch)

        # Такт 1: не в generation_ticks -> заявок нет
        ctrl.step_forward()
        self.assertEqual(len(arch.all_requests), 0)

        # Такт 2: в generation_ticks -> Заявка #1 сгенерирована
        ctrl.step_forward()
        self.assertEqual(len(arch.all_requests), 1)
        self.assertEqual(arch.all_requests[0].id, 1)

        # Такт 3, 4: нет новых заявок
        ctrl.step_forward()
        self.assertEqual(len(arch.all_requests), 1)
        ctrl.step_forward()
        self.assertEqual(len(arch.all_requests), 1)

        # Такт 5: Заявка #2 сгенерирована
        ctrl.step_forward()
        self.assertEqual(len(arch.all_requests), 2)
        self.assertEqual(arch.all_requests[1].id, 2)

    def test_routing_mode_downward_without_return_torus(self):
        """
        Проверка режима переключения алгоритма: 'идти вниз при смещении' (без возврата в исходный столбец).
        При сбое нейрона заявка смещается в соседний столбец и продолжает двигаться вертикально вниз по новому столбцу.
        """
        # С возвратом (return_to_origin = True)
        arch_ret = ToroidalGridArchitecture(rows=6, cols=4, q_required=4, total_initial_requests=1, return_to_origin=True)
        arch_ret.toggle_neuron_fault(1, 0)
        ctrl_ret = SimulationController(arch_ret)
        ctrl_ret.step_forward()  # (0, 0)
        ctrl_ret.step_forward()  # Сбой (1, 0) -> уходит в (1, 3)
        self.assertEqual(arch_ret.all_requests[0].path[-1], (1, 3))
        ctrl_ret.step_forward()  # Режим с возвратом -> возвращается в (2, 0)
        self.assertEqual(arch_ret.all_requests[0].path[-1], (2, 0))

        # Без возврата (return_to_origin = False)
        arch_no_ret = ToroidalGridArchitecture(rows=6, cols=4, q_required=4, total_initial_requests=1, return_to_origin=False)
        arch_no_ret.toggle_neuron_fault(1, 0)
        ctrl_no_ret = SimulationController(arch_no_ret)
        ctrl_no_ret.step_forward()  # (0, 0)
        ctrl_no_ret.step_forward()  # Сбой (1, 0) -> уходит в (1, 3)
        self.assertEqual(arch_no_ret.all_requests[0].path[-1], (1, 3))
        ctrl_no_ret.step_forward()  # Режим БЕЗ возврата -> идет прямо вниз в новом столбце (2, 3)!
        self.assertEqual(arch_no_ret.all_requests[0].path[-1], (2, 3))

    def test_pyramidal_architecture_and_modes(self):
        """
        Проверка класса пирамидальной архитектуры (W=[4, 5, 6, 7, 8]):
        - Проверка топологии и количества узлов: 4+5+6+7+8 = 30 узлов.
        - Проверка построения конвейера заявок.
        - Проверка вертикального положения при движении по слоям.
        """
        pyramid = PyramidalArchitecture(q_required=4, total_initial_requests=1, return_to_origin=True)
        self.assertEqual(len(pyramid.all_neurons()), 30)
        info = pyramid.get_topology_info()
        self.assertEqual(info["type"], "pyramidal")
        self.assertEqual(len(info["nodes"]), 30)

        # Конвейер заявки в нормальном режиме
        ctrl = SimulationController(pyramid)
        ctrl.step_forward()  # Слой 0: (0, 0)
        req = pyramid.all_requests[0]
        self.assertEqual(req.path[-1], (0, 0))
        ctrl.step_forward()  # Слой 1: (1, 0)
        self.assertEqual(req.path[-1], (1, 1))
        ctrl.step_forward()  # Слой 2: (2, 0)
        self.assertEqual(req.path[-1], (2, 1))
        ctrl.step_forward()  # Слой 3: (3, 0)
        self.assertEqual(req.path[-1], (3, 2))
        self.assertTrue(req.is_pipeline_built())

        # Режим без возврата в пирамиде
        pyramid_no_ret = PyramidalArchitecture(q_required=4, total_initial_requests=1, return_to_origin=False)
        pyramid_no_ret.toggle_neuron_fault(1, 1)
        ctrl2 = SimulationController(pyramid_no_ret)
        ctrl2.step_forward()  # (0, 0)
        ctrl2.step_forward()  # Неисправность под входом -> соседний узел.
        c_layer1 = pyramid_no_ret.all_requests[0].path[-1][1]
        self.assertNotEqual(c_layer1, 1)
        ctrl2.step_forward()  # Слой 2: идет прямо вниз по проекции текущего смещения
        c_layer2 = pyramid_no_ret.all_requests[0].path[-1][1]
        positions = {tuple(node["address"]): node["x"] for node in pyramid_no_ret.get_topology_info()["nodes"]}
        self.assertAlmostEqual(positions[(1, c_layer1)], positions[(2, c_layer2)])

    def test_rhomboid_architecture_modes(self):
        """Ромб сохраняет вертикальное движение независимо от старого параметра."""
        rhombus_ret = RhomboidArchitecture(q_required=4, total_initial_requests=1, return_to_origin=True)
        self.assertFalse(rhombus_ret.return_to_origin)
        rhombus_ret.set_return_to_origin(True)
        self.assertFalse(rhombus_ret.return_to_origin)

        # Прогон симуляции ромба в режиме без возврата
        ctrl = SimulationController(rhombus_ret)
        ctrl.fast_forward()
        self.assertEqual(rhombus_ret.completed_count, 1)



if __name__ == "__main__":
    unittest.main()
