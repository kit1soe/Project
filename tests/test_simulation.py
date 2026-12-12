"""Проверки симуляции, истории, SQLite, пакетного режима и интерфейса."""

import os
import json
import random
import sqlite3
import subprocess
import sys
import unittest
from contextlib import closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from models import (
    ArrivalMode, Matrix16Architecture, NeuronState, PlayState, PyramidalArchitecture,
    Request, RequestStatus, RhomboidArchitecture, ToroidalGridArchitecture,
)
from controller import SimulationController
from analytics_db import AnalyticsRecorder, SCHEMA
from batch_experiments import _svg_plot, run_batch, run_single


@contextmanager
def gui_window(db_path=None):
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from gui import MainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    with TemporaryDirectory() as tmp:
        path = db_path or Path(tmp) / "analytics.sqlite"
        with patch("gui.AnalyticsRecorder", side_effect=lambda *_args: AnalyticsRecorder(path)):
            window = MainWindow()
        try:
            yield window
        finally:
            window.close()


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

    def test_layered_narrow_layers_have_only_distinct_targets(self):
        for architecture_type in (PyramidalArchitecture, RhomboidArchitecture):
            with self.subTest(architecture=architecture_type.__name__):
                arch = architecture_type(widths=[4, 2, 1], q_required=2, connection_count=4, total_initial_requests=1)
                for row, expected in ((0, 2), (1, 1)):
                    node = arch.get_neuron((row, 0))
                    targets = arch.get_candidate_neighbors(node, Request(1))
                    self.assertEqual(len({target.address for target, _ in targets}), expected)
                self.assertTrue(arch.toggle_neuron_fault(2, 0))
                arch.fast_forward_to_end()
                self.assertEqual(arch.rejected_count, 1)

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

    def test_poisson_arrival_mode_generates_requested_count(self):
        """Перегрузка на входах учитывается как отказ без привязки к нейрону."""
        from experiment_archive import load_experiments, port_counts

        arch = Matrix16Architecture(q_required=4, total_initial_requests=12)
        arch.set_arrival_process(ArrivalMode.POISSON, rate=3, seed=1)
        self.assertEqual(arch.get_arrival_config()["mode"], "poisson")
        arch.fast_forward_to_end()
        self.assertEqual((arch.total_generated, arch.completed_count, arch.rejected_count), (12, 8, 4))
        self.assertTrue(arch.is_finished())
        self.assertEqual([r.id for r in arch.all_requests], list(range(1, 13)))
        refused = [r for r in arch.all_requests if r.status == RequestStatus.REJECTED]
        self.assertTrue(all(r.input_neuron_index is None and not r.path for r in refused))
        with TemporaryDirectory() as tmp, AnalyticsRecorder(Path(tmp) / "check.sqlite") as recorder:
            recorder.start_run(arch)
            run = load_experiments(recorder.db)[0]
            inputs, _ = port_counts(recorder.db, run)
            self.assertEqual(inputs[-1], ("Без входа", 4, 0, 4))
            self.assertEqual(sum(received for _, received, _, _ in inputs), 12)

    def test_explicit_arrivals_are_counted_with_all_inputs_disabled(self):
        arch = RhomboidArchitecture(widths=[2, 3, 2], total_initial_requests=2, generation_ticks=[2, 4])
        for col in range(2):
            arch.toggle_neuron_fault(0, col)
        arch.fast_forward_to_end()
        self.assertEqual([r.created_at_tick for r in arch.all_requests], [2, 4])
        self.assertEqual((arch.total_generated, arch.rejected_count), (2, 2))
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
                topologies=["matrix16"],
                seed=11,
                max_ticks=500,
            )
            self.assertEqual(len(rows), 2)
            self.assertTrue(csv_path.exists())
            self.assertTrue(html_path.exists())
            self.assertTrue(all("rejection_probability" in row for row in rows))
            self.assertTrue(all(int(row["generated"]) == 4 for row in rows))
        single = run_single("matrix16", 2, 1, arrival_mode="deterministic")
        self.assertEqual(single.mean_duration_ticks, 22)
        base = {"topology": "matrix16", "failure_count": 1}
        repeats = [{**base, "rejection_probability": rate} for rate in (0.25, 0.75)]
        unfinished = {**base, "rejection_probability": 0.0, "timed_out": True}
        expected = _svg_plot([{**base, "rejection_probability": 0.5}], title="Проверка")
        self.assertEqual(_svg_plot(repeats + [unfinished], title="Проверка"), expected)

    def test_curator_experiment_summary_and_log(self):
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "analytics.sqlite"
            arch = PyramidalArchitecture(widths=[3, 3, 3], q_required=2, total_initial_requests=3)
            arch.toggle_neuron_fault(0, 1)
            arch.toggle_neuron_fault(1, 0)
            with AnalyticsRecorder(db_path) as recorder:
                run_id = recorder.start_run(arch)
                while not arch.is_finished():
                    arch.step_forward()
                    recorder.record_snapshot(arch)
                row = recorder.db.execute("SELECT * FROM experiments WHERE id=?", (run_id,)).fetchone()
                self.assertEqual(row["architecture_type"], "pyramidal")
                self.assertEqual(json.loads(row["r_width"]), [3, 3, 3])
                self.assertEqual(json.loads(row["number_of_disconnected_input_streams"]), [0, 1, 0])
                self.assertEqual(row["number_of_application_completed"], arch.completed_count)
                self.assertEqual(row["number_of_application_dropped"], arch.rejected_count)
                self.assertEqual(row["number_of_malfunctioning_neurons"], 1)
                log_path = db_path.parent / row["name_file_log"]
                self.assertTrue(log_path.is_file())
                self.assertIn("INPUT", log_path.read_text(encoding="utf-8-sig"))
            with AnalyticsRecorder(db_path.with_name("demo.sqlite")) as demo:
                demo.start_run(arch)
                self.assertNotEqual(demo.list_experiments()[0]["name_file_log"], row["name_file_log"])

            # Старые архивы получают сводку из уже сохранённого снимка.
            with closing(sqlite3.connect(db_path)) as db:
                db.execute("DROP TABLE experiments")
                db.commit()
            with AnalyticsRecorder(db_path) as recorder:
                row = recorder.db.execute("SELECT * FROM experiments WHERE id=?", (run_id,)).fetchone()
                self.assertEqual(json.loads(row["r_width"]), [3, 3, 3])
                self.assertEqual(json.loads(row["number_of_disconnected_input_streams"]), [0, 1, 0])
                self.assertEqual(row["number_of_malfunctioning_neurons"], 1)

    def test_existing_analytics_database_gains_input_and_q_columns(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.sqlite"
            legacy_schema = SCHEMA.replace("    status_code TEXT,\n", "", 1)
            for line in (
                "    random_q_enabled INTEGER DEFAULT 0,\n",
                "    random_q_min INTEGER,\n",
                "    random_q_max INTEGER,\n",
                "    random_q_seed INTEGER,\n",
                "    generation_start_tick INTEGER DEFAULT 1,\n",
                "    generation_period INTEGER DEFAULT 2,\n",
                "    input_stream_enabled INTEGER DEFAULT 1,\n",
            ):
                legacy_schema = legacy_schema.replace(line, "")
            with closing(sqlite3.connect(path)) as db:
                db.executescript(legacy_schema)
                db.executemany(
                    "INSERT INTO runs (run_id, created_at, architecture, topology_json, generation_ticks_json, arrival_mode) "
                    "VALUES (?, '2026', 'torus', '{}', ?, ?)",
                    ((42, None, "deterministic"), (43, "[2,5,8]", "deterministic"), (44, None, "poisson")),
                )
                db.execute(
                    "INSERT INTO requests(run_id,history_index,request_id,status) VALUES (42,0,1,'Отказ')"
                )
                db.commit()
            with AnalyticsRecorder(path) as recorder:
                run_columns = {row[1] for row in recorder.db.execute("PRAGMA table_info(runs)")}
                neuron_columns = {row[1] for row in recorder.db.execute("PRAGMA table_info(neuron_states)")}
                self.assertIn("random_q_seed", run_columns)
                self.assertIn("generation_start_tick", run_columns)
                self.assertIn("generation_period", run_columns)
                self.assertIn("input_stream_enabled", neuron_columns)
                self.assertEqual(recorder.db.execute("SELECT status_code FROM requests").fetchone()[0], "REJECTED")
                summary = recorder.get_run_summary(42)
                self.assertEqual((summary["generation_start_tick"], summary["generation_period"]), (1, 2))
                for run_id in (43, 44):
                    summary = recorder.get_run_summary(run_id)
                    self.assertIsNone(summary["generation_start_tick"])
                    self.assertIsNone(summary["generation_period"])

    def test_gui_headless_switching(self):
        """Переключение топологий и смена формы не создают пустых прогонов."""
        with gui_window() as win:
            self.assertIsNotNone(win)
            self.assertEqual(win.combo_topo.count(), 3)
            for key, model in (("matrix16", Matrix16Architecture), ("pyramid", PyramidalArchitecture),
                               ("rhombus", RhomboidArchitecture)):
                win.combo_topo.setCurrentIndex(win.combo_topo.findData(key))
                self.assertIs(type(win.arch), model)
                self.assertEqual(win.arch.rows, 16)
                self.assertTrue(win.arch.random_q_enabled)
                self.assertEqual(win.arch.random_q_max, 16)
                role = "Выход" if key == "matrix16" else "Узел"
                for col, last in enumerate(win.arch.neurons[-1]):
                    label = win.canvas.buttons[last.address].text().splitlines()
                    self.assertEqual(last.is_output, key == "matrix16")
                    self.assertEqual(label[:2], [f"{role} №{col + 1}", f"[15, {col}]"])
            from editors import ShapeSettings
            with patch("gui.edit_shape", return_value=ShapeSettings(21, 10, 2, max_width=15, mirrored=True)):
                win._edit_shape()
            self.assertEqual(win.arch.rows, 21)
            self.assertEqual(win.arch.widths[:4], [10, 12, 14, 15])
            self.assertEqual(win.arch.widths, win.arch.widths[::-1])
            self.assertIn("Узел №10\n[20, 9]", win.canvas.buttons[20, 9].text())
            with patch("gui.edit_shape", return_value=ShapeSettings(6, 6, mirrored=True)):
                win._edit_shape()
            self.assertEqual(win.arch.widths, [6, 7, 8, 8, 7, 6])
            self.assertEqual(win.analytics.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)
            win.btn_end.click()
            self.assertGreater(win.arch.completed_count, 0)
            self.assertEqual(win.analytics.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 1)
            final_tick = win.arch.current_tick
            with patch("gui.edit_shape", return_value=ShapeSettings(6, 6, shrink_start=4, mirrored=True)):
                win._edit_shape()
            self.assertEqual(win.arch.current_tick, final_tick)
            win.analytics_panel.refresh()
            rhombus = win.analytics_panel.tree.topLevelItem(0).child(2)
            self.assertEqual(rhombus.child(0).text(0), "6 слоёв")

    def test_short_profiles_expand_within_configured_width(self):
        from topologies import shaped_widths

        self.assertEqual(shaped_widths("pyramid", 6, 6, 2, max_width=13), [6, 8, 10, 12, 13, 13])
        self.assertEqual(shaped_widths("pyramid", 6, 6, 2, max_width=13, mirrored=True), [6, 8, 10, 10, 8, 6])
        self.assertEqual(shaped_widths("rhombus", 6, 6, 2, 1, 5, max_width=13), [6, 8, 8, 8, 7, 6])
        arch = RhomboidArchitecture(widths=shaped_widths("rhombus", 2, 2, 1), total_initial_requests=1)
        arch.fast_forward_to_end()
        self.assertEqual(arch.completed_count, 1)
        self.assertEqual(arch.all_requests[0].output_neuron, (1, 0))
        one_use = PyramidalArchitecture(widths=[2, 1, 1], q_required=1, total_initial_requests=2, single_use=True)
        one_use.fast_forward_to_end(max_ticks=100)
        self.assertTrue(one_use.is_finished())
        self.assertEqual((one_use.completed_count, one_use.rejected_count), (1, 1))

    def test_gui_advances_by_selected_number_of_ticks(self):
        with gui_window() as win:
            win.spin_jump.setValue(5)
            win.btn_jump.click()
            self.assertEqual(win.ctrl.current_tick, 5)
            self.assertEqual(win.ctrl.state, PlayState.PAUSED)
            self.assertEqual(win.timeline_slider.value(), 5)
            self.assertIn("Такт: 5", win.lbl_tick.text())

            win.timeline_slider.setValue(1)
            win.spin_jump.setValue(2)
            win.btn_jump.click()
            self.assertEqual(win.ctrl.current_tick, 3)
            self.assertEqual(win.timeline_slider.value(), 3)
            self.assertEqual(win.timeline_slider.maximum(), 5)
            self.assertIn("Такт: 3", win.lbl_tick.text())

            win.spin_jump.setValue(200)  # Два поступления на вход с паузой после выпуска.
            win.btn_jump.click()
            self.assertTrue(win.arch.is_finished())
            self.assertEqual(win.ctrl.state, PlayState.FINISHED)
            self.assertEqual(win.timeline_slider.value(), win.arch.current_history_index)

    def test_gui_tick_display_and_speed_follow_controls(self):
        from PySide6.QtTest import QSignalSpy

        with gui_window() as win:
            win.btn_next.click()
            self.assertEqual(win.ctrl.current_tick, 1)
            self.assertIn("Такт: 1", win.lbl_tick.text())
            self.assertEqual(win.timeline_slider.value(), 1)

            win.spin_speed.setValue(250)
            win.btn_play.click()
            self.assertTrue(win.timer.isActive())
            self.assertEqual(win.timer.interval(), 250)
            win.spin_speed.setValue(150)
            self.assertEqual(win.timer.interval(), 150)
            timeout = QSignalSpy(win.timer.timeout)
            self.assertTrue(timeout.wait(2000))
            self.assertEqual(win.ctrl.current_tick, 2)
            self.assertIn("Такт: 2", win.lbl_tick.text())

            win.btn_play.click()
            self.assertFalse(win.timer.isActive())
            win.btn_reset.click()
            self.assertEqual(win.ctrl.current_tick, 0)
            self.assertEqual(win.timeline_slider.value(), 0)
            self.assertIn("Такт: 0", win.lbl_tick.text())

    def test_gui_repeats_each_input_and_only_reset_redraws_precision(self):
        with patch("models.random.SystemRandom.randrange", side_effect=[11, 22]), gui_window() as win:
            win.btn_next.click()
            first = [r.q_required for r in win.arch.all_requests]
            win.btn_prev.click()
            win.btn_next.click()
            self.assertEqual([r.q_required for r in win.arch.all_requests], first)
            win.btn_reset.click()
            self.assertEqual(win.arch.history[0].random_q_seed, 22)
            win.btn_next.click()
            self.assertNotEqual([r.q_required for r in win.arch.all_requests], first)
            request = win.arch.all_requests[0]
            tooltip = win.canvas.buttons[0, 0].toolTip()
            self.assertIn(f"q={request.q_required}, звено 1", tooltip)
            self.assertIn(f"Осталось {request.service_time - 1} из {request.service_time}", tooltip)
            self.assertEqual(win.kpi_total.text(), "8 / 16")
            win.btn_end.click()
            self.assertEqual(win.arch.completed_count, 16)
            for col in range(8):
                a, b = [r for r in win.arch.all_requests if r.origin_col == col]
                self.assertEqual(b.created_at_tick, a.completed_at_tick + 51)
            seeds = win.analytics.db.execute("SELECT random_q_seed FROM runs ORDER BY run_id")
            self.assertEqual([row[0] for row in seeds], [11, 22])

    def test_gui_configures_arrival_ticks_and_saves_them(self):
        with gui_window() as win:
            win.input_settings["matrix16"] = {"input_request_limits": [3] + [0] * 7}
            win.spin_n.setValue(3)
            win.spin_arrival_start.setValue(4)
            win.spin_arrival_period.setValue(3)
            win.arch.set_random_q(True, min_q=4, max_q=win.arch.rows, seed=7)
            win.btn_end.click()
            original = [(r.q_required, r.created_at_tick, r.completed_at_tick) for r in win.arch.all_requests]
            self.assertGreater(len({q for q, _, _ in original}), 1)
            self.assertTrue(all(4 <= q <= 16 for q, _, _ in original))
            self.assertEqual([tick for _, tick, _ in original],
                             [4, original[0][2] + 3, original[1][2] + 3])

            win.timeline_slider.setValue(4)
            win.btn_play.click()
            self.assertTrue(win.timer.isActive())
            win.spin_arrival_period.setValue(2)
            self.assertEqual(win.arch.current_tick, 4)
            self.assertEqual(win.arch.total_generated, 1)
            self.assertEqual(win.ctrl.state, PlayState.PLAYING)
            self.assertTrue(win.timer.isActive())
            win.btn_end.click()
            replayed = win.arch.all_requests
            self.assertEqual([r.q_required for r in replayed], [q for q, _, _ in original])
            self.assertEqual([r.created_at_tick for r in replayed],
                             [4, replayed[0].completed_at_tick + 2, replayed[1].completed_at_tick + 2])
            summary = win.analytics.get_run_summary()
            self.assertEqual(summary["generation_start_tick"], 4)
            self.assertEqual(summary["generation_period"], 2)
            snapshot = win.analytics.db.execute(
                "SELECT snapshot_json FROM ticks WHERE run_id=? AND history_index=4",
                (win.analytics.run_id,),
            ).fetchone()
            self.assertEqual(json.loads(snapshot[0])["generation_period"], 2)
            actions = win.analytics.db.execute(
                "SELECT COUNT(*) FROM actions WHERE run_id=? AND action_type='arrival_schedule'",
                (win.analytics.run_id,),
            ).fetchone()[0]
            self.assertGreaterEqual(actions, 3)

            win.btn_reset.click()
            self.assertEqual(win.arch.random_q_seed, 7)
            win.combo_topo.setCurrentIndex(1)
            self.assertEqual(win.arch.generation_start_tick, 4)
            self.assertEqual(win.arch.generation_period, 2)
            self.assertIsNone(win.analytics.run_id)
            win.btn_reset.click()
            self.assertEqual(win.spin_arrival_start.value(), 4)
            self.assertEqual(win.spin_arrival_period.value(), 2)

    def test_gui_fast_forward_reaches_late_first_arrival(self):
        with gui_window() as win:
            win.spin_n.setValue(1)
            win.spin_arrival_start.setValue(501)
            win.btn_end.click()
            self.assertTrue(win.arch.is_finished())
            self.assertEqual(win.arch.all_requests[0].created_at_tick, 501)
            self.assertEqual(win.arch.completed_count, 1)

    def test_gui_returns_from_large_analytics_archive_during_simulation(self):
        """Таблица архива не должна блокировать переход при идущей симуляции."""
        with TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "analytics.sqlite"
            with AnalyticsRecorder(db_path) as recorder:
                recorder.db.executemany(
                    "INSERT INTO runs (run_id, created_at, architecture, topology_json) VALUES (?, '2026', 'matrix16', ?)",
                    ((run_id, '{"type":"matrix16","rows":16,"cols":8}') for run_id in range(1, 477)),
                )
                recorder.db.executemany(
                    "INSERT INTO run_metrics (run_id, total_generated, completed, updated_at) VALUES (?, 1, 1, '2026')",
                    ((run_id,) for run_id in range(1, 401)),
                )
                recorder.db.commit()

            script = r'''
import sys
from pathlib import Path
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QTabWidget
from tests.test_simulation import gui_window

with gui_window(Path(sys.argv[1])) as win:
    win.show()
    tabs = next(tab for tab in win.findChildren(QTabWidget) if tab.indexOf(win.analytics_panel) >= 0)
    tabs.setCurrentWidget(win.analytics_panel)
    win.ctrl.set_speed(50)
    win.ctrl.play()
    win.ctrl.step_forward()
    QTest.qWait(100)
    win.analytics_panel.refresh()
    tabs.setCurrentIndex(0)
    QTest.qWait(100)
    assert tabs.currentIndex() == 0 and win.canvas.isVisible()
    assert win.ctrl.current_tick > 1
    win.analytics_panel.refresh()
    table = win.analytics_panel.table_model
    assert table.rowCount() == 401
    assert table.records[0]["generated"] == win.arch.total_generated
'''
            environment = os.environ.copy()
            environment["QT_QPA_PLATFORM"] = "offscreen"
            result = subprocess.run(
                [sys.executable, "-X", "faulthandler", "-c", script, str(db_path)],
                cwd=Path(__file__).resolve().parents[1],
                env=environment,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_analytics_preserves_replay_and_discards_abandoned_future(self):
        with TemporaryDirectory() as tmp:
            arch = Matrix16Architecture(q_required=2, total_initial_requests=1)
            with AnalyticsRecorder(Path(tmp) / "analytics.sqlite") as recorder:
                run_id = recorder.start_run(arch)

                def save():
                    recorder.record_snapshot(arch)

                arch.fast_forward_to_end(max_ticks=5, on_new_tick=save)
                arch.toggle_neuron_fault(3, 3)
                recorder.record_snapshot(arch)
                arch.fast_forward_to_end(on_new_tick=save)
                summary = recorder.get_run_summary(run_id)
                self.assertEqual((summary["requests"], summary["completed"]), (1, 1))
                self.assertIsNotNone(summary["finished_at"])

                arch.go_to_history_tick(2)
                recorder.record_snapshot(arch)
                self.assertGreater(len(recorder.get_tick_metrics(run_id)), 3)
                arch.toggle_neuron_fault(3, 4)
                recorder.record_snapshot(arch)
                self.assertEqual([row["history_index"] for row in recorder.get_tick_metrics(run_id)], [0, 1, 2])
                self.assertIsNone(recorder.get_run_summary(run_id)["finished_at"])
                faults = recorder.db.execute("SELECT history_index,col FROM fault_events WHERE run_id=?", (run_id,))
                self.assertEqual([tuple(row) for row in faults], [(2, 4)])

    def test_analytics_rolls_back_failed_snapshots_and_allows_retry(self):
        arch = Matrix16Architecture(total_initial_requests=1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "check.sqlite"
            with AnalyticsRecorder(path) as recorder:
                recorder.prepare_run({"experiment_name": "Проверка отката"})
                arch.step_forward()
                with patch.object(recorder, "_refresh_request_metrics", side_effect=sqlite3.OperationalError("locked")):
                    with self.assertRaises(sqlite3.OperationalError):
                        recorder.record_snapshot(arch)
                self.assertIsNone(recorder.run_id)
                self.assertEqual(recorder.db.execute("SELECT count(*) FROM runs").fetchone()[0], 0)
                recorder.record_snapshot(arch)
                arch.step_forward()
                with patch.object(recorder, "_refresh_request_metrics", side_effect=sqlite3.OperationalError("locked")):
                    with self.assertRaises(sqlite3.OperationalError):
                        recorder.record_snapshot(arch)
            with closing(sqlite3.connect(path)) as db:
                self.assertEqual(db.execute("SELECT tick FROM ticks WHERE is_current=1").fetchone()[0], 1)
                self.assertEqual(db.execute("SELECT measured_tick FROM run_metrics").fetchone()[0], 1)

    def test_analytics_metrics_keep_planned_and_applied_faults_distinct_after_reopen(self):
        arch = Matrix16Architecture(total_initial_requests=1)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "check.sqlite"
            with AnalyticsRecorder(path) as recorder:
                run_id = recorder.start_run(arch, metadata={"failure_target_count": 2})
                arch.schedule_random_faults(count=2, seed=7)
                recorder.record_snapshot(arch)
                metrics = recorder.get_run_summary(run_id)["current_metrics"]
                self.assertEqual((metrics["planned_faults"], metrics["applied_faults"]), (2, 0))
                arch.fast_forward_to_end(on_new_tick=lambda: recorder.record_snapshot(arch))
                metrics = recorder.get_run_summary(run_id)["current_metrics"]
                self.assertEqual((metrics["planned_faults"], metrics["applied_faults"]), (2, 2))
            with AnalyticsRecorder(path) as recorder:
                self.assertEqual(recorder.get_run_summary(run_id)["current_metrics"], metrics)

    def test_scheduled_random_faults_apply_during_execution(self):
        """Scheduled mode keeps a plan in history and applies it on a future tick."""
        arch = Matrix16Architecture(q_required=2, total_initial_requests=1)
        ctrl = SimulationController(arch)
        first = ctrl.schedule_random_faults(count=5, probability=1.0, seed=7)
        second = ctrl.schedule_random_faults(count=5, probability=1.0, seed=8)
        scheduled = {address for addresses in arch.scheduled_faults.values() for address in addresses}
        self.assertEqual(len(scheduled), 10)
        for plan in (first, second):
            for tick, addresses in plan.items():
                self.assertTrue(set(addresses) <= set(arch.scheduled_faults[tick]))
        ctrl.step_forward()
        ctrl.step_backward()
        ctrl.set_return_to_origin(True)
        self.assertEqual(sum(map(len, arch.scheduled_faults.values())), 10)
        for _ in range(max(arch.scheduled_faults) + 1):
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

    def test_busy_neuron_fault_waits_for_release(self):
        scenarios = (
            ("completed", RequestStatus.COMPLETED, NeuronState.FAULTY),
            ("cancelled", RequestStatus.COMPLETED, NeuronState.FREE),
            ("rejected", RequestStatus.REJECTED, NeuronState.FAULTY),
        )
        for scenario, status, final_state in scenarios:
            with self.subTest(scenario=scenario):
                arch = Matrix16Architecture(total_initial_requests=1)
                arch.fast_forward_to_end(max_ticks=2)
                node = arch.get_neuron((1, 0))
                request = arch.all_requests[0]
                self.assertTrue(arch.toggle_neuron_fault(1, 0))
                self.assertTrue(node.pending_fault)
                self.assertEqual(node.state, NeuronState.BUSY)
                self.assertIs(node.current_request, request)
                if scenario == "cancelled":
                    arch.toggle_neuron_fault(1, 0)
                if scenario == "rejected":
                    for col in range(arch.cols):
                        arch.toggle_neuron_fault(2, col)
                arch.fast_forward_to_end()
                self.assertEqual(request.status, status)
                self.assertEqual(node.state, final_state)
                self.assertFalse(node.pending_fault)
                self.assertTrue(all(arch.get_neuron(address).current_request is None for address in request.path))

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

    def test_random_fault_branches_only_when_a_neuron_is_affected(self):
        for probability, history_size in ((0.0, 3), (1.0, 2)):
            with self.subTest(probability=probability):
                arch = Matrix16Architecture(total_initial_requests=2)
                arch.fast_forward_to_end(max_ticks=2)
                arch.step_backward()
                changed = arch.randomize_faults(count=1, probability=probability, seed=0)
                self.assertEqual(bool(changed), bool(probability))
                self.assertEqual(len(arch.history), history_size)
                self.assertEqual(arch.current_history_index, 1)

    def test_periodic_generation_resumes_after_input_is_reenabled(self):
        arch = ToroidalGridArchitecture(rows=3, cols=1, q_required=2, total_initial_requests=2)
        arch.set_periodic_generation(start_tick=1, period=2)
        arch.step_forward()
        arch.toggle_neuron_fault(0, 0)
        arch.fast_forward_to_end()
        self.assertEqual(arch.completed_count, 1)
        self.assertEqual([r.created_at_tick for r in arch.all_requests], [1])

        arch.toggle_neuron_fault(0, 0)
        arch.fast_forward_to_end()
        self.assertEqual([r.created_at_tick for r in arch.all_requests], [1, 9])
        self.assertEqual(arch.completed_count, 2)
        self.assertEqual(arch.rejected_count, 0)

    def test_matrix16_links_wrap_and_use_center_first(self):
        for degree in (2, 3, 4):
            with self.subTest(degree=degree):
                matrix = Matrix16Architecture(connection_count=degree)
                self.assertEqual(len(matrix.get_topology_info()["edges"]), 15 * 8 * degree)
                origin = matrix.get_neuron((0, 0))
                targets = [n.address for n, _ in matrix.get_candidate_neighbors(origin, Request(1))]
                self.assertEqual(targets, [(1, 0), (1, 7), (1, 1), (1, 6)][:degree])

        arch = Matrix16Architecture(q_required=3, total_initial_requests=1, connection_count=4)
        topo = arch.get_topology_info()
        self.assertEqual((topo["rows"], topo["cols"]), (16, 8))
        self.assertEqual(len(topo["nodes"]), 128)

        edge_order = [edge for edge in topo["edges"] if edge["from"] == (0, 0)]
        self.assertEqual([edge["to"] for edge in edge_order], [(1, 0), (1, 7), (1, 1), (1, 6)])
        self.assertEqual([edge["wrap"] for edge in edge_order], [False, True, False, True])
        arch.toggle_neuron_fault(1, 0)
        arch.step_forward()
        arch.step_forward()
        arch.step_forward()
        self.assertEqual(arch.all_requests[0].path, [(0, 0), (1, 7), (2, 7)])

    def test_matrix16_clear_routes_are_vertical_in_aligned_grid(self):
        arch = Matrix16Architecture(q_required=15, total_initial_requests=8)
        topology = arch.get_topology_info()
        for col in range(arch.cols):
            self.assertEqual(len({n["x"] for n in topology["nodes"] if n["col"] == col}), 1)
        for row in range(arch.rows):
            self.assertEqual(len({n["y"] for n in topology["nodes"] if n["row"] == row}), 1)
        arch.fast_forward_to_end()
        self.assertEqual(arch.completed_count, 8)
        for req in arch.all_requests:
            self.assertEqual(req.path, [(row, req.origin_col) for row in range(arch.rows)])

    def test_matrix16_return_mode_uses_existing_links(self):
        for degree, blocked, expected_col in ((2, False, 7), (3, False, 0), (3, True, 7), (4, False, 0)):
            with self.subTest(degree=degree, blocked=blocked):
                arch = Matrix16Architecture(
                    q_required=3, total_initial_requests=1, connection_count=degree, return_to_origin=True,
                )
                arch.toggle_neuron_fault(1, 0)
                if blocked:
                    arch.toggle_neuron_fault(2, 0)
                arch.fast_forward_to_end(max_ticks=3)
                self.assertEqual(arch.all_requests[0].path, [(0, 0), (1, 7), (2, expected_col)])

    def test_matrix16_routing_menu_changes_route_after_rewind(self):
        with gui_window() as win:
            self.assertTrue(win.combo_mode.isEnabled())
            win.spin_n.setValue(1)
            win.canvas.buttons[(1, 0)].click()
            for _ in range(3):
                win.btn_next.click()
            self.assertEqual(win.arch.all_requests[0].path, [(0, 0), (1, 7), (2, 7)])

            win.timeline_slider.setValue(2)
            win.combo_mode.setCurrentIndex(win.combo_mode.findData(True))
            self.assertEqual(win.arch.current_tick, 2)
            win.btn_next.click()
            self.assertEqual(win.arch.all_requests[0].path, [(0, 0), (1, 7), (2, 0)])

            win.timeline_slider.setValue(1)
            self.assertFalse(win.combo_mode.currentData())
            win.btn_next.click()
            self.assertTrue(win.combo_mode.currentData())

    def test_matrix16_holds_full_path_until_timed_release(self):
        for q, exit_col, exit_stage in ((2, 7, 0), (16, 0, 16)):
            with self.subTest(q=q):
                arch = Matrix16Architecture(q_required=q, total_initial_requests=1)
                if q == 2:
                    arch.toggle_neuron_fault(2, 0)
                arch.fast_forward_to_end(max_ticks=15)
                request = arch.all_requests[0]
                self.assertEqual([row for row, _ in request.path], list(range(15)))
                self.assertIsNone(request.output_neuron)

                arch.step_forward()
                address = (15, exit_col)
                output = arch.get_neuron(address)
                self.assertEqual(request.output_neuron, address)
                self.assertEqual(output.q_stage, exit_stage)
                self.assertFalse(arch.toggle_neuron_fault(*address))

                arch.fast_forward_to_end(max_ticks=2 * q + 1)
                self.assertEqual(request.status, RequestStatus.IN_PROGRESS)
                route = [arch.get_neuron(address) for address in request.path]
                self.assertTrue(all(node.current_request is request for node in route))
                arch.step_forward()
                self.assertEqual(request.completed_at_tick, 2 * q + 2 + 16)
                self.assertEqual(request.status, RequestStatus.COMPLETED)
                self.assertTrue(all(node.current_request is None and node.trail_request_id is None for node in route))
                arch.step_backward()
                self.assertEqual(output.current_request.output_neuron, address)

    def test_matrix16_random_faults_spare_inputs_and_outputs(self):
        arch = Matrix16Architecture()
        scheduled = arch.schedule_random_faults(count=128, seed=42)
        rows = {row for addresses in scheduled.values() for row, _ in addresses}
        self.assertEqual(rows, set(range(1, 15)))
        changed = arch.randomize_faults(count=128, seed=42)
        self.assertEqual(len(changed), 14 * 8)
        self.assertTrue(all(arch.get_neuron((row, col)).is_operational
                            for row in (0, 15) for col in range(8)))

    def test_matrix16_formula_uses_number_of_layers(self):
        for layers, q in ((12, 4), (13, 8), (14, 14), (15, 2), (16, 16)):
            with self.subTest(layers=layers, q=q):
                arch = Matrix16Architecture(q_required=q, total_initial_requests=1, rows=layers)
                arch.fast_forward_to_end(max_ticks=200)
                request = arch.all_requests[0]
                expected_time = 2 * q + 2 + layers
                output_events = [event["tick"] for event in arch.logs if event["type"] == "OUTPUT"]
                self.assertEqual(request.service_time, expected_time)
                self.assertEqual(request.completed_at_tick - request.created_at_tick + 1, expected_time)
                self.assertEqual(output_events, [layers])
                self.assertEqual(request.output_neuron[0], layers - 1)
                self.assertEqual(arch.generation_period, 3 * layers + 3)
                self.assertFalse(arch.toggle_neuron_fault(layers - 1, 0))

    def test_waiting_counts_towards_lifetime_and_requires_an_output(self):
        # У второго входа остался один путь через занятый узел [10, 0].
        for start, waited, expected in ((11, 2, RequestStatus.COMPLETED),
                                        (3, 10, RequestStatus.COMPLETED),
                                        (1, 12, RequestStatus.REJECTED)):
            with self.subTest(start=start):
                arch = Matrix16Architecture(rows=12, q_required=4, connection_count=2, total_initial_requests=2)
                arch.toggle_neuron_fault(10, 1)
                if start > 1:
                    arch.set_generation_ticks([1, start])
                arch.fast_forward_to_end()
                second = arch.all_requests[1]
                self.assertEqual(second.status, expected)
                self.assertEqual(second.completed_at_tick, start + 22 - 1)
                self.assertEqual(second.output_neuron is not None, expected == RequestStatus.COMPLETED)
                self.assertTrue(all(n.current_request is None for n in arch.all_neurons()))
                with TemporaryDirectory() as tmp, AnalyticsRecorder(Path(tmp) / "check.sqlite") as db:
                    db.start_run(arch)
                    metrics = db.db.execute(
                        "SELECT service_time,duration_ticks,waiting_ticks FROM request_metrics WHERE request_id=2"
                    ).fetchone()
                    self.assertEqual(tuple(metrics), (22, 22, waited))

    def test_matrix16_waits_after_exit_and_applies_input_and_total_limits(self):
        limits = [2, 2, 0, 0, 0, 0, 0, 0]
        for total, columns in ((None, [0, 1, 0, 1]), (3, [0, 1, 0]), (5, [0, 1, 0, 1])):
            with self.subTest(total=total):
                arch = Matrix16Architecture(q_required=2, total_initial_requests=total, input_request_limits=limits)
                arch.set_periodic_generation(4, 3)
                arch.fast_forward_to_end()
                self.assertEqual([r.origin_col for r in arch.all_requests], columns)
                self.assertEqual([r.created_at_tick for r in arch.all_requests], [4, 4, 28, 28][:len(columns)])
                self.assertEqual(arch.all_requests[0].completed_at_tick, 25)
                self.assertEqual(arch.completed_count, len(columns))
                self.assertTrue(arch.is_finished())

    def test_formulas_use_enabled_input_rank_and_pause_after_exit(self):
        from formulas import FormulaSettings

        with self.assertRaises(ValueError):
            FormulaSettings(precision="randint(4, L).real")
        bounded = FormulaSettings(precision="randint(4, 200)")
        for seed in ("7", "99", "1234"):
            self.assertEqual(bounded.random_precision({"L": 12}, seed), random.Random(seed).randint(4, 12))
        formulas = FormulaSettings(first="start + rank - 1", period="L + i", precision="randint(4, 4)")
        arch = Matrix16Architecture(
            rows=12, total_initial_requests=3, input_request_limits=[0, 2, 1] + [0] * 5, formulas=formulas,
        )
        arch.toggle_neuron_fault(0, 0)  # Отключает первый входной поток.
        arch.set_periodic_generation(3, 12)
        arch.set_random_q(True, min_q=4, max_q=12, seed=7)
        arch.fast_forward_to_end()
        first, second, repeated = arch.all_requests
        self.assertEqual([(r.origin_col, r.created_at_tick, r.q_required) for r in arch.all_requests],
                         [(1, 3, 4), (2, 4, 4), (1, first.completed_at_tick + 14, 4)])
        self.assertEqual([r.output_neuron[0] for r in (first, second, repeated)], [11] * 3)

    def test_archive_depth_and_fault_group_export_real_requests(self):
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from openpyxl import load_workbook
        from PySide6.QtWidgets import QApplication
        from archive_view import AnalyticsPanel

        app = QApplication.instance() or QApplication(sys.argv)
        with TemporaryDirectory() as tmp, AnalyticsRecorder(Path(tmp) / "analytics.sqlite") as recorder:
            ids = {}
            for layers, faulty in ((12, False), (12, True), (13, False)):
                arch = Matrix16Architecture(rows=layers, total_initial_requests=1)
                recorder.prepare_run({"experiment_name": "Проверка экспорта"})
                if faulty:
                    arch.toggle_neuron_fault(1, 0)
                recorder.record_snapshot(arch)
                self.assertIsNone(recorder.run_id)
                arch.step_forward()
                recorder.record_snapshot(arch)
                arch.fast_forward_to_end()
                recorder.record_snapshot(arch)
                ids[layers, faulty] = recorder.run_id
            in_progress = Matrix16Architecture(rows=12, total_initial_requests=1)
            in_progress.step_forward()
            partial_id = recorder.start_run(in_progress)
            panel = AnalyticsPanel(recorder)
            panel.refresh()
            matrix12 = panel.tree.topLevelItem(0).child(0).child(0)
            panel.tree.setCurrentItem(matrix12)
            self.assertEqual({r["run_id"] for r in panel.selection}, {ids[12, True], ids[12, False], partial_id})
            self.assertEqual({r["run_id"] for r in panel.chart.records}, {ids[12, True], ids[12, False]})
            panel.tree.setCurrentItem(matrix12.child(1))
            panel.metrics.button(2).click()
            self.assertEqual(panel.chart.metric_index, 2)
            panel.resize(1100, 500)
            panel.show()
            app.processEvents()
            self.assertFalse(panel.chart.grab().isNull())
            self.assertIn("по выходам: 1: 0", panel.details.text())
            path = Path(tmp) / "matrix12_faulty.xlsx"
            with patch("archive_view.QFileDialog.getSaveFileName", return_value=(str(path), "")):
                panel.btn_export.click()
            book = load_workbook(path)
            try:
                run_id = ids[12, True]
                self.assertEqual(list(book["Эксперименты"].values)[1][:6], (run_id, "Матрица", 12, 3, 1, 1))
                self.assertEqual(book["Эксперименты"].max_row, 2)
                self.assertEqual(list(book["Входы"].values)[1], (run_id, 1, 1, 1, 0, 0))
                self.assertEqual(list(book["Выходы"].values)[8], (run_id, 8, 1))
                self.assertEqual(book["Выходы"].max_row, 9)
                self.assertEqual(recorder.db.execute(
                    "SELECT count(*) FROM fault_events WHERE run_id=? AND row=1 AND col=0",
                    (run_id,),
                ).fetchone()[0], 1)
            finally:
                book.close()
                panel.close()

    def test_matrix16_fast_forward_records_output_stage_in_sqlite(self):
        with gui_window() as win:
            from formulas import FormulaSettings
            with patch("gui.edit_formulas", return_value=FormulaSettings(precision="randint(2, 2)")):
                win._edit_formulas()
            win.spin_n.setValue(1)
            win.spin_connections.setValue(4)
            win.spin_arrival_start.setValue(3)
            win.btn_end.click()
            run_id = win.analytics.run_id
            topology_json = win.analytics.db.execute(
                "SELECT topology_json FROM runs WHERE run_id=?", (run_id,)
            ).fetchone()[0]
            self.assertEqual(json.loads(topology_json)["connection_count"], 4)
            output_events = win.analytics.db.execute(
                "SELECT tick FROM events WHERE run_id=? AND event_type='OUTPUT'", (run_id,)
            ).fetchall()
            self.assertEqual([row["tick"] for row in output_events], [18])
            output_states = win.analytics.db.execute(
                "SELECT tick, state_code FROM neuron_states WHERE run_id=? AND row=15 AND col=0 "
                "AND tick IN (18,24) ORDER BY tick", (run_id,)
            ).fetchall()
            self.assertEqual([tuple(row) for row in output_states], [(18, "BUSY"), (24, "FREE")])
            self.assertIn("выхода №1 [15, 0]", win.log_view.toPlainText())
            output = win.canvas.buttons[15, 0]
            self.assertEqual(output.text(), "Выход №1\n[15, 0]\nСвободен")
            win.timeline_slider.setValue(18)
            self.assertTrue(output.text().startswith("Выход №1\n[15, 0]\n#1"))
            win.timeline_slider.setValue(24)
            service_time, duration, reroutes = win.analytics.db.execute(
                "SELECT service_time,duration_ticks,reroute_count FROM request_metrics WHERE run_id=? "
                "AND status_code='COMPLETED'", (run_id,)
            ).fetchone()
            self.assertEqual((service_time, duration, reroutes), (22, 22, 0))
            self.assertEqual(win.arch.completed_count, 1)
