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
                "    transit_request_id INTEGER,\n",
                "    transit_path_json TEXT DEFAULT '[]',\n",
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
                self.assertIn("transit_request_id", neuron_columns)
                self.assertEqual(recorder.db.execute("SELECT transit_path_json FROM requests").fetchone()[0], "[]")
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
                for col, last in enumerate(win.arch.neurons[-1]):
                    label = win.canvas.buttons[last.address].text().splitlines()
                    self.assertTrue(last.is_output)
                    self.assertEqual(last.output_protected, key == "matrix16")
                    self.assertEqual(label[:2], [f"Выход №{col + 1}", f"[15, {col}]"])
            from editors import ShapeSettings
            with patch("gui.edit_shape", return_value=ShapeSettings(21, 10, 2, max_width=15, mirrored=True)):
                win._edit_shape()
            self.assertEqual(win.arch.rows, 21)
            self.assertEqual(win.arch.widths[:4], [10, 12, 14, 15])
            self.assertEqual(win.arch.widths, win.arch.widths[::-1])
            self.assertIn("Выход №10\n[20, 9]", win.canvas.buttons[20, 9].text())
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

    def test_transit_counts_only_four_computations_in_six_layers(self):
        for architecture in (PyramidalArchitecture, RhomboidArchitecture):
            with self.subTest(topology=architecture.__name__):
                arch = architecture(widths=[2] * 6, q_required=4, total_initial_requests=2, transit_enabled=True)
                arch.toggle_neuron_fault(1, 1)
                arch.fast_forward_to_end(3)
                first, second = arch.all_requests
                self.assertEqual(second.path, [(0, 1), (1, 0), (2, 0)])
                self.assertEqual(second.transit_path, [(1, 0), (2, 0)])
                self.assertEqual((first.q_remaining, second.q_remaining), (1, 3))
                arch.fast_forward_to_end(3)
                for request in arch.all_requests:
                    self.assertEqual(request.output_neuron, request.path[5])
                    self.assertEqual(request.q_remaining, 0)
                    stages = [arch.get_neuron(address).q_stage for address in request.path
                              if address not in request.transit_path]
                    self.assertEqual(stages, [1, 2, 3, 4])
                arch.fast_forward_to_end()
                self.assertEqual((arch.current_tick, arch.completed_count), (16, 2))
                self.assertEqual(sum(node.processed_requests_count for node in arch.all_neurons()), 8)
                self.assertTrue(all(node.current_request is None and node.transit_request is None
                                    for node in arch.all_neurons()))

    def test_matrix_prefers_first_link_only_when_precision_still_fits(self):
        for enabled, precision, expected_col in ((False, 4, 2), (True, 4, 0), (True, 12, 2)):
            with self.subTest(transit=enabled, precision=precision):
                arch = Matrix16Architecture(rows=12, q_required=precision, total_initial_requests=2,
                                            transit_enabled=enabled)
                arch.toggle_neuron_fault(1, 1)
                arch.fast_forward_to_end(2)
                first, second = arch.all_requests
                self.assertEqual(second.path[1], (1, expected_col))
                self.assertIs(arch.get_neuron((1, 0)).current_request, first)
                self.assertEqual(second.transit_path, [(1, 0)] if expected_col == 0 else [])
                arch.fast_forward_to_end()
                self.assertEqual(arch.completed_count, 2)

    def test_paired_transit_experiment_distinguishes_all_three_policies(self):
        from scripts.compare_transit import compare_wave

        faults = [(1, 0), (1, 7)]
        self.assertEqual(compare_wave(12, [4] * 8, faults),
                         {"default": 2, "compute_first": 1, "first_link": 0})
        self.assertEqual(compare_wave(12, [12] * 8, faults),
                         {"default": 2, "compute_first": 2, "first_link": 2})

    def test_transit_capacity_and_reversed_roles_on_next_layer(self):
        arch = PyramidalArchitecture(widths=[3, 1, 3, 3], q_required=2, total_initial_requests=3,
                                     transit_enabled=True)
        arch.fast_forward_to_end(3)
        first, second, third = arch.all_requests
        self.assertEqual(third.status, RequestStatus.REJECTED)
        self.assertEqual(third.path, [(0, 2)])
        for address, owner, transit in (((1, 0), first, second), ((2, 1), second, first)):
            node = arch.get_neuron(address)
            self.assertIs(node.current_request, owner)
            self.assertIs(node.transit_request, transit)
            self.assertFalse(node.can_transmit())
        arch.fast_forward_to_end()
        self.assertEqual(arch.completed_count, 2)

    def test_transit_rewind_and_fault_wait_for_both_channels(self):
        arch = RhomboidArchitecture(widths=[2] * 6, input_precisions=[2, 4], total_initial_requests=2,
                                    transit_enabled=True)
        arch.toggle_neuron_fault(1, 1)
        arch.fast_forward_to_end()
        arch.go_to_history_tick(2)
        shared = arch.get_neuron((1, 0))
        first, second = arch.all_requests
        self.assertIs(shared.current_request, first)
        self.assertIs(shared.transit_request, second)
        arch.toggle_neuron_fault(1, 0)
        arch.fast_forward_to_end(10)
        self.assertEqual(first.status, RequestStatus.COMPLETED)
        self.assertIsNone(shared.current_request)
        self.assertIs(shared.transit_request, second)
        self.assertTrue(shared.pending_fault)
        self.assertFalse(shared.can_accept())
        self.assertEqual(shared.state, NeuronState.BUSY)
        arch.fast_forward_to_end()
        self.assertEqual(second.status, RequestStatus.COMPLETED)
        self.assertEqual(shared.state, NeuronState.FAULTY)
        self.assertIsNone(shared.transit_request)
        self.assertEqual(shared.processed_requests_count, 1)
        self.assertEqual([event["tick"] for event in arch.logs if event["type"] == "FAULT"], [0, 2, 16])

    def test_aborted_transit_does_not_release_or_charge_the_computing_request(self):
        arch = RhomboidArchitecture(widths=[2, 1, 1, 2], q_required=3, total_initial_requests=2,
                                    transit_enabled=True)
        arch.fast_forward_to_end(3)
        first, second = arch.all_requests
        shared = arch.get_neuron((1, 0))
        self.assertEqual(second.status, RequestStatus.REJECTED)
        self.assertIsNone(shared.transit_request)
        self.assertIs(shared.current_request, first)
        self.assertEqual(shared.unprocessed_requests_count, 0)
        arch.fast_forward_to_end()
        self.assertEqual(first.status, RequestStatus.COMPLETED)

    def test_transit_cannot_share_last_layer_or_extend_lifetime(self):
        for precisions, waited in (([1, 3], 0), ([3, 1], 5)):
            arch = PyramidalArchitecture(widths=[2, 2, 1], input_precisions=precisions,
                                         total_initial_requests=2, transit_enabled=True)
            arch.fast_forward_to_end()
            first, second = arch.all_requests
            self.assertEqual(first.status, RequestStatus.COMPLETED)
            self.assertEqual(second.status, RequestStatus.REJECTED)
            self.assertIsNone(second.output_neuron)
            self.assertEqual(second.waiting_ticks, waited)
            self.assertTrue(all(node.state == NeuronState.FREE for node in arch.all_neurons()))

    def test_transit_switch_display_and_archive_keep_both_request_ids(self):
        with gui_window() as win:
            self.assertFalse(win.arch.transit_enabled)
            win.combo_method.setCurrentIndex(win.combo_method.findData(True))
            for key in ("pyramid", "rhombus", "matrix16"):
                win.combo_topo.setCurrentIndex(win.combo_topo.findData(key))
                self.assertTrue(win.arch.transit_enabled)
            win.spin_n.setValue(2)
            win.arch.set_random_q(False)
            win.canvas.buttons[1, 1].click()
            win.btn_next.click()
            self.assertFalse(win.combo_method.isEnabled())
            win.btn_end.click()
            win.timeline_slider.setValue(2)
            button = win.canvas.buttons[1, 0]
            self.assertIn("#1", button.text())
            self.assertIn("Транзит: #2", button.toolTip())
            self.assertIn("TRANSIT", win.log_view.toPlainText())
            db = win.analytics.db
            shared = db.execute("SELECT request_id, transit_request_id FROM neuron_states "
                                "WHERE tick=2 AND row=1 AND col=0").fetchone()
            self.assertEqual(tuple(shared), (1, 2))
            path = db.execute("SELECT transit_path_json FROM requests WHERE history_index=2 AND request_id=2").fetchone()
            self.assertEqual(json.loads(path[0]), [[1, 0]])
            win.ctrl.reset()
            self.assertTrue(win.combo_method.isEnabled())
            win.combo_method.setCurrentIndex(win.combo_method.findData(False))
            self.assertFalse(win.arch.transit_enabled)
            win.btn_end.click()
            win.analytics_panel.refresh()
            self.assertEqual([row["method"] for row in win.analytics_panel.records], ["Обычный", "Транзит"])
            self.assertFalse(win.analytics_panel.chart.grab().isNull())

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

    def test_gui_fault_limit_tracks_available_nodes_and_mode(self):
        from editors import ShapeSettings

        with gui_window() as win:
            self.assertEqual(win.spin_faults.maximum(), 112)
            win.chk_fault_count.setChecked(True)
            win.btn_all_faults.click()
            self.assertFalse(win.chk_fault_count.isChecked())
            self.assertEqual(win.spin_faults.value(), 112)
            win.spin_fault_probability.setValue(0)
            win.btn_random_faults.click()
            self.assertEqual(win.spin_faults.maximum(), 112)
            win.spin_fault_probability.setValue(1)
            win.combo_fault_mode.setCurrentIndex(win.combo_fault_mode.findData("scheduled"))
            win.spin_faults.setValue(3)
            win.btn_random_faults.click()
            self.assertEqual(win.spin_faults.maximum(), 109)
            win.combo_fault_mode.setCurrentIndex(win.combo_fault_mode.findData("immediate"))
            self.assertEqual(win.spin_faults.maximum(), 112)
            win.btn_all_faults.click()
            win.btn_random_faults.click()
            self.assertEqual(win.ctrl.get_kpi()["faults_count"], 112)
            self.assertEqual(win.spin_faults.maximum(), 0)
            self.assertFalse(win.btn_random_faults.isEnabled())
            win.btn_reset.click()
            self.assertTrue(win.btn_random_faults.isEnabled())
            self.assertEqual(win.spin_faults.maximum(), 112)
            with patch("gui.edit_shape", return_value=ShapeSettings(layers=12)):
                win._edit_shape()
            self.assertEqual(win.spin_faults.maximum(), 80)
            for key in ("pyramid", "rhombus"):
                win.combo_topo.setCurrentIndex(win.combo_topo.findData(key))
                self.assertEqual(win.spin_faults.maximum(), sum(win.arch.widths[1:]))

    def test_tick_faults_before_input_protection_replay_and_busy_deferral(self):
        arch = Matrix16Architecture(total_initial_requests=1)
        arch.set_tick_faults(1, seed=7)
        arch.step_forward()
        self.assertEqual(len(arch.tick_faults.triggered), 112)
        self.assertTrue(all(n.is_operational for n in arch.neurons[0] + arch.neurons[-1]))
        arch.step_backward()
        self.assertEqual(arch.fault_candidate_count(), 112)
        arch.set_return_to_origin(True)
        arch.step_forward()
        self.assertEqual(len(arch.tick_faults.triggered), 112)
        arch.toggle_neuron_fault(3, 0)
        arch.step_forward()
        self.assertFalse(arch.neurons[3][0].is_operational)

        arch = Matrix16Architecture(total_initial_requests=1)
        arch.fast_forward_to_end(max_ticks=arch.rows)
        arch.set_tick_faults(1, seed=7)
        arch.step_forward()
        busy = arch.neurons[1][0]
        self.assertTrue(busy.pending_fault and busy.is_operational)
        self.assertEqual(arch.fault_candidate_count(), 0)
        arch.fast_forward_to_end()
        self.assertFalse(busy.is_operational)

    def test_tick_faults_use_independent_geometric_delays_or_new_samples(self):
        arch = Matrix16Architecture(total_initial_requests=1)
        arch.set_periodic_generation(10, 4)
        with patch("models.random.Random.random", side_effect=[0.1, 0.6, 0.8] + [0.999]*109):
            arch.set_tick_faults(.5, seed=3)
        for expected in [1, 2, 3]:
            arch.step_forward()
            self.assertEqual(len(arch.tick_faults.triggered), expected)
        self.assertEqual(arch.total_generated, 0)
        arch.set_tick_faults(1, seed=3, sample_size=5)
        arch.step_forward()
        arch.step_forward()
        self.assertEqual(len({(r, c) for t, r, c in arch.tick_faults.triggered}), 10)
        arch.set_tick_faults(None)
        arch.step_forward()
        self.assertEqual(arch.fault_candidate_count(), 99)

    def test_tick_probability_and_disabled_flows_stay_separate_in_sqlite(self):
        with gui_window() as win:
            win.canvas.buttons[0, 0].click()
            win.canvas.buttons[0, 2].click()
            win.include_disabled.setChecked(True)
            win.spin_fault_seed.setValue(42)
            self.assertEqual(win.spin_faults.minimum(), 2)
            win.spin_faults.setValue(10)
            win.btn_random_faults.click()
            self.assertEqual(win.ctrl.get_kpi()["faults_count"], 8)
            win.tick_probability.setValue(1e-7)
            win.apply_tick_faults.click()
            win.btn_next.click()
            summary = win.analytics.get_run_summary()
            self.assertEqual((summary["failure_mode"], summary["failure_probability"]), ("per_tick", 1e-7))
            self.assertEqual(win.arch.fault_candidate_count(), 104)
            win.stop_tick_faults.click()
            self.assertIsNone(win.arch.tick_faults)

    def test_shaped_return_uses_physical_column_and_outputs_can_fail(self):
        for cls in (PyramidalArchitecture, RhomboidArchitecture):
            arch = cls(widths=[4, 6, 8, 6, 4], return_to_origin=True, total_initial_requests=1)
            arch.toggle_neuron_fault(1, 1)
            arch.fast_forward_to_end(max_ticks=3)
            self.assertEqual(arch.all_requests[0].path, [(0, 0), (1, 0), (2, 2)])
            self.assertTrue(arch.get_neuron((4, 0)).is_output)
            self.assertTrue(arch.toggle_neuron_fault(4, 0))

    def test_study_plan_deduplicates_geometry_without_running_cases(self):
        from batch_experiments import study_plan
        pilots = study_plan(calibration=True)
        self.assertEqual(len(pilots), 3 * 5 * 4)
        self.assertEqual({c.probability for c in pilots}, {1e-5, 1e-6, 1e-7, 1e-8})
        self.assertEqual(study_plan(calibration=True, probability=1e-5), [c for c in pilots if c.probability == 1e-5])
        self.assertTrue(all(c.initial == (0, 0) and not c.disabled and c.links == 3 for c in pilots))
        cases = study_plan(calibration=False, probability=1e-7)
        self.assertEqual(len(cases), len({c.key for c in cases}))
        for shape in ("pyramid", "rhombus"):
            self.assertEqual({c.inputs for c in cases if c.topology == shape}, set(range(4, 9)))
        self.assertEqual({c.disabled for c in cases if c.topology == "matrix16"},
                         {(), (1,), (1, 3), (1, 3, 5), (1, 3, 5, 7)})
        for case in cases:
            self.assertIn(case.layers, range(12, 17))
            self.assertLessEqual(max(case.widths), 8)
            if case.topology == "rhombus":
                self.assertEqual(case.widths[0], case.widths[-1])
                if case.turn:
                    self.assertLess(case.widths[case.turn-1], case.widths[case.turn-2])
                else:
                    self.assertEqual(case.widths, case.widths[::-1])

    def test_series_statistics_use_only_finished_repetitions_of_one_configuration(self):
        from experiment_archive import series_statistics
        records = [dict(case_id="a", finished=True, rejection_rate=i / 100) for i in range(8)]
        records.append(dict(case_id="a", finished=False, rejection_rate=1.0))
        records.append(dict(case_id="b", finished=True, rejection_rate=0.5))
        first, second = series_statistics(records)
        self.assertEqual(first[:2], ("a", 8))
        self.assertAlmostEqual(first[2], .035)
        self.assertLess(first[6], first[2])
        self.assertGreater(first[7], first[2])
        self.assertEqual(second, ("b", 1, .5, .5, .5, None, None, None))

    def test_survival_counts_only_unprotected_neurons(self):
        from experiment_archive import survival_metrics

        matrix = survival_metrics([8] * 16, 56, protect_outputs=True)
        self.assertEqual((matrix["vulnerable"], matrix["survived"]), (112, 56))
        self.assertEqual(matrix["survival_rate"], 0.5)
        self.assertEqual(matrix["total_survival_rate"], 72 / 128)
        shaped = survival_metrics([4, 6, 8, 6, 4], 12, protect_outputs=False)
        self.assertEqual(shaped["survival_rate"], 0.5)
        self.assertIsNone(survival_metrics([8, 8], 0, protect_outputs=True)["survival_rate"])
        self.assertIsNone(survival_metrics([8] * 16, None, protect_outputs=True)["survival_rate"])

    def test_calibration_archive_compares_completed_repeats_and_exports_target(self):
        from archive_view import SURVIVAL_METRIC
        from experiment_archive import CALIBRATION, write_excel
        from openpyxl import load_workbook

        # Синтетические итоги для проверки архива без запуска серий.
        with TemporaryDirectory() as tmp, gui_window() as win:
            db = win.analytics.db
            config = json.dumps(dict(factor=CALIBRATION, per_input=100_000))
            for p, failures in [(1e-5, [112] * 8), (1e-7, [54, 56] * 4), (1e-8, [56])]:
                for i, count in enumerate(failures, 1):
                    run = db.execute(
                        """INSERT INTO runs(created_at,finished_at,architecture,topology_json,failure_mode,failure_probability)
                           VALUES('2026','2026','matrix16','{"type":"matrix16","rows":16,"cols":8}','per_tick',?)""",
                        (p,),
                    ).lastrowid
                    db.execute("INSERT INTO run_metrics(run_id,total_generated,completed,unique_faulty_neurons,updated_at) "
                               "VALUES(?,1,1,?,'2026')", (run, count))
                    db.execute("INSERT INTO study_runs VALUES(?,?,?,?,?)",
                               (run, str(p), i, config, '{"inputs":[],"outputs":[]}'))
            panel = win.analytics_panel
            panel.refresh()
            panel.tree.setCurrentItem(panel.tree.topLevelItem(0).child(0).child(4).child(0))
            self.assertEqual(panel.chart.metric_index, SURVIVAL_METRIC)
            self.assertEqual(panel.chart.axis, "tick_probability")
            self.assertIn("1e-07", panel.status.text())
            self.assertFalse(panel.chart.grab().isNull())
            path = Path(tmp) / "summary.xlsx"
            write_excel(path, panel.selection, db)
            book = load_workbook(path)
            try:
                sheet = book[CALIBRATION]
                self.assertEqual(sheet.max_row, 4)
                self.assertEqual((sheet["D2"].value, sheet["E2"].value, sheet["G2"].value), (1e-7, 8, .5))
                self.assertAlmostEqual(sheet["F2"].value, 57 / 112)
                self.assertAlmostEqual(sheet["H2"].value, 100 / 112)
                self.assertEqual(sheet["E4"].value, 1)
            finally:
                book.close()
            panel.tree.setCurrentItem(panel.tree.topLevelItem(0))
            self.assertEqual((panel.chart.metric_index, panel.chart.axis), (0, "faulty"))

    def test_compact_statistics_match_tick_model_on_tiny_fixture(self):
        from dataclasses import asdict
        from batch_experiments import StudyCase, collect_study_run
        from experiment_archive import load_experiments, port_counts, write_excel
        from openpyxl import load_workbook

        case = StudyCase("matrix16", 12, 8, 0.005, disabled=(1, 3), per_input=2, interval=10, initial=(5, 5))
        full, _ = case.build(1, compact=False)
        full.fast_forward_to_end()
        arch, stats, samples = collect_study_run(case, 1)
        self.assertEqual([r.created_at_tick for r in full.all_requests[:6]], list(range(1, 7)))
        self.assertEqual(arch.current_tick, full.current_tick)
        self.assertEqual(arch.tick_faults.triggered, full.tick_faults.triggered)
        self.assertEqual((arch.completed_count, arch.rejected_count), (full.completed_count, full.rejected_count))
        self.assertEqual(sum(stats["outputs"]), full.completed_count)
        self.assertEqual(stats["initial_count"], 3)
        self.assertEqual(stats["vulnerable"], 80)
        self.assertEqual(stats["survived"], 80 - 3 - len(full.tick_faults.triggered))
        self.assertEqual(sum(layer[3] for layer in stats["layers"]), len(full.tick_faults.triggered))
        self.assertEqual(sum(stats["blocked"]), full.rejected_count)
        self.assertEqual([row[0] for row in samples[:-1]], list(range(0, arch.current_tick, 10)))
        for tick, total, completed, rejected, faulty in samples:
            snap = full.history[tick]
            self.assertEqual((total, completed, rejected), (snap.total_generated, snap.completed_count, snap.rejected_count))
            self.assertEqual(faulty, sum(not info["is_operational"] for info in snap.neurons_state.values()))
        with TemporaryDirectory() as tmp, AnalyticsRecorder(Path(tmp) / "check.sqlite") as db:
            run = db.save_study_run(case.key, 1, asdict(case), arch, stats, samples)
            self.assertEqual(db.get_run_summary(run)["requests"], 12)
            records = load_experiments(db.db)
            inputs, outputs = port_counts(db.db, records[0])
            self.assertEqual([r[1] for r in inputs], [0, 2, 0, 2, 2, 2, 2, 2])
            self.assertEqual(sum(n for _, n in outputs), full.completed_count)
            with self.assertRaises(sqlite3.IntegrityError):
                db.save_study_run(case.key, 1, asdict(case), arch, stats, samples)
            self.assertEqual(len(db.list_runs()), 1)
            path = Path(tmp) / "check.xlsx"
            write_excel(path, records, db.db)
            book = load_workbook(path)
            self.assertEqual(book["Слои"].max_row, 13)
            self.assertEqual(sum(row[8] for row in list(book["Слои"].values)[1:]), full.rejected_count)
            self.assertEqual(book["Серии"].max_row, 2)
            book.close()
            with gui_window(db.db_path) as win:
                panel = win.analytics_panel
                panel.refresh()
                layer = panel.tree.topLevelItem(0).child(0).child(0)
                panel.tree.setCurrentItem(layer.child(0).child(0))
                panel.axis.setCurrentIndex(panel.axis.findData("tick_probability"))
                self.assertEqual([r["case_id"] for r in panel.chart.records], [case.key])
                self.assertIn("Повторов 1", panel.status.text())
                self.assertFalse(panel.chart.grab().isNull())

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

    def test_analytics_opens_protected_study_without_mixing_live_runs(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "study-20261213"
            for protected in (False, True):
                source = folder / "protected" if protected else folder
                with AnalyticsRecorder(source / "full.sqlite") as recorder:
                    for i, links in enumerate((2, 3, 4, 4), 1):
                        widths = [8, 8, 8] if i == 4 else [4, 6, 8]
                        recorder.db.execute(
                            """INSERT INTO runs (run_id,created_at,finished_at,architecture,topology_json,
                               failure_mode,failure_probability) VALUES (?,'2026','2026','pyramidal','{}','per_tick',1e-7)""",
                            (i,))
                        recorder.db.execute("INSERT INTO experiments(id,architecture_type,r_width,number_of_disconnected_input_streams) "
                                            "VALUES (?,'pyramidal',?,'[]')", (i, json.dumps(widths)))
                        recorder.db.execute("INSERT INTO run_metrics(run_id,total_generated,completed,unique_faulty_neurons,updated_at) "
                                            "VALUES(?,1,1,3,'2026')", (i,))
                        config = dict(factor="Базовая конфигурация" if links == 3 else "Число связей", links=links)
                        stats = dict(inputs=[[1, 1, 0]], outputs=[1], protected_outputs=protected)
                        recorder.db.execute("INSERT INTO study_runs VALUES(?,?,?,?,?)",
                                            (i, str(i), 1, json.dumps(config), json.dumps(stats)))
                    recorder.db.commit()
            with gui_window(Path(tmp) / "simulation.sqlite") as win:
                panel = win.analytics_panel
                panel.refresh()
                self.assertEqual(panel.source.count(), 3)
                self.assertEqual([r["run_id"] for r in panel.chart.records], [3, 2, 1])
                self.assertEqual(panel.selection[0]["links"], 4)
                self.assertEqual(panel.selection[0]["survival_rate"], 0.5)
                with panel._database() as db, self.assertRaises(sqlite3.OperationalError):
                    db.execute("CREATE TABLE write_test(id INTEGER)")
                panel.include_flat.click()
                self.assertEqual(len(panel.selection), 4)
                panel.include_flat.click()
                panel.tree.setCurrentItem(panel.tree.topLevelItem(1))
                self.assertEqual(panel.chart.axis, "links")
                self.assertEqual({r["links"] for r in panel.chart.records}, {2, 3, 4})
                self.assertIn("100.00%", panel.link_summary.text())
                panel.source.setCurrentIndex(1)
                self.assertEqual(panel.selection[-1]["vulnerable"], 14)
                panel.source.setCurrentIndex(2)
                self.assertFalse(panel.selection)
                self.assertFalse(panel.btn_export.isEnabled())
                self.assertEqual(win.analytics.db.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 0)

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
            panel.axis.setCurrentIndex(panel.axis.findData("tick_probability"))
            self.assertFalse(panel.chart.records)
            self.assertTrue(panel.selection)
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
