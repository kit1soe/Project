import gc
import json
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog, QPushButton

from archive_view import SURVIVAL_METRIC
from experiment_archive import CALIBRATION
from models import PlayState
from tests.test_simulation import gui_window


class TestGuiRegressions(unittest.TestCase):
    def test_topology_change_uses_routing_mode_restored_by_rewind(self):
        for topology in ("pyramid", "rhombus"):
            with self.subTest(topology=topology), gui_window() as win:
                win.spin_n.setValue(1)
                for _ in range(3):
                    win.btn_next.click()

                win.timeline_slider.setValue(2)
                win.combo_mode.setCurrentIndex(win.combo_mode.findData(True))
                win.btn_next.click()
                self.assertTrue(win.arch.return_to_origin)

                win.timeline_slider.setValue(1)
                self.assertFalse(win.arch.return_to_origin)
                self.assertFalse(win.combo_mode.currentData())

                win.combo_topo.setCurrentIndex(win.combo_topo.findData(topology))
                self.assertFalse(win.arch.return_to_origin)
                self.assertFalse(win.combo_mode.currentData())

    def test_settings_dialog_can_be_reopened(self):
        with gui_window() as win:
            button = next(button for button in win.findChildren(QPushButton)
                          if button.text() == "Параметры")
            gc.collect()
            button.click()
            dialog = next(dialog for dialog in win.findChildren(QDialog)
                          if dialog.windowTitle() == "Параметры симуляции")
            self.assertTrue(dialog.isVisible())
            dialog.reject()
            self.assertFalse(dialog.isVisible())
            button.click()
            self.assertTrue(dialog.isVisible())
            dialog.reject()

    def test_archive_recalculates_once_per_group_and_restores_axis(self):
        with gui_window() as win:
            db = win.analytics.db
            config = json.dumps(dict(factor=CALIBRATION, per_input=100_000))
            for probability in (1e-5, 1e-7):
                run_id = db.execute(
                    """INSERT INTO runs(created_at,finished_at,architecture,topology_json,failure_mode,failure_probability)
                       VALUES('2026','2026','matrix16','{"type":"matrix16","rows":16,"cols":8}','per_tick',?)""",
                    (probability,),
                ).lastrowid
                db.execute(
                    "INSERT INTO run_metrics(run_id,total_generated,completed,unique_faulty_neurons,updated_at) "
                    "VALUES(?,1,1,1,'2026')", (run_id,),
                )
                db.execute("INSERT INTO study_runs VALUES(?,?,?,?,?)",
                           (run_id, str(probability), 1, config, '{"inputs":[],"outputs":[]}'))

            panel = win.analytics_panel
            panel.refresh()
            root = panel.tree.topLevelItem(0)
            calibration = root.child(0).child(4).child(0)
            panel.axis.setCurrentIndex(panel.axis.findData("layers"))
            previous_metric = panel.chart.metric_index

            with patch.object(panel, "_update_chart_status", wraps=panel._update_chart_status) as update:
                for index in range(calibration.childCount()):
                    update.reset_mock()
                    group = calibration.child(index)
                    panel.tree.setCurrentItem(group)
                    update.assert_called_once_with()
                    self.assertEqual((panel.chart.metric_index, panel.chart.axis),
                                     (SURVIVAL_METRIC, "tick_probability"))
                    probability = float(group.data(0, Qt.UserRole)[-1])
                    self.assertEqual([row["tick_probability"] for row in panel.chart.records], [probability])

                update.reset_mock()
                panel.tree.setCurrentItem(root)
                update.assert_called_once_with()
                self.assertEqual((panel.chart.metric_index, panel.chart.axis), (previous_metric, "layers"))

    def test_play_state_stops_timer_without_recording_reset_as_play_state(self):
        with gui_window() as win, patch.object(win.analytics, "record_action") as record_action:
            win.btn_play.click()
            self.assertTrue(win.timer.isActive())
            win.btn_play.click()
            self.assertFalse(win.timer.isActive())
            record_action.assert_called_with(win.arch, "play_state", {"state": "PAUSED"})

            win.btn_play.click()
            self.assertTrue(win.timer.isActive())
            record_action.reset_mock()
            win.btn_reset.click()
            self.assertFalse(win.timer.isActive())
            self.assertEqual(win.ctrl.state, PlayState.STOPPED)
            self.assertFalse(any(call.args[1] == "play_state" for call in record_action.call_args_list))
