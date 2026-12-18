import json
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from analytics_db import AnalyticsRecorder
from analytics_report import generate_report, load_report_data
from experiment_archive import load_experiments
from topologies import Matrix16Architecture


class TestExperimentArchive(unittest.TestCase):
    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.recorder = self.enterContext(AnalyticsRecorder(directory / "archive.sqlite"))

    def record_matrix(self, *, transit_enabled=False):
        arch = Matrix16Architecture(
            rows=12, input_request_limits=[1] + [0] * 7, connection_count=2,
            transit_enabled=transit_enabled,
        )
        arch.fast_forward_to_end()
        return self.recorder.start_run(arch)

    def test_manual_run_uses_transit_flag_from_topology(self):
        self.record_matrix(transit_enabled=True)

        run, = load_experiments(self.recorder.db)
        self.assertEqual((run["method"], run["layers"], run["links"]), ("Транзит", 12, 2))
        self.assertIsNone(run["case_id"])

    def test_compact_run_uses_transit_flag_with_saved_links_and_widths(self):
        db = self.recorder.db
        run_id = self.record_matrix(transit_enabled=True)
        # У компактной серии геометрия для списка берётся из сводки и настроек.
        with db:
            db.execute(
                "INSERT INTO study_runs VALUES (?, ?, ?, ?, ?)",
                (run_id, "compact", 1, '{"links": 2}', '{"worked_neurons": 4}'),
            )

        run, = load_experiments(db)
        self.assertEqual((run["method"], run["layers"], run["links"]), ("Транзит", 12, 2))
        self.assertEqual((run["case_id"], run["worked_neurons"]), ("compact", 4))

    def test_old_run_without_transit_flag_or_saved_widths_uses_topology_dimensions(self):
        db = self.recorder.db
        run_id = self.record_matrix()
        with db:
            db.execute("DELETE FROM experiments WHERE id=?", (run_id,))
            db.execute(
                "UPDATE runs SET topology_json=? WHERE run_id=?",
                (json.dumps({"rows": 12, "cols": 8, "connection_count": 2}), run_id),
            )

        run, = load_experiments(db)
        self.assertEqual((run["method"], run["layers"], run["links"]), ("Обычный", 12, 2))
        self.assertEqual((run["input_count"], run["output_count"]), (8, 8))


class TestAnalyticsReport(unittest.TestCase):
    def test_missing_database_path_is_not_created(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing.sqlite"
            with self.assertRaises(sqlite3.OperationalError):
                load_report_data(path)
            self.assertFalse(path.exists())

    def test_existing_database_with_spaces_and_cyrillic_can_be_used_for_html_report(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "База данных #1%.sqlite"
            arch = Matrix16Architecture(rows=12, input_request_limits=[1] + [0] * 7)
            arch.fast_forward_to_end()
            with AnalyticsRecorder(path) as recorder:
                run_id = recorder.start_run(arch)

            data = load_report_data(str(path))
            run, = data["runs"]
            self.assertEqual((data["database_name"], run["run_id"]), (path.name, run_id))
            self.assertEqual(run["current"]["generated"], 1)

            html = generate_report(path).read_text(encoding="utf-8")
            self.assertTrue(html.startswith("<!doctype html>"))
            self.assertIn(path.name, html)
            self.assertIn(f'"run_id":{run_id}', html)

    def test_connection_is_closed_when_report_query_fails(self):
        with closing(sqlite3.connect(":memory:")) as db:
            with patch("analytics_report.sqlite3.connect", return_value=db):
                with self.assertRaises(sqlite3.OperationalError):
                    load_report_data("unused.sqlite")
            with self.assertRaises(sqlite3.ProgrammingError):
                db.execute("SELECT 1")
