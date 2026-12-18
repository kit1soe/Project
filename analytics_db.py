"""Persistent SQLite analytics for NS ADC simulation runs.

Manual runs store per-snapshot request and neuron data alongside run events.
Compact study runs store sampled tick counters, final neuron states, events
and aggregate metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from bisect import bisect_right
from collections import defaultdict
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    finished_at TEXT,
    architecture TEXT,
    topology_json TEXT NOT NULL,
    q_required INTEGER,
    routing_mode INTEGER,
    total_initial_requests INTEGER,
    single_use INTEGER,
    generation_ticks_json TEXT,
    generation_start_tick INTEGER DEFAULT 1,
    generation_period INTEGER DEFAULT 2,
    arrival_mode TEXT DEFAULT 'deterministic',
    arrival_rate REAL,
    arrival_seed INTEGER,
    random_q_enabled INTEGER DEFAULT 0,
    random_q_min INTEGER,
    random_q_max INTEGER,
    random_q_seed INTEGER,
    app_version TEXT,
    experiment_name TEXT,
    failure_mode TEXT,
    failure_target_count INTEGER DEFAULT 0,
    failure_probability REAL DEFAULT 1.0,
    failure_seed INTEGER
);

-- Сводка эксперимента по образцу куратора. Массивы хранятся как JSON-текст,
-- поскольку SQLite не имеет типа integer[]. id совпадает с runs.run_id.
CREATE TABLE IF NOT EXISTS experiments (
    id INTEGER PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    architecture_type TEXT NOT NULL,
    r_width TEXT NOT NULL,
    number_of_disconnected_input_streams TEXT NOT NULL,
    number_of_application_completed INTEGER NOT NULL DEFAULT 0,
    number_of_application_dropped INTEGER NOT NULL DEFAULT 0,
    number_of_malfunctioning_neurons INTEGER NOT NULL DEFAULT 0,
    name_file_log TEXT
);

CREATE TABLE IF NOT EXISTS study_runs (
    run_id INTEGER PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    case_id TEXT NOT NULL,
    repetition INTEGER NOT NULL,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    UNIQUE (case_id, repetition)
);

CREATE TABLE IF NOT EXISTS ticks (
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    history_index INTEGER NOT NULL,
    tick INTEGER NOT NULL,
    is_current INTEGER NOT NULL DEFAULT 0,
    active_count INTEGER,
    completed_count INTEGER,
    rejected_count INTEGER,
    total_generated INTEGER,
    next_input_idx INTEGER,
    snapshot_json TEXT NOT NULL,
    PRIMARY KEY (run_id, history_index)
);

CREATE TABLE IF NOT EXISTS events (
    event_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    history_index INTEGER NOT NULL,
    tick INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    message TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS requests (
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    history_index INTEGER NOT NULL,
    request_id INTEGER NOT NULL,
    created_tick INTEGER,
    completed_tick INTEGER,
    status TEXT,
    status_code TEXT,
    q_required INTEGER,
    q_remaining INTEGER,
    service_time INTEGER,
    remaining_service_time INTEGER,
    origin_row INTEGER,
    origin_col INTEGER,
    path_json TEXT,
    transit_path_json TEXT DEFAULT '[]',
    color TEXT,
    rejection_reason TEXT,
    PRIMARY KEY (run_id, history_index, request_id)
);

CREATE TABLE IF NOT EXISTS neuron_states (
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    history_index INTEGER NOT NULL,
    tick INTEGER NOT NULL,
    row INTEGER NOT NULL,
    col INTEGER NOT NULL,
    state TEXT,
    state_code TEXT,
    is_operational INTEGER,
    pending_fault INTEGER,
    input_stream_enabled INTEGER DEFAULT 1,
    remaining_time INTEGER,
    q_stage INTEGER,
    request_id INTEGER,
    transit_request_id INTEGER,
    processed_requests_count INTEGER,
    unprocessed_requests_count INTEGER,
    trail_request_id INTEGER,
    has_computed INTEGER,
    PRIMARY KEY (run_id, history_index, row, col)
);

CREATE TABLE IF NOT EXISTS topology_nodes (
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    row INTEGER NOT NULL,
    col INTEGER NOT NULL,
    label TEXT,
    x REAL,
    y REAL,
    metadata_json TEXT NOT NULL,
    PRIMARY KEY (run_id, row, col)
);

CREATE TABLE IF NOT EXISTS topology_edges (
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    edge_index INTEGER NOT NULL,
    from_row INTEGER,
    from_col INTEGER,
    to_row INTEGER,
    to_col INTEGER,
    edge_type TEXT,
    color TEXT,
    metadata_json TEXT NOT NULL,
    PRIMARY KEY (run_id, edge_index)
);

CREATE TABLE IF NOT EXISTS actions (
    action_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    history_index INTEGER,
    tick INTEGER,
    action_type TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS fault_events (
    fault_event_id INTEGER PRIMARY KEY,
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    history_index INTEGER NOT NULL,
    tick INTEGER NOT NULL,
    event_kind TEXT NOT NULL,
    row INTEGER,
    col INTEGER,
    message TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS request_metrics (
    run_id INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    history_index INTEGER NOT NULL,
    request_id INTEGER NOT NULL,
    status_code TEXT,
    created_tick INTEGER,
    completed_tick INTEGER,
    duration_ticks INTEGER,
    service_time INTEGER,
    waiting_ticks INTEGER,
    path_length INTEGER,
    reroute_count INTEGER,
    faulted_nodes_count INTEGER,
    faulted_nodes_json TEXT,
    rejection_reason TEXT,
    PRIMARY KEY (run_id, history_index, request_id)
);

CREATE TABLE IF NOT EXISTS run_metrics (
    run_id INTEGER PRIMARY KEY REFERENCES runs(run_id) ON DELETE CASCADE,
    history_index INTEGER,
    measured_tick INTEGER,
    total_generated INTEGER DEFAULT 0,
    completed INTEGER DEFAULT 0,
    rejected INTEGER DEFAULT 0,
    active_peak INTEGER DEFAULT 0,
    total_ticks INTEGER DEFAULT 0,
    event_count INTEGER DEFAULT 0,
    fault_event_count INTEGER DEFAULT 0,
    unique_faulty_neurons INTEGER DEFAULT 0,
    planned_faults INTEGER DEFAULT 0,
    applied_faults INTEGER DEFAULT 0,
    success_rate REAL DEFAULT 0,
    completed_with_faults INTEGER DEFAULT 0,
    mean_duration_ticks REAL,
    p50_duration_ticks REAL,
    p95_duration_ticks REAL,
    mean_path_length REAL,
    mean_reroute_count REAL,
    throughput_per_tick REAL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ticks_run_order ON ticks(run_id, history_index);
CREATE INDEX IF NOT EXISTS idx_events_run_tick ON events(run_id, tick);
CREATE INDEX IF NOT EXISTS idx_events_run_type ON events(run_id, event_type);
CREATE INDEX IF NOT EXISTS idx_neurons_run_address ON neuron_states(run_id, row, col);
CREATE INDEX IF NOT EXISTS idx_actions_run_tick ON actions(run_id, tick);
CREATE INDEX IF NOT EXISTS idx_fault_events_run_tick ON fault_events(run_id, tick);
CREATE INDEX IF NOT EXISTS idx_request_metrics_run_status ON request_metrics(run_id, status_code);
"""


def _plain(value: Any) -> Any:
    """Convert model objects and enums to JSON-friendly values."""
    if is_dataclass(value):
        return _plain(asdict(value))
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "value") and not isinstance(value, (str, int, float, bool)):
        return _plain(value.value)
    if hasattr(value, "__dict__"):
        return {k: _plain(v) for k, v in vars(value).items() if not k.startswith("_")}
    return value


def _json(value: Any) -> str:
    return json.dumps(_plain(value), ensure_ascii=False, separators=(",", ":"))


def _address(value: Any) -> tuple[Optional[int], Optional[int]]:
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        return value[0], value[1]
    return None, None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _layer_widths(topology: dict[str, Any]) -> list[int]:
    """Количество узлов в каждом слое в порядке сверху вниз."""
    counts: dict[int, int] = {}
    for node in topology.get("nodes", []):
        row = node.get("row")
        if row is None:
            row, _ = _address(node.get("address"))
        if row is not None:
            index = int(row)
            counts[index] = counts.get(index, 0) + 1
    return [counts[row] for row in sorted(counts)]


def _connect(path: str | Path) -> sqlite3.Connection:
    connection = sqlite3.connect(Path(path))
    try:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        with connection:
            connection.executescript("BEGIN;\n" + SCHEMA)
            _migrate_columns(connection)
    except Exception:
        connection.close()
        raise
    return connection


def _migrate_columns(connection: sqlite3.Connection) -> None:
    existing_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(runs)").fetchall()
    }
    for column, declaration in {
        "experiment_name": "TEXT",
        "failure_mode": "TEXT",
        "failure_target_count": "INTEGER DEFAULT 0",
        "failure_probability": "REAL DEFAULT 1.0",
        "failure_seed": "INTEGER",
        "arrival_mode": "TEXT DEFAULT 'deterministic'",
        "arrival_rate": "REAL",
        "arrival_seed": "INTEGER",
        "generation_start_tick": "INTEGER DEFAULT 1",
        "generation_period": "INTEGER DEFAULT 2",
        "random_q_enabled": "INTEGER DEFAULT 0",
        "random_q_min": "INTEGER",
        "random_q_max": "INTEGER",
        "random_q_seed": "INTEGER",
    }.items():
        if column not in existing_columns:
            connection.execute(f"ALTER TABLE runs ADD COLUMN {column} {declaration}")
    if {"generation_start_tick", "generation_period"} - existing_columns:
        # Нерегулярное расписание и пуассоновский поток не имеют единого периода.
        connection.execute(
            "UPDATE runs SET generation_start_tick=NULL, generation_period=NULL "
            "WHERE arrival_mode='poisson' OR "
            "(generation_ticks_json IS NOT NULL AND generation_ticks_json <> 'null')"
        )
    request_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(requests)").fetchall()
    }
    if "transit_path_json" not in request_columns:
        connection.execute("ALTER TABLE requests ADD COLUMN transit_path_json TEXT DEFAULT '[]'")
    if "status_code" not in request_columns:
        connection.execute("ALTER TABLE requests ADD COLUMN status_code TEXT")
        connection.execute(
            "UPDATE requests SET status_code='COMPLETED' WHERE status LIKE '%Завершена%' OR status LIKE '%COMPLETED%'"
        )
        connection.execute(
            "UPDATE requests SET status_code='REJECTED' WHERE status LIKE '%Отказ%' OR status LIKE '%REJECTED%'"
        )
        connection.execute(
            "UPDATE requests SET status_code='IN_PROGRESS' WHERE status_code IS NULL AND status LIKE '%обработ%'"
        )
    connection.execute("CREATE INDEX IF NOT EXISTS idx_requests_run_status ON requests(run_id, status_code)")
    neuron_columns = {
        row[1] for row in connection.execute("PRAGMA table_info(neuron_states)").fetchall()
    }
    if "input_stream_enabled" not in neuron_columns:
        connection.execute("ALTER TABLE neuron_states ADD COLUMN input_stream_enabled INTEGER DEFAULT 1")
    if "transit_request_id" not in neuron_columns:
        connection.execute("ALTER TABLE neuron_states ADD COLUMN transit_request_id INTEGER")


class AnalyticsRecorder:
    """Write live simulation state into a durable SQLite database."""

    def __init__(self, db_path: str | Path, *, replace: bool = False):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.db = _connect(self.db_path)
        self.run_id: Optional[int] = None
        self._draft_metadata: Optional[dict[str, Any]] = None
        self._draft_actions: list[tuple[Any, ...]] = []
        self._run_topology: dict[str, Any] = {}
        self._last_snapshot = None
        try:
            if replace:
                self.clear()
            else:
                with self.db:
                    self._backfill_legacy_metrics()
                    self._backfill_experiments()
        except Exception:
            self.db.close()
            raise

    def _backfill_experiments(self) -> None:
        """Добавить сводки существующих запусков, не меняя их историю."""
        runs = self.db.execute(
            "SELECT run_id,architecture,topology_json FROM runs "
            "WHERE NOT EXISTS (SELECT 1 FROM experiments WHERE experiments.id=runs.run_id)"
        ).fetchall()
        for run in runs:
            run_id = int(run["run_id"])
            try:
                topology = json.loads(run["topology_json"] or "{}")
            except (TypeError, json.JSONDecodeError):
                topology = {}
            snapshot = self.db.execute(
                "SELECT history_index,completed_count,rejected_count FROM ticks "
                "WHERE run_id=? AND is_current=1 ORDER BY history_index DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if snapshot:
                neurons = self.db.execute(
                    "SELECT row,col,state_code,is_operational,input_stream_enabled FROM neuron_states "
                    "WHERE run_id=? AND history_index=? ORDER BY row,col",
                    (run_id, snapshot["history_index"]),
                ).fetchall()
                disconnected = [
                    int(not bool(n["input_stream_enabled"])) for n in neurons if int(n["row"]) == 0
                ]
                faulty = sum(
                    1 for n in neurons if int(n["row"]) != 0 and not bool(n["is_operational"])
                )
                completed = int(snapshot["completed_count"] or 0)
                rejected = int(snapshot["rejected_count"] or 0)
            else:
                disconnected, faulty, completed, rejected = [], 0, 0, 0
            if not disconnected:
                disconnected = [0 for node in topology.get("nodes", []) if node.get("is_input")]
            self.db.execute(
                "INSERT OR IGNORE INTO experiments "
                "(id,architecture_type,r_width,number_of_disconnected_input_streams,"
                "number_of_application_completed,number_of_application_dropped,"
                "number_of_malfunctioning_neurons,name_file_log) VALUES(?,?,?,?,?,?,?,?)",
                (run_id, topology.get("type") or run["architecture"] or "unknown", _json(_layer_widths(topology)),
                 _json(disconnected), completed, rejected, faulty, None),
            )

    def _backfill_legacy_metrics(self) -> None:
        """Fill derived tables for runs written by the previous recorder version."""
        run_rows = self.db.execute(
            "SELECT r.run_id, r.failure_target_count FROM runs r "
            "WHERE NOT EXISTS (SELECT 1 FROM run_metrics m WHERE m.run_id=r.run_id) ORDER BY r.run_id"
        ).fetchall()
        for run_row in run_rows:
            run_id = int(run_row[0])
            current = self.db.execute(
                "SELECT history_index,tick,total_generated,completed_count,rejected_count FROM ticks "
                "WHERE run_id=? AND is_current=1 ORDER BY history_index DESC LIMIT 1",
                (run_id,),
            ).fetchone()
            if not current:
                continue
            history_index = int(current[0])
            existing = self.db.execute(
                "SELECT COUNT(*) FROM request_metrics WHERE run_id=? AND history_index=?",
                (run_id, history_index),
            ).fetchone()[0]
            if not existing:
                requests = self.db.execute(
                    "SELECT * FROM requests WHERE run_id=? AND history_index=?",
                    (run_id, history_index),
                ).fetchall()
                for request in requests:
                    try:
                        path = json.loads(request["path_json"] or "[]")
                    except (TypeError, json.JSONDecodeError):
                        path = []
                    created = request["created_tick"]
                    completed = request["completed_tick"]
                    duration = int(completed - created) if created is not None and completed is not None else None
                    service_time = request["service_time"]
                    self.db.execute(
                        """
                        INSERT OR IGNORE INTO request_metrics(
                            run_id,history_index,request_id,status_code,created_tick,completed_tick,
                            duration_ticks,service_time,waiting_ticks,path_length,reroute_count,
                            faulted_nodes_count,faulted_nodes_json,rejection_reason
                        ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                        """,
                        (
                            run_id, history_index, request["request_id"], request["status_code"],
                            created, completed, duration, service_time,
                            max(0, duration - service_time) if duration is not None and service_time is not None else None,
                            len(path), max(0, len(path) - int(request["q_required"] or 0)),
                            0, "[]", request["rejection_reason"],
                        ),
                    )

            request_metrics = self.db.execute(
                "SELECT * FROM request_metrics WHERE run_id=? AND history_index=?",
                (run_id, history_index),
            ).fetchall()
            durations = [float(row["duration_ticks"]) for row in request_metrics if row["duration_ticks"] is not None]
            paths = [float(row["path_length"]) for row in request_metrics if row["path_length"] is not None]
            reroutes = [float(row["reroute_count"]) for row in request_metrics if row["reroute_count"] is not None]
            generated = int(current[2] or 0)
            completed = int(current[3] or 0)
            rejected = int(current[4] or 0)
            active_peak = self.db.execute("SELECT COALESCE(MAX(active_count),0) FROM ticks WHERE run_id=?", (run_id,)).fetchone()[0]
            faulty_now = self.db.execute(
                "SELECT COUNT(*) FROM neuron_states WHERE run_id=? AND history_index=? AND state_code='FAULTY'",
                (run_id, history_index),
            ).fetchone()[0]
            completed_with_faults = sum(
                1 for row in request_metrics
                if row["status_code"] == "COMPLETED" and int(row["faulted_nodes_count"] or 0) > 0
            )
            faults = self._fault_events(run_id, history_index)
            self.db.execute(
                """
                INSERT INTO run_metrics(
                    run_id,history_index,measured_tick,total_generated,completed,rejected,active_peak,
                    total_ticks,event_count,fault_event_count,unique_faulty_neurons,planned_faults,
                    applied_faults,success_rate,completed_with_faults,mean_duration_ticks,
                    p50_duration_ticks,p95_duration_ticks,mean_path_length,mean_reroute_count,
                    throughput_per_tick,updated_at
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    run_id, history_index, int(current[1] or 0), generated, completed, rejected,
                    int(active_peak or 0),
                    self.db.execute("SELECT COUNT(*) FROM ticks WHERE run_id=?", (run_id,)).fetchone()[0],
                    self.db.execute("SELECT COUNT(*) FROM events WHERE run_id=?", (run_id,)).fetchone()[0],
                    len(faults), int(faulty_now or 0), int(run_row["failure_target_count"] or 0),
                    sum(fault["activated"] for fault in faults),
                    round(completed * 100.0 / generated, 3) if generated else 0.0,
                    completed_with_faults,
                    round(sum(durations) / len(durations), 3) if durations else None,
                    self._percentile(durations, 0.5), self._percentile(durations, 0.95),
                    round(sum(paths) / len(paths), 3) if paths else None,
                    round(sum(reroutes) / len(reroutes), 3) if reroutes else None,
                    round(completed / max(1, int(current[1] or 0)), 3), _now(),
                ),
            )

    def clear(self) -> None:
        """Remove recorded data while keeping the schema."""
        with self.db:
            for table in (
                "study_runs", "experiments", "run_metrics", "request_metrics", "fault_events", "actions",
                "topology_edges", "topology_nodes", "neuron_states", "requests", "events", "ticks", "runs",
            ):
                self.db.execute(f"DELETE FROM {table}")

    def prepare_run(self, metadata: dict[str, Any]) -> None:
        """Открыть конфигурацию без записи в базу до первой заявки."""
        self.run_id = None
        self._draft_metadata = dict(metadata)
        self._draft_actions.clear()
        self._last_snapshot = None

    def save_study_run(self, case_id: str, repetition: int, config: dict, arch: Any,
                       stats: dict, samples: list[tuple]) -> int:
        """Один завершённый повтор целиком или ни одной строки."""
        if not arch.is_finished() or arch.total_generated != arch.completed_count + arch.rejected_count:
            raise ValueError("Нельзя записать незаконченный повтор как завершённый")
        previous = self.run_id, self._run_topology
        topology = _plain(arch.get_topology_info())
        total, tick = arch.total_generated, arch.current_tick
        name = f"{config['factor']} · {case_id[:8]} · повтор {repetition}"
        try:
            with self.db:
                self.run_id = self._insert_run(arch, topology, topology["type"], {"experiment_name": name})
                self._run_topology = topology
                self.db.execute("INSERT INTO study_runs VALUES(?,?,?,?,?)",
                                (self.run_id, case_id, repetition, _json(config), _json(stats)))
                self._write_topology(topology)
                self.db.executemany(
                    """INSERT INTO ticks(run_id,history_index,tick,is_current,active_count,completed_count,
                       rejected_count,total_generated,next_input_idx,snapshot_json) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                    ((self.run_id, t, t, int(t == tick), n - done - lost, done, lost, n, n, _json({"faulty": faulty}))
                     for t, n, done, lost, faulty in samples),
                )
                self._write_neurons(arch, tick, tick)
                for event in arch.logs:
                    self._write_events(SimpleNamespace(new_logs=[event]), event["tick"], event["tick"])
                self._refresh_experiment(arch, arch, None)
                durations = stats["durations"]
                ordered = sorted(durations)
                cumulative = list(accumulate(durations[t] for t in ordered))

                def percentile(fraction):
                    # Линейная интерполяция, как в _percentile, по частотам длительностей.
                    position = (total - 1) * fraction
                    low = ordered[bisect_right(cumulative, int(position))]
                    high = ordered[bisect_right(cumulative, min(int(position) + 1, total - 1))]
                    return round(low + (high - low) * (position % 1), 3)

                self.db.execute(
                    """INSERT INTO run_metrics(run_id,history_index,measured_tick,total_generated,completed,
                       rejected,active_peak,total_ticks,event_count,fault_event_count,unique_faulty_neurons,
                       planned_faults,applied_faults,success_rate,completed_with_faults,mean_duration_ticks,p50_duration_ticks,
                       p95_duration_ticks,mean_path_length,mean_reroute_count,throughput_per_tick,updated_at)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (self.run_id, tick, tick, total, arch.completed_count, arch.rejected_count, stats["active_peak"],
                     tick, len(arch.logs), sum(e["type"] == "FAULT" for e in arch.logs), samples[-1][-1],
                     stats["initial_count"], samples[-1][-1], 100 * arch.completed_count / total,
                     stats["completed_with_faults"],
                     sum(t*n for t, n in durations.items()) / total, percentile(.5), percentile(.95),
                     stats["path_length"] / total, stats["reroutes"] / total, arch.completed_count / tick, _now()),
                )
                self.db.execute("UPDATE runs SET finished_at=? WHERE run_id=?", (_now(), self.run_id))
        except Exception:
            self.run_id, self._run_topology = previous
            raise
        self._last_snapshot = None
        return self.run_id

    def start_run(
        self,
        architecture: Any,
        *,
        label: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        """Create a new run and persist its initial topology and snapshot."""
        topology = _plain(architecture.get_topology_info())
        architecture_name = label or topology.get("type") or type(architecture).__name__
        previous_run, previous_topology = self.run_id, self._run_topology
        try:
            with self.db:
                self.run_id = self._insert_run(architecture, topology, architecture_name, metadata or {})
                self._run_topology = topology
                self._write_topology(topology)
                if self._draft_metadata is not None:
                    for index, snapshot in enumerate(architecture.history[:architecture.current_history_index]):
                        self._write_events(snapshot, index, snapshot.tick)
                if self._draft_actions:
                    self.db.executemany(
                        "INSERT INTO actions(run_id,history_index,tick,action_type,payload_json,created_at) VALUES(?,?,?,?,?,?)",
                        [(self.run_id, *action) for action in self._draft_actions],
                    )
                snapshot = self._write_snapshot(architecture, "run_start", None)
        except Exception:
            self.run_id, self._run_topology = previous_run, previous_topology
            raise
        self._draft_metadata = None
        self._draft_actions.clear()
        self._last_snapshot = snapshot
        return self.run_id

    def _insert_run(
        self, architecture: Any, topology: dict[str, Any], architecture_name: str, metadata: dict[str, Any],
    ) -> int:
        process = getattr(architecture, "tick_faults", None)
        if process:
            metadata = dict(metadata, failure_mode="per_tick", failure_probability=process.probability,
                            failure_seed=process.seed, failure_target_count=process.sample_size or 0)
        periodic_arrivals = (
            getattr(architecture, "arrival_mode", "deterministic") == "deterministic"
            and getattr(architecture, "generation_ticks", None) is None
        )
        cursor = self.db.execute(
            """
            INSERT INTO runs(
                created_at, architecture, topology_json, q_required, routing_mode,
                total_initial_requests, single_use, generation_ticks_json, generation_start_tick, generation_period,
                arrival_mode, arrival_rate, arrival_seed,
                random_q_enabled, random_q_min, random_q_max, random_q_seed, app_version,
                experiment_name, failure_mode, failure_target_count, failure_probability, failure_seed
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                _now(),
                architecture_name,
                _json(topology),
                getattr(architecture, "q_required", None),
                int(bool(getattr(architecture, "return_to_origin", True))),
                getattr(architecture, "total_initial_requests", None),
                int(bool(getattr(architecture, "single_use", False))),
                _json(getattr(architecture, "generation_ticks", None)),
                getattr(architecture, "generation_start_tick", 1) if periodic_arrivals else None,
                getattr(architecture, "generation_period", 2) if periodic_arrivals else None,
                getattr(architecture, "arrival_mode", "deterministic"),
                getattr(architecture, "arrival_rate", None),
                getattr(architecture, "arrival_seed", None),
                int(bool(getattr(architecture, "random_q_enabled", False))),
                getattr(architecture, "random_q_min", None),
                getattr(architecture, "random_q_max", None),
                getattr(architecture, "random_q_seed", None),
                "ns-adc-analytics-v2",
                metadata.get("experiment_name", architecture_name),
                metadata.get("failure_mode", "none"),
                metadata.get("failure_target_count", 0),
                metadata.get("failure_probability", 1.0),
                metadata.get("failure_seed"),
            ),
        )
        return int(cursor.lastrowid)

    def update_run_metadata(self, **fields: Any) -> None:
        """Update experiment and failure parameters for the active run."""
        allowed = {
            "experiment_name", "failure_mode", "failure_target_count",
            "failure_probability", "failure_seed",
            "generation_start_tick", "generation_period",
        }
        updates = {key: value for key, value in fields.items() if key in allowed}
        if not updates:
            return
        if self.run_id is None:
            if self._draft_metadata is not None:
                self._draft_metadata.update(updates)
            return
        assignments = ", ".join(f"{key}=?" for key in updates)
        with self.db:
            self.db.execute(f"UPDATE runs SET {assignments} WHERE run_id=?", (*updates.values(), self.run_id))
            if "failure_target_count" in updates:
                self.db.execute(
                    "UPDATE run_metrics SET planned_faults=? WHERE run_id=?",
                    (updates["failure_target_count"], self.run_id),
                )

    def _write_topology(self, topology: dict[str, Any]) -> None:
        if self.run_id is None:
            return
        for node in topology.get("nodes", []):
            row, col = _address(node.get("address"))
            if row is None or col is None:
                continue
            metadata = {k: v for k, v in node.items() if k not in {"address", "label", "x", "y"}}
            self.db.execute(
                """
                INSERT OR REPLACE INTO topology_nodes
                (run_id,row,col,label,x,y,metadata_json) VALUES(?,?,?,?,?,?,?)
                """,
                (self.run_id, row, col, node.get("label"), node.get("x"), node.get("y"), _json(metadata)),
            )
        for edge_index, edge in enumerate(topology.get("edges", [])):
            from_row, from_col = _address(edge.get("from"))
            to_row, to_col = _address(edge.get("to"))
            metadata = {k: v for k, v in edge.items() if k not in {"from", "to", "type", "color"}}
            self.db.execute(
                """
                INSERT OR REPLACE INTO topology_edges
                (run_id,edge_index,from_row,from_col,to_row,to_col,edge_type,color,metadata_json)
                VALUES(?,?,?,?,?,?,?,?,?)
                """,
                (
                    self.run_id, edge_index, from_row, from_col, to_row, to_col,
                    edge.get("type"), edge.get("color"), _json(metadata),
                ),
            )

    def record_action(
        self,
        architecture: Any,
        action_type: str,
        payload: Optional[dict[str, Any]] = None,
    ) -> None:
        action = (
            getattr(architecture, "current_history_index", None),
            getattr(architecture, "current_tick", None),
            action_type, _json(payload or {}), _now(),
        )
        if self.run_id is None:
            if self._draft_metadata is not None:
                self._draft_actions.append(action)
                return
            self.start_run(architecture)
        with self.db:
            self.db.execute(
                "INSERT INTO actions(run_id,history_index,tick,action_type,payload_json,created_at) VALUES(?,?,?,?,?,?)",
                (self.run_id, *action),
            )

    def record_snapshot(
        self,
        architecture: Any,
        *,
        action_type: Optional[str] = None,
        payload: Optional[dict[str, Any]] = None,
    ) -> None:
        """Upsert the current history branch and all detailed state tables."""
        if self.run_id is None:
            if self._draft_metadata is not None and not architecture.total_generated:
                if action_type:
                    self.record_action(architecture, action_type, payload)
                return
            pending_action = action_type and self._draft_metadata is not None
            if pending_action:
                self.record_action(architecture, action_type, payload)
            try:
                self.start_run(architecture, metadata=self._draft_metadata)
            except Exception:
                if pending_action:
                    self._draft_actions.pop()
                raise
            return
        with self.db:
            snapshot = self._write_snapshot(architecture, action_type, payload)
        if snapshot is not None:
            self._last_snapshot = snapshot

    def _write_snapshot(self, architecture: Any, action_type: Optional[str], payload: Optional[dict[str, Any]]) -> Any:
        history = getattr(architecture, "history", [])
        history_index = int(getattr(architecture, "current_history_index", 0))
        if not history or history_index >= len(history):
            return

        snapshot = history[history_index]
        if snapshot is self._last_snapshot and action_type is None:
            return
        snapshot_data = _plain(snapshot)
        current_tick = int(getattr(snapshot, "tick", getattr(architecture, "current_tick", 0)))
        process = snapshot.tick_faults
        if process:
            self.db.execute(
                "UPDATE runs SET failure_mode='per_tick',failure_probability=?,failure_seed=?,failure_target_count=? WHERE run_id=?",
                (process.probability, process.seed, process.sample_size or 0, self.run_id),
            )
        elif self._last_snapshot is not None and self._last_snapshot.tick_faults:
            self.db.execute(
                "UPDATE runs SET failure_mode='none',failure_probability=NULL,failure_seed=NULL,failure_target_count=0 WHERE run_id=?",
                (self.run_id,),
            )

        last_index = self.db.execute(
            "SELECT MAX(history_index) FROM ticks WHERE run_id=?", (self.run_id,),
        ).fetchone()[0]
        if last_index is not None and last_index >= len(history):
            # В памяти будущее уже отброшено. Обычная перемотка оставляет его в архиве.
            for table in ("ticks", "events", "fault_events", "requests", "request_metrics", "neuron_states"):
                self.db.execute(
                    f"DELETE FROM {table} WHERE run_id=? AND history_index>=?", (self.run_id, len(history)),
                )

        self.db.execute("UPDATE ticks SET is_current=0 WHERE run_id=?", (self.run_id,))
        for table in ("events", "fault_events", "requests", "request_metrics", "neuron_states"):
            self.db.execute(
                f"DELETE FROM {table} WHERE run_id=? AND history_index=?",
                (self.run_id, history_index),
            )

        self.db.execute(
            """
            INSERT OR REPLACE INTO ticks(
                run_id,history_index,tick,is_current,active_count,completed_count,
                rejected_count,total_generated,next_input_idx,snapshot_json
            ) VALUES(?,?,?,?,?,?,?,?,?,?)
            """,
            (
                self.run_id,
                history_index,
                current_tick,
                1,
                getattr(snapshot, "active_count", None),
                getattr(snapshot, "completed_count", None),
                getattr(snapshot, "rejected_count", None),
                getattr(snapshot, "total_generated", None),
                getattr(snapshot, "next_input_idx", None),
                _json(snapshot_data),
            ),
        )

        self._write_events(snapshot, history_index, current_tick)

        for request in getattr(snapshot, "requests", []) or []:
            request_data = _plain(request)
            origin_row, origin_col = _address(getattr(request, "input_neuron_index", None))
            status = getattr(request, "status", None)
            self.db.execute(
                """
                INSERT OR REPLACE INTO requests(
                    run_id,history_index,request_id,created_tick,completed_tick,status,status_code,
                    q_required,q_remaining,service_time,remaining_service_time,origin_row,origin_col,
                    path_json,transit_path_json,color,rejection_reason
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    self.run_id,
                    history_index,
                    request_data.get("id"),
                    request_data.get("created_at_tick"),
                    request_data.get("completed_at_tick"),
                    getattr(status, "value", str(status) if status is not None else None),
                    getattr(status, "name", None),
                    request_data.get("q_required"),
                    request_data.get("q_remaining"),
                    request_data.get("service_time"),
                    request_data.get("remaining_service_time"),
                    origin_row,
                    origin_col,
                    _json(getattr(request, "path", [])),
                    _json(getattr(request, "transit_path", [])),
                    request_data.get("color"),
                    request_data.get("rejection_reason"),
                ),
            )

        self._write_neurons(architecture, history_index, current_tick)

        faults = self._fault_events(self.run_id, history_index)
        self._refresh_request_metrics(snapshot, history_index, architecture, faults)
        self._refresh_run_metrics(architecture, snapshot, history_index, faults)

        if action_type:
            self.db.execute(
                """
                INSERT INTO actions(run_id,history_index,tick,action_type,payload_json,created_at)
                VALUES(?,?,?,?,?,?)
                """,
                (self.run_id, history_index, current_tick, action_type, _json(payload or {}), _now()),
            )
        finished = bool(getattr(architecture, "is_finished", lambda: False)())
        log_name = self._write_experiment_log(architecture) if finished else None
        self._refresh_experiment(architecture, snapshot, log_name)
        self.db.execute("UPDATE runs SET finished_at=? WHERE run_id=?", (_now() if finished else None, self.run_id))
        return snapshot

    def _write_neurons(self, architecture, history_index, current_tick) -> None:
        for neuron in getattr(architecture, "all_neurons", lambda: [])():
            address = getattr(neuron, "address", (None, None))
            row, col = _address(address)
            if row is None or col is None:
                continue
            state = getattr(neuron, "state", None)
            current_request = getattr(neuron, "current_request", None)
            self.db.execute(
                """
                INSERT OR REPLACE INTO neuron_states(
                    run_id,history_index,tick,row,col,state,state_code,is_operational,pending_fault,input_stream_enabled,
                    remaining_time,q_stage,request_id,transit_request_id,processed_requests_count,
                    unprocessed_requests_count,trail_request_id,has_computed
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    self.run_id,
                    history_index,
                    current_tick,
                    row,
                    col,
                    getattr(state, "value", str(state) if state is not None else None),
                    getattr(state, "name", None),
                    int(bool(getattr(neuron, "is_operational", True))),
                    int(bool(getattr(neuron, "pending_fault", False))),
                    int(bool(getattr(neuron, "input_stream_enabled", True))),
                    getattr(neuron, "remaining_time", 0),
                    getattr(neuron, "q_stage", 0),
                    getattr(current_request, "id", None),
                    getattr(getattr(neuron, "transit_request", None), "id", None),
                    getattr(neuron, "processed_requests_count", 0),
                    getattr(neuron, "unprocessed_requests_count", 0),
                    getattr(neuron, "trail_request_id", None),
                    int(bool(getattr(neuron, "has_computed", False))),
                ),
            )

    def _write_events(self, snapshot: Any, history_index: int, current_tick: int) -> None:
        for event in getattr(snapshot, "new_logs", []) or []:
            event_type = str(event.get("type", "INFO"))
            message = str(event.get("msg", ""))
            event_tick = int(event.get("tick", current_tick))
            self.db.execute(
                "INSERT INTO events(run_id,history_index,tick,event_type,message) VALUES(?,?,?,?,?)",
                (self.run_id, history_index, event_tick, event_type, message),
            )
            if not event_type.startswith("FAULT"):
                continue
            if event_type == "FAULT_PLAN":
                event_kind = "planned"
                addresses = []
            else:
                lower = message.lower()
                if event_type == "FAULT_SKIP":
                    event_kind = "skipped"
                elif "отлож" in lower or "pending" in lower:
                    event_kind = "deferred"
                else:
                    event_kind = "activated" if event_type == "FAULT" else "fault"
                coordinates = re.findall(r"\((\d+)\s*,\s*(\d+)\)|\[(\d+)\s*,\s*(\d+)\]", message)
                addresses = [(int(r1 or r2), int(c1 or c2)) for r1, c1, r2, c2 in coordinates]
            self.db.executemany(
                "INSERT INTO fault_events(run_id,history_index,tick,event_kind,row,col,message) VALUES(?,?,?,?,?,?,?)",
                [(self.run_id, history_index, event_tick, event_kind, row, col, message)
                 for row, col in addresses or [(None, None)]],
            )

    def _write_experiment_log(self, architecture: Any) -> str:
        """Сохранить журнал завершённого запуска и вернуть путь относительно БД."""
        relative_path = Path("logs") / self.db_path.name / f"run_{self.run_id}_events.csv"
        path = self.db_path.parent / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        try:
            with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.DictWriter(handle, fieldnames=["tick", "type", "msg"])
                writer.writeheader()
                for event in getattr(architecture, "logs", []):
                    if int(event.get("tick", 0)) <= int(getattr(architecture, "current_tick", 0)):
                        writer.writerow({key: event.get(key, "") for key in ("tick", "type", "msg")})
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return relative_path.as_posix()

    def _refresh_experiment(self, architecture: Any, snapshot: Any, log_name: Optional[str]) -> None:
        topology = self._run_topology
        neurons = architecture.all_neurons()
        input_neurons = sorted((n for n in neurons if n.row == 0), key=lambda n: n.col)
        disconnected = [int(not n.input_stream_enabled) for n in input_neurons]
        faulty = sum(1 for n in neurons if n.row != 0 and not n.is_operational)
        self.db.execute(
            """
            INSERT INTO experiments(
                id,architecture_type,r_width,number_of_disconnected_input_streams,
                number_of_application_completed,number_of_application_dropped,
                number_of_malfunctioning_neurons,name_file_log
            ) VALUES(?,?,?,?,?,?,?,?)
            ON CONFLICT(id) DO UPDATE SET
                architecture_type=excluded.architecture_type,
                r_width=excluded.r_width,
                number_of_disconnected_input_streams=excluded.number_of_disconnected_input_streams,
                number_of_application_completed=excluded.number_of_application_completed,
                number_of_application_dropped=excluded.number_of_application_dropped,
                number_of_malfunctioning_neurons=excluded.number_of_malfunctioning_neurons,
                name_file_log=excluded.name_file_log
            """,
            (
                self.run_id,
                topology.get("type") or type(architecture).__name__,
                _json(_layer_widths(topology)),
                _json(disconnected),
                int(getattr(snapshot, "completed_count", 0)),
                int(getattr(snapshot, "rejected_count", 0)),
                faulty,
                log_name,
            ),
        )

    def _fault_events(self, run_id: int, history_index: int) -> list[sqlite3.Row]:
        # Ранее события плана и пропуска могли получить признак activated.
        return self.db.execute(
            """SELECT f.row,f.col,f.tick,f.event_kind='activated' AND EXISTS (
                   SELECT 1 FROM events e WHERE e.run_id=f.run_id AND e.history_index=f.history_index
                   AND e.tick=f.tick AND e.message=f.message AND e.event_type='FAULT'
               ) AS activated
               FROM fault_events f WHERE f.run_id=? AND f.history_index<=?""",
            (run_id, history_index),
        ).fetchall()

    def _refresh_request_metrics(
        self, snapshot: Any, history_index: int, architecture: Any, faults: list[sqlite3.Row],
    ) -> None:
        """Materialize per-request timing, routing and fault exposure metrics."""
        fault_ticks = defaultdict(list)
        for fault in faults:
            if fault["activated"] and fault["row"] is not None and fault["col"] is not None:
                fault_ticks[fault["row"], fault["col"]].append(fault["tick"])
        for request in getattr(snapshot, "requests", []) or []:
            request_data = _plain(request)
            status = getattr(request, "status", None)
            status_code = getattr(status, "name", None)
            path = [tuple(address) for address in getattr(request, "path", [])]
            created = request_data.get("created_at_tick")
            completed = request_data.get("completed_at_tick")
            duration = int(completed - created) if created is not None and completed is not None else None
            service_time = request_data.get("service_time")
            if getattr(architecture, "requires_output", False):
                reroutes = sum(source[1] != target[1] for source, target in zip(path, path[1:]))
                if duration is not None:
                    duration += 1
            else:
                reroutes = max(0, len(path) - int(request_data.get("q_required") or 0))
            waiting = request_data.get("waiting_ticks")
            if waiting is None and duration is not None and service_time is not None:
                waiting = max(0, duration - service_time)
            stopped = completed if completed is not None else snapshot.tick
            faulted_nodes = sorted({
                address for address in path
                if created is not None and any(created <= tick <= stopped for tick in fault_ticks.get(address, ()))
            })
            self.db.execute(
                """
                INSERT OR REPLACE INTO request_metrics(
                    run_id,history_index,request_id,status_code,created_tick,completed_tick,
                    duration_ticks,service_time,waiting_ticks,path_length,reroute_count,
                    faulted_nodes_count,faulted_nodes_json,rejection_reason
                ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                """,
                (
                    self.run_id,
                    history_index,
                    request_data.get("id"),
                    status_code,
                    created,
                    completed,
                    duration,
                    service_time,
                    waiting,
                    len(path),
                    reroutes,
                    len(faulted_nodes),
                    _json(faulted_nodes),
                    request_data.get("rejection_reason"),
                ),
            )

    @staticmethod
    def _percentile(values: list[float], percentile: float) -> Optional[float]:
        if not values:
            return None
        ordered = sorted(values)
        position = (len(ordered) - 1) * percentile
        lower = int(position)
        upper = min(lower + 1, len(ordered) - 1)
        fraction = position - lower
        return round(ordered[lower] + (ordered[upper] - ordered[lower]) * fraction, 3)

    def _refresh_run_metrics(
        self, architecture: Any, snapshot: Any, history_index: int, faults: list[sqlite3.Row],
    ) -> None:
        current_tick = int(getattr(snapshot, "tick", getattr(architecture, "current_tick", 0)))
        request_rows = self.db.execute(
            "SELECT * FROM request_metrics WHERE run_id=? AND history_index=?",
            (self.run_id, history_index),
        ).fetchall()
        durations = [float(row["duration_ticks"]) for row in request_rows if row["duration_ticks"] is not None]
        path_lengths = [float(row["path_length"]) for row in request_rows if row["path_length"] is not None]
        reroutes = [float(row["reroute_count"]) for row in request_rows if row["reroute_count"] is not None]
        completed_with_faults = sum(
            1 for row in request_rows
            if row["status_code"] == "COMPLETED" and int(row["faulted_nodes_count"] or 0) > 0
        )
        active_peak = self.db.execute(
            "SELECT COALESCE(MAX(active_count),0) FROM ticks WHERE run_id=? AND history_index<=?",
            (self.run_id, history_index),
        ).fetchone()[0]
        faulty_now = sum(
            1 for neuron in getattr(architecture, "all_neurons", lambda: [])()
            if getattr(getattr(neuron, "state", None), "name", None) == "FAULTY"
        )
        run = self.db.execute(
            "SELECT total_initial_requests,failure_target_count FROM runs WHERE run_id=?",
            (self.run_id,),
        ).fetchone()
        total_generated = int(getattr(snapshot, "total_generated", 0) or 0)
        completed = int(getattr(snapshot, "completed_count", 0) or 0)
        rejected = int(getattr(snapshot, "rejected_count", 0) or 0)
        self.db.execute(
            """
            INSERT OR REPLACE INTO run_metrics(
                run_id,history_index,measured_tick,total_generated,completed,rejected,active_peak,
                total_ticks,event_count,fault_event_count,unique_faulty_neurons,planned_faults,
                applied_faults,success_rate,completed_with_faults,mean_duration_ticks,
                p50_duration_ticks,p95_duration_ticks,mean_path_length,mean_reroute_count,
                throughput_per_tick,updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """,
            (
                self.run_id,
                history_index,
                current_tick,
                total_generated,
                completed,
                rejected,
                int(active_peak or 0),
                self.db.execute("SELECT COUNT(*) FROM ticks WHERE run_id=?", (self.run_id,)).fetchone()[0],
                self.db.execute("SELECT COUNT(*) FROM events WHERE run_id=?", (self.run_id,)).fetchone()[0],
                len(faults),
                faulty_now,
                int(run["failure_target_count"] or 0) if run and not snapshot.tick_faults else 0,
                sum(fault["activated"] for fault in faults),
                round(completed * 100.0 / total_generated, 3) if total_generated else 0.0,
                completed_with_faults,
                round(sum(durations) / len(durations), 3) if durations else None,
                self._percentile(durations, 0.5),
                self._percentile(durations, 0.95),
                round(sum(path_lengths) / len(path_lengths), 3) if path_lengths else None,
                round(sum(reroutes) / len(reroutes), 3) if reroutes else None,
                round(completed / max(1, current_tick), 3),
                _now(),
            ),
        )

    def _current_history_index(self, run_id: Optional[int] = None) -> Optional[int]:
        run_id = run_id or self.run_id
        row = self.db.execute(
            "SELECT history_index FROM ticks WHERE run_id=? AND is_current=1 ORDER BY history_index DESC LIMIT 1",
            (run_id,),
        ).fetchone()
        return int(row[0]) if row else None

    def latest_run_id(self) -> Optional[int]:
        row = self.db.execute("SELECT MAX(run_id) FROM runs").fetchone()
        return int(row[0]) if row and row[0] is not None else None

    def get_run_summary(self, run_id: Optional[int] = None) -> dict[str, Any]:
        run_id = run_id or self.run_id
        if run_id is None:
            return {}
        run = self.db.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
        if not run:
            return {}
        counts = self.db.execute(
            "SELECT COUNT(*) AS requests, SUM(status_code='COMPLETED') AS completed, "
            "SUM(status_code='REJECTED') AS rejected FROM requests WHERE run_id=? AND history_index=?",
            (run_id, self._current_history_index(run_id)),
        ).fetchone()
        metric = self.db.execute("SELECT * FROM run_metrics WHERE run_id=?", (run_id,)).fetchone()
        study = self.db.execute("SELECT 1 FROM study_runs WHERE run_id=?", (run_id,)).fetchone()
        if study:
            counts = dict(requests=metric["total_generated"], completed=metric["completed"], rejected=metric["rejected"])
        return {
            "run_id": run_id,
            "architecture": run["architecture"],
            "created_at": run["created_at"],
            "finished_at": run["finished_at"],
            "ticks": metric["measured_tick"] if study else self.db.execute(
                "SELECT COUNT(*) FROM ticks WHERE run_id=?", (run_id,)).fetchone()[0],
            "events": self.db.execute("SELECT COUNT(*) FROM events WHERE run_id=?", (run_id,)).fetchone()[0],
            "neurons": self.db.execute("SELECT COUNT(DISTINCT row || ':' || col) FROM neuron_states WHERE run_id=?", (run_id,)).fetchone()[0],
            "requests": counts["requests"] or 0,
            "completed": counts["completed"] or 0,
            "rejected": counts["rejected"] or 0,
            "failure_mode": run["failure_mode"],
            "failure_target_count": run["failure_target_count"] or 0,
            "failure_probability": run["failure_probability"] if run["failure_probability"] is not None else 1.0,
            "failure_seed": run["failure_seed"],
            "arrival_mode": run["arrival_mode"] or "deterministic",
            "arrival_rate": run["arrival_rate"],
            "arrival_seed": run["arrival_seed"],
            "generation_start_tick": run["generation_start_tick"],
            "generation_period": run["generation_period"],
            "random_q_enabled": bool(run["random_q_enabled"]),
            "random_q_min": run["random_q_min"],
            "random_q_max": run["random_q_max"],
            "random_q_seed": run["random_q_seed"],
            "current_metrics": dict(metric) if metric else {},
        }

    def list_runs(self) -> list[dict[str, Any]]:
        """Return the persistent experiment archive for the analysis section."""
        rows = self.db.execute(
            """
            SELECT r.run_id,r.created_at,r.architecture,r.experiment_name,r.failure_mode,
                   r.failure_target_count,r.failure_probability,r.failure_seed,
                   r.arrival_mode,r.arrival_rate,r.arrival_seed,r.generation_start_tick,r.generation_period,
                   m.measured_tick,m.total_generated,m.completed,m.rejected,m.success_rate,
                   m.mean_duration_ticks,m.p95_duration_ticks,m.fault_event_count,
                   m.unique_faulty_neurons,m.completed_with_faults
            FROM runs r LEFT JOIN run_metrics m ON m.run_id=r.run_id
            ORDER BY r.run_id DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]

    def list_experiments(self) -> list[dict[str, Any]]:
        """Сводная таблица экспериментов по образцу куратора."""
        return [dict(row) for row in self.db.execute("SELECT * FROM experiments ORDER BY id DESC").fetchall()]

    def get_tick_metrics(self, run_id: Optional[int] = None) -> list[dict[str, Any]]:
        run_id = run_id or self.run_id
        if run_id is None:
            return []
        rows = self.db.execute(
            """
            SELECT history_index,tick,active_count,completed_count,rejected_count,total_generated,next_input_idx
            FROM ticks WHERE run_id=? ORDER BY history_index
            """,
            (run_id,),
        ).fetchall()
        return [dict(row) for row in rows]

    def get_event_counts(self, run_id: Optional[int] = None) -> list[tuple[str, int]]:
        run_id = run_id or self.run_id
        if run_id is None:
            return []
        rows = self.db.execute(
            "SELECT event_type,COUNT(*) AS count FROM events WHERE run_id=? GROUP BY event_type ORDER BY count DESC,event_type",
            (run_id,),
        ).fetchall()
        return [(str(row["event_type"]), int(row["count"])) for row in rows]

    def get_request_outcomes(self, run_id: Optional[int] = None) -> list[tuple[str, int]]:
        run_id = run_id or self.run_id
        if run_id is None:
            return []
        study = self.db.execute(
            "SELECT completed,rejected FROM study_runs JOIN run_metrics USING(run_id) WHERE run_id=?", (run_id,)
        ).fetchone()
        if study:
            return [("COMPLETED", study["completed"]), ("REJECTED", study["rejected"])]
        current_idx = self._current_history_index(run_id)
        if current_idx is None:
            return []
        rows = self.db.execute(
            "SELECT COALESCE(status_code,'UNKNOWN') AS status_code,COUNT(*) AS count "
            "FROM requests WHERE run_id=? AND history_index=? GROUP BY status_code ORDER BY count DESC",
            (run_id, current_idx),
        ).fetchall()
        return [(str(row["status_code"]), int(row["count"])) for row in rows]

    def get_neuron_heatmap(self, run_id: Optional[int] = None) -> list[dict[str, Any]]:
        run_id = run_id or self.run_id
        if run_id is None:
            return []
        current_idx = self._current_history_index(run_id)
        if current_idx is None:
            return []
        rows = self.db.execute(
            """
            SELECT row,col,state,state_code,is_operational,pending_fault,input_stream_enabled,processed_requests_count,
                   unprocessed_requests_count,request_id,transit_request_id
            FROM neuron_states WHERE run_id=? AND history_index=? ORDER BY row,col
            """,
            (run_id, current_idx),
        ).fetchall()
        return [dict(row) for row in rows]

    def export_csv(self, directory: str | Path, run_id: Optional[int] = None) -> list[Path]:
        """Export detailed tables for a run as CSV files."""
        run_id = run_id or self.run_id
        if run_id is None:
            return []
        output = Path(directory)
        output.mkdir(parents=True, exist_ok=True)
        exports = {
            "ticks": "SELECT * FROM ticks WHERE run_id=? ORDER BY history_index",
            "events": "SELECT * FROM events WHERE run_id=? ORDER BY event_id",
            "fault_events": "SELECT * FROM fault_events WHERE run_id=? ORDER BY fault_event_id",
            "requests": "SELECT * FROM requests WHERE run_id=? ORDER BY history_index,request_id",
            "request_metrics": "SELECT * FROM request_metrics WHERE run_id=? ORDER BY history_index,request_id",
            "neuron_states": "SELECT * FROM neuron_states WHERE run_id=? ORDER BY history_index,row,col",
            "actions": "SELECT * FROM actions WHERE run_id=? ORDER BY action_id",
            "run_metrics": "SELECT * FROM run_metrics WHERE run_id=?",
        }
        paths: list[Path] = []
        for name, query in exports.items():
            rows = self.db.execute(query, (run_id,)).fetchall()
            path = output / f"run_{run_id}_{name}.csv"
            with path.open("w", newline="", encoding="utf-8-sig") as handle:
                if rows:
                    writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                    writer.writerows(dict(row) for row in rows)
                else:
                    handle.write("\n")
            paths.append(path)
        return paths

    def close(self) -> None:
        self.db.close()

    def __enter__(self) -> "AnalyticsRecorder":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def export_architecture(architecture: Any, db_path: str | Path, *, replace: bool = False) -> int:
    """Export one in-memory architecture run into SQLite and return run_id."""
    with AnalyticsRecorder(db_path, replace=replace) as recorder:
        return recorder.start_run(architecture)


def event_counts(db_path: str | Path, run_id: Optional[int] = None) -> list[tuple[str, int]]:
    """Compatibility helper used by the command-line inspector."""
    with AnalyticsRecorder(db_path) as recorder:
        return recorder.get_event_counts(run_id or recorder.latest_run_id())


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect exported NS ADC simulation analytics")
    parser.add_argument("db", help="SQLite database path")
    parser.add_argument("--run", type=int, dest="run_id")
    parser.add_argument("--csv", type=Path, dest="csv_dir", help="Export detailed CSV files to a directory")
    args = parser.parse_args()

    with AnalyticsRecorder(args.db) as recorder:
        run_id = args.run_id or recorder.latest_run_id()
        for event_type, count in recorder.get_event_counts(run_id):
            print(f"{event_type}\t{count}")
        if args.csv_dir and run_id:
            for path in recorder.export_csv(args.csv_dir, run_id):
                print(path)


if __name__ == "__main__":
    main()
