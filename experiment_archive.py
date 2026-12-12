"""Queries and Excel export for the experiment archive."""

import json
import sqlite3
from pathlib import Path


ARCHITECTURES = {"matrix16": "Матрица", "pyramidal": "Пирамида", "rhomboid": "Ромб"}
COLORS = {"matrix16": "#4fc3f7", "pyramidal": "#66bb6a", "rhomboid": "#ffca28"}

COLUMNS = (
    ("run_id", "Прогон"), ("architecture_name", "Архитектура"), ("layers", "Слоёв"),
    ("links", "Связей"), ("faulty", "Неисправно"), ("generated", "Поступило"),
    ("completed", "Выпущено"), ("rejected", "Отказано"), ("active", "Активно"),
    ("rejection_rate", "Доля отказов"), ("worked_neurons", "Нейроны завершили"),
    ("disabled_inputs", "Отключённые входы"), ("widths", "Ширины слоёв"),
    ("name", "Сценарий"), ("failure_probability", "Вероятность неисправности"),
)


def load_experiments(db: sqlite3.Connection) -> list[dict]:
    records = db.execute(
        """
        SELECT r.run_id, coalesce(e.architecture_type, r.architecture) AS architecture,
               r.topology_json, r.experiment_name, r.failure_mode, r.failure_probability, r.finished_at,
               e.r_width, e.number_of_disconnected_input_streams,
               m.history_index, m.total_generated, m.completed, m.rejected, m.unique_faulty_neurons,
               (SELECT count(*) FROM neuron_states n WHERE n.run_id=r.run_id
                AND n.history_index=m.history_index AND n.processed_requests_count>0) AS worked_neurons
        FROM runs r
        JOIN run_metrics m ON m.run_id=r.run_id
        LEFT JOIN experiments e ON e.id=r.run_id
        WHERE m.total_generated>0
        ORDER BY r.run_id DESC
        """
    )
    result = []
    for row in records:
        topology = _json_or(row["topology_json"], {})
        kind = topology.get("type") or row["architecture"]
        if kind not in ARCHITECTURES:
            continue
        widths = topology.get("widths") or _json_or(row["r_width"], [])
        layers = topology.get("rows") or len(widths)
        if not widths and layers and topology.get("cols"):
            widths = [topology["cols"]] * layers
        if not layers:
            continue
        generated, completed, rejected = row["total_generated"], row["completed"] or 0, row["rejected"] or 0
        disabled = _json_or(row["number_of_disconnected_input_streams"], [])
        result.append({
            "run_id": row["run_id"], "architecture": kind, "architecture_name": ARCHITECTURES[kind],
            "history_index": row["history_index"],
            "finished": row["finished_at"] is not None,
            "layers": layers, "links": topology.get("connection_count", 3),
            "input_count": widths[0] if widths else 0,
            "output_count": widths[-1] if widths else 0,
            "faulty": row["unique_faulty_neurons"] or 0, "generated": generated,
            "completed": completed, "rejected": rejected, "active": max(0, generated - completed - rejected),
            "rejection_rate": rejected / generated, "worked_neurons": row["worked_neurons"],
            "disabled_inputs": ", ".join(str(i) for i, flag in enumerate(disabled, 1) if flag),
            "widths": ", ".join(map(str, widths)),
            "name": row["experiment_name"] or ARCHITECTURES[kind],
            "failure_probability": row["failure_probability"] if row["failure_mode"] not in (None, "none") else None,
        })
    return result


def _json_or(text: str | None, default):
    try:
        value = json.loads(text or "null")
    except (TypeError, ValueError):
        return default
    return value if isinstance(value, type(default)) else default


def port_counts(db: sqlite3.Connection, run: dict) -> tuple[list[tuple], list[tuple]]:
    params = (run["run_id"], run["history_index"])
    inputs = db.execute(
        """SELECT origin_col+1, count(*), count(*) FILTER (WHERE status_code='COMPLETED'),
                  count(*) FILTER (WHERE status_code='REJECTED')
           FROM requests WHERE run_id=? AND history_index=?
           GROUP BY origin_col ORDER BY origin_col""", params,
    )
    outputs = db.execute(
        """SELECT json_extract(path_json, '$[#-1][1]')+1 AS port, count(*)
           FROM requests WHERE run_id=? AND history_index=? AND status_code='COMPLETED'
           AND CASE WHEN json_valid(path_json) THEN json_extract(path_json, '$[#-1][0]') END=?
           GROUP BY port ORDER BY port""",
        (*params, run["layers"] - 1),
    )
    input_counts = {port: (received, released, rejected) for port, received, released, rejected in inputs}
    output_counts = dict(tuple(row) for row in outputs)
    by_input = [(port, *input_counts.get(port, (0, 0, 0))) for port in range(1, run["input_count"] + 1)]
    if None in input_counts:
        by_input.append(("Без входа", *input_counts[None]))
    return by_input, [(port, output_counts.get(port, 0)) for port in range(1, run["output_count"] + 1)]


def write_excel(path: str | Path, records: list[dict], db: sqlite3.Connection | None = None) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    book = Workbook()
    sheet = book.active
    sheet.title = "Эксперименты"
    sheet.append([title for _, title in COLUMNS])

    def format_sheet(page) -> None:
        for cell in page[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="21586D")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        page.row_dimensions[1].height = 30
        page.freeze_panes = "B2"
        page.auto_filter.ref = page.dimensions

    for record in records:
        sheet.append([record[key] for key, _ in COLUMNS])
        for i, (key, _) in enumerate(COLUMNS, 1):
            cell = sheet.cell(sheet.max_row, i)
            if isinstance(cell.value, str):
                cell.data_type = "s"
            if key == "rejection_rate":
                cell.number_format = "0.00%"
            if key == "failure_probability":
                cell.number_format = "0.000000"
    format_sheet(sheet)
    for i, (key, name) in enumerate(COLUMNS, 1):
        width = 28 if key in {"name", "widths"} else max(12, min(len(name) + 2, 24))
        sheet.column_dimensions[get_column_letter(i)].width = width
    if db is not None:
        inputs = book.create_sheet("Входы")
        outputs = book.create_sheet("Выходы")
        inputs.append(["Прогон", "Вход", "Поступило", "Выпущено", "Отказано", "Доля отказов"])
        outputs.append(["Прогон", "Узел нижнего ряда", "Выпущено"])
        for record in records:
            input_rows, output_rows = port_counts(db, record)
            for port, count, completed, rejected in input_rows:
                inputs.append([record["run_id"], port, count, completed, rejected, rejected / count if count else None])
                inputs.cell(inputs.max_row, 6).number_format = "0.00%"
            for port, count in output_rows:
                outputs.append([record["run_id"], port, count])
        for page in (inputs, outputs):
            format_sheet(page)
            for cell in page[1]:
                page.column_dimensions[cell.column_letter].width = 16
    book.save(path)
