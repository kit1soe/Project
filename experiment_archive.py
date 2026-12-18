"""Queries and Excel export for the experiment archive."""

import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from topologies import vulnerable_count


ARCHITECTURES = {"matrix16": "Матрица", "pyramidal": "Пирамида", "rhomboid": "Ромб"}
COLORS = {"matrix16": "#4fc3f7", "pyramidal": "#66bb6a", "rhomboid": "#ffca28"}
CALIBRATION = "Калибровка"
SURVIVAL_TARGET = 0.5

COLUMNS = (
    ("run_id", "Прогон"), ("architecture_name", "Архитектура"), ("layers", "Слоёв"),
    ("links", "Связей"), ("faulty", "Неисправно"), ("generated", "Поступило"),
    ("completed", "Выпущено"), ("rejected", "Отказано"), ("active", "Активно"),
    ("rejection_rate", "Доля отказов"), ("worked_neurons", "Нейроны завершили"),
    ("disabled_inputs", "Отключённые входы"), ("widths", "Ширины слоёв"),
    ("name", "Сценарий"), ("failure_probability", "Вероятность неисправности"),
    ("case_id", "Серия"), ("repetition", "Повтор"), ("initial_count", "Неисправно на старте"),
    ("measured_tick", "Тактов"), ("first_dynamic", "Первое срабатывание"),
    ("first_rejection", "Первый отказ заявки"), ("failure_mode", "Режим отказов"),
    ("q_seed", "Seed разрядности"), ("initial_seed", "Seed старта"), ("fault_seed", "Seed отказов"),
    ("growth", "Расширение"), ("shrink", "Сужение"), ("turn", "Начало сужения"),
    ("per_input", "Заявок на вход"), ("waiting_ticks", "Ожидание, тактов"),
    ("input_count", "Входов"), ("output_count", "Выходов"),
    ("initial_limit", "Стартовый лимит"), ("initial_nodes", "Неисправные узлы на старте"),
    ("vulnerable", "Уязвимых нейронов"), ("survived", "Уцелело из уязвимых"),
    ("survival_rate", "Доля уцелевших среди уязвимых"), ("total_survival_rate", "Доля исправных по всей сети"),
    ("method", "Метод ОИН"),
)


def survival_metrics(widths: list[int], faulty: int | None, *, protect_outputs: bool) -> dict:
    """Считаем исходную численность, включая нейроны с отказом на такте 0."""
    vulnerable = vulnerable_count(widths, protect_outputs=protect_outputs)
    total = sum(widths)
    survived = vulnerable - faulty if faulty is not None and 0 <= faulty <= vulnerable else None
    return {
        "vulnerable": vulnerable,
        "survived": survived,
        "survival_rate": survived / vulnerable if survived is not None and vulnerable else None,
        "total_survival_rate": (total - faulty) / total if survived is not None and total else None,
    }


def load_experiments(db: sqlite3.Connection) -> list[dict]:
    # В сериях ширины и число связей уже записаны отдельно. Не загружаем
    # полную схему со всеми узлами и рёбрами для каждого повтора.
    records = db.execute(
        """
        SELECT r.run_id, coalesce(e.architecture_type, r.architecture) AS architecture,
               CASE WHEN e.r_width IS NOT NULL AND json_valid(s.config_json)
                    THEN CASE WHEN json_extract(s.config_json, '$.links') IS NULL THEN r.topology_json END
                    ELSE r.topology_json END AS topology_json,
               CASE WHEN json_valid(r.topology_json)
                    THEN json_extract(r.topology_json, '$.transit_enabled') END AS transit_enabled,
               r.experiment_name, r.failure_mode, r.failure_probability, r.finished_at,
               e.r_width, e.number_of_disconnected_input_streams,
               m.history_index, m.total_generated, m.completed, m.rejected, m.unique_faulty_neurons, m.measured_tick,
               s.case_id, s.repetition, s.config_json, s.summary_json,
               coalesce(CASE WHEN json_valid(s.summary_json) THEN json_extract(s.summary_json, '$.worked_neurons') END,
                   (SELECT count(*) FROM neuron_states n WHERE n.run_id=r.run_id
                    AND n.history_index=m.history_index AND n.processed_requests_count>0)) AS worked_neurons
        FROM runs r
        JOIN run_metrics m ON m.run_id=r.run_id
        LEFT JOIN experiments e ON e.id=r.run_id
        LEFT JOIN study_runs s ON s.run_id=r.run_id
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
        config, stats = _json_or(row["config_json"], {}), _json_or(row["summary_json"], {})
        final_faults = row["unique_faulty_neurons"] if row["finished_at"] is not None else None
        protected = stats.get("protected_outputs", kind == "matrix16")
        result.append({
            **survival_metrics(widths, final_faults, protect_outputs=protected),
            "flat_shape": kind != "matrix16" and len(set(widths)) == 1,
            "run_id": row["run_id"], "architecture": kind, "architecture_name": ARCHITECTURES[kind],
            "method": "Транзит" if row["transit_enabled"] else "Обычный",
            "history_index": row["history_index"],
            "finished": row["finished_at"] is not None,
            "layers": layers, "links": topology.get("connection_count", config.get("links", 3)),
            "input_count": widths[0] if widths else 0,
            "disabled_count": sum(bool(flag) for flag in disabled),
            "output_count": widths[-1] if widths else 0,
            "faulty": row["unique_faulty_neurons"] or 0, "generated": generated,
            "completed": completed, "rejected": rejected, "active": max(0, generated - completed - rejected),
            "rejection_rate": rejected / generated, "completion_rate": completed / generated,
            "worked_neurons": row["worked_neurons"],
            "disabled_inputs": ", ".join(str(i) for i, flag in enumerate(disabled, 1) if flag),
            "widths": ", ".join(map(str, widths)),
            "name": row["experiment_name"] or ARCHITECTURES[kind],
            "failure_probability": row["failure_probability"] if row["failure_mode"] not in (None, "none") else None,
            "tick_probability": row["failure_probability"] if row["failure_mode"] == "per_tick" else None,
            "case_id": row["case_id"], "repetition": row["repetition"], "summary": stats,
            "factor": config.get("factor"), "failure_mode": row["failure_mode"], "measured_tick": row["measured_tick"],
            "growth": config.get("growth") if kind != "matrix16" else None,
            "shrink": config.get("shrink") if kind == "rhomboid" else None,
            "turn": config.get("turn"), "per_input": config.get("per_input"),
            "initial_limit": "–".join(map(str, config.get("initial", []))),
            "initial_nodes": ", ".join(f"[{r}, {c}]" for r, c in stats.get("initial_nodes", [])),
            **{k: stats.get(k) for k in ("initial_count", "first_dynamic", "first_rejection", "waiting_ticks")},
            **{k: str(stats[k]) if k in stats else None for k in ("q_seed", "initial_seed", "fault_seed")},
        })
    return result


def _json_or(text: str | None, default):
    try:
        value = json.loads(text or "null")
    except (TypeError, ValueError):
        return default
    return value if isinstance(value, type(default)) else default


def port_counts(db: sqlite3.Connection, run: dict) -> tuple[list[tuple], list[tuple]]:
    if run.get("case_id"):
        stats = run["summary"]
        return ([(i, *counts) for i, counts in enumerate(stats["inputs"], 1)],
                list(enumerate(stats["outputs"], 1)))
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


def series_statistics(records: list[dict], metric: str = "rejection_rate") -> list[tuple]:
    groups = defaultdict(list)
    for row in records:
        if row.get("case_id") and row["finished"] and row.get(metric) is not None:
            groups[row["case_id"]].append(row[metric])
    result = []
    for key, rates in groups.items():
        n = len(rates)
        avg = mean(rates)
        sd = stdev(rates) if n > 1 else None
        # Двусторонний 95% интервал Стьюдента для восьми независимых повторов.
        half = 2.364624 * sd / n**0.5 if n == 8 else None
        result.append((key, n, avg, min(rates), max(rates), sd,
                       avg - half if half is not None else None, avg + half if half is not None else None))
    return result


def calibration_rows(records: list[dict]) -> list[tuple]:
    """Сравниваем уровни p только внутри одной архитектуры, глубины и нагрузки."""
    pilots = [row for row in records if row.get("factor") == CALIBRATION and row["finished"]]
    by_case = {row["case_id"]: row for row in pilots}
    rows = []
    for key, n, avg, low, high, sd, left, right in series_statistics(pilots, "survival_rate"):
        row = by_case[key]
        rows.append((row["architecture_name"], row["layers"], row["per_input"], row["tick_probability"],
                     n, avg, SURVIVAL_TARGET, (avg - SURVIVAL_TARGET) * 100, low, high, sd, left, right, key))
    # Сначала полные серии, затем по близости среднего к цели. Отдельный
    # прогон, случайно попавший в 50%, не должен обгонять восемь повторов.
    return sorted(rows, key=lambda r: (r[:3], r[4] < 8, abs(r[7]), r[3]))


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

    # max_row сканирует все ячейки листа. При последовательной записи
    # номер строки известен, в том числе для больших архивов серий.
    for row_number, record in enumerate(records, 2):
        sheet.append([record.get(key) for key, _ in COLUMNS])
        for i, (key, _) in enumerate(COLUMNS, 1):
            cell = sheet.cell(row_number, i)
            if isinstance(cell.value, str):
                cell.data_type = "s"
            if key in ("rejection_rate", "survival_rate", "total_survival_rate"):
                cell.number_format = "0.0000%"
            if key == "failure_probability":
                cell.number_format = "0.0000000000"
    format_sheet(sheet)
    for i, (key, name) in enumerate(COLUMNS, 1):
        width = 28 if key in {"name", "widths"} else max(12, min(len(name) + 2, 24))
        sheet.column_dimensions[get_column_letter(i)].width = width
    if db is not None:
        inputs = book.create_sheet("Входы")
        outputs = book.create_sheet("Выходы")
        inputs.append(["Прогон", "Вход", "Поступило", "Выпущено", "Отказано", "Доля отказов"])
        outputs.append(["Прогон", "Выход", "Выпущено"])
        input_row = 1
        for record in records:
            input_rows, output_rows = port_counts(db, record)
            for port, count, completed, rejected in input_rows:
                inputs.append([record["run_id"], port, count, completed, rejected, rejected / count if count else None])
                input_row += 1
                inputs.cell(input_row, 6).number_format = "0.0000%"
            for port, count in output_rows:
                outputs.append([record["run_id"], port, count])
        for page in (inputs, outputs):
            format_sheet(page)
            for cell in page[1]:
                page.column_dimensions[cell.column_letter].width = 16
    series = series_statistics(records)
    if series:
        survival = {key: avg for key, _, avg, *_ in series_statistics(records, "survival_rate")}
        summary = book.create_sheet("Серии")
        summary.append(["Серия", "Повторов", "Средняя доля отказов", "Мин.", "Макс.", "Станд. отклонение",
                        "95% снизу (8 повторов)", "95% сверху (8 повторов)", "Средняя доля уцелевших среди уязвимых"])
        for row_number, values in enumerate(series, 2):
            summary.append([*values, survival.get(values[0])])
            for col in range(3, 10):
                summary.cell(row_number, col).number_format = "0.0000%"
        pages = [summary]
        pilots = calibration_rows(records)
        if pilots:
            calibration = book.create_sheet(CALIBRATION)
            calibration.append(["Архитектура", "Слоёв", "Заявок на вход", "Вероятность за такт", "Повторов",
                                "Уцелело среди уязвимых", "Цель", "Отклонение, п. п.", "Мин.", "Макс.",
                                "Станд. отклонение", "95% снизу (8 повторов)", "95% сверху (8 повторов)", "Серия"])
            for row_number, row in enumerate(pilots, 2):
                calibration.append(row)
                calibration.cell(row_number, 4).number_format = "0.00E+00"
                calibration.cell(row_number, 8).number_format = "+0.00;-0.00;0.00"
                for col in (6, 7, 9, 10, 11, 12, 13):
                    calibration.cell(row_number, col).number_format = "0.00%"
            pages.append(calibration)
        layers = book.create_sheet("Слои")
        layers.append(["Прогон", "Слой", "Нейронов", "Начальных неисправностей",
                       "Проверок нейронов", "Срабатываний", "Частота на проверку",
                       "Заявок к слою", "Не прошли на слой", "Доля отказов заявок"])
        layer_row = 1
        for record in records:
            stats = record.get("summary", {})
            reaching = record["generated"]
            for i, (width, initial, checks, hits) in enumerate(stats.get("layers", []), 1):
                blocked = stats["blocked"][i - 1]
                layers.append([record["run_id"], i, width, initial, checks, hits, hits / checks if checks else None,
                               reaching, blocked, blocked / reaching if reaching else None])
                layer_row += 1
                layers.cell(layer_row, 7).number_format = "0.0000000000"
                layers.cell(layer_row, 10).number_format = "0.0000%"
                reaching -= blocked
        for page in (*pages, layers):
            format_sheet(page)
            for cell in page[1]:
                page.column_dimensions[cell.column_letter].width = 24
    book.save(path)
