"""Парное сравнение маршрутизации ОИН на фиксированных картах неисправностей."""

import argparse
import csv
import random
import sqlite3
from contextlib import closing
from pathlib import Path

from formulas import FormulaSettings
from topologies import Matrix16Architecture


class ComputeFirstMatrix(Matrix16Architecture):
    """Контрольный вариант: предпочесть свободный вычислитель транзиту по первой связи."""

    def _try_route(self, request, candidates):
        if request.q_remaining:
            candidates = sorted(candidates, key=lambda pair: not pair[0].can_accept(self.single_use))
        return super()._try_route(request, candidates)


METHODS = {"default": Matrix16Architecture, "compute_first": ComputeFirstMatrix, "first_link": Matrix16Architecture}
SLICES = (0, 25, 50, 75, 100)


def archived_maps(path: Path):
    """Срезы базовых матричных прогонов исследования от 13.12.2026."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        runs = db.execute("""
            SELECT run_id, json_extract(config_json, '$.layers'), random_q_seed, measured_tick
            FROM study_runs JOIN runs USING(run_id) JOIN run_metrics USING(run_id)
            WHERE json_extract(config_json, '$.topology') = 'matrix16'
              AND json_extract(config_json, '$.factor') = 'Базовая конфигурация'
              AND json_extract(config_json, '$.links') = 3 AND routing_mode = 1
            ORDER BY run_id
        """).fetchall()
        if not runs:
            raise ValueError("В архиве нет базовых прогонов матрицы")
        for run_id, layers, seed, duration in runs:
            faults = db.execute("""
                SELECT tick, row, col FROM fault_events
                WHERE run_id = ? AND event_kind = 'activated' ORDER BY tick
            """, (run_id,)).fetchall()
            for percent in SLICES:
                disabled = [(row, col) for tick, row, col in faults if tick * 100 <= duration * percent]
                yield run_id, layers, seed, percent, disabled


def synthetic_maps():
    """Для запуска без архива: от нуля до половины неисправных внутренних узлов."""
    for layers in range(12, 17):
        for repetition in range(8):
            seed = 20261113 + repetition
            cells = [(row, col) for row in range(1, layers - 1) for col in range(8)]
            random.Random(f"{seed}:{layers}").shuffle(cells)
            for percent in SLICES:
                yield None, layers, seed, percent, cells[:len(cells) * percent // 200]


def compare_wave(layers, precisions, faults):
    """Во всех вариантах входы 1–8 получают по одной заявке в такты 1–8."""
    rejected = {}
    for method, matrix in METHODS.items():
        arch = matrix(rows=layers, input_precisions=precisions, input_request_limits=[1] * 8,
                      transit_enabled=method != "default", return_to_origin=True, connection_count=3,
                      formulas=FormulaSettings(first="rank"))
        arch.set_history_enabled(False)
        for address in faults:
            arch.get_neuron(address).toggle_fault()
        arch.fast_forward_to_end()
        if not arch.is_finished() or arch.completed_count + arch.rejected_count != len(precisions):
            raise RuntimeError(f"Не все заявки учтены: {method}")
        rejected[method] = arch.rejected_count
    return rejected


def compare(maps, waves: int, output: Path):
    output.parent.mkdir(parents=True, exist_ok=True)
    requests = 0
    rejected = dict.fromkeys(METHODS, 0)
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["run_id", "layers", "q_seed", "slice_pct", "faults", "requests",
                         *(f"{method}_rejected" for method in METHODS)])
        for run_id, layers, seed, percent, faults in maps:
            totals = dict.fromkeys(METHODS, 0)
            for wave in range(1, waves + 1):
                precisions = [random.Random(f"{seed}:{wave}:{col}").randint(4, layers) for col in range(8)]
                for method, count in compare_wave(layers, precisions, faults).items():
                    totals[method] += count
                    rejected[method] += count
            requests += 8 * waves
            writer.writerow([run_id, layers, seed, percent, len(faults), 8 * waves, *totals.values()])
    for method, count in rejected.items():
        print(f"{method}: отказов {count} из {requests} ({count / requests:.4%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="База исследования 13.12 вместо синтетических карт")
    parser.add_argument("--waves", type=int, default=20, help="Независимых волн заявок на каждую карту")
    parser.add_argument("--output", type=Path, help="Файл CSV с числом отказов каждого метода")
    args = parser.parse_args()
    if args.waves < 1:
        parser.error("Нужна хотя бы одна волна")
    source = "archive" if args.archive else "synthetic"
    output = args.output or Path("analytics") / f"transit-{source}.csv"
    if args.archive and output.resolve() == args.archive.resolve():
        parser.error("Нельзя записывать результаты поверх исходного архива")
    compare(archived_maps(args.archive) if args.archive else synthetic_maps(), args.waves, output)
    print(f"CSV: {output}")
